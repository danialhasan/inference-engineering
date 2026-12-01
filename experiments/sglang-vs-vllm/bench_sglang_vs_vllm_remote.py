"""Controlled live-GPU apples-to-apples vLLM V1 vs SGLang serving benchmark.

Installs vLLM and SGLang in isolated virtual environments on the same GPU VM
(zero cross-dependency conflicts), serves the exact same BF16 model
(`Qwen/Qwen2.5-7B-Instruct`) with identical memory budgets and `max_model_len`,
and runs three controlled serving experiments sequentially:
  Exp 1: 3-wave hierarchical coding-agent prefix tree (RadixAttention vs hash-block APC)
  Exp 2: Chunked-prefill vs decode interference Pareto sweep ({512, 1024, 2048, 4096})
  Exp 3: Tight-VRAM KV-cache saturation & preemption stress (c in {8, 16, 24, 32})
Plus a 4-prompt deterministic greedy canary parity check across both engines.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import workloads as W  # noqa: E402


def log(msg: str) -> None:
    print(f"[sglang_vs_vllm {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def query_gpu_info() -> dict[str, Any]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    parts = [p.strip() for p in out.split(",")]
    name = parts[0]
    mem_mb = float(parts[1])
    driver = parts[2]
    mem_gb = round(mem_mb / 1024.0, 2)
    tier, hourly_usd = W.detect_hourly_usd(name, mem_gb)
    return {
        "gpu_name": name,
        "total_memory_gb": mem_gb,
        "driver_version": driver,
        "pricing_tier": tier,
        "hourly_usd": hourly_usd,
    }


def setup_isolated_venvs(work_dir: Path, engines: tuple[str, ...] = ("vllm", "sglang")) -> dict[str, Any]:
    """Install uv, vLLM, SGLang, ninja, and aiohttp cleanly into isolated Python 3.12 venvs."""
    t0 = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv", "aiohttp", "ninja"], check=True)
    uv_bin = subprocess.check_output(["which", "uv"], text=True).strip()

    venv_vllm = work_dir / "venv_vllm"
    venv_sglang = work_dir / "venv_sglang"

    vllm_ver = None
    if "vllm" in engines:
        if not (venv_vllm / "bin" / "vllm").exists():
            log("Creating isolated Python 3.12 venv_vllm and installing vllm...")
            subprocess.run([uv_bin, "venv", "--python", "3.12", str(venv_vllm)], check=True)
            subprocess.run(
                [uv_bin, "pip", "install", "--python", str(venv_vllm / "bin" / "python"), "vllm", "ninja"],
                check=True,
            )
        vllm_ver = subprocess.check_output(
            [str(venv_vllm / "bin" / "python"), "-c", "import vllm, torch; print(vllm.__version__, torch.__version__)"],
            text=True,
        ).strip()

    sglang_ver = None
    if "sglang" in engines:
        if not (venv_sglang / "bin" / "python").exists() or subprocess.run(
            [str(venv_sglang / "bin" / "python"), "-c", "import sglang"], capture_output=True
        ).returncode != 0:
            log("Creating isolated Python 3.12 venv_sglang and installing sglang[all] + ninja...")
            subprocess.run([uv_bin, "venv", "--python", "3.12", str(venv_sglang)], check=True)
            rc = subprocess.run(
                [uv_bin, "pip", "install", "--python", str(venv_sglang / "bin" / "python"), "sglang[all]", "ninja"]
            ).returncode
            if rc != 0:
                log("sglang[all] failed; retrying with core sglang + ninja...")
                subprocess.run(
                    [uv_bin, "pip", "install", "--python", str(venv_sglang / "bin" / "python"), "sglang", "ninja"],
                    check=True,
                )
        sglang_ver = subprocess.check_output(
            [str(venv_sglang / "bin" / "python"), "-c", "import sglang, torch; print(sglang.__version__, torch.__version__)"],
            text=True,
        ).strip()

    info = {
        "venv_vllm": str(venv_vllm),
        "venv_sglang": str(venv_sglang),
        "vllm_version": vllm_ver,
        "sglang_version": sglang_ver,
        "setup_wall_s": round(time.time() - t0, 1),
    }
    log(f"Isolated envs ready in {info['setup_wall_s']}s | vllm=({vllm_ver}) | sglang=({sglang_ver})")
    return info


# ---------------------------------------------------------------------------
# Server Lifecycle & Live Prometheus Metrics Sampler
# ---------------------------------------------------------------------------

class ServingProcess:
    def __init__(self, engine: str, cmd: list[str], port: int, log_path: Path, env: dict[str, str] | None = None) -> None:
        self.engine = engine
        self.cmd = cmd
        self.port = port
        self.log_path = log_path
        self.env = env
        self.proc: subprocess.Popen | None = None
        self.log_fh = None

    def start(self, startup_timeout_s: int = 600) -> float:
        t0 = time.time()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_fh = open(self.log_path, "w")
        full_env = os.environ.copy()
        if self.env:
            full_env.update(self.env)
        log(f"[{self.engine}] starting server on port {self.port}: {' '.join(self.cmd[:8])} ...")
        self.proc = subprocess.Popen(
            self.cmd,
            stdout=self.log_fh,
            stderr=subprocess.STDOUT,
            env=full_env,
            preexec_fn=os.setsid,
        )
        deadline = t0 + startup_timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                tail = self.log_path.read_text(errors="replace")[-1200:]
                raise RuntimeError(f"[{self.engine}] exited prematurely (rc={self.proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/v1/models", timeout=3) as resp:
                    if resp.status == 200:
                        boot_s = round(time.time() - t0, 2)
                        log(f"[{self.engine}] healthy in {boot_s}s")
                        return boot_s
            except Exception:  # noqa: BLE001
                pass
            time.sleep(2.0)
        tail = self.log_path.read_text(errors="replace")[-1200:]
        self.stop()
        raise TimeoutError(f"[{self.engine}] failed to boot within {startup_timeout_s}s:\n{tail}")

    def scrape_metrics(self) -> dict[str, float]:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/metrics", timeout=3) as resp:
                return W.parse_prometheus_metrics(resp.read().decode("utf-8", errors="replace"))
        except Exception:  # noqa: BLE001
            return {}

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=20)
            except Exception:  # noqa: BLE001
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except Exception:  # noqa: BLE001
                    pass
        if self.log_fh is not None:
            try:
                self.log_fh.close()
            except Exception:  # noqa: BLE001
                pass
        # Wait briefly for GPU memory to fully release before launching next server
        time.sleep(4.0)


def build_server_cmd(
    engine: str,
    venvs: dict[str, Any],
    *,
    model: str,
    dtype_arg: str,
    port: int,
    max_model_len: int,
    mem_fraction: float,
    chunk_size: int,
    enable_prefix_cache: bool,
) -> tuple[list[str], dict[str, str]]:
    if engine == "vllm":
        cmd = [
            f"{venvs['venv_vllm']}/bin/vllm",
            "serve",
            model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--dtype",
            dtype_arg,
            "--max-model-len",
            str(max_model_len),
            "--gpu-memory-utilization",
            f"{mem_fraction:.2f}",
            "--max-num-batched-tokens",
            str(chunk_size),
            "--max-num-seqs",
            "64",
            "--enable-chunked-prefill",
            "--disable-log-requests",
        ]
        if enable_prefix_cache:
            cmd.append("--enable-prefix-caching")
        else:
            cmd.append("--no-enable-prefix-caching")
        return cmd, {"VLLM_USE_V1": "1"}

    if engine == "sglang":
        cmd = [
            f"{venvs['venv_sglang']}/bin/python",
            "-m",
            "sglang.launch_server",
            "--model-path",
            model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--dtype",
            dtype_arg,
            "--context-length",
            str(max_model_len),
            "--mem-fraction-static",
            f"{mem_fraction:.2f}",
            "--chunked-prefill-size",
            str(chunk_size),
            "--max-running-requests",
            "64",
            "--enable-metrics",
            "--log-level",
            "warning",
        ]
        if dtype_arg == "float16":
            # Turing (SM 7.5 / T4) requires triton attention backend cleanly in SGLang
            cmd += ["--attention-backend", "triton"]
        if not enable_prefix_cache:
            cmd.append("--disable-radix-cache")
        venv_bin = f"{venvs['venv_sglang']}/bin"
        return cmd, {"PATH": f"{venv_bin}:{os.environ.get('PATH', '')}"}

    raise ValueError(f"Unknown engine: {engine}")


# ---------------------------------------------------------------------------
# Async OpenAI SSE Streaming Client + Concurrent Metrics Polling
# ---------------------------------------------------------------------------

async def stream_one_request(
    session,
    url: str,
    model: str,
    spec: W.PromptSpec,
    sem: asyncio.Semaphore,
    capture_text: bool = False,
) -> tuple[W.RequestTelemetry, str]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": spec.prompt}],
        "max_tokens": spec.max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    async with sem:
        t0 = time.perf_counter()
        first_tok_t: float | None = None
        last_tok_t: float | None = None
        itls_ms: list[float] = []
        chunks_seen = 0
        prompt_tokens = 0
        output_tokens = 0
        text_parts: list[str] = []
        try:
            async with session.post(url, json=payload) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    return (
                        W.RequestTelemetry(spec.req_id, spec.wave, False, f"HTTP {resp.status}: {body[:160]}", 0, 0, 0.0, 0.0, 0.0, 0.0),
                        "",
                    )
                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    usage = obj.get("usage")
                    if isinstance(usage, dict):
                        if usage.get("prompt_tokens"):
                            prompt_tokens = int(usage["prompt_tokens"])
                        if usage.get("completion_tokens"):
                            output_tokens = int(usage["completion_tokens"])
                    choices = obj.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        content = delta.get("content")
                        if content:
                            now = time.perf_counter()
                            if first_tok_t is None:
                                first_tok_t = now
                            else:
                                itls_ms.append((now - last_tok_t) * 1e3)
                            last_tok_t = now
                            chunks_seen += 1
                            if capture_text:
                                text_parts.append(content)
            t_end = time.perf_counter()
            if output_tokens <= 0:
                output_tokens = chunks_seen
            ttft_s = (first_tok_t - t0) if first_tok_t is not None else (t_end - t0)
            total_s = t_end - t0
            decode_s = max(0.0, total_s - ttft_s)
            tpot_ms = (decode_s / max(1, output_tokens - 1)) * 1e3 if output_tokens > 1 else 0.0
            itl_p95 = W.percentile(itls_ms, 95) if itls_ms else tpot_ms
            return (
                W.RequestTelemetry(
                    req_id=spec.req_id,
                    wave=spec.wave,
                    ok=output_tokens > 0,
                    error=None if output_tokens > 0 else "zero_output_tokens",
                    prompt_tokens=prompt_tokens,
                    output_tokens=output_tokens,
                    ttft_s=ttft_s,
                    total_s=total_s,
                    tpot_ms=tpot_ms,
                    itl_p95_ms=itl_p95,
                ),
                "".join(text_parts),
            )
        except Exception as exc:  # noqa: BLE001
            return (
                W.RequestTelemetry(spec.req_id, spec.wave, False, f"{type(exc).__name__}:{str(exc)[:140]}", 0, 0, 0.0, 0.0, 0.0, 0.0),
                "",
            )


async def run_batch_async(
    server: ServingProcess,
    model: str,
    specs: list[W.PromptSpec],
    concurrency: int,
    hourly_usd: float,
    capture_text: bool = False,
) -> tuple[dict[str, Any], list[W.RequestTelemetry], dict[str, str]]:
    import aiohttp  # noqa: PLC0415

    url = f"http://127.0.0.1:{server.port}/v1/chat/completions"
    m_before = server.scrape_metrics()
    peak_kv = m_before.get("kv_usage_frac", 0.0)
    peak_waiting = m_before.get("num_waiting", 0.0)
    peak_running = m_before.get("num_running", 0.0)
    stop_flag = False

    async def _poll_metrics() -> None:
        nonlocal peak_kv, peak_waiting, peak_running
        while not stop_flag:
            m = server.scrape_metrics()
            peak_kv = max(peak_kv, m.get("kv_usage_frac", 0.0))
            peak_waiting = max(peak_waiting, m.get("num_waiting", 0.0))
            peak_running = max(peak_running, m.get("num_running", 0.0))
            await asyncio.sleep(0.5)

    timeout = aiohttp.ClientTimeout(total=300)
    sem = asyncio.Semaphore(concurrency)
    t0 = time.perf_counter()
    poll_task = asyncio.create_task(_poll_metrics())
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            tasks = [stream_one_request(session, url, model, s, sem, capture_text=capture_text) for s in specs]
            res_pairs = await asyncio.gather(*tasks)
    finally:
        stop_flag = True
        await poll_task
    wall_s = time.perf_counter() - t0
    m_after = server.scrape_metrics()

    recs = [p[0] for p in res_pairs]
    texts = {p[0].req_id: p[1] for p in res_pairs if capture_text}
    summary = W.summarize_requests(recs, wall_s=wall_s, hourly_usd=hourly_usd)

    # Prefix hit rate delta across this batch
    d_hits = m_after.get("prefix_cache_hits", 0.0) - m_before.get("prefix_cache_hits", 0.0)
    d_queries = m_after.get("prefix_cache_queries", 0.0) - m_before.get("prefix_cache_queries", 0.0)
    d_preempts = m_after.get("preemptions_total", 0.0) - m_before.get("preemptions_total", 0.0)
    hit_rate = (d_hits / d_queries) if d_queries > 0 else m_after.get("cache_hit_rate_gauge")

    summary["metrics"] = {
        "peak_kv_usage_pct": round(peak_kv * 100.0, 2),
        "peak_running_reqs": int(peak_running),
        "peak_waiting_reqs": int(peak_waiting),
        "delta_preemptions": round(d_preempts, 2),
        "delta_prefix_hits": round(d_hits, 1),
        "delta_prefix_queries": round(d_queries, 1),
        "prefix_hit_rate_pct": round(hit_rate * 100.0, 2) if hit_rate is not None else None,
        "end_kv_usage_pct": round(m_after.get("kv_usage_frac", 0.0) * 100.0, 2),
    }
    return summary, recs, texts


def run_engine_suite(
    engine: str,
    venvs: dict[str, Any],
    gpu_info: dict[str, Any],
    *,
    model: str,
    dtype_arg: str,
    max_model_len: int,
    mem_fraction: float,
    sat_mem_fraction: float,
    out_dir: Path,
    port: int,
) -> dict[str, Any]:
    """Run Exp 1 (prefix tree), Exp 2 (chunk Pareto), Exp 3 (KV saturation), and Canary for one engine."""
    hourly_usd = float(gpu_info["hourly_usd"])
    engine_res: dict[str, Any] = {
        "engine": engine, "model": model, "dtype": dtype_arg,
        "mem_fraction": mem_fraction, "sat_mem_fraction": sat_mem_fraction,
    }

    # --- EXP 1: Agentic Prefix Tree (RadixAttention vs Hash-Block APC) + Canary Parity ---
    cmd, env = build_server_cmd(
        engine, venvs, model=model, dtype_arg=dtype_arg, port=port, max_model_len=max_model_len,
        mem_fraction=mem_fraction, chunk_size=2048, enable_prefix_cache=True,
    )
    srv = ServingProcess(engine, cmd, port, out_dir / f"{engine}_exp1_tree.log", env)
    try:
        boot_s = srv.start()
        # Tiny 2-req warmup (not timed)
        warm = [W.PromptSpec("warm_0", 0, 0, 0, "Say OK.", 8)]
        asyncio.run(run_batch_async(srv, model, warm, concurrency=1, hourly_usd=hourly_usd))

        # Deterministic greedy canary check
        canary_specs = [
            W.PromptSpec(c["id"], 0, idx, 0, c["prompt"], c["max_tokens"])
            for idx, c in enumerate(W.CANARY_PROMPTS)
        ]
        _, _, canary_texts = asyncio.run(run_batch_async(srv, model, canary_specs, concurrency=1, hourly_usd=hourly_usd, capture_text=True))
        engine_res["canary_outputs"] = canary_texts

        # 2 repeated trials with strictly disjoint seeds
        tree_trials: list[dict[str, Any]] = []
        for trial_idx, seed in enumerate((101, 202)):
            specs = W.build_agentic_prefix_tree(seed=seed)
            wave_summaries: dict[str, Any] = {}
            all_recs: list[W.RequestTelemetry] = []
            t_trial0 = time.perf_counter()
            for wave_id in (0, 1, 2):
                w_specs = [s for s in specs if s.wave == wave_id]
                conc = 4 if wave_id == 0 else 8
                w_sum, w_recs, _ = asyncio.run(run_batch_async(srv, model, w_specs, concurrency=conc, hourly_usd=hourly_usd))
                wave_summaries[f"wave_{wave_id}"] = w_sum
                all_recs.extend(w_recs)
                log(
                    f"  [{engine}:exp1:t{trial_idx}:w{wave_id}] n={w_sum['n_ok']}/{w_sum['n_total']} "
                    f"ttft_p50={w_sum['ttft_p50_s']}s ttft_p95={w_sum['ttft_p95_s']}s "
                    f"tpot_p95={w_sum['tpot_p95_ms']}ms out_tps={w_sum['output_tok_per_s']} "
                    f"hit={w_sum['metrics']['prefix_hit_rate_pct']}%"
                )
            overall = W.summarize_requests(all_recs, wall_s=time.perf_counter() - t_trial0, hourly_usd=hourly_usd)
            tree_trials.append({"trial": trial_idx, "seed": seed, "overall": overall, "waves": wave_summaries})
        engine_res["exp1_prefix_tree"] = {"boot_s": boot_s, "trials": tree_trials}
    finally:
        srv.stop()

    # --- EXP 2: Chunked-Prefill vs Decode Interference Pareto Sweep ({512, 1024, 2048, 4096}) ---
    pareto_results: list[dict[str, Any]] = []
    for c_idx, chunk_sz in enumerate((512, 1024, 2048, 4096)):
        cmd, env = build_server_cmd(
            engine, venvs, model=model, dtype_arg=dtype_arg, port=port, max_model_len=max_model_len,
            mem_fraction=mem_fraction, chunk_size=chunk_sz, enable_prefix_cache=False,
        )
        srv = ServingProcess(engine, cmd, port, out_dir / f"{engine}_exp2_chunk{chunk_sz}.log", env)
        try:
            boot_s = srv.start()
            warm = [W.PromptSpec("warm_0", 0, 0, 0, "Say OK.", 8)]
            asyncio.run(run_batch_async(srv, model, warm, concurrency=1, hourly_usd=hourly_usd))

            specs = W.build_disjoint_prompts(
                seed=3000 + c_idx * 17, count=24, approx_prompt_tokens=2400, max_tokens=128, tag_prefix=f"pareto_b{chunk_sz}",
            )
            p_sum, _, _ = asyncio.run(run_batch_async(srv, model, specs, concurrency=16, hourly_usd=hourly_usd))
            p_sum["chunk_size"] = chunk_sz
            p_sum["boot_s"] = boot_s
            pareto_results.append(p_sum)
            log(
                f"  [{engine}:exp2:chunk={chunk_sz:4d}] ttft_p95={p_sum['ttft_p95_s']}s "
                f"tpot_p95={p_sum['tpot_p95_ms']}ms goodput={p_sum['slo_goodput_out_tok_s']} tok/s "
                f"out_tps={p_sum['output_tok_per_s']} $/1M_out={p_sum['usd_per_1m_output_tokens']}"
            )
        finally:
            srv.stop()
    engine_res["exp2_chunk_pareto"] = pareto_results

    # --- EXP 3: Tight-VRAM KV-Cache Saturation & Preemption Stress (c in {8, 16, 24, 32}) ---
    cmd, env = build_server_cmd(
        engine, venvs, model=model, dtype_arg=dtype_arg, port=port, max_model_len=max_model_len,
        mem_fraction=sat_mem_fraction, chunk_size=2048, enable_prefix_cache=False,
    )
    srv = ServingProcess(engine, cmd, port, out_dir / f"{engine}_exp3_saturation.log", env)
    sat_results: list[dict[str, Any]] = []
    try:
        boot_s = srv.start()
        warm = [W.PromptSpec("warm_0", 0, 0, 0, "Say OK.", 8)]
        asyncio.run(run_batch_async(srv, model, warm, concurrency=1, hourly_usd=hourly_usd))

        for s_idx, conc in enumerate((8, 16, 24, 32)):
            n_reqs = max(conc, 24)
            specs = W.build_disjoint_prompts(
                seed=5000 + s_idx * 37, count=n_reqs, approx_prompt_tokens=3200, max_tokens=160, tag_prefix=f"sat_c{conc}",
            )
            s_sum, _, _ = asyncio.run(run_batch_async(srv, model, specs, concurrency=conc, hourly_usd=hourly_usd))
            s_sum["concurrency"] = conc
            sat_results.append(s_sum)
            log(
                f"  [{engine}:exp3:c={conc:2d}] ok={s_sum['n_ok']}/{s_sum['n_total']} "
                f"kv_peak={s_sum['metrics']['peak_kv_usage_pct']}% wait_peak={s_sum['metrics']['peak_waiting_reqs']} "
                f"preempt={s_sum['metrics']['delta_preemptions']} ttft_p95={s_sum['ttft_p95_s']}s "
                f"tpot_p95={s_sum['tpot_p95_ms']}ms goodput={s_sum['slo_goodput_out_tok_s']} $/1M_out={s_sum['usd_per_1m_output_tokens']}"
            )
        engine_res["exp3_kv_saturation"] = {"boot_s": boot_s, "mem_fraction": sat_mem_fraction, "sweeps": sat_results}
    finally:
        srv.stop()

    return engine_res


def main() -> None:
    parser = argparse.ArgumentParser(description="Live-GPU vLLM V1 vs SGLang serving benchmark")
    parser.add_argument("--model", type=str, default="auto")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--engines", type=str, default="vllm,sglang")
    parser.add_argument("--existing-vllm-json", type=str, default=None)
    parser.add_argument("--existing-vllm-version", type=str, default=None)
    parser.add_argument("--work-dir", type=str, default="/content/sglang_vs_vllm")
    parser.add_argument("--out-dir", type=str, default="/content/sglang_vs_vllm/out")
    parser.add_argument("--port", type=int, default=8011)
    args = parser.parse_args()

    t0 = time.time()
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engines = tuple(e.strip() for e in args.engines.split(",") if e.strip())

    gpu_info = query_gpu_info()
    log(f"GPU: {gpu_info}")

    mem_gb = gpu_info["total_memory_gb"]
    is_turing = "T4" in gpu_info["gpu_name"].upper() or mem_gb < 18.0
    dtype_arg = "float16" if is_turing else "bfloat16"
    model = args.model
    if model == "auto":
        model = "Qwen/Qwen2.5-3B-Instruct" if mem_gb < 20.0 else "Qwen/Qwen2.5-7B-Instruct"

    if mem_gb >= 70.0:
        mem_frac, sat_frac = 0.84, 0.28  # ~22.4 GB total on 80 GB -> ~5.5 GB KV pool for 7B
    elif mem_gb >= 35.0:
        mem_frac, sat_frac = 0.84, 0.54  # ~21.6 GB total on 40 GB -> ~5.0 GB KV pool for 7B
    elif mem_gb >= 20.0:
        mem_frac, sat_frac = 0.84, 0.84  # ~20.2 GB total on 24 GB L4 -> ~4.5 GB KV pool for 7B
    else:
        mem_frac, sat_frac = 0.84, 0.58  # ~9.0 GB total on 15 GB T4 -> ~2.0 GB KV pool for 3B (~55K KV tok -> saturates at c=16-32!)

    log(f"Resolved model={model} dtype={dtype_arg} mem_frac={mem_frac} sat_frac={sat_frac} engines={engines}")
    venvs = setup_isolated_venvs(work_dir, engines=engines)

    # Pre-download HuggingFace weights once so boot timers reflect pure engine startup
    prefetch_py = f"{venvs['venv_vllm']}/bin/python" if "vllm" in engines else f"{venvs['venv_sglang']}/bin/python"
    log(f"Pre-fetching model weights for {model}...")
    subprocess.run(
        [
            prefetch_py,
            "-c",
            f"from huggingface_hub import snapshot_download; snapshot_download('{model}')",
        ],
        check=True,
    )

    if "vllm" in engines:
        vllm_res = run_engine_suite(
            "vllm", venvs, gpu_info, model=model, dtype_arg=dtype_arg, max_model_len=args.max_model_len,
            mem_fraction=mem_frac, sat_mem_fraction=sat_frac, out_dir=out_dir, port=args.port,
        )
        (out_dir / "vllm_results.json").write_text(json.dumps(vllm_res, indent=2) + "\n")
    elif args.existing_vllm_json and Path(args.existing_vllm_json).exists():
        vllm_res = json.loads(Path(args.existing_vllm_json).read_text())
        log(f"Loaded pre-existing vLLM results from {args.existing_vllm_json}")
    else:
        vllm_res = {}

    if "sglang" in engines:
        sglang_res = run_engine_suite(
            "sglang", venvs, gpu_info, model=model, dtype_arg=dtype_arg, max_model_len=args.max_model_len,
            mem_fraction=mem_frac, sat_mem_fraction=sat_frac, out_dir=out_dir, port=args.port + 1,
        )
        (out_dir / "sglang_results.json").write_text(json.dumps(sglang_res, indent=2) + "\n")
    else:
        sglang_res = {}

    # Canary greedy parity comparison across vLLM V1 vs SGLang
    v_can = vllm_res.get("canary_outputs", {})
    s_can = sglang_res.get("canary_outputs", {})
    canary_parity = []
    exact_matches = 0
    for c in W.CANARY_PROMPTS:
        cid = c["id"]
        vt = v_can.get(cid, "").strip()
        st = s_can.get(cid, "").strip()
        match = vt == st and len(vt) > 0
        exact_matches += int(match)
        canary_parity.append({"id": cid, "exact_match": match, "vllm": vt, "sglang": st})

    master = {
        "experiment": "sglang_vs_vllm_v1",
        "model": model,
        "dtype": dtype_arg,
        "max_model_len": args.max_model_len,
        "gpu": gpu_info,
        "versions": {
            "vllm": venvs["vllm_version"] or args.existing_vllm_version,
            "sglang": venvs["sglang_version"],
        },
        "canary_parity": {
            "exact_matches": exact_matches,
            "total": len(W.CANARY_PROMPTS),
            "details": canary_parity,
        },
        "vllm": vllm_res,
        "sglang": sglang_res,
        "total_wall_s": round(time.time() - t0, 2),
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "sglang_vs_vllm_master.json").write_text(json.dumps(master, indent=2) + "\n")
    log(f"COMPLETE in {master['total_wall_s']}s | canary exact={exact_matches}/{len(W.CANARY_PROMPTS)} -> {out_dir / 'sglang_vs_vllm_master.json'}")


if __name__ == "__main__":
    main()
