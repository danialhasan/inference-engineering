"""Detached Google Colab GPU orchestrator for sglang-vs-vllm serving benchmark.

Uses the verified `colab` CLI contract (`new`, `upload`, `download`, `exec -f`,
`stop`), launches detached via Python `subprocess.Popen(start_new_session=True)`,
polls both log-byte growth and live `nvidia-smi` GPU utilization, downloads all
JSON receipts, and guarantees VM teardown on exit.
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_CFG = "/tmp/colab-sglang-vllm.json"
DEFAULT_SESSION = "sglang-vllm-gpu"
REMOTE_ROOT = "/content/sglang_vs_vllm"
REMOTE_OUT = f"{REMOTE_ROOT}/out"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg: str) -> None:
    print(f"[sglang_vllm_colab {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_cu_balance(text: str) -> float | None:
    m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", text or "")
    return float(m.group(1)) if m else None


def is_capacity_error(text: str) -> bool:
    return bool(re.search(r"(\b503\b|Service Unavailable)", text or ""))


class DetachedColabRunner:
    def __init__(self, cfg: str = DEFAULT_CFG, session: str = DEFAULT_SESSION) -> None:
        self.cfg = cfg
        self.session = session
        self.colab = os.environ.get("COLAB_BIN", str(Path.home() / ".local" / "bin" / "colab"))
        self.gpu: str | None = None
        self.started = False
        self._stopped = False

    def cmd(self, *args: str, timeout: int = 180) -> tuple[int, str, str]:
        env = os.environ.copy()
        env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "0")
        env.setdefault("COLAB_CLI_RETRY_BACKOFF", "3")
        proc = subprocess.run([self.colab, "--config", self.cfg, *args], capture_output=True, text=True, timeout=timeout, env=env)
        return proc.returncode, proc.stdout, proc.stderr

    def usage_cu(self) -> float | None:
        rc, out, err = self.cmd("usage", timeout=60)
        return parse_cu_balance(out + "\n" + err) if rc == 0 else None

    def start(self, gpus: tuple[str, ...], acquire_rounds: int = 2, round_sleep_s: int = 20) -> str:
        atexit.register(self.stop)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda s, _f: (self.stop(), sys.exit(128 + s)))

        rejected: set[tuple[str, bool]] = set()
        for r in range(1, acquire_rounds + 1):
            for gpu in gpus:
                modes = (False,) if gpu.upper() in ("T4", "L4", "G4", "H100") else (False, True)
                for hm in modes:
                    if (gpu, hm) in rejected:
                        continue
                    label = f"{gpu} (high-mem)" if hm else f"{gpu} (standard)"
                    log(f"round {r}/{acquire_rounds}: requesting {label} session '{self.session}'")
                    args = ["new", "-s", self.session, "--gpu", gpu]
                    if hm:
                        args.append("--high-mem")
                    rc, out, err = self.cmd(*args, timeout=240)
                    if rc == 0:
                        self.gpu = gpu
                        self.started = True
                        log(f"allocated {label}")
                        return gpu
                    combined = out + "\n" + err
                    log(f"{label} failed (rc={rc}): {combined.strip()[-260:]}")
                    if not is_capacity_error(combined):
                        rejected.add((gpu, hm))
            if r < acquire_rounds:
                log(f"sleeping {round_sleep_s}s before next allocation round")
                time.sleep(round_sleep_s)
        raise RuntimeError(f"Could not allocate any GPU in {gpus} after {acquire_rounds} rounds")

    def exec_py(self, code: str, timeout: int = 45, retries: int = 3) -> str:
        with tempfile.NamedTemporaryFile("w", suffix=".py", prefix="sglv_py_", delete=False) as tf:
            tf.write(code)
            tmp_path = Path(tf.name)
        last_err = ""
        try:
            for attempt in range(1, retries + 1):
                try:
                    rc, out, err = self.cmd(
                        "exec", "-s", self.session, "--timeout", str(timeout), "-f", str(tmp_path),
                        timeout=timeout + 40,
                    )
                except subprocess.TimeoutExpired as exc:
                    rc, out, err = 124, "", str(exc)
                if rc == 0:
                    return out
                last_err = (out + "\n" + err)[-500:]
                if re.search(r"(404|401|not found)", last_err, re.I):
                    raise RuntimeError(f"Colab session lost: {last_err}")
                log(f"exec_py retry {attempt}/{retries} (rc={rc}): {last_err[-180:]}")
                if attempt < retries:
                    time.sleep(4)
            raise RuntimeError(f"exec_py failed after {retries} retries: {last_err}")
        finally:
            tmp_path.unlink(missing_ok=True)

    def upload(self, local: Path, remote: str) -> None:
        rc, out, err = self.cmd("upload", "-s", self.session, str(local), remote, timeout=240)
        if rc != 0:
            raise RuntimeError(f"upload {local} -> {remote} failed: {(out + err)[-500:]}")

    def download(self, remote: str, local: Path) -> None:
        local.parent.mkdir(parents=True, exist_ok=True)
        rc, out, err = self.cmd("download", "-s", self.session, remote, str(local), timeout=300)
        if rc != 0:
            raise RuntimeError(f"download {remote} -> {local} failed: {(out + err)[-500:]}")

    def stop(self) -> None:
        if self._stopped or not self.started:
            return
        self._stopped = True
        try:
            rc, out, err = self.cmd("stop", "-s", self.session, timeout=120)
            log(f"stopped session '{self.session}' (rc={rc}): {(out + err).strip()[-180:]}")
        except Exception as exc:  # noqa: BLE001
            log(f"warning stopping session '{self.session}': {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sglang-vs-vllm benchmark on live Colab GPU")
    parser.add_argument("--cfg", type=str, default=DEFAULT_CFG)
    parser.add_argument("--session", type=str, default=DEFAULT_SESSION)
    parser.add_argument("--gpus", type=str, default="H100,A100,L4,T4")
    parser.add_argument("--acquire-rounds", type=int, default=2)
    parser.add_argument("--model", type=str, default="auto")
    parser.add_argument("--engines", type=str, default="vllm,sglang")
    parser.add_argument("--existing-vllm-json", type=str, default=None)
    parser.add_argument("--existing-vllm-version", type=str, default=None)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--poll-s", type=int, default=35)
    parser.add_argument("--max-minutes", type=int, default=90)
    parser.add_argument("--out-dir", type=str, default=str(HERE / "results" / "live_run"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = DetachedColabRunner(cfg=args.cfg, session=args.session)
    cu_start = runner.usage_cu()
    log(f"start CU balance: {cu_start}")
    t0 = time.time()

    receipt: dict[str, object] = {
        "started_utc": utc_now(),
        "cu_start": cu_start,
        "requested_gpus": args.gpus.split(","),
        "model": args.model,
        "max_model_len": args.max_model_len,
    }

    try:
        gpu = runner.start(
            tuple(g.strip() for g in args.gpus.split(",") if g.strip()),
            acquire_rounds=args.acquire_rounds,
        )
        receipt["allocated_gpu"] = gpu

        info_out = runner.exec_py(
            "import os, subprocess\n"
            f"os.makedirs({REMOTE_ROOT!r}, exist_ok=True)\n"
            f"os.makedirs({REMOTE_OUT!r}, exist_ok=True)\n"
            "print(subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,compute_cap', '--format=csv,noheader'], text=True).strip())\n"
        )
        gpu_line = info_out.strip().splitlines()[-1] if info_out.strip() else "unknown"
        log(f"remote GPU: {gpu_line}")
        receipt["gpu_info"] = gpu_line

        for fname in ("workloads.py", "bench_sglang_vs_vllm_remote.py"):
            runner.upload(HERE / fname, f"{REMOTE_ROOT}/{fname}")
        remote_vllm_json = None
        if args.existing_vllm_json:
            remote_vllm_json = f"{REMOTE_ROOT}/existing_vllm_results.json"
            runner.upload(Path(args.existing_vllm_json), remote_vllm_json)
        log("uploaded workloads.py and bench_sglang_vs_vllm_remote.py")

        remote_log = f"{REMOTE_OUT}/bench_remote.log"
        remote_pid = f"{REMOTE_OUT}/bench_remote.pid"
        remote_rc = f"{REMOTE_OUT}/bench_remote.rc"
        script_args = [
            "--model", args.model,
            "--max-model-len", str(args.max_model_len),
            "--engines", args.engines,
            "--work-dir", REMOTE_ROOT,
            "--out-dir", REMOTE_OUT,
        ]
        if remote_vllm_json:
            script_args += ["--existing-vllm-json", remote_vllm_json]
        if args.existing_vllm_version:
            script_args += ["--existing-vllm-version", args.existing_vllm_version]
        launch_code = (
            "import os, shlex, subprocess\n"
            f"for p in ({remote_log!r}, {remote_pid!r}, {remote_rc!r}):\n"
            "    if os.path.exists(p): os.remove(p)\n"
            f"cmd = ['python3', '-u', {f'{REMOTE_ROOT}/bench_sglang_vs_vllm_remote.py'!r}] + {script_args!r}\n"
            f"sh = ' '.join(shlex.quote(c) for c in cmd) + f' > {remote_log} 2>&1; echo $? > {remote_rc}'\n"
            "proc = subprocess.Popen(['bash', '-c', sh], start_new_session=True)\n"
            f"open({remote_pid!r}, 'w').write(str(proc.pid))\n"
            "print('LAUNCHED_PID', proc.pid, flush=True)\n"
        )
        log(runner.exec_py(launch_code, timeout=30).strip())

        last_bytes = -1
        last_activity_ts = time.time()
        deadline = time.time() + args.max_minutes * 60
        offset = 0

        while time.time() < deadline:
            time.sleep(args.poll_s)
            poll_code = (
                "import json, os, subprocess\n"
                f"log_p, pid_p, rc_p, off = {remote_log!r}, {remote_pid!r}, {remote_rc!r}, {offset}\n"
                "pid = int(open(pid_p).read().strip()) if os.path.exists(pid_p) else -1\n"
                "alive = False\n"
                "if pid > 0:\n"
                "    try:\n"
                "        os.kill(pid, 0)\n"
                "        alive = True\n"
                "    except OSError:\n"
                "        alive = False\n"
                "rc = int(open(rc_p).read().strip()) if os.path.exists(rc_p) else None\n"
                "sz = os.path.getsize(log_p) if os.path.exists(log_p) else 0\n"
                "chunk = ''\n"
                "new_off = off\n"
                "if os.path.exists(log_p) and sz > off:\n"
                "    with open(log_p, 'rb') as f:\n"
                "        f.seek(off)\n"
                "        raw = f.read(65536)\n"
                "        new_off = off + len(raw)\n"
                "        chunk = raw.decode('utf-8', errors='replace')\n"
                "gpu_u, mem_u, mem_t = 0, 0, 0\n"
                "try:\n"
                "    g = subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'], text=True, timeout=5).strip().splitlines()[0]\n"
                "    gpu_u, mem_u, mem_t = [int(x.strip()) for x in g.split(',')]\n"
                "except Exception:\n"
                "    pass\n"
                "print('POLL_JSON ' + json.dumps({'alive': alive, 'rc': rc, 'bytes': sz, 'new_off': new_off, 'gpu_util': gpu_u, 'mem_used': mem_u, 'mem_total': mem_t, 'chunk': chunk}))\n"
            )
            p_out = runner.exec_py(poll_code, timeout=30)
            payload = None
            for ln in reversed(p_out.splitlines()):
                if ln.startswith("POLL_JSON "):
                    payload = json.loads(ln[len("POLL_JSON ") :])
                    break
            if payload is None:
                log(f"unexpected poll output: {p_out[-200:]}")
                continue
            if payload["chunk"]:
                for cl in payload["chunk"].splitlines():
                    print(f"  [remote] {cl}", flush=True)
            offset = int(payload["new_off"])
            sz = int(payload["bytes"])
            gpu_util = int(payload["gpu_util"])
            log(f"status alive={payload['alive']} rc={payload['rc']} bytes={sz} gpu={gpu_util}% mem={payload['mem_used']}/{payload['mem_total']}MiB")

            if sz > last_bytes or gpu_util > 0:
                last_bytes = max(last_bytes, sz)
                last_activity_ts = time.time()

            if payload["rc"] is not None:
                log(f"remote job finished with exit code {payload['rc']}")
                receipt["remote_rc"] = payload["rc"]
                break

            if time.time() - last_activity_ts > 15 * 60:
                raise RuntimeError("Stall detected: both log bytes frozen and GPU util == 0% for >15 minutes")

        tar_remote = f"{REMOTE_ROOT}/receipts.tar.gz"
        runner.exec_py(
            "import subprocess\n"
            f"subprocess.run(['tar', '-czf', {tar_remote!r}, '-C', {REMOTE_OUT!r}, '.'], check=True)\n"
            "print('TAR_OK')\n",
            timeout=120,
        )
        tar_local = out_dir / "receipts.tar.gz"
        runner.download(tar_remote, tar_local)
        subprocess.run(["tar", "-xzf", str(tar_local), "-C", str(out_dir)], check=True)
        tar_local.unlink(missing_ok=True)
        log(f"downloaded receipts to {out_dir}")

    finally:
        runner.stop()
        cu_end = runner.usage_cu()
        receipt["cu_end"] = cu_end
        if isinstance(cu_start, float) and isinstance(cu_end, float):
            receipt["cu_spent"] = round(cu_start - cu_end, 3)
        receipt["wall_s"] = round(time.time() - t0, 2)
        receipt["ended_utc"] = utc_now()
        (out_dir / "colab_run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        log(f"finished | CU spent={receipt.get('cu_spent')} | remaining={cu_end} | wall={receipt['wall_s']}s")


if __name__ == "__main__":
    main()
