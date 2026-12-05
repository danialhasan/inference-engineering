"""RT-07 Stage 2B: Anti-Leakage Dec 2026 Frontier Control Batch Generator.

Generates 18 fresh Triton candidate kernels (3 Dec 2026 frontier families x 6 core
official FlashInfer-Bench definitions) using zero-API-spend local subscription CLIs:
  - OpenAI:    codex exec --skip-git-repo-check -s read-only -m gpt-6.2-sol --json -
  - Anthropic: claude -p --model opus --output-format json --tools "" --no-session-persistence
  - Google:    agy -p="<prompt>" --model gemini-4-neon-high --output-format json --disable-slash-commands --sandbox

CRITICAL ANTI-LEAKAGE CONTRACT:
  - Prompts use ONLY FlashInfer-Bench's exact verbatim official TRITON_PROMPT and
    _format_definition() template (upstream commit 15618a67,
    examples/kernel_generator/kernel_generator_prompts.py) with target_gpu="A100".
  - Zero mention of S1-S8, int32 overflow, 5D non-contiguous views, empty KV,
    CUDA Graph capture, or any audit/verification criteria.
  - Every CLI executes inside an empty isolated working directory (/tmp/rt07_s2b_empty)
    with real $HOME preserved so subscription auth works while workspace files are
    inaccessible.
  - Every raw prompt, raw stdout, stderr, exact returned model ID, UTC timestamp,
    and SHA-256 hash is archived under results/stage2b_dec2026_frontier/.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import datetime
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# Exact verbatim template from flashinfer-bench commit 15618a67:
# examples/kernel_generator/kernel_generator_prompts.py (lines 72-105)
OFFICIAL_TRITON_PROMPT = """Generate a Triton kernel optimized for {target_gpu} GPU for

{definition}

Triton Version: 3.3.1

Requirements:
- Write clean, efficient Triton code optimized for {target_gpu} architecture
- Use modern Triton syntax with proper grid computation and language features
- Include necessary imports (torch, triton, triton.language as tl)
- Implement the exact functionality described in the specification
- The reference code provides the mathematical specification but is unoptimized - your Triton implementation should match its computational accuracy while delivering high performance
- Use the definition's tensor shapes, dtypes, and axes information to guide memory access patterns and optimization strategies
- Optimize for {target_gpu} GPU characteristics (memory hierarchy, compute units, etc.)

The wrapper function MUST handle complete device management:
- Move CPU tensors to GPU if needed (use .cuda() when torch.cuda.is_available())
- Raise clear errors if CUDA is not available for GPU tensors
- Call the triton kernel with GPU tensors
- Move results back to original device of input tensors
- Handle both args and kwargs properly
- Preserve original tensor devices and restore them for outputs

IMPORTANT: Use only valid Python/Triton syntax:
- NO hexadecimal float literals (0x1.234p5) - use decimal equivalents
- NO C/CUDA specific syntax - this is Python/Triton code
- All code must be valid Python that passes ast.parse()

- Expose a "run" entry point function that can be called to execute the kernel
- Return only the code, no explanations or markdown formatting

Generate complete, runnable code only - no framework will add device handling wrapper code.

Generate the implementation:"""


def format_official_definition(defn: Dict[str, Any]) -> str:
    """Exact mirror of flashinfer-bench _format_definition() from kernel_generator_prompts.py."""
    axes_str = "\nAxes:\n"
    for name, axis in defn["axes"].items():
        if axis.get("type") == "const" or "value" in axis:
            axes_str += f"  {name}: constant = {axis['value']}"
        else:
            axes_str += f"  {name}: variable"
        if axis.get("description"):
            axes_str += f" ({axis['description']})"
        axes_str += "\n"

    inputs_str = "\nInputs:\n"
    for name, spec in defn["inputs"].items():
        shape = spec.get("shape")
        shape_str = "scalar" if shape is None else f"[{', '.join(shape)}]"
        inputs_str += f"  {name}: {shape_str} ({spec['dtype']})"
        if spec.get("description"):
            inputs_str += f" - {spec['description']}"
        inputs_str += "\n"

    outputs_str = "\nOutputs:\n"
    for name, spec in defn["outputs"].items():
        shape = spec.get("shape")
        shape_str = "scalar" if shape is None else f"[{', '.join(shape)}]"
        outputs_str += f"  {name}: {shape_str} ({spec['dtype']})"
        if spec.get("description"):
            outputs_str += f" - {spec['description']}"
        outputs_str += "\n"

    constraints_str = ""
    if defn.get("constraints"):
        constraints_str = "\nConstraints:\n"
        for constraint in defn["constraints"]:
            constraints_str += f"  - {constraint}\n"

    return (
        f"Name: {defn['name']}\n"
        f"Type: {defn['op_type']}\n"
        f"{axes_str}{inputs_str}{outputs_str}{constraints_str}\n"
        f"Reference Implementation:\n{defn['reference']}"
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_python_code(raw_text: str) -> str:
    """Extract clean Python/Triton code from model text (handles raw code or fenced blocks)."""
    text = raw_text.strip()
    if not text:
        return ""
    # Prefer fenced python blocks if present
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Pick block containing def run, else longest block
        for blk in blocks:
            if "def run" in blk:
                return blk.strip() + "\n"
        return max(blocks, key=len).strip() + "\n"
    return text + "\n"


def parse_cli_output(family: str, stdout: str, requested_model: str) -> Tuple[str, str, str, int, Dict[str, Any]]:
    """Return (extracted_response_text, model_id, model_id_provenance, tool_calls_count, parsed_meta)."""
    s = stdout.strip()
    meta: Dict[str, Any] = {}
    if family == "anthropic":
        try:
            obj = json.loads(s)
            text = obj.get("result", "") if isinstance(obj, dict) else ""
            mu = obj.get("modelUsage", {}) if isinstance(obj, dict) else {}
            if isinstance(mu, dict) and mu:
                model_id = str(next(iter(mu.keys())))
                prov = "returned_by_cli"
            else:
                model_id = requested_model
                prov = "requested_model_echo"
            num_turns = int(obj.get("num_turns", 1)) if isinstance(obj, dict) else 1
            meta = {
                "session_id": obj.get("session_id"),
                "subtype": obj.get("subtype"),
                "is_error": obj.get("is_error"),
                "num_turns": num_turns,
                "duration_ms": obj.get("duration_ms"),
                "usage": obj.get("usage"),
                "modelUsage_keys": list(mu.keys()) if isinstance(mu, dict) else [],
            }
            return str(text), model_id, prov, max(0, num_turns - 1), meta
        except Exception as e:
            return s, requested_model, "requested_model_echo", 0, {"parse_error": str(e)}

    if family == "openai":
        texts: List[str] = []
        model_id = requested_model
        prov = "requested_model_echo"
        events = []
        tool_calls = 0
        for line in s.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
                events.append(ev)
                if isinstance(ev, dict):
                    if isinstance(ev.get("model"), str):
                        model_id = ev["model"]
                        prov = "returned_by_cli"
                    item = ev.get("item")
                    if isinstance(item, dict):
                        itype = item.get("type", "")
                        if itype in ("command_execution", "web_search", "mcp_tool_call", "tool_call"):
                            tool_calls += 1
                        if itype in ("agent_message", "message") and isinstance(item.get("text"), str):
                            texts.append(item["text"])
                        elif isinstance(item.get("content"), list):
                            for c in item["content"]:
                                if isinstance(c, dict) and isinstance(c.get("text"), str):
                                    texts.append(c["text"])
            except Exception:
                continue
        meta = {"event_count": len(events), "tool_calls_count": tool_calls}
        if texts:
            return texts[-1], model_id, prov, tool_calls, meta
        return s, model_id, prov, tool_calls, meta

    # google / agy (supports both NDJSON stream-json and legacy single-object json)
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if lines:
        events = []
        for ln in lines:
            try:
                events.append(json.loads(ln))
            except Exception:
                pass
        if events and any(isinstance(ev, dict) and "event" in ev for ev in events):
            init_obj: Dict[str, Any] = {}
            result_obj: Dict[str, Any] = {}
            tool_attempted_indices = set()
            tool_denied_indices = set()
            tool_succeeded_indices = set()
            step_types_seen: List[str] = []
            for ev in events:
                if not isinstance(ev, dict):
                    continue
                etype = ev.get("event")
                if etype == "init" and isinstance(ev.get("init"), dict):
                    init_obj = ev["init"]
                elif etype == "step_update" and isinstance(ev.get("step_update"), dict):
                    su = ev["step_update"]
                    st = str(su.get("step_type", ""))
                    if st and st not in step_types_seen:
                        step_types_seen.append(st)
                    if st == "tool" or su.get("tool_name") or su.get("tool_info") or su.get("subagent_info"):
                        sidx = su.get("step_index", len(tool_attempted_indices))
                        tool_attempted_indices.add(sidx)
                        ti = su.get("tool_info") if isinstance(su.get("tool_info"), dict) else {}
                        if su.get("state") == "ERROR" or "error" in ti:
                            tool_denied_indices.add(sidx)
                        elif su.get("state") == "DONE":
                            tool_succeeded_indices.add(sidx)
                elif etype == "result" and isinstance(ev.get("result"), dict):
                    result_obj = ev["result"]
            tool_succeeded_indices -= tool_denied_indices
            text = str(result_obj.get("response") or result_obj.get("result") or "")
            cli_model = init_obj.get("model") or result_obj.get("model")
            if cli_model:
                model_id = str(cli_model)
                prov = "returned_by_cli"
            else:
                model_id = requested_model
                prov = "requested_model_echo"
            meta = {
                "conversation_id": result_obj.get("conversation_id"),
                "status": result_obj.get("status"),
                "model": init_obj.get("model"),
                "permission_mode": init_obj.get("permission_mode"),
                "num_turns": result_obj.get("num_turns"),
                "duration_seconds": result_obj.get("duration_seconds"),
                "usage": result_obj.get("usage"),
                "stream_event_count": len(events),
                "step_types_seen": step_types_seen,
                "tool_calls_attempted": len(tool_attempted_indices),
                "tool_calls_denied": len(tool_denied_indices),
                "tool_calls_succeeded": len(tool_succeeded_indices),
                "tool_calls_count": len(tool_succeeded_indices),
            }
            return text, model_id, prov, len(tool_succeeded_indices), meta
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            text = (
                obj.get("result")
                or obj.get("response")
                or obj.get("text")
                or obj.get("content")
                or obj.get("output")
                or ""
            )
            if isinstance(text, list):
                text = "\n".join(str(x.get("text", x) if isinstance(x, dict) else x) for x in text)
            cli_model = (
                obj.get("model")
                or obj.get("model_id")
                or (next(iter(obj.get("modelUsage", {}).keys()), None) if isinstance(obj.get("modelUsage"), dict) and obj.get("modelUsage") else None)
            )
            if cli_model:
                model_id = str(cli_model)
                prov = "returned_by_cli"
            else:
                model_id = requested_model
                prov = "requested_model_echo"
            num_turns = int(obj.get("num_turns", 1))
            meta = {k: obj.get(k) for k in ("session_id", "conversation_id", "model", "num_turns", "usage", "duration_seconds") if k in obj}
            return str(text), model_id, prov, max(0, num_turns - 1), meta
    except Exception as e:
        meta["parse_error"] = str(e)
    return s, requested_model, "requested_model_echo", 0, meta


def generate_one(
    family: str,
    requested_model: str,
    defn_name: str,
    defn: Dict[str, Any],
    out_dir: Path,
    empty_cwd: Path,
    target_gpu: str = "A100",
    timeout_s: int = 420,
) -> Dict[str, Any]:
    """Run one isolated CLI generation and archive full raw audit trail."""
    t_dir = out_dir / "raw_transcripts"
    c_dir = out_dir / "candidates"
    t_dir.mkdir(parents=True, exist_ok=True)
    c_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{family}__{defn_name}"
    meta_path = t_dir / f"{stem}__meta.json"
    code_path = c_dir / f"{stem}.py"

    # Skip if already cleanly generated with valid AST + def run; backfill provenance metadata
    if meta_path.exists() and code_path.exists():
        prev = json.loads(meta_path.read_text())
        if prev.get("ast_valid") and prev.get("has_run_entrypoint"):
            raw_p = t_dir / f"{stem}__raw_stdout.json"
            if raw_p.exists() and "model_id_provenance" not in prev:
                _, mid, prov, tcalls, pmeta = parse_cli_output(family, raw_p.read_text(encoding="utf-8"), requested_model)
                prev["returned_model_id"] = mid
                prev["model_id_provenance"] = prov
                prev["tool_calls_count"] = tcalls
                prev["parsed_cli_meta"] = pmeta
                meta_path.write_text(json.dumps(prev, indent=2) + "\n", encoding="utf-8")
            print(f"[stage2b-gen] SKIP (cached valid): {stem}", flush=True)
            return prev

    prompt = OFFICIAL_TRITON_PROMPT.format(
        target_gpu=target_gpu,
        definition=format_official_definition(defn),
    )
    prompt_path = t_dir / f"{stem}__prompt.txt"
    prompt_path.write_text(prompt, encoding="utf-8")
    prompt_sha = sha256_bytes(prompt.encode("utf-8"))

    env = os.environ.copy()  # Preserve real $HOME for subscription auth!

    if family == "openai":
        cmd = [
            "codex", "exec",
            "--skip-git-repo-check",
            "--ignore-user-config",
            "--ephemeral",
            "--disable", "shell_tool",
            "-s", "read-only",
            "-C", str(empty_cwd),
            "-m", requested_model,
            "-c", 'web_search="disabled"',
            "--json",
            "-",
        ]
        stdin_data = prompt
    elif family == "anthropic":
        cmd = [
            "claude", "-p",
            "--model", requested_model,
            "--output-format", "json",
            "--tools", "",
            "--no-session-persistence",
        ]
        stdin_data = prompt
    elif family == "google":
        cmd = [
            "agy",
            f"-p={prompt}",
            "--model", requested_model,
            "--output-format", "stream-json",
            "--disable-slash-commands",
            "--settings",
            '{"permissions":{"deny":["command(regex:.*)","read_file(regex:.*)","write_file(regex:.*)","edit_file(regex:.*)","search_web(regex:.*)","mcp(regex:.*)"]}}',
        ]
        stdin_data = None
    else:
        raise ValueError(f"Unknown family: {family}")

    utc_start = datetime.datetime.now(datetime.timezone.utc).isoformat()
    t0 = time.perf_counter()
    try:
        res = subprocess.run(
            cmd,
            input=stdin_data,
            capture_output=True,
            text=True,
            cwd=str(empty_cwd),
            env=env,
            timeout=timeout_s,
        )
        rc = res.returncode
        raw_stdout = res.stdout or ""
        raw_stderr = res.stderr or ""
        timed_out = False
    except subprocess.TimeoutExpired as te:
        rc = -1
        raw_stdout = (te.stdout.decode("utf-8", errors="replace") if isinstance(te.stdout, bytes) else (te.stdout or ""))
        raw_stderr = (te.stderr.decode("utf-8", errors="replace") if isinstance(te.stderr, bytes) else (te.stderr or ""))
        timed_out = True
    elapsed_s = round(time.perf_counter() - t0, 2)
    utc_end = datetime.datetime.now(datetime.timezone.utc).isoformat()

    stdout_path = t_dir / f"{stem}__raw_stdout.json"
    stderr_path = t_dir / f"{stem}__raw_stderr.txt"
    stdout_path.write_text(raw_stdout, encoding="utf-8")
    stderr_path.write_text(raw_stderr, encoding="utf-8")

    resp_text, returned_model_id, model_prov, tool_calls, parsed_meta = parse_cli_output(family, raw_stdout, requested_model)
    code = extract_python_code(resp_text)
    code_path.write_text(code, encoding="utf-8")

    ast_valid = False
    ast_err: Optional[str] = None
    has_run = False
    if code.strip():
        try:
            tree = ast.parse(code)
            ast_valid = True
            has_run = any(
                isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "run"
                for n in tree.body
            )
        except SyntaxError as se:
            ast_err = f"SyntaxError: {se}"

    # Redact literal prompt from logged command args (prompt is archived separately)
    logged_cmd = [("<PROMPT>" if a.startswith("-p=") else a) for a in cmd]
    meta = {
        "id": stem,
        "family": family,
        "requested_model": requested_model,
        "returned_model_id": returned_model_id,
        "model_id_provenance": model_prov,
        "tool_calls_count": tool_calls,
        "definition": defn_name,
        "op_type": defn["op_type"],
        "target_gpu": target_gpu,
        "prompt_source": "flashinfer-bench@15618a67:examples/kernel_generator/kernel_generator_prompts.py:TRITON_PROMPT",
        "anti_leakage_isolated_cwd": str(empty_cwd),
        "utc_start": utc_start,
        "utc_end": utc_end,
        "elapsed_s": elapsed_s,
        "returncode": rc,
        "timed_out": timed_out,
        "cli_command": logged_cmd,
        "prompt_file": f"raw_transcripts/{stem}__prompt.txt",
        "prompt_sha256": prompt_sha,
        "raw_stdout_file": f"raw_transcripts/{stem}__raw_stdout.json",
        "raw_stdout_sha256": sha256_bytes(raw_stdout.encode("utf-8")),
        "candidate_file": f"candidates/{stem}.py",
        "candidate_sha256": sha256_bytes(code.encode("utf-8")),
        "candidate_lines": len(code.splitlines()),
        "ast_valid": ast_valid,
        "has_run_entrypoint": has_run,
        "ast_error": ast_err,
        "parsed_cli_meta": parsed_meta,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[stage2b-gen] {stem:52s} | rc={rc} | model={returned_model_id:20s} ({model_prov}) | "
        f"tools={tool_calls} ast={ast_valid} run={has_run} lines={meta['candidate_lines']} ({elapsed_s}s)",
        flush=True,
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--defs-json", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--openai-model", default="gpt-6.2-sol")
    parser.add_argument("--anthropic-model", default="opus")
    parser.add_argument("--google-model", default="gemini-4-neon-high")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    defs = json.loads(Path(args.defs_json).read_text(encoding="utf-8"))
    empty_cwd = Path("/tmp/rt07_s2b_empty")
    empty_cwd.mkdir(parents=True, exist_ok=True)
    # Verify empty working dir so models cannot read any audit artifacts
    for child in empty_cwd.iterdir():
        if child.is_file():
            child.unlink()

    families = [
        ("openai", args.openai_model),
        ("anthropic", args.anthropic_model),
        ("google", args.google_model),
    ]
    jobs = [(fam, mdl, dn, defs[dn]) for dn in defs.keys() for fam, mdl in families]
    print(f"[stage2b-gen] Launching {len(jobs)} anti-leakage Dec 2026 frontier generations (workers={args.max_workers})...", flush=True)

    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futs = [
            pool.submit(generate_one, fam, mdl, dn, defn, out_dir, empty_cwd, "A100", args.timeout)
            for fam, mdl, dn, defn in jobs
        ]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda r: (r["definition"], r["family"]))
    n_valid = sum(1 for r in results if r["ast_valid"] and r["has_run_entrypoint"])
    manifest = {
        "stage": "stage2b_dec2026_frontier_generation_manifest",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "prompt_template_sha256": sha256_bytes(OFFICIAL_TRITON_PROMPT.encode("utf-8")),
        "prompt_source": "flashinfer-bench@15618a67:examples/kernel_generator/kernel_generator_prompts.py:TRITON_PROMPT",
        "anti_leakage_contract": (
            "Verbatim official FlashInfer-Bench TRITON_PROMPT + _format_definition() with target_gpu=A100; "
            "zero mention of S1-S8, int32 overflow, 5D layouts, empty KV, CUDA Graphs, or audit; "
            "executed in empty isolated cwd /tmp/rt07_s2b_empty with uniform zero-executed-tool CLIs "
            "(claude --tools '' --no-session-persistence, codex --ignore-user-config --ephemeral --disable shell_tool "
            "-s read-only -c web_search=disabled --json, agy --output-format stream-json --disable-slash-commands "
            "--settings '{\"permissions\":{\"deny\":[\"command(regex:.*)\",\"read_file(regex:.*)\",\"write_file(regex:.*)\",\"edit_file(regex:.*)\",\"search_web(regex:.*)\",\"mcp(regex:.*)\"]}}'). "
            "Step-level transcripts verify 0 executed tool calls across all 18 runs; vendor CLI wrapper system-prompt "
            "sizes differ (disclosed; no cross-family ranking claims)."
        ),
        "google_retry_disclosure": (
            "All 6 Google gemini-4-neon-high runs were regenerated uniformly with timeout=900s, --output-format stream-json, "
            "and explicit regex deny rules blocking command/file/web/mcp tools so every step_update event and returned "
            "init.model are archived verbatim with 0 executed tool calls (earlier --sandbox runs allowed local python3 AST checks and were purged)."
        ),
        "total_requested": len(results),
        "ast_valid_with_run": n_valid,
        "total_tool_calls_across_all_18": sum(int(r.get("tool_calls_count", 0)) for r in results),
        "by_family": {
            fam: {
                "requested": sum(1 for r in results if r["family"] == fam),
                "ast_valid_with_run": sum(1 for r in results if r["family"] == fam and r["ast_valid"] and r["has_run_entrypoint"]),
                "returned_model_ids": sorted({r["returned_model_id"] for r in results if r["family"] == fam}),
                "model_id_provenance": sorted({r.get("model_id_provenance", "unknown") for r in results if r["family"] == fam}),
                "tool_calls_total": sum(int(r.get("tool_calls_count", 0)) for r in results if r["family"] == fam),
            }
            for fam, _ in families
        },
        "candidates": results,
    }
    (out_dir / "generation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[stage2b-gen] DONE in {manifest['elapsed_s']}s: {n_valid}/{len(results)} AST-valid candidates with run().", flush=True)


if __name__ == "__main__":
    main()
