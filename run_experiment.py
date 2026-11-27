"""Fixed experiment entry point for Evolution Strategies at Scale on Colab G4.

Reads config.json, ensures the Colab G4 session & vLLM nightly venv are ready,
uploads the immutable experiment snapshot, launches remote_es detached on Colab
(immune to Colab's ~55-min SSH WebSocket proxy expiry), tails remote.log from
exact byte offsets with automatic SSH ControlMaster reconnect and unified
monotonic ::orx:: timestamps, and pulls compact artifacts back locally.
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import orx_run as orx
from es_lab.colab_runner import ColabESRunner

ARTIFACTS_ROOT = Path("/Users/danialhasan/.local/share/openresearch/files/inference-engineering")

_REMOTE_TAILER_PY = r"""
import os, sys, time
log_path, exit_path, pid_path, offset = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
deadline = time.monotonic() + 30.0
while not os.path.exists(log_path) and time.monotonic() < deadline:
    time.sleep(0.2)
with open(log_path, "rb") as f:
    f.seek(offset)
    while True:
        chunk = f.read(65536)
        if chunk:
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
            continue
        if os.path.exists(exit_path):
            rest = f.read()
            if rest:
                sys.stdout.buffer.write(rest)
                sys.stdout.buffer.flush()
            break
        if os.path.exists(pid_path):
            try:
                pid = int(open(pid_path).read().strip() or "0")
                if pid > 0:
                    os.kill(pid, 0)
            except ProcessLookupError:
                if not os.path.exists(exit_path):
                    time.sleep(0.5)
                    rest = f.read()
                    if rest:
                        sys.stdout.buffer.write(rest)
                        sys.stdout.buffer.flush()
                    break
            except Exception:
                pass
        time.sleep(0.5)
"""


def _emit_line(line: str, t_origin: float) -> None:
    if line.startswith("::orx:: "):
        try:
            payload = json.loads(line[8:])
            payload["t"] = round(time.monotonic() - t_origin, 3)
            sys.stdout.write(f"::orx:: {json.dumps(payload, separators=(',', ':'))}\n")
            sys.stdout.flush()
            return
        except Exception:
            pass
    sys.stdout.write(line)
    sys.stdout.flush()


def _launch_and_follow_remote(
    runner: ColabESRunner,
    remote_dir: str,
    remote_out: str,
    t_origin: float,
) -> int:
    """Launch remote_es detached on Colab and stream its log with auto-reconnect."""
    runner.ensure_tunnel()

    env_lines = [
        "export PYTHONUNBUFFERED=1",
        "export VLLM_ENABLE_V1_MULTIPROCESSING=0",
        f"export PYTHONPATH={shlex.quote(remote_dir)}/src:{shlex.quote(remote_dir)}",
        "export HF_HUB_CACHE=/content/hf_cache",
        "export TORCHINDUCTOR_CACHE_DIR=/content/cache/inductor",
        "export VLLM_CACHE_ROOT=/content/cache/vllm",
        "export FLASHINFER_WORKSPACE_BASE=/content/cache/flashinfer",
    ]
    env_block = "\n".join(env_lines)
    log_path = f"{remote_dir}/remote.log"
    exit_path = f"{remote_dir}/remote.exit"
    pid_path = f"{remote_dir}/remote.pid"
    tailer_path = f"{remote_dir}/_tailer.py"

    # Launch detached in its own session (setsid) so SSH disconnects never kill training.
    launch_script = f"""
set -euo pipefail
mkdir -p /content/hf_cache /content/cache/inductor /content/cache/vllm /content/cache/flashinfer {shlex.quote(remote_out)}
rm -f {shlex.quote(exit_path)} {shlex.quote(pid_path)}
: > {shlex.quote(log_path)}

cat > {shlex.quote(tailer_path)} << 'PYEOF'
{_REMOTE_TAILER_PY}
PYEOF

cat > {shlex.quote(remote_dir)}/launch.sh << 'SHEOF'
#!/usr/bin/env bash
set -uo pipefail
{env_block}
cd {shlex.quote(remote_dir)}
{shlex.quote(runner.remote_venv)}/bin/python -u -m es_lab.remote_es \
  --config config.json --out-dir {shlex.quote(remote_out)} >> {shlex.quote(log_path)} 2>&1
rc=$?
echo "$rc" > {shlex.quote(exit_path)}
exit "$rc"
SHEOF
chmod +x {shlex.quote(remote_dir)}/launch.sh
setsid {shlex.quote(remote_dir)}/launch.sh </dev/null >/dev/null 2>&1 &
echo $! > {shlex.quote(pid_path)}
echo "DETACHED_PID=$(cat {shlex.quote(pid_path)})"
"""
    out = runner.run_remote(launch_script, timeout=60).strip()
    print(f"[colab] {out}", flush=True)

    # Register clean cancellation handler so `orx exp cancel` stops the remote GPU job too.
    def _cancel_remote(signum: int, _frame: Any) -> None:
        print(f"[colab] Received signal {signum}; terminating remote GPU job...", flush=True)
        try:
            runner.run_remote(
                f"if [ -f {shlex.quote(pid_path)} ]; then "
                f"PID=$(cat {shlex.quote(pid_path)} || true); "
                f"if [ -n \"$PID\" ]; then kill -TERM -- -\"$PID\" 2>/dev/null || kill -TERM \"$PID\" 2>/dev/null || true; fi; "
                f"fi",
                timeout=30,
            )
        except Exception:
            pass
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, _cancel_remote)
    signal.signal(signal.SIGINT, _cancel_remote)

    byte_offset = 0
    line_buf = b""
    consecutive_errors = 0

    while True:
        try:
            runner.ensure_tunnel()
            tail_cmd = (
                f"python3 -u {shlex.quote(tailer_path)} "
                f"{shlex.quote(log_path)} {shlex.quote(exit_path)} {shlex.quote(pid_path)} {byte_offset}"
            )
            proc = subprocess.Popen(
                [*runner._ssh_base(), "root@colab", tail_cmd],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            assert proc.stdout is not None
            while True:
                chunk = proc.stdout.read1(8192)  # type: ignore[attr-defined]
                if not chunk:
                    break
                byte_offset += len(chunk)
                line_buf += chunk
                while b"\n" in line_buf:
                    raw_line, line_buf = line_buf.split(b"\n", 1)
                    _emit_line(raw_line.decode("utf-8", "replace") + "\n", t_origin)
                consecutive_errors = 0
            rc_ssh = proc.wait()
            stderr_txt = proc.stderr.read().decode("utf-8", "replace").strip() if proc.stderr else ""
        except Exception as exc:
            rc_ssh = 255
            stderr_txt = str(exc)

        # Check if remote job has finished (written remote.exit)
        try:
            if rc_ssh != 0:
                print(
                    f"[colab] SSH stream closed (rc={rc_ssh}) at byte {byte_offset}; "
                    f"reconnecting to detached job... ({stderr_txt[:160]})",
                    flush=True,
                )
                runner.close_tunnel()
                time.sleep(2)
            runner.ensure_tunnel()
            status = runner.run_remote(
                f"if [ -f {shlex.quote(exit_path)} ]; then echo DONE:$(cat {shlex.quote(exit_path)}); "
                f"elif [ -f {shlex.quote(pid_path)} ] && kill -0 $(cat {shlex.quote(pid_path)}) 2>/dev/null; then echo RUNNING; "
                f"else echo GONE; fi",
                timeout=60,
            ).strip()
        except Exception as exc:
            consecutive_errors += 1
            print(
                f"[colab] Reconnect attempt {consecutive_errors} failed: {exc}",
                flush=True,
            )
            if consecutive_errors >= 10:
                raise RuntimeError("Lost contact with Colab session after 10 reconnect attempts") from exc
            runner.close_tunnel()
            time.sleep(min(30, 3 * consecutive_errors))
            continue

        if status.startswith("DONE:"):
            # Drain any trailing bytes written right before exit
            try:
                tail_cmd = (
                    f"python3 -u {shlex.quote(tailer_path)} "
                    f"{shlex.quote(log_path)} {shlex.quote(exit_path)} {shlex.quote(pid_path)} {byte_offset}"
                )
                drain = subprocess.run(
                    [*runner._ssh_base(), "root@colab", tail_cmd],
                    capture_output=True,
                    timeout=60,
                )
                if drain.stdout:
                    byte_offset += len(drain.stdout)
                    line_buf += drain.stdout
                    while b"\n" in line_buf:
                        raw_line, line_buf = line_buf.split(b"\n", 1)
                        _emit_line(raw_line.decode("utf-8", "replace") + "\n", t_origin)
            except Exception:
                pass
            if line_buf:
                _emit_line(line_buf.decode("utf-8", "replace") + "\n", t_origin)
                line_buf = b""
            return int(status.split(":", 1)[1].strip())

        if status == "RUNNING":
            consecutive_errors = 0
            continue

        # Process vanished without writing exit file
        if line_buf:
            _emit_line(line_buf.decode("utf-8", "replace") + "\n", t_origin)
        raise RuntimeError(f"Detached remote ES process exited unexpectedly (status={status})")


def main() -> None:
    repo_root = Path(__file__).resolve().parent
    with open(repo_root / "config.json", "r", encoding="utf-8") as f:
        cfg: dict[str, Any] = json.load(f)

    run_id = os.environ.get("ORX_RUN_ID") or f"local-{int(time.time())}"
    exp_title = os.environ.get("ORX_EXPERIMENT_TITLE") or cfg.get("name", "es-exp")
    commit = os.environ.get("ORX_COMMIT") or "worktree"

    t_origin = time.monotonic()
    orx._origin = t_origin

    print(f"=== Run {run_id} | {exp_title} | commit={commit} ===", flush=True)
    usage_before = ColabESRunner.probe_colab_usage()
    print(f"[colab] Usage before run: {usage_before}", flush=True)

    run = orx.progress(total=5, unit="steps", phase="setup")
    runner = ColabESRunner(
        session=cfg.get("colab_session", "es-lab"),
        gpu=cfg.get("colab_gpu", "G4"),
        ssh_identity=cfg.get("ssh_identity", "~/.ssh/inference-windows"),
        remote_venv=cfg.get("remote_venv", "/content/es-venv"),
    )

    sess_info = runner.ensure_session()
    print(f"[colab] Session: {sess_info}", flush=True)
    venv_info = runner.ensure_remote_venv()
    print(f"[colab] Remote env: {venv_info}", flush=True)
    run.step(1)

    remote_dir = f"/content/es_lab/runs/{run_id}"
    remote_out = f"{remote_dir}/out"
    runner.upload_bundle(repo_root, remote_dir)
    print(f"[colab] Uploaded bundle to {remote_dir}", flush=True)
    run.step(2)
    run.flush()

    rc = _launch_and_follow_remote(runner, remote_dir, remote_out, t_origin)
    if rc != 0:
        raise RuntimeError(f"Remote ES runner exited with code {rc}")

    local_out = ARTIFACTS_ROOT / "es_runs" / run_id
    files = runner.download_artifacts(remote_out, local_out)
    print(f"[artifacts] Downloaded {len(files)} files to {local_out}: {files}", flush=True)

    usage_after = ColabESRunner.probe_colab_usage()
    print(f"[colab] Usage after run: {usage_after}", flush=True)
    if (
        usage_before.get("balance_units") is not None
        and usage_after.get("balance_units") is not None
    ):
        spent = round(usage_before["balance_units"] - usage_after["balance_units"], 3)
        print(f"[colab] Approximate compute units used: {spent}", flush=True)


if __name__ == "__main__":
    main()
