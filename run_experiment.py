"""Fixed experiment entry point for Evolution Strategies at Scale on Colab G4.

Reads config.json, ensures the Colab G4 session & vLLM nightly venv are ready,
uploads the immutable experiment snapshot, streams live ::orx:: telemetry from
the remote ES runner with a unified monotonic clock, and saves compact JSON
artifacts under the project artifacts directory.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import orx_run as orx
from es_lab.colab_runner import ColabESRunner

ARTIFACTS_ROOT = Path("/Users/danialhasan/.local/share/openresearch/files/inference-engineering")


def _stream_with_monotonic_clock(
    runner: ColabESRunner,
    remote_dir: str,
    remote_out: str,
    t_origin: float,
) -> int:
    """Run remote_es on Colab and forward stdout while keeping ::orx:: `t` monotonic."""
    runner.ensure_tunnel()
    import shlex

    env_parts = [
        "PYTHONUNBUFFERED=1",
        "VLLM_ENABLE_V1_MULTIPROCESSING=0",
        f"PYTHONPATH={shlex.quote(remote_dir)}/src:{shlex.quote(remote_dir)}",
        "HF_HUB_CACHE=/content/hf_cache",
        "TORCHINDUCTOR_CACHE_DIR=/content/cache/inductor",
        "VLLM_CACHE_ROOT=/content/cache/vllm",
        "FLASHINFER_WORKSPACE_BASE=/content/cache/flashinfer",
    ]
    remote_cmd = (
        f"mkdir -p /content/hf_cache /content/cache/inductor /content/cache/vllm /content/cache/flashinfer {shlex.quote(remote_out)} && "
        f"cd {shlex.quote(remote_dir)} && "
        f"env {' '.join(env_parts)} "
        f"{shlex.quote(runner.remote_venv)}/bin/python -u -m es_lab.remote_es "
        f"--config config.json --out-dir {shlex.quote(remote_out)}"
    )
    proc = subprocess.Popen(
        [*runner._ssh_base(), "root@colab", remote_cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            if line.startswith("::orx:: "):
                try:
                    payload = json.loads(line[8:])
                    payload["t"] = round(time.monotonic() - t_origin, 3)
                    sys.stdout.write(f"::orx:: {json.dumps(payload, separators=(',', ':'))}\n")
                    sys.stdout.flush()
                    continue
                except Exception:
                    pass
            sys.stdout.write(line)
            sys.stdout.flush()
    finally:
        rc = proc.wait()
    return rc


def main() -> None:
    repo_root = Path(__file__).resolve().parent
    with open(repo_root / "config.json", "r", encoding="utf-8") as f:
        cfg: dict[str, Any] = json.load(f)

    run_id = os.environ.get("ORX_RUN_ID") or f"local-{int(time.time())}"
    exp_title = os.environ.get("ORX_EXPERIMENT_TITLE") or cfg.get("name", "es-exp")
    commit = os.environ.get("ORX_COMMIT") or "worktree"

    t_origin = time.monotonic()
    # Align orx_run's internal origin with our t_origin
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

    rc = _stream_with_monotonic_clock(runner, remote_dir, remote_out, t_origin)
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
