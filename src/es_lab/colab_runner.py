"""Minimal, reliable single-socket SSH ControlMaster runner for Google Colab G4.

Keeps infrastructure dead simple:
  - Ensures the named Colab G4 session exists (auto-provisions if stopped).
  - Maintains a single multiplexed OpenSSH ControlMaster socket (avoiding Colab's
    1-concurrent-WebSocket HTTP 429 limit).
  - Ensures `/content/es-venv` (vLLM nightly cu130) is bootstrapped once per VM.
  - Uploads the immutable committed experiment bundle (`src/es_lab`, `data`,
    `config.json`, `orx_run.py`) to `/content/es_lab/runs/<run_id>/`.
  - Streams remote stdout/stderr live line-by-line (forwarding `::orx::` lines
    straight to local stdout in real time).
  - Pulls compact JSON/JSONL artifacts back to the local artifacts directory.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any


def _colab_bin() -> str:
    return shutil.which("colab") or str(Path("~/.local/bin/colab").expanduser())


class ColabESRunner:
    def __init__(
        self,
        session: str = "es-lab",
        gpu: str = "G4",
        ssh_identity: str = "~/.ssh/inference-windows",
        remote_venv: str = "/content/es-venv",
    ) -> None:
        self.session = session
        self.gpu = gpu
        self.ssh_identity = str(Path(ssh_identity).expanduser())
        self.remote_venv = remote_venv
        self.control_path = f"/tmp/cm-eslab-{session}"

    def _ssh_base(self) -> list[str]:
        return [
            "ssh",
            "-S",
            self.control_path,
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "LogLevel=ERROR",
        ]

    def ensure_session(self) -> dict[str, Any]:
        """Ensure the Colab GPU session exists; provision if missing."""
        res = subprocess.run(
            [_colab_bin(), "status", "-s", self.session],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if res.returncode == 0 and "Status:" in (res.stdout + res.stderr):
            return {"provisioned": False, "status": (res.stdout + res.stderr).strip()}

        print(f"[colab] Provisioning fresh {self.gpu} session '{self.session}'...", flush=True)
        prov = subprocess.run(
            [_colab_bin(), "new", "--gpu", self.gpu, "-s", self.session],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if prov.returncode != 0:
            raise RuntimeError(
                f"Failed to provision Colab {self.gpu} session '{self.session}':\n"
                f"{prov.stdout}\n{prov.stderr}"
            )
        return {"provisioned": True, "status": (prov.stdout + prov.stderr).strip()}

    def is_tunnel_alive(self) -> bool:
        if not os.path.exists(self.control_path):
            return False
        res = subprocess.run(
            [*self._ssh_base(), "-O", "check", "root@colab"],
            capture_output=True,
            text=True,
        )
        return res.returncode == 0

    def ensure_tunnel(self) -> None:
        if self.is_tunnel_alive():
            return
        if os.path.exists(self.control_path):
            try:
                os.unlink(self.control_path)
            except OSError:
                pass
        proxy_cmd = (
            f"{shlex.quote(_colab_bin())} ssh --proxy-mode "
            f"-i {shlex.quote(self.ssh_identity)} -s {shlex.quote(self.session)}"
        )
        cmd = [
            "ssh",
            "-M",
            "-S",
            self.control_path,
            "-fN",
            "-i",
            self.ssh_identity,
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            f"ProxyCommand={proxy_cmd}",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=6",
            "-o",
            "ControlPersist=60m",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "LogLevel=ERROR",
            "root@colab",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if res.returncode != 0:
            raise RuntimeError(
                f"Failed to open Colab SSH ControlMaster tunnel:\n{res.stderr or res.stdout}"
            )

    def close_tunnel(self) -> None:
        if os.path.exists(self.control_path):
            subprocess.run(
                [*self._ssh_base(), "-O", "exit", "root@colab"],
                capture_output=True,
                text=True,
            )

    def run_remote(self, script: str, timeout: int = 600) -> str:
        self.ensure_tunnel()
        res = subprocess.run(
            [*self._ssh_base(), "root@colab", "--", "bash", "-s"],
            input=script,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Remote command failed (exit {res.returncode}):\n"
                f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
        return res.stdout

    def ensure_remote_venv(self) -> str:
        """Bootstrap `/content/es-venv` with vLLM nightly cu130 once per Colab VM."""
        script = f"""
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
if [ ! -x {shlex.quote(self.remote_venv)}/bin/python ] || ! {shlex.quote(self.remote_venv)}/bin/python -c "import vllm, torch" >/dev/null 2>&1; then
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  uv venv --python 3.12 {shlex.quote(self.remote_venv)}
  uv pip install --python {shlex.quote(self.remote_venv)}/bin/python \
    --prerelease=allow \
    --extra-index-url https://wheels.vllm.ai/nightly/cu130 \
    --index-strategy unsafe-best-match \
    "vllm" "numpy" "huggingface_hub[hf_xet]"
fi
{shlex.quote(self.remote_venv)}/bin/python -c "import torch, vllm; print(f'torch={{torch.__version__}} cuda={{torch.version.cuda}} vllm={{vllm.__version__}} gpu={{torch.cuda.get_device_name(0)}}')"
"""
        return self.run_remote(script, timeout=900).strip()

    def upload_bundle(self, repo_root: Path, remote_dir: str) -> None:
        """Tar and upload `src/`, `data/`, `config.json`, `orx_run.py` to `remote_dir`."""
        self.ensure_tunnel()
        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
            tar_path = Path(tf.name)
        try:
            with tarfile.open(tar_path, "w:gz") as tar:
                for rel in ("src", "data", "config.json", "orx_run.py"):
                    p = repo_root / rel
                    if p.exists():
                        tar.add(p, arcname=rel)
            with open(tar_path, "rb") as f:
                data = f.read()
            remote_cmd = (
                f"mkdir -p {shlex.quote(remote_dir)} && tar -xzf - -C {shlex.quote(remote_dir)}"
            )
            cmd = [
                *self._ssh_base(),
                "root@colab",
                remote_cmd,
            ]
            res = subprocess.run(cmd, input=data, capture_output=True, timeout=180)
            if res.returncode != 0:
                raise RuntimeError(
                    f"Bundle upload failed (exit {res.returncode}):\n"
                    f"{res.stderr.decode('utf-8', 'replace')}"
                )
        finally:
            tar_path.unlink(missing_ok=True)

    def stream_remote_python(
        self,
        remote_dir: str,
        module: str,
        args: list[str],
        env_extra: dict[str, str] | None = None,
    ) -> int:
        """Run a remote Python module and stream stdout/stderr live line-by-line."""
        self.ensure_tunnel()
        env_parts = [
            "PYTHONUNBUFFERED=1",
            "VLLM_ENABLE_V1_MULTIPROCESSING=0",
            f"PYTHONPATH={shlex.quote(remote_dir)}/src:{shlex.quote(remote_dir)}",
            "HF_HUB_CACHE=/content/hf_cache",
            "TORCHINDUCTOR_CACHE_DIR=/content/cache/inductor",
            "VLLM_CACHE_ROOT=/content/cache/vllm",
            "FLASHINFER_WORKSPACE_BASE=/content/cache/flashinfer",
        ]
        for k, v in (env_extra or {}).items():
            env_parts.append(f"{k}={shlex.quote(str(v))}")
        arg_str = " ".join(shlex.quote(a) for a in args)
        remote_cmd = (
            f"mkdir -p /content/hf_cache /content/cache/inductor /content/cache/vllm /content/cache/flashinfer && "
            f"cd {shlex.quote(remote_dir)} && "
            f"env {' '.join(env_parts)} "
            f"{shlex.quote(self.remote_venv)}/bin/python -u -m {shlex.quote(module)} {arg_str}"
        )
        proc = subprocess.Popen(
            [*self._ssh_base(), "root@colab", remote_cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
        finally:
            rc = proc.wait()
        return rc

    def download_artifacts(self, remote_out_dir: str, local_out_dir: Path) -> list[str]:
        """Pull compact JSON/JSONL artifacts back to `local_out_dir`."""
        self.ensure_tunnel()
        local_out_dir.mkdir(parents=True, exist_ok=True)
        remote_cmd = (
            f"if [ -d {shlex.quote(remote_out_dir)} ]; then tar -czf - -C {shlex.quote(remote_out_dir)} .; fi"
        )
        cmd = [
            *self._ssh_base(),
            "root@colab",
            remote_cmd,
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=180)
        if res.returncode != 0 or not res.stdout:
            return []
        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
            tf.write(res.stdout)
            tar_path = Path(tf.name)
        extracted: list[str] = []
        try:
            with tarfile.open(tar_path, "r:gz") as tar:
                tar.extractall(path=local_out_dir)
                extracted = [m.name for m in tar.getmembers() if m.isfile()]
        finally:
            tar_path.unlink(missing_ok=True)
        return extracted

    @staticmethod
    def probe_colab_usage() -> dict[str, Any]:
        res = subprocess.run(
            [_colab_bin(), "usage"], capture_output=True, text=True, timeout=30
        )
        text = res.stdout + "\n" + res.stderr
        bal = re.search(r"Current balance:\s*([\d.]+)", text)
        rate = re.search(r"Usage rate:\s*([\d.]+)/hr", text)
        active = re.search(r"Active assignments:\s*(\d+)", text)
        return {
            "balance_units": float(bal.group(1)) if bal else None,
            "rate_units_per_hr": float(rate.group(1)) if rate else None,
            "active_assignments": int(active.group(1)) if active else None,
        }
