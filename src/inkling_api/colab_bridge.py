"""Single-socket SSH ControlMaster bridge to a Google Colab GPU runtime.

Colab permits only one concurrent `colab ssh` WebSocket session per runtime
(extra connections receive HTTP 429). Multiplexing remote shell commands and
local port forwarding through one OpenSSH ControlMaster socket avoids 429s
while exposing the remote inference engine cleanly on 127.0.0.1:<local_port>.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any


def _colab_bin() -> str:
    return shutil.which("colab") or str(Path("~/.local/bin/colab").expanduser())


class ColabBridge:
    def __init__(
        self,
        session: str,
        ssh_identity: str,
        remote_port: int = 8000,
        local_port: int = 18000,
    ) -> None:
        self.session = session
        self.ssh_identity = str(Path(ssh_identity).expanduser())
        self.remote_port = remote_port
        self.local_port = local_port
        self.control_path = f"/tmp/cm-colab-{session}-{local_port}"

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

    def is_tunnel_alive(self) -> bool:
        if not os.path.exists(self.control_path):
            return False
        res = subprocess.run(
            [*self._ssh_base(), "-O", "check", "colab"],
            capture_output=True,
            text=True,
        )
        return res.returncode == 0

    def ensure_tunnel(self) -> str:
        if self.is_tunnel_alive():
            return f"http://127.0.0.1:{self.local_port}"

        # Clean stale socket file if present.
        if os.path.exists(self.control_path):
            try:
                os.unlink(self.control_path)
            except OSError:
                pass

        proxy_cmd = (
            f"{shlex.quote(_colab_bin())} ssh --proxy-mode -i {shlex.quote(self.ssh_identity)} "
            f"-s {shlex.quote(self.session)}"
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
            f"ProxyCommand={proxy_cmd}",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "ControlPersist=30m",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "LogLevel=ERROR",
            "-L",
            f"127.0.0.1:{self.local_port}:127.0.0.1:{self.remote_port}",
            "colab",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if res.returncode != 0:
            raise RuntimeError(
                f"Failed to open Colab SSH ControlMaster tunnel:\n{res.stderr or res.stdout}"
            )
        return f"http://127.0.0.1:{self.local_port}"

    def close_tunnel(self) -> None:
        if os.path.exists(self.control_path):
            subprocess.run(
                [*self._ssh_base(), "-O", "exit", "colab"],
                capture_output=True,
                text=True,
            )

    def run_remote(self, script: str, timeout: int = 300) -> str:
        self.ensure_tunnel()
        res = subprocess.run(
            [*self._ssh_base(), "colab", "--", "bash", "-s"],
            input=script,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Remote Colab command failed (exit {res.returncode}):\n"
                f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
        return res.stdout

    @staticmethod
    def config_hash(cfg: dict[str, Any]) -> str:
        payload = {
            "engine": cfg["engine"],
            "model": cfg["model"],
            "model_revision": cfg["model_revision"],
            "served_model_name": cfg["served_model_name"],
            "remote_venv": cfg["remote_venv"],
            "remote_port": cfg["remote_port"],
            "server_args": cfg["server_args"],
            "server_env": cfg.get("server_env", {}),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]

    def _build_start_command(self, cfg: dict[str, Any]) -> str:
        venv = cfg["remote_venv"]
        engine = cfg["engine"]
        args = [shlex.quote(a) for a in cfg["server_args"]]
        if engine == "vllm":
            base = [
                f"{venv}/bin/vllm",
                "serve",
                shlex.quote(cfg["model"]),
                "--revision",
                shlex.quote(cfg["model_revision"]),
                "--served-model-name",
                shlex.quote(cfg["served_model_name"]),
                "--host",
                "127.0.0.1",
                "--port",
                str(cfg["remote_port"]),
                *args,
            ]
        elif engine == "sglang":
            base = [
                f"{venv}/bin/python",
                "-m",
                "sglang.launch_server",
                "--model-path",
                shlex.quote(cfg["model"]),
                "--revision",
                shlex.quote(cfg["model_revision"]),
                "--served-model-name",
                shlex.quote(cfg["served_model_name"]),
                "--host",
                "127.0.0.1",
                "--port",
                str(cfg["remote_port"]),
                *args,
            ]
        else:
            raise ValueError(f"Unsupported engine: {engine}")
        return " ".join(base)

    def ensure_server(
        self, cfg: dict[str, Any], force_restart: bool = False
    ) -> dict[str, Any]:
        """Ensure the remote engine runs with the exact requested config."""
        self.ensure_tunnel()
        target_hash = self.config_hash(cfg)
        remote_port = cfg["remote_port"]

        check_script = f"""
set -e
if [ -f /content/inkling/active_config.json ] && curl -sf http://127.0.0.1:{remote_port}/v1/models >/dev/null 2>&1; then
  cat /content/inkling/active_config.json
else
  echo '{{"active_hash": null}}'
fi
"""
        active = json.loads(self.run_remote(check_script).strip() or '{"active_hash": null}')
        if not force_restart and active.get("active_hash") == target_hash:
            return {
                "reused": True,
                "config_hash": target_hash,
                "startup_s": active.get("startup_s"),
                "engine": cfg["engine"],
            }

        # Check if a matching server was started directly (e.g. bootstrap) with matching args.
        env_lines = [
            "export TORCHINDUCTOR_CACHE_DIR=/content/inkling/cache/inductor",
            "export VLLM_CACHE_ROOT=/content/inkling/cache/vllm",
            "export FLASHINFER_WORKSPACE_BASE=/content/inkling/cache/flashinfer",
        ]
        for k, v in sorted(cfg.get("server_env", {}).items()):
            env_lines.append(f"export {k}={shlex.quote(str(v))}")
        env_block = "\n".join(env_lines)
        start_cmd = self._build_start_command(cfg)

        restart_script = f"""
set -euo pipefail
mkdir -p /content/inkling/cache/{{inductor,vllm,flashinfer}}

# Graceful stop of any existing inference server (drain first, never SIGKILL mid-batch).
if [ -f /content/inkling/server.pid ]; then
  OLD_PID=$(cat /content/inkling/server.pid || true)
  if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
    kill -TERM -- -"$OLD_PID" 2>/dev/null || kill -TERM "$OLD_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$OLD_PID" 2>/dev/null || break
      sleep 1
    done
    if kill -0 "$OLD_PID" 2>/dev/null; then
      kill -KILL -- -"$OLD_PID" 2>/dev/null || kill -KILL "$OLD_PID" 2>/dev/null || true
    fi
  fi
fi
if [ -f /content/inkling/vllm.pid ]; then
  OLD_PID=$(cat /content/inkling/vllm.pid || true)
  if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
    kill -TERM -- -"$OLD_PID" 2>/dev/null || kill -TERM "$OLD_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$OLD_PID" 2>/dev/null || break
      sleep 1
    done
  fi
  rm -f /content/inkling/vllm.pid
fi

cat > /content/inkling/start_server.sh << 'SH'
#!/usr/bin/env bash
set -euo pipefail
{env_block}
exec {start_cmd}
SH
chmod +x /content/inkling/start_server.sh
setsid /content/inkling/start_server.sh > /content/inkling/server.log 2>&1 < /dev/null &
echo $! > /content/inkling/server.pid
echo "STARTED_PID=$(cat /content/inkling/server.pid)"
"""
        t0 = time.monotonic()
        self.run_remote(restart_script, timeout=120)

        deadline = t0 + cfg.get("health_timeout_s", 600)
        base_url = f"http://127.0.0.1:{self.local_port}"
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(f"{base_url}/v1/models", timeout=3) as r:
                    data = json.loads(r.read().decode("utf-8"))
                    if data.get("data"):
                        startup_s = round(time.monotonic() - t0, 1)
                        meta = {
                            "active_hash": target_hash,
                            "startup_s": startup_s,
                            "engine": cfg["engine"],
                            "name": cfg["name"],
                            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        }
                        self.run_remote(
                            f"cat > /content/inkling/active_config.json << 'EOF'\n{json.dumps(meta, indent=2)}\nEOF"
                        )
                        return {"reused": False, "config_hash": target_hash, "startup_s": startup_s, "engine": cfg["engine"]}
            except Exception:
                pass

            # Verify remote server process hasn't crashed.
            alive = self.run_remote(
                "PID=$(cat /content/inkling/server.pid 2>/dev/null || echo 0); "
                "if kill -0 $PID 2>/dev/null; then echo ALIVE; else echo DEAD; tail -n 60 /content/inkling/server.log; fi"
            )
            if alive.startswith("DEAD"):
                raise RuntimeError(f"Remote inference server exited during startup:\n{alive}")
            time.sleep(3)

        tail = self.run_remote("tail -n 60 /content/inkling/server.log || true")
        raise TimeoutError(f"Inference server did not become healthy within timeout.\n{tail}")

    def read_hardware_probe(self) -> dict[str, Any]:
        raw = self.run_remote("cat /content/inkling/hardware_probe.json")
        return json.loads(raw)

    def probe_gpu_stats(self) -> dict[str, Any]:
        out = self.run_remote(
            "nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu "
            "--format=csv,noheader,nounits"
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "gpu_name": parts[0],
            "mem_used_mib": float(parts[1]),
            "mem_total_mib": float(parts[2]),
            "temp_c": float(parts[3]),
            "power_w": float(parts[4]),
            "sm_clock_mhz": float(parts[5]),
            "mem_clock_mhz": float(parts[6]),
            "gpu_util_pct": float(parts[7]),
        }

    def measure_vm_local_ttft_ms(self, model: str, reps: int = 3) -> float:
        """Measure short-prompt TTFT directly inside the Colab VM to isolate SSH transport latency."""
        script = f"""
/content/vllm-venv/bin/python - << 'PY'
import json, statistics, time, urllib.request
vals = []
for _ in range({reps}):
    body = {{
        "model": {model!r},
        "messages": [{{"role": "user", "content": "Reply with one word: ok"}}],
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": True,
        "chat_template_kwargs": {{"reasoning_effort": "none"}},
    }}
    req = urllib.request.Request(
        "http://127.0.0.1:{self.remote_port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={{"Content-Type": "application/json"}},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            ev = json.loads(d)
            for ch in ev.get("choices") or []:
                delta = ch.get("delta") or {{}}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    vals.append((time.perf_counter() - t0) * 1000.0)
                    break
            else:
                continue
            break
print(round(statistics.median(vals), 2))
PY
"""
        return float(self.run_remote(script, timeout=120).strip().splitlines()[-1])

    @staticmethod
    def probe_colab_usage() -> dict[str, Any]:
        res = subprocess.run([_colab_bin(), "usage"], capture_output=True, text=True, timeout=30)
        text = res.stdout + "\n" + res.stderr
        bal = re.search(r"Current balance:\s*([\d.]+)", text)
        rate = re.search(r"Usage rate:\s*([\d.]+)/hr", text)
        active = re.search(r"Active assignments:\s*(\d+)", text)
        return {
            "balance_units": float(bal.group(1)) if bal else None,
            "rate_units_per_hr": float(rate.group(1)) if rate else None,
            "active_assignments": int(active.group(1)) if active else None,
        }
