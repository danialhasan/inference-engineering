"""CLI to open the Colab SSH tunnel and run the local Inference Provider API Gateway."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import uvicorn

from inkling_api.colab_bridge import ColabBridge


def main() -> None:
    parser = argparse.ArgumentParser(description="Expose Colab Inkling 2 Mini as a local OpenAI provider API.")
    parser.add_argument("--config", default="config.json", help="Path to server config.json")
    parser.add_argument("--tunnel-port", type=int, default=8000, help="Local port forwarded to Colab vLLM")
    parser.add_argument("--gateway-port", type=int, default=8080, help="Local Provider API Gateway port")
    parser.add_argument("--api-key", default=os.environ.get("INKLING_API_KEY", "inkling-local-dev"))
    parser.add_argument("--no-gateway", action="store_true", help="Only open the SSH tunnel and ensure the server is healthy")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    bridge = ColabBridge(
        session=cfg["colab_session"],
        ssh_identity=cfg["ssh_identity"],
        remote_port=cfg["remote_port"],
        local_port=args.tunnel_port,
    )
    tunnel_url = bridge.ensure_tunnel()
    srv = bridge.ensure_server(cfg)
    print(f"Colab server ready ({srv['engine']} hash={srv['config_hash']}, reused={srv['reused']}, startup_s={srv['startup_s']})")
    print(f"Direct tunneled engine:  {tunnel_url}/v1")

    if args.no_gateway:
        print("Tunnel is active in background (ControlMaster). Exiting CLI.")
        return

    os.environ["INKLING_UPSTREAM_URL"] = tunnel_url
    os.environ["INKLING_API_KEY"] = args.api_key
    print(f"Provider API Gateway:    http://127.0.0.1:{args.gateway_port}/v1")
    print(f"Provider API Key:        {args.api_key}")
    print(f"Served model name:       {cfg['served_model_name']}")
    print(f"Live provider telemetry: http://127.0.0.1:{args.gateway_port}/v1/provider/stats")
    uvicorn.run("inkling_api.gateway:app", host="127.0.0.1", port=args.gateway_port, log_level="info")


if __name__ == "__main__":
    main()
