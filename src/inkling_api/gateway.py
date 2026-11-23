"""Local Inference Provider API Gateway for Inkling 2 Mini.

Exposes an OpenAI-compatible HTTP API on 127.0.0.1:8080 (with Bearer auth,
streaming SSE pass-through, tool calling, reasoning_content, live TTFT/TPS
headers, JSONL request telemetry, and /v1/provider/stats) backed by the
Colab RTX PRO 6000 serving engine tunneled on 127.0.0.1:8000.
"""

from __future__ import annotations

import json
import os
import statistics
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

UPSTREAM_BASE = os.environ.get("INKLING_UPSTREAM_URL", "http://127.0.0.1:8000").rstrip("/")
PROVIDER_API_KEY = os.environ.get("INKLING_API_KEY", "inkling-local-dev")
TELEMETRY_LOG = Path(os.environ.get("INKLING_TELEMETRY_LOG", "logs/provider_requests.jsonl"))
COLAB_RATE_UNITS_HR = float(os.environ.get("INKLING_COLAB_RATE_UNITS_HR", "10.05"))
UNIT_USD_EST = float(os.environ.get("INKLING_UNIT_USD_EST", "0.10"))

app = FastAPI(title="Inkling 2 Mini Private Inference Provider API", version="0.1.0")
_recent: deque[dict[str, Any]] = deque(maxlen=500)


def _check_auth(authorization: str | None) -> None:
    if not PROVIDER_API_KEY or PROVIDER_API_KEY == "EMPTY":
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer API key")
    token = authorization.removeprefix("Bearer ").strip()
    if token != PROVIDER_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


def _record_telemetry(entry: dict[str, Any]) -> None:
    _recent.append(entry)
    TELEMETRY_LOG.parent.mkdir(parents=True, exist_ok=True)
    with TELEMETRY_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


@app.get("/health")
async def health() -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=5.0) as client:
        try:
            r = await client.get(f"{UPSTREAM_BASE}/v1/models")
            r.raise_for_status()
            models = [m["id"] for m in r.json().get("data", [])]
            return {"status": "ok", "upstream": UPSTREAM_BASE, "models": models}
        except Exception as exc:
            return {"status": "degraded", "upstream": UPSTREAM_BASE, "error": str(exc)}


@app.get("/v1/models")
async def list_models(authorization: str | None = Header(default=None)) -> JSONResponse:
    _check_auth(authorization)
    async with httpx.AsyncClient(timeout=15.0) as client:
        r = await client.get(f"{UPSTREAM_BASE}/v1/models")
        return JSONResponse(status_code=r.status_code, content=r.json())


@app.get("/v1/provider/stats")
async def provider_stats(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _check_auth(authorization)
    items = list(_recent)
    ttfts = [x["ttft_ms"] for x in items if x.get("ttft_ms") is not None]
    tpss = [x["decode_tok_s"] for x in items if x.get("decode_tok_s") is not None]
    prompt_toks = sum(x.get("prompt_tokens", 0) for x in items)
    cached_toks = sum(x.get("cached_tokens", 0) for x in items)
    comp_toks = sum(x.get("completion_tokens", 0) for x in items)
    return {
        "requests_recorded": len(items),
        "ttft_p50_ms": round(statistics.median(ttfts), 1) if ttfts else None,
        "ttft_p95_ms": round(sorted(ttfts)[int(0.95 * (len(ttfts) - 1))], 1) if ttfts else None,
        "decode_p50_tok_s": round(statistics.median(tpss), 1) if tpss else None,
        "total_prompt_tokens": prompt_toks,
        "total_cached_tokens": cached_toks,
        "prefix_cache_hit_ratio": round(cached_toks / prompt_toks, 4) if prompt_toks else 0.0,
        "total_completion_tokens": comp_toks,
        "colab_hourly_units": COLAB_RATE_UNITS_HR,
        "est_hourly_usd_at_10c_unit": round(COLAB_RATE_UNITS_HR * UNIT_USD_EST, 2),
    }


@app.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    authorization: str | None = Header(default=None),
):
    _check_auth(authorization)
    req_id = f"req_{uuid.uuid4().hex[:12]}"
    payload = await request.json()
    is_stream = bool(payload.get("stream", False))

    # Ensure server usage counters are emitted on streaming requests so telemetry is exact.
    if is_stream:
        so = dict(payload.get("stream_options") or {})
        so["include_usage"] = True
        payload["stream_options"] = so

    t0 = time.perf_counter()

    if not is_stream:
        async with httpx.AsyncClient(timeout=600.0) as client:
            r = await client.post(f"{UPSTREAM_BASE}/v1/chat/completions", json=payload)
            elapsed_s = time.perf_counter() - t0
            body = r.json()
            usage = body.get("usage") or {}
            details = usage.get("prompt_tokens_details") or {}
            comp = int(usage.get("completion_tokens") or 0)
            entry = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "request_id": req_id,
                "model": payload.get("model"),
                "stream": False,
                "status": r.status_code,
                "ttft_ms": None,
                "total_ms": round(elapsed_s * 1000.0, 1),
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "cached_tokens": int(details.get("cached_tokens") or 0),
                "completion_tokens": comp,
                "decode_tok_s": round(comp / elapsed_s, 2) if comp and elapsed_s > 0 else None,
            }
            _record_telemetry(entry)
            return JSONResponse(
                status_code=r.status_code,
                content=body,
                headers={
                    "X-Request-Id": req_id,
                    "X-Total-Ms": str(entry["total_ms"]),
                    "X-Cached-Tokens": str(entry["cached_tokens"]),
                },
            )

    async def event_stream() -> AsyncIterator[bytes]:
        t_first: float | None = None
        usage: dict[str, Any] = {}
        status_code = 200
        async with httpx.AsyncClient(timeout=600.0) as client:
            async with client.stream(
                "POST", f"{UPSTREAM_BASE}/v1/chat/completions", json=payload
            ) as upstream:
                status_code = upstream.status_code
                async for line in upstream.aiter_lines():
                    if line.startswith("data:"):
                        data = line[5:].strip()
                        if data and data != "[DONE]":
                            try:
                                ev = json.loads(data)
                                if ev.get("usage"):
                                    usage = ev["usage"]
                                if t_first is None:
                                    for ch in ev.get("choices") or []:
                                        d = ch.get("delta") or {}
                                        if (
                                            d.get("content")
                                            or d.get("reasoning_content")
                                            or d.get("reasoning")
                                            or d.get("tool_calls")
                                        ):
                                            t_first = time.perf_counter()
                                            break
                            except json.JSONDecodeError:
                                pass
                    yield (line + "\n").encode("utf-8")

        t_end = time.perf_counter()
        details = (usage.get("prompt_tokens_details") or {}) if usage else {}
        comp = int(usage.get("completion_tokens") or 0)
        decode_s = (t_end - t_first) if t_first is not None else 0.0
        entry = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "request_id": req_id,
            "model": payload.get("model"),
            "stream": True,
            "status": status_code,
            "ttft_ms": round((t_first - t0) * 1000.0, 1) if t_first is not None else None,
            "total_ms": round((t_end - t0) * 1000.0, 1),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "cached_tokens": int(details.get("cached_tokens") or 0),
            "completion_tokens": comp,
            "decode_tok_s": round((comp - 1) / decode_s, 2) if comp > 1 and decode_s > 0 else None,
        }
        _record_telemetry(entry)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"X-Request-Id": req_id, "Cache-Control": "no-cache"},
    )
