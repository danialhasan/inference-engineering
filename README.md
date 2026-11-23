# Inkling 2 Mini — Private Inference Provider API & Optimization Lab

Serves Thinking Machines Lab's **Inkling 2 Mini** (`thinkingmachines/Inkling-2-Mini`, looped 26.4B / 5.4B-effective NVFP4+MXFP8 MoE) on a Google Colab **G4 (NVIDIA RTX PRO 6000 Blackwell, 96 GiB GDDR7, `sm_120`)** runtime and exposes an OpenAI-compatible inference provider API on your MacBook for local coding agents.

## Architecture

```
Coding Agent on MacBook (OpenCode / Codex / OpenAI SDK / curl)
        │  HTTP (OpenAI /v1/chat/completions, Bearer auth, SSE streaming)
        ▼
Local Provider API Gateway (127.0.0.1:8080)  — src/inkling_api/gateway.py
  • API key verification, X-Request-Id & latency headers
  • Per-request TTFT, decode tok/s, prefix-cache hit telemetry (logs/provider_requests.jsonl)
  • Live aggregate stats at GET /v1/provider/stats
        │  Single-socket OpenSSH ControlMaster tunnel (127.0.0.1:8000)
        ▼
Google Colab G4 Runtime (RTX PRO 6000 Blackwell 96 GiB, sm_120)
  • vLLM nightly (CUDA 13.0) serving thinkingmachines/Inkling-2-Mini
  • Native NVFP4 (L0–19) + MXFP8 (L20–23) experts, 48-pass looped core
  • Inkling reasoning parser + Inkling auto tool-call parser
```

## Quick Start (Connect Coding Agents on Your MacBook)

### 1. Start the SSH tunnel + local Provider API Gateway

```bash
uv run --locked python -m inkling_api.serve
```

This opens a multiplexed SSH tunnel (`127.0.0.1:8000` → Colab `127.0.0.1:8000`) and starts the local Provider API Gateway on **`http://127.0.0.1:8080/v1`** (API key: `inkling-local-dev`).

### 2. Point your coding agent or SDK at it

**Python (`openai` SDK):**
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="inkling-local-dev")
resp = client.chat.completions.create(
    model="inkling-2-mini",
    messages=[{"role": "user", "content": "Write a fast Python LRU cache."}],
    extra_body={"chat_template_kwargs": {"reasoning_effort": "medium"}},
)
print(resp.choices[0].message.content)
```

**Codex CLI (OpenAI-compatible custom provider):**
```bash
OPENAI_API_KEY=inkling-local-dev \
OPENAI_BASE_URL=http://127.0.0.1:8080/v1 \
codex --model inkling-2-mini
```

**Direct `curl` check:**
```bash
curl -s http://127.0.0.1:8080/v1/provider/stats \
  -H "Authorization: Bearer inkling-local-dev" | jq
```

## Important Operations & Cost Safety

- **Always stop Colab when finished** so idle GPUs stop burning compute units (~10.05 units/hr on G4):
  ```bash
  colab stop -s inkling
  colab usage
  ```
- **Terms of Service note:** Inkling 2 Mini weights are **Apache 2.0**, so you can serve them commercially on your own GPUs or cloud instances. However, Google Colab's Terms of Service prohibit reselling or providing third-party access to Colab compute — keep Colab strictly for personal R&D and move the exact same serving stack to dedicated GPU infrastructure if you ever expose an external API.

## Files

- `config.json`: Single knob file varied per optimization branch (engine, server flags, KV dtype, speculative decoding, concurrency).
- `run_experiment.py`: Fixed experiment harness (hardware probe, coding-agent tool-calling bug-fix gate, 16K needle retrieval, c1/c4 decode, cold prefill, prefix-cache speedup, SSH tunnel overhead).
- `THEORY.md`: Measured RTX PRO 6000 bandwidth/FLOPS and exact checkpoint-byte Roofline ceilings.
- `src/inkling_api/`: Colab SSH bridge, Roofline calculator, coding-agent gate, and local Provider API Gateway.
