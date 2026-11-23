# Theoretical Roofline Ceilings — Inkling 2 Mini on Colab G4 (RTX PRO 6000 Blackwell)

## 1. Measured Hardware (not spec sheet)

Measured directly on this session's Colab G4 GPU (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `sm_120`, 188 SMs, 94.97 GiB GDDR7, Driver 580.82.07, CUDA 13.0):

| Resource | Measured | Notes |
|---|---:|---|
| Device-to-device memory bandwidth | **1,459.7 GB/s** | 512 MiB PyTorch copy (`2 * 512 MiB / dt`) |
| BF16 GEMM throughput (4096³) | **377.5 TFLOPS** | PyTorch cuBLAS BF16 |
| BF16 GEMM throughput (8192³) | **409.7 TFLOPS** | Sustained larger GEMM |
| BF16 Roofline ridge point | **280.7 FLOPs/byte** | Above = compute-bound; below = bandwidth-bound |
| Colab billing rate | **10.05 units/hr** | ~\$1.00/hr at ~\$0.10/unit (~99.5 hrs on 1,000-unit Ultra balance) |

## 2. Inkling 2 Mini Checkpoint Bytes (measured from safetensors headers)

Revision `b85c3cfa615fc413cc9af3379f491b963f3b586a` (`19.53 GB` main + `0.64 GB` DSpark MTP draft):

- **Looped Transformer + Sparse MoE:** 24 physical decoder layers split into Prelude (L0–5), Looped Core (L6–17, executed **3× per token** = 36 passes), and Coda (L18–23) → **48 total layer-visits per token**.
- **MoE:** 128 routed experts, top-8 active per layer (`8/128 = 6.25%`). L0–19 experts are **NVFP4**, L20–23 experts are **MXFP8**.
- **Hybrid Sliding-Window + Global Attention:** 20 local sliding-window layers (`W = 1024`) + 4 global layers (L5, L11, L17, L23). Across 48 layer-visits: **40 local (`W=1024`) + 8 global**.

| Component | Total Stored (GB) | Read per `c1` Decode Token (GB) | Share of `c1` Step |
|---|---:|---:|---:|
| Prelude dense (L0–5, BF16) | 0.3272 | 0.3272 | 5.9% |
| Core dense (L6–17, BF16 × **3 passes**) | 0.7110 | **2.1330** | **38.4%** |
| Coda dense (L18–23, BF16) | 0.3272 | 0.3272 | 5.9% |
| LM head (`unembed.weight`, BF16, 201K vocab) | 0.9263 | **0.9263** | **16.7%** |
| Prelude experts (L0–5 NVFP4 × 8/128) | 3.4399 | 0.2150 | 3.9% |
| Core experts (L6–17 NVFP4 × 8/128 × **3 passes**) | 6.8797 | **1.2900** | **23.2%** |
| Coda experts (L18–19 NVFP4, L20–23 MXFP8 × 8/128) | 5.3509 | 0.3344 | 6.0% |
| Misc LLM (attn_res, cross-pass queries) | 0.0010 | 0.0010 | <0.1% |
| Vision tower (`model.visual.*`, text decode = 0) | 0.6365 | 0.0000 | — |
| **Total text decode weights (short context)** | **18.89 GB** | **5.554 GB/tok** | **100%** |

## 3. Practical Ceilings

### Decode (Memory-Bandwidth Bound)
- **Short context `c1` (no speculation):** `1,459.7 GB/s ÷ 5.554 GB/tok` = **`262.8 tok/s`**
- **16K context `c1` (BF16 KV):** `+0.684 GB KV` → `6.238 GB/tok` → **`234.0 tok/s`** (FP8 KV: **`247.6 tok/s`**)
- **128K context `c1` (BF16 KV):** `+4.46 GB KV` → `10.02 GB/tok` → **`145.7 tok/s`** (FP8 KV: **`187.5 tok/s`**)
- **Concurrent `c4` (short context, no speculation):** Dense weights + LM head are shared across the 4 streams; routed expert union grows to `1 - (120/128)^4 = 22.75%` → `10.41 GB/step` for 4 tokens = `2.60 GB/tok` → **`560.8 tok/s` aggregate** (`140.2 tok/s/stream`)!
- **DSpark speculative decoding (`block_size=8` parallel block-diffusion drafter):** Reads the `0.636 GB` 3-layer draft + `0.926 GB` LM head ONCE per draft round in parallel (`1.56 GB`), amortizing the target pass across accepted tokens (`a ≈ 3.2–4.0`):
  - `k=7, a=4.0` (8 verify tokens, expert union 40.3%): `17.14 GB ÷ 4.0 = 4.29 GB/tok` → **`340.6 tok/s`** ceiling!
  - `k=3, a=3.2` (4 verify tokens, expert union 22.8%): `11.97 GB ÷ 3.2 = 3.74 GB/tok` → **`390.2 tok/s`** ceiling! (Notice the MoE expert-union tradeoff: proposing MORE draft tokens increases the number of unique experts loaded in the verify step!)

### KV Cache Capacity (94.97 GiB VRAM @ 0.90 util ≈ 91.8 GB usable, ~65 GB free for KV)
- Only **8 global layer-visits** grow linearly past 1,024 tokens (`8 × 2 × 8 × 128 × 2 B = 32,768 B/tok = 32 KB/tok` in BF16; `16 KB/tok` in FP8), plus a fixed `167.8 MB` (`83.9 MB` FP8) for the 40 sliding-window passes.
- One 128K-token coding session takes only **~4.46 GB** in BF16 (**~2.23 GB** in FP8) → ~14 concurrent 128K sessions in BF16 (~29 in FP8)!

### Prefill (Compute Bound, practical MFU = 50%)
- Effective active linear FLOPs: `2 × 5.4B = 10.8 GFLOPs/tok`.
- At 409.7 TFLOPS BF16 (50% MFU = 204.8 TFLOPS): **~18,400 tok/s** at 4K context, **~17,000 tok/s** at 16K context (higher when NVFP4/MXFP8 tensor cores accelerate MoE layers beyond BF16 peak!).
