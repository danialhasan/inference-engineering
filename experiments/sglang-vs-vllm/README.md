# vLLM V1 vs SGLang: Serving Internals, Prefix Trees, and Tight-VRAM Saturation Economics

![Exp 1 Hierarchical Agentic Prefix-Tree Reuse](figures/fig_exp1_prefix_tree.png)

Controlled, apples-to-apples live-GPU benchmark comparing **vLLM V1** (`0.34.0`) and **SGLang** (`0.5.23`) serving `Qwen/Qwen2.5-3B-Instruct` (`float16`, `max_model_len=8192`) in isolated Python `3.12` virtual environments on matching **NVIDIA Tesla T4 (`15.0 GB`, Turing `SM 7.5`, driver `580.82.07`)** silicon across three production serving regimes.

## 1-Command Run & Verification

```bash
# Fast local unit tests (< 1s, zero GPU required)
pytest -q tests/test_sglang_vs_vllm.py

# Full live-GPU benchmark on Colab (allocates fastest available H100/A100/L4/T4)
python3 run_colab_sglang_vs_vllm.py --gpus H100,A100,L4,T4 --model auto
```

## Headline Systems Findings (Live `Tesla T4`, `SM 7.5`, Pricing Reference: `\$0.45/hr`)

### 1. Exp 1: Hierarchical Coding-Agent Prefix Tree (`RadixAttention` vs 16-Token Block-Hash APC)

Across 2 strictly disjoint repeated trials (`4` roots x `3` branches x `2` leaves = `24` requests per trial; Wave 0 cold roots -> Wave 1 shared `1.8K` roots -> Wave 2 deep `2.7K` shared branches):

| Wave (Mean of 2 Disjoint Trials) | vLLM V1 Prefix Hit | SGLang Prefix Hit | vLLM V1 Median TTFT | SGLang Median TTFT | vLLM V1 Output tok/s | SGLang Output tok/s |
|---|---:|---:|---:|---:|---:|---:|
| **Wave 0 (Cold Root)** | `0.00%` | **`0.89%`** | **`9.14s`** | `38.28s` | **`21.75`** | `6.16` |
| **Wave 1 (Shared Root `1.8K`)** | `61.32%` | **`62.12%`** | **`9.02s`** | `45.46s` | **`37.52`** | `10.14` |
| **Wave 2 (Deep Branch `2.7K`)** | `92.11%` | **`93.07%`** | **`2.50s`** | `11.79s` | **`74.74`** | `34.44` |

- **Cache granularity winner (`SGLang RadixAttention`):** SGLang's token-granular radix tree beat vLLM V1's 16-token block-hash Automatic Prefix Caching (APC) on hit rate in **every wave of both trials** (`+0.80` to `+0.96` percentage points, avoiding boundary truncation losses) and produced a **`5.59x`** Wave 0 -> Wave 2 throughput jump (`6.16 -> 34.44 tok/s`, vs `3.44x` on vLLM V1).
- **Attention backend winner (`vLLM V1` on Turing `SM 7.5`):** Despite slightly lower cache hit rate, vLLM V1 delivered **`2.17x` higher Wave 2 throughput (`74.74` vs `34.44 tok/s`)**, **`4.72x` lower Wave 2 TTFT (`2.50s` vs `11.79s`)**, and **`3.20x` lower overall serving cost (`\$2.91` vs `\$9.32` per 1M output tokens)** because on Turing `SM 7.5`, SGLang falls back to its pure-Triton attention backend (`--attention-backend triton`) whereas vLLM V1 uses compiled Turing attention kernels.

### 2. Exp 2: Chunked-Prefill vs Decode Interference Pareto Sweep (`c=16`, Disjoint `2.4K` Prompts)

![Exp 2 Chunked-Prefill vs Decode Pareto Sweep](figures/fig_exp2_chunk_pareto.png)

| Chunk Budget | vLLM V1 TTFT p95 | vLLM V1 TPOT p95 | vLLM V1 Output tok/s | vLLM V1 `$/1M` Out | SGLang TTFT p95 | SGLang TPOT p95 | SGLang Output tok/s | SGLang `$/1M` Out |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`512`** | `39.03s` | **`342.7ms`** | **`40.69`** | **`\$3.07`** | `152.59s` | `1202.5ms` | `11.63` | `\$10.75` |
| **`1024`** | `38.79s` | `347.6ms` | `40.15` | `\$3.11` | `152.86s` | `1192.3ms` | `11.72` | `\$10.67` |
| **`2048`** | **`38.62s`** | `344.1ms` | `39.71` | `\$3.15` | `155.46s` | `1179.8ms` | **`11.77`** | **`\$10.62`** |
| **`4096`** | `42.51s` | `372.0ms` | `37.22` | `\$3.36` | `155.23s` | `1174.5ms` | `11.64` | `\$10.74` |

On vLLM V1, pushing chunk width from `512–2048` up to `4096` degraded both tail prefill latency (`38.6s -> 42.5s`) and decode Time-Per-Output-Token (TPOT p95 `342.7ms -> 372.0ms`), increasing serving cost by `+9.3%` (`\$3.07 -> \$3.36 / 1M` output tokens). Across all four chunk sizes, vLLM V1 delivered **`3.38x–3.50x` lower `$/1M output tokens`** than SGLang on `SM 7.5`.

### 3. Exp 3: Tight-VRAM KV-Cache Saturation & Head-of-Line Timeout Collapse (`mem_fraction=0.58`)

![Exp 3 Tight-VRAM KV Saturation and Economics](figures/fig_exp3_saturation_economics.png)

| Concurrency | vLLM V1 Ok | vLLM V1 Peak KV | vLLM V1 Out tok/s | vLLM V1 `$/1M` Out | SGLang Ok | SGLang Peak KV | SGLang Out tok/s | SGLang `$/1M` Out |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`c=8`** | `24/24` | `59.81%` | `30.22` | `\$4.14` | `24/24` | `44.00%` | `8.67` | `\$14.42` |
| **`c=16`** | `24/24` | `96.75%` | `31.61` | **`\$3.95`** | `24/24` | `87.00%` | `8.80` | `\$14.21` |
| **`c=24`** | **`24/24`** | `96.87%` | **`31.59`** | **`\$3.96`** | `0/24` (timeout) | `94.00%` | `0.00` | N/A |
| **`c=32`** | **`32/32`** | `96.99%` | **`31.43`** | **`\$3.98`** | `0/32` (timeout) | `95.00%` | `0.00` | N/A |

- **Sustained saturation stability vs timeout collapse:** vLLM V1 sustained `100%` request completion (`104/104` across `c=8..32`) at up to **`96.99%` live KV occupancy** with zero preemptions and flat `\$3.95–\$3.98 / 1M` output token cost. Under the identical `300s` HTTP client timeout, SGLang's slower Triton prefill backed up the waiting queue past `300s` at `c=24` (`94%` KV) and `c=32` (`95%` KV), causing a `0%` completion cliff.
- **Cross-engine greedy canary parity (`3/4` exact byte-for-byte):** Both engines produced identical strings on `canary_math`, `canary_code`, and `canary_list`, with one benign FP16 first-token tiebreak on `canary_sys` confirming weight and numerical fidelity.

### Production Infrastructure Takeaway

Cache-data-structure advantages (`RadixAttention` token granularity vs 16-token block hashing) are real and measurable (`+0.8%` to `+1.0%` higher hit rates on every wave), **but attention kernel backend compatibility on the target GPU architecture dominates serving economics (`3.2x–3.5x` `$/1M` tokens and queue-timeout resilience)**. Before choosing SGLang over vLLM on older Turing (`SM 7.5`) or non-FlashInfer-tuned silicon, always benchmark raw attention-backend throughput first.

## Receipts & Provenance

- Merged live-silicon master receipt: [sglang_vs_vllm_master.json](results/live_sglang_merge/sglang_vs_vllm_master.json)
- Raw vLLM V1 receipt & server logs: [vllm_results.json](results/live_run/vllm_results.json)
- Raw SGLang receipt & server logs: [sglang_results.json](results/live_sglang_merge/sglang_results.json)
