# Inference Engineering — OpenResearch

Public systems & kernel engineering research on **2026 hybrid-attention Large Language Model (LLM) serving** — verified on real NVIDIA CUDA silicon (`L4` and `Tesla T4`) under the **AI Science Protocol** (pre-committed kill switches, frozen numerical/system oracles, interleaved null controls, and 1-click Google Colab reproductions).

---

## Verified Live Silicon Experiments

| Experiment | Real Hardware & Model | Headline Live Result | 1-Click Colab |
|---|---|---|---|
| **[1. Gated DeltaNet Triton Kernels & Speculative Rollback](experiments/deltanet-triton-autoresearch/)** | NVIDIA L4 (`SM89`, 22 GB), Triton 3.8 | **`45.16×` BF16 / `45.24×` FP16** geomean speculative rollback speedup (**`108.14×`** at `B=64, K=16`, **`17×`** less High-Bandwidth Memory traffic, **`6/6`** oracle gates); fused group-32 **8-bit integer (`INT8`)** beats native **8-bit floating-point (`FP8`)** by **`4.6×`** lower error | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/danialhasan/inference-engineering/blob/main/experiments/deltanet-triton-autoresearch/notebooks/deltanet_triton_autoresearch_colab.ipynb) |
| **[2. SpecCompact+ (Slot-Parallel Speculative Compaction & Warm KV-Prefix Prefetch)](experiments/speculative-compaction/)** | NVIDIA L4 (`SM89`, 22 GB), `Qwen/Qwen2.5-7B-Instruct` + `1.5B` drafter | **`2.40×` mean / `4.21×` peak** compaction speedup (`15.0s → 6.3s`, **`93.3%`** draft slot acceptance), **`100.0%` (`18/18`)** factual needle retention vs. `72.2%` monolithic `7B`, and **`3.02×`** warm Key-Value prefix Time-to-First-Token speedup (`234.6 ms → 77.6 ms`, **`4.53×`** vs. full context, `6/6` exact first-token match) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/danialhasan/inference-engineering/blob/main/experiments/speculative-compaction/notebooks/spec_compact_colab.ipynb) |
| **[3. Qwen 3.5 Hybrid Model Carving (256-Byte Sublayer Gates + Physical Excision)](experiments/qwen35-model-carving/)** | NVIDIA Tesla T4 (16 GB), `Qwen/Qwen3.5-4B` (`4.21B` frozen weights) | Training only **64 scalar gates (`256 bytes`)** + physical sublayer excision (**`6/6`** exact parity gates) falsified *"scarce Full-Attention never prunes"*: **Gated DeltaNet attention survived longest (`83%–96%` Prose, `75%–92%` Coding)**; Coding vs. Prose inverted layer survival; physical surgery delivered **`1.31×` (`B=1`) / `1.34×` (`B=8`) / `1.38×` (prefill)** real CUDA speedups vs. `0.79×–0.89×` unexcised zero-gating | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/danialhasan/inference-engineering/blob/main/experiments/qwen35-model-carving/notebooks/qwen35_model_carving_colab.ipynb) |
| **[4. vLLM V1 vs SGLang Serving Internals, Prefix Trees & KV Saturation](experiments/sglang-vs-vllm/)** | NVIDIA Tesla T4 (`SM 7.5`, 15 GB), `Qwen/Qwen2.5-3B-Instruct` (`float16`), vLLM `0.34.0` vs SGLang `0.5.23` | **SGLang RadixAttention** beat vLLM V1 16-token block APC on prefix hit rate in every wave (`93.1%` vs `92.1%`, `5.59x` Wave 0->2 gain), yet **vLLM V1** delivered **`2.17x–3.50x` higher throughput and lower `$/1M` output tokens** (`$2.91–$3.98` vs `$9.32–$14.42`) and sustained **`100%` completion at `96.99%` KV usage** (vs SGLang's `300s` timeout cliff at `c>=24`) because Turing `SM 7.5` forces SGLang onto its slower pure-Triton attention backend | CLI: `run_colab_sglang_vs_vllm.py` |

---

## Experiment 2: `speculative-compaction` (`SpecCompact+`)

Live NVIDIA L4 (`bfloat16`, `Qwen/Qwen2.5-7B-Instruct` verifier + `Qwen/Qwen2.5-1.5B-Instruct` drafter; raw receipts in [`results/cuda_spec_compact.json`](experiments/speculative-compaction/results/cuda_spec_compact.json)):

![SpecCompact+ Live NVIDIA L4 Benchmark](experiments/speculative-compaction/results/spec_compact_summary.svg)

| Method | Mean Compaction Latency (ms) | Mean / Peak Speedup | Draft Slot Accept | Factual Retention (`18` Probes) | Next-Turn Task Acc (`6` Cases) | Next-Turn TTFT (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Uncompacted Full Context *(ref)* | — | — | — | — | — | `351.06` *(cold)* |
| `monolithic` (`7B` sequential) | `15,024.8` | `1.00×` | — | `72.2%` *(13/18)* | `50.0%` *(3/6)* | `143.28` *(cold)* |
| `slot_spec_compact` (5-slot parallel) | `6,255.6` | **`2.40×` / `4.21×`** | `93.3%` *(14/15)* | `72.2%` *(13/18)* | `33.3%` *(2/6)* | `234.63` *(cold)* |
| **`spec_compact_plus` (`SpecCompact+`)** | **`6,261.5`** | **`2.40×` / `4.21×`** | **`93.3%`** *(14/15)* | **`100.0%` *(18/18)*** | **`83.3%` *(5/6)*** | **`77.57` *(warm: `3.02×` vs cold, `4.53×` vs full)*** |

**Key Empirical Discovery (`Request-Turn Indexing Bias`):** When the `1.5B` drafter chose raw turns to pin verbatim (`exp0`), it systematically indexed the *user question turn* (e.g., *"Show the exact launch command..."*) rather than the *assistant payload turn* containing the actual command flags, capping retention at `72.2%`. Adding Request-to-Response Turn-Pair Pinning (`user t → t+1` when `t+1` carries higher artifact density) lifted needle retention to **`100.0%` (`18/18`)** while keeping **`93.3%` slot acceptance** and **`6/6` exact first-token match** (`logit_cosine_sim = 0.9991–0.9999`) on pre-warmed Key-Value caches.

---

## Experiment 3: `qwen35-model-carving`

Live NVIDIA Tesla T4 (`float16`, `Qwen/Qwen3.5-4B` 3:1 Gated DeltaNet / Full-Attention hybrid — 24 DeltaNet attention + 8 Full-Attention + 32 SwiGLU Multi-Layer Perceptrons = 64 sublayers; raw receipts in [`results/cuda_carving_results.json`](experiments/qwen35-model-carving/results/cuda_carving_results.json)):

![Qwen 3.5 Model Carving Sublayer Survival Map](experiments/qwen35-model-carving/results/layer_survival.svg)

| Config | Carved Sublayers | Prose Perplexity *(Random Null)* | Coding Perplexity *(Random Null)* | Unexcised Zero-Gated `B=1` | Physically Excised `B=1` | Physically Excised `B=8` | Prefill `B=8` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Dense 0%** | `0/64` | **`15.54`** | **`3.18`** | — | `13.41 tok/s` (`1.00×`) | `101.20 tok/s` (`1.00×`) | `1,393.9 tok/s` (`1.00×`) |
| **Coding −10%** *(Knee)* | `6/64` | **`22.49`** *(52.09)* | **`3.98`** *(5.83)* | `11.65` (`0.87×`) | **`14.73` (`1.10×`)** | **`109.75` (`1.08×`)** | `1,552.6` (`1.11×`) |
| **Prose −20%** | `13/64` | **`55.23`** *(189.34)* | **`7.02`** *(33.98)* | `11.87` (`0.89×`) | **`16.05` (`1.20×`)** | **`122.47` (`1.21×`)** | `1,672.0` (`1.20×`) |
| **Prose −30%** | `19/64` | **`82.12`** *(221.22)* | **`11.93`** *(27.29)* | `11.00` (`0.82×`) | **`16.18` (`1.21×`)** | **`133.80` (`1.32×`)** | `1,865.5` (`1.34×`) |
| **Coding −30%** | `19/64` | `730.38` *(221.22)* | `100.96` *(27.29)* | `10.56` (`0.79×`) | **`17.63` (`1.31×`)** | **`136.08` (`1.34×`)** | **`1,929.1` (`1.38×`)** |

---

## Experiment 1: `deltanet-triton-autoresearch`

**Autoresearch-Optimized Fused Triton Kernels & Speculative Tree-Verify State Rollback for Gated DeltaNet Hybrid Models**

### Why This Bottleneck Matters in 2026

Modern hybrid models (Qwen3.5, Nemotron-H, Mamba-2 / Gated DeltaNet hybrids) replace most quadratic KV-cache layers with linear-time recurrent memory layers whose per-request state is a fixed matrix:

$$S_t \in \mathbb{R}^{B \times H \times d_k \times d_v}$$

During autoregressive decode, serving these layers hits **two compounding bottlenecks**:

1. **The Recurrent-State HBM Bandwidth Wall (Arithmetic Intensity $\approx 2\text{ FLOP/byte}$):**
   Each decode step updates $S_{t-1} \to S_t$ via the gated delta rule:

   $$k_t \leftarrow \text{L2Norm}(k_t), \qquad q_t \leftarrow \text{L2Norm}(q_t)$$

   $$S_t = \exp(g_t)\, S_{t-1} + k_t \otimes \Big(\beta_t \big(v_t - \exp(g_t)\, S_{t-1}^T k_t\big)\Big)^T$$

   $$o_t = \text{scale} \cdot S_t^T q_t$$

   Unfused eager PyTorch dispatches multiple kernels (`L2Norm`, `exp`, `S * alpha`, `einsum`, rank-1 outer product, output projection), streaming the entire $S$ tensor across HBM repeatedly. A fused Triton kernel tiles $S$ into registers (`[BLOCK_K, BLOCK_V]`) and completes the entire step in **1 HBM read + 1 HBM write**.

2. **Speculative Tree-Verification & State Rollback Without $K\times$ VRAM Blowup:**
   Standard KV-cache models rewind rejected speculative draft tokens in $O(1)$ by decrementing a sequence-length pointer. Recurrent Gated DeltaNet states mutate **in-place**, creating a painful choice for draft trees of $K$ candidate tokens:
   - **Naive Recompute:** replay every root-to-node path from committed checkpoint $S_0$ ($O(K^2)$ state reads on a chain).
   - **Snapshot-Per-Node Copy:** materialize `[B, K, H, d_k, d_v]` in HBM ($K\times$ scratch VRAM and $2K + 2$ full HBM state transfers).
   - **Copy-on-Accept Affine Rank-1 Delta Rollback (Branching Trees):** exploit the exact closed form along any tree path $\text{path}(i)$ from $S_0$:

     $$S_i = \gamma_i S_0 + \sum_{j \in \text{path}(i)} c_{i,j}\, k_j u_j^T, \qquad \gamma_i = \exp\!\Big(\sum_{r \in \text{path}(i)} g_r\Big), \quad c_{i,j} = \exp\!\Big(\sum_{r \in \text{after}(j,i)} g_r\Big)$$

     where $u_j = \beta_j (v_j - \hat{v}_j) \in \mathbb{R}^{d_v}$ is **$d_k\times$ ($128\times$) smaller** than a state snapshot. $S_0$ is never overwritten during verify, rollback on `accepted_node == -1` is a zero-op, and no division by $\exp(g_t)$ ever occurs (100% stable even at $g_t = -12$).
   - **Fused SRAM-Resident Speculative Verify (`deltanet_fused_spec_verify_triton`):** holds the `[BLOCK_K, BLOCK_V]` state tile resident in GPU registers across **all $K$ draft steps**, emits every output $o_0 \dots o_{K-1}$, and writes **only** the accepted prefix state $S_{\text{accept}}$ back to HBM — collapsing $2K + 2$ HBM state transfers into **1 HBM read + 1 HBM write** (up to a theoretical $(K+1)\times$ HBM bandwidth reduction).

| Strategy | Extra Scratch Memory | HBM State Transfers ($K$ Draft Tokens) | Rollback on 0 Accepted | Arbitrary Branching Tree |
|---|---:|---:|:---:|:---:|
| Naive Prefix Recompute | $0$ | $O(K^2)$ (chain) / $O(K \cdot D)$ (tree) | Free | Yes |
| Snapshot-Per-Node Copy | $K \cdot B H d_k d_v$ | $2K + 2$ reads+writes | Discard $K$ copies | Yes |
| Copy-on-Accept Delta Rollback | $K \cdot B H d_v$ (**$128\times$ smaller**) | $2$ reads + $1$ write (2-phase) | **Zero-op** | **Yes** |
| **Fused SRAM-Resident Triton** | **$0$** | **$1$ read + $1$ write** | **Branchless in-register** | Linear (1-kernel) + Tree (2-phase Triton) |

---

## Repository Structure

```text
experiments/deltanet-triton-autoresearch/
├── reference.py                 # Exact FP32 oracle: DeltaNet step, 3 rollback strategies, FP8/INT8 state quant
├── kernels/
│   └── deltanet_triton.py       # Guarded Triton 3.x fused step, SRAM-resident spec-verify, tree commit, INT8 step
├── bench.py                     # Strict numerical oracle gate + B x K roofline sweep + ::orx:: telemetry
├── notebooks/
│   └── deltanet_triton_autoresearch_colab.ipynb  # 1-click Colab GPU notebook (T4 / L4 / A100)
├── tests/
│   └── test_deltanet_oracle.py  # Unit tests verifying exact equivalence across 0..K & branching trees
├── program.md                   # Karpathy-style autonomous Triton kernel search program
├── orx/
│   ├── plan.json                # OpenResearch experiment runner contract
│   └── view.xml                 # OpenResearch telemetry dashboard schema
└── results.tsv                  # Experiment log (kept + discarded hypotheses)
```

---

## Hardware Roofline Targets & Live NVIDIA CUDA Results

`bench.py` enforces strict numerical gates (`max_abs_err <= 1e-5` in FP32, `<= 2e-3` in FP16, `<= 4e-3` in BF16 matching IEEE-754 BF16 0.5-ULP rounding) before recording any timings, then sweeps `B in [1, 8, 32, 64]` × `K in [1, 4, 8, 16]` against published GPU peak HBM/GDDR bandwidth:

| Target GPU | Arch | Peak BW | Single-Step Target (`B=32, K=1`) | Speculative Verify Target (`K=8, B=8` vs Snapshot Copy) | Live Status |
|---|---|---:|---:|---:|:---:|
| Colab **T4** | SM75 | `320 GB/s` | ≥ 75% peak (`≥ 240 GB/s`) | ≥ 5.0× – 8.0× speedup | Ready |
| Colab **L4** | SM89 | `300 GB/s` | ≥ 78% peak (`≥ 235 GB/s`) | ≥ 5.5× – 8.5× speedup | **Verified (`30.4×` BF16 / `30.6×` FP16; `97.3%–107.1%` of `cudaMemcpy` ceiling)** |
| Colab **A100-40GB** | SM80 | `1,555 GB/s` | ≥ 70% peak (`≥ 1,090 GB/s`) | ≥ 6.0× – 9.0× speedup | Ready |
| Colab **A100-80GB** | SM80 | `2,039 GB/s` | ≥ 70% peak (`≥ 1,430 GB/s`) | ≥ 6.0× – 9.0× speedup | Ready |

### Live NVIDIA L4 CUDA Run (`SM89`, 22.0 GB VRAM, PyTorch `2.14.1+cu130`, Triton `3.8.0`)

Executed live on Google Colab (`H = 16, d_k = 128, d_v = 128`, raw JSON receipts in [`results/cuda_bench_summary.json`](experiments/deltanet-triton-autoresearch/results/cuda_bench_summary.json) and [`results/cuda_fp16_bench_summary.json`](experiments/deltanet-triton-autoresearch/results/cuda_fp16_bench_summary.json)):

- **Numerical Oracle Gate:** **6/6 PASSED** in both BF16 and FP16 — FP32 exact gates `max_abs_err <= 2.38e-07` (vs `1e-5` limit), FP16 worst error `4.60e-04` (vs `2e-3` limit), BF16 worst error `2.62e-03` (100.00% bit-exact on `o` and 99.9987% bit-exact on `S` vs `reference.py.to(bf16)`).
- **Live Autoresearch Win (`exp1-single-tile`):** Eliminating the second `s_commit` register tile via in-loop accepted-prefix HBM commit (unlocking `BLOCK_V=64, num_warps=2, num_stages=1`), replacing Triton's ~120 µs `@triton.autotune` Python dispatch wrapper with a cached batch-bucketed micro-autotuner (unlocking `BLOCK_V=128` for single-step), and vectorizing branching-tree verify+commit via fused `[K; Q] @ S_0` + `torch.linalg.solve_triangular` boosted geomean speculative speedup by **+97.9%** (`22.87× -> 45.24×` in FP16, `45.16×` in BF16) and branching-tree `K=16` speedup by **3.05×** (`1.43× -> 4.36×`).

#### 1. Single-Step Recurrent Decode Roofline (`K = 1`, BF16)

| Batch | State HBM (MB) | Eager (`bench.py` µs) | Fused Triton (`bench.py` µs) | Speedup vs Eager | `bench.py` BW (% Peak) | Cold-L2 `do_bench` Eager / `torch.compile` / **Triton** (µs) | Cold-L2 Triton vs `compile` | Cold-L2 BW (% of `cudaMemcpy`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.0 | 655.4 | 118.8 | 5.52× | 8.8 GB/s (2.9%) | 78.9 / 28.0 / **10.5** | **2.65×** | 99.4 GB/s (80.2%) |
| 8 | 8.0 | 648.1 | 114.7 | 5.65× | 73.1 GB/s (24.4%) | 198.9 / 102.7 / **39.1** | **2.63×** | 214.5 GB/s (**107.1%**) |
| 32 | 32.0 | 1255.4 | 144.4 | 8.70× | **232.4 GB/s (77.5%)** *(FP16: 290.0 GB/s)* | 1034.9 / 418.3 / **159.1** | **2.63×** | 210.9 GB/s (**98.6%**) |
| 64 | 64.0 | 3271.7 | 361.5 | 9.05× | 185.7 GB/s (61.9%) | 3095.0 / 1605.8 / **309.0** | **5.20×** | **217.2 GB/s (97.3%)** |

*(L4 measured `y.copy_(x)` `cudaMemcpy` ceiling is `216.6 GB/s` at `B=32` and `224.8 GB/s` at `B=64` out of 300 GB/s theoretical GDDR6 peak. Cold-L2 `do_bench` isolates pure GPU kernel execution from single-threaded Python launch latency.)*

#### 2. Speculative Linear Draft Verify + State Rollback (`B × K`, BF16)

Geomean speedup (`K >= 4`): **`45.16×` (BF16)** / **`45.24×` (FP16)** over snapshot-copy rollback. Against naive prefix recompute (`16.8 ms` at `B=1, K=8`; `29.7 ms` at `B=8, K=8`; `80.2 ms` at `B=8, K=16`; `99.3 ms` at `B=32, K=8`), the single-tile fused kernel is **`138×` to `500×` faster**.

| Batch | Draft `K` | Snapshot Copy (µs) | Fused SRAM-Resident (µs) | Speedup vs Snapshot | HBM Traffic Cut | Physical BW (GB/s) | Logical `K`-Step BW (GB/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 2049.0 | 124.9 | **16.40×** | 5.0× | 8.4 | 33.6 |
| 1 | 8 | 3719.2 | 121.9 | **30.52×** | 9.0× | 8.6 | 68.8 |
| 1 | 16 | 7183.4 | 126.0 | **57.03×** | 17.0× | 8.3 | 133.2 |
| 8 | 4 | 2270.2 | 129.0 | **17.60×** | 5.0× | 65.0 | 260.1 |
| 8 | 8 | 4134.9 | 136.2 | **30.36×** | 9.0× | 61.6 | 492.8 |
| 8 | 16 | 7455.9 | 181.3 | **41.14×** *(FP16: 45.83×)* | 17.0× | 46.3 | 740.5 |
| 32 | 4 | 7389.4 | 159.7 | **46.26×** | 5.0× | 210.1 | 840.2 |
| 32 | 8 | 13336.6 | 198.7 | **67.13×** | 9.0× | 168.9 | 1351.3 |
| 32 | 16 | 24867.8 | 282.6 | **87.99×** | 17.0× | 118.7 | **1899.6** |
| 64 | 4 | 19023.9 | 391.2 | **48.63×** | 5.0× | 171.6 | 686.2 |
| 64 | 8 | 35337.2 | 443.4 | **79.70×** | 9.0× | 151.4 | 1210.8 |
| 64 | 16 | 67436.6 | 623.6 | **108.14×** *(FP16: 108.37×)* | 17.0× | 107.6 | **1721.8** |

#### 3. Branching Draft Tree Copy-on-Accept Rollback (`bf = 2`, `B = 8`, BF16)

| Tree Nodes `K` | Snapshot Copy (µs) | Copy-on-Accept Triton (µs) | Speedup vs Snapshot | Scratch VRAM Cut | Extreme-Decay FP32 Error (`g in [-8, -0.01]`) |
|---:|---:|---:|---:|---:|---:|
| 8 | 4019.2 | 1796.1 | **2.24×** *(FP16: 2.30×)* | **128×** | `2.38e-07` |
| 16 | 7576.6 | 1772.6 | **4.27×** *(FP16: 4.36×)* | **128×** | `2.38e-07` |

#### 4. State Quantization Bandwidth-vs-Drift Pareto (16-step rollout on NVIDIA L4 SM89)

| Precision | Bytes/Elem | Compression vs FP32 | Output Max Abs Err | Output RMSE | State Max Abs Err | Notes |
|---|---:|---:|---:|---:|---:|---|
| `fp32` | 4.000 | 1.00× | `0.00e+00` | `0.00e+00` | `0.00e+00` | Exact oracle |
| `fp16` | 2.000 | 2.00× | `3.64e-04` | `2.82e-05` | `1.91e-04` | Best 2-byte accuracy (8× lower RMSE than BF16) |
| `bf16` | 2.000 | 2.00× | `2.14e-03` | `2.26e-04` | `1.73e-03` | Standard training/serving dtype |
| `int8` *(fused Triton group-32)* | 1.125 | **3.56×** | `6.21e-03` | `7.18e-04` | `2.94e-03` | **4.6× lower RMSE than FP8-E4M3FN** at 3.56× compression |
| `fp8_e4m3fn` *(native SM89)* | 1.031 | **3.88×** | `2.98e-02` | `3.29e-03` | `2.37e-02` | Max compression with per-row FP32 scale |

---

## Quickstart

### 1. Run in Google Colab (1-Click GPU Benchmark & Plots)

Click the **Open in Colab** badge at the top (or open [deltanet_triton_autoresearch_colab.ipynb](https://colab.research.google.com/github/danialhasan/inference-engineering/blob/main/experiments/deltanet-triton-autoresearch/notebooks/deltanet_triton_autoresearch_colab.ipynb)), select a **T4 / L4 / A100** runtime, and run all cells.

### 2. Run Locally (CPU / Apple Silicon MPS / Local CUDA)

Requires Python 3.10–3.12 with PyTorch ≥ 2.3 (and Triton 3.x on CUDA GPUs):

```bash
cd experiments/deltanet-triton-autoresearch

# Run unit tests & exact 3-way rollback equivalence proofs
pytest tests/test_deltanet_oracle.py -v

# Run full oracle-gated roofline + speculative rollback + quantization Pareto suite
ORX_RUN=1 python3 bench.py \
  --device auto --dtype auto \
  --batches 1,8,32,64 --draft-ks 1,4,8,16 \
  --orx --json-out results/bench_summary.json
```

### 3. Autonomous Kernel Optimization Loop

See [`experiments/deltanet-triton-autoresearch/program.md`](experiments/deltanet-triton-autoresearch/program.md) for the exact autoresearch loop (`BLOCK_K`/`BLOCK_V`, `num_warps`, `num_stages`, single-tile register-sparing speculative commit, split-K low-batch occupancy, fused branching-tree kernels, and FP8/INT8 state compression) and keep/discard policy logged in `results.tsv`.
