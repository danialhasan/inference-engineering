# Inference Engineering — OpenResearch

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/danialhasan/inference-engineering/blob/main/experiments/deltanet-triton-autoresearch/notebooks/deltanet_triton_autoresearch_colab.ipynb)

Public systems & kernel engineering research on **2026 hybrid-attention LLM serving** — focused on pushing recurrent-state decode kernels to the hardware HBM roofline and solving speculative decoding state rollback without full recompute or $K\times$ snapshot copies.

---

## Active Experiment: `deltanet-triton-autoresearch`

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

## Hardware Roofline Targets

`bench.py` enforces strict numerical gates (`max_abs_err <= 1e-5` in FP32, `<= 2e-3` in BF16/FP16) before recording any timings, then sweeps `B in [1, 8, 32, 64]` × `K in [1, 4, 8, 16]` against published GPU peak HBM bandwidth:

| Target GPU | Arch | Peak HBM BW | Single-Step Target (`B=32, K=1`) | Speculative Verify Target (`K=8, B=8` vs Snapshot Copy) |
|---|---|---:|---:|---:|
| Colab **T4** | SM75 | `320 GB/s` | ≥ 75% peak (`≥ 240 GB/s`) | ≥ 5.0× – 8.0× speedup |
| Colab **L4** | SM89 | `300 GB/s` | ≥ 78% peak (`≥ 235 GB/s`) | ≥ 5.5× – 8.5× speedup |
| Colab **A100-40GB** | SM80 | `1,555 GB/s` | ≥ 70% peak (`≥ 1,090 GB/s`) | ≥ 6.0× – 9.0× speedup |
| Colab **A100-80GB** | SM80 | `2,039 GB/s` | ≥ 70% peak (`≥ 1,430 GB/s`) | ≥ 6.0× – 9.0× speedup |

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
