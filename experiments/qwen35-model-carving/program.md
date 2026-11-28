# Hybrid Sublayer Model Carving Research Program (`qwen35-model-carving`)

> **Mission:** Quantify sublayer topological redundancy and real CUDA autoregressive decode speedups when applying **Model Carving** (Zheng & Sharma 2026, Harvard/NYU, *arXiv:2611.27962*) to a pretrained **3:1 Gated DeltaNet / Full-Attention hybrid** (`Qwen/Qwen3.5-4B`: 24 `linear_attn` layers + 8 `self_attn` layers at `L3, 7, 11, 15, 19, 23, 27, 31` + 32 SwiGLU `mlp` layers = 64 sublayers) across **Coding** vs. **Prose** calibration regimes.

---

## 1. Non-Negotiable Soundness & Compute Hygiene Rules

1. **Strict Equivalence & Bypass Oracle Gates (`model_carving.py` & `tests/test_model_carving.py`):**
   - **Dense Gate-1 Equivalence:** Wrapping all 64 sublayers with `g_u = 1.0` MUST yield `max_abs_logit_err <= 1e-6` (`0.0` exact in IEEE-754 arithmetic) against the unwrapped dense model before optimization starts.
   - **Base-Weight Freeze:** 100% of base model weights remain frozen (`requires_grad=False`); ONLY the 64 `float32` scalar gates (`256 bytes`) receive gradients.
   - **Physical Excision Parity Gate:** Before recording any throughput timing for a carved topology `g in {0, 1}^64`, `verify_physical_carving_parity` MUST verify:
     1. Prefill logit parity between binary-gated and physically excised models (`max_abs_err <= 1e-4` in BF16/FP16, `<= 1e-5` in FP32).
     2. Cached autoregressive decode (`use_cache=True`) vs. uncached full-prefix decode parity — including when `L3` (the first `full_attention` layer queried by `Qwen3_5DynamicCache.get_seq_length()`) is carved!
2. **Matched-Cardinality Domain Comparison (Zero Entropy-Scale Confounding):**
   - Coding (`mbpp` + `humaneval`) and Prose (`wikitext-2`) have different baseline per-token entropies. Comparing unconstrained fixed-`lambda` runs would confound domain topology differences with total prune count.
   - All runs auto-calibrate initial gate pressure $\lambda_0$ from the step-0 marginal gradient distribution $\nabla_{\mathbf{g}} \mathcal{L}_{\text{CE}}(\mathbf{1})$, adapt $\lambda_t$ via dual sparsity control under concave logarithmic L1 pressure $\psi(g_u) = \frac{\ln(g_u + \epsilon) - \ln \epsilon}{\ln(1 + \epsilon) - \ln \epsilon}$, and progressively latch redundant sublayers into the permanent $g_u = 0$ absorbing state to hit **exact matched sublayer budgets** (`10% = 6/64`, `20% = 13/64`, `30% = 19/64`).
3. **Cross-Domain Evaluation + Matched Random Null Controls:**
   - Every carved model is evaluated on **strictly held-out** splits of **both** Prose (`wikitext-2` test) and Coding (`mbpp` test + `openai_humaneval` test) alongside matched-cardinality random-carving null controls.
4. **Colab GPU Hygiene:**
   - Isolate CLI state (`--config /tmp/colab-carving.json`) and immediately release VMs (`colab stop`) once JSON receipts and plots are downloaded.

---

## 2. Pre-Committed Hypotheses & Falsification Criteria

| ID | Hypothesis | Pre-Committed Falsification / Confirmation Criterion | Live `Qwen/Qwen3.5-4B` Verdict |
|---|---|---|---|
| **H1 (Full-Attention Bottleneck in 3:1 Hybrids)** | Because `Qwen/Qwen3.5-4B` already compresses quadratic attention to only 8 `self_attn` layers (`25%` of blocks), `Full_attn` layers act as scarce global KV-retrieval bottlenecks and exhibit higher survival rates than `DeltaNet_attn` and/or `MLP` sublayers under Model Carving. | Falsified if `Full_attn` survival rate at 20%–30% total pruning is `<=` `DeltaNet_attn` AND `<=` `MLP` survival rate on both domains. | **FALSIFIED on Prose (`DeltaNet_attn` survives highest at `83.3%–95.8%` vs `Full_attn` `50.0%–75.0%`); PARTIAL on Coding (`Full_attn` `75.0%` ties `DeltaNet_attn` `75.0%` and beats `All_MLP` `65.6%` at 30%)** |
| **H2 (Coding vs. Prose Topological Divergence)** | Coding calibration (exact multi-token identifier copying, bracket/indentation tracking) penalizes carving `Full_attn` / retrieval-critical sublayers more strongly than Prose calibration, producing distinct carved layer sets and better held-out Code PPL at matched sparsity. | Falsified if Coding-calibrated and Prose-calibrated 20%–30% carved masks are identical (`Jaccard == 1.0`) or Coding-calibrated carving fails to beat Prose-calibrated carving on held-out Code PPL. | **CONFIRMED at 10% (`3.98` vs `6.90` Code PPL; `87.5%` vs `75.0%` `Full_attn` survival) + Revealed Depth-Band Inversion (`L0–9` `90%` survival on Code vs `50%` on Prose; `L21–31` `95.5%` on Prose vs `54.5%` on Code)** |
| **H3 (Physical Surgery vs. Zero-Gating Speedup)** | Multiplying a sublayer's output by `g = 0` without excising its `RMSNorm`, projections, and residual add yields `~1.00x` decode speedup, whereas physical sublayer excision yields monotonic CUDA decode speedups roughly proportional to excised active compute/memory traffic. | Falsified if physically carved CUDA decode `tokens/sec` at 20%–30% pruning fails to exceed both dense (`1.00x`) and unexcised zero-gated (`g in {0,1}`) throughput by `>= +10%`. | **CONFIRMED (`1.20x–1.34x` physical CUDA decode speedup vs `0.79x–0.89x` unexcised zero-gated, i.e. `+52%` to `+67%` faster than zero-gating, `0.00e+00` parity error)** |

---

## 3. Reproducible Execution Loop

```bash
cd experiments/qwen35-model-carving

# 1. Fast local verification (<10s on CPU)
pytest tests/test_model_carving.py -v
ORX_RUN=1 python3 model_carving.py --smoke-test --orx --out results/smoke_carving_results.json

# 2. Live Qwen/Qwen3.5-4B GPU run (L4 / A100 in bf16)
ORX_RUN=1 python3 model_carving.py \
  --model Qwen/Qwen3.5-4B \
  --dtype bfloat16 \
  --prune-ratios 0.10,0.20,0.30 \
  --steps 60 \
  --decode-batches 1,8 \
  --orx \
  --out results/cuda_carving_results.json

# 3. Generate publication SVG/PNG plots
python3 plot_carving.py --input results/cuda_carving_results.json --out-dir results
```
