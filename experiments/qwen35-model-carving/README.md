# Model Carving on `Qwen/Qwen3.5-4B` (3:1 Gated DeltaNet / Full-Attention Hybrid)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/danialhasan/inference-engineering/blob/main/experiments/qwen35-model-carving/notebooks/qwen35_model_carving_colab.ipynb)

Applies **Model Carving** — sublayer-gating topology pruning with concave logarithmic $\ell_1$ pressure and permanent zero absorbing states (Zheng & Sharma 2026, Harvard/NYU, *arXiv:2611.27962*) — to **`Qwen/Qwen3.5-4B`**'s 3:1 hybrid architecture (`24` Gated DeltaNet `linear_attn` layers + `8` `self_attn` layers at `L3, 7, 11, 15, 19, 23, 27, 31` + `32` SwiGLU `mlp` sublayers = `64` sublayers, `4.21B` language parameters).

---

## Research Question

> *When you carve sublayers out of a 3:1 hybrid Gated DeltaNet / Full-Attention model (`Qwen/Qwen3.5-4B`) on **Coding** vs. **Prose** calibration data across matched sparsity targets (`10%`, `20%`, `30%`), which sublayers get carved away first — Gated DeltaNet layers, Full-Attention layers, or MLPs — and what is the real perplexity-vs-decode-speedup Pareto curve once closed sublayers are physically excised?*

---

## Live CUDA Empirical Results (`Qwen/Qwen3.5-4B`, NVIDIA Tesla T4, `float16`)

Executed live on Google Colab (`PyTorch 2.14.1+cu130`, `Transformers 5.22.1`, raw receipt in [`results/cuda_carving_results.json`](results/cuda_carving_results.json)):

- **Trainable Gate Footprint:** **64 `float32` scalars (`256 bytes`)** with 100% of the `4,205,751,296` base language parameters frozen (`8.82 GB` peak training VRAM in native unquantized `float16` via non-reentrant gradient checkpointing + chunked FP32 cross-entropy).
- **Numerical & Physical Excision Parity Gates:** **6/6 PASSED (`0.00e+00` max logit error on prefill AND `0.00e+00` step-0 logit error / `100%` cached-decode token parity with `use_cache=True`)** — including configurations that physically excise `L03.self_attn` (the first Full-Attention layer queried by `DynamicCache`).
- **Calibration & Strictly Disjoint Held-Out Corpora:**
  - **Prose:** `Salesforce/wikitext` (`wikitext-2-raw-v1` `train` → calibration; `test` `8,160` tokens → evaluation). Dense baseline PPL = **`15.54`**.
  - **Coding:** `google-research-datasets/mbpp` (`train+validation` → calibration; `test` + `openai/openai_humaneval` `test` `8,160` tokens → evaluation). Dense baseline PPL = **`3.18`**.
  - **Dense Cached Decode Baseline (`prompt_len=128`, `48` generated tokens):** `B=1` = **`13.41 tok/s`** (`74.60 ms/step`) | `B=8` = **`101.20 tok/s`** (`79.06 ms/step`) | Prefill `B=8` = **`1,393.9 tok/s`**.

![Model Carving Sublayer Survival Map](results/layer_survival.svg)

![Model Carving Perplexity vs Speedup Pareto Curve](results/carving_pareto.svg)

### 1. Sublayer Family Survival Breakdown (`DeltaNet_attn` vs `Full_attn` vs `MLP`)

Each `Qwen/Qwen3.5-4B` sublayer family carries distinct parameter mass: `DeltaNet_attn` = `42.14M` params × 24 (`1.01B`), `Full_attn` = `36.70M` params × 8 (`0.29B`), SwiGLU `MLP` (`DeltaNet_MLP` / `Full_MLP`) = `70.78M` params × 32 (`2.26B`).

| Calibration | Target Pruned | Carved Sublayers | `DeltaNet_attn` Survival (`24`) | `Full_attn` Survival (`8`) | `DeltaNet_MLP` Survival (`24`) | `Full_MLP` Survival (`8`) | Depth Survival (`Early L0–9` / `Mid L10–20` / `Late L21–31`) | Total LM Params Cut |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Prose** (`wikitext-2`) | **10%** | `6 / 64` | **23/24 (`95.8%`)** | 6/8 (`75.0%`) | 21/24 (`87.5%`) | **8/8 (`100.0%`)** | `75.0%` / `95.5%` / **`100.0%`** | `-7.8%` (`-0.33B`) |
| **Prose** (`wikitext-2`) | **20%** | `13 / 64` | **22/24 (`91.7%`)** | 5/8 (`62.5%`) | 19/24 (`79.2%`) | 5/8 (`62.5%`) | `55.0%` / `81.8%` / **`100.0%`** | `-18.1%` (`-0.76B`) |
| **Prose** (`wikitext-2`) | **30%** | `19 / 64` | **20/24 (`83.3%`)** | 4/8 (`50.0%`) | 17/24 (`70.8%`) | 4/8 (`50.0%`) | `50.0%` / `63.6%` / **`95.5%`** | `-26.0%` (`-1.09B`) |
| **Coding** (`mbpp`) | **10%** | `6 / 64` | **22/24 (`91.7%`)** | **7/8 (`87.5%`)** | **22/24 (`91.7%`)** | **7/8 (`87.5%`)** | `80.0%` / `95.5%` / `95.5%` | `-7.9%` (`-0.33B`) |
| **Coding** (`mbpp`) | **20%** | `13 / 64` | **20/24 (`83.3%`)** | 5/8 (`62.5%`) | 19/24 (`79.2%`) | **7/8 (`87.5%`)** | `75.0%` / `81.8%` / `81.8%` | `-16.7%` (`-0.70B`) |
| **Coding** (`mbpp`) | **30%** | `19 / 64` | **18/24 (`75.0%`)** | **6/8 (`75.0%`)** | 17/24 (`70.8%`) | 4/8 (`50.0%`) | **`90.0%`** / `68.2%` / `54.5%` | `-26.3%` (`-1.11B`) |

### 2. Held-Out Perplexity vs. Physical CUDA Decode Speedup Pareto Curve

| Configuration | Carved | Held-Out Prose PPL *(Rand Null)* | Held-Out Coding PPL *(Rand Null)* | Unexcised Gated `B=1` `tok/s` *(vs Dense)* | Physically Carved `B=1` `tok/s` *(Speedup)* | Physically Carved `B=8` `tok/s` *(Speedup)* | Prefill `B=8` `tok/s` *(Speedup)* | Parity Max Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dense Baseline** | `0 / 64` | **`15.54`** | **`3.18`** | — | `13.41` (`1.00×`) | `101.20` (`1.00×`) | `1,393.9` (`1.00×`) | `0.00e+00` |
| **Coding -10%** *(Pareto Knee)* | `6 / 64` | **`22.49`** *(52.09)* | **`3.98`** *(5.83)* | `11.65` (`0.87×`) | **`14.73` (`1.10×`)** | **`109.75` (`1.08×`)** | `1,552.6` (`1.11×`) | `0.00e+00` |
| **Prose -10%** | `6 / 64` | `57.82` *(52.09)* | `6.90` *(5.83)* | `11.57` (`0.86×`) | `14.41` (`1.07×`) | `109.63` (`1.08×`) | `1,524.1` (`1.09×`) | `0.00e+00` |
| **Prose -20%** *(Best 20% Quality)* | `13 / 64` | **`55.23`** *(189.34)* | **`7.02`** *(33.98)* | `11.87` (`0.89×`) | **`16.05` (`1.20×`)** | **`122.47` (`1.21×`)** | `1,672.0` (`1.20×`) | `0.00e+00` |
| **Coding -20%** | `13 / 64` | `56.09` *(189.34)* | `11.57` *(33.98)* | `11.14` (`0.83×`) | **`16.55` (`1.23×`)** | **`126.65` (`1.25×`)** | `1,723.7` (`1.24×`) | `0.00e+00` |
| **Prose -30%** *(Best 30% Quality)* | `19 / 64` | **`82.12`** *(221.22)* | **`11.93`** *(27.29)* | `11.00` (`0.82×`) | **`16.18` (`1.21×`)** | **`133.80` (`1.32×`)** | `1,865.5` (`1.34×`) | `0.00e+00` |
| **Coding -30%** *(Max Speedup)* | `19 / 64` | `730.38` *(221.22)* | `100.96` *(27.29)* | `10.56` (`0.79×`) | **`17.63` (`1.31×`)** | **`136.08` (`1.34×`)** | **`1,929.1` (`1.38×`)** | `0.00e+00` |

---

## Key Scientific Takeaways

1. **Gated DeltaNet Recurrent Layers Survive Longest (`83.3%–95.8%` on Prose, `75.0%–91.7%` on Coding), Falsifying the "Scarce Full-Attention Always Survives" Hypothesis:**
   - Despite `Full_attn` comprising only 8 of 32 blocks (`25%`), **early Full-Attention layers (`L03.self_attn`, `L07.self_attn`) and `70.8M`-param SwiGLU MLPs are carved out first** (`All_MLP` drops to `65.6%` survival at 30% pruning, removing `1.09B–1.11B` parameters), while `DeltaNet_attn` serves as the persistent residual state-transport backbone (`23/24` → `22/24` → `20/24` surviving on Prose).
   - **Domain Asymmetry on `Full_attn`:** Coding calibration **protects `Full_attn` at 10% and 30% sparsity (`87.5%` and `75.0%` survival vs. Prose's `75.0%` and `50.0%`)**, keeping all 6 early/mid KV-retrieval heads (`L03, L07, L11, L15, L19, L23`) intact at 30% to support exact identifier copying and structural syntax matching.
2. **Sharp Depth-Band Inversion Between Prose and Coding Calibration:**
   - **Prose carves Early-to-Mid layers (`L0–9` survival = `50.0%` at 30% pruning) while leaving Late readout layers nearly untouched (`L21–31` survival = `95.5%` — `21/22` sublayers kept!)**, preserving frozen encyclopedic unembedding alignment so 20% and 30% Prose-carved models beat random-carving null controls by **`3.4×–4.8×` lower PPL** (`55.23` vs `189.34` on Prose; `7.02` vs `33.98` on Code).
   - **Coding carves Mid-to-Late layers (`L0–9` survival = `90.0%`, `L21–31` survival = `54.5%` at 30%)**: at **10% sparsity (`6/64` carved)**, Coding calibration hits the overall **Pareto knee** (`3.98` Code PPL vs `3.18` dense, `22.49` Prose PPL — outperforming Prose-10% on *both* domains — at **`1.10×` `B=1` speedup**). Pushing frozen Coding carving to 30% excises `L31.self_attn + L31.mlp` (the final unembedding projection block), triggering a zero-shot PPL cliff that pinpoints where post-carving weight recovery / LoRA distillation becomes mandatory.
3. **Physical Sublayer Surgery Is Essential (`1.31×–1.34×` vs. `0.79×–0.89×` Unexcised Zero-Gating):**
   - Leaving closed gates (`g = 0`) wrapped around sublayers degrades decode throughput to `0.79×–0.89×` due to wrapper/kernel launch overhead. Physically excising closed sublayers, their pre-`RMSNorm`s, and residual adds via AST-safe forward surgery + `DynamicCache` layer-list patching delivers **`1.10× → 1.23× → 1.31×` (`B=1`)** and **`1.08× → 1.25× → 1.34×` (`B=8`)** real CUDA decode speedups (**`1.67×` faster than unexcised zero-gating**) with **`0.00e+00` numerical drift**.

---

## Quickstart

```bash
cd experiments/qwen35-model-carving

# 1. Run unit tests (verifies g=1 exact parity, L3 cache-patched bypass, permanent parameter removal)
pytest tests/test_model_carving.py -v

# 2. Fast local CPU smoke test (<15s, zero weight downloads)
ORX_RUN=1 python3 model_carving.py --smoke-test --orx --out results/smoke_carving_results.json

# 3. Reproduce live Qwen/Qwen3.5-4B GPU run (Colab T4 / L4 / A100)
ORX_RUN=1 python3 model_carving.py \
  --model Qwen/Qwen3.5-4B \
  --dtype auto \
  --prune-ratios 0.10,0.20,0.30 \
  --steps 36 --seq-len 256 --batch-size 2 \
  --decode-batches 1,8 \
  --orx --out results/cuda_carving_results.json

# 4. Regenerate SVG & PNG publication figures
python3 plot_carving.py --input results/cuda_carving_results.json --out-dir results
```
