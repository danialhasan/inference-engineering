# Upstream Disclosure Draft 01: `ApplyConfig` Tolerance Conjunction and `ApplyTable` Hardware-Blind / Partial-Pass Promotion

- **Status:** LOCAL DRAFT ONLY (held for human review; not yet submitted upstream)
- **Target Repository:** `flashinfer-ai/flashinfer-bench` (pinned commit `15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee`)
- **Dataset Verified:** `flashinfer-ai/flashinfer-trace` (pinned commit `da915083d4c7c5e61aa3005e3d17ae488e0fc71c`)
- **Empirical Silicon Verification:** Colab `NVIDIA A100-SXM4-40GB` (`sm_80`, driver `580.82.07`, `torch 2.14.1+cu130`, `flashinfer 0.7.6.post1`)

---

## Summary of Three Defects in the `apply()` Promotion Table

### 1. Default `ApplyConfig(max_atol=1e-2, max_rtol=1e-5)` Drops Most Officially `PASSED` Attention Traces
- **Primary Source:** `flashinfer_bench/apply/config.py:16-19` sets `max_atol=1e-2, max_rtol=1e-5`. `flashinfer_bench/data/trace_set.py:277-285` (`filter_traces`) enforces logical conjunction (`max_absolute_error <= max_atol and max_relative_error <= max_rtol`), whereas `DefaultEvaluator` (`flashinfer_bench/bench/evaluators/default.py:141-156`) evaluates elements with disjunction (`abs_err <= atol or rel_err <= rtol`).
- **Why It Triggers in BF16/FP16 Attention:** Near-zero attention outputs routinely exhibit `max_absolute_error <= 1e-2` while `max_relative_error` exceeds `1e-5` by orders of magnitude (`abs_err / (|ref| + 1e-8)`).
- **Empirical Impact:**
  - Across all 4 attention op families in `flashinfer-trace`, `2,022 / 2,120` (`95.38%`) officially `PASSED` traces are dropped by `filter_traces` under default `ApplyConfig` (`100%` of `mla_paged` and `95.1%` of `gqa_paged`).
  - Across the `40` attention definitions (`38` with `>0` passed keys) swept by `ApplyTable._sweep_def`, `430 / 495` (`86.87%`) unique workload keys drop to fallback under default `ApplyConfig` (for `mla_paged_decode_h16_ckv512_kpe64_ps1`, `0 / 73` keys survive).

### 2. Hardware-Blind `ApplyTable` Selection Dispatches B200-Only Kernels onto Incompatible GPUs
- **Primary Source:** `flashinfer_bench/apply/table.py:188-236` (`ApplyTable._sweep_def`) and `data/trace_set.py:259-290` (`filter_traces`) never inspect `trace.evaluation.environment.hardware` or live CUDA compute capability (`torch.cuda.get_device_capability()`).
- **Empirical Impact:** On live `NVIDIA A100-SXM4-40GB` (`sm_80`), `ApplyTable._build` promoted `NVIDIA B200`-only traces directly into the active dispatch table. Compiling B200-passing FP8 Triton winner `gpt-5-2025-08-07_triton_e4fddf` (`19/19 PASSED` on B200) on `A100 SM 8.0` crashes with `ValueError("type fp8e4nv not supported in this architecture")`.

### 3. Partial-Pass Solutions Promoted as `def_best` Despite Failing Most Workloads
- **Primary Source:** `flashinfer_bench/apply/table.py:214-236` counts per-key wins strictly among `PASSED` traces without checking whether the winning solution failed other workloads for the same definition.
- **Empirical Impact:** On `gqa_paged_prefill_causal_h32_kv8_d128_ps1`, `ApplyTable._build` promoted `gpt-5_cuda_21ea96` as `def_best` even though it recorded **`2 PASSED` and `36 FAILED`** traces in `flashinfer-trace`.

---

## Proposed Minimal Patch

1. **Replace Conjunction Filter in `filter_traces()`** (`flashinfer_bench/data/trace_set.py`):
   Because summary-only `Trace` objects store scalar maxima (`max_absolute_error`, `max_relative_error`) rather than per-element arrays, even disjunction-of-maxima (`math.isfinite(max_abs) and math.isfinite(max_rel) and (max_abs <= max_atol or max_rel <= max_rtol)`) is strictly tighter than `DefaultEvaluator`'s elementwise disjunction when `max_abs` and `max_rel` occur on different elements. The cleanest exact upstream fix is to either trust `status == EvaluationStatus.PASSED` with finite bounds or raise default `ApplyConfig.max_rtol` to match `DefaultEvaluator` / per-op tolerance (using disjunction-of-maxima as a conservative summary filter when callers pass stricter bounds).
2. **Pin Live Hardware in `ApplyTable._sweep_def()`** (`flashinfer_bench/apply/table.py`):
   Filter traces to match the live GPU model / SM capability (explicitly opted out only via a documented `allow_cross_hardware=True` flag) and include `target_hardware` in `ApplyTable._digest()`.
3. **Require Zero Failed Workloads for `def_best` Promotion** (`flashinfer_bench/apply/table.py`):
   Exclude any solution with `>= 1` non-`PASSED` trace for `def_name` on the target hardware from `def_best` (and optionally from per-key selection unless `allow_partial_pass=True`).
