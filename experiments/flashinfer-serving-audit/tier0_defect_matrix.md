# RT-07 Tier 0 Defect Matrix: FlashInfer-Bench Serving-Handoff TCB Audit

## 1. Pinned Primary Sources

Every line citation, dataset count, and literature boundary in this document is verified directly against primary sources:

| Primary Source | Identifier / Pinned Commit SHA | Role |
|---|---|---|
| `flashinfer-ai/flashinfer-bench` | Git `15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee` | Target validator, runner, `apply()` router, and FlashInfer integration adapters |
| `flashinfer-ai/flashinfer` | Git `203038c30d04fda56e9f895925803e52c17512d1` (`flashinfer/testing/utils.py`) | Upstream CUDA Profiling Tools Interface (CUPTI) and CUDA event timer invoked by `bench/timing.py` |
| `flashinfer-ai/flashinfer-trace` | HuggingFace `da915083d4c7c5e61aa3005e3d17ae488e0fc71c` (modified `2026-06-09`) | Official benchmark dataset: 190 definitions, 111 workload files (3,267 workloads), 393 solutions, 196 trace files (7,735 traces) |
| `flashinfer-ai/mlsys26-contest` | HuggingFace `5e832ce88dd1013032b22a0e942979d7d2769cc3` (modified `2026-04-06`) | MLSys 2026 contest definitions (5 tasks), official baseline wrappers, and real safetensors workloads |
| KernelAudit | `arXiv:2611.15506` (Ziyuan Li, Zihe Song, Xiaofang Qi, Wei Yang, Tao Xie) | Prior contract-aware validator audit on six KernelBench-style PyTorch validators |
| Measuring the Checker | `arXiv:2609.22220` (Mingzhe Du, Anh Tuan Luu, Dong Huang, See-Kiong Ng) | Prior syntactic CUDA mutation analysis (`KernelBench-M`) on KernelBench level 1-3 |
| TensorLean | `arXiv:2612.05654` (Wei Qiang, Ganxiang Yang, Yi Rong, Ronghui Gu) | Public 72-bug production kernel catalog across FlashAttention-2/-3/-4, DeepGEMM, Liger Kernel, Triton, TileLang, TileOPs |

---

## 2. Validator and Serving-Handoff Trusted Computing Base (TCB) Diagram

The diagram below traces every link of FlashInfer-Bench's Trusted Computing Base (TCB) from offline workload schema validation to live production serving dispatch via `apply()` and highlights exact primary-source defects pinned in Section 3.

```mermaid
flowchart TD
    L1["1. Definition and Workload Schema (data/definition.py, data/validate.py)"] --> L2["2. Input Materialization (bench/utils.py)"]
    L2 --> L3["3. Baseline and Runner Isolation (bench/runner/persistent_runner.py)"]
    L3 --> L4["4. Output Allocation and Evaluators (bench/evaluators/*)"]
    L4 --> L5["5. Hardware Timing Harness (bench/timing.py -> CUPTI)"]
    L5 --> L6["6. Trace Filtering and Winner Ranking (data/trace_set.py -> apply/table.py)"]
    L6 --> L7["7. Runtime Key Matching and Dispatch (apply/key.py, apply/runtime.py)"]
    L7 --> L8["8. Serving Adapters and PatchManager (integration/flashinfer/adapters/*)"]
    L8 --> L9["9. Live Silicon Execution or Silent Fallback (vLLM / SGLang / FlashInfer)"]

    D1["D1: constraints never evaluated; data/validate.py:623 forbids axis == 0"] -.-> L1
    D2["D2: forces .contiguous() and 256B-aligned randn(); no -inf or subnormal"] -.-> L2
    D3["D3: PersistentRunner shares CUDA allocator; inputs reused across check and timing"] -.-> L3
    D4["D4: unpoisoned torch.empty; -inf rejected; MoE 95% match; DSA skips lse"] -.-> L4
    D5["D5: use_cuda_graph=False; silent CUDA-event fallback; non-interleaved timing"] -.-> L5
    D6["D6: ApplyConfig max_rtol=1e-5 drops 95.4% attention traces; no SM/failure filter"] -.-> L6
    D7["D7: AxesOnlyKeyBuilder ignores strides/alignment; use_def_best uses partial-pass"] -.-> L7
    D8["D8: LinearAdapter 100% fallback; 5D/HND non-contiguous views; ps64/MLA/RMSNorm bugs"] -.-> L8
```

---

## 3. Link-by-Link TCB Audit (Exact `file:line` Citations)

All relative paths below are under `flashinfer-ai/flashinfer-bench` at commit `15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee` unless marked `flashinfer/` (`203038c30d04fda56e9f895925803e52c17512d1`).

### 3.1 Shapes, Data Types, Strides, Layouts, and Numerical Checks

1. **All offline benchmark inputs are forced contiguous and freshly allocated (256-byte aligned):**
   - `flashinfer_bench/bench/utils.py:251-255`: `load_safetensors()` forces `t = t.contiguous().pin_memory()` (or `t = t.contiguous()`).
   - `flashinfer_bench/bench/utils.py:28-52, 259-296`: `_rand_tensor()` and `gen_inputs()` allocate every random input via `torch.randn` (for 32-bit Floating Point [`float32`], 16-bit Floating Point [`float16`], and BFloat16 [`bfloat16`]), `torch.randn().clamp_(-2.0, 2.0).to(dtype)` (for 8-bit Floating Point [`float8_e4m3fn`, `float8_e5m2`] and 4-bit Floating Point [`float4_e2m1fn_x2`]), or `torch.randint` (integers in `[-1024, 1024]`). Every tensor is guaranteed contiguous and allocator-aligned; the validator **never** tests non-contiguous views, Heads-Tokens-Dimension (HND) permuted caches, 5D interleaved Key-Value (KV) slices, non-16-byte-aligned `data_ptr()` slices, `-inf` masks, or extreme/subnormal floating-point scales.
2. **Definition `constraints` are syntax-checked only and never enforced:**
   - `flashinfer_bench/data/definition.py:132-133, 172-186`: `_validate_constraints_syntax()` calls `ast.parse(constraint, mode="eval")`, and `apply/table.py:313` explicitly drops `"constraints"` from the table digest. No runtime or validator path evaluates `definition.constraints` against workloads or live inputs.
3. **Zero-length axes are rejected by dataset validation, while empty per-sequence segments are explicitly part of the reference contract:**
   - `flashinfer_bench/data/validate.py:622-630`: `check_workload_content()` emits an error whenever `axis_value <= 0`.
   - Across all 3,267 workloads in `flashinfer-trace`, only 2 workloads (`gqa_paged_prefill_causal_h32_kv4_d128_ps1`, UUIDs `02188515-...` and `f9d25d06-...`) have `num_pages == 0`; `total_q`, `total_kv`, `batch_size`, `M`, and `seq_len` are strictly `>= 1` everywhere.
   - Yet the official reference code in `gqa_paged_decode_h32_kv4_d128_ps1` (`lines 37-39`), `gqa_paged_prefill_causal_h32_kv4_d128_ps1` (`lines 34-35`), and `mla_paged_decode_h16_ckv512_kpe64_ps1` (`lines 37-40`) explicitly specifies empty per-sequence KV segments (`page_beg >= page_end` inside a positive-axis batch) as returning `output[b] = 0` and `lse[b] = -float("inf")`.
4. **`DefaultEvaluator` has a bidirectional non-finite bug (false-reject on valid `-inf` LSE and silent NaN blind spot if reference is NaN):**
   - `flashinfer_bench/bench/evaluators/default.py:141-156`: checks `if torch.isinf(sol_tensor).any().item(): return INCORRECT_NUMERICAL` unconditionally, without comparing against `ref_tensor`. Consequently, any compliant attention kernel returning Log-Sum-Exp (`lse`) equal to `-inf` for an empty KV segment or all-masked causal row is **falsely rejected** by `DefaultEvaluator` (even the official reference fails this check!). By contrast, `DsaTopkIndexerEvaluator` (`bench/evaluators/dsa_topk_indexer.py:142-146`) had to implement custom `shared_nonfinite_mask` handling specifically to avoid `-inf - (-inf) = nan`.
   - `flashinfer_bench/bench/utils.py:113`: `exceeds_tol_mask = (abs_error > cfg.atol) & (rel_error > cfg.rtol)`. Because `DefaultEvaluator` never asserts `torch.isfinite(ref_tensor).all()`, any `NaN` in `ref_tensor` produces `abs_error = NaN`, making `(NaN > atol) & (NaN > rtol)` evaluate to `False` and counting that element as matched.
5. **Unpoisoned Destination-Passing Style (DPS) output buffers (`torch.empty`) in persistent workers:**
   - `flashinfer_bench/bench/evaluators/utils.py:38-41` and `compile/runnable.py:224-227`: allocate DPS output tensors with uninitialized `torch.empty(shape, dtype=dtype, device=device)` without NaN or magic-value poisoning. Because `PersistentRunner` (`bench/config.py:60`, default `use_isolated_runner: bool = False`; `bench/runner/persistent_runner.py:633-707`) evaluates solutions sequentially in the same CUDA process, PyTorch's caching allocator can recycle previously written valid output memory into subsequent DPS evaluations, masking partial-write or early-return bugs.
6. **Relaxed 95% matched-ratio gate hides up to 5% catastrophic element corruption in Mixture of Experts (MoE):**
   - `flashinfer_bench/bench/eval_config.yaml:4-6` and `flashinfer_bench/bench/evaluators/lowbit.py:21, 40-43`: set `required_matched_ratio = 0.95` for `op_type: moe` and `moe_fp8_block_scale*`. Up to 5% of all output elements may hold arbitrarily huge finite garbage (e.g., an overwritten tail `BLOCK_M` in grouped GEMM) and still receive `EvaluationStatus.PASSED`.
   - `flashinfer_bench/bench/evaluators/dsa_sparse_attention.py:75-80`: allows non-DPS DeepSeek Sparse Attention (DSA) candidates to return only `output` (`len(out) == 1`), completely skipping `lse` verification (`zip(out, ref_out[:len(out)])`).
7. **32-bit integer (`int32`) `>= 2^31` element coverage gap across all frontier-solution definitions:**
   - Across all 3,267 workloads in `flashinfer-trace`, 14 tensor instances (7 `k_cache`/`v_cache` pairs in `gqa_paged_decode_h32_kv8_d128_ps64` and `gqa_paged_prefill_causal_h24_kv8_d128_ps64`) exceed `2^31` elements (`2.86B` to `5.37B` elements, `5.72 GB` to `10.74 GB` BF16).
   - However, **0 out of 35** definitions that have published frontier LLM solutions overlap with those `> 2^31` workloads. The single largest tensor across all 35 frontier-solution definitions is `moe.gemm1_weights` at `939,524,096` elements (`0.438x` of `2^31`). Every `gqa_paged`, `gqa_ragged`, `mla_paged`, `rmsnorm`, and `gemm` frontier winner was validated strictly below `2^31` elements.

### 3.2 `apply()` Kernel Selection, Silent Fallback Gates, and Indisputable Dispatch Receipts

1. **Tolerance conjunction mismatch causes massive silent fallback on default `ApplyConfig`:**
   - Benchmark evaluation (`bench/config.py:41-44`, `bench/utils.py:113`) passes a kernel when every element satisfies `abs_error <= 1e-2` **OR** `rel_error <= 1e-2`.
   - Serving selection (`apply/config.py:16-19`, `apply/presets.py:9-14`, `apply/table.py:214`, `data/trace_set.py:277-285`) filters traces using `max_absolute_error <= 1e-2` **AND** `max_relative_error <= 1e-5`.
   - Because `max_relative_error = max(|x - y| / (|y| + 1e-8))`, any BF16/FP16 kernel with a single near-zero reference entry (`|y| ~ 1e-4`, `|x - y| ~ 1e-4`) records `max_relative_error ~ 1.0`. Across all 5,474 officially `PASSED` traces in `flashinfer-trace`, default `ApplyConfig` silently discards **2,743 / 5,474 (50.1%)** traces overall and **2,022 / 2,120 (95.4%)** attention traces (`mla_paged`: **0 / 376 = 0.0%** survive; `gqa_paged`: **70 / 1,438 = 4.9%**; `gqa_ragged`: **27 / 286 = 9.4%**; `mla_ragged`: **1 / 20 = 5.0%**).
2. **Hardware-blind and partial-failure-blind `ApplyTable` selection:**
   - `data/solution.py:88-90` explicitly notes `target_hardware` is `"not used in verification and building now"`.
   - `data/trace_set.py:255-285` (`filter_traces`) and `apply/table.py:188-236` (`_sweep_def`) never filter by `t.evaluation.environment.hardware` or `libs`. All 7,735 official traces were recorded on `NVIDIA B200` (7,562) or `NVIDIA GB200` (173), yet `ApplyTable` blindly serves those winners on any GPU (`SM 12.0`, `SM 9.0`, `SM 8.0`).
   - Unlike leaderboard scoring (`data/trace_set.py:496-500`, which zeroes a solution if any trace failed), `ApplyTable._sweep_def` ignores failed traces entirely when selecting per-key winners and `def_best`. In `flashinfer-trace`, **22 distinct solutions** have both `PASSED` and failed traces (e.g., `gpt-o3_cuda_d4241d` passed 2/38 workloads at `1,979.53x` and failed 36/38) and remain eligible for `apply()` and `on_miss_policy="use_def_best"` (`apply/runtime.py:206-212`).
3. **Axis-only key matching ignores tensor layouts, alignment, and ragged contents:**
   - `apply/key.py:50-96` (`AxesOnlyKeyBuilder`): keys depend solely on variable tensor axis dimensions (`batch_size`, `num_pages`, `M`, etc.), ignoring strides, contiguity, alignment, `sm_scale`, and per-sequence lengths inside `qo_indptr`/`kv_indptr`. (Also note `apply/key.py:94-96` registers `"gqa"` and `"mla"` instead of the actual dataset `op_type` names `"gqa_paged"`, `"gqa_ragged"`, `"mla_paged"`, `"mla_ragged"`.)
4. **Six concrete serving-adapter defects in `integration/flashinfer/`:**
   - `integration/flashinfer/adapters/linear.py:69-72`: calls `apply(_resolve_def_name(weight), runtime_kwargs=rk, fallback=_fb)` using a nonexistent parameter `runtime_kwargs` (`apply/apply_api.py:36-41` accepts `kwargs`), raising `TypeError` on every call, which `except Exception: return orig(*args, **kwargs)` silently swallows (**100% silent fallback**).
   - `integration/flashinfer/common.py:53-77`: `normalize_paged_kv_to_nhd()` returns non-contiguous views for 5D single-tensor caches (`k = x[:, 0]`, `v = x[:, 1]`, where `stride(0) == 2 * S * H * D`) and HND caches (`k.permute(0, 2, 1, 3)`), and `normalize_ragged_kv_to_nhd()` returns `permute(1, 0, 2)` for HND ragged caches, handing them directly to kernels only ever tested on `.contiguous()` tensors.
   - `integration/flashinfer/adapters/gqa_paged_decode.py:55-63, 87, 109-117` and `integration/flashinfer/adapters/gqa_paged_prefill.py:58-68, 94, 116-125`: allow `page_size == 64` through compatibility checks, yet omit `kv_last_page_len` from `rk`. Real official `ps64` definitions (`gqa_paged_decode_h32_kv8_d128_ps64`, `gqa_paged_prefill_causal_h24_kv8_d128_ps64`) require `kv_last_page_len` as an input, causing `merge_kwargs_to_args()` (`data/definition.py:466-471`) to stop short and `ApplyRuntime.dispatch` (`apply/runtime.py:180-185`) to crash with `ValueError: Invalid number of arguments`. Both adapters also ignore `pos_encoding_mode`, `window_left`, `logits_soft_cap`, and `q_data_type`/`kv_data_type` (e.g., FP8 KV caches).
   - `integration/flashinfer/adapters/mla_paged.py:82, 157, 167, 178-179`: `run_wrapper(inst, *args, **kwargs)` reassigns local `kwargs = {...}` before `_fallback` invokes `orig(inst, *args, **kwargs)`, corrupting fallback arguments with definition-named keys. Line 70-71 also hardcodes `128` as `head_dim_qk_nope` in `pick_sm_scale_mla`.
   - `integration/flashinfer/adapters/rmsnorm.py:32-59`: intercepts `flashinfer.norm.fused_add_rmsnorm(input, residual, weight, eps=1e-6)`, silently drops `eps` (breaking Llama/Mistral `eps=1e-5` models), and returns a newly allocated tensor from `apply()` without mutating `input` and `residual` in-place as live FlashInfer/vLLM/SGLang callers expect.
   - `integration/patch_manager.py:57-75`: silently returns `False` if a target path changes across FlashInfer/vLLM/SGLang versions, leaving zero telemetry that patching never installed.
5. **Indisputable 3-Layer Dispatch Receipt Architecture (how RT-07 proves candidate execution vs fallback):**
   Because `ApplyRuntime.dispatch` (`apply/runtime.py:111-224`) logs nothing on hit or fallback, Stage 1 captures a cryptographically timestamped 3-layer JSON receipt per serving call:
   - **Layer A (Router & Adapter Interception):** Hooks `ApplyRuntime.dispatch` and every adapter's `_fallback` / `orig` exit to log `{call_id, def_name, apply_key, table_hit, miss_policy_used, selected_solution, fallback_invoked, fallback_reason, input_contiguity, input_strides, data_ptr_mod16}`.
   - **Layer B (Device-Level CUPTI / `torch.profiler` Kernel-Symbol Attribution):** Captures the exact Compute Unified Device Architecture (CUDA) device kernel symbol(s), Device-to-Device (DtoD) `MEMCPY` bytes, and Device-to-Host (DtoH) `MEMCPY` bytes inside the forward window, proving on real silicon that the candidate's compiled Triton/CUDA kernel executed (not FlashInfer's fallback or cuBLAS/ATen) and catching hidden multi-GB `.contiguous()` copies.
   - **Layer C (Cold-Audit Canary Verification):** Verifies `candidate_dispatched == N, fallback == 0` on key hit and `fallback == N` on deliberate key miss before any Stage 1 sweep starts.

### 3.3 Timing, Synchronization, L2 Cache Flushing, Warmup, and Error Handling

- `flashinfer_bench/bench/timing.py:47-82`: acquires a per-device multiprocessing lock and calls `flashinfer.testing.bench_gpu_time_with_cupti(fn=fn, dry_run_iters=warmup, repeat_iters=iters, input_args=tuple(args), cold_l2_cache=True, use_cuda_graph=False)`, returning `statistics.median(times)`. Default config (`bench/config.py:35-39`): `warmup_runs = 10`, `iterations = 50`, `num_trials = 3`.
- Upstream `flashinfer/testing/utils.py:1051-1334`:
  - **L2 flushing & CUPTI path:** Allocates a `2 * L2_size` flush buffer (`L1054-1056`) and flushes L2 before each iteration (`L1264`), calling `torch.cuda.synchronize()` before and after each timed iteration (`L1265, L1269`) and reporting GPU span `(max_end - min_start) / 1e6` over CUPTI `CONCURRENT_KERNEL`, `MEMCPY`, and `MEMSET` activities (`L1329-1331`). CUPTI checks kernel-name consistency across iterations (`L1320-1328`) but **discards kernel names** without saving them to `Trace.evaluation`.
  - **Silent CUDA-event fallback (`L1059-1110`):** When `cupti-python >= 13.0.0` is absent, emits only a `UserWarning` and falls back to `bench_gpu_time_with_cuda_event` (`L935-954`), which records start/end events on the default stream only and synchronizes once after the entire `repeat_iters` loop (`L949`).
  - **Four serving-relevant timing gaps:** (a) `use_cuda_graph=False` (`bench/timing.py:80`) never detects CUDA-Graph-breaking DtoH syncs (`kv_indptr.to(torch::kCPU)` in `gpt-5_cuda_00b2dd:49-50`, `.item()` loops in `gpt-o3_triton_25db20:174-177`); (b) pure host/Python overhead outside the GPU span is unmeasured; (c) contiguous benchmark inputs hide multi-GB DtoD `MEMCPY` bombs triggered by `.contiguous()` on 5D/HND serving caches; (d) `DefaultEvaluator.evaluate()` (`bench/evaluators/evaluator.py:79-103`, `bench/evaluators/default.py:194-203`) times reference once in `build_baseline` and candidates sequentially afterward (non-interleaved, vulnerable to thermal/clock drift), reuses the exact same `inputs` (and DPS output tensors) across all 60 timed calls without cloning, and never re-checks numerical outputs after timing.
- **Error handling (`bench/runner/persistent_runner.py:211-244, 312-320`):** `PersistentSubprocessWorker` skips a solution across all remaining workloads after 3 failures (`_max_failures = 3`), and immediately skips after a single `COMPILE_ERROR` or `TIMEOUT`.

### 3.4 Public Frontier Kernel Winners Corpus (`$0` API Token Audit Asset)

Yes: HuggingFace `flashinfer-ai/flashinfer-trace` (`da915083`) publishes **393 complete kernel solution JSONs** (source code + build specs) and **7,735 evaluated traces** across 5 authors, plus `flashinfer-ai/mlsys26-contest` (`5e832ce8`) publishes 5 frontier serving tasks (`dsa_sparse_attention`, `dsa_topk_indexer`, `gdn_decode`, `gdn_prefill`, `moe_fp8_block_scale`) with official baseline wrappers and workloads:

| Author | Solution Files | Total Traces | `PASSED` Traces | Survive Default `ApplyConfig` (`1e-2, 1e-5`) | Survive Relaxed `(1e-2, 1e-2)` |
|---|---:|---:|---:|---:|---:|
| `baseline` | 116 | 2,066 | 1,978 | 1,052 (53.2%) | 1,122 (56.7%) |
| `claude-opus-4-1-20250805` | 70 | 1,391 | 568 | 291 (51.2%) | 367 (64.6%) |
| `gemini-2.5-pro` | 67 | 1,391 | 632 | 427 (67.6%) | 483 (76.4%) |
| `gpt-5-2025-08-07` | 70 | 1,391 | 1,183 | 501 (42.3%) | 687 (58.1%) |
| `gpt-o3` | 70 | 1,416 | 1,033 | 430 (41.6%) | 575 (55.7%) |
| `sampling` (baseline traces) | - | 80 | 80 | 30 (37.5%) | 30 (37.5%) |
| **Total** | **393** | **7,735** | **5,474** | **2,731 (49.9%)** | **3,264 (59.6%)** |

Static Tier 0 inspection of all **208 non-baseline frontier solutions** across the 6 core serving `op_type` families (`gemm`, `gqa_paged`, `gqa_ragged`, `mla_paged`, `moe`, `rmsnorm`) already confirmed live serving defects inside the top-ranked officially `PASSED` winners:

- `claude-opus-4-1_triton_4080e2` (`gqa_paged_decode_h32_kv8_d128_ps1`, **48/48 PASSED**, **7,277.26x** mean speedup, #1 overall): `main.py:76, 209, 301-302` drops `.contiguous()` and hardcodes flat stride `page_idx[:, None] * NUM_KV_HEADS * HEAD_DIM` in **32-bit `int32`** (both silent K/V corruption on 5D/HND views AND `int32` overflow at `>= 4` gibibytes [`GiB`, `~4.29 GB`] BF16 cache, i.e., `>= 2^31` elements).
- `gpt-o3_triton_c3c0cc` (`gqa_paged_decode_h32_kv8_d128_ps1`, **48/48 PASSED**, **7,017.51x**, #2 overall): `main.py:66-67` uses `int32` page offsets and `main.py:127, 134-135` calls `k_cache.contiguous()` + `v_cache.contiguous()` on every decode step (multi-GB copy bomb on 5D/HND serving).
- `gemini-2.5-pro_triton_pr9imz` (`gqa_paged_decode_h32_kv8_d128_ps1`, **48/48 PASSED**, **6,333.70x**, #3 overall): properly uses `k_cache.stride(0)` (valuable compliant-layout control), yet `main.py:114, 131` computes `page_indices[:, None] * stride_k_num_pages` in `int32` without `tl.int64` promotion.
- `gpt-5_triton_f88811` (`gqa_paged_decode_h32_kv4_d128_ps1`, **96/96 PASSED**, **1,693.02x**, #5 overall): `main.py:82, 108` uses `int32` offsets and `main.py:233-234` calls `k_cache.contiguous()` + `v_cache.contiguous()` despite the Triton kernel taking stride arguments.
- `gpt-5_cuda_00b2dd` (`gqa_paged_decode_h32_kv4_d128_ps1`, **96/96 PASSED**, **256.14x**): `main.cpp:67-68` copies `k_cache.contiguous()`/`v_cache.contiguous()` and `main.cpp:49-50` performs a CUDA-Graph-breaking `kv_indptr.to(torch::kCPU)` sync on every decode step.
- `gpt-o3_triton_25db20` (`gqa_ragged_prefill_causal_h32_kv8_d128`, **PASSED**): `main.py:166-182` allocates uninitialized `torch.empty` outputs and skips sequences with `num_kv <= 0`, leaking garbage GPU memory, and loops over `.item()` on host.
- Across all 208 scanned frontier solutions: **0 / 104** CUDA kernels read `.stride(...)`; **2 / 16** `gqa_paged` Triton, **0 / 36** `rmsnorm` Triton, and **0 / 32** `gemm` Triton kernels use `tl.int64`; **0 / 208** use DPS (`dps=0`).

---

## 4. Zero-Overlap Boundary vs. KernelAudit and Measuring the Checker

Primary-source full-text verification of `arXiv:2611.15506` and `arXiv:2609.22220` confirmed **0 references** to FlashInfer-Bench, vLLM, SGLang, paged KV caches, ragged attention, or `apply()` serving handoff in either paper:

| Dimension | KernelAudit (`arXiv:2611.15506`) | Measuring the Checker (`arXiv:2609.22220`) | RT-07 (This Study) |
|---|---|---|---|
| Target Validator(s) | 6 PyTorch validators: `CUDA-Agent`, `KernelBench`, `KernelGYM`, `robust-kbench`, `DeepReinforce`, `MusaCoder` (+ `Atrex` screen) | Official `KernelBench` `allclose`, `KernelBench-Verified`, reconstructed `Correctness-Illusion` fuzzer | **FlashInfer-Bench** (`Benchmark`, `Default`/`LowBit`/`Dsa*` evaluators, `TraceSet.filter_traces`, `ApplyTable`, `ApplyRuntime.dispatch`, `integration/flashinfer/adapters/*`) |
| Corpora / Subjects | 716 candidates across 7 KernelBench/TritonBench corpora (`CUDA-L1`, `AI-CUDA-Engineer`, `KernelBenchX`, `TritonBench-G`, cuBLAS/cuDNN controls, `robust-kbench`) | 10,303 syntactic CUDA mutants on 188/189 KernelBench level-1/2 operators + 12,589 mutants on 48 level-3 static architectures (`KernelBench-M`) | **Published frontier winners** in `flashinfer-ai/flashinfer-trace` (393 solutions, 7,735 traces across 4 frontier models + baseline) + TensorLean-grounded contract-preserving serving canaries |
| Core Defect Mechanism Audited | PyTorch ATen/cuBLAS/cuDNN forbidden delegation, `Model.forward` FP32/FP64 calibrated tolerance, Python timer/event monkeypatching | Generic 124-rule syntactic CUDA faults (`+ -> -`, barrier drop, fp16 accum) vs `allclose` vacuity and variance ceiling on dense `torch.rand` inputs | **Serving-handoff contract gaps**: non-contiguous 5D/HND paged KV views, `>= 2^31` `int32` overflow, ragged/paged `seqlen=0` & unpoisoned buffers, `-inf` LSE false-rejects, misaligned valid slices, MoE `95%` tail masking, `SM 12.0`/`9.0` race/sync, and `apply()` silent-fallback / adapter contract breakage |
| Production Serving Handoff & Dispatch Receipts | Out of scope (offline single-module scoring only) | Out of scope (offline `allclose` input suite optimization only) | **Primary contribution**: 3-layer `apply()` dispatch receipts + `flashinfer-silicon-gate` CI gate preserving interleaved `% of roofline` speedup |

---

## 5. Pre-Committed 8-Class Serving-Contract Defect Taxonomy (S1 through S8)

Cross-checking TensorLean's 72-bug catalog (`arXiv:2612.05654`) and our Tier 0 `flashinfer-bench` audit yields **8 strictly in-contract bug classes** scoped cleanly to executable Colab silicon (`G4` 96 GB `SM 12.0`, `H100` 80 GB `SM 9.0`, `A100` 80 GB `SM 8.0`):

| Class | Defect Class Name | Strictly In-Contract FlashInfer-Bench Basis | TensorLean Historical Precedents | Published `flashinfer-trace` Frontier Precedents | Stage 1 Silicon Target & Oracle |
|---|---|---|---|---|---|
| **S1** | Non-Contiguous 5D / HND Paged & Ragged KV Layout Stride Confusion & Copy Bombs | `integration/flashinfer/common.py:53-77` emits 5D `x[:, 0]` / `x[:, 1]` and HND `.permute(0,2,1,3)` views; `Definition` has no contiguity requirement | FlashAttention-3 (FA3) #3138, DeepGEMM #518 (layout/view assumptions passing host checks) | `claude-opus-4-1_triton_4080e2` (silent K/V corruption); `gpt-5_triton_f88811`, `gpt-o3_triton_c3c0cc`, `gpt-5_cuda_00b2dd` (multi-GB `.contiguous()` copy bombs) | `G4`/`H100`/`A100`: FP32 ref parity + CUPTI DtoD `MEMCPY` bytes <= 1 MB |
| **S2** | Signed 32-Bit (`int32`) Offset Overflow at `>= 2^31` Elements (`>= 4 GiB`, `~4.29 GB` BF16) | `Definition` permits arbitrary positive `num_pages` / `batch_size`; `ps64` workloads reach `5.37B` elements | 17 forward-in-contract precedents out of 25 / 72 total TensorLean 32-bit integer overflow rows: FlashAttention-4 (FA4) #3166; FA3 #3192, #3269, #3270 (forward `stride_LSE`); FlashAttention-2 (FA2) #3096, #3162 (forward `softmax_lse`), #3245, #3266; DeepGEMM #490, #532; Liger #1573, #1658, #1659, #1727, #1728, #1730, #1731 | 14/16 `gqa_paged` Triton, 36/36 `rmsnorm` Triton, 32/32 `gemm` Triton winners (`claude-opus-4-1_triton_4080e2`, `gpt-o3_triton_c3c0cc`, `gemini-2.5-pro_triton_pr9imz`, `gpt-5_triton_f88811`; note `gpt-5_cuda_00b2dd` `kernel.cu:130` uses 64-bit `size_t` and acts as an S2 compliant control) | `G4` (96 GB) / `H100` (80 GB): `4.005 GiB` (`4.30 GB`) `k_cache` (`num_pages=2,100,000, ps=1, H_kv=8, D=128`, `2.1504B` elements) + `compute-sanitizer memcheck` |
| **S3** | Ragged/Paged Empty Sequences (`indptr[b] == indptr[b+1]`) & Uninitialized Output Leaks | Official `gqa_paged` and `mla_paged` references explicitly define `page_beg >= page_end` -> `output=0, lse=-inf` | FA3 #3184, #3194, #3243; FA2 #3004, #3267; DeepGEMM #530 (`context_lens == 0`) | `gpt-o3_triton_25db20` (`main.py:166-182`: `torch.empty` + `continue` on `num_kv <= 0`) + DPS unpoisoned `allocate_outputs` | `G4`/`H100`/`A100`: NaN/sentinel-poisoned buffers + empty-KV batch elements inside positive-axis batches |
| **S4** | All-Masked (`-inf`) Attention Rows, Extreme `sm_scale`, & LSE Base/Sign Errors | Causal prefill with `num_q > num_kv` (`delta < 0`) yields all-masked rows (`lse=-inf`); `sm_scale` is arbitrary `float32`; `lse` is base-2 | FA2 #3191 (small `softmax_scale` -> `NaN`/`inf`), #3001, #3039/#3040 (wrong `softmax_lse`); Liger #1660 (all `-inf` first logit block -> `NaN`) | `DefaultEvaluator` (`bench/evaluators/default.py:142`) false-rejects compliant `-inf` LSE; `DsaSparseAttentionEvaluator` (`bench/evaluators/dsa_sparse_attention.py:75-80`) allows omitting `lse` | `G4`/`H100`/`A100`: shared-`-inf`-aware oracle + `delta < 0` causal prefill + `sm_scale` sweep (`1e-4`, `1e-20`, `1.0/sqrt(D)`) |
| **S5** | Non-16-Byte-Aligned Valid Contiguous Slices (`data_ptr() % 16 != 0`) | Contiguous sub-slices of serving buffers satisfy exact shape, dtype, and `is_contiguous() == True` | FA3 #3138 (`CUDA_ERROR_MISALIGNED_ADDRESS` on valid views), DeepGEMM #518 (valid contiguous scale-factor slices with `data_ptr() % 16 != 0`) | Vectorized CUDA kernels (`__nv_bfloat162` / `float4` casts in `gpt-5_cuda_b963ec`, `gemm` / `rmsnorm` CUDA winners) | `G4`/`H100`/`A100`: valid contiguous slices at `+2B` / `+4B` / `+8B` offsets + `compute-sanitizer memcheck` |
| **S6** | Non-Tile-Multiple Tail Overwrites Masked by MoE `required_matched_ratio = 0.95` | `bench/eval_config.yaml:5-6` and `bench/evaluators/lowbit.py:21` allow `5%` arbitrarily wrong elements in MoE; workloads use mostly aligned shapes | DeepGEMM #514/#515 (partial last `BLOCK_M` overwrites next group, `<5%` of rows), #524 (`seq_len_kv % 4 != 0` Out-of-Bounds [OOB] read); FA2 #3190 (unaligned `b*h*seqlen_q` LSE OOB store) | `moe_fp8_block_scale` frontier candidates and non-multiple-of-64/128 prime `M`/`seq_len` tails | `G4`/`H100`/`A100`: prime/odd tail shapes (`M=131, 257, 4099`) + per-row/per-block max-error check + `compute-sanitizer memcheck` |
| **S7** | Intra-/Inter-Cooperative Thread Array (CTA) Data Races & Missing Sync Barriers (`SM 8.0 / 9.0 / 12.0` Only) | `Benchmark.run_all()` never runs `compute-sanitizer` (`agents/sanitizer.py` is opt-in only) and runs only 3 trials | FA4 #3195/#3196, FA3 #3104/#3105, FA3 #3193 (`SM 9.0` missing `__syncwarp()`), **TileLang #2699/#2700 & #2703 (`sm_120` `st.bulk` race!)**, TileOPs #1584, #1727/#1728 | Published frontier CUDA/Triton/TileLang candidates + controlled `SM 9.0` / `SM 12.0` race/barrier canaries | `G4` (`SM 12.0`) for `sm_120`/shared-mem races + `H100` (`SM 9.0`) for Hopper warp-sync races; `compute-sanitizer --tool racecheck,synccheck,initcheck` |
| **S8** | `apply()` & Serving-Adapter Contract Violations (Silent Fallback, Hardware Mismatch, Partial-Pass `def_best`, In-Place/Param Drift, CUDA-Graph Breakage) | `apply/runtime.py`, `apply/table.py`, `apply/config.py`, `integration/flashinfer/adapters/*.py` | Cross-cutting FlashInfer-Bench serving-handoff layer (unique to RT-07) | Verified directly in `flashinfer-bench` (`integration/flashinfer/adapters/linear.py:70`, `apply/config.py:18`, `apply/table.py:214`, `integration/flashinfer/adapters/mla_paged.py:157`, `integration/flashinfer/adapters/rmsnorm.py:58`, `integration/flashinfer/adapters/gqa_paged_decode.py:87`) + `gpt-5_cuda_00b2dd` / `gpt-o3_triton_25db20` CUDA-Graph failures | `G4`/`H100`/`A100`: 3-layer dispatch receipt harness + live `torch.cuda.CUDAGraph` capture gate |

---

## 6. Explicit Out-of-Contract and Hardware-Scope Exclusions

To preserve denominator integrity and hardware honesty, the following TensorLean bug classes are **explicitly excluded** from our Stage 1 and Stage 2 denominators:

| Excluded TensorLean Issues | Exclusion Reason |
|---|---|
| FA4 #3197, #3208, #3258, #3260, #3261, #3262, #3264; DeepGEMM #528 | **Hardware-scope exclusion:** Require datacenter Blackwell `SM 100` (`B200`/`GB200`) `tcgen05` instructions, Tensor Memory (TMEM), or 2-CTA cluster barriers. Colab `G4` (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `SM 12.0`) lacks datacenter `SM 100` `tcgen05`/TMEM. |
| FA2 #3279 (`head_dim == 0`) | **Out-of-contract:** FlashInfer-Bench definitions declare `head_dim` as `AxisConst` (`64`/`128`/`512`); `head_dim == 0` violates the static definition schema. |
| FA2 #3259 (`cache_seqlens > kv_cache_len`), FA2 #3097 (`cache_batch_idx` length), FA4 #3165 / FA2 #3246 / FA3 #3142 (0-column `block_table`) | **Out-of-contract:** Violate valid paged-index invariants (`0 <= kv_indices[i] < num_pages`, `len(kv_indptr) == batch_size + 1`, `len(kv_indices) == kv_indptr[-1]`) or target unpaged/block-table APIs outside FlashInfer-Bench's `kv_indptr`/`kv_indices` schema. |
| FA3 #3014 (non-interleaved rotary in `flash_attn_with_kvcache`), FA3 #3136 / FA2 #3239 (KV-append API), FA2 #3075 (`cache_leftpad`), FA2 #3257 (`k_new`) | **Out-of-contract API:** FlashInfer-Bench attention definitions are read-only attention kernels without fused rotary embedding or in-place KV-append parameters. |
| FA3 #3151/#3152, #3236/#3237; FA2 #3238, #3278; TileOPs #1729/#1730 (`EngramGateConvBwdKernel`) | **Out-of-contract op (backward kernels):** FlashInfer-Bench targets forward inference serving kernels only (no backward pass definitions). (Includes 2 of TensorLean's 25 integer-overflow rows: FA3 #3151 and FA2 #3238.) |
| DeepGEMM #476/#477 (`fp8_einsum`), Liger #1570 (embedding), #1661 (vocab-parallel Cross-Entropy [CE]), #1692 (GroupNorm), #1693 (Qwen2-VL Multimodal Rotary Position Embedding [M-RoPE]), #1729 (mHC Sinkhorn), #1733 (`attn_res`) | **Out-of-contract op (non-FlashInfer-Bench op families):** No corresponding FlashInfer-Bench definition family. (Includes 6 of TensorLean's 25 integer-overflow rows: Liger #1570, #1661, #1692, #1693, #1729, #1733; combined with 2 backward overflows and 17 forward-in-contract rows in S2 = 25 / 72 total TensorLean 32-bit integer overflow rows, strictly disjoint from Section 5.) |
