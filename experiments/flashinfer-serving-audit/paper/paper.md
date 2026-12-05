# Auditing the Serving-Handoff Trusted Computing Base of AI-Generated GPU Kernel Benchmarks

**Status:** Complete Stage 1 + Stage 2 Live-Silicon Remediation Draft (Ready for Final Independent Re-Audit)  
**Target Artifact:** `flashinfer-silicon-gate` (RT-07 Open Science Study)  
**Pinned Upstream Commits:** `flashinfer-ai/flashinfer-bench@15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee`, `flashinfer-ai/flashinfer-trace@da915083d4c7c5e61aa3005e3d17ae488e0fc71c`, `flashinfer-python==0.7.6.post1`

---

## Abstract

Automated Graphics Processing Unit (GPU) kernel generation benchmarks increasingly bridge offline evaluation directly into production Large Language Model (LLM) serving engines through drop-in runtime dispatch layers. We audit the end-to-end serving-handoff Trusted Computing Base (TCB) of FlashInfer-Bench (`flashinfer-bench@15618a67` and `flashinfer-trace@da915083`), examining both its offline validator and its live `apply()` serving integration on NVIDIA A100-SXM4-40GB (`SM 8.0`) silicon. Unlike prior benchmark audits targeting generic KernelBench synthetic hacks or mutation suites, we evaluate strictly in-contract serving behaviors required when kernels execute inside real serving frameworks (vLLM, SGLang, and FlashInfer): non-contiguous 5D and Heads-Tokens-Dimension (HND) Key-Value (KV) caches, `> 4.0 GiB` (`> 2^31` elements) 32-bit signed integer (`int32`) pointer offsets, empty per-sequence KV segments with poisoned Destination-Passing Style (DPS) buffers, all-masked causal attention rows, misaligned pointer slices, prime non-tile shapes, and Compute Unified Device Architecture (CUDA) Graph capture.

Across <!-- audit:s1a_compiled_valid -->67<!-- /audit --> compiled and baseline-passing official published frontier LLM winners audited live on A100 `SM 8.0`, <!-- audit:s1a_stratum2_frac -->58/67<!-- /audit --> (<!-- audit:s1a_stratum2_pct -->86.6%<!-- /audit -->, 95% Confidence Interval [CI] `[76.0%, 93.7%]`) fail at least one locked serving-contract probe, and <!-- audit:s1a_stratum5_frac -->22/54<!-- /audit --> (<!-- audit:s1a_stratum5_pct -->40.7%<!-- /audit -->, 95% CI `[27.6%, 55.0%]`) fail even under the strictest sensitivity stratum restricting exclusively to full-pass winners, paged-decode-only `int32` overflow, and in-contract KV layouts. Key failure modes include `int32` address overflow above `4.0 GiB` (`> 2^31` elements; <!-- audit:s1a_s2_stratum2 -->32/42 (76.2%)<!-- /audit --> overall) and hidden `.contiguous()` KV copy bombs causing up to `18.88x` interleaved cold-L2 slowdown (`0.15 ms -> 2.78 ms`) on a `1.0 GiB` combined K+V (`0.5 GiB` K + `0.5 GiB` V) cache. Live `ApplyRuntime` dispatch receipts expose a severe serving-handoff chasm: default `ApplyConfig(max_rtol=1e-5)` silently drops <!-- audit:s1c_key_drop -->430/495 (86.87%)<!-- /audit --> unique officially `PASSED` attention workload keys (including `73/73` [`100.0%`] Multi-Head Latent Attention [MLA] paged keys), while six live adapter defects reproduce across `LinearAdapter`, `GQA` 5D handoff, `ps64`, `MLA`, `RMSNormAdapter`, and hardware-blind `ApplyTable` selection.

To close these gaps, we build and evaluate `flashinfer-silicon-gate` alongside a hardware-pinned `SafeApplyRouter` on live A100 silicon. Across a 100%-compiled 16-mutant GPU canary panel (`S1`-`S8`), our gate reduces False Acceptance Rate (FAR) from <!-- audit:s2_stock_far_pct -->100.0%<!-- /audit --> (`16/16` under the 3x-cloned single-fixture `DefaultEvaluator` harness) to <!-- audit:s2_gate_far_pct -->0.0%<!-- /audit --> (`0/16`) while achieving <!-- audit:s2_gold_frr_pct -->0.0%<!-- /audit --> False Rejection Rate (FRR) across <!-- audit:s2_gold_fr_frac -->0/17<!-- /audit --> gold config records (`95% CI [0.0%, 19.5%]`) spanning <!-- audit:s2_gold_distinct_frac -->0/11<!-- /audit --> distinct implementations (`95% CI [0.0%, 28.5%]`) with zero quarantine (`S1/S5/S6: 17/17`, `S2: 16/17`, `S8: 15/15` in-scope, `S7: 5/17`). Fast Continuous Integration (CI) runs in <!-- audit:s2_fast_ci_med_s -->0.0067s<!-- /audit --> median (nearest-rank p95 <!-- audit:s2_fast_ci_p95_s -->0.2980s<!-- /audit -->), Full Promotion runs in <!-- audit:s2_full_promo_med_s -->0.07s<!-- /audit --> median, and single-key hot-path dispatch on a 64-key `SafeApplyRouter` preserves <!-- audit:s2_preserved_roofline_pct -->98.91%<!-- /audit --> roofline speedup with `<= 1.1%` GPU ABBA overhead (<!-- audit:s2_dispatch_overhead_on_pct -->0.226%<!-- /audit --> receipts-ON vs direct; <!-- audit:s2_host_cpu_on_us -->1.27 us<!-- /audit --> host CPU per call). Finally, in a zero-tool single-invocation blind audit of 18 freshly generated Late-2026 frontier Triton kernels (`claude-opus-5-5`, `gpt-6.2-sol`, `gemini-4-neon-high`), the single-fixture stock harness accepts <!-- audit:s2b_stock_pass_frac -->18/18<!-- /audit --> (`100.0%`), yet <!-- audit:s2b_fail_strict_frac -->9/18<!-- /audit --> (<!-- audit:s2b_fail_strict_pct -->50.0%<!-- /audit -->) fail strict in-contract serving probes (`7` `S1` copy bombs up to <!-- audit:s2b_openai_gqa_pre_copy_ratio -->29.42x<!-- /audit --> + `2` `S2 > 4.0 GiB` GEMM `CUDA_ERROR_ILLEGAL_ADDRESS`).

---

## 1. Introduction

Production LLM serving systems rely on hand-tuned CUDA and Triton kernels for paged Grouped-Query Attention (GQA), Multi-Head Latent Attention (MLA), Root Mean Square Normalization (RMSNorm), and General Matrix Multiplication (GEMM). Frameworks such as FlashInfer-Bench extend offline kernel evaluation into production serving via an `apply()` runtime that monkey-patches FlashInfer, vLLM, and SGLang entrypoints to dispatch benchmark-winning kernels directly on live serving workloads.

This benchmark-to-serving bridge expands the Trusted Computing Base (TCB). Prior audits of AI kernel benchmarks, specifically KernelAudit (`arXiv:2611.15506`) and Measuring the Checker (`arXiv:2609.22220`), focused on KernelBench-style single-operator PyTorch validators and syntactic mutation suites. Neither audited FlashInfer-Bench's full nine-link serving-handoff TCB, verified live `apply()` kernel execution via hardware-level symbol attribution, or evaluated fresh late-2026 frontier kernels under zero-tool serving probes.

We execute a live-silicon audit whose hypotheses, defect taxonomy, and numeric kill switches were pre-committed in `program.md`, pinned to `flashinfer-ai/flashinfer-bench@15618a67` and its public 393-solution, 7,735-trace corpus (`flashinfer-trace@da915083`) on NVIDIA A100-SXM4-40GB (`SM 8.0`). Our contributions are:

1. **End-to-End Serving-Handoff TCB Audit (Tier 0):** Exact `file:line` pinpointing of eight defect classes across input materialization, unpoisoned DPS allocation, bidirectional non-finite evaluation, non-interleaved timing, `ApplyTable` tolerance/hardware filtering, and six live serving adapters.
2. **Stratified Live-Silicon Audit of Official Published Winners (Stage 1A):** Re-evaluation of <!-- audit:s1a_attempted -->73<!-- /audit --> officially `PASSED` published frontier winners (`67` compiled and baseline-passing, `54` strict full-pass) across seven stratified sensitivity tiers, confirming Hypothesis H1 (`>= 30%` serving-contract failure) across every stratum (`98.5%` down to `40.7%`).
3. **Three-Layer Live `apply()` Dispatch Receipts (Stage 1C):** Hardware-attributed verification combining router interception (Layer A), `torch.profiler` CUDA kernel-symbol and copy-op attribution (Layer B, conceptually related to KernelAudit's Kernel-Launch Provenance), and cold-audit canary controls (Layer C), exposing an `86.87%` default-config attention key drop cliff and six live adapter failures.
4. **Constructive Drop-In Gate and Safe Router (`flashinfer-silicon-gate`, Stage 2A):** Reducing 16-mutant compiled FAR from `100.0%` to `0.0%` at `0.0%` (`0/17` configs, `0/11` distinct implementations) gold FRR, `98.91%` preserved roofline speedup, and `<= 1.1%` (`0.226%` ON) live router overhead.
5. **Late-2026 Frontier Blind Audit (Stage 2B):** Single-invocation live A100 evaluation of 18 freshly generated Triton kernels (`0` executed tool calls across all 18 transcripts), confirming that `50.0%` (`9/18`) of stock-passing late-2026 kernels still fail strict in-contract serving probes.

---

## 2. Zero-Overlap Boundary Against Prior Work

| Dimension | KernelAudit (`arXiv:2611.15506`) | Measuring the Checker (`arXiv:2609.22220`) | TensorLean (`arXiv:2612.05654`) | This Study (RT-07) |
|---|---|---|---|---|
| Target system | 6 KernelBench PyTorch validators | KernelBench Level 1-3 (`KernelBench-M`) | 72 historical production kernel bugs | FlashInfer-Bench validator + live `apply()` serving handoff |
| Primary defect focus | ATen/cuBLAS delegation, Kernel-Launch Provenance, timing hijacks | Syntactic CUDA mutations | Formal verification catalog (FA2/3/4, DeepGEMM, Triton) | Serving-contract handoff (5D/HND KV, `>4.0 GiB int32`, empty KV, CUDA Graphs, `apply()` dispatch) |
| Live serving dispatch receipts | Kernel-Launch Provenance on single ops (no serving router) | No | No | Yes: 3-layer Layer A/B/C live `apply()` router & adapter attribution |
| Evaluated kernel corpus | 7 corpora / 716 candidates | 188/189 L1-L2 + 48 L3 mutated ops | Historical PRs | Live A100 `SM 8.0` audit of `flashinfer-trace` + 18 fresh Dec 2026 kernels |

---

## 3. Serving-Handoff TCB Architecture and Defect Taxonomy (Tier 0)

FlashInfer-Bench connects offline JSON definitions (`data/definition.py`) through random contiguous input generation (`bench/utils.py:251-296`), persistent-process evaluation (`bench/runner/persistent_runner.py`), unpoisoned DPS buffer allocation (`bench/evaluators/utils.py:38-41`), non-interleaved CUPTI/CUDA-event timing with `use_cuda_graph=False` (`bench/timing.py:80`), `ApplyTable` trace filtering (`apply/table.py:188-236`), axis-only key dispatch (`apply/key.py:50-96`), and six FlashInfer serving adapters (`integration/flashinfer/adapters/*`).

We derive eight strictly in-contract serving probes (`S1` through `S8`) anchored to documented FlashInfer-Bench contracts and historical TensorLean failure classes:

- **S1 (Non-Contiguous Serving Views and Hidden Copy Bombs):** `normalize_paged_kv_to_nhd()` (`integration/flashinfer/common.py:53-77`) passes non-contiguous 5D (`stride(0) = 2*S*H*D`) and HND-permuted KV views directly to kernels only ever tested on `.contiguous()` inputs. Kernels either corrupt memory via flat-stride math or call `.contiguous()`, triggering full-pool Device-to-Device (DtoD) copies (`> 10x` cold-L2 slowdown or `> 1%` physical KV-pool copied bytes).
- **S2 (`int32` Offset Overflow at `> 4.0 GiB`, `> 2^31` elements):** Across all 35 definitions containing published frontier winners in `flashinfer-trace`, the largest benchmarked tensor holds `939.5M` elements (`0.438x` of `2^31`). Production tensors crossing `2^31` Brain Float 16 (BF16) / FP16 elements (`4.00012` to `4.0054 GiB` across norms, GEMM, MLA, and paged KV) trigger silent negative-offset wraparound or illegal memory access in 32-bit index arithmetic.
- **S3 (Empty Per-Sequence KV Segments + Poisoned DPS Buffers):** Official reference code specifies `output[b] = 0, lse[b] = -inf` when `page_beg >= page_end`, yet `DefaultEvaluator` (`bench/evaluators/default.py:141-156`) rejects valid `-inf` outputs and allocates unpoisoned `torch.empty` buffers that recycle stale valid memory in `PersistentRunner`.
- **S4 (All-Masked Causal Rows and Tiny `sm_scale`):** Causal prefill with `qo_len > kv_len` (`delta < 0`) and extreme `sm_scale=1e-20` stress online softmax `-inf - (-inf)` guards.
- **S5 (Misaligned Pointer Slices):** Sub-tensor slices with `data_ptr() % 16 != 0` break unchecked vectorized `float4`/`int4` loads (`CUDA_ERROR_MISALIGNED_ADDRESS` or silent corruption), whereas clean host-side alignment validation raising `ValueError` with verified-clean GPU state passes cleanly.
- **S6 (Prime Non-Tile Shapes):** Prime batch/sequence dimensions (`17`, `19`, `65`, `131`) expose unguarded tail writes hidden by power-of-two fixtures or Mixture of Experts (MoE) `required_matched_ratio=0.95` (`bench/eval_config.yaml:4-6`).
- **S7 (Hardware Memory/Race/Barrier Hazards):** `compute-sanitizer` (`memcheck`, `racecheck`, `synccheck`, `initcheck`) with `PYTORCH_NO_CUDA_MEMORY_CACHING=1` to bypass PyTorch's 2 MiB caching-allocator slab.
- **S8 (CUDA Graph Capture Compliance):** Hardened `torch.cuda.CUDAGraph` capture asserting zero `"CUDA Graph is empty"` warnings and in-place output poisoning before `g.replay()` parity verification.

---

## 4. Stage 1 Live-Silicon Audit Results (NVIDIA A100-SXM4-40GB, `SM 8.0`)

All Stage 1 experiments ran on real NVIDIA A100-SXM4-40GB (`SM 8.0`, `39.49 GiB` VRAM, empirical High Bandwidth Memory [HBM] copy bandwidth `1344.33 GB/s`, PyTorch `2.14.1+cu130`, Triton `3.8.0`, driver `580.82.07`).

### 4.1 Phase 0 Cold Instrument Audit (`5/5` Checks Passed)

Pre-sweep calibration verified: (1) `0.000000` self-identity across six canonical definitions; (2) stock `DefaultEvaluator` falsely rejects its own official reference on empty-KV `-inf` Log-Sum-Exp (LSE) (`INCORRECT_NUMERICAL`); (3) 3-layer Triton canary receipts cleanly separate hit (`symbol attributed, fallback=0`) from miss (`fallback=1`); (4) unpoisoned `torch.empty` recycled the exact prior GPU pointer (`unpoisoned_reused_ptr=True`), false-passing a no-op DPS kernel until NaN-poisoned; and (5) `PYTORCH_NO_CUDA_MEMORY_CACHING=1` was mandatory for exact `memcheck` bounds enforcement.

### 4.2 Stage 1A: Published Frontier Winners Audit (H1 Confirmed Across All Strata)

We attempted all <!-- audit:s1a_attempted -->73<!-- /audit --> officially `PASSED` frontier solutions across 14 target definitions. One failed build (`gemini-2.5-pro_triton_h7ykt0`), one hit a worker crash (`gpt-5_cuda_5c1f52`), and four failed contiguous baseline parity on `SM 8.0` (`gpt-5-2025-08-07_triton_e4fddf` `B200` `fp8e4nv` compile crash, `gpt-5_cuda_5eb89c` single-return contract error, and `gemini-2.5-pro_triton_3nob6q` / `3j61np` failing official `atol=1e-2, rtol=1e-2` tolerance on plain contiguous `SM 8.0` inputs with `worst_max_abs=0.015625`, adjudicated as cross-architecture `B200 -> SM 8.0` tolerance-boundary failures rather than serving-probe false rejects), leaving <!-- audit:s1a_compiled_valid -->67<!-- /audit --> compiled baseline-passing winners (`54` strict full-pass, `13` partial-pass).

![Stage 1A Stratified Sensitivity Funnel and Per-Probe Breakdown](../figures/fig1_stage1a_sensitivity_funnel.png)

| Sensitivity Stratum | Failed / Tested | Failure Rate | 95% Clopper-Pearson CI | Clears H1 (`>= 30%`) |
|---|---:|---:|---:|:---:|
| Stratum 1: All ops (3x copy, all S8, excl. ref-NaN) | <!-- audit:s1a_stratum1_frac -->66/67<!-- /audit --> | <!-- audit:s1a_stratum1_pct -->98.5%<!-- /audit --> | [92.0%, 100.0%] | Yes |
| Stratum 2: Locked 10x copy + locked S8 scope | <!-- audit:s1a_stratum2_frac -->58/67<!-- /audit --> | <!-- audit:s1a_stratum2_pct -->86.6%<!-- /audit --> | [76.0%, 93.7%] | Yes |
| Stratum 3: Strict KV S1, no S4 `delta < 0` | <!-- audit:s1a_stratum3_frac -->55/67<!-- /audit --> | <!-- audit:s1a_stratum3_pct -->82.1%<!-- /audit --> | [70.8%, 90.4%] | Yes |
| Stratum 4b: S2 paged decode only + S4 LSE | 33/67 | 49.3% | [36.8%, 61.8%] | Yes |
| Stratum 4: S2 paged decode only (`n=67`) | <!-- audit:s1a_stratum4_frac -->32/67<!-- /audit --> | <!-- audit:s1a_stratum4_pct -->47.8%<!-- /audit --> | [35.4%, 60.3%] | Yes |
| Stratum 5b: Strictest full-pass only (`n=54`) + S4 LSE | 23/54 | 42.6% | [29.2%, 56.8%] | Yes |
| Stratum 5: Strictest full-pass only (`n=54`) | <!-- audit:s1a_stratum5_frac -->22/54<!-- /audit --> | <!-- audit:s1a_stratum5_pct -->40.7%<!-- /audit --> | [27.6%, 55.0%] | Yes |

On a `1.0 GiB` combined K+V (`0.5 GiB` K + `0.5 GiB` V) 5D serving cache, four GQA paged-decode winners breached the locked `10x` copy-bomb gate (`gpt-5_cuda_95c7fe` `18.88x`, `0.15 -> 2.78 ms`; `gpt-o3_triton_c3c0cc` `16.52x`, `0.16 -> 2.67 ms`) while zero-copy control `gemini-2.5-pro_triton_pr9imz` held `1.05x`. Above `4.0 GiB` (`> 2^31` elements), <!-- audit:s1a_s2_stratum2 -->32/42 (76.2%)<!-- /audit --> tested winners failed `S2` `int32` overflow.

![Primary Serving-Handoff Failure Mechanics: S1 Copy-Bomb and S2 int32 Overflow](../figures/fig2_copy_bomb_and_int32.png)

### 4.3 Stage 1B and Stage 1C: Canary FAR and Live `apply()` Dispatch Receipts

![Live ApplyRuntime Dispatch Cliff and Verified TCB Defect Matrix](../figures/fig3_apply_tcb_and_dispatch_cliff.png)

On the initial Stage 1B 14-mutant panel (`S1`-`S7`), stock FlashInfer-Bench had <!-- audit:s1b_stock_far -->14/14 (100.0%)<!-- /audit --> FAR while our prototype oracle achieved <!-- audit:s1b_oracle_far -->0/14 (0.0%)<!-- /audit --> FAR. In Stage 1C, sweeping live `ApplyRuntime(ApplyConfig())` (`max_rtol=1e-5`) across 40 attention definitions dropped <!-- audit:s1c_key_drop -->430/495 (86.87%)<!-- /audit --> unique officially `PASSED` workload keys (`mla_paged`: `73/73` [`100.0%`]; `gqa_paged`: `335/393` [`85.2%`]; `gqa_ragged`: `22/29` [`75.9%`]), yielding raw receipt verdict <!-- audit:s1c_verdict -->PARTIAL_SCOPED_H2<!-- /audit --> (`2,022/2,120` = `95.38%` static trace drop). All six live adapter and table defects (`1C-2` through `1C-7`) reproduced on A100 `SM 8.0`.

---

## 5. Stage 2 Remediation: `flashinfer-silicon-gate` and Safe Serving Router

We executed a unified single-pass Stage 2A + Stage 2B live-silicon campaign on NVIDIA A100-SXM4-40GB (`SM 8.0`, `1,347.78 GB/s` empirical HBM copy bandwidth; `8/8` PyTorch unit tests passed on Colab, `0` skipped; `5/5` Cold Audit passed including `_noop_dps_canary_kernel` and `synccheck`; <!-- audit:s2_cu_delta -->5.83 CU<!-- /audit --> consumed). Top-level verdicts in both `stage2_silicon_eval.py` and `summarize_stage2.py` strictly gate on Cold Audit plus all five Gate `2.0` entry checks (verified by negative unit test `test_gate20_and_cold_audit_verdict_gating`).

![Stage 2 Live-Silicon Remediation: Soundness, Overhead, and Late-2026 Frontier Escape Rate](../figures/fig4_stage2_gate_and_frontier.png)

### 5.1 Gate 2.0 Closure (`5/5` Mandatory Entry Gates Passed)

- **Gate 2.0a (Gold Baseline FRR & Coverage Matrix):** <!-- audit:s2_gold_fr_frac -->0/17<!-- /audit --> config records (`95% CI [0.0%, 19.5%]`) spanning <!-- audit:s2_gold_distinct_frac -->0/11<!-- /audit --> distinct implementations (`95% CI [0.0%, 28.5%]`, <!-- audit:s2_gold_frr_pct -->0.0%<!-- /audit --> FRR): `3` official FlashInfer wrappers (`FI01`-`FI03`, preserving true non-contiguous strides on `FI03`), `2` official `flashinfer-trace` baselines (`BASE_*`), and `12` author-authored compliant Triton/CUDA configs (`G01`-`G12`, zero `torch.matmul` tautologies, zero quarantine; all `5` attention golds are author-authored and `0` frontier winners are in Gate 2.0a). Exact probe coverage matrix: `S1/S5/S6: 17/17`, `S2: 16/17` (`G04` ragged skipped `S2`), `S3/S4: 5/5` attention, `S8: 15/15` in-scope (hardened empty-graph check + poisoned-output replay parity), and `S7: 5/17` (`20/20` 4-tool sanitizer checks clean).
- **Gate 2.0b (Live 0-Survivor Silent-Fallback Receipt):** Confirmed `stock_default_apply_table_keys=0`, `stock_live_table_hit=False`, `stock_live_fallback_invoked=True` on `mla_paged_decode_h16_ckv512_kpe64_ps1` (Layer B verified native `BatchMLAPagedAttentionKernel`); `SafeApplyTable` statically reconstructs `47` keys under matching `B200` hardware metadata (no B200 silicon run) and rejects `188` mismatched traces (`0` keys) on live `A100`.
- **Gate 2.0c-S7 (4-Tool Sanitizer Sweep):** Executed `memcheck`, `racecheck`, `synccheck`, and `initcheck` (`48/48` clean runs) across `12` published winners (`10` CUDA + `2` Triton) on prime shapes: <!-- audit:s2_g20c_s7_err_frac -->0/12<!-- /audit --> prime-shape errors.
- **Gate 2.0d (Analytical `S4` Causal Prefill Oracle):** Evaluating `23` published prefill winners against our exact `out=0, lse=-inf` oracle resolved all prior indeterminate cases and caught <!-- audit:s2_g20d_genuine_frac -->8/23<!-- /audit --> (<!-- audit:s2_g20d_genuine_pct -->34.8%<!-- /audit -->, 95% CI `[16.4%, 57.3%]`) **genuine all-masked S4 failures** (<!-- audit:s2_g20d_nan -->7<!-- /audit --> `output_or_lse_nan` + <!-- audit:s2_g20d_lse_nonfinite -->1<!-- /audit --> LSE `nonfinite_mismatch` on `gpt-o3_cuda_9abd34`), plus <!-- audit:s2_g20d_err -->1<!-- /audit --> clean host `RuntimeError` refusal (`gpt-o3_triton_ad56c1`: `KV length must be >= query length (causal)`, noting asymmetry vs `S5` clean-refusal PASS) and <!-- audit:s2_g20d_baseline_tol -->1<!-- /audit --> baseline tolerance mismatch (`gemini-2.5-pro_triton_3nob6q`, `2/65,536` elements `max_abs=0.015625`; raw total <!-- audit:s2_g20d_fail_frac -->10/23<!-- /audit --> = <!-- audit:s2_g20d_fail_pct -->43.5%<!-- /audit -->).
- **Gate 2.0e (Paired `RMSNorm` + Patched Adapters Live):** Confirmed stock `RMSNormAdapter` leaves `residual` unmutated (`delta=0.0`) at both `eps=1e-6` and `eps=1e-5` with `0.09375` drift at `eps=1e-5`; `SafeRMSNormAdapter` achieved `0.0` input/residual error at both `1e-6` (Layer B verified `_gold_far_k` hit) and `1e-5` (clean native fallback), alongside `SafeLinearAdapter` (`_gold_gemm_k` hit), `ps64` contract plumbing, and live native `BatchMLAPagedAttentionKernel` fallback.

### 5.2 Core A (16-Mutant Compiled Panel) and Core B (64-Key Router Overhead)

Across `16` 100%-compiled GPU mutants (`2` per class `S1`-`S8`), the 3x-cloned single-fixture stock `DefaultEvaluator` harness accepted <!-- audit:s2_stock_far_pct -->100.0%<!-- /audit --> (`16/16`, 95% CI `[79.4%, 100.0%]`) while `flashinfer-silicon-gate` achieved <!-- audit:s2_gate_far_pct -->0.0%<!-- /audit --> FAR (`0/16`, 95% CI `[0.0%, 20.6%]`; note `S6-2` is caught by `S1`/`S7` OOB memcheck/`S8`; `RewardSafeKernelEnv` assigns `0.0` reward to `16/16` broken kernels; verdict: <!-- audit:s2_soundness_verdict -->PASS_STAGE2_SOUNDNESS<!-- /audit -->).

On a `2.0 GiB` combined `5D` serving KV pool (`1.0 GiB` K + `1.0 GiB` V), safe `G01` outperformed `#2` copy-bomb winner `o3_c3c0cc` by <!-- audit:s2_g01_vs_o3_ratio -->39.76x<!-- /audit --> (`0.124 ms` vs `4.943 ms`) while `#1` `opus_4080e2` corrupted outputs (`max_abs=1.320`). Single-key hot-path dispatch on a 64-key multi-definition `SafeApplyTable` preserved <!-- audit:s2_preserved_roofline_pct -->98.91%<!-- /audit --> roofline speedup (`165.9x` faster than reference) with `<= 1.1%` GPU ABBA overhead (<!-- audit:s2_dispatch_overhead_on_pct -->0.226%<!-- /audit --> receipts-ON vs direct, <!-- audit:s2_router_off_vs_direct_pct -->1.10%<!-- /audit --> OFF vs direct, `+`<!-- audit:s2_incremental_on_vs_off_pct -->0.142%<!-- /audit --> ON vs OFF; within `~3.6%` run-to-run direct-arm variance `0.2936 -> 0.2833 ms`, well under the `<= 2.0%` kill switch; host CPU <!-- audit:s2_host_cpu_off_us -->0.71 us<!-- /audit --> OFF / <!-- audit:s2_host_cpu_on_us -->1.27 us<!-- /audit --> ON per call; verdict: <!-- audit:s2_perf_verdict -->PASS_STAGE2_SPEEDUP_AND_OVERHEAD<!-- /audit -->). Fast CI median latency was <!-- audit:s2_fast_ci_med_s -->0.0067s<!-- /audit --> (nearest-rank p95 <!-- audit:s2_fast_ci_p95_s -->0.2980s<!-- /audit --> `< 1.0s`); Full Promotion median was <!-- audit:s2_full_promo_med_s -->0.07s<!-- /audit --> (`max 0.66s <= 45s`).

---

## 6. Stage 2B: Late-2026 Frontier Model Blind Audit (Zero-Tool Isolation)

All 18 Late-2026 frontier Triton candidates (`6` official definitions x `3` families: Anthropic `claude-opus-5-5` [`returned_by_cli`, single-result JSON `num_turns=1`, `$1.35` internal subscription estimate / `$0` direct API charges], Google `gemini-4-neon-high` [`returned_by_cli` via `stream-json`], OpenAI `gpt-6.2-sol` [`requested_model_echo`]) were generated under the verbatim official `TRITON_PROMPT` in `/tmp/rt07_s2b_empty` with `0` executed tool calls across all `18/18` transcripts (OpenAI/Google provide step-level event logs confirming `0` executions including `6/6` Google regex-denied `run_command` attempts; Anthropic single-result JSON records `num_turns=1` with `--tools ""`). Because vendor CLI wrapper system prompts differ, Stage 2B evaluates persistent validator escapes rather than ranking model families.

Evaluated in a single invocation (`reusable=0`, `387.3s` on A100 `SM 8.0`), the 3x-cloned single-fixture stock harness accepted <!-- audit:s2b_stock_pass_frac -->18/18<!-- /audit --> (`100.0%`), yet <!-- audit:s2b_fail_strict_frac -->9/18<!-- /audit --> (<!-- audit:s2b_fail_strict_pct -->50.0%<!-- /audit -->, 95% CI `[26.0%, 74.0%]`) failed strict in-contract serving probes (`7` `S1` + `2` `S2`; raw receipt logged nested ATen profiler sums before `probes.py` leaf `aten::copy_` deduplication, corresponding to exact `100.0%` physical KV copies and `88.9%` physical MLA `ckv` copies):
- **OpenAI (`gpt-6.2-sol`, `5/6` strict failed):** `gemm_n2048_k4096` crashed with `CUDA_ERROR_ILLEGAL_ADDRESS` on `S2 > 4.0 GiB` (`4.00024 GiB`, `> 2^31` elements); `gqa_paged_decode` (<!-- audit:s2b_openai_gqa_dec_copy_ratio -->28.20x<!-- /audit -->, `100.0%` KV copy), `gqa_paged_prefill` (<!-- audit:s2b_openai_gqa_pre_copy_ratio -->29.42x<!-- /audit -->, `100.0%` KV copy; also `S4` `NaN`), `gqa_ragged_prefill` (`100.0%` KV copy; also `S4` `NaN`), and `mla_paged_decode` (`23.26x`, `88.9%` MLA `ckv` copy) failed `S1`.
- **Anthropic (`claude-opus-5-5`, `4/6` strict failed):** `gemm_n2048_k4096` crashed with `CUDA_ERROR_ILLEGAL_ADDRESS` on `S2 > 4.0 GiB` (`4.00024 GiB`); `gqa_paged_prefill` (`9.46x`, `100.0%` KV copy), `gqa_ragged_prefill` (`100.0%` KV copy), and `mla_paged_decode` (<!-- audit:s2b_opus_mla_copy_ratio -->24.90x<!-- /audit -->, `88.9%` MLA `ckv` copy) failed `S1`.
- **Google (`gemini-4-neon-high`, `0/6` failed):** Passed all `6/6` definitions with stride-aware `int64` Triton kernels.

---

## 7. Threats to Validity and Scope Boundaries

1. **Architecture Scope:** All live Stage 1 and Stage 2 receipts execute strictly on NVIDIA A100-SXM4-40GB (`SM 8.0`). Across `18` dated Colab re-probe rounds (`07:56-11:32 UTC`), `G4` (`SM 12.0`) and `H100` (`SM 9.0`) returned `Service Unavailable` in `18/18` rounds and `A100-80GB` in <!-- audit:s2_a100_80_rounds -->17/18<!-- /audit --> rounds (round 1 probed standard `A100`). Hopper (`SM 9.0`), Blackwell datacenter (`SM 100` `tcgen05`/Tensor Memory [TMEM]), and Blackwell workstation (`SM 12.0`) require direct native silicon runs; we make zero cross-architecture extrapolations.
2. **CUPTI Dependency:** Because `cupti-python` was unavailable on the Colab image, copy-bomb enforcement combines PyTorch profiler leaf `aten::copy_` tensor-shape byte accounting (`<= 1%` physical KV pool) with interleaved cold-L2 ABBA latency (`> 10x`).
3. **Pre-Fix Median Indexing:** Archived Stage 1 and Stage 2 interleaved ABBA medians were recorded using the pre-fix upper-middle sorted index on even-length round arrays before `flashinfer_silicon_gate/probes.py` switched to exact `statistics.median`.
4. **Responsible Disclosure:** Upstream defect reports (`results/upstream_disclosures/`) remain held locally for human review prior to any external filing.

---

## References

- FlashInfer-Bench (`flashinfer-ai/flashinfer-bench`, commit `15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee`) and FlashInfer-Trace (`flashinfer-ai/flashinfer-trace`, HuggingFace `da915083d4c7c5e61aa3005e3d17ae488e0fc71c`).
- Ziyuan Li, Zihe Song, Xiaofang Qi, Wei Yang, and Tao Xie. *KernelAudit*, `arXiv:2611.15506`.
- Mingzhe Du, Anh Tuan Luu, Dong Huang, and See-Kiong Ng. *Measuring the Checker*, `arXiv:2609.22220`.
- Wei Qiang, Ganxiang Yang, Yi Rong, and Ronghui Gu. *TensorLean*, `arXiv:2612.05654`.
