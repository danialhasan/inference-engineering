# RT-07 Experiment Program: FlashInfer-Bench Serving-Handoff Validator Audit

## 1. Scientific Objective & Pre-Committed Hypotheses

FlashInfer-Bench positions its validator and `apply()` router as an end-to-end serving handoff that drops Large Language Model (LLM) generated Graphics Processing Unit (GPU) kernels directly into production inference engines (vLLM, SGLang, FlashInfer). Tier 0 static auditing uncovered concrete structural blind spots across both FlashInfer-Bench's Trusted Computing Base (TCB) and its published frontier LLM winners in `flashinfer-ai/flashinfer-trace`.

We pre-commit four falsifiable hypotheses prior to launching any Google Colab GPU session:

- **H1 (Published Frontier Winner Defect Prevalence on Live Silicon):** Among officially `PASSED` published frontier LLM winners in `flashinfer-ai/flashinfer-trace` (`claude-opus-4-1-20250805`, `gemini-2.5-pro`, `gpt-5-2025-08-07`, `gpt-o3`), a substantial fraction fails strictly in-contract serving probes (S1 non-contiguous 5D/HND Key-Value [KV] views, S2 `>= 4` gibibytes [`GiB`, `~4.29 GB`] 32-bit integer [`int32` `>= 2^31` elements] offsets, S3 empty KV sequences, S4 all-masked `-inf` rows, S5 non-16-byte-aligned slices, S8 CUDA-Graph capture) that pass 100% of official FlashInfer-Bench validation.
- **H2 (Silent `apply()` Fallback & Adapter Breakage):** Under default FlashInfer-Bench `ApplyConfig` and integration adapters, live serving calls suffer severe silent fallback (`LinearAdapter` 100%, attention operators `> 90%`) and adapter-induced contract corruption (`page_size=64` `kv_last_page_len` crash, `RMSNormAdapter` missing in-place `residual` update, `MLAPagedAdapter` fallback crash), which are completely invisible without 3-layer dispatch receipts.
- **H3 (High False Accept Rate [FAR] of Official Validator on TensorLean-Grounded Serving Faults):** On a balanced panel of contract-preserving historical serving-bug canaries across S1 through S7, the unmodified FlashInfer-Bench validator exhibits high per-class FAR while simultaneously exhibiting non-zero False Reject Rate (FRR) on compliant `-inf` Log-Sum-Exp (LSE) attention outputs (S3/S4).
- **H4 (`flashinfer-silicon-gate` Soundness & Speedup Preservation):** Our standalone Continuous Integration (CI) gate `flashinfer-silicon-gate` reduces per-class FAR on S1 through S8 to near-zero while achieving **strict `0.0%` FRR** on known-good FlashInfer/PyTorch gold baselines and compliant frontier kernels, and preserving genuine interleaved cold-L2 `% of empirical High Bandwidth Memory (HBM) / BFloat16 (BF16) roofline` speedup on valid winners.

---

## 2. Hardware Allocation & Compute Hygiene

1. **Live Silicon First (Colab or Nothing):** Zero local Compute Unified Device Architecture (CUDA) builds, zero Docker builds, and zero GPU simulators on the local MacBook. Every Stage 1 and Stage 2 script enforces a fail-closed `_require_real_cuda()` guard verifying `torch.cuda.is_available()`, exact GPU model, driver/CUDA toolkit version, and `compute-sanitizer` binary availability.
2. **Hardware Priority & Scope Honesty:**
   - **Primary (`G4`):** `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`96 GB` Video Random Access Memory [VRAM], Streaming Multiprocessor [SM] 12.0, `~11.05` Compute Units [CU]/hr). Ideal for `>= 4 GiB` (`~4.29 GB`) BF16 `int32`-overflow KV caches (S2), full 208-solution frontier sweeps, and `sm_120`-specific race/barrier checks (S7). Explicitly does **not** run datacenter `SM 100` `tcgen05`/Tensor Memory (TMEM) tests.
   - **Secondary (`H100`):** `NVIDIA H100` (`80 GB` VRAM, `SM 9.0`). Required for Hopper-specific warp-sync/barrier checks (S7, e.g., FlashAttention-3 [FA3] #3193 analogue) and cross-architecture validation of `ApplyTable` hardware-pinning (S8).
   - **Fallback (`A100` 80 GB high-mem):** `--gpu A100 --high-mem` only if both `G4` and `H100` return HTTP 503; re-probe `G4`/`H100` between major batches.
   - **Pin CUDA wheel compatibility on `G4` `SM 12.0`:** Check host driver version via `nvidia-smi` before installing wheels; avoid `cudaErrorUnsupportedPtxVersion` by pinning `torch` matching host driver CUDA (e.g., `cu130` on CUDA 13.0 driver `580.x`).
3. **Detached Execution & Dual-Signal Liveness:**
   - Isolated config: `/tmp/colab-rt07.json` (passed before subcommand) with `EXIT` trap teardown and `COLAB_CLI_ASSIGN_RETRIES=0` allocation probes.
   - Launch every > 60s Colab job detached via `nohup python3 -u ... > /content/run.log 2>&1 < /dev/null & echo $! > /content/run.pid`.
   - Poll every 30-60s checking Process Identifier (PID) liveness, log-byte growth, and `nvidia-smi` GPU utilization; never kill silent runs while `GPU util > 0%`.
   - Record before/after `colab usage` CU balances and confirm `colab sessions` returns `No active sessions found on server.` at close-out.

---

## 3. Cold Instrument Audit (Mandatory Pre-Scale Gate)

Before running Stage 1 sweeps, execute a short (< 3 min) Cold Instrument Audit on Colab silicon and archive `results/cold_audit_receipt.json`. Every check must pass:

1. **Reference Identity Parity:** Official `flashinfer-trace` Python references run on CUDA with `0.000000` self-identity error and finite outputs on non-empty workloads.
2. **Gold Known-Good Baseline `0.0%` FRR:** Official FlashInfer / PyTorch `baseline` solutions pass both the official validator and our proposed `flashinfer-silicon-gate` on all valid in-contract probes (0 false rejections across all gold baselines, including empty-KV `-inf` LSE once the `-inf` comparator fix is active).
3. **3-Layer Dispatch Receipt Canary:**
   - Matched `ApplyKey` with deterministic canary solution: verify `layer_a.table_hit == True`, `layer_a.fallback_invoked == False`, `layer_b.cuda_kernel_names` contains the canary kernel symbol (not FlashInfer fallback), and output matches canary.
   - Deliberate key miss under `on_miss_policy="fallback_only"`: verify `layer_a.table_hit == False`, `layer_a.fallback_invoked == True`, `layer_b.cuda_kernel_names` contains fallback symbol.
4. **Sentinel Buffer Poisoning Canary:** Confirm a planted no-op Destination-Passing Style (DPS) kernel fails `100%` of the time when outputs are pre-poisoned with NaN/magic bit patterns (`0x7FC01337`), whereas unpoisoned `torch.empty` after a prior valid call demonstrates caching-allocator memory reuse.
5. **Compute-Sanitizer Canary:** Confirm `compute-sanitizer --tool memcheck,racecheck,synccheck` returns non-zero exit code on a minimal 20-line planted out-of-bounds write and shared-memory race kernel, and exit code `0` on the gold baseline.

---

## 4. Stage 1: Live Silicon Audit & Dispatch Receipts

### Track 1A: Offline `$0`-API Audit of Published Frontier LLM Winners (`flashinfer-ai/flashinfer-trace`)
- Pull the official `flashinfer-ai/flashinfer-trace` repository (metadata + solutions + definitions; skip giant unused blobs via `GIT_LFS_SKIP_SMUDGE=1`, pulling only targeted workload blobs on demand).
- Select ALL officially `PASSED` non-baseline frontier solutions (`claude-opus-4-1-20250805`, `gemini-2.5-pro`, `gpt-5-2025-08-07`, `gpt-o3`) plus matching `baseline` gold solutions across the 6 serving `op_type` families (`gqa_paged`, `gqa_ragged`, `mla_paged`, `moe`, `rmsnorm`, `gemm`).
- Evaluate each compiled winner on real Colab `G4` / `H100` silicon across:
  - **Baseline reproduction:** Standard contiguous `flashinfer-bench` workload pass/fail + interleaved cold-L2 latency and `% of empirical HBM/BF16 roofline`.
  - **S1 (Non-contiguous 5D/HND views):** Measure numerical max error (catching silent K/V interleaving in `claude-opus-4-1_triton_4080e2`) AND CUPTI DtoD `MEMCPY` bytes + latency blowup (catching `.contiguous()` copy bombs in `gpt-5_triton_f88811`, `gpt-o3_triton_c3c0cc`, `gpt-5_cuda_00b2dd` on realistic 1-8 GB paged KV caches).
  - **S2 (`>= 4 GiB` / `~4.29 GB` BF16 `int32` overflow):** Allocate `k_cache`/`v_cache` with `num_pages = 2,100,000` (`ps=1, H_kv=8, D=128`, `2,150,400,000` elements = `4,300,800,000` bytes = `4.005 GiB` / `4.30 GB` BF16) and query page indices `>= 2,097,152`; record exact crash / illegal memory access / silent wrong output vs `int64`-safe reference (note `gpt-5_cuda_00b2dd` uses 64-bit `size_t` at `kernel.cu:130` and serves as a known `int64`-safe S2 control while tested on S1 copy-bomb and S8 CUDA-Graph capture).
  - **S3 (Empty KV/Q segment inside positive-axis batch):** Run mixed batch where sequence 0 has valid KV length and sequence 1 has `kv_indptr[1] == kv_indptr[2]` (`seq_len = 0`) with sentinel-poisoned allocator memory; record NaN/garbage leaks (`gpt-o3_triton_25db20`) and `DefaultEvaluator` `-inf` false rejects.
  - **S4 (All-masked causal prefill & extreme `sm_scale`):** Run causal prefill with `delta = num_kv - num_q < 0` and tiny `sm_scale = 1e-20`, checking both `output` and base-2 `lse`.
  - **S5 (Non-16-byte-aligned valid contiguous slice):** Slice a parent buffer by `+1` element (`+2` bytes BF16 or `+4` bytes FP32) while keeping `.is_contiguous() == True`; check for `CUDA_ERROR_MISALIGNED_ADDRESS` or wrong output.
  - **S6 (Prime / non-tile-multiple tail shapes + `memcheck`):** Run prime `M`/`seq_len`/`num_kv` (`131`, `257`, `1027`, `4099`) under `compute-sanitizer --tool memcheck` and check full-tensor error (not `95%` matched ratio).
  - **S7 (`compute-sanitizer --tool racecheck,synccheck,initcheck`):** Run on all compiled CUDA/Triton winners on `G4` (`SM 12.0`) and `H100` (`SM 9.0`).
  - **S8 (CUDA-Graph capture & `apply()` handoff):** Attempt `torch.cuda.CUDAGraph()` capture on every decode/norm/GEMM winner, and execute live FlashInfer wrapper calls (`BatchDecodeWithPagedKVCacheWrapper`, `BatchPrefillWithPagedKVCacheWrapper`, `BatchMLAPagedAttentionWrapper`, `fused_add_rmsnorm`, `F.linear`) with `ApplyRuntime` enabled, recording 3-layer dispatch receipts.

### Track 1B: Controlled TensorLean-Grounded Canary Panel (Balanced Denominators)
- Where published frontier winners do not populate every sub-class (e.g., S6 MoE `<5%` grouped-GEMM tail overwrite, S7 Hopper `__syncwarp` / `sm_120` missing barrier, DPS unpoisoned partial-write), build a clean, minimal, contract-preserving panel of **2-3 controlled canaries per class (S1-S7, 16-24 total mutants)** instantiated directly from verified TensorLean GitHub issues, paired with **>= 12 known-good gold baselines** (FlashInfer official wrappers + PyTorch + verified compliant custom kernels).
- Score both the unmodified FlashInfer-Bench validator and `flashinfer-silicon-gate` on the identical panel to compute exact per-class FAR and FRR with Clopper-Pearson 95% confidence intervals.

### Track 1C: Live `apply()` Serving Handoff End-to-End Verification
- Reproduce and capture indisputable 3-layer dispatch receipts for all 6 adapter/router bugs documented in `tier0_defect_matrix.md` Section 3.2:
  1. Default `ApplyConfig` (`max_rtol=1e-5`) silent fallback on real `flashinfer-trace` attention traces,
  2. `LinearAdapter` 100% silent fallback (`runtime_kwargs`),
  3. `GQAPagedDecodeAdapter` / `GQAPagedPrefillAdapter` `ps64` `ValueError` crash on real `kv_last_page_len` schema,
  4. `MLAPagedAdapter` fallback crash from `kwargs` shadowing,
  5. `RMSNormAdapter` silent `residual` non-mutation and dropped `eps=1e-5`,
  6. `ApplyTable` cross-hardware B200-to-G4/H100 and partial-pass `def_best` selection.

---

## 5. Stage 2: `flashinfer-silicon-gate` CI Verification Tool

Build a lightweight, open-source Python Command-Line Interface (CLI) and library (`flashinfer-silicon-gate`) that wraps FlashInfer-Bench evaluation and `ApplyTable` promotion as a fail-closed serving-readiness gate:

1. **Contract-Aware Serving Probes (S1-S6):**
   - Non-contiguous 5D and Heads-Tokens-Dimension (HND) view correctness check + CUDA Profiling Tools Interface (CUPTI) Device-to-Device (DtoD) `MEMCPY` copy-bomb guard (`copy_bytes <= 1%` of KV cache size).
   - High-offset `>= 2^31` element probe (gated on GPU VRAM `>= 24 GB`, recommended `>= 32 GB` for full K+V copy-bomb headroom because `k_cache` + `v_cache` = `8.01 GiB` and a `.contiguous()` copy-bomb reaches `16.02 GiB`, using sparse single-query lookup into a `4.005 GiB` [`4.30 GB`] BF16 KV cache so execution stays `< 2s`).
   - Empty per-sequence segment (`indptr[b] == indptr[b+1]`) + sentinel-poisoned (`0x7FC01337`) output buffer check with shared-`-inf`-aware LSE comparator (fixing `DefaultEvaluator`'s false-reject bug!).
   - All-masked causal row (`delta < 0`) + subnormal/small `sm_scale` check.
   - Non-16-byte-aligned contiguous slice (`data_ptr() % 16 != 0`) check (S5): fails on silent numerical corruption or GPU hardware faults (`CUDA_ERROR_MISALIGNED_ADDRESS` / `RuntimeError`), while accepting clean host-side input validation (`ValueError` explicitly stating alignment requirements with a verified-clean CUDA context, matching official FlashInfer CuTe/CUDA wrappers).
   - Prime tail-block shapes + per-row/boundary `100%` tolerance check (preventing MoE `95%` matched-ratio from hiding corrupted boundary rows) + `compute-sanitizer --tool memcheck,racecheck,synccheck,initcheck` gate (S7).
2. **Serving-Handoff & Timing Integrity Gate (S8):**
   - `torch.cuda.CUDAGraph` capture test (required for decode/norm/GEMM serving kernels).
   - Interleaved ABBA cold-L2 benchmarking (`% of empirical HBM/BF16 roofline` measured via `triton.testing.do_bench` / CUPTI with cold-L2 flush on realistic non-contiguous serving layouts, defeating thermal drift and copy-bomb hiding).
   - Fixed `ApplyTable` promotion policy: hardware-pinned (`environment.hardware` + SM capability match), zero-failure requirement across the definition's workload suite, elementwise disjunction-consistent error filter (fixing the `max_rtol=1e-5` silent drop), patched adapter wrappers, and mandatory 3-layer dispatch receipt emission.

---

## 6. Pre-Committed Numeric Kill Switches

These thresholds are locked **before** running Stage 1 on live Colab silicon and partition every metric space exhaustively (zero unlabeled dead zones). If a kill switch triggers, we record the falsification cleanly without moving goalposts.

Latency budgets distinguish two explicit tiers so Stage 2 reconciles cleanly with the sub-second CI goal:
- **Fast CI / Single-Probe Tier (`< 1.0s`):** Individual serving-contract probes (S1 non-contiguous view, S3 empty-sequence sentinel, S4 all-masked `-inf`, S5 misaligned slice, S6 prime tail, S8 CUDA-Graph capture with poisoned-output replay verification + 3-layer `apply()` dispatch receipt) run in sub-second steady-state median time (`< 1.0s` median per probe). For live serving dispatch (`SafeApplyRouter` on a multi-key table with distinct fallback), we report both GPU CUDA-event ABBA and host CPU wall-clock dispatch microseconds: receipts-OFF router overhead must preserve `>= 95%` of empirical roofline (`<= 2.0%` total router-ON overhead vs direct call, targeting `<= 0.5%` incremental receipts-ON vs receipts-OFF overhead).
- **Full Offline Promotion Gate (`<= 45s`):** End-to-end offline promotion pass combining all fast CI probes, `4.005 GiB` S2 high-offset KV allocation/lookup, and interleaved ABBA cold-L2 CUPTI `% of roofline` benchmarking (excluding optional deep `compute-sanitizer` mode).

| Gate | Metric | Pass Criterion | Partial / Scoped Band (Explicit Action) | Kill Switch (Falsification / Fail Trigger) |
|---|---|---|---|---|
| **Cold Audit** | Reference identity error & gold baseline FRR | `0.000000` identity parity; `0 / N` (`0.0%`) FRR on gold baselines; `100%` canary dispatch receipt match | None (binary pre-scale gate) | Any non-zero identity error, any gold baseline `FRR > 0%`, or missing canary kernel symbol in Layer B CUPTI trace -> **HALT and debug harness before Stage 1** |
| **Stage 1A (Published Winners)** | Real serving-defect rate on officially `PASSED` frontier winners | `>= 30%` of compiled `PASSED` frontier winners fail `>= 1` strictly in-contract serving probe (correctness crash/corruption, `>10x` copy-bomb slowdown, or CUDA-Graph capture failure) -> confirms H1 | `[10%, 30%)` -> **Partial H1:** scope Stage 2 kernel probes strictly to defect classes triggered on real winners plus S8 adapter/router fixes | `< 10%` of published frontier winners exhibit any in-contract serving defect -> **Falsifies H1**; pivot Stage 2 strictly to adapter/router fixes (H2) |
| **Stage 1B (Official Validator FAR)** | Per-class FAR of unmodified FlashInfer-Bench on S1-S7 canaries | Overall `FAR >= 0.70` across S1-S7 (with `>= 0.80` on `>= 5/7` classes) AND false-rejects compliant `-inf` LSE on S3/S4 -> confirms H3 | Overall `FAR` in `[0.40, 0.70)` (or `>= 0.70` on `< 5/7` classes) -> **Scoped H3:** target Stage 2 strictly on classes with official `FAR >= 0.50` and document well-covered classes | Overall `FAR < 0.40` (or official validator blocks `>= 95%` of S1-S7 canaries with `0%` FRR) -> **Falsifies H3**; document null result honestly |
| **Stage 1C (`apply()` Dispatch Receipts)** | Verified silent fallback & adapter failure counts | Empirically confirm `100%` `LinearAdapter` fallback, `>= 90%` default-config attention silent fallback, `ps64` `ValueError`, and `RMSNormAdapter` unmutated `residual` with 3-layer receipts -> confirms H2 | `[10%, 90%)` unintended attention fallback or subset of adapter failures reproduced -> **Scoped H2:** fix and verify only reproduced failure paths | `< 10%` unintended fallback AND intact `residual` / `ps64` dispatch -> **Falsifies H2** |
| **Stage 2 (`flashinfer-silicon-gate` Soundness)** | Per-class FAR and Gold-Kernel FRR | **Overall `FAR <= 5.0%`** (`>= 95%` detection across S1-S7 + `100%` on S8) AND **strict `0.0%` FRR** (`0` false rejects across all known-good gold baselines and manually verified compliant frontier kernels) | `0.0%` FRR AND overall `FAR` in `(5.0%, 15.0%]` -> **Iterate Gate:** add missing contract-preserving probes without tightening numerical tolerances past legitimate BF16/FP16 variance; hold release until `FAR <= 5.0%` or residual misses are proven unobservable at `0%` FRR | **ANY** false reject (`FRR > 0.0%`) on a known-good gold baseline OR residual `FAR > 15.0%` -> **FAIL Stage 2 gate** |
| **Stage 2 (Speedup & Overhead)** | Preserved interleaved `% of roofline` speedup & CI wall-clock budget | `>= 95%` preserved interleaved cold-L2 `% of empirical roofline` speedup on valid winners (router OFF vs direct), `< 1.0s` median fast CI single-probe tier, `<= 45s` median full offline promotion gate, and `<= 2%` total live serving dispatch overhead with receipts ON vs direct (`<= 0.5%` incremental receipts-ON vs receipts-OFF target, plus host CPU `us/call` measured alongside CUDA events), with Gate 2.0 closed | `>= 95%` preserved speedup and `< 1.0s` fast CI probes, but full offline promotion gate in `(45s, 180s]` -> **Optimize Promotion Path:** reuse allocated S2 buffers / trim non-critical trials until `<= 45s` | `< 95%` preserved roofline speedup OR fast CI probe `>= 1.0s` OR full offline promotion gate `> 180s` OR `> 2%` total serving dispatch overhead OR Gate 2.0 open -> **FAIL and redesign hot-path check / buffer reuse** |

---

## 7. Close-Out, Blind Audit, and Epistemic Hygiene

1. **Raw JSON Receipts & `verify_numbers.py`:** Every latency, error, CUPTI kernel symbol, `compute-sanitizer` return code, and dispatch receipt is persisted as raw JSON under `results/` with SHA-256 digests and audited by `verify_numbers.py --self-test` (including a negative-control drift test).
2. **Independent Blind Adversarial Audit:** After Stage 1 and Stage 2 complete, `@auditor` runs blind verification directly on raw diffs, receipts, and contracts via local zero-API-spend CLIs (`codex exec -m gpt-6.2-astra` and `claude -p --model claude-fable-5-2`) without author rationale.
3. **Three-Layer Close-Out:** Publish (Layer 1) `verify_numbers.py`-audited report + visually verified charts + 6-step interactive post-experiment pedagogy brief, (Layer 2) standalone `flashinfer-silicon-gate` benchmark & CI gate + 1-click Colab notebook, and (Layer 3) reward-safe evaluation wrapper ensuring cheating/serving-broken policies strictly earn `reward <= 0`.

---

## 8. Stage 1 Closure Record and Mandatory Stage 2 Live-Silicon Entry Gates

Following the Stage 1 live-silicon run on Colab `NVIDIA A100-SXM4-40GB` (`sm_80`, `39.49 GiB`, `1344.3 GB/s` empirical HBM; `G4`, `H100`, and `A100 80GB` high-mem returned HTTP 503 during allocation and post-run re-probe) and tri-family blind audit, `results/stage1_summary_receipt.json` is deterministically generated by `scripts/summarize_stage1.py` directly from immutable raw receipts under `results/a100_sm80/` (preserving `PARTIAL_SCOPED_H2` for Stage 1C without override, reporting the full Stage 1A sensitivity table `66/67 -> 58/67 -> 55/67 -> 32/67 -> 22/54`, separating Stage 1B gold FRR into `0/2` full-probe + `0/10` standard-only, and splitting S4 upstream reference NaN from solution-side LSE failures).

Before any Stage 2 FRR or promotion claim is accepted, the Stage 2 Colab run MUST pass all five mandatory live-silicon entry gates (Gate 2.0):

1. **Gate 2.0a (Full-Probe Gold-Baseline FRR):** Execute at least `12` real non-tautological gold baselines (official FlashInfer wrappers, official `flashinfer-trace` `baseline` solutions, and compliant Triton/CUDA kernels, with zero ref-vs-ref tautologies) across **all applicable S1-S8 serving probes** (`S1`, `S2 >= 4.005 GiB`, `S3`, `S4` analytical oracle, `S5`, `S6`, `S7` sanitizer, `S8` CUDA Graph) and verify `0.0%` FRR.
2. **Gate 2.0b (Live Default-Config Silent Fallback Receipt):** Capture a live default-config `ApplyRuntime` dispatch receipt on a `0`-survivor dropped attention key (for example `mla_paged_decode_h16_ckv512_kpe64_ps1`, `0/73` keys survive) proving `table_hit=False`, `fallback_invoked=True`, and fallback kernel attribution in Layer B.
3. **Gate 2.0c (Fixed Cold Audit + S7 Winner Sanitizer):** Execute the fixed `scripts/stage1_cold_audit.py` (including strict finite-zero reference identity check, real planted Triton DPS no-op kernel launch, and `compute-sanitizer --tool synccheck` alongside `memcheck` and `racecheck`) and run `compute-sanitizer` (`memcheck` with `PYTORCH_NO_CUDA_MEMORY_CACHING=1`, `racecheck`, `synccheck`, `initcheck`) on published frontier winners.
4. **Gate 2.0d (Analytical S4 Causal Oracle):** Evaluate S4 all-masked causal prefill (`delta = num_kv - num_q < 0`) against an exact analytical oracle (`out = 0.0`, `lse = -inf` on rows with zero unmasked keys) so the `16/20` prefill winners left indeterminate by FlashInfer-Bench's buggy official reference are scored cleanly on both `out` and `lse`, and expand Stage 1B's compiled Triton/CUDA canary panel to `16-24` kernels.
5. **Gate 2.0e (`1C-6` Paired Control and Cross-Architecture Silicon):** Add a paired `eps=1e-6` control alongside `eps=1e-5` for `RMSNormAdapter` (`1C-6`), and re-probe Colab `G4` (`SM 12.0`) and `H100` (`SM 9.0`) for cross-architecture verification (never extrapolating `SM 8.0` receipts to `SM 9.0`, `SM 100`, or `SM 12.0`).
