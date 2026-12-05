# Upstream Disclosure Draft 03: Validator, Reference, and Dataset TCB Defects

- **Status:** LOCAL DRAFT ONLY (held for human review; not yet submitted upstream)
- **Target Repositories:** `flashinfer-ai/flashinfer-bench` (`15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee`) and `flashinfer-ai/flashinfer-trace` (`da915083d4c7c5e61aa3005e3d17ae488e0fc71c`)
- **Empirical Silicon Verification:** Colab `NVIDIA A100-SXM4-40GB` (`sm_80`)

---

## Five Verified Trusted Computing Base (TCB) Defects

### 1. `bench/utils.py` Forces `.contiguous()` While Integration Adapters Pass Non-Contiguous 5D/HND Views
- **Location:** `flashinfer_bench/bench/utils.py:251-255` vs. `flashinfer_bench/integration/flashinfer/common.py:53-77`
- **Impact:** Every workload evaluated by FlashInfer-Bench presents contiguous 4D `k_cache`/`v_cache`, whereas `normalize_paged_kv_to_nhd()` slices 5D paged KV caches (`paged_kv_cache[:, 0]`, `[:, 1]`) and permutes HND caches into non-contiguous views.
- **Live Receipt:** `#1 claude-opus-4-1_triton_4080e2` (`7,277.26x` headline winner, `48/48 PASSED`) passes contiguous tuple calls with `max_abs = 0.0` but silently corrupts live 5D FlashInfer decode output with `max_abs =` <!-- audit:s1c_opus_5d_max_abs -->3.65625<!-- /audit -->. `#2 gpt-o3_triton_c3c0cc` (`7,017.51x`) calls `.contiguous()` on the full KV cache every decode step (`aten::contiguousx2`, `aten::copy_x2`), causing a <!-- audit:s1c_o3_5d_ratio -->9.23x<!-- /audit --> interleaved cold-L2 latency cliff on a `1.0 GiB` combined K+V (`0.5 GiB` per tensor, `262,144` pages) 5D KV cache in Stage 1C and <!-- audit:s2_g01_vs_o3_ratio -->39.76x<!-- /audit --> slower than a stride-aware Triton baseline on a `2.0 GiB` combined K+V (`1.0 GiB` per tensor, `524,288` pages) 5D KV cache in Stage 2A.
- **Fix:** Evaluate paged and ragged attention kernels directly on 5D `NHD` and permuted `HND` non-contiguous views (enforcing copied KV bytes `<= 1%` of KV pool bytes) during correctness and cold-L2 benchmarking, plus misaligned contiguous slices (`data_ptr() % 16 != 0`, distinguishing clean host-side alignment `ValueError` validation from silent corruption or `CUDA_ERROR_MISALIGNED_ADDRESS` GPU faults).

### 2. `DefaultEvaluator` False-Rejects Valid `-inf` LSE and Never Checks Reference Tensors for `NaN`
- **Location:** `flashinfer_bench/bench/evaluators/default.py:141-156`
- **Impact:** Rejects any `torch.isinf(sol_tensor).any()` even when FlashInfer-Bench's own official attention references explicitly define `lse = -inf` for empty-KV or all-masked rows. Simultaneously never checks `torch.isnan(ref_tensor).any()`.
- **Live Receipt:** Passing FlashInfer-Bench's own `gqa_paged_decode_h32_kv8_d128_ps1` reference through unmodified `DefaultEvaluator.check_correctness()` on an in-contract empty-KV segment (`indptr = [0, 4, 4]`) returns `EvaluationStatus.INCORRECT_NUMERICAL` (self-rejection!).
- **Fix:** Treat shared same-sign infinities (`torch.isinf(sol) & torch.isinf(ref) & (signbit(sol) == signbit(ref))`) as exact matches, reject mismatched infinities, and explicitly fail closed if `torch.isnan(ref).any()`.

### 3. Official Causal Prefill References Emit `NaN` in `output` When `num_q > num_kv` (`delta < 0`)
- **Location:** `reference` code of all 5 causal prefill definitions in `flashinfer-trace` (`gqa_paged_prefill_causal_h32_kv4/kv8_d128_ps1`, `gqa_ragged_prefill_causal_h32_kv4/kv8_d128`, `mla_paged_prefill_causal_h16_ckv512_kpe64_ps1`)
- **Impact:** For query rows with `delta = num_kv - num_q < 0` and zero unmasked keys, the official reference applies `torch.softmax(logits, dim=-1)` over all-`-inf` rows, emitting `NaN` in `output`.
- **Fix:** Guard rows with zero unmasked keys (`~valid_mask.any(dim=-1)`) to output `0.0` (and `lse = -inf`), matching FlashAttention / FlashInfer serving semantics.

### 4. Unpoisoned `allocate_outputs()` Masks Uninitialized DPS Outputs via PyTorch Caching Allocator Reuse
- **Location:** `flashinfer_bench/bench/evaluators/utils.py:18-45`
- **Impact:** Pre-allocates destination-passing-style (DPS) outputs with uninitialized `torch.empty()`. PyTorch's caching allocator recycles prior GPU slabs of identical shape (`unpoisoned_reused_ptr=True`), allowing no-op or early-returning DPS kernels on empty-KV rows to falsely pass.
- **Fix:** Sentinel-poison floating DPS output buffers with `NaN` (and integer outputs with a non-zero sentinel) prior to every trial, and pre-poison the caching allocator before value-returning empty-KV trials.

### 5. Schema-Invalid Sampling Definition Crashes `TraceSet.from_path()` on Official `flashinfer-trace`
- **Location:** `flashinfer-trace` `definitions/sampling/top_k_top_p_sampling_from_probs_v248320.json`
- **Impact:** Omits the required `"reference"` field mandated by `Definition` (`flashinfer_bench/data/definition.py`), causing `TraceSet.from_path()` on `flashinfer-bench` `15618a67` to fail on load with `pydantic.ValidationError: 1 validation error for Definition / reference: Field required`.
- **Fix:** Add the reference implementation to `top_k_top_p_sampling_from_probs_v248320.json` or make `Definition.reference` explicitly optional for stochastic sampling definitions.
