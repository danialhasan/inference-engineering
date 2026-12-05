# Upstream Disclosure Draft 02: Four FlashInfer Integration Adapter Contract Bugs

- **Status:** LOCAL DRAFT ONLY (held for human review; not yet submitted upstream)
- **Target Repository:** `flashinfer-ai/flashinfer-bench` (pinned commit `15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee`)
- **Empirical Silicon Verification:** Colab `NVIDIA A100-SXM4-40GB` (`sm_80`, `flashinfer 0.7.6.post1`)

---

## Four Verified Live-Silicon Adapter Defects

### 1. `LinearAdapter`: 100% Silent Fallback Due to Nonexistent `runtime_kwargs` Argument
- **Location:** `flashinfer_bench/integration/flashinfer/adapters/linear.py:69-72`
- **Root Cause:** Calls `apply(_resolve_def_name(weight), runtime_kwargs=rk, fallback=_fb)`, but `flashinfer_bench.apply.apply()` accepts `kwargs=`, not `runtime_kwargs=`. The resulting `TypeError: apply() got an unexpected keyword argument 'runtime_kwargs'` is swallowed by `except Exception: return orig(*args, **kwargs)`.
- **Live Receipt:** `5/5` (`100.0%`) calls to `torch.nn.functional.linear` inside active `ApplyRuntime` swallowed `TypeError`, never reached `ApplyRuntime.dispatch()`, and fell back silently to cuBLAS (`ampere_fp16_s16816gemm_fp16_128x64_ldg8_f2f_stages_64x4_tn`).
- **Fix:** Replace `runtime_kwargs=rk` with `kwargs=rk` and remove the silent bare `except Exception:` swallowing internal adapter `TypeError`s.

### 2. `GQAPagedDecodeAdapter` (`page_size=64`): `ValueError` Crash from Omitted `kv_last_page_len`
- **Location:** `flashinfer_bench/integration/flashinfer/adapters/gqa_paged_decode.py:55-63, 87, 109-122`
- **Root Cause:** Allows `page_size in (1, 64)` and resolves `gqa_paged_decode_h32_kv8_d128_ps64`, whose official schema requires `kv_last_page_len` (`7` value-returning inputs), yet `plan_wrapper` never captures `last_page_len` and `run_wrapper` omits it from `rk`. `Definition.merge_kwargs_to_args()` breaks at index `5`, causing `ApplyRuntime.dispatch()` (`runtime.py:180-185`) to raise `ValueError: expected 7 (value-returning) or 9 (destination-passing), got 5`.
- **Fix:** Capture `ctx["kv_last_page_len"] = bound.get("last_page_len")` in `plan_wrapper` and include `"kv_last_page_len": ctx["kv_last_page_len"]` in `rk` when `page_size > 1` (or fall back if unavailable).

### 3. `MLAPagedAdapter`: Fallback Crash via Local Variable `kwargs` Shadowing
- **Location:** `flashinfer_bench/integration/flashinfer/adapters/mla_paged.py:82, 157, 167, 178-179`
- **Root Cause:** `run_wrapper(inst, *args, **kwargs)` overwrites the parameter `kwargs` with the kernel argument dictionary (`{"q_nope": ..., "kv_indptr": ..., ...}`), and `_fallback` then invokes `orig(inst, *args, **kwargs)`. Every table miss crashes with `TypeError: BatchMLAPagedAttentionWrapper.run() got multiple values for argument 'q_nope'` (or unexpected keyword `kv_indptr`).
- **Fix:** Rename the local kernel dictionary to `rk` (matching other adapters) so `_fallback` preserves the original `args` and `kwargs` passed to `run_wrapper`.

### 4. `RMSNormAdapter`: Silent Residual-Stream Non-Mutation and Dropped `eps`
- **Location:** `flashinfer_bench/integration/flashinfer/adapters/rmsnorm.py:32-59`
- **Root Cause:** Native `flashinfer.norm.fused_add_rmsnorm(input, residual, weight, eps=1e-6)` mutates **both** `input` and `residual` in place (`residual += input; input = rmsnorm(residual, weight, eps)`) and honors custom `eps` (such as Llama-3 `eps=1e-5`). `RMSNormAdapter` discards `eps`, dispatches an out-of-place `fused_add_rmsnorm_h*` kernel (hardcoded `eps=1e-6`), and returns the new tensor without writing back to `input` or `residual`.
- **Live Receipt:** On `fused_add_rmsnorm_h2048` dispatching `gpt-o3_triton_2e18c2`, native FlashInfer mutated both tensors in place whereas `ApplyRuntime` left `input` delta = `0.0` and `residual` delta = `0.0` (100% silent residual-stream loss) and produced `0.0938` output drift at `eps=1e-5`.
- **Fix:** Check `abs(eps - 1e-6) <= 1e-12` (falling back to `orig` for non-`1e-6` `eps`), compute `summed = input_tensor + residual`, write `residual.copy_(summed)` and `input_tensor.copy_(ret)` in place, and return `None` matching native `flashinfer.norm.fused_add_rmsnorm`.
