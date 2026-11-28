# Gated DeltaNet Triton Kernel Autoresearch Program (`deltanet-triton-autoresearch`)

> **Mission:** Push Gated DeltaNet recurrent decode and speculative multi-token tree-verification kernels in `kernels/deltanet_triton.py` to the hardware HBM roofline on T4 (SM75), L4 (SM89), and A100 (SM80) while maintaining **zero numerical drift** against the frozen FP32 oracle (`reference.py`).

---

## 1. Non-Negotiable Ground Rules & Invariants

1. **Frozen Numerical Oracle Gate (`reference.py` & `bench.py`)**:
   - Every candidate kernel MUST pass all 6 oracle gates in `bench.py` BEFORE any latency measurement is accepted:
     - FP32 parity: `max_abs_err <= 1e-5`
     - BF16 / FP16 parity: `max_abs_err <= 2e-3`
     - Exact equivalence across all 3 speculative rollback strategies (`naive_recompute`, `snapshot_copy`, `checkpoint_delta_rollback`) and `deltanet_fused_spec_verify_triton` across `accept_len in 0..K` and branching trees with extreme decay `g_t in [-8.0, -0.01]`.
   - Any oracle failure aborts immediately (exit code 1) and logs `DISQUALIFIED_ORACLE` in `results.tsv`.
2. **Zero Reward Hacking / Zero Shape-Specific Shortcuts**:
   - Never modify `reference.py`, tolerances (`1e-5` / `2e-3`), or `tests/test_deltanet_oracle.py` during optimization.
   - Never cache outputs across benchmark iterations or skip state writes for `accept_len > 0`.
   - Every optimization must be valid for arbitrary batch sizes `B`, head counts `H`, head dims `(d_k, d_v)`, draft lengths `K`, and arbitrary `accepted_node` masks.
3. **Edit Scope**:
   - Autonomous kernel iterations edit ONLY `kernels/deltanet_triton.py` and log results to `results.tsv`.

---

## 2. Objective Function & Keep/Discard Policy

Primary metrics emitted by `bench.py`:
- **`geomean_spec_speedup_x`** — geometric mean speedup of `deltanet_fused_spec_verify_triton` over `tree_verify_snapshot_copy` across `B in [1, 8, 32, 64]` × `K in [4, 8, 16]` (**maximize**).
- **`step_b32_pct_peak_bw`** — achieved % of peak GPU HBM bandwidth at `B = 32, K = 1` (target: **≥ 75% on T4/L4, ≥ 70% on A100**).
- **`step_b1_eff_bw_gbps`** — low-batch interactive decode bandwidth at `B = 1, K = 1` (**maximize**).
- **`oracle_max_abs_err`** — worst absolute error across all 6 oracle gates (**must stay within hard ceiling**).

**Keep Rule:**
- `KEEP` only if:
  1. `pytest tests/test_deltanet_oracle.py` passes 100%,
  2. `bench.py` passes all 6 oracle gates,
  3. Primary metric (`geomean_spec_speedup_x` or `step_b32_pct_peak_bw`) improves by **≥ +2.0%** without regressing low-batch `B = 1` latency by more than 3%.
- Log **every** experiment (including failed/regressed hypotheses) as a row in `results.tsv` to preserve negative knowledge.

---

## 3. High-Leverage Triton Kernel Optimization Search Space

| Priority | Hypothesis Axis | Target Kernel | Why It Moves the Roofline |
|---|---|---|---|
| **P0** | **`BLOCK_K` / `BLOCK_V` tile geometry & `num_warps` / `num_stages` sweep** | `_deltanet_recurrent_step_kernel`, `_deltanet_fused_spec_verify_linear_kernel` | At `B=1, H=16..32`, smaller `BLOCK_V=16` spawns 128–256 CTAs to saturate all 40–108 SMs; at `B=32..64`, larger `BLOCK_V=32..64` amortizes `q, k` loads and improves coalesced 128-byte cache-line utilization. |
| **P0** | **Register-pressure minimization in multi-step speculative verify** | `_deltanet_fused_spec_verify_linear_kernel` | Keeping both `s_curr` and `s_commit` `[128, BLOCK_V]` in FP32 registers doubles register pressure. Test early-exit when `max(accept_len)` is reached vs keeping `s_commit` in BF16/FP16 registers (`tl.bfloat16` / `tl.float16`) or spilling only at `step == accept_len - 1` (single predicate store to HBM!). |
| **P0** | **Single-tile speculative verify (zero second register tile!)** | `_deltanet_fused_spec_verify_linear_kernel` | If we emit the HBM store of `s_out` *inside* the loop right when `step == accept_len - 1` (or before loop if `accept_len == 0`), we eliminate `s_commit` completely — **cutting register usage in half** (allowing `BLOCK_V=64` with zero register spills on T4 SM75!). |
| **P1** | **Split-K vs Tile-Resident hybrid for `B = 1` low-occupancy decode** | `_deltanet_recurrent_step_kernel` | When `B * H * (D_V / BLOCK_V) < 2 * num_SMs` (e.g., `B=1, H=8` on A100's 108 SMs), splitting `D_K` across 2 CTAs with atomic/two-stage reduction doubles SM occupancy. |
| **P1** | **Fused branching-tree single-kernel verify + commit** | `_deltanet_commit_tree_deltas_kernel` | Fuse the `base_k = S_0^T K`, `base_q = S_0^T Q` GEMV projections + compact rank-1 delta recurrence + accepted-path commit into ONE Triton kernel so branching trees also achieve 1 HBM read + 1 HBM write end-to-end. |
| **P1** | **Fused FP8 E4M3FN state kernel (SM89 L4 / H100) + INT8 group-32 autotuning** | `_deltanet_int8_state_step_kernel` | Cuts recurrent-state HBM traffic by **2× vs BF16** and **3.6× vs FP32**, shifting the memory-bandwidth roofline upward directly while tracking multi-step RMSE against the FP32 oracle. |
| **P2** | **Vectorized warp-level reductions & `eviction_policy="evict_first"`** | All kernels | Streaming `S_in` / `S_out` with `eviction_policy="evict_first"` keeps `q/k/v` and L2-hot weights resident in L2 cache during large-batch decode (`B=32..64`). |

---

## 4. Autonomous Iteration Loop

```bash
# 1. Inspect current best & hypothesis backlog
tail -n 10 results.tsv

# 2. Formulate ONE hypothesis and edit kernels/deltanet_triton.py

# 3. Fast correctness gate
pytest tests/test_deltanet_oracle.py -q

# 4. Full oracle-gated roofline benchmark (CUDA on Colab / local GPU)
ORX_RUN=1 python3 bench.py \
  --device auto --dtype auto \
  --batches 1,8,32,64 --draft-ks 1,4,8,16 \
  --orx --json-out results/bench_summary.json

# 5. Append row to results.tsv (keep or discard)
#    If improved & green -> git commit -am "expN: <hypothesis summary>"
#    If regressed/failed -> git checkout -- kernels/deltanet_triton.py
```
