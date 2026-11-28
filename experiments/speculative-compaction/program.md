# SpecCompact+ Autoresearch & Falsification Program (`speculative-compaction`)

> **Mission:** Eliminate the sequential compaction stall AND context-amnesia cliff in long-horizon coding/research agents via **Slot-Parallel Speculative Compaction + Speculative Raw-Slice Pinning + KV-Prefix Prefetch (`SpecCompact+`)**, verified live on CUDA against open-weight Qwen models (`Qwen2.5-7B-Instruct` verifier + `Qwen2.5-1.5B-Instruct` / `0.5B` drafter).

---

## 1. Falsifiable Claims & Non-Negotiable Oracle Gates

### Public Claim Under Test
Standard long-horizon agent harnesses perform **monolithic compaction**: when a transcript approaches the context limit, the primary target model sequentially summarizes the entire history into a single prose block, drops raw turns, and prefills the next user turn cold. A widespread assumption is that monolithic summarization is "near-lossless" for downstream tool/code execution and unavoidable in latency.

### Pre-Committed Oracle Gates (`run_kv_and_verifier_oracle_gates`)
Every run of `spec_compact.py` executes 4 deterministic gates BEFORE recording benchmark timings:
1. **`batched_shared_kv_parity`**: `batch=5` left-padded suffix decode over a shared `B=1` transcript `DynamicCache` must match 5 independent `batch=1` greedy decodes with `0` token mismatches.
2. **`parallel_verify_logit_parity`**: Single-pass `batch=5` right-padded target verification (`parallel_target_verify_Forward`) must match independent `batch=1` target NLL within `<= 8e-2` across 28-layer BF16 (`<= 1e-4` in FP32; IEEE-754 BF16 7-bit mantissa 0.5-ULP at logit scale 16 is `0.0625`).
3. **`kv_prefix_prefetch_parity`**: Cropped Longest-Common-Prefix (`slice_kv_cache`) pre-warmed execution must match cold full-sequence prefill on the exact first generated token (`top1_eq == True`) and `cosine_similarity >= 0.999`.
4. **`hallucination_and_schema_guard`**: Drafted slots containing ungrounded numeric literals (numbers absent from `<session_transcript>`) or invalid Slot-5 JSON must be deterministically rejected (`accepted == False`) and routed to selective target repair.

### What Would Falsify `SpecCompact+` ("What Would Change My Mind")
- **Latency Falsification:** If `SpecCompact+` achieves `< 1.5x` wall-clock speedup over `monolithic` on CUDA (e.g., if target verification rejections force sequential full-slot regeneration on `>= 4/5` slots).
- **Retention Falsification:** If `monolithic` matches `SpecCompact+` within `<= 5%` on exact numeric/CLI-flag QA probes and next-turn task prompts at matched compression budgets.
- **Prefetch Falsification:** If `DynamicCache` slicing + delta forward yields `< 1.5x` Next-Turn TTFT speedup over cold compacted prefill or introduces top-1 token divergence.

---

## 2. Architecture Overview

1. **Shared-Transcript KV Reuse + `B=5` Parallel Slot Drafting:**
   - Transcript prefix $P_{\text{transcript}}$ is prefilled **once** (`B=1`) on the small drafter (`Qwen2.5-1.5B-Instruct` or `0.5B`), expanded across `B=5`, and decoded simultaneously across all 5 orthogonal semantic slots (`goals`, `constraints`, `completed_work`, `open_decisions`, `speculated_next_prompts`).
2. **One-Shot Non-Autoregressive Target Verification + Selective Repair:**
   - The target model (`Qwen2.5-7B-Instruct`) prefills $P_{\text{transcript}}$ **once** (`B=1`) and scores all 5 `[slot_suffix + draft_tokens + audit_probe]` sequences in **one `B=5` forward pass**, checking:
     - Exact O(V) token rank/probability support (`rank < 32` or `p >= 0.015`),
     - Transcript numeric literal grounding,
     - 1-token `PASS` vs `REPAIR` audit logit margin.
   - Accepted slots require **zero** target decode steps; only rejected slots are repaired in parallel reusing `shared_target_kv`.
3. **Speculative Raw-Slice Pinning & Background KV-Prefix Prefetch:**
   - Slot 5 predicts the top-2 immediate user/tool requests and pins the exact 1–2 high-entropy raw transcript turns (CLI invocations, config tables) verbatim.
   - Before the next turn arrives, `SpecCompact+` pre-warms `DynamicCache` branches for the compacted state prefix and top-2 speculated queries, serving the real next turn via Longest-Common-Prefix (`LCP`) KV slicing.

---

## 3. Reproduction Commands

```bash
cd experiments/speculative-compaction

# 1. Fast deterministic unit tests + Qwen2 FP32 KV-parity checks (< 2s locally)
pytest tests/test_spec_compact.py -v

# 2. Live CUDA GPU benchmark with OpenResearch ::orx:: telemetry
ORX_RUN=1 python3 spec_compact.py \
  --device cuda \
  --target-model Qwen/Qwen2.5-7B-Instruct \
  --draft-model Qwen/Qwen2.5-1.5B-Instruct \
  --orx \
  --json-out results/cuda_spec_compact.json
```
