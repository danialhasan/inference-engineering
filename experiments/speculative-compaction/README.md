# SpecCompact+: Slot-Parallel Speculative Compaction & Speculative KV-Prefix Prefetch

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/danialhasan/inference-engineering/blob/main/experiments/speculative-compaction/notebooks/spec_compact_colab.ipynb)

Public inference-systems research falsifying the assumption that monolithic conversation summarization is lossless or latency-inevitable in long-horizon coding and research agents — verified live on an **NVIDIA L4 GPU (`sm_89`, 22.0 GB VRAM, `bfloat16`)** with open-weight `Qwen/Qwen2.5-7B-Instruct` and `Qwen/Qwen2.5-1.5B-Instruct`.

![SpecCompact+ Live NVIDIA L4 Summary](results/spec_compact_summary.svg)

---

## 1. The Bottleneck & Falsified Claim

When a multi-turn coding or systems agent hits its context threshold, standard harnesses perform **Monolithic Compaction**:
1. **Sequential Large-Model Decode Stall:** The large target model (`7B+`) sequentially generates a ~250–350 token free-form summary at `batch=1` memory-bandwidth-bound decode speeds (`~15.0 seconds` on an L4 GPU).
2. **Salience Collapse ("Lost Parameters"):** Compressing 14+ turns of tool logs, config blocks, and superseded hypotheses into narrative prose systematically drops low-level verbatim literals (`--page-bytes 16384`, `--port 9042`, `--from-index 48290`, `--max-batch 256`, `48-byte` register spill), causing the model to **hallucinate plausible defaults** (`--page-bytes 131072 --port 8000`) on the very next turn.
3. **Cold Post-Compaction Prefill:** When the next user or tool turn arrives, the compacted context must be prefilled cold before emitting the first response token, inflating **Time to First Token (TTFT)**.

---

## 2. How `SpecCompact+` Works

`SpecCompact+` replaces monolithic sequential summarization with three coupled mechanisms:

1. **Shared-Prefix `B=5` Slot-Parallel Drafting:**
   Agent state is factored into **5 orthogonal semantic slots**:
   - `goals` — active objective, deliverable, and quantitative targets
   - `constraints` — exact Service-Level Agreement (SLA) ceilings, forbidden flags, mandatory invariants, and discarded options
   - `completed_work` — verified root causes, fixes, and measured benchmark numbers
   - `open_decisions` — unresolved parameter trade-offs and next verification step
   - `speculated_next_prompts` — JSON prediction of the top-2 immediate user/tool queries plus raw transcript Turn IDs needed verbatim next

   A fast small drafter (`Qwen/Qwen2.5-1.5B-Instruct`) prefills the shared transcript Key-Value (KV) cache **once** (`batch=1`), expands the `DynamicCache` across `batch=5` with left-padded suffix masking and exact Rotary Position Embedding (`RoPE`) `position_ids`, and generates all 5 slots **in parallel**.

2. **One-Shot Non-Autoregressive Target Verification & Selective Repair:**
   The target model (`Qwen/Qwen2.5-7B-Instruct`) prefills the shared transcript prefix **once** (`batch=1`) and verifies all 5 `[slot_suffix + draft_tokens + audit_probe]` sequences in **a single `batch=5` forward pass** (`~635–760 ms` on L4), checking:
   - Exact $O(V)$ drafted-token rank/probability plausibility (`rank < 32` or `p >= 0.015`),
   - Transcript numeric-literal grounding (rejecting any hallucinated multi-digit or decimal number absent from `<session_transcript>`),
   - Target 1-token `PASS` vs `REPAIR` audit logit margin.

   Accepted slots (`93.3%` acceptance on L4) require **zero** target decode steps; only rejected slots are selectively regenerated in parallel reusing `shared_target_kv`.

3. **Turn-Pair-Resolved Raw-Slice Pinning & Speculative KV-Prefix Prefetch:**
   - **Empirical Finding — Request-Turn Indexing Bias (`exp0 -> exp2`):** On live L4 runs, the `1.5B` drafter consistently cited the *user prompt turn* (`Turn 9`: *"Show the exact staging launch command..."*) rather than the paired *assistant response turn* (`Turn 10`: the actual `kvserve-worker` CLI block). Resolving `user` turn `t -> t + 1` when `t + 1` carries higher verbatim artifact density (` ``` `, `--flags`, `{...}`) lifted factual retention from **`72.2%` to `100.0%` (`18/18`)**!
   - **Background KV-Prefix Prefetch:** During user/tool think time right after compaction (`~314 ms` build on L4), `SpecCompact+` pre-warms `DynamicCache` branches for the compacted state prefix and top-2 speculated prompt suffixes. When the actual turn arrives, `SpecCompact+` matches the Longest Common Prefix (LCP) token-for-token (`92.9%` mean token hit rate), slices the cached KV tensors, and runs `7B` forward **only on the 34–65 delta tokens**.

---

## 3. Live NVIDIA L4 CUDA Results (`Qwen2.5-7B-Instruct` + `Qwen2.5-1.5B-Instruct`, `bfloat16`)

Executed live on Google Colab (`NVIDIA L4`, `sm_89`, `22.0 GB` VRAM, PyTorch `2.14.1+cu130`, Transformers `5.22.1`; raw receipts in [`results/cuda_spec_compact.json`](results/cuda_spec_compact.json) and ablation log in [`results.tsv`](results.tsv)):

### System Oracle Gates (`4/4 PASSED` Before Timing)
- `batched_shared_kv_parity`: **`0` token mismatches** between `batch=5` shared-prefix decode and 5 independent `batch=1` greedy decodes on 28-layer `Qwen2.5-7B-Instruct`.
- `parallel_verify_logit_parity`: **`3.94e-02` max Negative Log-Likelihood (NLL) diff** (`<= 8e-02` 28-layer BF16 ULP gate; `<= 1e-5` in FP32).
- `kv_prefix_prefetch_parity`: **`top1_match = True`**, **`cosine_sim = 0.999683`** between cropped LCP KV-prefix prefill and cold full prefill.
- `hallucination_and_schema_guard`: Deterministically rejected injected ungrounded number `99999` and malformed Slot-5 JSON.

### Aggregate Benchmark Summary (3 Multi-Turn Incidents, 18 Factual Probes, 6 Next-Turn Tasks)

| Method | Mean Compaction Latency (ms) | Peak Scenario Speedup | Draft Slot Accept (%) | Factual Retention (`18` Probes) | Next-Turn Task Acc (`6` Cases) | Next-Turn TTFT (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Uncompacted Full Context *(ref)* | — | — | — | — | — | `351.06` *(cold)* |
| `monolithic` (`7B` sequential) | `15,024.8` | `1.00×` | — | `72.2%` *(13/18)* | `50.0%` *(3/6)* | `143.28` *(cold)* |
| `slot_spec_compact` (5-slot parallel) | `6,255.6` | **`4.21×`** *(`2.40×` mean)* | `93.3%` *(14/15)* | `72.2%` *(13/18)* | `33.3%` *(2/6)* | `234.63` *(cold)* |
| **`spec_compact_plus` (`SpecCompact+`)** | **`6,261.5`** | **`4.21×`** *(`2.40×` mean)* | **`93.3%`** *(14/15)* | **`100.0%` *(18/18, +27.8 pp)*** | **`83.3%` *(5/6, +33.3 pp)*** | **`77.57` *(warm: `3.02×` vs cold, `4.53×` vs full)*** |

### Per-Scenario Breakdown (`results/cuda_spec_compact.json`)

| Scenario (14 Turns Each) | `monolithic` Latency (ms) | `SpecCompact+` Latency (ms) (`draft` / `verify` / `repair`) | Speedup | Slot Accept | `monolithic` -> `SpecCompact+` Retention | Warm vs Cold TTFT (`hit %`, `top1_exact`) |
|---|---:|---:|---:|---:|---:|---:|
| `kv_paged_serving` | `14,144.5` | `10,206.2` (`3685` / `750` / `5771`) | `1.39×` | `80.0%` (4/5) | `66.7%` -> **`100.0%`** (6/6) | **`76.6 ms`** vs `238.5 ms` (**`3.11×`**, `94.4%` hit, `2/2` exact) |
| `triton_kernel_autotune` | `18,274.6` | **`4,338.8`** (`3584` / `755` / **`0`**) | **`4.21×`** | **`100.0%`** (5/5) | `83.3%` -> **`100.0%`** (6/6) | **`79.4 ms`** vs `257.8 ms` (**`3.25×`**, `92.3%` hit, `2/2` exact) |
| `raft_snapshot_storage` | `12,655.3` | **`4,239.4`** (`3605` / `634` / **`0`**) | **`2.99×`** | **`100.0%`** (5/5) | `66.7%` -> **`100.0%`** (6/6) | **`76.7 ms`** vs `207.6 ms` (**`2.71×`**, `92.1%` hit, `2/2` exact) |

### Autoresearch Iteration Trajectory (`results.tsv`)

| Run | Change Tested | Slot Accept | Mean / Peak Speedup | Factual Retention | Next-Turn Acc | Warm TTFT | Finding |
|---|---|---:|---:|---:|---:|---:|---|
| `exp0` | Naive Drafter `pinned_turn_ids` | `93.3%` | `2.39×` / `4.15×` | `72.2%` | `16.7%` | `76.73 ms` (`2.84×`) | `1.5B` drafter exhibited **Request-Turn Indexing Bias** (`[9, 11]` user prompts instead of `Turn 10` CLI payload) |
| `exp1` | Request->Response Turn-Pair Resolution + `<45w` slot cap | `60.0%` | `1.49×` / `1.70×` | `94.4%` | `100.0%` | `77.43 ms` (`3.04×`) | Turn-pair resolution fixed CLI retention (`+22.2 pp`), while `<45w` cap caused over-strict `7B` audit repairs |
| **`exp2`** | **Turn-Pair Resolution + Uncapped 96-tok Slot Prompts** | **`93.3%`** | **`2.40×` / `4.21×`** | **`100.0%`** | **`83.3%`** | **`77.57 ms` (`3.02×`)** | **Optimal Pareto: `18/18` needle retention + `93.3%` slot acceptance + `6/6` exact first-token KV-prefetch match** |

---

## 4. Quickstart & 3-Layer Verification Stack Close-Out

```bash
cd experiments/speculative-compaction

# 1. Pre-flight CI unit tests & synthetic Qwen2 FP32 KV-parity checks (< 5s locally)
pytest tests/test_spec_compact.py -v

# 2. Live CUDA GPU benchmark with OpenResearch ::orx:: telemetry
ORX_RUN=1 python3 spec_compact.py \
  --device cuda \
  --target-model Qwen/Qwen2.5-7B-Instruct \
  --draft-model Qwen/Qwen2.5-1.5B-Instruct \
  --orx \
  --json-out results/cuda_spec_compact.json

# 3. Regenerate SVG & PNG charts from JSON receipt
python3 plot_results.py
```

- **Layer 1 (Silicon Receipt & Visual Proof):** Live NVIDIA L4 telemetry and probe transcripts in [`results/cuda_spec_compact.json`](results/cuda_spec_compact.json), [`results/spec_compact_summary.svg`](results/spec_compact_summary.svg), and 1-click [`notebooks/spec_compact_colab.ipynb`](notebooks/spec_compact_colab.ipynb).
- **Layer 2 (Deterministic Oracle-Gated Benchmark):** `spec_compact.py` + `tests/test_spec_compact.py` enforce 4 pre-timing mathematical KV/verifier equivalence gates and 24 zero-subjectivity probe/trap evaluations.
- **Layer 3 (Procedural Reinforcement Learning Environment Readiness):** The `BenchmarkScenario` + `SlotVerificationMetrics` + reward tuple (`retention_pass - latency_penalty - repair_cost`) directly parameterizes a multi-turn compaction policy environment for training small `0.5B–1.5B` slot-drafting & turn-pinning policies without human labels.
