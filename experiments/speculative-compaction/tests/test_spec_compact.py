"""Unit tests for Slot-Parallel Speculative Compaction & KV-Prefix Prefetch (SpecCompact+)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

EXP_DIR = Path(__file__).resolve().parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from spec_compact import (  # noqa: E402
    NextTurnCase,
    QAProbe,
    batched_decode_from_shared_kv,
    build_benchmark_scenarios,
    check_slot_grounding_and_structure,
    kv_cache_seq_len,
    longest_common_prefix_len,
    main,
    parallel_target_verify_Forward,
    parse_speculated_slot,
    prefill_shared_prefix,
    render_compacted_context_body,
    run_kv_and_verifier_oracle_gates,
    score_next_turn_response,
    score_qa_probe,
    select_pinned_raw_turns,
    slice_kv_cache,
)


@pytest.fixture(scope="module")
def tiny_qwen_model() -> Qwen2ForCausalLM:
    torch.manual_seed(7)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    return Qwen2ForCausalLM(cfg).eval()


def test_parse_speculated_slot_variants() -> None:
    # Pre-seeded leading '{' completion (standard Slot-5 output)
    raw_no_brace = '"next_queries": ["Write the exact launch command", "Can we disable graphs?"], "pinned_turn_ids": [10, 3, 10, 99]}'
    parsed = parse_speculated_slot(raw_no_brace, num_turns=14, allow_fallback=False)
    assert parsed is not None
    queries, turns = parsed
    assert len(queries) == 2
    assert turns == [3, 10]  # deduplicated, in-range [1..14], sorted chronologically

    # Fenced markdown JSON
    fenced = '```json\n{"next_queries": ["Run wal-recover on replica-02"], "pinned_turn_ids": [10]}\n```'
    parsed_fenced = parse_speculated_slot(fenced, num_turns=14, allow_fallback=False)
    assert parsed_fenced == (["Run wal-recover on replica-02"], [10])

    # Malformed JSON must return None under strict verification (`allow_fallback=False`)
    assert parse_speculated_slot("{broken_json:", num_turns=14, allow_fallback=False) is None

    # Fallback mode recovers usable queries & turn IDs without crashing
    recovered = parse_speculated_slot(
        '{"next_queries": ["Write the exact BUCKET_CONFIGS table for B=64"], "pinned_turn_ids": [10',
        num_turns=14,
        allow_fallback=True,
    )
    assert recovered is not None
    assert "BUCKET_CONFIGS" in recovered[0][0]
    assert 10 in recovered[1]


def test_slot_grounding_and_numeric_hallucination_guard() -> None:
    transcript = (
        "[Turn 1 | user]\nKeep p99_ttft_ms <= 85.0 and bf16_max_abs_err <= 4e-3 on port 9042.\n\n"
        "[Turn 2 | assistant]\nVerified 214.5 GB/s with BLOCK_V=64."
    )
    # Equivalent numeric representations (`85` for `85.0`, `0.004` for `4e-3`) must pass
    s_ok, g_ok, reason = check_slot_grounding_and_structure(
        "constraints",
        "- Enforce p99 TTFT <= 85 ms and BF16 error <= 0.004 on port 9042.",
        transcript,
        num_turns=4,
    )
    assert s_ok is True
    assert g_ok is True
    assert reason == ""

    # Hallucinated multi-digit number (`9099` instead of `9042`) must fail grounding
    s_ok2, g_ok2, reason2 = check_slot_grounding_and_structure(
        "constraints",
        "- Enforce p99 TTFT <= 85.0 ms on port 9099.",
        transcript,
        num_turns=4,
    )
    assert s_ok2 is True
    assert g_ok2 is False
    assert "9099" in reason2

    # Empty / too-short slot must fail structure
    s_ok3, g_ok3, reason3 = check_slot_grounding_and_structure(
        "goals", "ok", transcript, num_turns=4
    )
    assert s_ok3 is False
    assert g_ok3 is False
    assert reason3 == "empty_or_too_short"


def test_raw_slice_preservation_and_compacted_rendering() -> None:
    scenarios = build_benchmark_scenarios()
    s1, s2, s3 = scenarios[0], scenarios[1], scenarios[2]
    # Request-Turn Indexing Bias regression check: when drafter cites user Turn 9 & 11,
    # Turn 9 must resolve to assistant Turn 10 (`kvserve-worker` CLI block)!
    pinned = select_pinned_raw_turns(s1.turns, speculated_turn_ids=[9, 11], max_pinned_turns=2)
    pinned_ids = [t["turn_id"] for t in pinned]
    assert len(pinned) == 2
    assert pinned_ids == sorted(pinned_ids)
    assert 10 in pinned_ids

    # Scenario 2 (`[11, 12]`) and Scenario 3 (`[9, 11]`) must also preserve Turn 10 code blocks
    assert 10 in [t["turn_id"] for t in select_pinned_raw_turns(s2.turns, [11, 12], max_pinned_turns=2)]
    assert 10 in [t["turn_id"] for t in select_pinned_raw_turns(s3.turns, [9, 11], max_pinned_turns=2)]

    slots = {
        "goals": "- Sustain >= 1850 tok/s and p99 <= 85.0 ms.",
        "constraints": "- Never set DISABLE_CUDA_GRAPHS=1.",
        "completed_work": "- Selected int8_g32 at 1942 tok/s.",
        "open_decisions": "- Compare watermark 88% vs 92%.",
    }
    body = render_compacted_context_body("spec_compact_plus", slots=slots, pinned_turns=pinned)
    assert "<compacted_slots>" in body
    assert "<pinned_verbatim_slices>" in body
    assert "--page-bytes 16384" in body
    assert "--port 9042" in body


def test_batched_shared_kv_and_prefetch_exact_fp32_parity(
    tiny_qwen_model: Qwen2ForCausalLM,
) -> None:
    device = torch.device("cpu")
    oracle = run_kv_and_verifier_oracle_gates(
        tiny_qwen_model,
        pad_token_id=0,
        eos_token_ids={1, 2},
        device=device,
        orx_enabled=False,
    )
    assert oracle["all_passed"] is True
    assert len(oracle["gates"]) == 4
    assert all(g["status"] == "pass" for g in oracle["gates"])

    # Direct FP32 max_abs_err check on cropped KV-prefix prefetch
    prefix = [11, 22, 33, 44, 55, 66, 77, 88]
    cached_seq = prefix + [91, 92, 93, 105, 106]
    actual_seq = prefix + [91, 92, 93, 120, 121, 122]
    lcp = longest_common_prefix_len(cached_seq, actual_seq)
    assert lcp == 11

    kv_full, _ = prefill_shared_prefix(tiny_qwen_model, cached_seq, device)
    assert kv_cache_seq_len(kv_full) == len(cached_seq)
    kv_cropped = slice_kv_cache(kv_full, lcp)
    assert kv_cache_seq_len(kv_cropped) == lcp

    with torch.inference_mode():
        warm = tiny_qwen_model(
            input_ids=torch.tensor([actual_seq[lcp:]], dtype=torch.long),
            attention_mask=torch.ones((1, len(actual_seq)), dtype=torch.long),
            position_ids=torch.arange(lcp, len(actual_seq), dtype=torch.long).unsqueeze(0),
            past_key_values=kv_cropped,
            use_cache=True,
        )
        cold = tiny_qwen_model(
            input_ids=torch.tensor([actual_seq], dtype=torch.long),
            use_cache=True,
        )
    max_diff = float((warm.logits[0, -1] - cold.logits[0, -1]).abs().max().item())
    assert max_diff <= 1e-5

    # Verify parallel_target_verify_Forward matches batch=1 to <= 1e-5 in FP32
    shared_kv, _ = prefill_shared_prefix(tiny_qwen_model, prefix, device)
    sufs = [[15, 16], [25, 26, 27, 28]]
    drafts = [[31, 32, 33], [41, 42]]
    probes = [[51, 52], [51, 52]]
    par = parallel_target_verify_Forward(
        tiny_qwen_model, shared_kv, len(prefix), sufs, drafts, probes, [60], [61], 0, device
    )
    for idx in range(2):
        single = parallel_target_verify_Forward(
            tiny_qwen_model,
            shared_kv,
            len(prefix),
            [sufs[idx]],
            [drafts[idx]],
            [probes[idx]],
            [60],
            [61],
            0,
            device,
        )[0]
        assert abs(par[idx]["mean_nll"] - single["mean_nll"]) <= 1e-5
        assert abs(par[idx]["audit_margin"] - single["audit_margin"]) <= 1e-5


def test_qa_and_next_turn_scoring() -> None:
    probe = QAProbe("p1", "SLA?", ["85"], must_not_contain=["142.6"])
    assert score_qa_probe("The hard p99 TTFT SLA ceiling is 85.0 ms.", probe) is True
    assert score_qa_probe("The SLA ceiling is 142.6 ms (previously 85).", probe) is False

    nt = NextTurnCase(
        "nt1",
        "Can we set DISABLE_CUDA_GRAPHS=1?",
        must_contain_all=[["no", "never"], ["disable_cuda_graphs"], ["28.4"]],
    )
    assert (
        score_next_turn_response(
            "No — setting DISABLE_CUDA_GRAPHS=1 is forbidden because it regresses decode by 28.4%.",
            nt,
        )
        is True
    )
    assert score_next_turn_response("Yes, you can set DISABLE_CUDA_GRAPHS=1.", nt) is False


def test_mock_cli_end_to_end_and_orx_telemetry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_json = tmp_path / "mock_summary.json"
    rc = main(["--mock", "--orx", "--json-out", str(out_json)])
    assert rc == 0
    assert out_json.exists()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["mode"] == "mock"
    assert payload["oracle"]["all_passed"] is True
    assert len(payload["scenarios"]) == 3
    assert payload["metrics"]["spec_compact_plus_retention_pct"] == 100.0

    stdout = capsys.readouterr().out
    orx_lines = [
        json.loads(line.split("::orx:: ", 1)[1])
        for line in stdout.splitlines()
        if line.startswith("::orx:: ")
    ]
    assert any("plan" in item for item in orx_lines)
    assert any("m" in item for item in orx_lines)
