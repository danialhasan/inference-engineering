"""Unit and end-to-end verification tests for Qwen3.5 3:1 Hybrid Model Carving."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from model_carving import (  # noqa: E402
    HybridModelCarver,
    MiniQwen35HybridForCausalLM,
    build_smoke_corpora,
    run_carved_cached_decode,
    verify_physical_carving_parity,
)
from plot_carving import render_carving_pareto_svg, render_layer_survival_svg  # noqa: E402


class TestHybridModelCarving(unittest.TestCase):
    def setUp(self) -> None:
        self.model = MiniQwen35HybridForCausalLM(
            vocab_size=96,
            d_model=48,
            d_mlp=128,
            num_layers=8,
            num_heads=4,
            seed=7,
        )
        self.carver = HybridModelCarver(self.model)
        self.sample_ids = torch.randint(4, 96, (2, 24), generator=torch.Generator().manual_seed(11))

    def test_gate_wrapping_freezes_base_and_tracks_exact_3to1_sublayers(self) -> None:
        gate_params = self.carver.wrap_sublayers(init_gate=1.0)
        self.assertEqual(len(gate_params), 16)  # 8 layers * 2 sublayers

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.assertEqual(len(trainable), 16)
        self.assertTrue(all(p.numel() == 1 for p in trainable))

        breakdown = self.carver.compute_survival_breakdown([True] * 16)
        bc = breakdown["by_category"]
        self.assertEqual(bc["DeltaNet_attn"]["total"], 6)
        self.assertEqual(bc["Full_attn"]["total"], 2)
        self.assertEqual(bc["DeltaNet_MLP"]["total"], 6)
        self.assertEqual(bc["Full_MLP"]["total"], 2)

    def test_exact_equivalence_when_all_gates_equal_one(self) -> None:
        with torch.no_grad():
            dense_logits = self.model(input_ids=self.sample_ids, use_cache=False).logits.clone()
            self.carver.wrap_sublayers(init_gate=1.0)
            gated_logits = self.model(input_ids=self.sample_ids, use_cache=False).logits.clone()
            max_diff = float((dense_logits - gated_logits).abs().max().item())
        self.assertEqual(max_diff, 0.0)

    def test_zero_gate_exact_bypass_across_all_sublayer_combinations_and_l3_cache(self) -> None:
        """Test all 3 carved decoder-layer shapes:
          - L0: keep_attn=False, keep_mlp=True  (DeltaNet_attn carved)
          - L1: keep_attn=True,  keep_mlp=False (DeltaNet_MLP carved; tests AST cache_params!)
          - L3: keep_attn=False, keep_mlp=True  (First Full-Attention L3 carved; tests cache patching!)
          - L5: keep_attn=False, keep_mlp=False (Whole layer carved -> Empty bypass)
          - L7: keep_attn=True,  keep_mlp=False (Full_MLP carved)
        """
        keep_mask = [True] * 16
        keep_mask[2 * 0] = False      # L0 DeltaNet_attn carved
        keep_mask[2 * 1 + 1] = False  # L1 DeltaNet_MLP carved
        keep_mask[2 * 3] = False      # L3 Full_attn carved (first transformer_layer!)
        keep_mask[2 * 5] = False      # L5 both carved
        keep_mask[2 * 5 + 1] = False
        keep_mask[2 * 7 + 1] = False  # L7 Full_MLP carved

        parity = verify_physical_carving_parity(
            carver=self.carver,
            keep_mask=keep_mask,
            probe_ids=self.sample_ids,
            decode_check_tokens=6,
        )
        self.assertTrue(parity["passed"])
        self.assertLessEqual(parity["prefill_max_abs_logit_err"], 1e-6)
        self.assertEqual(parity["cached_vs_uncached_token_match"], 1.0)

        # Verify restore_dense brings back exact dense logits
        self.carver.restore_dense()
        self.carver.wrap_sublayers(init_gate=1.0)
        with torch.no_grad():
            restored = self.model(input_ids=self.sample_ids, use_cache=False).logits
        self.carver.unwrap_sublayers()
        with torch.no_grad():
            expected = self.model(input_ids=self.sample_ids, use_cache=False).logits
        self.assertEqual(float((restored - expected).abs().max().item()), 0.0)

    def test_permanent_carving_physically_reduces_parameter_count(self) -> None:
        keep_mask = [True] * 16
        keep_mask[2 * 2 + 1] = False  # carve L2 MLP
        keep_mask[2 * 6] = False      # carve L6 DeltaNet_attn

        with torch.no_grad():
            self.carver.set_gate_vector([1.0 if k else 0.0 for k in keep_mask], binary_mode=True)
            ref_logits = self.model(input_ids=self.sample_ids, use_cache=False).logits.clone()

        stats = self.carver.permanently_carve_model_(keep_mask)
        self.assertGreater(stats["params_removed"], 0)
        self.assertLess(stats["params_after"], stats["params_before"])

        with torch.no_grad():
            perm_logits = self.model(input_ids=self.sample_ids, use_cache=False).logits
            max_err = float((ref_logits - perm_logits).abs().max().item())
        self.assertLessEqual(max_err, 1e-6)

        # Cached decode still runs cleanly after permanent submodule removal
        gen, _ = run_carved_cached_decode(
            self.model,
            self.sample_ids[:1, :12],
            max_new_tokens=5,
            keep_attn_by_layer=[bool(keep_mask[2 * i]) for i in range(8)],
        )
        self.assertEqual(tuple(gen.shape), (1, 5))

    def test_survival_rate_breakdown_and_gate_training(self) -> None:
        corpora = build_smoke_corpora(self.model, seq_len=32, cal_batches=4, eval_batches=2, batch_size=2)
        res = self.carver.train_carving_gates(
            calibration_batches=corpora["coding"]["cal"],
            target_prune=0.25,  # 4 of 16 sublayers
            steps=12,
            seed=19,
        )
        self.assertEqual(res["target_carve_count"], 4)
        self.assertEqual(sum(1 for k in res["keep_mask"] if not k), 4)
        self.assertEqual(len(res["carving_order"]), 4)

        bd = self.carver.compute_survival_breakdown(res["keep_mask"])
        self.assertAlmostEqual(bd["actual_prune_fraction"], 0.25, places=4)
        self.assertAlmostEqual(bd["overall_survival_rate"], 0.75, places=4)

    def test_cli_smoke_test_orx_and_svg_plots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_json = tmp_path / "smoke.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(EXP_DIR / "model_carving.py"),
                    "--smoke-test",
                    "--steps",
                    "10",
                    "--orx",
                    "--out",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            orx_lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("::orx:: ")]
            self.assertGreaterEqual(len(orx_lines), 6)
            receipt = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(len(receipt["carving_runs"]), 6)

            svg1 = render_layer_survival_svg(receipt)
            svg2 = render_carving_pareto_svg(receipt)
            self.assertIn("<svg", svg1)
            self.assertIn("<svg", svg2)


if __name__ == "__main__":
    unittest.main()
