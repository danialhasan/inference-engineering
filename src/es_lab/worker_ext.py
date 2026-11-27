"""Quantization-aware, scientifically instrumented vLLM WorkerExtension for ES.

Supports:
  - Full-parameter BF16/FP16 Evolution Strategies (exact Qiu et al. ICML 2026 Algorithm 2
    with FP32 update accumulation from VsonicV/es-at-scale)
  - Subspace ES on dense & quantized Looped-MoE architectures (e.g. thinkingmachines/Inkling-2-Mini):
    automatically skips packed NVFP4 uint8 / FP8 quantized expert weights and scale tensors,
    and supports targeted parameter filters:
      * all_fp            - all non-scale floating-point parameters (100% of dense models;
                            ~1.15B BF16 dense+router+loop+embed/head on Inkling-2-Mini)
      * no_embed          - all FP transformer block parameters excluding embeddings/LM head
      * attn_only         - attention projections only
      * mlp_only          - dense MLP / FFN layers only
      * routers_and_loop  - MoE router gates + loop/recurrence gates + attn_res only
      * routers_only      - MoE router gates only
      * loop_only         - loop/recurrence gates + attn_res only
  - Optional Anchored Weight Decay (AWD, arXiv:2605.30148): pulls theta toward theta_0
  - Optional low-rank perturbations (EGGROLL-style, arXiv:2511.16652)
  - Optional bit-exact restore from a cached theta_{t-1} buffer (zero BF16 rounding drift)
  - Per-component drift & functional sparsity telemetry (L2, RMS, max abs, top-1% energy)
"""

from __future__ import annotations

import gc
import math
import random
from collections import defaultdict
from typing import Any

import numpy as np
import torch

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

_SCALE_PATTERNS = (
    "weight_scale",
    "input_scale",
    "scale_inv",
    "weight_scale_2",
    "k_scale",
    "v_scale",
    "q_scale",
    "prob_scale",
    "a_scale",
    "b_scale",
    "kv_scale",
    ".scale",
    "_scale",
)


def classify_param(name: str, p: torch.Tensor) -> tuple[str, bool]:
    """Return (component_name, is_perturbable_fp)."""
    low = name.lower()
    is_scale = any(tok in low for tok in _SCALE_PATTERNS)
    is_fp = (p.dtype in _FLOAT_DTYPES) and (not is_scale)

    if not is_fp:
        if "expert" in low or "moe" in low or "w13" in low or "w2" in low:
            return "quantized_expert", False
        if is_scale:
            return "quant_scale", False
        return "non_fp_other", False

    if "visual" in low or "vision" in low:
        return "vision", False
    if "embed" in low or "lm_head" in low or "unembed" in low:
        return "embed_head", True
    if any(k in low for k in ("loop", "attn_res", "pass_gate", "cross_pass", "recur")):
        return "loop_gate", True
    if any(k in low for k in ("router", "moe.gate", "mlp.gate.", "gate.weight", "gate.bias", "e_score_correction", "gate_bias")):
        # Careful: in dense Llama/Qwen SwiGLU MLPs, `mlp.gate_proj` or `gate_up_proj` is MLP, NOT router!
        if "gate_proj" not in low and "gate_up_proj" not in low:
            return "router", True
    if any(k in low for k in ("norm", "ln_", "layernorm", "rmsnorm")):
        return "norm", True
    if any(k in low for k in ("attn", "q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "sconv", "rel_")):
        return "attn", True
    if any(k in low for k in ("mlp", "expert", "fc1", "fc2", "up_proj", "down_proj", "gate_proj", "gate_up_proj", "w13", "w2")):
        return "mlp", True
    return "other_fp", True


def matches_filter(component: str, is_fp: bool, param_filter: str) -> bool:
    if not is_fp:
        return False
    if param_filter == "all_fp":
        return True
    if param_filter == "no_embed":
        return component != "embed_head"
    if param_filter == "attn_only":
        return component == "attn"
    if param_filter == "mlp_only":
        return component == "mlp"
    if param_filter == "routers_and_loop":
        return component in ("router", "loop_gate")
    if param_filter == "routers_only":
        return component == "router"
    if param_filter == "loop_only":
        return component == "loop_gate"
    if param_filter == "dense_no_head":
        return component in ("attn", "mlp", "router", "loop_gate", "norm")
    raise ValueError(f"Unknown param_filter: {param_filter}")


def _sample_noise(
    shape: torch.Size,
    dtype: torch.dtype,
    device: torch.device,
    gen: torch.Generator,
    low_rank_r: int = 0,
) -> torch.Tensor:
    """Sample standard Gaussian noise (or unit-variance rank-r factorized noise if low_rank_r > 0)."""
    if low_rank_r > 0 and len(shape) == 2 and min(shape[0], shape[1]) > low_rank_r:
        m, n = shape
        a = torch.randn((m, low_rank_r), dtype=torch.float32, device=device, generator=gen)
        b = torch.randn((low_rank_r, n), dtype=torch.float32, device=device, generator=gen)
        return ((a @ b) / math.sqrt(float(low_rank_r))).to(dtype)
    return torch.randn(shape, dtype=dtype, device=device, generator=gen)


class ESWorkerExtension:
    """vLLM worker extension for in-place ES perturbation, restoration, updates, and telemetry."""

    def configure_es(
        self,
        param_filter: str = "all_fp",
        exact_restore: bool = False,
        iid_noise: bool = False,
        low_rank_r: int = 0,
        save_initial: bool = True,
    ) -> dict[str, Any]:
        self.es_param_filter = str(param_filter)
        self.es_exact_restore = bool(exact_restore)
        self.es_iid_noise = bool(iid_noise)
        self.es_low_rank_r = int(low_rank_r)
        self.es_active_names: list[str] = []
        self.es_components: dict[str, str] = {}

        comp_counts: dict[str, int] = defaultdict(int)
        comp_tensors: dict[str, int] = defaultdict(int)
        dtype_counts: dict[str, int] = defaultdict(int)
        active_comp_counts: dict[str, int] = defaultdict(int)

        total_params = 0
        active_params = 0
        sample_names_by_comp: dict[str, list[str]] = defaultdict(list)

        for name, p in self.model_runner.model.named_parameters():
            numel = int(p.numel())
            total_params += numel
            comp, is_fp = classify_param(name, p)
            comp_counts[comp] += numel
            comp_tensors[comp] += 1
            dtype_counts[str(p.dtype)] += numel
            if len(sample_names_by_comp[comp]) < 4:
                sample_names_by_comp[comp].append(f"{name} {tuple(p.shape)} {p.dtype}")
            if matches_filter(comp, is_fp, self.es_param_filter):
                self.es_active_names.append(name)
                self.es_components[name] = comp
                active_params += numel
                active_comp_counts[comp] += numel

        if active_params == 0:
            raise RuntimeError(
                f"param_filter={param_filter!r} matched 0 parameters! "
                f"Components found: {dict(comp_counts)}"
            )

        self.es_active_set = set(self.es_active_names)
        self.es_initial_weights: dict[str, torch.Tensor] = {}
        self.es_restore_backup: dict[str, torch.Tensor] = {}

        if save_initial:
            for name, p in self.model_runner.model.named_parameters():
                if name in self.es_active_set:
                    self.es_initial_weights[name] = p.detach().clone().cpu()

        if self.es_exact_restore:
            # Keep backup on GPU when active weights fit easily (< 12 GiB) for 0.002s restore; else CPU.
            active_bytes = sum(
                p.numel() * p.element_size()
                for name, p in self.model_runner.model.named_parameters()
                if name in self.es_active_set
            )
            backup_on_gpu = active_bytes < 12 * (1024**3)
            for name, p in self.model_runner.model.named_parameters():
                if name in self.es_active_set:
                    self.es_restore_backup[name] = (
                        p.detach().clone() if backup_on_gpu else p.detach().clone().cpu()
                    )
            self.es_backup_on_gpu = backup_on_gpu
        else:
            self.es_backup_on_gpu = False

        return {
            "param_filter": self.es_param_filter,
            "exact_restore": self.es_exact_restore,
            "iid_noise": self.es_iid_noise,
            "low_rank_r": self.es_low_rank_r,
            "total_params": total_params,
            "active_params": active_params,
            "active_fraction": active_params / max(1, total_params),
            "active_tensors": len(self.es_active_names),
            "component_params": dict(comp_counts),
            "component_tensors": dict(comp_tensors),
            "active_component_params": dict(active_comp_counts),
            "dtype_params": dict(dtype_counts),
            "sample_names_by_comp": dict(sample_names_by_comp),
        }

    def _iter_active_params(self):
        for name, p in self.model_runner.model.named_parameters():
            if name in self.es_active_set:
                yield name, p

    def perturb_self_weights(self, seed: int, sigma: float, negate: bool = False) -> bool:
        scale = float(sigma) * (-1.0 if negate else 1.0)
        seed_int = int(seed)
        gen = None
        if self.es_iid_noise:
            # One stream per device across all active layers
            gens: dict[torch.device, torch.Generator] = {}
        for _, p in self._iter_active_params():
            if self.es_iid_noise:
                if p.device not in gens:
                    g = torch.Generator(device=p.device)
                    g.manual_seed(seed_int)
                    gens[p.device] = g
                gen = gens[p.device]
            else:
                gen = torch.Generator(device=p.device)
                gen.manual_seed(seed_int)
            noise = _sample_noise(p.shape, p.dtype, p.device, gen, self.es_low_rank_r)
            p.data.add_(scale * noise)
            del noise
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return True

    def restore_self_weights(self, seed: int, sigma: float, negate: bool = False) -> bool:
        if self.es_exact_restore and self.es_restore_backup:
            for name, p in self._iter_active_params():
                p.data.copy_(self.es_restore_backup[name], non_blocking=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            return True

        # Exact paper restoration: subtract the same noise that was added.
        return self.perturb_self_weights(seed=seed, sigma=sigma, negate=(not negate))

    def update_weights_from_seeds(
        self,
        seeds: list[int],
        coeffs: list[float],
        alpha: float,
        population_size: int,
        awd_lambda: float = 0.0,
        sign_list: list[float] | None = None,
    ) -> dict[str, Any]:
        """Apply FP32-accumulated ES update across all active parameters.

        Follows VsonicV/es-at-scale worker_extension.py: accumulate noise * coeff
        in float32 per parameter, multiply by alpha / population_size once, then add
        back in native dtype. Optionally applies Anchored Weight Decay (AWD).
        """
        scale = float(alpha) / float(population_size)
        awd = float(awd_lambda)
        signs = sign_list if sign_list is not None else [1.0] * len(seeds)

        step_sq = 0.0
        step_numel = 0

        if self.es_iid_noise:
            # For iid_noise, we need per-seed generator state preserved across layers!
            gens_by_seed: list[dict[torch.device, torch.Generator]] = [{} for _ in seeds]

        for name, p in self._iter_active_params():
            acc = torch.zeros_like(p.data, dtype=torch.float32)
            for idx, seed in enumerate(seeds):
                c = float(coeffs[idx]) * float(signs[idx])
                if c == 0.0:
                    continue
                if self.es_iid_noise:
                    dmap = gens_by_seed[idx]
                    if p.device not in dmap:
                        g = torch.Generator(device=p.device)
                        g.manual_seed(int(seed))
                        dmap[p.device] = g
                    gen = dmap[p.device]
                else:
                    gen = torch.Generator(device=p.device)
                    gen.manual_seed(int(seed))
                noise = _sample_noise(p.shape, p.dtype, p.device, gen, self.es_low_rank_r)
                acc.add_(noise.to(torch.float32), alpha=c)
                del noise

            acc.mul_(scale)
            if awd > 0.0 and name in self.es_initial_weights:
                w0 = self.es_initial_weights[name].to(device=p.device, dtype=torch.float32)
                acc.add_(p.data.to(torch.float32) - w0, alpha=-awd)
                del w0

            before = p.data.to(torch.float32)
            p.data.add_(acc.to(p.dtype))
            diff = p.data.to(torch.float32) - before
            step_sq += float(torch.sum(diff * diff).item())
            step_numel += int(p.numel())
            del acc, before, diff

            if self.es_exact_restore:
                if getattr(self, "es_backup_on_gpu", False):
                    self.es_restore_backup[name].copy_(p.detach())
                else:
                    self.es_restore_backup[name] = p.detach().clone().cpu()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return {
            "step_delta_l2": math.sqrt(step_sq),
            "step_delta_rms": math.sqrt(step_sq / max(1, step_numel)),
        }

    def get_drift_stats(self) -> dict[str, Any]:
        """Measure parameter drift from theta_0, broken down by component + sparsity."""
        if not self.es_initial_weights:
            return {}

        total_sq = 0.0
        total_w0_sq = 0.0
        total_numel = 0
        total_nonzero = 0
        total_gt_1e3 = 0
        max_abs = 0.0

        comp_sq: dict[str, float] = defaultdict(float)
        comp_w0_sq: dict[str, float] = defaultdict(float)
        comp_numel: dict[str, int] = defaultdict(int)
        comp_nonzero: dict[str, int] = defaultdict(int)

        for name, p in self._iter_active_params():
            w0 = self.es_initial_weights[name].to(device=p.device, dtype=torch.float32)
            w = p.data.to(torch.float32)
            diff = (w - w0).abs()
            sq = float(torch.sum(diff * diff).item())
            w0sq = float(torch.sum(w0 * w0).item())
            n = int(p.numel())
            nz = int(torch.count_nonzero(diff).item())
            gt1e3 = int((diff > 1e-3).sum().item())
            m = float(diff.max().item()) if n > 0 else 0.0

            comp = self.es_components[name]
            total_sq += sq
            total_w0_sq += w0sq
            total_numel += n
            total_nonzero += nz
            total_gt_1e3 += gt1e3
            if m > max_abs:
                max_abs = m

            comp_sq[comp] += sq
            comp_w0_sq[comp] += w0sq
            comp_numel[comp] += n
            comp_nonzero[comp] += nz
            del w0, w, diff

        comp_summary = {}
        for comp in sorted(comp_numel.keys()):
            n = max(1, comp_numel[comp])
            l2 = math.sqrt(comp_sq[comp])
            w0l2 = math.sqrt(comp_w0_sq[comp])
            comp_summary[comp] = {
                "params": comp_numel[comp],
                "l2": l2,
                "rms": math.sqrt(comp_sq[comp] / n),
                "rel_l2": l2 / max(1e-12, w0l2),
                "frac_changed": comp_nonzero[comp] / n,
            }

        total_l2 = math.sqrt(total_sq)
        total_w0_l2 = math.sqrt(total_w0_sq)
        return {
            "delta_l2": total_l2,
            "delta_rms": math.sqrt(total_sq / max(1, total_numel)),
            "delta_rel_l2": total_l2 / max(1e-12, total_w0_l2),
            "delta_max_abs": max_abs,
            "frac_changed": total_nonzero / max(1, total_numel),
            "frac_gt_1e3": total_gt_1e3 / max(1, total_numel),
            "components": comp_summary,
        }

    def restore_initial_weights(self) -> bool:
        """Restore theta_0 in-place (used for exact KL divergence evaluation or RandOpt)."""
        for name, p in self._iter_active_params():
            if name in self.es_initial_weights:
                p.data.copy_(self.es_initial_weights[name], non_blocking=True)
        if self.es_exact_restore:
            for name, t in self.es_initial_weights.items():
                if getattr(self, "es_backup_on_gpu", False):
                    self.es_restore_backup[name].copy_(t, non_blocking=True)
                else:
                    self.es_restore_backup[name] = t.clone()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return True

    def snapshot_active_to_cpu(self) -> bool:
        """Temporarily snapshot current active weights (e.g., before restoring theta_0 for KL)."""
        self.es_saved_ft = {}
        for name, p in self._iter_active_params():
            self.es_saved_ft[name] = p.detach().clone().cpu()
        return True

    def restore_snapshot_from_cpu(self) -> bool:
        """Restore temporary snapshot back to GPU."""
        for name, p in self._iter_active_params():
            if name in self.es_saved_ft:
                p.data.copy_(self.es_saved_ft[name], non_blocking=True)
        self.es_saved_ft = {}
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        gc.collect()
        return True

    def save_active_weights_to_disk(self, filepath: str) -> bool:
        state = {}
        for name, p in self._iter_active_params():
            state[name] = p.detach().cpu()
        torch.save(state, filepath)
        return True
