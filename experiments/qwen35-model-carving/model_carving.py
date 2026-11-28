#!/usr/bin/env python3
"""Model Carving on Qwen3.5 3:1 Gated DeltaNet / Full-Attention Hybrid Models.

Implements sublayer-gating topology pruning inspired by Zheng & Sharma (2026),
"Model Carving: Training Transformers That Optimize Their Own Topology"
(Harvard / NYU, arXiv:2611.27962), adapted to freeze base weights on pretrained
3:1 hybrid Gated DeltaNet + Full-Attention models (`Qwen/Qwen3.5-4B`:
24 Gated DeltaNet `linear_attn` layers + 8 `self_attn` layers at
L3, 7, 11, 15, 19, 23, 27, 31 + 32 SwiGLU `mlp` sublayers = 64 scalar gates).

Core research question:
  When sublayers are carved out of a 3:1 hybrid Gated DeltaNet / Full-Attention
  model on Coding vs. Prose calibration corpora across matched sparsity targets
  (10%, 20%, 30% of sublayers), which sublayer families get carved first —
  Gated DeltaNet attention, Full-Attention, or MLPs — and what is the true
  held-out perplexity vs. CUDA autoregressive decode speedup Pareto frontier
  once closed sublayers are physically excised?

Key features:
  1. Box-projected STE scalar gates g_u in [0, 1] initialized at exact 1.0
     (bit-exact dense equivalence at g = 1.0; only 64 float32 scalars = 256 B
     require gradients).
  2. Auto-calibrated concave logarithmic L1 gate pressure
     psi(g_u) = (ln(g_u + eps) - ln(eps)) / (ln(1 + eps) - ln(eps))
     with dual sparsity control, global-RMS-normalized momentum updates (avoiding
     Adam's per-coordinate gradient rank distortion), and progressive absorbing-
     state latching (`g_u -> 0` permanently).
  3. Zero-overhead physical sublayer surgery (`apply_physical_carving` and
     `permanently_carve_model_`) excising closed sublayers, their pre-norms, and
     residual adds, verified by strict prefill + cached-decode parity gates
     (`max_abs_logit_diff <= 1e-4` in bf16/fp16, `<= 1e-5` in fp32) BEFORE any
     throughput timing is recorded.
  4. Fast zero-download `--smoke-test` mode using a miniature 8-layer 3:1
     Gated DeltaNet + Full-Attention SwiGLU model with hybrid recurrent/KV cache,
     plus native OpenResearch `::orx::` JSON telemetry.
"""

from __future__ import annotations

import argparse
import ast
import gc
import inspect
import json
import math
import os
import platform
import random
import subprocess
import sys
import textwrap
import time
import types
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SUBLAYER_CATEGORIES: Tuple[str, ...] = (
    "DeltaNet_attn",
    "Full_attn",
    "DeltaNet_MLP",
    "Full_MLP",
)


def emit_orx(enabled: bool, payload: Dict[str, Any]) -> None:
    """Emit structured OpenResearch `::orx::` telemetry line."""
    if enabled:
        print(f"::orx:: {json.dumps(payload, separators=(',', ':'))}", flush=True)


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def detect_hardware(device: torch.device) -> Dict[str, Any]:
    """Return hardware and software runtime metadata."""
    transformers_ver: Optional[str] = None
    try:
        import transformers  # type: ignore

        transformers_ver = transformers.__version__
    except Exception:
        pass

    info: Dict[str, Any] = {
        "device_type": device.type,
        "device_name": platform.processor() or platform.machine(),
        "torch_version": torch.__version__,
        "transformers_version": transformers_ver,
        "cuda_version": torch.version.cuda if device.type == "cuda" else None,
        "vram_gb": None,
        "compute_capability": None,
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info["device_name"] = props.name
        info["vram_gb"] = round(props.total_memory / (1024**3), 2)
        info["compute_capability"] = f"sm_{props.major}{props.minor}"
    elif device.type == "mps":
        try:
            brand = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            info["device_name"] = f"{brand} (MPS)" if brand else "Apple Silicon (MPS)"
        except Exception:
            info["device_name"] = "Apple Silicon (MPS)"
    return info


# ---------------------------------------------------------------------------
# 1. Learnable Scalar Gate & Gated Sublayer Wrapper
# ---------------------------------------------------------------------------


class SublayerCarvingGate(nn.Module):
    """Box-projected scalar gate g in [0, 1] with permanent zero absorbing state.

    Initialized at exact `1.0` so a freshly wrapped model is bit-for-bit identical
    to the unwrapped dense model. During continuous optimization, straight-through
    clamping preserves unit derivative inside [0, 1], and post-step box projection
    keeps `raw_gate` inside [0, 1]. Once absorbed (`latch_zero_`), `alive_mask` is
    permanently 0. In `eval_binary` mode, surviving gates evaluate to exact `1.0`
    so gated evaluation matches zero-overhead physical sublayer removal.
    """

    def __init__(self, init_val: float = 1.0) -> None:
        super().__init__()
        self.raw_gate = nn.Parameter(torch.tensor(float(init_val), dtype=torch.float32))
        self.register_buffer("alive_mask", torch.tensor(1.0, dtype=torch.float32))
        self.eval_binary: bool = False

    def gate_value(self) -> torch.Tensor:
        if float(self.alive_mask.item()) == 0.0:
            return self.alive_mask * 0.0
        if self.eval_binary:
            return self.alive_mask
        clamped = torch.clamp(self.raw_gate, 0.0, 1.0)
        ste = self.raw_gate + (clamped - self.raw_gate).detach()
        return ste * self.alive_mask

    @torch.no_grad()
    def set_value_(self, val: float) -> None:
        v = float(max(0.0, min(1.0, val)))
        self.raw_gate.fill_(v)
        self.alive_mask.fill_(0.0 if v == 0.0 else 1.0)
        self.eval_binary = False

    @torch.no_grad()
    def reset_open_(self) -> None:
        self.raw_gate.fill_(1.0)
        self.alive_mask.fill_(1.0)
        self.eval_binary = False

    @torch.no_grad()
    def latch_zero_(self) -> None:
        self.raw_gate.zero_()
        self.alive_mask.zero_()

    @torch.no_grad()
    def project_box_(self, absorb_eps: float = 0.0) -> bool:
        """Clamp raw_gate to [0, 1] and optionally latch into 0 absorbing state."""
        if float(self.alive_mask.item()) == 0.0:
            self.raw_gate.zero_()
            return False
        self.raw_gate.clamp_(0.0, 1.0)
        if absorb_eps > 0.0 and float(self.raw_gate.item()) <= absorb_eps:
            self.latch_zero_()
            return True
        return False


class GatedSublayer(nn.Module):
    """Wraps an attention (`linear_attn` / `self_attn`) or `mlp` module with a scalar gate."""

    def __init__(
        self,
        sublayer: nn.Module,
        layer_idx: int,
        kind: str,
        category: str,
        init_gate: float = 1.0,
    ) -> None:
        super().__init__()
        self.sublayer = sublayer
        self.layer_idx = int(layer_idx)
        self.kind = kind  # "attn" or "mlp"
        self.category = category  # one of SUBLAYER_CATEGORIES
        self.gate = SublayerCarvingGate(init_val=init_gate)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            sub = self._modules.get("sublayer")
            if sub is not None:
                return getattr(sub, name)
            raise

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        g = self.gate.gate_value()
        # Fast zero-gate bypass when no gradient is needed (e.g., eval with g == 0)
        if not torch.is_grad_enabled() and float(g.item()) == 0.0:
            # Find hidden_states tensor from positional or keyword arguments
            h: Optional[torch.Tensor] = None
            if args and isinstance(args[0], torch.Tensor):
                h = args[0]
            elif "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], torch.Tensor):
                h = kwargs["hidden_states"]
            if h is not None and self.kind == "mlp":
                return torch.zeros_like(h)
        out = self.sublayer(*args, **kwargs)
        if isinstance(out, tuple):
            first = out[0]
            scaled = first * g.to(device=first.device, dtype=first.dtype)
            return (scaled, *out[1:])
        return out * g.to(device=out.device, dtype=out.dtype)


@dataclass
class SublayerSpec:
    sublayer_id: int
    name: str
    layer_idx: int
    block_type: str  # "linear_attention" or "full_attention"
    attr_name: str  # "linear_attn", "self_attn", or "mlp"
    kind: str  # "attn" or "mlp"
    category: str  # "DeltaNet_attn", "Full_attn", "DeltaNet_MLP", "Full_MLP"
    num_params: int


# ---------------------------------------------------------------------------
# 2. AST-Safe Physical Sublayer Surgery for Decoder Layers
# ---------------------------------------------------------------------------


def _build_attn_only_forward(layer_cls: type) -> Optional[Callable[..., Any]]:
    """Compile a copy of `layer_cls.forward` with the `post_attention_layernorm` + `mlp`
    residual block excised so `keep_attn=True, keep_mlp=False` executes zero MLP or
    post-norm kernels while preserving exact model-specific attention kwargs
    (such as `cache_params=past_key_values` on Qwen3.5 Gated DeltaNet layers).
    """
    try:
        raw_fn = getattr(layer_cls.forward, "__wrapped__", layer_cls.forward)
        src = textwrap.dedent(inspect.getsource(raw_fn))
        tree = ast.parse(src)
    except Exception:
        return None

    if not tree.body or not isinstance(tree.body[0], ast.FunctionDef):
        return None

    fn_def = tree.body[0]
    new_body: List[ast.stmt] = []
    stmts = fn_def.body
    i = 0
    removed_mlp = False
    while i < len(stmts):
        stmt_dump = ast.dump(stmts[i])
        # Case A: `residual = hidden_states` followed by `post_attention_layernorm` / `mlp`
        if (
            not removed_mlp
            and i + 1 < len(stmts)
            and "residual" in stmt_dump
            and ("post_attention_layernorm" in ast.dump(stmts[i + 1]) or "mlp" in ast.dump(stmts[i + 1]))
        ):
            i += 1
            while i < len(stmts):
                cur_dump = ast.dump(stmts[i])
                if (
                    "post_attention_layernorm" in cur_dump
                    or "mlp" in cur_dump
                    or ("residual" in cur_dump and "BinOp" in cur_dump)
                ):
                    i += 1
                else:
                    break
            removed_mlp = True
            continue
        # Case B: single-line `hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))`
        if not removed_mlp and "mlp" in stmt_dump and "post_attention_layernorm" in stmt_dump:
            i += 1
            removed_mlp = True
            continue
        new_body.append(stmts[i])
        i += 1

    if not removed_mlp:
        return None

    fn_def.name = "_carved_attn_only_forward"
    fn_def.decorator_list = []
    fn_def.body = new_body
    ast.fix_missing_locations(tree)

    mod = sys.modules.get(raw_fn.__module__) or sys.modules.get(layer_cls.__module__)
    ns: Dict[str, Any] = dict(mod.__dict__) if mod is not None else {}
    local_ns: Dict[str, Any] = {}
    exec(compile(tree, filename="<carved_attn_only_forward>", mode="exec"), ns, local_ns)
    return local_ns["_carved_attn_only_forward"]


def _detect_layer_returns_tuple(backbone: nn.Module, device: torch.device) -> bool:
    """Detect whether decoder layers return `Tensor` or `(Tensor, ...)`."""
    layers = get_decoder_layers(backbone)
    seen: Dict[str, bool] = {"tuple": False}

    def hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
        seen["tuple"] = isinstance(out, tuple)

    handle = layers[0].register_forward_hook(hook)
    try:
        dummy = torch.zeros((1, 2), dtype=torch.long, device=device)
        with torch.no_grad():
            backbone(input_ids=dummy, use_cache=False)
    finally:
        handle.remove()
    return seen["tuple"]


def _chunked_cross_entropy_mean(
    logits: torch.Tensor,
    labels: torch.Tensor,
    chunk_tokens: int = 64,
) -> torch.Tensor:
    """Compute exact FP32 next-token cross-entropy without materializing a full
    `[B * (T - 1), vocab_size]` FP32 tensor (saves ~500 MB VRAM on 248k-vocab Qwen3.5).
    """
    seq_minus_1 = logits.size(1) - 1
    vocab = logits.size(-1)
    total_tokens = logits.size(0) * seq_minus_1
    losses: List[torch.Tensor] = []
    for start in range(0, seq_minus_1, chunk_tokens):
        end = min(start + chunk_tokens, seq_minus_1)
        sub_logits = logits[:, start:end, :].reshape(-1, vocab).float()
        sub_labels = labels[:, start + 1 : end + 1].reshape(-1)
        losses.append(F.cross_entropy(sub_logits, sub_labels, reduction="sum"))
    return torch.stack(losses).sum() / max(1, total_tokens)


def get_language_backbone(model: nn.Module) -> nn.Module:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    if hasattr(model, "layers"):
        return model
    raise ValueError(f"Cannot locate decoder `.layers` on model {type(model).__name__}")


def get_decoder_layers(model_or_backbone: nn.Module) -> nn.ModuleList:
    backbone = get_language_backbone(model_or_backbone)
    return backbone.layers  # type: ignore[return-value]


def patch_hybrid_cache_for_carved_attn_(
    past_key_values: Any,
    keep_attn_by_layer: Sequence[bool],
) -> None:
    """Ensure hybrid KV/recurrent caches (`Qwen3_5DynamicCache` / `MiniHybridCache`)
    only query surviving full-attention layers in `get_seq_length()`.
    """
    if past_key_values is None:
        return
    if hasattr(past_key_values, "transformer_layers") and isinstance(
        past_key_values.transformer_layers, list
    ):
        past_key_values.transformer_layers = [
            idx
            for idx in past_key_values.transformer_layers
            if idx < len(keep_attn_by_layer) and keep_attn_by_layer[idx]
        ]


# ---------------------------------------------------------------------------
# 3. HybridModelCarver: Gate Wrapping, Concave Log-L1 Optimization & Surgery
# ---------------------------------------------------------------------------


class HybridModelCarver:
    """Manages sublayer gate wrapping, sparse gate optimization, physical carving,
    and restore/permanent-surgery operations on 3:1 hybrid models.
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.backbone = get_language_backbone(model)
        self.layers = get_decoder_layers(self.backbone)
        self.device = next(self.backbone.parameters()).device
        self.num_layers = len(self.layers)
        self.specs: List[SublayerSpec] = []
        self.wrappers: List[GatedSublayer] = []
        self._orig_sublayers: Dict[Tuple[int, str], nn.Module] = {}
        self._orig_forwards: Dict[int, Any] = {}
        self._attn_only_fn_cache: Dict[type, Callable[..., Any]] = {}
        self._is_wrapped: bool = False
        self._is_physically_carved: bool = False
        self._active_keep_mask: Optional[List[bool]] = None
        self._layer_returns_tuple: Optional[bool] = None

        self._discover_sublayers()

    def _discover_sublayers(self) -> None:
        self.specs.clear()
        sub_id = 0
        for l_idx, layer in enumerate(self.layers):
            if hasattr(layer, "self_attn"):
                attn_attr = "self_attn"
                block_type = "full_attention"
                attn_cat = "Full_attn"
                mlp_cat = "Full_MLP"
            elif hasattr(layer, "linear_attn"):
                attn_attr = "linear_attn"
                block_type = "linear_attention"
                attn_cat = "DeltaNet_attn"
                mlp_cat = "DeltaNet_MLP"
            else:
                raise ValueError(
                    f"Layer {l_idx} ({type(layer).__name__}) has neither self_attn nor linear_attn"
                )

            attn_mod = getattr(layer, attn_attr)
            if isinstance(attn_mod, GatedSublayer):
                attn_mod = attn_mod.sublayer
            attn_params = sum(p.numel() for p in attn_mod.parameters())
            self.specs.append(
                SublayerSpec(
                    sublayer_id=sub_id,
                    name=f"L{l_idx:02d}.{attn_attr}",
                    layer_idx=l_idx,
                    block_type=block_type,
                    attr_name=attn_attr,
                    kind="attn",
                    category=attn_cat,
                    num_params=attn_params,
                )
            )
            sub_id += 1

            mlp_mod = getattr(layer, "mlp")
            if isinstance(mlp_mod, GatedSublayer):
                mlp_mod = mlp_mod.sublayer
            mlp_params = sum(p.numel() for p in mlp_mod.parameters())
            self.specs.append(
                SublayerSpec(
                    sublayer_id=sub_id,
                    name=f"L{l_idx:02d}.mlp",
                    layer_idx=l_idx,
                    block_type=block_type,
                    attr_name="mlp",
                    kind="mlp",
                    category=mlp_cat,
                    num_params=mlp_params,
                )
            )
            sub_id += 1

    def wrap_sublayers(self, init_gate: float = 1.0) -> List[nn.Parameter]:
        """Freeze all base weights and wrap every attention & MLP sublayer with a scalar gate."""
        if self._is_physically_carved:
            self.restore_dense()
        if self._is_wrapped:
            self.set_all_gates(init_gate)
            return self.gate_parameters()

        # Freeze 100% of base model parameters so ONLY scalar gates require gradients
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.wrappers.clear()
        for spec in self.specs:
            layer = self.layers[spec.layer_idx]
            orig = getattr(layer, spec.attr_name)
            self._orig_sublayers[(spec.layer_idx, spec.attr_name)] = orig
            wrapped = GatedSublayer(
                sublayer=orig,
                layer_idx=spec.layer_idx,
                kind=spec.kind,
                category=spec.category,
                init_gate=init_gate,
            )
            wrapped.gate.to(device=self.device)
            setattr(layer, spec.attr_name, wrapped)
            self.wrappers.append(wrapped)

        self._is_wrapped = True
        return self.gate_parameters()

    def unwrap_sublayers(self) -> None:
        """Remove `GatedSublayer` wrappers and restore exact original dense modules."""
        if self._is_physically_carved:
            self.restore_dense()
        if not self._is_wrapped:
            return
        for spec in self.specs:
            layer = self.layers[spec.layer_idx]
            orig = self._orig_sublayers[(spec.layer_idx, spec.attr_name)]
            setattr(layer, spec.attr_name, orig)
        self.wrappers.clear()
        self._is_wrapped = False

    def gate_parameters(self) -> List[nn.Parameter]:
        return [w.gate.raw_gate for w in self.wrappers]

    def get_gate_values(self) -> List[float]:
        return [float(w.gate.gate_value().detach().cpu().item()) for w in self.wrappers]

    def get_alive_mask(self) -> List[bool]:
        return [float(w.gate.alive_mask.item()) > 0.5 for w in self.wrappers]

    @torch.no_grad()
    def set_all_gates(self, value: float) -> None:
        if not self._is_wrapped:
            self.wrap_sublayers(init_gate=value)
            return
        for w in self.wrappers:
            w.gate.set_value_(value)

    @torch.no_grad()
    def set_gate_vector(self, values: Sequence[float], binary_mode: bool = False) -> None:
        if not self._is_wrapped:
            self.wrap_sublayers(init_gate=1.0)
        if len(values) != len(self.wrappers):
            raise ValueError(f"Expected {len(self.wrappers)} gate values, got {len(values)}")
        for w, v in zip(self.wrappers, values):
            w.gate.set_value_(v)
            w.gate.eval_binary = binary_mode

    def compute_survival_breakdown(self, keep_mask: Sequence[bool]) -> Dict[str, Any]:
        """Compute survival and carving breakdown across sublayer types and depth bands."""
        if len(keep_mask) != len(self.specs):
            raise ValueError(f"keep_mask length {len(keep_mask)} != {len(self.specs)}")

        cat_totals: Dict[str, int] = {c: 0 for c in SUBLAYER_CATEGORIES}
        cat_kept: Dict[str, int] = {c: 0 for c in SUBLAYER_CATEGORIES}
        cat_carved_names: Dict[str, List[str]] = {c: [] for c in SUBLAYER_CATEGORIES}

        total_sublayer_params = 0
        kept_sublayer_params = 0

        # Depth terciles across decoder layers
        t1 = max(1, self.num_layers // 3)
        t2 = max(t1 + 1, (2 * self.num_layers) // 3)
        depth_bands = {
            f"early_L0_{t1 - 1}": {"total": 0, "kept": 0},
            f"mid_L{t1}_{t2 - 1}": {"total": 0, "kept": 0},
            f"late_L{t2}_{self.num_layers - 1}": {"total": 0, "kept": 0},
        }
        band_keys = list(depth_bands.keys())

        carved_sublayers: List[Dict[str, Any]] = []
        surviving_sublayers: List[str] = []

        for spec, keep in zip(self.specs, keep_mask):
            cat_totals[spec.category] += 1
            total_sublayer_params += spec.num_params
            b_idx = 0 if spec.layer_idx < t1 else (1 if spec.layer_idx < t2 else 2)
            depth_bands[band_keys[b_idx]]["total"] += 1
            if keep:
                cat_kept[spec.category] += 1
                kept_sublayer_params += spec.num_params
                depth_bands[band_keys[b_idx]]["kept"] += 1
                surviving_sublayers.append(spec.name)
            else:
                cat_carved_names[spec.category].append(spec.name)
                carved_sublayers.append(
                    {
                        "sublayer_id": spec.sublayer_id,
                        "name": spec.name,
                        "layer_idx": spec.layer_idx,
                        "category": spec.category,
                        "num_params": spec.num_params,
                    }
                )

        by_category: Dict[str, Dict[str, Any]] = {}
        for c in SUBLAYER_CATEGORIES:
            tot = cat_totals[c]
            k = cat_kept[c]
            by_category[c] = {
                "kept": k,
                "total": tot,
                "carved": tot - k,
                "survival_rate": round(k / tot, 4) if tot > 0 else 1.0,
                "carved_rate": round((tot - k) / tot, 4) if tot > 0 else 0.0,
                "carved_names": cat_carved_names[c],
            }

        attn_kept = cat_kept["DeltaNet_attn"] + cat_kept["Full_attn"]
        attn_tot = cat_totals["DeltaNet_attn"] + cat_totals["Full_attn"]
        mlp_kept = cat_kept["DeltaNet_MLP"] + cat_kept["Full_MLP"]
        mlp_tot = cat_totals["DeltaNet_MLP"] + cat_totals["Full_MLP"]

        for bk in band_keys:
            bt = depth_bands[bk]["total"]
            bk_kept = depth_bands[bk]["kept"]
            depth_bands[bk]["survival_rate"] = round(bk_kept / bt, 4) if bt > 0 else 1.0

        total_u = len(self.specs)
        kept_u = sum(1 for k in keep_mask if k)
        carved_u = total_u - kept_u

        return {
            "total_sublayers": total_u,
            "kept_sublayers": kept_u,
            "carved_sublayers_count": carved_u,
            "actual_prune_fraction": round(carved_u / total_u, 4),
            "overall_survival_rate": round(kept_u / total_u, 4),
            "by_category": by_category,
            "aggregate": {
                "All_Attn": {
                    "kept": attn_kept,
                    "total": attn_tot,
                    "survival_rate": round(attn_kept / attn_tot, 4) if attn_tot else 1.0,
                },
                "All_MLP": {
                    "kept": mlp_kept,
                    "total": mlp_tot,
                    "survival_rate": round(mlp_kept / mlp_tot, 4) if mlp_tot else 1.0,
                },
            },
            "depth_bands": depth_bands,
            "sublayer_params_total": total_sublayer_params,
            "sublayer_params_kept": kept_sublayer_params,
            "sublayer_params_carved": total_sublayer_params - kept_sublayer_params,
            "sublayer_param_prune_fraction": round(
                (total_sublayer_params - kept_sublayer_params) / max(1, total_sublayer_params),
                4,
            ),
            "carved_list": carved_sublayers,
            "surviving_names": surviving_sublayers,
            "keep_mask": [bool(k) for k in keep_mask],
        }

    def apply_physical_carving(self, keep_mask: Sequence[bool]) -> None:
        """Physically bypass closed sublayers, their pre-layernorms, and residual adds.

        Reversible via `restore_dense()` so multiple sparsity budgets and calibration
        domains can be benchmarked against the exact same in-memory base model without
        reloading multi-GB checkpoints.
        """
        if len(keep_mask) != len(self.specs):
            raise ValueError(f"Expected {len(self.specs)} mask entries, got {len(keep_mask)}")
        if self._is_wrapped:
            self.unwrap_sublayers()
        if self._is_physically_carved:
            self.restore_dense()

        if self._layer_returns_tuple is None:
            self._layer_returns_tuple = _detect_layer_returns_tuple(self.backbone, self.device)
        returns_tuple = bool(self._layer_returns_tuple)

        self._orig_forwards.clear()
        for l_idx, layer in enumerate(self.layers):
            keep_attn = bool(keep_mask[2 * l_idx])
            keep_mlp = bool(keep_mask[2 * l_idx + 1])
            if keep_attn and keep_mlp:
                continue

            self._orig_forwards[l_idx] = layer.__dict__.get("forward", None)

            if not keep_attn and not keep_mlp:
                def _empty_forward(
                    _self: nn.Module,
                    hidden_states: torch.Tensor,
                    *args: Any,
                    **kwargs: Any,
                ) -> Any:
                    return (hidden_states,) if returns_tuple else hidden_states

                layer.forward = types.MethodType(_empty_forward, layer)  # type: ignore[method-assign]

            elif not keep_attn and keep_mlp:
                def _mlp_only_forward(
                    _self: nn.Module,
                    hidden_states: torch.Tensor,
                    *args: Any,
                    **kwargs: Any,
                ) -> Any:
                    residual = hidden_states
                    h = _self.post_attention_layernorm(hidden_states)
                    h = _self.mlp(h)
                    out = residual + h
                    return (out,) if returns_tuple else out

                layer.forward = types.MethodType(_mlp_only_forward, layer)  # type: ignore[method-assign]

            elif keep_attn and not keep_mlp:
                layer_cls = type(layer)
                if layer_cls not in self._attn_only_fn_cache:
                    compiled_fn = _build_attn_only_forward(layer_cls)
                    if compiled_fn is None:
                        raise RuntimeError(
                            f"Could not compile AST attn-only forward for {layer_cls.__name__}"
                        )
                    self._attn_only_fn_cache[layer_cls] = compiled_fn
                attn_fn = self._attn_only_fn_cache[layer_cls]
                layer.forward = types.MethodType(attn_fn, layer)  # type: ignore[method-assign]

        self._is_physically_carved = True
        self._active_keep_mask = [bool(k) for k in keep_mask]

    def restore_dense(self) -> None:
        """Restore exact original dense decoder layer forwards."""
        if not self._is_physically_carved:
            return
        for l_idx, prev_fwd in self._orig_forwards.items():
            layer = self.layers[l_idx]
            if prev_fwd is None:
                layer.__dict__.pop("forward", None)
            else:
                layer.forward = prev_fwd  # type: ignore[method-assign]
        self._orig_forwards.clear()
        self._is_physically_carved = False
        self._active_keep_mask = None

    def permanently_carve_model_(self, keep_mask: Sequence[bool]) -> Dict[str, int]:
        """Irreversibly excise closed submodules & pre-norms and release their memory."""
        params_before = sum(p.numel() for p in self.model.parameters())
        self.apply_physical_carving(keep_mask)

        for l_idx, layer in enumerate(self.layers):
            keep_attn = bool(keep_mask[2 * l_idx])
            keep_mlp = bool(keep_mask[2 * l_idx + 1])
            attn_attr = "self_attn" if hasattr(layer, "self_attn") else "linear_attn"
            if not keep_attn:
                if hasattr(layer, attn_attr):
                    setattr(layer, attn_attr, nn.Identity())
                if hasattr(layer, "input_layernorm"):
                    layer.input_layernorm = nn.Identity()
            if not keep_mlp:
                if hasattr(layer, "mlp"):
                    layer.mlp = nn.Identity()
                if hasattr(layer, "post_attention_layernorm"):
                    layer.post_attention_layernorm = nn.Identity()

        self._orig_sublayers.clear()
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        params_after = sum(p.numel() for p in self.model.parameters())
        return {
            "params_before": params_before,
            "params_after": params_after,
            "params_removed": params_before - params_after,
        }

    def train_carving_gates(
        self,
        calibration_batches: Sequence[torch.Tensor],
        target_prune: float,
        steps: int = 60,
        lr: float = 0.045,
        momentum: float = 0.80,
        log_eps: float = 0.05,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Optimize the 2L scalar sublayer gates via Model Carving's concave log-L1
        penalty + dual sparsity control + progressive absorbing-state latching.
        """
        if not 0.0 <= target_prune < 1.0:
            raise ValueError(f"target_prune must be in [0, 1), got {target_prune}")

        total_u = len(self.specs)
        target_carve_count = int(round(target_prune * total_u))
        actual_target_sparsity = target_carve_count / total_u

        self.wrap_sublayers(init_gate=1.0)
        self.model.eval()

        if target_carve_count == 0:
            keep_mask = [True] * total_u
            return {
                "target_prune": target_prune,
                "target_carve_count": 0,
                "steps": 0,
                "keep_mask": keep_mask,
                "carving_order": [],
                "step0_sensitivities": {},
                "final_lambda": 0.0,
                "train_time_s": 0.0,
            }

        rng = random.Random(seed)
        num_batches = len(calibration_batches)
        if num_batches == 0:
            raise ValueError("calibration_batches must not be empty")

        norm_denom = math.log(1.0 + log_eps) - math.log(log_eps)
        psi_prime_at_one = 1.0 / ((1.0 + log_eps) * norm_denom)

        t0 = time.perf_counter()

        # Enable non-reentrant gradient checkpointing on HuggingFace models during gate
        # optimization so 32-layer 4B models fit comfortably in <9 GB VRAM in native fp16/bf16!
        used_grad_ckpt = False
        if hasattr(self.model, "gradient_checkpointing_enable"):
            try:
                self.model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
                for mod in self.model.modules():
                    if isinstance(mod, nn.Dropout):
                        mod.p = 0.0
                    if hasattr(mod, "attention_dropout") and isinstance(
                        getattr(mod, "attention_dropout"), float
                    ):
                        setattr(mod, "attention_dropout", 0.0)
                self.model.train()
                used_grad_ckpt = True
            except Exception:
                self.model.eval()

        # --- Step 0: Exact dense marginal sensitivity probe at g = 1.0 ---
        # Average over up to 4 diverse calibration batches for low-variance initial ranking
        probe_count = min(4, num_batches)
        for w in self.wrappers:
            if w.gate.raw_gate.grad is not None:
                w.gate.raw_gate.grad.zero_()

        step0_ce_total = 0.0
        for p_idx in range(probe_count):
            batch = calibration_batches[p_idx].to(self.device)
            out = self.model(input_ids=batch, use_cache=False)
            ce_loss = _chunked_cross_entropy_mean(out.logits, batch)
            del out
            (ce_loss / probe_count).backward()
            step0_ce_total += float(ce_loss.detach().item()) / probe_count
            del ce_loss

        # Marginal loss increase when shrinking gate u from 1 -> 1 - dg is `-grad_u * dg`
        raw_grads_0 = [
            float(w.gate.raw_gate.grad.detach().cpu().item()) if w.gate.raw_gate.grad is not None else 0.0
            for w in self.wrappers
        ]
        # Sensitivity score: `-grad_u` = first-order CE increase per unit gate reduction
        # (signed: negative values mean shrinking gate u directly lowers calibration CE!)
        marginal_importance = [-g_val for g_val in raw_grads_0]
        sorted_imp = sorted(marginal_importance)
        q_idx = min(len(sorted_imp) - 1, max(0, target_carve_count))
        q_val = max(sorted_imp[q_idx], 1e-4)

        # Auto-calibrate initial L1/log gate pressure lambda_0 so that `(lambda_0 / U) * psi'(1)`
        # sits right above the target sparsity quantile of marginal CE importance!
        lam = float(q_val * total_u / psi_prime_at_one) * 1.15
        dual_lr = lam * 0.35

        vel = [0.0] * total_u
        carving_order: List[Dict[str, Any]] = []
        absorbed_ids: set[int] = set()

        def _absorb_sublayer(u_idx: int, step_num: int, reason: str) -> None:
            if u_idx in absorbed_ids:
                return
            pre_gate = float(self.wrappers[u_idx].gate.raw_gate.detach().cpu().item())
            self.wrappers[u_idx].gate.latch_zero_()
            vel[u_idx] = 0.0
            absorbed_ids.add(u_idx)
            spec = self.specs[u_idx]
            carving_order.append(
                {
                    "rank": len(carving_order) + 1,
                    "step": step_num,
                    "sublayer_id": spec.sublayer_id,
                    "name": spec.name,
                    "layer_idx": spec.layer_idx,
                    "category": spec.category,
                    "pre_absorb_gate": round(pre_gate, 4),
                    "step0_importance": round(marginal_importance[u_idx], 6),
                    "reason": reason,
                }
            )

        # Progressive carving schedule:
        # Phase 1 (0 .. 35% steps): Pure continuous log-L1 relaxation from g=1.0
        # Phase 2 (35% .. 90% steps): Progressive absorbing-state latching up to target_carve_count
        #   so remaining open gates adapt to multi-layer interactions after each sublayer closes!
        # Phase 3 (90% .. 100% steps): Final topological stabilization
        ramp_start = max(2, int(round(0.35 * steps)))
        ramp_end = max(ramp_start + 1, int(round(0.90 * steps)))

        loss_trace: List[Dict[str, float]] = []

        for step in range(1, steps + 1):
            for w in self.wrappers:
                if w.gate.raw_gate.grad is not None:
                    w.gate.raw_gate.grad.zero_()

            b_idx = (step - 1 + rng.randint(0, num_batches - 1)) % num_batches
            batch = calibration_batches[b_idx].to(self.device)

            out = self.model(input_ids=batch, use_cache=False)
            ce_loss = _chunked_cross_entropy_mean(out.logits, batch)
            del out

            gates_t = torch.stack([w.gate.gate_value() for w in self.wrappers])
            # Concave Model Carving log penalty normalized to [0, 1]
            psi = (torch.log(gates_t + log_eps) - math.log(log_eps)) / norm_denom
            sparsity_cont = 1.0 - gates_t.mean()
            reg_loss = lam * psi.mean()
            total_loss = ce_loss + reg_loss
            total_loss.backward()
            ce_loss_val = float(ce_loss.detach().cpu().item())
            del ce_loss, total_loss, reg_loss

            # Global-RMS-normalized momentum update across alive gates (preserving relative magnitude!)
            grads: List[float] = []
            sq_sum = 0.0
            alive_cnt = 0
            for u_idx, w in enumerate(self.wrappers):
                if u_idx in absorbed_ids:
                    grads.append(0.0)
                else:
                    gv = (
                        float(w.gate.raw_gate.grad.detach().cpu().item())
                        if w.gate.raw_gate.grad is not None
                        else 0.0
                    )
                    grads.append(gv)
                    sq_sum += gv * gv
                    alive_cnt += 1

            rms = math.sqrt(sq_sum / max(1, alive_cnt) + 1e-12)
            with torch.no_grad():
                for u_idx, w in enumerate(self.wrappers):
                    if u_idx in absorbed_ids:
                        continue
                    norm_g = grads[u_idx] / rms
                    vel[u_idx] = momentum * vel[u_idx] + (1.0 - momentum) * norm_g
                    new_val = float(w.gate.raw_gate.item()) - lr * vel[u_idx]
                    if new_val >= 1.0:
                        w.gate.raw_gate.fill_(1.0)
                        vel[u_idx] = min(0.0, vel[u_idx])
                    elif new_val <= 0.02 and len(absorbed_ids) < target_carve_count:
                        _absorb_sublayer(u_idx, step, "natural_zero_crossing")
                    else:
                        w.gate.raw_gate.fill_(max(0.021, min(1.0, new_val)))

            # Progressive absorbing-state ramp (commits lowest gates one by one so downstream gates adapt)
            if step >= ramp_start and len(absorbed_ids) < target_carve_count:
                progress = min(1.0, (step - ramp_start + 1) / max(1, ramp_end - ramp_start + 1))
                desired_absorbed = int(round(progress * target_carve_count))
                while len(absorbed_ids) < desired_absorbed:
                    # Pick alive sublayer with lowest learned gate value (tie-break by lowest step-0 importance)
                    candidates = [
                        (
                            float(self.wrappers[u].gate.raw_gate.detach().cpu().item()),
                            marginal_importance[u],
                            u,
                        )
                        for u in range(total_u)
                        if u not in absorbed_ids
                    ]
                    candidates.sort(key=lambda x: (x[0], x[1]))
                    _absorb_sublayer(candidates[0][2], step, "progressive_ramp")

            # Dual sparsity pressure update
            cur_sparsity = float(sparsity_cont.detach().cpu().item())
            lam = max(0.0, lam + dual_lr * (actual_target_sparsity - cur_sparsity))

            if step == 1 or step % max(1, steps // 4) == 0 or step == steps:
                loss_trace.append(
                    {
                        "step": step,
                        "ce_loss": round(ce_loss_val, 4),
                        "continuous_sparsity": round(cur_sparsity, 4),
                        "absorbed_count": len(absorbed_ids),
                        "lambda": round(lam, 5),
                    }
                )
                if steps >= 20:
                    print(
                        f"  [carve target={target_prune:.0%}] step {step:02d}/{steps} | "
                        f"ce={ce_loss_val:.3f} | sparsity={cur_sparsity:.3f} | "
                        f"absorbed={len(absorbed_ids)}/{target_carve_count}",
                        flush=True,
                    )

        if used_grad_ckpt and hasattr(self.model, "gradient_checkpointing_disable"):
            self.model.gradient_checkpointing_disable()
        self.model.eval()

        # Guarantee exact target cardinality K = round(target_prune * U)
        while len(absorbed_ids) < target_carve_count:
            candidates = [
                (
                    float(self.wrappers[u].gate.raw_gate.detach().cpu().item()),
                    marginal_importance[u],
                    u,
                )
                for u in range(total_u)
                if u not in absorbed_ids
            ]
            candidates.sort(key=lambda x: (x[0], x[1]))
            _absorb_sublayer(candidates[0][2], steps, "final_budget_commit")

        pre_snap_gates = [
            round(float(w.gate.raw_gate.detach().cpu().item()), 4) for w in self.wrappers
        ]
        keep_mask = [u not in absorbed_ids for u in range(total_u)]

        # Snap surviving gates to exact 1.0 (`eval_binary = True`) for exact physical equivalence
        for u, w in enumerate(self.wrappers):
            if keep_mask[u]:
                w.gate.set_value_(1.0)
                w.gate.eval_binary = True
            else:
                w.gate.latch_zero_()
                w.gate.eval_binary = True

        sync_device(self.device)
        elapsed = time.perf_counter() - t0

        return {
            "target_prune": target_prune,
            "target_carve_count": target_carve_count,
            "steps": steps,
            "step0_ce_loss": round(step0_ce_total, 4),
            "step0_sensitivities": {
                self.specs[u].name: round(marginal_importance[u], 6) for u in range(total_u)
            },
            "pre_snap_gates": {self.specs[u].name: pre_snap_gates[u] for u in range(total_u)},
            "carving_order": carving_order,
            "loss_trace": loss_trace,
            "final_lambda": round(lam, 6),
            "keep_mask": keep_mask,
            "train_time_s": round(elapsed, 3),
        }


# ---------------------------------------------------------------------------
# 4. Evaluation, Strict Parity Gate & CUDA Throughput Benchmarks
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_perplexity(
    model: nn.Module,
    eval_batches: Sequence[torch.Tensor],
    device: torch.device,
) -> Dict[str, float]:
    """Compute exact token-weighted cross-entropy (nats) and perplexity on held-out blocks."""
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    for batch in eval_batches:
        ids = batch.to(device)
        out = model(input_ids=ids, use_cache=False)
        n_tok = ids.size(0) * (ids.size(1) - 1)
        mean_ce = _chunked_cross_entropy_mean(out.logits, ids)
        total_nll += float(mean_ce.item()) * n_tok
        total_tokens += int(n_tok)
        del out

    mean_nll = total_nll / max(1, total_tokens)
    ppl = math.exp(min(20.0, mean_nll))
    return {
        "nll_nats": round(mean_nll, 5),
        "ppl": round(ppl, 4),
        "eval_tokens": total_tokens,
    }


@torch.no_grad()
def run_carved_cached_decode(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    keep_attn_by_layer: Optional[Sequence[bool]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Autoregressive greedy decode using `use_cache=True` with explicit `cache_position`
    and `position_ids` + hybrid-cache `transformer_layers` patching so carved full-attention
    layers (even L3!) never corrupt RoPE or KV positions.

    Returns `(generated_ids [B, max_new_tokens], first_step_logits [B, V])`.
    """
    model.eval()
    bsz, prompt_len = prompt_ids.shape
    device = prompt_ids.device

    pos_ids_prefill = torch.arange(prompt_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    cache_pos_prefill = torch.arange(prompt_len, device=device, dtype=torch.long)

    out = model(
        input_ids=prompt_ids,
        position_ids=pos_ids_prefill,
        cache_position=cache_pos_prefill,
        use_cache=True,
    )
    pkv = out.past_key_values
    if keep_attn_by_layer is not None:
        patch_hybrid_cache_for_carved_attn_(pkv, keep_attn_by_layer)

    first_logits = out.logits[:, -1, :].float()
    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    generated = [next_tok]

    for step in range(1, max_new_tokens):
        cur_pos = prompt_len + step - 1
        cache_pos = torch.tensor([cur_pos], device=device, dtype=torch.long)
        pos_ids = cache_pos.unsqueeze(0).expand(bsz, -1)
        out = model(
            input_ids=next_tok,
            past_key_values=pkv,
            position_ids=pos_ids,
            cache_position=cache_pos,
            use_cache=True,
        )
        pkv = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(next_tok)

    return torch.cat(generated, dim=1), first_logits


@torch.no_grad()
def verify_physical_carving_parity(
    carver: HybridModelCarver,
    keep_mask: Sequence[bool],
    probe_ids: torch.Tensor,
    decode_check_tokens: int = 8,
) -> Dict[str, Any]:
    """Strict numerical oracle verifying:
      1. Binary-gated model (`g in {0, 1}`) vs Physically Carved model prefill logits match.
      2. Binary-gated cached decode (`use_cache=True`) vs Physically Carved cached decode
         (`use_cache=True`, including hybrid-cache `transformer_layers` patching when L3 is carved)
         match to 100% token parity and zero/near-zero logit drift.
    """
    device = carver.device
    ids = probe_ids[:1, : min(64, probe_ids.shape[1])].to(device)
    keep_attn_by_layer = [bool(keep_mask[2 * i]) for i in range(carver.num_layers)]

    # 1. Gated binary forward + cached decode
    carver.set_gate_vector([1.0 if k else 0.0 for k in keep_mask], binary_mode=True)
    carver.model.eval()
    gated_logits = carver.model(input_ids=ids, use_cache=False).logits[:, -1, :].float()
    gen_gated, gated_step0 = run_carved_cached_decode(
        carver.model,
        ids,
        max_new_tokens=decode_check_tokens,
        keep_attn_by_layer=None,
    )

    # 2. Physically carved forward + cached decode
    carver.apply_physical_carving(keep_mask)
    carved_logits = carver.model(input_ids=ids, use_cache=False).logits[:, -1, :].float()
    gen_carved, carved_step0 = run_carved_cached_decode(
        carver.model,
        ids,
        max_new_tokens=decode_check_tokens,
        keep_attn_by_layer=keep_attn_by_layer,
    )

    prefill_max_err = float((gated_logits - carved_logits).abs().max().item())
    max_step_logit_diff = float((gated_step0 - carved_step0).abs().max().item())

    gated_tokens = [int(x) for x in gen_gated[0].tolist()]
    carved_tokens = [int(x) for x in gen_carved[0].tolist()]
    token_match_rate = sum(1 for a, b in zip(gated_tokens, carved_tokens) if a == b) / max(
        1, decode_check_tokens
    )

    tol = 1e-4 if next(carver.backbone.parameters()).dtype != torch.float32 else 1e-5
    passed = prefill_max_err <= tol and max_step_logit_diff <= tol and token_match_rate == 1.0
    if not passed:
        raise RuntimeError(
            f"Physical carving parity gate FAILED: prefill_max_err={prefill_max_err:.3e}, "
            f"step0_diff={max_step_logit_diff:.3e}, token_match={token_match_rate:.3f}"
        )

    return {
        "passed": passed,
        "prefill_max_abs_logit_err": round(prefill_max_err, 8),
        "cached_vs_uncached_token_match": round(token_match_rate, 4),
        "max_step_logit_diff": round(max_step_logit_diff, 8),
    }


@torch.no_grad()
def benchmark_decode_throughput(
    model: nn.Module,
    prompt_ids_1d: torch.Tensor,
    batch_size: int,
    new_tokens: int,
    device: torch.device,
    keep_attn_by_layer: Optional[Sequence[bool]] = None,
    warmup: int = 1,
    iters: int = 3,
) -> Dict[str, float]:
    """Measure real autoregressive cached decode throughput (`tokens/sec` and `ms/step`).

    Separately times prefill vs the `new_tokens` autoregressive decode steps so
    decode `tokens/sec` reflects pure per-token generation speed without prefill dilution.
    """
    model.eval()
    prompt_batch = prompt_ids_1d.unsqueeze(0).expand(batch_size, -1).contiguous().to(device)
    prompt_len = prompt_batch.shape[1]

    def _run_once() -> Tuple[float, float]:
        pos_ids_prefill = (
            torch.arange(prompt_len, device=device, dtype=torch.long)
            .unsqueeze(0)
            .expand(batch_size, -1)
        )
        cache_pos_prefill = torch.arange(prompt_len, device=device, dtype=torch.long)

        sync_device(device)
        t_p0 = time.perf_counter()
        out = model(
            input_ids=prompt_batch,
            position_ids=pos_ids_prefill,
            cache_position=cache_pos_prefill,
            use_cache=True,
        )
        pkv = out.past_key_values
        if keep_attn_by_layer is not None:
            patch_hybrid_cache_for_carved_attn_(pkv, keep_attn_by_layer)
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        sync_device(device)
        prefill_s = time.perf_counter() - t_p0

        t_d0 = time.perf_counter()
        for step in range(1, new_tokens + 1):
            cur_pos = prompt_len + step - 1
            cache_pos = torch.tensor([cur_pos], device=device, dtype=torch.long)
            pos_ids = cache_pos.unsqueeze(0).expand(batch_size, -1)
            out = model(
                input_ids=next_tok,
                past_key_values=pkv,
                position_ids=pos_ids,
                cache_position=cache_pos,
                use_cache=True,
            )
            pkv = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        sync_device(device)
        decode_s = time.perf_counter() - t_d0
        return prefill_s, decode_s

    for _ in range(warmup):
        _run_once()

    prefill_times: List[float] = []
    decode_times: List[float] = []
    for _ in range(iters):
        p_s, d_s = _run_once()
        prefill_times.append(p_s)
        decode_times.append(d_s)

    prefill_times.sort()
    decode_times.sort()
    med_prefill_s = prefill_times[len(prefill_times) // 2]
    med_decode_s = decode_times[len(decode_times) // 2]

    total_decode_tokens = batch_size * new_tokens
    decode_tok_per_s = total_decode_tokens / max(1e-9, med_decode_s)
    ms_per_step = (med_decode_s * 1000.0) / max(1, new_tokens)
    prefill_tok_per_s = (batch_size * prompt_len) / max(1e-9, med_prefill_s)

    return {
        "batch_size": batch_size,
        "prompt_len": prompt_len,
        "new_tokens": new_tokens,
        "decode_tok_per_s": round(decode_tok_per_s, 2),
        "decode_ms_per_step": round(ms_per_step, 3),
        "prefill_tok_per_s": round(prefill_tok_per_s, 2),
        "median_decode_s": round(med_decode_s, 4),
    }


# ---------------------------------------------------------------------------
# 5. Miniature 3:1 Hybrid Smoke-Test Model (Zero-Download Local Verification)
# ---------------------------------------------------------------------------


class MiniRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


class MiniHybridCache:
    """Mimics `Qwen3_5DynamicCache`: stores recurrent states for Gated DeltaNet layers
    and KV tensors for Full-Attention layers, with `transformer_layers` indexing
    Full-Attention layers (`[3, 7]` in 8-layer 3:1 mode).
    """

    def __init__(self, num_layers: int, full_attn_layers: Sequence[int]) -> None:
        self.num_layers = num_layers
        self.transformer_layers: List[int] = list(full_attn_layers)
        self.key_cache: List[Optional[torch.Tensor]] = [None] * num_layers
        self.value_cache: List[Optional[torch.Tensor]] = [None] * num_layers
        self.recurrent_states: List[Optional[torch.Tensor]] = [None] * num_layers

    def get_seq_length(self, layer_idx: Optional[int] = None) -> int:
        if layer_idx is not None and self.key_cache[layer_idx] is not None:
            return int(self.key_cache[layer_idx].shape[2])  # type: ignore[union-attr]
        if self.transformer_layers:
            first = self.transformer_layers[0]
            if self.key_cache[first] is not None:
                return int(self.key_cache[first].shape[2])  # type: ignore[union-attr]
        return 0


class MiniDeltaNetAttention(nn.Module):
    """Genuine recurrent Gated DeltaNet attention sublayer (`linear_attn`).

    Intentionally uses `cache_params` parameter naming (matching HuggingFace
    `Qwen3_5GatedDeltaNet.forward`) so local unit tests exercise AST-compiled
    `keep_attn=True, keep_mlp=False` kwargs preservation.
    """

    def __init__(self, d_model: int, num_heads: int, layer_idx: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.layer_idx = layer_idx

        self.in_proj_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.in_proj_ba = nn.Linear(d_model, 2 * num_heads, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_params: Optional[MiniHybridCache] = None,
        cache_position: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        orig_dtype = hidden_states.dtype
        qkv = self.in_proj_qkv(hidden_states).float()
        q, k, v = qkv.chunk(3, dim=-1)
        q = F.normalize(q.view(bsz, seq_len, self.num_heads, self.head_dim), dim=-1)
        k = F.normalize(k.view(bsz, seq_len, self.num_heads, self.head_dim), dim=-1)
        v = v.view(bsz, seq_len, self.num_heads, self.head_dim)

        ba = self.in_proj_ba(hidden_states).float()
        beta_raw, decay_raw = ba.chunk(2, dim=-1)
        beta = torch.sigmoid(beta_raw)  # [B, T, H]
        decay = torch.sigmoid(decay_raw + 1.5)  # [B, T, H] in ~[0.8, 0.95]

        if cache_params is not None and cache_params.recurrent_states[self.layer_idx] is not None:
            state = cache_params.recurrent_states[self.layer_idx].clone()  # type: ignore[union-attr]
        else:
            state = torch.zeros(
                bsz,
                self.num_heads,
                self.head_dim,
                self.head_dim,
                device=hidden_states.device,
                dtype=torch.float32,
            )

        outs: List[torch.Tensor] = []
        scale = 1.0 / math.sqrt(self.head_dim)
        for t in range(seq_len):
            kt = k[:, t]  # [B, H, D]
            qt = q[:, t]
            vt = v[:, t]
            gt = decay[:, t].unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
            bt = beta[:, t].unsqueeze(-1)  # [B, H, 1]

            state = gt * state
            pred_v = torch.einsum("bhkd,bhk->bhd", state, kt)
            delta_v = bt * (vt - pred_v)
            state = state + torch.einsum("bhk,bhd->bhkd", kt, delta_v)
            ot = torch.einsum("bhkd,bhk->bhd", state, qt) * scale
            outs.append(ot)

        if cache_params is not None:
            cache_params.recurrent_states[self.layer_idx] = state.detach()

        merged = torch.stack(outs, dim=1).reshape(bsz, seq_len, self.d_model).to(orig_dtype)
        return self.out_proj(merged)


class MiniFullSelfAttention(nn.Module):
    """Causal Full-Attention sublayer (`self_attn`) with KV caching."""

    def __init__(self, d_model: int, num_heads: int, layer_idx: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.layer_idx = layer_idx

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_key_values: Optional[MiniHybridCache] = None,
        position_ids: Optional[torch.Tensor] = None,
        cache_position: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, None]:
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        if past_key_values is not None:
            prev_k = past_key_values.key_cache[self.layer_idx]
            prev_v = past_key_values.value_cache[self.layer_idx]
            if prev_k is not None and prev_v is not None:
                k = torch.cat([prev_k, k], dim=2)
                v = torch.cat([prev_v, v], dim=2)
            past_key_values.key_cache[self.layer_idx] = k.detach()
            past_key_values.value_cache[self.layer_idx] = v.detach()

        k_len = k.shape[2]
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        if seq_len > 1:
            offset = k_len - seq_len
            q_idx = torch.arange(offset, offset + seq_len, device=hidden_states.device).unsqueeze(1)
            k_idx = torch.arange(k_len, device=hidden_states.device).unsqueeze(0)
            causal = k_idx <= q_idx
            scores = scores.masked_fill(~causal.unsqueeze(0).unsqueeze(0), float("-inf"))
        probs = F.softmax(scores, dim=-1).to(v.dtype)
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(ctx), None


class MiniSwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MiniHybridDecoderLayer(nn.Module):
    """3:1 Hybrid Decoder Layer matching `Qwen3_5DecoderLayer`'s exact attribute &
    argument conventions (`linear_attn(cache_params=...)` vs `self_attn(past_key_values=...)`).
    """

    def __init__(self, d_model: int, d_mlp: int, num_heads: int, layer_idx: int, layer_type: str) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = layer_type
        self.input_layernorm = MiniRMSNorm(d_model)
        if layer_type == "full_attention":
            self.self_attn = MiniFullSelfAttention(d_model, num_heads, layer_idx)
        else:
            self.linear_attn = MiniDeltaNetAttention(d_model, num_heads, layer_idx)
        self.post_attention_layernorm = MiniRMSNorm(d_model)
        self.mlp = MiniSwiGLUMLP(d_model, d_mlp)

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_key_values: Optional[MiniHybridCache] = None,
        position_ids: Optional[torch.Tensor] = None,
        cache_position: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(
                hidden_states=hidden_states,
                cache_params=past_key_values,
                cache_position=cache_position,
                attention_mask=attention_mask,
            )
        else:
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                past_key_values=past_key_values,
                position_ids=position_ids,
                cache_position=cache_position,
                attention_mask=attention_mask,
            )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


@dataclass
class _MiniLMOutput:
    logits: torch.Tensor
    past_key_values: Optional[MiniHybridCache] = None


class MiniHybridBackbone(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, d_mlp: int, num_layers: int, num_heads: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_layers = num_layers
        self.full_attn_layers = [i for i in range(num_layers) if (i + 1) % 4 == 0]
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [
                MiniHybridDecoderLayer(
                    d_model=d_model,
                    d_mlp=d_mlp,
                    num_heads=num_heads,
                    layer_idx=i,
                    layer_type="full_attention" if (i + 1) % 4 == 0 else "linear_attention",
                )
                for i in range(num_layers)
            ]
        )
        self.norm = MiniRMSNorm(d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[MiniHybridCache] = None,
        position_ids: Optional[torch.Tensor] = None,
        cache_position: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[MiniHybridCache]]:
        if use_cache and past_key_values is None:
            past_key_values = MiniHybridCache(self.num_layers, self.full_attn_layers)
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(
                h,
                past_key_values=past_key_values,
                position_ids=position_ids,
                cache_position=cache_position,
            )
        return self.norm(h), past_key_values


class MiniQwen35HybridForCausalLM(nn.Module):
    """Miniature 8-layer 3:1 Gated DeltaNet / Full-Attention Causal LM for `--smoke-test`."""

    def __init__(
        self,
        vocab_size: int = 128,
        d_model: int = 64,
        d_mlp: int = 160,
        num_layers: int = 8,
        num_heads: int = 4,
        seed: int = 17,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.vocab_size = vocab_size
        self.model = MiniHybridBackbone(vocab_size, d_model, d_mlp, num_layers, num_heads)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # Tie input/output embeddings and specialize Full-Attention for exact copy/retrieval
        # vs MLPs for associative bigram mapping, while making late DeltaNet L5/L6 quieter
        # so smoke-test demonstrates clear, interpretable sublayer specialization.
        with torch.no_grad():
            nn.init.normal_(self.model.embed_tokens.weight, mean=0.0, std=0.12)
            self.lm_head.weight.copy_(self.model.embed_tokens.weight)
            for i, lay in enumerate(self.model.layers):
                if i in (5, 6):
                    # Quieter late DeltaNet layers -> natural early carving candidates
                    lay.linear_attn.out_proj.weight.mul_(0.08)
                if i in (3, 7):
                    # Boost Full-Attention copy/retrieval alignment
                    lay.self_attn.o_proj.weight.mul_(1.6)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[MiniHybridCache] = None,
        position_ids: Optional[torch.Tensor] = None,
        cache_position: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> _MiniLMOutput:
        h, pkv = self.model(
            input_ids=input_ids,
            past_key_values=past_key_values,
            position_ids=position_ids,
            cache_position=cache_position,
            use_cache=use_cache,
        )
        return _MiniLMOutput(logits=self.lm_head(h), past_key_values=pkv)


def build_smoke_corpora(
    model: MiniQwen35HybridForCausalLM,
    seq_len: int = 48,
    cal_batches: int = 10,
    eval_batches: int = 6,
    batch_size: int = 4,
) -> Dict[str, Dict[str, List[torch.Tensor]]]:
    """Generate structured synthetic Coding (repeated identifier copy) and Prose
    (smooth associative sequence) token batches drawn from the mini model's own
    distribution so gates learn genuine task-specific sublayer importance.
    """
    device = next(model.parameters()).device
    model.eval()

    def _sample_domain(seed_base: int, repeat_copy: bool, n_batches: int) -> List[torch.Tensor]:
        gen = torch.Generator(device="cpu").manual_seed(seed_base)
        batches: List[torch.Tensor] = []
        with torch.no_grad():
            for _ in range(n_batches):
                seq = torch.randint(4, model.vocab_size, (batch_size, 8), generator=gen).to(device)
                for step in range(seq_len - 8):
                    if repeat_copy and step % 6 in (3, 4, 5) and seq.shape[1] >= 10:
                        # Exact long-range identifier copy pattern (coding-like)
                        nxt = seq[:, step % 6].unsqueeze(1)
                    else:
                        logits = model(input_ids=seq, use_cache=False).logits[:, -1, :] / 0.7
                        probs = F.softmax(logits.float(), dim=-1).cpu()
                        nxt = torch.multinomial(probs, num_samples=1, generator=gen).to(device)
                    seq = torch.cat([seq, nxt], dim=1)
                batches.append(seq.cpu())
        return batches

    return {
        "prose": {
            "cal": _sample_domain(101, repeat_copy=False, n_batches=cal_batches),
            "eval": _sample_domain(202, repeat_copy=False, n_batches=eval_batches),
        },
        "coding": {
            "cal": _sample_domain(303, repeat_copy=True, n_batches=cal_batches),
            "eval": _sample_domain(404, repeat_copy=True, n_batches=eval_batches),
        },
    }


# ---------------------------------------------------------------------------
# 6. Real HuggingFace Qwen3.5 Model & Calibration / Evaluation Corpora
# ---------------------------------------------------------------------------


OFFLINE_PROSE_PASSAGES: Tuple[str, ...] = (
    "The history of oceanic navigation reflects centuries of astronomical observation, chronometer refinement, "
    "and coastal cartography. Early Mediterranean mariners relied on dead reckoning, wind roses, and lead-line "
    "soundings along continental shelves before magnetic compasses and astrolabes enabled open-water crossings.",
    "Temperate deciduous forests undergo pronounced seasonal carbon exchange driven by photoperiod cues, soil "
    "moisture gradients, and mycorrhizal nutrient cycling. Canopy closure in late spring shifts understory light "
    "spectra toward far-red wavelengths, favoring shade-tolerant herbaceous perennials and bryophytes.",
    "Classical thermodynamics emerged from nineteenth-century inquiries into steam engine efficiency, establishing "
    "conservation of energy and entropy production as universal constraints on macroscopic heat transfer, phase "
    "equilibria, and irreversible chemical reactions across closed and open systems.",
    "Medieval municipal guilds regulated apprenticeship standards, metallurgical assaying, textile dyeing, and "
    "bridge maintenance across European river towns. Surviving charter rolls preserve detailed price schedules "
    "for Baltic timber, Flemish wool, Venetian glass, and imported spices.",
)

OFFLINE_CODE_PASSAGES: Tuple[str, ...] = (
    "def shortest_weighted_path(adj: dict[int, list[tuple[int, float]]], src: int, dst: int) -> float:\n"
    "    import heapq\n"
    "    dist = {src: 0.0}\n"
    "    pq: list[tuple[float, int]] = [(0.0, src)]\n"
    "    while pq:\n"
    "        cost, node = heapq.heappop(pq)\n"
    "        if node == dst:\n"
    "            return cost\n"
    "        if cost > dist.get(node, float('inf')):\n"
    "            continue\n"
    "        for nxt, weight in adj.get(node, ()):\n"
    "            cand = cost + weight\n"
    "            if cand < dist.get(nxt, float('inf')):\n"
    "                dist[nxt] = cand\n"
    "                heapq.heappush(pq, (cand, nxt))\n"
    "    return float('inf')\n",
    "class FenwickTree:\n"
    "    def __init__(self, size: int) -> None:\n"
    "        self.size = size\n"
    "        self.tree = [0] * (size + 1)\n\n"
    "    def add(self, index: int, delta: int) -> None:\n"
    "        idx = index + 1\n"
    "        while idx <= self.size:\n"
    "            self.tree[idx] += delta\n"
    "            idx += idx & -idx\n\n"
    "    def prefix_sum(self, length: int) -> int:\n"
    "        idx = length\n"
    "        total = 0\n"
    "        while idx > 0:\n"
    "            total += self.tree[idx]\n"
    "            idx -= idx & -idx\n"
    "        return total\n",
)


def _pack_texts_to_batches(
    tokenizer: Any,
    texts: Sequence[str],
    seq_len: int,
    num_batches: int,
    batch_size: int,
    separator: str = "\n\n",
) -> List[torch.Tensor]:
    needed_tokens = num_batches * batch_size * seq_len
    token_buf: List[int] = []
    sep_ids = tokenizer.encode(separator, add_special_tokens=False)
    idx = 0
    while len(token_buf) < needed_tokens:
        txt = texts[idx % len(texts)].strip()
        if txt:
            token_buf.extend(tokenizer.encode(txt, add_special_tokens=False))
            token_buf.extend(sep_ids)
        idx += 1
        if idx > max(len(texts) * 20, 10000) and not token_buf:
            raise RuntimeError("Failed to tokenize non-empty corpus")

    flat = torch.tensor(token_buf[:needed_tokens], dtype=torch.long)
    blocks = flat.view(num_batches, batch_size, seq_len)
    return [blocks[i].clone() for i in range(num_batches)]


def load_real_corpora(
    tokenizer: Any,
    seq_len: int = 512,
    cal_batches: int = 32,
    eval_batches: int = 16,
    batch_size: int = 2,
    offline: bool = False,
) -> Tuple[Dict[str, Dict[str, List[torch.Tensor]]], Dict[str, str]]:
    """Load strictly disjoint Prose (`wikitext-2-raw-v1` train vs test) and Coding
    (`mbpp` train+validation vs `mbpp` test + `openai_humaneval` test) packed token blocks.
    """
    prose_cal_texts: List[str] = []
    prose_eval_texts: List[str] = []
    code_cal_texts: List[str] = []
    code_eval_texts: List[str] = []
    sources: Dict[str, str] = {}

    if not offline:
        try:
            from datasets import load_dataset  # type: ignore

            wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
            wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
            prose_cal_texts = [t for t in wt_train["text"] if len(t.strip()) >= 120]
            prose_eval_texts = [t for t in wt_test["text"] if len(t.strip()) >= 120]
            sources["prose"] = "Salesforce/wikitext (wikitext-2-raw-v1: train -> cal, test -> eval)"
        except Exception as exc:
            sources["prose"] = f"offline_prose_fallback ({type(exc).__name__})"

        try:
            from datasets import load_dataset  # type: ignore

            mbpp_train = load_dataset("google-research-datasets/mbpp", "full", split="train")
            mbpp_val = load_dataset("google-research-datasets/mbpp", "full", split="validation")
            mbpp_test = load_dataset("google-research-datasets/mbpp", "full", split="test")

            def _fmt_mbpp(row: Dict[str, Any]) -> str:
                tests = "\n".join(row.get("test_list", [])[:3])
                return f"# {row.get('text', '').strip()}\n{row.get('code', '').strip()}\n\n{tests}"

            code_cal_texts = [_fmt_mbpp(r) for r in mbpp_train] + [_fmt_mbpp(r) for r in mbpp_val]
            code_eval_texts = [_fmt_mbpp(r) for r in mbpp_test]

            try:
                he_test = load_dataset("openai/openai_humaneval", split="test")
                for r in he_test:
                    code_eval_texts.append(
                        f"{r.get('prompt', '')}{r.get('canonical_solution', '')}\n"
                    )
                sources["coding"] = (
                    "google-research-datasets/mbpp (train+val -> cal, test -> eval) + openai/openai_humaneval (test -> eval)"
                )
            except Exception:
                sources["coding"] = "google-research-datasets/mbpp (train+val -> cal, test -> eval)"
        except Exception as exc:
            sources["coding"] = f"offline_code_fallback ({type(exc).__name__})"

    if not prose_cal_texts or not prose_eval_texts:
        prose_cal_texts = list(OFFLINE_PROSE_PASSAGES[:2])
        prose_eval_texts = list(OFFLINE_PROSE_PASSAGES[2:])
        sources.setdefault("prose", "offline_prose_fallback")

    if not code_cal_texts or not code_eval_texts:
        code_cal_texts = [OFFLINE_CODE_PASSAGES[0]]
        code_eval_texts = [OFFLINE_CODE_PASSAGES[1]]
        sources.setdefault("coding", "offline_code_fallback")

    corpora = {
        "prose": {
            "cal": _pack_texts_to_batches(tokenizer, prose_cal_texts, seq_len, cal_batches, batch_size),
            "eval": _pack_texts_to_batches(tokenizer, prose_eval_texts, seq_len, eval_batches, batch_size),
        },
        "coding": {
            "cal": _pack_texts_to_batches(tokenizer, code_cal_texts, seq_len, cal_batches, batch_size),
            "eval": _pack_texts_to_batches(tokenizer, code_eval_texts, seq_len, eval_batches, batch_size),
        },
    }
    return corpora, sources


def load_qwen35_model(
    model_id: str,
    device: torch.device,
    dtype_str: str = "auto",
    quantization: str = "none",
) -> Tuple[nn.Module, Any, str]:
    """Load `Qwen/Qwen3.5-4B` (`Qwen3_5ForConditionalGeneration`), immediately drop the
    unused vision tower (`model.model.visual = None`), and place on target device.
    """
    from transformers import AutoTokenizer  # type: ignore

    if device.type == "mps":
        os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

    if dtype_str == "auto":
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            torch_dtype = torch.bfloat16
            resolved_dtype = "bfloat16"
        elif device.type in ("cuda", "mps"):
            torch_dtype = torch.float16
            resolved_dtype = "float16"
        else:
            torch_dtype = torch.float32
            resolved_dtype = "float32"
    else:
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        torch_dtype = dtype_map[dtype_str]
        resolved_dtype = str(torch_dtype).split(".")[-1]

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    load_kwargs: Dict[str, Any] = {}
    if quantization == "4bit" and device.type == "cuda":
        from transformers import BitsAndBytesConfig  # type: ignore

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["dtype"] = torch_dtype
        if device.type in ("cuda", "mps"):
            load_kwargs["device_map"] = str(device)

    try:
        from transformers import Qwen3_5ForConditionalGeneration  # type: ignore

        model = Qwen3_5ForConditionalGeneration.from_pretrained(model_id, **load_kwargs).eval()
    except Exception:
        from transformers import AutoModelForCausalLM  # type: ignore

        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs).eval()

    # Strip unused multimodal vision tower immediately to free ~1.2 GB VRAM
    if hasattr(model, "model") and hasattr(model.model, "visual"):
        model.model.visual = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if quantization != "4bit" and device.type == "cpu":
        model.to(device)

    return model, tokenizer, resolved_dtype


# ---------------------------------------------------------------------------
# 7. Full Experiment Orchestration & Markdown / JSON Reporting
# ---------------------------------------------------------------------------


def run_carving_experiment(
    args: argparse.Namespace,
    preloaded: Optional[Tuple[nn.Module, Any, str]] = None,
) -> Dict[str, Any]:
    orx_enabled = bool(args.orx or os.environ.get("ORX_RUN") == "1")

    if args.smoke_test:
        device = torch.device("cpu")
        model: nn.Module = MiniQwen35HybridForCausalLM(
            vocab_size=128,
            d_model=64,
            d_mlp=160,
            num_layers=8,
            num_heads=4,
            seed=args.seed,
        ).to(device)
        resolved_dtype = "float32"
        model_id = "synthetic/MiniQwen35-3to1-Hybrid-8L"
        seq_len = 48
        corpora = build_smoke_corpora(
            model,  # type: ignore[arg-type]
            seq_len=seq_len,
            cal_batches=10,
            eval_batches=6,
            batch_size=4,
        )
        corpus_sources = {
            "prose": "synthetic_associative_prose",
            "coding": "synthetic_exact_copy_code",
        }
        steps = args.steps if args.steps is not None else 24
        prompt_len = 24
        decode_new_tokens = 16
        decode_batches = [1, 4]
        bench_warmup, bench_iters = 1, 2
    else:
        if args.device == "auto":
            if torch.cuda.is_available():
                device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = torch.device("mps")
            else:
                device = torch.device("cpu")
        else:
            device = torch.device(args.device)

        model_id = args.model
        if preloaded is not None:
            model, tokenizer, resolved_dtype = preloaded
        else:
            model, tokenizer, resolved_dtype = load_qwen35_model(
                model_id=model_id,
                device=device,
                dtype_str=args.dtype,
                quantization=args.quantization,
            )
        seq_len = args.seq_len
        corpora, corpus_sources = load_real_corpora(
            tokenizer=tokenizer,
            seq_len=seq_len,
            cal_batches=args.cal_batches,
            eval_batches=args.eval_batches,
            batch_size=args.batch_size,
            offline=args.offline,
        )
        steps = args.steps if args.steps is not None else 60
        prompt_len = args.prompt_len
        decode_new_tokens = args.decode_tokens
        decode_batches = [int(x) for x in args.decode_batches.split(",") if x.strip()]
        bench_warmup = args.bench_warmup
        bench_iters = args.bench_iters

    hw = detect_hardware(device)
    prune_ratios = [float(x) for x in args.prune_ratios.split(",") if x.strip()]
    domains = ["prose", "coding"]

    emit_orx(
        orx_enabled,
        {
            "plan": [
                {"id": "dense_baseline", "label": "Dense Baseline PPL & Decode Throughput", "unit": "evals", "of": 2 + len(decode_batches)},
                {"id": "carving_sweep", "label": "Sublayer Gate Carving & Parity Gate", "unit": "configs", "of": len(domains) * len(prune_ratios)},
                {"id": "null_controls", "label": "Random Carving Null Controls", "unit": "controls", "of": len(prune_ratios)},
            ]
        },
    )

    carver = HybridModelCarver(model)
    total_lm_params = sum(p.numel() for p in model.parameters())

    # Prompt slice for decode throughput benchmarking
    prompt_1d = corpora["prose"]["eval"][0][0, :prompt_len].contiguous()

    # --- Stage 1: Dense Uncarved Baseline ---
    dense_prose = evaluate_perplexity(model, corpora["prose"]["eval"], device)
    emit_orx(orx_enabled, {"p": {"stage": "dense_baseline", "done": 1}})
    dense_code = evaluate_perplexity(model, corpora["coding"]["eval"], device)
    emit_orx(orx_enabled, {"p": {"stage": "dense_baseline", "done": 2}})

    # Verify all-gates=1.0 exact equivalence before any training
    probe_batch = corpora["prose"]["eval"][0]
    with torch.no_grad():
        raw_dense_logits = model(input_ids=probe_batch[:1, :32].to(device), use_cache=False).logits.float()
        carver.wrap_sublayers(init_gate=1.0)
        gated_one_logits = model(input_ids=probe_batch[:1, :32].to(device), use_cache=False).logits.float()
        gate_one_max_err = float((raw_dense_logits - gated_one_logits).abs().max().item())
        carver.unwrap_sublayers()
    if gate_one_max_err > 1e-6:
        raise RuntimeError(f"All-gates=1.0 equivalence failed: max_abs_err={gate_one_max_err:.3e}")

    dense_decode: Dict[str, Dict[str, float]] = {}
    for idx_b, bsz in enumerate(decode_batches):
        res_d = benchmark_decode_throughput(
            model=model,
            prompt_ids_1d=prompt_1d,
            batch_size=bsz,
            new_tokens=decode_new_tokens,
            device=device,
            keep_attn_by_layer=None,
            warmup=bench_warmup,
            iters=bench_iters,
        )
        dense_decode[f"B{bsz}"] = res_d
        emit_orx(orx_enabled, {"p": {"stage": "dense_baseline", "done": 3 + idx_b}})

    # --- Stage 2: Model Carving Sparsity Sweep across Prose vs Coding Calibration ---
    runs: List[Dict[str, Any]] = []
    worst_parity_err = 0.0
    sweep_done = 0

    for domain in domains:
        for ratio_idx, ratio in enumerate(prune_ratios):
            run_seed = args.seed + (0 if domain == "prose" else 100) + ratio_idx * 13
            train_info = carver.train_carving_gates(
                calibration_batches=corpora[domain]["cal"],
                target_prune=ratio,
                steps=steps,
                seed=run_seed,
            )
            keep_mask = train_info["keep_mask"]
            survival = carver.compute_survival_breakdown(keep_mask)

            # Benchmark gated-only B=1 decode BEFORE physical removal (at middle ratio 20%)
            # to isolate physical excision speedup vs zero-multiplied gate execution
            carver.set_gate_vector([1.0 if k else 0.0 for k in keep_mask], binary_mode=True)
            gated_only_b1 = benchmark_decode_throughput(
                model=model,
                prompt_ids_1d=prompt_1d,
                batch_size=decode_batches[0],
                new_tokens=decode_new_tokens,
                device=device,
                keep_attn_by_layer=None,
                warmup=1,
                iters=max(1, bench_iters - 1),
            )

            # Verify strict numerical parity and switch to physically carved model
            parity = verify_physical_carving_parity(
                carver=carver,
                keep_mask=keep_mask,
                probe_ids=corpora[domain]["eval"][0],
                decode_check_tokens=8,
            )
            worst_parity_err = max(worst_parity_err, parity["prefill_max_abs_logit_err"])
            emit_orx(
                orx_enabled,
                {
                    "cell": {
                        "id": f"{domain}_{int(round(ratio * 100))}pct",
                        "status": "pass" if parity["passed"] else "fail",
                    }
                },
            )

            # Evaluate held-out Perplexity on BOTH Prose and Coding (in-domain + cross-domain!)
            eval_prose = evaluate_perplexity(model, corpora["prose"]["eval"], device)
            eval_code = evaluate_perplexity(model, corpora["coding"]["eval"], device)

            # Measure physically carved decode throughput across batch sizes
            keep_attn_layers = [bool(keep_mask[2 * i]) for i in range(carver.num_layers)]
            carved_decode: Dict[str, Dict[str, float]] = {}
            for bsz in decode_batches:
                d_res = benchmark_decode_throughput(
                    model=model,
                    prompt_ids_1d=prompt_1d,
                    batch_size=bsz,
                    new_tokens=decode_new_tokens,
                    device=device,
                    keep_attn_by_layer=keep_attn_layers,
                    warmup=bench_warmup,
                    iters=bench_iters,
                )
                base_tps = dense_decode[f"B{bsz}"]["decode_tok_per_s"]
                d_res["speedup_vs_dense_x"] = round(d_res["decode_tok_per_s"] / max(1e-9, base_tps), 4)
                base_prefill = dense_decode[f"B{bsz}"]["prefill_tok_per_s"]
                d_res["prefill_speedup_x"] = round(
                    d_res["prefill_tok_per_s"] / max(1e-9, base_prefill), 4
                )
                carved_decode[f"B{bsz}"] = d_res

            b_primary = f"B{decode_batches[0]}"
            gated_speedup_b1 = round(
                gated_only_b1["decode_tok_per_s"] / max(1e-9, dense_decode[b_primary]["decode_tok_per_s"]),
                4,
            )

            # Restore dense model cleanly for next run
            carver.restore_dense()

            cfg_label = f"{domain}:{int(round(ratio * 100))}%"
            emit_orx(
                orx_enabled,
                {
                    "bar": {
                        "config": cfg_label,
                        "decode_speedup_x": carved_decode[b_primary]["speedup_vs_dense_x"],
                    }
                },
            )
            sweep_done += 1
            emit_orx(orx_enabled, {"p": {"stage": "carving_sweep", "done": sweep_done}})

            runs.append(
                {
                    "calibration_domain": domain,
                    "target_prune": ratio,
                    "label": cfg_label,
                    "train": {
                        "steps": train_info["steps"],
                        "train_time_s": train_info["train_time_s"],
                        "step0_ce_loss": train_info["step0_ce_loss"],
                        "final_lambda": train_info["final_lambda"],
                        "loss_trace": train_info["loss_trace"],
                        "carving_order": train_info["carving_order"],
                        "step0_sensitivities": train_info["step0_sensitivities"],
                        "pre_snap_gates": train_info["pre_snap_gates"],
                    },
                    "survival": survival,
                    "parity_gate": parity,
                    "eval": {
                        "prose": {
                            **eval_prose,
                            "ppl_ratio_vs_dense": round(eval_prose["ppl"] / dense_prose["ppl"], 4),
                        },
                        "coding": {
                            **eval_code,
                            "ppl_ratio_vs_dense": round(eval_code["ppl"] / dense_code["ppl"], 4),
                        },
                    },
                    "throughput": {
                        "physically_carved": carved_decode,
                        "gated_unexcised_b1": {
                            **gated_only_b1,
                            "speedup_vs_dense_x": gated_speedup_b1,
                        },
                    },
                    "active_lm_params": total_lm_params - survival["sublayer_params_carved"],
                    "total_lm_param_reduction_pct": round(
                        100.0 * survival["sublayer_params_carved"] / max(1, total_lm_params), 2
                    ),
                }
            )

    # --- Stage 3: Matched Random-Carving Null Controls ---
    null_controls: List[Dict[str, Any]] = []
    total_u = len(carver.specs)
    for idx_r, ratio in enumerate(prune_ratios):
        k_carve = int(round(ratio * total_u))
        prose_ppls: List[float] = []
        code_ppls: List[float] = []
        for s_offset in range(2):
            rng_null = random.Random(9000 + idx_r * 31 + s_offset)
            dropped = set(rng_null.sample(range(total_u), k=k_carve))
            mask = [u not in dropped for u in range(total_u)]
            carver.apply_physical_carving(mask)
            prose_ppls.append(evaluate_perplexity(model, corpora["prose"]["eval"], device)["ppl"])
            code_ppls.append(evaluate_perplexity(model, corpora["coding"]["eval"], device)["ppl"])
            carver.restore_dense()

        null_controls.append(
            {
                "target_prune": ratio,
                "carved_sublayers_count": k_carve,
                "random_prose_ppl_mean": round(sum(prose_ppls) / len(prose_ppls), 4),
                "random_coding_ppl_mean": round(sum(code_ppls) / len(code_ppls), 4),
            }
        )
        emit_orx(orx_enabled, {"p": {"stage": "null_controls", "done": idx_r + 1}})

    # Top-level summary metrics for OpenResearch dashboard
    b1_key = f"B{decode_batches[0]}"
    by_key = {(r["calibration_domain"], round(r["target_prune"], 2)): r for r in runs}
    mid_ratio = round(prune_ratios[min(1, len(prune_ratios) - 1)], 2)
    hi_ratio = round(prune_ratios[-1], 2)
    code_mid = by_key.get(("coding", mid_ratio), runs[0])
    code_hi = by_key.get(("coding", hi_ratio), runs[-1])

    best_speedup = max(r["throughput"]["physically_carved"][b1_key]["speedup_vs_dense_x"] for r in runs)
    metrics = {
        "dense_prose_ppl": dense_prose["ppl"],
        "dense_code_ppl": dense_code["ppl"],
        "dense_decode_b1_tok_s": dense_decode[b1_key]["decode_tok_per_s"],
        "pareto_20pct_speedup_x": code_mid["throughput"]["physically_carved"][b1_key]["speedup_vs_dense_x"],
        "pareto_30pct_speedup_x": code_hi["throughput"]["physically_carved"][b1_key]["speedup_vs_dense_x"],
        "pareto_best_speedup_x": best_speedup,
        "full_attn_survival_code_20": round(
            100.0 * code_mid["survival"]["by_category"]["Full_attn"]["survival_rate"], 1
        ),
        "deltanet_attn_survival_code_20": round(
            100.0 * code_mid["survival"]["by_category"]["DeltaNet_attn"]["survival_rate"], 1
        ),
        "parity_max_abs_err": worst_parity_err,
    }
    emit_orx(orx_enabled, {"m": metrics})

    sublayer_arch_summary = {
        c: {
            "count": sum(1 for s in carver.specs if s.category == c),
            "params_per_sublayer": next((s.num_params for s in carver.specs if s.category == c), 0),
            "total_params": sum(s.num_params for s in carver.specs if s.category == c),
        }
        for c in SUBLAYER_CATEGORIES
    }

    receipt: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": "smoke_test" if args.smoke_test else "live_model",
        "model_id": model_id,
        "dtype": resolved_dtype,
        "quantization": args.quantization,
        "hardware": hw,
        "architecture": {
            "num_layers": carver.num_layers,
            "total_sublayers": len(carver.specs),
            "trainable_gate_scalars": len(carver.specs),
            "trainable_gate_bytes": len(carver.specs) * 4,
            "total_lm_params": total_lm_params,
            "full_attention_layers": [
                s.layer_idx for s in carver.specs if s.category == "Full_attn"
            ],
            "linear_attention_layers": [
                s.layer_idx for s in carver.specs if s.category == "DeltaNet_attn"
            ],
            "sublayer_families": sublayer_arch_summary,
            "all_gates_one_max_abs_err": gate_one_max_err,
        },
        "config": {
            "seq_len": seq_len,
            "steps_per_run": steps,
            "prune_ratios": prune_ratios,
            "decode_batches": decode_batches,
            "prompt_len": prompt_len,
            "decode_new_tokens": decode_new_tokens,
            "corpus_sources": corpus_sources,
        },
        "dense_baseline": {
            "prose": dense_prose,
            "coding": dense_code,
            "decode": dense_decode,
        },
        "carving_runs": runs,
        "random_null_controls": null_controls,
        "metrics": metrics,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print_markdown_summary(receipt, out_path)
    return receipt


def print_markdown_summary(receipt: Dict[str, Any], out_path: Path) -> None:
    hw = receipt["hardware"]
    arch = receipt["architecture"]
    dense = receipt["dense_baseline"]
    decode_keys = list(dense["decode"].keys())
    b1 = decode_keys[0]
    b_hi = decode_keys[-1]

    fams = arch["sublayer_families"]
    n_dn = fams["DeltaNet_attn"]["count"]
    n_fa = fams["Full_attn"]["count"]
    n_mlp = fams["DeltaNet_MLP"]["count"] + fams["Full_MLP"]["count"]

    print(f"\n## Model Carving Summary — `{receipt['model_id']}` ({hw['device_name']}, `{receipt['dtype']}`)\n")
    print(
        f"- **Sublayers:** `{arch['total_sublayers']}` (`{n_dn}` DeltaNet attn, `{n_fa}` Full attn, `{n_mlp}` SwiGLU MLPs across {arch['num_layers']}L) | "
        f"**Trainable Gate Footprint:** `{arch['trainable_gate_scalars']} scalars ({arch['trainable_gate_bytes']} B)` | "
        f"**Dense Equivalence (`g=1`):** `max_abs_err = {arch['all_gates_one_max_abs_err']:.2e}`"
    )
    print(
        f"- **Dense Baseline:** Prose PPL = `{dense['prose']['ppl']:.2f}` | "
        f"Coding PPL = `{dense['coding']['ppl']:.2f}` | "
        f"Decode `{b1}` = `{dense['decode'][b1]['decode_tok_per_s']:.1f} tok/s` | "
        f"Decode `{b_hi}` = `{dense['decode'][b_hi]['decode_tok_per_s']:.1f} tok/s`\n"
    )

    print("### 1. Sublayer Survival Breakdown (`DeltaNet` vs `Full-Attn` vs `MLP`)")
    print(
        "| Calib | Target | Carved | `DeltaNet_attn` Surv | `Full_attn` Surv | `DeltaNet_MLP` Surv | `Full_MLP` Surv | Params Cut |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in receipt["carving_runs"]:
        s = r["survival"]
        bc = s["by_category"]
        print(
            f"| `{r['calibration_domain']}` | {int(round(r['target_prune'] * 100))}% | "
            f"{s['carved_sublayers_count']}/{s['total_sublayers']} | "
            f"{bc['DeltaNet_attn']['kept']}/{bc['DeltaNet_attn']['total']} (**{100 * bc['DeltaNet_attn']['survival_rate']:.1f}%**) | "
            f"{bc['Full_attn']['kept']}/{bc['Full_attn']['total']} (**{100 * bc['Full_attn']['survival_rate']:.1f}%**) | "
            f"{bc['DeltaNet_MLP']['kept']}/{bc['DeltaNet_MLP']['total']} (**{100 * bc['DeltaNet_MLP']['survival_rate']:.1f}%**) | "
            f"{bc['Full_MLP']['kept']}/{bc['Full_MLP']['total']} (**{100 * bc['Full_MLP']['survival_rate']:.1f}%**) | "
            f"-{r['total_lm_param_reduction_pct']:.1f}% |"
        )

    null_by_r = {round(n["target_prune"], 2): n for n in receipt["random_null_controls"]}
    print("\n### 2. Perplexity vs. Physical Decode Speedup Pareto Curve")
    print(
        f"| Calib | Pruned | Prose PPL (Rand Null) | Code PPL (Rand Null) | `{b1}` Carved `tok/s` (Speedup) | `{b_hi}` Carved `tok/s` (Speedup) | Parity Err |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in receipt["carving_runs"]:
        nl = null_by_r.get(round(r["target_prune"], 2), {})
        tp_b1 = r["throughput"]["physically_carved"][b1]
        tp_hi = r["throughput"]["physically_carved"][b_hi]
        print(
            f"| `{r['calibration_domain']}` | {int(round(r['target_prune'] * 100))}% | "
            f"**{r['eval']['prose']['ppl']:.2f}** ({nl.get('random_prose_ppl_mean', 0):.1f}) | "
            f"**{r['eval']['coding']['ppl']:.2f}** ({nl.get('random_coding_ppl_mean', 0):.1f}) | "
            f"**{tp_b1['decode_tok_per_s']:.1f}** (**{tp_b1['speedup_vs_dense_x']:.2f}×**) | "
            f"**{tp_hi['decode_tok_per_s']:.1f}** (**{tp_hi['speedup_vs_dense_x']:.2f}×**) | "
            f"`{r['parity_gate']['prefill_max_abs_logit_err']:.2e}` |"
        )
    print(f"\nSaved receipt to `{out_path}`")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Model Carving on Qwen3.5 3:1 Hybrid Architecture")
    p.add_argument("--model", default="Qwen/Qwen3.5-4B", help="HuggingFace model ID")
    p.add_argument("--device", default="auto", help="auto, cuda, mps, or cpu")
    p.add_argument("--dtype", default="auto", help="auto, bfloat16, float16, or float32")
    p.add_argument("--quantization", default="none", choices=["none", "4bit"])
    p.add_argument("--prune-ratios", default="0.10,0.20,0.30", help="Comma-separated sublayer prune targets")
    p.add_argument("--steps", type=int, default=None, help="Gate optimization steps per target")
    p.add_argument("--seq-len", type=int, default=512, help="Calibration & eval token block length")
    p.add_argument("--batch-size", type=int, default=2, help="Microbatch size for calibration/eval")
    p.add_argument("--cal-batches", type=int, default=32, help="Number of calibration batches")
    p.add_argument("--eval-batches", type=int, default=16, help="Number of held-out eval batches")
    p.add_argument("--prompt-len", type=int, default=128, help="Decode benchmark prompt length")
    p.add_argument("--decode-tokens", type=int, default=64, help="Decode benchmark generated tokens")
    p.add_argument("--decode-batches", default="1,8", help="Comma-separated decode batch sizes")
    p.add_argument("--bench-warmup", type=int, default=1)
    p.add_argument("--bench-iters", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--offline", action="store_true", help="Use built-in offline corpora")
    p.add_argument("--smoke-test", action="store_true", help="Run fast zero-download 3:1 hybrid CPU test")
    p.add_argument("--orx", action="store_true", help="Emit ::orx:: JSON telemetry lines")
    p.add_argument("--out", default="results/cuda_carving_results.json", help="Output JSON receipt path")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_carving_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
