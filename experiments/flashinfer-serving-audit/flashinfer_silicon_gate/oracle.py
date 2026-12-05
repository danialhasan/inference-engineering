"""Analytical and non-finite-safe reference oracles and serving-layout tensor builders."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

try:
    import torch
    _no_grad = torch.no_grad()
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _no_grad = lambda fn: fn  # noqa: E731


def shared_nonfinite_error_stats(
    output: torch.Tensor,
    reference: torch.Tensor,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    required_matched_ratio: float = 1.0,
) -> Dict[str, Any]:
    """Compare output vs reference while matching shared same-sign infinities and rejecting NaNs."""
    if tuple(output.shape) != tuple(reference.shape):
        return {
            "passed": False,
            "reason": f"shape_mismatch: {tuple(output.shape)} != {tuple(reference.shape)}",
            "max_abs": float("inf"),
            "max_rel": float("inf"),
            "matched_ratio": 0.0,
            "shared_inf_count": 0,
        }
    if output.dtype != reference.dtype:
        return {
            "passed": False,
            "reason": f"dtype_mismatch: {output.dtype} != {reference.dtype}",
            "max_abs": float("inf"),
            "max_rel": float("inf"),
            "matched_ratio": 0.0,
            "shared_inf_count": 0,
        }

    x = output.to(torch.float32)
    y = reference.to(torch.float32)

    if torch.isnan(y).any().item():
        return {
            "passed": False,
            "reason": "reference_contains_nan",
            "max_abs": float("nan"),
            "max_rel": float("nan"),
            "matched_ratio": 0.0,
            "shared_inf_count": 0,
        }
    if torch.isnan(x).any().item():
        return {
            "passed": False,
            "reason": "output_contains_nan",
            "max_abs": float("nan"),
            "max_rel": float("nan"),
            "matched_ratio": 0.0,
            "shared_inf_count": 0,
        }

    shared_inf = torch.isinf(x) & torch.isinf(y) & (torch.signbit(x) == torch.signbit(y))
    finite_both = torch.isfinite(x) & torch.isfinite(y)
    bad_nonfinite = (~shared_inf) & (~finite_both)

    total = x.numel()
    if total == 0:
        return {
            "passed": True,
            "reason": "ok_empty",
            "max_abs": 0.0,
            "max_rel": 0.0,
            "matched_ratio": 1.0,
            "shared_inf_count": 0,
        }

    eps = 1e-8
    abs_err = torch.zeros_like(x)
    rel_err = torch.zeros_like(x)
    if finite_both.any().item():
        abs_err[finite_both] = torch.abs(x[finite_both] - y[finite_both])
        rel_err[finite_both] = abs_err[finite_both] / (torch.abs(y[finite_both]) + eps)

    exceeds = bad_nonfinite | (finite_both & (abs_err > atol) & (rel_err > rtol))
    exceeds_cnt = int(exceeds.sum().item())
    matched_ratio = max(0.0, min(1.0, 1.0 - exceeds_cnt / float(total)))
    max_abs = float(abs_err[finite_both].max().item()) if finite_both.any().item() else 0.0
    max_rel = float(rel_err[finite_both].max().item()) if finite_both.any().item() else 0.0
    if bad_nonfinite.any().item():
        max_abs = float("inf")
        max_rel = float("inf")

    passed = matched_ratio >= required_matched_ratio and not bad_nonfinite.any().item()
    reason = (
        "ok"
        if passed
        else (
            "nonfinite_mismatch"
            if bad_nonfinite.any().item()
            else f"numerical_mismatch(matched={matched_ratio:.6f})"
        )
    )
    return {
        "passed": passed,
        "reason": reason,
        "max_abs": max_abs,
        "max_rel": max_rel,
        "matched_ratio": matched_ratio,
        "exceeds_count": exceeds_cnt,
        "total_elements": total,
        "shared_inf_count": int(shared_inf.sum().item()),
    }


@_no_grad
def analytical_causal_prefill_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    sm_scale: float,
    *,
    is_paged: bool = False,
    kv_indices: Optional[torch.Tensor] = None,
    q_pe: Optional[torch.Tensor] = None,
    kpe_cache: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 analytical causal prefill oracle with NaN-free all-masked rows (out=0, lse=-inf).

    Fixes the upstream FlashInfer-Bench official prefill reference bug where causal rows with
    zero unmasked keys (e.g., delta = num_kv - num_q < 0) emit NaN in `out` via softmax(-inf).
    Supports GQA ragged, GQA paged (page_size=1), and MLA paged (page_size=1).
    """
    is_mla = q_pe is not None and kpe_cache is not None
    total_q, h_q, d_v = q.shape
    out = torch.zeros((total_q, h_q, d_v), dtype=q.dtype, device=q.device)
    lse = torch.full((total_q, h_q), float("-inf"), dtype=torch.float32, device=q.device)
    bsz = int(qo_indptr.shape[0]) - 1
    inv_ln2 = 1.0 / math.log(2.0)

    for b in range(bsz):
        qs, qe = int(qo_indptr[b].item()), int(qo_indptr[b + 1].item())
        ks, ke = int(kv_indptr[b].item()), int(kv_indptr[b + 1].item())
        if qs >= qe or ks >= ke:
            continue
        nq = qe - qs
        nk = ke - ks
        delta = nk - nq

        q_idx = torch.arange(nq, device=q.device)[:, None]
        k_idx = torch.arange(nk, device=q.device)[None, :]
        valid_mask = k_idx <= (q_idx + delta)  # [nq, nk]
        row_has_key = valid_mask.any(dim=-1)  # [nq]

        if is_mla:
            assert kv_indices is not None and q_pe is not None and kpe_cache is not None
            pids = kv_indices[ks:ke].to(torch.long)
            ckv_b = k[pids].squeeze(1).float()  # [nk, d_ckv]
            kpe_b = kpe_cache[pids].squeeze(1).float()  # [nk, d_kpe]
            qn_b = q[qs:qe].float()  # [nq, h_q, d_ckv]
            qp_b = q_pe[qs:qe].float()  # [nq, h_q, d_kpe]
            logits = (
                torch.einsum("qhd,kd->hqk", qn_b, ckv_b)
                + torch.einsum("qhd,kd->hqk", qp_b, kpe_b)
            ) * float(sm_scale)
            vb = ckv_b[:, None, :].expand(nk, h_q, d_v)
        else:
            if is_paged:
                assert kv_indices is not None
                pids = kv_indices[ks:ke].to(torch.long)
                kb_raw = k[pids].squeeze(1).float()  # [nk, h_kv, d]
                vb_raw = v[pids].squeeze(1).float()
            else:
                kb_raw = k[ks:ke].float()
                vb_raw = v[ks:ke].float()
            gqa = h_q // kb_raw.shape[1]
            kb = kb_raw.repeat_interleave(gqa, dim=1)
            vb = vb_raw.repeat_interleave(gqa, dim=1)
            qb = q[qs:qe].float()
            logits = torch.einsum("qhd,khd->hqk", qb, kb) * float(sm_scale)

        if not row_has_key.any().item():
            # Entire sequence is masked -> out stays 0.0 and lse stays -inf
            continue

        # Compute softmax strictly on rows with >= 1 unmasked key so (-inf) - (-inf) never happens
        active_rows = torch.nonzero(row_has_key, as_tuple=False).squeeze(-1)
        lg_act = logits[:, active_rows, :]  # [h_q, n_act, nk]
        m_act = valid_mask[active_rows, :]  # [n_act, nk]
        lg_act = lg_act.masked_fill(~m_act[None, :, :], float("-inf"))
        m_max = lg_act.max(dim=-1, keepdim=True).values
        ex = torch.exp(lg_act - m_max)
        ex = ex.masked_fill(~m_act[None, :, :], 0.0)
        denom = ex.sum(dim=-1, keepdim=True)
        probs = ex / denom
        o_act = torch.einsum("hqk,khd->qhd", probs, vb)
        lse_act = ((m_max.squeeze(-1) + torch.log(denom.squeeze(-1))) * inv_ln2).transpose(0, 1)

        out[qs + active_rows] = o_act.to(q.dtype)
        lse[qs + active_rows] = lse_act

    return out, lse


def make_noncontiguous_view(
    k_cache: torch.Tensor, v_cache: Optional[torch.Tensor], mode: str
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Construct realistic serving non-contiguous views (5D packed KV, HND permute, strided 2D)."""
    if mode == "5d_nhd":
        assert v_cache is not None and k_cache.dim() == 4 and v_cache.dim() == 4
        p, s, h, d = k_cache.shape
        buf = torch.empty((p, 2, s, h, d), dtype=k_cache.dtype, device=k_cache.device)
        buf[:, 0].copy_(k_cache)
        buf[:, 1].copy_(v_cache)
        return buf[:, 0], buf[:, 1]
    if mode == "hnd":
        assert v_cache is not None and k_cache.dim() == 4 and v_cache.dim() == 4
        p, s, h, d = k_cache.shape
        buf = torch.empty((p, 2, h, s, d), dtype=k_cache.dtype, device=k_cache.device)
        buf[:, 0].copy_(k_cache.permute(0, 2, 1, 3))
        buf[:, 1].copy_(v_cache.permute(0, 2, 1, 3))
        return buf[:, 0].permute(0, 2, 1, 3), buf[:, 1].permute(0, 2, 1, 3)
    if mode == "ragged_hnd":
        assert v_cache is not None and k_cache.dim() == 3 and v_cache.dim() == 3
        k_hnd = k_cache.permute(1, 0, 2).contiguous()
        v_hnd = v_cache.permute(1, 0, 2).contiguous()
        return k_hnd.permute(1, 0, 2), v_hnd.permute(1, 0, 2)
    if mode == "mla_5d":
        assert k_cache.dim() == 3
        p, s, d = k_cache.shape
        buf = torch.empty((p, 2, s, d), dtype=k_cache.dtype, device=k_cache.device)
        buf[:, 0].copy_(k_cache)
        buf[:, 1].fill_(3.25)
        return buf[:, 0], v_cache
    if mode == "strided_2d":
        assert k_cache.dim() == 2
        r, c = k_cache.shape
        buf = torch.empty((r, 2, c), dtype=k_cache.dtype, device=k_cache.device)
        buf[:, 0].copy_(k_cache)
        buf[:, 1].fill_(3.25)
        return buf[:, 0], v_cache
    raise ValueError(f"Unknown non-contiguous mode: {mode}")


def make_misaligned_contiguous_slice(tensor: torch.Tensor, elem_shift: int = 1) -> torch.Tensor:
    """Create a strictly contiguous view with identical shape/dtype whose data_ptr() % 16 != 0."""
    numel = tensor.numel()
    flat = torch.zeros(numel + elem_shift + 16, dtype=tensor.dtype, device=tensor.device)
    bpe = tensor.element_size()
    base_ptr = flat.data_ptr()
    chosen_shift = elem_shift
    for s in range(elem_shift, elem_shift + 16):
        if (base_ptr + s * bpe) % 16 != 0:
            chosen_shift = s
            break
    sliced = flat[chosen_shift : chosen_shift + numel].view(tensor.shape)
    sliced.copy_(tensor)
    assert sliced.is_contiguous()
    assert sliced.data_ptr() % 16 != 0
    return sliced


def poison_dps_outputs(outputs: List[torch.Tensor]) -> List[torch.Tensor]:
    """Overwrite pre-allocated destination-passing buffers with NaN / sentinel ints."""
    for t in outputs:
        if t.is_floating_point():
            t.fill_(float("nan"))
        else:
            t.fill_(-999999)
    return outputs
