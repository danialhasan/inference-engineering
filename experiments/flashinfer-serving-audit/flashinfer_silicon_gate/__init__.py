"""flashinfer-silicon-gate: Live-silicon serving-contract promotion gate for FlashInfer-Bench.

Bridges the FlashInfer-Bench validator-to-serving contract gap with:
  - Fast CI probes (< 1.0s median): non-contiguous KV views (5D/HND), empty-KV poisoned
    allocators, exact analytical all-masked causal oracle, misaligned contiguous slices,
    prime non-tile-multiple shapes, and CUDA Graph capture checks.
  - Full offline promotion gate (<= 45s median): reusable > 4.0 GiB (> 2^31 elements) int32-overflow probe,
    interleaved ABBA cold-L2 copy-bomb and % of empirical roofline benchmarking, and optional
    compute-sanitizer (memcheck with PYTORCH_NO_CUDA_MEMORY_CACHING=1, racecheck, synccheck).
  - SafeApplyTable / SafeApplyRouter + patched FlashInfer adapters + 3-layer dispatch receipts.
  - Layer 3 RewardSafeKernelEnv enforcing reward <= 0.0 on any serving-contract violation.
"""

from .oracle import (
    analytical_causal_prefill_reference,
    make_misaligned_contiguous_slice,
    make_noncontiguous_view,
    poison_dps_outputs,
    shared_nonfinite_error_stats,
)
from .probes import GateConfig, GateVerdict, ProbeResult, SiliconGate
from .reward_env import RewardDecision, RewardSafeKernelEnv
from .router_fix import (
    DispatchReceipt,
    SafeApplyRouter,
    SafeApplyTable,
    build_safe_apply_table,
)
from .static_checks import StaticAuditReport, audit_source_static

__all__ = [
    "DispatchReceipt",
    "GateConfig",
    "GateVerdict",
    "ProbeResult",
    "RewardDecision",
    "RewardSafeKernelEnv",
    "SafeApplyRouter",
    "SafeApplyTable",
    "SiliconGate",
    "StaticAuditReport",
    "analytical_causal_prefill_reference",
    "audit_source_static",
    "build_safe_apply_table",
    "make_misaligned_contiguous_slice",
    "make_noncontiguous_view",
    "poison_dps_outputs",
    "shared_nonfinite_error_stats",
]
