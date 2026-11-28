"""Fused Triton kernels (with PyTorch CPU/MPS fallbacks) for Gated DeltaNet."""

from .deltanet_triton import (
    HAS_TRITON,
    deltanet_fused_spec_verify_triton,
    deltanet_recurrent_step_triton,
    quantized_state_step,
    triton_available,
)

__all__ = [
    "HAS_TRITON",
    "triton_available",
    "deltanet_recurrent_step_triton",
    "deltanet_fused_spec_verify_triton",
    "quantized_state_step",
]
