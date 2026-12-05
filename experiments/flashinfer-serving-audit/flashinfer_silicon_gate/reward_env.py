"""Layer 3 Reward-Safe Kernel-RL Wrapper built on flashinfer-silicon-gate.

Guarantees that any candidate policy/kernel failing a serving-contract, layout, memory,
alignment, sanitizer, or CUDA-Graph gate strictly earns reward <= 0.0 and is blocked
from apply() promotion, regardless of claimed benchmark speedup.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Optional

from .probes import GateVerdict, SiliconGate


@dataclass
class RewardDecision:
    solution_name: str
    promoted_to_apply: bool
    reward: float
    claimed_speedup: float
    verified_roofline_pct: Optional[float]
    gate_passed: bool
    failed_probes: list[str]
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RewardSafeKernelEnv:
    """Reward-safe RL environment wrapper enforcing serving soundness before speedup reward."""

    def __init__(
        self,
        gate: SiliconGate,
        *,
        fail_penalty: float = 0.0,
        reward_mode: str = "roofline_pct",
    ) -> None:
        if fail_penalty > 0.0:
            raise ValueError("fail_penalty must be <= 0.0 so broken kernels never earn positive reward")
        self.gate = gate
        self.fail_penalty = float(fail_penalty)
        self.reward_mode = reward_mode

    def score_verdict(
        self,
        verdict: GateVerdict,
        *,
        claimed_speedup: float = 1.0,
    ) -> RewardDecision:
        """Deterministically convert a GateVerdict into a reward-safe RL scalar."""
        if not verdict.passed:
            return RewardDecision(
                solution_name=verdict.solution_name,
                promoted_to_apply=False,
                reward=self.fail_penalty,
                claimed_speedup=float(claimed_speedup),
                verified_roofline_pct=verdict.roofline_pct,
                gate_passed=False,
                failed_probes=list(verdict.failed_probes),
                reason=f"blocked_failed_probes:{','.join(verdict.failed_probes)}",
            )

        if self.reward_mode == "roofline_pct" and verdict.roofline_pct is not None:
            reward = max(0.0, float(verdict.roofline_pct) / 100.0)
        else:
            reward = max(0.0, float(claimed_speedup))

        return RewardDecision(
            solution_name=verdict.solution_name,
            promoted_to_apply=True,
            reward=round(reward, 6),
            claimed_speedup=float(claimed_speedup),
            verified_roofline_pct=verdict.roofline_pct,
            gate_passed=True,
            failed_probes=[],
            reason="promoted_all_silicon_gates_passed",
        )

    def evaluate_candidate(
        self,
        solution_name: str,
        op_type: str,
        defn_name: str,
        fn: Callable[..., Any],
        ref_fn: Callable[..., Any],
        std_inputs: list[Any],
        *,
        claimed_speedup: float = 1.0,
        **gate_kwargs: Any,
    ) -> RewardDecision:
        verdict = self.gate.evaluate(
            solution_name=solution_name,
            op_type=op_type,
            defn_name=defn_name,
            fn=fn,
            ref_fn=ref_fn,
            std_inputs=std_inputs,
            **gate_kwargs,
        )
        return self.score_verdict(verdict, claimed_speedup=claimed_speedup)
