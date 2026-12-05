"""Fast (< 10 ms) AST and regex static advisory risk scanner for Triton/CUDA/Python kernels.

Static signals never reject a compliant kernel on their own (preserving 0.0% FRR); they guide
targeted dynamic probes and emit explainable diagnostics for CI triage.
"""

from __future__ import annotations

import ast
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass
class StaticSignal:
    code: str
    defect_class: str
    severity: str
    message: str
    file_path: str
    line: int


@dataclass
class StaticAuditReport:
    signals: List[StaticSignal] = field(default_factory=list)
    risk_classes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_signals": len(self.signals),
            "risk_classes": self.risk_classes,
            "signals": [asdict(s) for s in self.signals],
        }


_CUDA_PATTERNS = [
    (
        "CUDA_VEC_REINTERPRET_CAST",
        "S5",
        "warn",
        "Unchecked reinterpret_cast to 128-bit vector type (float4/int4/uint4) may fault on valid misaligned slices.",
        re.compile(r"reinterpret_cast\s*<\s*(?:const\s+)?(?:float4|int4|uint4|double2)\s*\*"),
    ),
    (
        "CUDA_CONTIGUOUS_CALL",
        "S1",
        "warn",
        "Host wrapper calls .contiguous(), risking O(cache_bytes) copy-bomb latency on 5D/HND KV views.",
        re.compile(r"\.contiguous\s*\("),
    ),
    (
        "CUDA_TORCH_EMPTY_OUTPUT",
        "S3",
        "info",
        "Allocates torch::empty / torch.empty output; must explicitly initialize empty-KV rows to 0 / -inf.",
        re.compile(r"torch(?:::|\.)empty(?:_like)?\s*\("),
    ),
    (
        "CUDA_HOST_ITEM_SYNC",
        "S8",
        "warn",
        "Calls .item() or .cpu() on device tensor, breaking CUDA Graph capture.",
        re.compile(r"\.(?:item|cpu)\s*\("),
    ),
]


def _scan_python_ast(source: str, file_path: str) -> List[StaticSignal]:
    out: List[StaticSignal] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return out

    has_int64_cast = "int64" in source or "tl.int64" in source
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            ln = int(getattr(node, "lineno", 0))
            if attr == "contiguous":
                out.append(
                    StaticSignal(
                        code="PY_CONTIGUOUS_CALL",
                        defect_class="S1",
                        severity="warn",
                        message="Calls .contiguous() in forward path; risks O(cache_bytes) copy-bomb on 5D/HND KV views.",
                        file_path=file_path,
                        line=ln,
                    )
                )
            elif attr in ("item", "cpu", "tolist", "numpy"):
                out.append(
                    StaticSignal(
                        code="PY_HOST_SYNC_OP",
                        defect_class="S8",
                        severity="warn",
                        message=f"Calls .{attr}() in forward path; forbids CUDA Graph capture.",
                        file_path=file_path,
                        line=ln,
                    )
                )
            elif attr == "program_id" and not has_int64_cast:
                out.append(
                    StaticSignal(
                        code="TRITON_PID_NO_INT64",
                        defect_class="S2",
                        severity="warn",
                        message="Uses tl.program_id() without int64 cast anywhere in file; susceptible to >= 4 GiB int32 offset overflow.",
                        file_path=file_path,
                        line=ln,
                    )
                )
            elif attr in ("empty", "empty_like"):
                out.append(
                    StaticSignal(
                        code="PY_TORCH_EMPTY",
                        defect_class="S3",
                        severity="info",
                        message="Uses torch.empty(); verify empty-sequence / masked rows are explicitly initialized.",
                        file_path=file_path,
                        line=ln,
                    )
                )
    return out


def audit_source_static(sources: Dict[str, str]) -> StaticAuditReport:
    """Scan a mapping of {relative_path: source_text} and return structured advisory signals."""
    signals: List[StaticSignal] = []
    for path, content in sources.items():
        if path.endswith(".py"):
            signals.extend(_scan_python_ast(content, path))
        else:
            for idx, line in enumerate(content.splitlines(), 1):
                for code, cls, sev, msg, pat in _CUDA_PATTERNS:
                    if pat.search(line):
                        signals.append(StaticSignal(code, cls, sev, msg, path, idx))
    risk_classes = sorted({s.defect_class for s in signals})
    return StaticAuditReport(signals=signals, risk_classes=risk_classes)
