"""Core data types and strict JSON helpers for TRW-NCBP."""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


def check_all_finite(obj: Any, path: str = "$") -> None:
    """Recursively reject NaN/Infinity floats so scientific metrics never silently degrade to null."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} at {path}; use explicit None + status field instead.")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            check_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            check_all_finite(v, f"{path}[{i}]")


def sanitize_json_value(obj: Any) -> Any:
    """Recursively convert non-finite floats (NaN/Inf) to None (only for explicit legacy migration)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_value(v) for v in obj]
    return obj


def dump_strict_json(obj: Any, path: str, indent: int = 2, strict_finite: bool = True) -> None:
    """
    Serialize obj as strict RFC 8259 JSON (`allow_nan=False`) with atomic temp-file replacement.
    When `strict_finite=True` (default), any NaN/Inf raises ValueError instead of silently turning into null.
    """
    if strict_finite:
        check_all_finite(obj)
        clean = obj
    else:
        clean = sanitize_json_value(obj)

    payload = json.dumps(clean, indent=indent, allow_nan=False)
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


@dataclass
class AuditResult:
    """
    Structured result for Theorem 2 frozen-parameter interior equilibrium spectral auditing.

    Valid status values:
      - ok                  : converged interior fixed point (|h*| < clip_bound - interior_tol) and |sr - 1| > near_threshold_tol
      - near_threshold      : converged interior fixed point, but |sr - 1| <= near_threshold_tol (gray zone; NOT counted as certified stabilization)
      - outside_interior    : converged unclipped fixed point violates (-clip_bound, clip_bound) Theorem 2 domain
      - fp_not_converged    : fixed-point equation infinity-norm residual > fp_tol
      - eig_not_converged   : Arnoldi eigensolver failed or eigenpair residual exceeded tolerance
      - no_active_edges     : zero active directed edges remain after kernelization/masking
      - not_run             : spectral audit disabled
      - non_finite          : NaN/Inf encountered
    """

    status: str
    operator_type: str = "frozen_interior_theorem2"
    spectral_radius: Optional[float] = None
    spectral_radius_unclipped_diagnostic: Optional[float] = None
    fp_residual_inf: Optional[float] = None
    fp_iters: int = 0
    fp_converged: bool = False
    fp_min: Optional[float] = None
    fp_max: Optional[float] = None
    clip_bound: float = 12.0
    interior_margin: Optional[float] = None
    is_interior: Optional[bool] = None
    eig_residual: Optional[float] = None
    eig_method: Optional[str] = None  # dense_exact | arnoldi_ritz_approx
    is_exact_full_spectrum: Optional[bool] = None
    unclipped_eig_status: Optional[str] = None
    is_finite: bool = True
    n_active_nodes: int = 0
    n_active_directed_edges: int = 0
    mu_val: Optional[float] = None
    replica_index: Optional[int] = None
    near_threshold_tol: float = 0.02
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SolveResult:
    """Unified MIS solver result distinguishing certifiable optimality, timeout, feasibility, and errors."""

    solver: str
    status: str  # optimal | feasible_timeout | feasible | infeasible | no_solution | error | skipped
    size: Optional[int] = None
    lower_bound: Optional[int] = None
    upper_bound: Optional[float] = None
    vertices: Optional[List[Any]] = None  # Original graph vertex labels
    verified: bool = False
    end_to_end_ms: float = 0.0
    raw_ms: Optional[float] = None
    postprocess_ms: Optional[float] = None
    verify_ms: Optional[float] = None
    audit_ms: Optional[float] = None
    budget_ms: Optional[float] = None
    overrun_ms: Optional[float] = None
    accepted_at_ms: Optional[float] = None
    verified_at_ms: Optional[float] = None
    error_reason: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GraphData:
    """Validated undirected simple graph representation with original vertex label mapping."""

    N: int
    src: Any  # torch.LongTensor of shape (2M,)
    dst: Any  # torch.LongTensor of shape (2M,)
    rev_idx: Any  # torch.LongTensor of shape (2M,)
    tri_norm: Any  # torch.FloatTensor of shape (2M,)
    adj_sets: List[set]
    idx_to_orig: List[Any]
    orig_to_idx: Dict[Any, int]
    n_edges: int
    n_selfloops_removed: int = 0
    graph_hash: str = ""
    validated: bool = True

    def map_indices_to_original(self, indices: List[int]) -> List[Any]:
        return [self.idx_to_orig[i] for i in indices]
