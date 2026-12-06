"""
Exact Theorem 2 Interior Equilibrium Spectral Auditor, Full-Network JVP Auditor,
Period-2 Diagnostics, and Strict Per-Instance Aggregation
(ISSUE-001, ISSUE-002, ISSUE-003, ISSUE-016).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import torch
from scipy.sparse.linalg import LinearOperator, eigs
from scipy.special import expit

from .graphs import derive_np_rng, filter_active_directed_edges
from .model import TreeReweightedNCBP
from .types import AuditResult


def _build_dense_frozen_jacobian(
    N: int,
    src_np: np.ndarray,
    dst_np: np.ndarray,
    rev_np: np.ndarray,
    rho_np: np.ndarray,
    alpha_np: np.ndarray,
    s_np: np.ndarray,
) -> np.ndarray:
    """Construct exact dense Jacobian J = diag(1 - alpha) - diag(alpha) * B * diag(rho * s)."""
    E = len(src_np)
    J = np.diag(1.0 - alpha_np).astype(np.float64)
    w = rho_np * s_np
    in_edges: List[List[int]] = [[] for _ in range(N)]
    for e2 in range(E):
        in_edges[int(dst_np[e2])].append(e2)
    for e1 in range(E):
        i = int(src_np[e1])
        rev_e1 = int(rev_np[e1])
        a1 = float(alpha_np[e1])
        for e2 in in_edges[i]:
            if e2 != rev_e1:
                J[e1, e2] -= a1 * float(w[e2])
    return J


def _apply_frozen_jacobian_np(
    v: np.ndarray,
    N: int,
    src_np: np.ndarray,
    dst_np: np.ndarray,
    rev_np: np.ndarray,
    alpha_np: np.ndarray,
    w_np: np.ndarray,
) -> np.ndarray:
    """Matrix-free O(|E|) product J v for real or complex vector v (vectorized via bincount)."""
    wv = w_np * v
    if np.iscomplexobj(wv):
        node_acc = (
            np.bincount(dst_np, weights=wv.real, minlength=N)
            + 1j * np.bincount(dst_np, weights=wv.imag, minlength=N)
        )
    else:
        node_acc = np.bincount(dst_np, weights=wv, minlength=N)
    Bv = node_acc[src_np] - wv[rev_np]
    return (1.0 - alpha_np) * v - alpha_np * Bv


@torch.no_grad()
def audit_theorem2_equilibrium_spectral_radius(
    N: int,
    src: torch.Tensor,
    dst: torch.Tensor,
    rev_idx: torch.Tensor,
    rho_vec: torch.Tensor,
    alpha_vec: torch.Tensor,
    delta_h_vec: torch.Tensor,
    mu_val: float = 2.2,
    active_node_mask: Optional[torch.Tensor] = None,
    n_fp_iters: int = 3000,
    fp_damping: float = 0.15,
    fp_tol: float = 1e-6,
    clip_bound: float = 12.0,
    interior_tol: float = 1e-3,
    dense_threshold: int = 400,
    eig_tol: float = 1e-6,
    eig_maxiter: int = 500,
    near_threshold_tol: float = 0.02,
    compute_unclipped_diagnostic: bool = False,
    replica_index: Optional[int] = None,
    seed: int = 0,
) -> AuditResult:
    """
    Rigorous Theorem 2 Auditor for the autonomous frozen-parameter map F_{rho, alpha, delta_h}:
      1. Filters to active directed edges (if active_node_mask is provided) and rebuilds rev_idx.
      2. Solves F(h*) = h* in float64 via vectorized continuation, stopping ONLY when the actual
         equation infinity-norm residual ||h - (mu - cav + dh)||_inf <= fp_tol.
      3. Enforces Theorem 2's interior domain condition h* in (-clip_bound, clip_bound)^{2M}:
         if max(|h*|) >= clip_bound - interior_tol, returns status="outside_interior" with
         spectral_radius=None (recording the unclipped diagnostic separately so non-interior
         solutions can NEVER be counted as Theorem 2 stabilization!).
      4. Computes exact dense eigenvalues for E_act <= dense_threshold or matrix-free Arnoldi
         dominant Ritz eigenpair numerical estimate (`eig_method="arnoldi_ritz"`) with Ritz
         eigenpair residual check for larger graphs.
      5. Separates `near_threshold` (gray zone |sr - 1| <= near_threshold_tol) from `ok`.
    """
    if active_node_mask is not None:
        if active_node_mask.ndim != 1 or active_node_mask.shape[0] != N:
            raise ValueError(f"active_node_mask must have shape ({N},), got {tuple(active_node_mask.shape)}")
        n_act_nodes = int((active_node_mask > 0.5).sum().item())
        act_edge_idx, src_act, dst_act, rev_act = filter_active_directed_edges(src, dst, active_node_mask)
        if act_edge_idx.numel() == 0:
            return AuditResult(
                status="no_active_edges",
                spectral_radius=None,
                fp_residual_inf=None,
                fp_iters=0,
                fp_converged=False,
                clip_bound=float(clip_bound),
                is_finite=True,
                n_active_nodes=n_act_nodes,
                n_active_directed_edges=0,
                mu_val=float(mu_val),
                replica_index=replica_index,
                near_threshold_tol=float(near_threshold_tol),
                detail="No active directed edges remain after kernelization/masking.",
            )
        rho_act = rho_vec[act_edge_idx]
        alpha_act = alpha_vec[act_edge_idx]
        dh_act = delta_h_vec[act_edge_idx]
    else:
        n_act_nodes = int(N)
        if src.numel() == 0:
            return AuditResult(
                status="no_active_edges",
                spectral_radius=None,
                fp_residual_inf=None,
                fp_iters=0,
                fp_converged=False,
                clip_bound=float(clip_bound),
                is_finite=True,
                n_active_nodes=n_act_nodes,
                n_active_directed_edges=0,
                mu_val=float(mu_val),
                replica_index=replica_index,
                near_threshold_tol=float(near_threshold_tol),
                detail="Input graph has zero edges.",
            )
        src_act, dst_act, rev_act = src, dst, rev_idx
        rho_act, alpha_act, dh_act = rho_vec, alpha_vec, delta_h_vec

    E_act = int(src_act.numel())
    src_np = src_act.detach().cpu().numpy().astype(np.int64)
    dst_np = dst_act.detach().cpu().numpy().astype(np.int64)
    rev_np = rev_act.detach().cpu().numpy().astype(np.int64)
    rho_np = rho_act.detach().cpu().numpy().astype(np.float64)
    alpha_np = alpha_act.detach().cpu().numpy().astype(np.float64)
    dh_np = dh_act.detach().cpu().numpy().astype(np.float64)

    if not (
        np.all(np.isfinite(rho_np))
        and np.all(np.isfinite(alpha_np))
        and np.all(np.isfinite(dh_np))
        and math.isfinite(mu_val)
    ):
        return AuditResult(
            status="non_finite",
            is_finite=False,
            clip_bound=float(clip_bound),
            n_active_nodes=n_act_nodes,
            n_active_directed_edges=E_act,
            mu_val=float(mu_val) if math.isfinite(mu_val) else None,
            replica_index=replica_index,
            near_threshold_tol=float(near_threshold_tol),
            detail="Non-finite frozen parameter or mu_val encountered before fixed-point solve.",
        )

    # 1. Fixed-point continuation with TRUE equation residual ||h - (mu - cav + dh)||_inf
    h = np.zeros(E_act, dtype=np.float64)
    damp = float(fp_damping)
    fp_converged = False
    fp_err = float("inf")
    prev_err = float("inf")
    iters_done = 0

    def _fp_target(h_cur: np.ndarray) -> np.ndarray:
        sp = np.logaddexp(0.0, h_cur)
        w_phi = rho_np * sp
        acc = np.bincount(dst_np, weights=w_phi, minlength=N)
        cav = np.maximum(0.0, acc[src_np] - w_phi[rev_np])
        return float(mu_val) - cav + dh_np

    for it in range(1, int(n_fp_iters) + 1):
        iters_done = it
        target = _fp_target(h)
        if not np.all(np.isfinite(target)):
            return AuditResult(
                status="non_finite",
                fp_iters=iters_done,
                fp_converged=False,
                clip_bound=float(clip_bound),
                is_finite=False,
                n_active_nodes=n_act_nodes,
                n_active_directed_edges=E_act,
                mu_val=float(mu_val),
                replica_index=replica_index,
                near_threshold_tol=float(near_threshold_tol),
                detail="Fixed-point iteration diverged to non-finite values.",
            )
        diff = target - h
        fp_err = float(np.max(np.abs(diff)))
        if fp_err <= fp_tol:
            fp_converged = True
            break
        if fp_err > prev_err * 1.05 and damp > 0.01:
            damp = max(0.01, damp * 0.5)
        prev_err = fp_err
        h = h + damp * diff

    if not fp_converged:
        target = _fp_target(h)
        if not np.all(np.isfinite(target)):
            return AuditResult(
                status="non_finite",
                fp_iters=iters_done,
                fp_converged=False,
                clip_bound=float(clip_bound),
                is_finite=False,
                n_active_nodes=n_act_nodes,
                n_active_directed_edges=E_act,
                mu_val=float(mu_val),
                replica_index=replica_index,
                near_threshold_tol=float(near_threshold_tol),
                detail="Final fixed-point residual is non-finite.",
            )
        fp_err = float(np.max(np.abs(target - h)))
        fp_converged = fp_err <= fp_tol

    fp_min = float(np.min(h))
    fp_max = float(np.max(h))
    max_abs_h = max(abs(fp_min), abs(fp_max))
    interior_margin = float(clip_bound) - max_abs_h
    is_interior = bool(interior_margin > float(interior_tol))

    if not fp_converged:
        return AuditResult(
            status="fp_not_converged",
            spectral_radius=None,
            fp_residual_inf=fp_err,
            fp_iters=iters_done,
            fp_converged=False,
            fp_min=fp_min,
            fp_max=fp_max,
            clip_bound=float(clip_bound),
            interior_margin=interior_margin,
            is_interior=is_interior,
            is_finite=True,
            n_active_nodes=n_act_nodes,
            n_active_directed_edges=E_act,
            mu_val=float(mu_val),
            replica_index=replica_index,
            near_threshold_tol=float(near_threshold_tol),
            detail=f"Fixed-point residual {fp_err:.3e} > tol {fp_tol:.1e} after {iters_done} iterations.",
        )

    # ISSUE-031: Enforce Theorem 2 interior domain (-clip_bound, clip_bound) BEFORE eigensolving
    # so outside-interior points NEVER get masked as `eig_not_converged`!
    def _solve_frozen_eig():
        s_np = expit(h)
        w_np = rho_np * s_np
        if E_act <= int(dense_threshold):
            J = _build_dense_frozen_jacobian(N, src_np, dst_np, rev_np, rho_np, alpha_np, s_np)
            evals, evecs = np.linalg.eig(J)
            idx_max = int(np.argmax(np.abs(evals)))
            lam_max = evals[idx_max]
            v_max = evecs[:, idx_max]
            sr_val = float(np.abs(lam_max))
            denom = max(1.0, sr_val) * max(1e-15, float(np.linalg.norm(v_max)))
            res_val = float(np.linalg.norm(J @ v_max - lam_max * v_max) / denom)
            return True, sr_val, res_val, "dense_exact", True, ""
        rng = derive_np_rng(seed, "arnoldi", N, E_act)
        v0 = rng.standard_normal(E_act)

        def matvec(v):
            return _apply_frozen_jacobian_np(v, N, src_np, dst_np, rev_np, alpha_np, w_np)

        op = LinearOperator((E_act, E_act), matvec=matvec, dtype=np.float64)
        k_eigs = min(4, E_act - 2) if E_act > 3 else 1
        try:
            evals, evecs = eigs(
                op,
                k=k_eigs,
                which="LM",
                tol=eig_tol,
                maxiter=eig_maxiter,
                v0=v0,
            )
            idx_max = int(np.argmax(np.abs(evals)))
            lam_max = evals[idx_max]
            v_max = evecs[:, idx_max]
            sr_val = float(np.abs(lam_max))
            Jv = _apply_frozen_jacobian_np(v_max, N, src_np, dst_np, rev_np, alpha_np, w_np)
            denom = max(1.0, sr_val) * max(1e-15, float(np.linalg.norm(v_max)))
            res_val = float(np.linalg.norm(Jv - lam_max * v_max) / denom)
        except Exception as exc:
            return False, None, None, "arnoldi_ritz_approx", False, f"Arnoldi eigs failed: {exc}"
        if (not math.isfinite(sr_val)) or (not math.isfinite(res_val)) or res_val > max(1e-3, 100.0 * eig_tol):
            return (
                False,
                None,
                res_val if math.isfinite(res_val) else None,
                "arnoldi_ritz_approx",
                False,
                f"Arnoldi Ritz eigenpair residual {res_val:.3e} exceeded tolerance.",
            )
        return True, sr_val, res_val, "arnoldi_ritz_approx", False, ""

    if not is_interior:
        unclipped_sr: Optional[float] = None
        unclipped_res: Optional[float] = None
        unclipped_method: Optional[str] = None
        unclipped_exact: Optional[bool] = None
        unclipped_status = "skipped_outside_interior"
        extra_note = ""
        if compute_unclipped_diagnostic:
            ok_u, sr_u, res_u, meth_u, ex_u, msg_u = _solve_frozen_eig()
            unclipped_method = meth_u
            unclipped_exact = ex_u
            if ok_u:
                unclipped_sr = sr_u
                unclipped_res = res_u
                unclipped_status = "ok"
            else:
                unclipped_status = "eig_not_converged"
                extra_note = f" Optional unclipped eigensolver failed: {msg_u}"
        return AuditResult(
            status="outside_interior",
            operator_type="frozen_unclipped_outside_interior",
            spectral_radius=None,
            spectral_radius_unclipped_diagnostic=unclipped_sr,
            fp_residual_inf=fp_err,
            fp_iters=iters_done,
            fp_converged=True,
            fp_min=fp_min,
            fp_max=fp_max,
            clip_bound=float(clip_bound),
            interior_margin=interior_margin,
            is_interior=False,
            eig_residual=unclipped_res,
            eig_method=unclipped_method,
            is_exact_full_spectrum=unclipped_exact,
            unclipped_eig_status=unclipped_status,
            is_finite=True,
            n_active_nodes=n_act_nodes,
            n_active_directed_edges=E_act,
            mu_val=float(mu_val),
            replica_index=replica_index,
            near_threshold_tol=float(near_threshold_tol),
            detail=(
                f"Unclipped fixed point range [{fp_min:.3f}, {fp_max:.3f}] violates Theorem 2 "
                f"interior (-{clip_bound}, {clip_bound}) with margin {interior_margin:.3e}; "
                f"clipped operator saturates on boundary.{extra_note}"
            ),
        )

    # 2. Compute dominant eigenvalue of frozen Jacobian at interior h*
    ok_eig, sr, eig_res, eig_method, is_exact_spec, eig_msg = _solve_frozen_eig()
    if not ok_eig or sr is None:
        return AuditResult(
            status="eig_not_converged",
            spectral_radius=None,
            fp_residual_inf=fp_err,
            fp_iters=iters_done,
            fp_converged=True,
            fp_min=fp_min,
            fp_max=fp_max,
            clip_bound=float(clip_bound),
            interior_margin=interior_margin,
            is_interior=True,
            eig_residual=eig_res,
            eig_method=eig_method,
            is_exact_full_spectrum=is_exact_spec,
            is_finite=True,
            n_active_nodes=n_act_nodes,
            n_active_directed_edges=E_act,
            mu_val=float(mu_val),
            replica_index=replica_index,
            near_threshold_tol=float(near_threshold_tol),
            detail=eig_msg,
        )

    status = "near_threshold" if abs(sr - 1.0) <= float(near_threshold_tol) else "ok"
    return AuditResult(
        status=status,
        operator_type="frozen_interior_theorem2",
        spectral_radius=sr,
        spectral_radius_unclipped_diagnostic=None,
        fp_residual_inf=fp_err,
        fp_iters=iters_done,
        fp_converged=True,
        fp_min=fp_min,
        fp_max=fp_max,
        clip_bound=float(clip_bound),
        interior_margin=interior_margin,
        is_interior=True,
        eig_residual=eig_res,
        eig_method=eig_method,
        is_exact_full_spectrum=is_exact_spec,
        is_finite=True,
        n_active_nodes=n_act_nodes,
        n_active_directed_edges=E_act,
        mu_val=float(mu_val),
        replica_index=replica_index,
        near_threshold_tol=float(near_threshold_tol),
    )


def audit_full_network_jvp_spectral_radius(
    model: TreeReweightedNCBP,
    N: int,
    src: torch.Tensor,
    dst: torch.Tensor,
    rev_idx: torch.Tensor,
    tri_norm: torch.Tensor,
    h_point: torch.Tensor,
    layer_idx: int = -1,
    active_node_mask: Optional[torch.Tensor] = None,
    mu_val: Optional[float] = None,
    use_correction: bool = True,
    dense_threshold: int = 200,
    eig_tol: float = 1e-5,
    eig_maxiter: int = 300,
    fp_tol: float = 1e-4,
    seed: int = 0,
) -> Dict[str, Any]:
    """
    ISSUE-002 & ISSUE-016 Full-Network Layer JVP Auditor:
    Computes the local linearization spectral radius of T_theta^(layer_idx)(h) at `h_point`,
    explicitly reporting `eval_point_min/max`, `one_step_residual_inf = ||T(h_point) - h_point||_inf`,
    `is_approximate_fixed_point`, and `n_clipped_edges` so callers distinguish fixed-point local
    stability from arbitrary-state local sensitivity.
    """
    model.eval()
    l_idx = (model.num_layers + layer_idx) if layer_idx < 0 else int(layer_idx)
    device = src.device
    if active_node_mask is None:
        active_node_mask = torch.ones(N, device=device, dtype=torch.float32)

    act_edge_idx, src_act, dst_act, rev_act = filter_active_directed_edges(src, dst, active_node_mask)
    E_act = int(act_edge_idx.numel())
    if E_act == 0:
        return {
            "status": "no_active_edges",
            "operator_type": "full_layer_jvp",
            "spectral_radius": None,
            "eig_method": None,
            "n_active_directed_edges": 0,
        }

    tri_act = tri_norm[act_edge_idx].to(dtype=torch.float32)
    h0 = h_point[act_edge_idx].detach().to(device=device, dtype=torch.float32)
    edge_active = torch.ones((1, E_act), device=device, dtype=torch.float32)
    deg = torch.zeros((1, N), device=device, dtype=torch.float32)
    deg.index_add_(1, dst_act, edge_active)
    log_deg_src = torch.log1p(deg[:, src_act])
    tri_feat = tri_act.unsqueeze(0)
    loop_gate = torch.tanh(tri_feat) if model.use_gate else torch.ones_like(tri_feat)
    mu_scalar = float(model.base_mu.item()) if mu_val is None else float(mu_val)
    mu_t = torch.tensor([[mu_scalar]], device=device, dtype=torch.float32)

    def map_fn(h_1d: torch.Tensor) -> torch.Tensor:
        h_next, _, _, _ = model.layer_step(
            layer_idx=l_idx,
            h=h_1d.unsqueeze(0),
            N=N,
            src=src_act,
            dst=dst_act,
            rev_idx=rev_act,
            edge_active=edge_active,
            log_deg_src=log_deg_src,
            tri_feat=tri_feat,
            loop_gate=loop_gate,
            mu=mu_t,
            use_correction=use_correction,
        )
        return h_next.squeeze(0)

    with torch.no_grad():
        h_next_0 = map_fn(h0)
        one_step_res = float((h_next_0 - h0).abs().max().item())
        n_clipped = int((h_next_0.abs() >= 12.0 - 1e-6).sum().item())
        eval_min = float(h0.min().item())
        eval_max = float(h0.max().item())

    def jvp_np(v_np: np.ndarray) -> np.ndarray:
        if np.iscomplexobj(v_np):
            return jvp_np(v_np.real) + 1j * jvp_np(v_np.imag)
        v_t = torch.tensor(v_np, device=device, dtype=torch.float32)
        _, out_jvp = torch.autograd.functional.jvp(map_fn, (h0,), (v_t,), create_graph=False)
        return out_jvp.detach().cpu().numpy().astype(np.float64)

    common_meta = {
        "operator_type": "full_layer_jvp",
        "layer_idx": l_idx,
        "n_active_directed_edges": E_act,
        "eval_point_min": eval_min,
        "eval_point_max": eval_max,
        "one_step_residual_inf": one_step_res,
        "is_approximate_fixed_point": bool(one_step_res <= fp_tol),
        "n_clipped_edges": n_clipped,
    }

    if E_act <= int(dense_threshold):
        J_full = np.zeros((E_act, E_act), dtype=np.float64)
        eye = np.eye(E_act, dtype=np.float64)
        for j in range(E_act):
            J_full[:, j] = jvp_np(eye[:, j])
        evals, evecs = np.linalg.eig(J_full)
        idx = int(np.argmax(np.abs(evals)))
        lam = evals[idx]
        sr = float(np.abs(lam))
        v = evecs[:, idx]
        res = float(np.linalg.norm(J_full @ v - lam * v) / (max(1.0, sr) * max(1e-15, np.linalg.norm(v))))
        return {
            **common_meta,
            "status": "ok",
            "spectral_radius": sr,
            "eig_residual": res,
            "eig_method": "dense_jvp",
            "jacobian": J_full,
        }
    else:
        rng = derive_np_rng(seed, "jvp_arnoldi", N, E_act)
        op = LinearOperator((E_act, E_act), matvec=jvp_np, dtype=np.float64)
        evals, evecs = eigs(
            op, k=min(4, E_act - 2), which="LM", tol=eig_tol, maxiter=eig_maxiter, v0=rng.standard_normal(E_act)
        )
        idx = int(np.argmax(np.abs(evals)))
        lam = evals[idx]
        sr = float(np.abs(lam))
        v = evecs[:, idx]
        Jv = jvp_np(v)
        res = float(np.linalg.norm(Jv - lam * v) / (max(1.0, sr) * max(1e-15, np.linalg.norm(v))))
        return {
            **common_meta,
            "status": "ok" if res <= 1e-2 else "eig_not_converged",
            "spectral_radius": sr,
            "eig_residual": res,
            "eig_method": "arnoldi_jvp_ritz",
        }


@torch.no_grad()
def measure_period2_diagnostics(
    model: TreeReweightedNCBP,
    N: int,
    src: torch.Tensor,
    dst: torch.Tensor,
    rev_idx: torch.Tensor,
    tri_norm: torch.Tensor,
    h_init: torch.Tensor,
    layer_idx: int = -1,
    active_node_mask: Optional[torch.Tensor] = None,
    mu_val: Optional[float] = None,
    use_correction: bool = True,
    n_steps: int = 40,
) -> Dict[str, Any]:
    """Iterates a fixed layer map for n_steps recording 1-step & 2-step differences."""
    model.eval()
    l_idx = (model.num_layers + layer_idx) if layer_idx < 0 else int(layer_idx)
    device = src.device
    if active_node_mask is None:
        active_node_mask = torch.ones(N, device=device, dtype=torch.float32)

    act_edge_idx, src_act, dst_act, rev_act = filter_active_directed_edges(src, dst, active_node_mask)
    E_act = int(act_edge_idx.numel())
    if E_act == 0:
        return {"status": "no_active_edges", "final_step1_mse": None, "final_step2_mse": None, "period2_ratio_s2_over_s1": None}

    tri_act = tri_norm[act_edge_idx].to(dtype=torch.float32)
    h = h_init[act_edge_idx].detach().clone().to(device=device, dtype=torch.float32).unsqueeze(0)
    edge_active = torch.ones((1, E_act), device=device, dtype=torch.float32)
    deg = torch.zeros((1, N), device=device, dtype=torch.float32)
    deg.index_add_(1, dst_act, edge_active)
    log_deg_src = torch.log1p(deg[:, src_act])
    tri_feat = tri_act.unsqueeze(0)
    loop_gate = torch.tanh(tri_feat) if model.use_gate else torch.ones_like(tri_feat)
    mu_scalar = float(model.base_mu.item()) if mu_val is None else float(mu_val)
    mu_t = torch.tensor([[mu_scalar]], device=device, dtype=torch.float32)

    h_prev2 = None
    h_prev1 = h
    step1_hist: List[float] = []
    step2_hist: List[float] = []
    for _ in range(int(n_steps)):
        h_next, _, _, _ = model.layer_step(
            layer_idx=l_idx,
            h=h,
            N=N,
            src=src_act,
            dst=dst_act,
            rev_idx=rev_act,
            edge_active=edge_active,
            log_deg_src=log_deg_src,
            tri_feat=tri_feat,
            loop_gate=loop_gate,
            mu=mu_t,
            use_correction=use_correction,
        )
        step1_hist.append(float((h_next - h_prev1).pow(2).mean().item()))
        if h_prev2 is not None:
            step2_hist.append(float((h_next - h_prev2).pow(2).mean().item()))
        h_prev2 = h_prev1
        h_prev1 = h_next
        h = h_next

    final_s1 = step1_hist[-1] if step1_hist else None
    final_s2 = step2_hist[-1] if step2_hist else None
    ratio = (final_s2 / max(final_s1, 1e-12)) if (final_s1 is not None and final_s2 is not None) else None
    return {
        "status": "ok",
        "n_steps": int(n_steps),
        "final_step1_mse": final_s1,
        "final_step2_mse": final_s2,
        "period2_ratio_s2_over_s1": ratio,
        "step1_history": step1_hist,
        "step2_history": step2_hist,
    }


def summarize_spectral_audits(
    paired_records: Iterable[Dict[str, Any]],
    threshold: float = 1.0,
    near_threshold_tol: float = 0.02,
    strict_evidence: bool = True,
    fp_tol_max: float = 1e-6,
    eig_tol_max: float = 1e-3,
    allowed_eig_methods: Tuple[str, ...] = ("dense_exact", "arnoldi_ritz_approx", "arnoldi_ritz"),
) -> Dict[str, Any]:
    """
    ISSUE-003, ISSUE-016, ISSUE-031, ISSUE-037 & ISSUE-041 Strict Per-Instance Spectral Aggregator.

    Strict evidence trust contract (`strict_evidence=True`, default):
      - Default `fp_tol_max=1e-6` matches the paper & solver fixed-point protocol (`fp_tol=1e-6`),
        and `eig_tol_max=1e-3` enforces bounded eigenpair residual.
      - `outside_interior` is accepted ONLY when `status == "outside_interior"`, `is_interior is False`,
        `fp_converged is True`, and `0 <= fp_residual_inf <= fp_tol_max`. Unconverged iterates
        (`status == "fp_not_converged"`) remain in `failed_or_missing` even when their final iterate
        sits outside `(-clip_bound, clip_bound)` (which is retained only as a diagnostic).
      - An interior estimate (`status in ("ok", "near_threshold")`) is accepted ONLY if:
        `is_interior is True`, `fp_converged is True`, `0 <= fp_residual_inf <= fp_tol_max`,
        `spectral_radius` is finite and `>= 0.0`, `eig_method` is a recognized method in
        `allowed_eig_methods`, `0 <= eig_residual <= eig_tol_max`, and `is_exact_full_spectrum`
        (when present) does not contradict `eig_method`.
      - Any contradictory or impossible record (e.g. negative spectral radius, missing eig_method,
        excessive eigenpair residual, or `ok`/`outside_interior` with `fp_converged=False`) is
        classified as `invalid_evidence` and counted in `invalid_evidence_any_count` and
        `*_failed_or_missing_count`.
      - Gray-zone (`near_threshold` or `|sr - threshold| <= near_threshold_tol`) is NEVER counted
        as stabilization.
      - Separately reports per-method outside-interior counts (`bp_outside_interior_count`,
        `trw_outside_interior_count`) alongside `outside_interior_any_count`, plus marginal coverage
        means (`bp_sr_mean_interior`, `trw_sr_mean_interior`) AND strict common-paired means
        (`bp_sr_mean_paired_common`, `trw_sr_mean_paired_common`).
    """

    def _is_finite_num(v: Any) -> bool:
        return isinstance(v, (int, float)) and (not isinstance(v, bool)) and math.isfinite(float(v))

    def _as_dict(x):
        if x is None:
            return {"status": "not_run", "spectral_radius": None, "is_interior": None, "fp_converged": False}
        return x.to_dict() if hasattr(x, "to_dict") else dict(x)

    def _has_valid_fp_evidence(a: Dict[str, Any]) -> bool:
        if a.get("fp_converged") is not True:
            return False
        res = a.get("fp_residual_inf")
        if (not _is_finite_num(res)) or float(res) < 0.0 or float(res) > float(fp_tol_max):
            return False
        return True

    def _has_valid_outside_interior_evidence(a: Dict[str, Any]) -> bool:
        if not strict_evidence:
            return True
        if a.get("is_interior") is not False:
            return False
        return _has_valid_fp_evidence(a)

    def _has_valid_interior_evidence(a: Dict[str, Any]) -> bool:
        sr = a.get("spectral_radius")
        if (not _is_finite_num(sr)) or float(sr) < 0.0:
            return False
        if not strict_evidence:
            return True
        if a.get("is_interior") is not True:
            return False
        if not _has_valid_fp_evidence(a):
            return False
        em = a.get("eig_method")
        if (not isinstance(em, str)) or (em not in allowed_eig_methods):
            return False
        er = a.get("eig_residual")
        if (not _is_finite_num(er)) or float(er) < 0.0 or float(er) > float(eig_tol_max):
            return False
        is_exact = a.get("is_exact_full_spectrum")
        if is_exact is not None:
            if em == "dense_exact" and is_exact is not True:
                return False
            if em in ("arnoldi_ritz_approx", "arnoldi_ritz") and is_exact is not False:
                return False
        return True

    def _classify(a: Dict[str, Any]) -> str:
        st = a.get("status", "not_run")
        # ISSUE-037: Check status BEFORE inspecting `is_interior` so `fp_not_converged`
        # whose final iterate happens to lie outside (-12, 12) is NEVER misclassified as outside_interior.
        if st == "outside_interior":
            if not _has_valid_outside_interior_evidence(a):
                return "invalid_evidence"
            return "outside_interior"
        if st == "near_threshold":
            if not _has_valid_interior_evidence(a):
                return "invalid_evidence"
            return "gray_zone"
        if st == "ok":
            if not _has_valid_interior_evidence(a):
                return "invalid_evidence"
            val = float(a["spectral_radius"])
            if abs(val - threshold) <= near_threshold_tol:
                return "gray_zone"
            return "unstable" if val > threshold else "contractive"
        return "failed_or_missing"

    def _agg(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        total = len(recs)
        both_certified_interior = 0
        bp_unstable_total = 0
        stabilized_certified = 0
        bp_unstable_trw_still_unstable = 0
        bp_unstable_trw_gray_zone = 0
        bp_unstable_trw_outside_interior = 0
        bp_unstable_trw_failed_or_missing = 0
        destabilized = 0
        gray_zone_any = 0
        outside_interior_any = 0
        bp_outside_interior = 0
        trw_outside_interior = 0
        bp_fp_not_converged = 0
        trw_fp_not_converged = 0
        invalid_evidence_any = 0
        bp_invalid_evidence = 0
        trw_invalid_evidence = 0
        bp_fail_miss = 0
        trw_fail_miss = 0
        bp_vals: List[float] = []
        trw_vals: List[float] = []
        paired_bp_vals: List[float] = []
        paired_trw_vals: List[float] = []
        eig_method_counts: Dict[str, int] = {}

        for r in recs:
            ba = _as_dict(r.get("bp_audit"))
            ta = _as_dict(r.get("trw_audit"))
            bc = _classify(ba)
            tc = _classify(ta)

            if ba.get("status") == "fp_not_converged":
                bp_fp_not_converged += 1
            if ta.get("status") == "fp_not_converged":
                trw_fp_not_converged += 1

            for a_obj, cls in ((ba, bc), (ta, tc)):
                if cls in ("unstable", "contractive", "gray_zone"):
                    em = str(a_obj.get("eig_method") or "unknown")
                    eig_method_counts[em] = eig_method_counts.get(em, 0) + 1

            bp_has_valid = bc in ("unstable", "contractive", "gray_zone") and ba.get("spectral_radius") is not None
            trw_has_valid = tc in ("unstable", "contractive", "gray_zone") and ta.get("spectral_radius") is not None

            if bc == "outside_interior":
                bp_outside_interior += 1
            if tc == "outside_interior":
                trw_outside_interior += 1

            if bc == "invalid_evidence":
                bp_invalid_evidence += 1
            if tc == "invalid_evidence":
                trw_invalid_evidence += 1

            if bc in ("failed_or_missing", "invalid_evidence"):
                bp_fail_miss += 1
            elif bp_has_valid:
                bp_vals.append(float(ba["spectral_radius"]))

            if tc in ("failed_or_missing", "invalid_evidence"):
                trw_fail_miss += 1
            elif trw_has_valid:
                trw_vals.append(float(ta["spectral_radius"]))

            if bp_has_valid and trw_has_valid:
                paired_bp_vals.append(float(ba["spectral_radius"]))
                paired_trw_vals.append(float(ta["spectral_radius"]))

            if bc == "invalid_evidence" or tc == "invalid_evidence":
                invalid_evidence_any += 1
            if bc == "gray_zone" or tc == "gray_zone":
                gray_zone_any += 1
            if bc == "outside_interior" or tc == "outside_interior":
                outside_interior_any += 1

            if bc in ("unstable", "contractive") and tc in ("unstable", "contractive"):
                both_certified_interior += 1

            if bc == "unstable":
                bp_unstable_total += 1
                if tc == "contractive":
                    stabilized_certified += 1
                elif tc == "unstable":
                    bp_unstable_trw_still_unstable += 1
                elif tc == "gray_zone":
                    bp_unstable_trw_gray_zone += 1
                elif tc == "outside_interior":
                    bp_unstable_trw_outside_interior += 1
                else:
                    bp_unstable_trw_failed_or_missing += 1
            elif bc == "contractive" and tc == "unstable":
                destabilized += 1

        return {
            "total_instances": total,
            "threshold": float(threshold),
            "near_threshold_tol": float(near_threshold_tol),
            "strict_evidence": bool(strict_evidence),
            "fp_tol_max": float(fp_tol_max),
            "eig_tol_max": float(eig_tol_max),
            "both_certified_interior_count": both_certified_interior,
            "bp_unstable_total": bp_unstable_total,
            "stabilized_certified_count": stabilized_certified,
            "stabilization_fraction": f"{stabilized_certified}/{bp_unstable_total}" if bp_unstable_total > 0 else "0/0",
            "bp_unstable_trw_still_unstable_count": bp_unstable_trw_still_unstable,
            "bp_unstable_trw_gray_zone_count": bp_unstable_trw_gray_zone,
            "bp_unstable_trw_outside_interior_count": bp_unstable_trw_outside_interior,
            "bp_unstable_trw_failed_or_missing_count": bp_unstable_trw_failed_or_missing,
            "destabilized_count": destabilized,
            "gray_zone_any_count": gray_zone_any,
            "outside_interior_any_count": outside_interior_any,
            "bp_outside_interior_count": bp_outside_interior,
            "trw_outside_interior_count": trw_outside_interior,
            "bp_fp_not_converged_count": bp_fp_not_converged,
            "trw_fp_not_converged_count": trw_fp_not_converged,
            "invalid_evidence_any_count": invalid_evidence_any,
            "bp_invalid_evidence_count": bp_invalid_evidence,
            "trw_invalid_evidence_count": trw_invalid_evidence,
            "bp_failed_or_missing_count": bp_fail_miss,
            "trw_failed_or_missing_count": trw_fail_miss,
            "bp_interior_coverage_count": len(bp_vals),
            "trw_interior_coverage_count": len(trw_vals),
            "bp_sr_mean_interior": float(np.mean(bp_vals)) if bp_vals else None,
            "trw_sr_mean_interior": float(np.mean(trw_vals)) if trw_vals else None,
            "paired_common_interior_count": len(paired_bp_vals),
            "bp_sr_mean_paired_common": float(np.mean(paired_bp_vals)) if paired_bp_vals else None,
            "trw_sr_mean_paired_common": float(np.mean(paired_trw_vals)) if paired_trw_vals else None,
            "eig_method_counts": eig_method_counts,
            "spectral_evidence_scope": (
                "Residual-verified interior fixed points (||h-F(h)||_inf <= fp_tol_max, h in (-12,12)) "
                "on audited base-mu frozen-parameter Jacobian; dense_exact gives full spectrum while "
                "arnoldi_ritz_approx/arnoldi_ritz provides numerical dominant Ritz estimates."
            ),
        }

    all_recs = list(paired_records)
    by_family: Dict[str, List[Dict[str, Any]]] = {}
    for r in all_recs:
        fam = str(r.get("family", "default"))
        by_family.setdefault(fam, []).append(r)

    return {
        "overall": _agg(all_recs),
        "by_family": {fam: _agg(recs) for fam, recs in by_family.items()},
    }
