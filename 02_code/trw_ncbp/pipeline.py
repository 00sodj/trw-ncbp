"""
Unified evaluation pipeline wiring validation Pareto sweep (with per-instance records &
graph manifest), held-out synthetic benchmark, and external public suites (SATLIB & DIMACS)
into a single publishable run_id (ISSUE-017, ISSUE-028, ISSUE-034, ISSUE-036).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import torch

from .graphs import graph_to_directed_edges
from .model import TreeReweightedNCBP
from .reporting import summarize_public_suite_records
from .solvers import multistart_greedy_2opt, run_kamis_redumis, solve_trw_replicas
from .spectral import summarize_spectral_audits
from .types import GraphData


def run_validation_pareto_sweep(
    warm_model: TreeReweightedNCBP,
    cold_model: Optional[TreeReweightedNCBP],
    val_cache: Dict[str, List[Tuple[str, nx.Graph, GraphData]]],
    depths: Sequence[int] = (4, 6, 8, 12),
    warm_start_modes: Sequence[bool] = (True, False),
    K_eval: int = 32,
    eta: float = 0.14,
    seed: int = 42,
    selection_family: Optional[str] = None,
) -> Dict[str, Any]:
    """
    ISSUE-017 & ISSUE-034: Execute an explicit (warm_start x depth) Pareto grid on the held-out
    validation cache for Warm-Trained TRW-NCBP, optional Cold-Trained TRW-NCBP, and Pure-BP.
    Retains full `validation_instance_manifest` (with graph hashes to verify test-set disjointness)
    and `per_instance_records` so every grid point and the frozen operating point can be recomputed.
    """
    L_cold = warm_model.num_layers
    grid_records: List[Dict[str, Any]] = []
    per_instance_records: List[Dict[str, Any]] = []

    val_manifest: List[Dict[str, Any]] = []
    for fam, items in val_cache.items():
        for iid, _G, gd in items:
            val_manifest.append({
                "family": fam,
                "instance_id": iid,
                "N": gd.N,
                "M": gd.n_edges,
                "graph_hash": gd.graph_hash,
            })

    models_to_eval: List[Tuple[str, TreeReweightedNCBP, bool]] = [("warm_trained", warm_model, True)]
    if cold_model is not None:
        models_to_eval.append(("cold_trained", cold_model, True))
    models_to_eval.append(("pure_bp", warm_model, False))

    for variant_name, mdl, use_corr in models_to_eval:
        for ws in warm_start_modes:
            for depth in depths:
                if (not ws) and int(depth) != L_cold:
                    continue
                for fam, items in val_cache.items():
                    raw_sizes: List[float] = []
                    raw_ms_list: List[float] = []
                    for iid, _G, gd in items:
                        out = solve_trw_replicas(
                            mdl,
                            gd,
                            K=K_eval,
                            eta=eta,
                            use_correction=use_corr,
                            warm_start=bool(ws),
                            L_cold=L_cold,
                            L_warm=int(depth),
                            run_postprocess=False,
                            audit_spectral=False,
                            seed=seed,
                        )
                        raw_sizes.append(float(out["raw_best"]))
                        raw_ms_list.append(float(out["raw_ms"]))
                        per_instance_records.append({
                            "variant": variant_name,
                            "family": fam,
                            "instance_id": iid,
                            "graph_hash": gd.graph_hash,
                            "seed": int(seed),
                            "warm_start": bool(ws),
                            "L_cold": L_cold,
                            "L_warm": int(depth),
                            "raw_best": int(out["raw_best"]),
                            "raw_ms": float(out["raw_ms"]),
                        })
                    grid_records.append({
                        "variant": variant_name,
                        "family": fam,
                        "warm_start": bool(ws),
                        "L_cold": L_cold,
                        "L_warm": int(depth),
                        "seed": int(seed),
                        "n_instances": len(items),
                        "raw_mean": float(np.mean(raw_sizes)) if raw_sizes else None,
                        "raw_std": float(np.std(raw_sizes)) if raw_sizes else None,
                        "raw_ms_mean": float(np.mean(raw_ms_list)) if raw_ms_list else None,
                        "raw_ms_std": float(np.std(raw_ms_list)) if raw_ms_list else None,
                    })

    cand_warm = [
        r for r in grid_records
        if r["variant"] == "warm_trained"
        and r["warm_start"] is True
        and r["raw_mean"] is not None
        and (selection_family is None or r["family"] == selection_family)
    ]
    selected = None
    if cand_warm:
        best = max(cand_warm, key=lambda r: (r["raw_mean"], -(r["raw_ms_mean"] or 0.0)))
        selected = {
            "warm_start": best["warm_start"],
            "L_warm": best["L_warm"],
            "selection_family": best["family"],
            "selection_rule": "maximize raw_mean on selection_family among warm_start=True; tie-break by minimum raw_ms_mean",
            "val_raw_mean": best["raw_mean"],
            "val_raw_ms_mean": best["raw_ms_mean"],
        }

    return {
        "schema_version": "3.0",
        "seed": int(seed),
        "L_cold": L_cold,
        "depths": [int(d) for d in depths],
        "warm_start_modes": [bool(w) for w in warm_start_modes],
        "selection_rule": "maximize raw_mean on selection_family among warm_start=True; tie-break by minimum raw_ms_mean",
        "validation_instance_manifest": val_manifest,
        "grid_records": grid_records,
        "per_instance_records": per_instance_records,
        "selected_config": selected,
    }


def resolve_execution_depth_policy(
    val_pareto: Optional[Dict[str, Any]],
    policy_mode: str = "validation_selected",
    fixed_L_warm: int = 6,
    fixed_warm_start: bool = True,
    fixed_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """
    ISSUE-042: Explicitly resolve and record the evaluation depth policy (`validation_selected` vs
    `fixed_depth`) so validation selection, executed depth, selection metric, and any override
    reason are unambiguously persisted in `manifest.json` metadata and shared across both
    synthetic and public benchmark evaluation.
    """
    if policy_mode not in ("validation_selected", "fixed_depth"):
        raise ValueError(f"Unsupported depth policy_mode {policy_mode!r}; expected 'validation_selected' or 'fixed_depth'")
    if isinstance(fixed_L_warm, bool) or (not isinstance(fixed_L_warm, int)) or fixed_L_warm <= 0:
        raise ValueError(f"fixed_L_warm must be a positive int, got {fixed_L_warm!r}")

    sel = (val_pareto or {}).get("selected_config") if isinstance(val_pareto, dict) else None
    val_sel_L = sel.get("L_warm") if isinstance(sel, dict) else None
    val_sel_ws = sel.get("warm_start") if isinstance(sel, dict) else None
    val_sel_metric = sel.get("val_raw_mean") if isinstance(sel, dict) else None
    val_sel_ms = sel.get("val_raw_ms_mean") if isinstance(sel, dict) else None
    val_sel_fam = sel.get("selection_family") if isinstance(sel, dict) else None

    if policy_mode == "validation_selected":
        if not isinstance(sel, dict) or val_sel_L is None or val_sel_ws is None:
            raise ValueError(
                "depth policy_mode='validation_selected' requires a valid val_pareto['selected_config'] "
                "with non-null L_warm and warm_start."
            )
        exec_L = int(val_sel_L)
        exec_ws = bool(val_sel_ws)
        reason = None
    else:
        exec_L = int(fixed_L_warm)
        exec_ws = bool(fixed_warm_start)
        reason = (fixed_reason or "Explicit fixed-depth cross-hardware protocol alignment").strip()
        if not reason:
            raise ValueError("depth policy_mode='fixed_depth' requires a non-empty fixed_reason.")

    matches_val = (val_sel_L is not None and int(val_sel_L) == exec_L and bool(val_sel_ws) == exec_ws)
    if policy_mode == "validation_selected" and not matches_val:
        raise RuntimeError("Invariant violation: validation_selected executed depth != selected_config")

    return {
        "policy_mode": policy_mode,
        "validation_selected_L_warm": int(val_sel_L) if val_sel_L is not None else None,
        "validation_selected_warm_start": bool(val_sel_ws) if val_sel_ws is not None else None,
        "validation_selection_family": val_sel_fam,
        "validation_selected_raw_mean": float(val_sel_metric) if val_sel_metric is not None else None,
        "validation_selected_raw_ms_mean": float(val_sel_ms) if val_sel_ms is not None else None,
        "executed_L_warm": exec_L,
        "executed_warm_start": exec_ws,
        "matches_validation_selection": bool(matches_val),
        "fixed_reason": reason,
    }


def run_public_suite_evaluation(
    model: TreeReweightedNCBP,
    instances: Sequence[Tuple[str, nx.Graph, int, Dict[str, Any]]],
    suite_name: str,
    K_eval: int = 32,
    eta: float = 0.14,
    warm_start: bool = True,
    L_warm: int = 6,
    seed: int = 42,
    audit_max_instances: Optional[int] = None,
    kamis_bin: Optional[str] = None,
    kamis_time_limit: float = 1.0,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    ISSUE-017, ISSUE-028 & ISSUE-036: Evaluate TRW-NCBP, Pure-BP, MS-G(K), MS-G(Time), and optional KaMIS
    on a fixed public suite (SATLIB or DIMACS).
      - Uses a clean `audit_spectral=False` primary pass for `raw_ms` and `MS-G(Time)` budget so zero
        audit-capture GPU/host overhead enters timed comparisons.
      - Runs spectral auditing in an isolated deterministic pass with identical weights, graph, and seed.
      - Summarizes with exact tie-preserving same-unit `summarize_public_suite_records`.
    """
    if device is None:
        device = next(model.parameters()).device
    L_cold = model.num_layers
    per_instance: List[Dict[str, Any]] = []
    spectral_pairs: List[Dict[str, Any]] = []

    for idx, (iid, G, known_opt, meta) in enumerate(instances):
        gd = graph_to_directed_edges(G, device=device)
        do_audit = (audit_max_instances is None) or (idx < int(audit_max_instances))

        # Clean primary pass (audit_spectral=False) for unbiased raw_ms & MS-G(Time) budget
        trw_out = solve_trw_replicas(
            model, gd, K=K_eval, eta=eta,
            use_correction=True, warm_start=warm_start, L_cold=L_cold, L_warm=L_warm,
            run_postprocess=True, audit_spectral=False, seed=seed,
        )
        bp_out = solve_trw_replicas(
            model, gd, K=K_eval, eta=eta,
            use_correction=False, warm_start=warm_start, L_cold=L_cold, L_warm=L_warm,
            run_postprocess=False, audit_spectral=False, seed=seed,
        )

        # Isolated deterministic spectral audit pass (does NOT touch raw_ms or budget)
        if do_audit:
            trw_audit_obj = solve_trw_replicas(
                model, gd, K=K_eval, eta=eta,
                use_correction=True, warm_start=warm_start, L_cold=L_cold, L_warm=L_warm,
                run_postprocess=False, audit_spectral=True, seed=seed,
            )["audit"]
            bp_audit_obj = solve_trw_replicas(
                model, gd, K=K_eval, eta=eta,
                use_correction=False, warm_start=warm_start, L_cold=L_cold, L_warm=L_warm,
                run_postprocess=False, audit_spectral=True, seed=seed,
            )["audit"]
        else:
            trw_audit_obj = trw_out["audit"]
            bp_audit_obj = bp_out["audit"]

        ms_k = multistart_greedy_2opt(gd.adj_sets, gd.N, K=K_eval, seed=seed)
        ms_t = multistart_greedy_2opt(
            gd.adj_sets, gd.N, time_budget_s=max(1e-3, trw_out["raw_ms"] / 1000.0), seed=seed + 1
        )

        if kamis_bin:
            km = run_kamis_redumis(G, kamis_bin=kamis_bin, time_limit=kamis_time_limit)
            km_sz, km_st, km_ms = km.size, km.status, km.raw_ms
        else:
            km_sz, km_st, km_ms = None, "skipped", None

        rec = {
            "instance_id": iid,
            "suite": suite_name,
            "N": gd.N,
            "M": gd.n_edges,
            "graph_hash": gd.graph_hash,
            "file_sha256": meta.get("file_sha256"),
            "known_opt": int(known_opt),
            "opt_certified": bool(meta.get("opt_certified", False)),
            "timing_protocol": trw_out["timing_protocol"],
            "ms_time_budget_source": "trw_clean_no_audit_raw_ms",
            "trw_raw": trw_out["raw_best"],
            "trw_opt": trw_out["opt_best"],
            "trw_raw_pct_opt": float(trw_out["raw_best"]) / float(known_opt) * 100.0,
            "trw_opt_pct_opt": float(trw_out["opt_best"]) / float(known_opt) * 100.0 if trw_out["opt_best"] is not None else None,
            "trw_raw_ms": trw_out["raw_ms"],
            "trw_post_ms": trw_out["postprocess_ms"],
            "trw_update_energy": trw_out["final_layer_update_energy"],
            "trw_audit": trw_audit_obj.to_dict(),
            "bp_raw": bp_out["raw_best"],
            "bp_raw_pct_opt": float(bp_out["raw_best"]) / float(known_opt) * 100.0,
            "bp_raw_ms": bp_out["raw_ms"],
            "bp_update_energy": bp_out["final_layer_update_energy"],
            "bp_audit": bp_audit_obj.to_dict(),
            "ms_k": ms_k.size,
            "ms_k_pct_opt": float(ms_k.size) / float(known_opt) * 100.0 if ms_k.size is not None else None,
            "ms_k_ms": ms_k.end_to_end_ms,
            "ms_time": ms_t.size,
            "ms_time_pct_opt": float(ms_t.size) / float(known_opt) * 100.0 if ms_t.size is not None else None,
            "ms_time_accepted_at_ms": ms_t.accepted_at_ms,
            "ms_time_verified_at_ms": ms_t.verified_at_ms,
            "ms_time_overrun_ms": ms_t.overrun_ms,
            "kamis": km_sz,
            "kamis_pct_opt": float(km_sz) / float(known_opt) * 100.0 if km_sz is not None else None,
            "kamis_status": km_st,
            "kamis_ms": km_ms,
        }
        per_instance.append(rec)
        if do_audit:
            spectral_pairs.append({
                "instance_id": iid,
                "family": suite_name,
                "bp_audit": bp_audit_obj,
                "trw_audit": trw_audit_obj,
            })

        if verbose and (idx == 0 or (idx + 1) % 10 == 0 or idx + 1 == len(instances)):
            print(
                f"  [{suite_name} {idx+1:2d}/{len(instances)}] {iid:<22} | "
                f"OPT={known_opt} BP={bp_out['raw_best']} TRW={trw_out['raw_best']} (+2O={trw_out['opt_best']}) "
                f"MS(T)={ms_t.size} KaMIS={km_sz}",
                flush=True,
            )

    summary = summarize_public_suite_records(per_instance)
    spectral_summary = summarize_spectral_audits(spectral_pairs, strict_evidence=True)
    return {
        "suite": suite_name,
        "n_instances": len(per_instance),
        "per_instance": per_instance,
        "summary": summary,
        "spectral_summary": spectral_summary,
    }
