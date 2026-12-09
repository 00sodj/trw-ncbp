"""Same-budget mechanism ablation across all 305 test graphs for Applied Soft Computing (ASOC).

Compares four matched-budget decoding configurations using the verified A100 seed-42 checkpoint
(same low-degree kernelization, K=32 replicas, L_warm=6, seed=42):
  1. pure_bp        : Classical clipped damped BP + Caro-Wei adaptive decimation
  2. fixed_trw_bp   : Unlearned analytical triangle-gated reweighting (gamma=0.425) + Caro-Wei
  3. trw_fixed_peel : Learned A100 seed-42 TRW-NCBP + fixed 6% peeling (no Caro-Wei)
  4. trw_full       : Learned A100 seed-42 TRW-NCBP + Caro-Wei adaptive decimation
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
from statistics import mean, median
from time import perf_counter
from typing import Any

import networkx as nx
import numpy as np
from scipy.stats import wilcoxon
import torch

from run_cor_benchmark import (
    FAMILIES,
    RESULTS,
    ROOT,
    SOURCE_RUN,
    Instance,
    load_instances,
    sha256,
    verified_checkpoint,
)
from trw_ncbp.graphs import derive_torch_generator, graph_to_directed_edges
from trw_ncbp.model import TreeReweightedNCBP, load_trw_checkpoint
from trw_ncbp.solvers import solve_trw_replicas, verify_independent_set
from trw_ncbp.spectral import audit_theorem2_equilibrium_spectral_radius


CONFIGS = ("pure_bp", "fixed_trw_bp", "trw_fixed_peel", "trw_full")
DEFAULT_GAMMA = 0.425
DEFAULT_K = 32
DEFAULT_L_WARM = 6
DEFAULT_FIXED_RATIO = 0.06


def _step0_kernelized_mask(adj_sets: list[set[int]], n: int) -> torch.Tensor:
    """Exact step-0 degree <= 1 kernelization matching solve_trw_replicas."""
    act = set(range(n))
    degs = [len(adj_sets[u]) for u in range(n)]
    low_q = [u for u in act if degs[u] <= 1]
    while low_q:
        u = low_q.pop()
        if u not in act:
            continue
        to_rem = {u} | (adj_sets[u] & act)
        act -= to_rem
        for r in to_rem:
            for w in adj_sets[r] & act:
                degs[w] -= 1
                if degs[w] <= 1:
                    low_q.append(w)
    mask = torch.zeros(n, dtype=torch.float32)
    for u in act:
        mask[u] = 1.0
    return mask


@torch.no_grad()
def run_step0_spectral_audit(
    model: TreeReweightedNCBP,
    gd,
    use_correction: bool,
    k_replicas: int,
    seed: int,
) -> dict[str, Any]:
    """Run Theorem 2 interior frozen-operator spectral audit strictly outside inference timing."""
    device = gd.src.device
    mask_1d = _step0_kernelized_mask(gd.adj_sets, gd.N).to(device)
    if float(mask_1d.sum().item()) <= 0.0 or gd.src.numel() == 0:
        return {
            "spectral_status": "no_active_edges",
            "spectral_radius_est": None,
            "fp_residual_inf": None,
            "eig_residual": None,
            "n_active_directed_edges": 0,
        }
    mask_t = mask_1d.unsqueeze(0).expand(k_replicas, gd.N).contiguous()
    mu_offsets = torch.linspace(-0.8, 1.8, k_replicas, device=device).view(k_replicas, 1)
    base_k = int(torch.argmin(mu_offsets.abs()).item())
    step_gen = derive_torch_generator(seed, device, "trw_decode_step", 0)
    _, _, _, _, rho_out, alpha_out, dh_out = model(
        gd.N,
        gd.src,
        gd.dst,
        gd.rev_idx,
        gd.tri_norm,
        active_mask=mask_t,
        mu_offset=mu_offsets,
        init_noise=0.35,
        use_correction=use_correction,
        h_init=None,
        num_steps=model.num_layers,
        return_state=True,
        generator=step_gen,
        validate_static=False,
    )
    if rho_out is None or alpha_out is None or dh_out is None:
        return {
            "spectral_status": "no_active_edges",
            "spectral_radius_est": None,
            "fp_residual_inf": None,
            "eig_residual": None,
            "n_active_directed_edges": 0,
        }
    mu_eval = float(model.base_mu.item() + mu_offsets[base_k, 0].item())
    audit = audit_theorem2_equilibrium_spectral_radius(
        N=gd.N,
        src=gd.src,
        dst=gd.dst,
        rev_idx=gd.rev_idx,
        rho_vec=rho_out[base_k].detach().clone(),
        alpha_vec=alpha_out[base_k].detach().clone(),
        delta_h_vec=dh_out[base_k].detach().clone(),
        mu_val=mu_eval,
        active_node_mask=mask_1d,
        replica_index=base_k,
        seed=seed,
    )
    return {
        "spectral_status": audit.status,
        "spectral_radius_est": None if audit.spectral_radius is None else float(audit.spectral_radius),
        "fp_residual_inf": None if audit.fp_residual_inf is None else float(audit.fp_residual_inf),
        "eig_residual": None if audit.eig_residual is None else float(audit.eig_residual),
        "n_active_directed_edges": int(audit.n_active_directed_edges),
    }


def evaluate_instance(
    instance: Instance,
    learned_model: TreeReweightedNCBP,
    fixed_model: TreeReweightedNCBP,
    device: torch.device,
    k_replicas: int,
    l_warm: int,
    fixed_ratio: float,
    model_seed: int,
    skip_spectral: bool = False,
) -> list[dict[str, Any]]:
    transitivity = float(nx.transitivity(instance.graph))
    gd = graph_to_directed_edges(instance.graph, device=device)

    # 1. Cleanly timed decoding (audit_spectral=False so timing is uncontaminated)
    config_specs = [
        ("pure_bp", learned_model, False, "carowei"),
        ("fixed_trw_bp", fixed_model, True, "carowei"),
        ("trw_fixed_peel", learned_model, True, "fixed"),
        ("trw_full", learned_model, True, "carowei"),
    ]

    # Precompute step-0 spectral audits for the 3 distinct frozen operators outside timing
    audits: dict[str, dict[str, Any]] = {}
    if skip_spectral:
        blank = {
            "spectral_status": "skipped",
            "spectral_radius_est": None,
            "fp_residual_inf": None,
            "eig_residual": None,
            "n_active_directed_edges": 0,
        }
        for name in CONFIGS:
            audits[name] = dict(blank)
    else:
        audits["pure_bp"] = run_step0_spectral_audit(learned_model, gd, False, k_replicas, model_seed)
        audits["fixed_trw_bp"] = run_step0_spectral_audit(fixed_model, gd, True, k_replicas, model_seed)
        audits["trw_full"] = run_step0_spectral_audit(learned_model, gd, True, k_replicas, model_seed)
        # trw_fixed_peel shares the exact same step-0 frozen forward operator as trw_full
        audits["trw_fixed_peel"] = dict(audits["trw_full"])

    bp_audit = audits["pure_bp"]
    pure_bp_unstable = bool(
        bp_audit["spectral_status"] == "ok"
        and bp_audit["spectral_radius_est"] is not None
        and bp_audit["spectral_radius_est"] > 1.02
    )

    rows: list[dict[str, Any]] = []
    for cfg_name, mdl, use_corr, dec_mode in config_specs:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = perf_counter()
        gd_run = graph_to_directed_edges(instance.graph, device=device)
        res = solve_trw_replicas(
            mdl,
            gd_run,
            K=k_replicas,
            L_warm=l_warm,
            use_correction=use_corr,
            decimation=dec_mode,
            fixed_ratio=fixed_ratio,
            run_postprocess=False,
            audit_spectral=False,
            seed=model_seed,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        verts = res["raw_result"].vertices
        if verts is None:
            raise ValueError(f"{cfg_name} returned None on {instance.instance_id}")
        sz = verify_independent_set(verts, gd_run.adj_sets, gd_run.N)
        elapsed_ms = (perf_counter() - t0) * 1000.0
        if instance.known_opt is not None and sz > instance.known_opt:
            raise ValueError(f"{cfg_name} exceeded certified OPT on {instance.instance_id}: {sz} > {instance.known_opt}")

        au = audits[cfg_name]
        rows.append({
            "family": instance.family,
            "instance_id": instance.instance_id,
            "graph_hash": instance.graph_hash,
            "n": len(instance.graph),
            "edges": instance.graph.number_of_edges(),
            "transitivity": transitivity,
            "known_opt": instance.known_opt,
            "config": cfg_name,
            "effort_k": k_replicas,
            "l_warm": l_warm,
            "model_seed": model_seed,
            "verified": True,
            "size": int(sz),
            "pct_opt": None if not instance.known_opt else float(100.0 * sz / instance.known_opt),
            "vertices": sorted(int(v) for v in verts),
            "elapsed_ms": float(elapsed_ms),
            "raw_ms": float(res["raw_ms"]),
            "forward_passes": int(res["forward_passes"]),
            "update_energy": (
                None
                if res["final_layer_update_energy"] is None
                else float(res["final_layer_update_energy"])
            ),
            "spectral_status": au["spectral_status"],
            "spectral_radius_est": au["spectral_radius_est"],
            "fp_residual_inf": au["fp_residual_inf"],
            "eig_residual": au["eig_residual"],
            "pure_bp_initially_unstable": pure_bp_unstable,
        })
    return rows


def _paired_stats(a: list[float], b: list[float], rng: np.random.Generator, n_boot: int = 2000) -> dict[str, Any]:
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = int(diffs.size)
    if n == 0:
        return {"n": 0, "mean_diff": None, "ci95": None, "wins": 0, "ties": 0, "losses": 0, "wilcoxon_p_two_sided": None}
    mean_d = float(np.mean(diffs))
    if n == 1:
        ci = [mean_d, mean_d]
    else:
        idx = rng.integers(0, n, size=(n_boot, n))
        boot_means = diffs[idx].mean(axis=1)
        lo, hi = np.percentile(boot_means, [2.5, 97.5])
        ci = [float(lo), float(hi)]
    wins = int(np.sum(diffs > 0))
    ties = int(np.sum(diffs == 0))
    losses = int(np.sum(diffs < 0))
    if np.all(diffs == 0):
        p_val = 1.0
    else:
        try:
            p_val = float(wilcoxon(diffs, alternative="two-sided", zero_method="wilcox").pvalue)
        except Exception:
            p_val = None
    return {
        "n": n,
        "mean_diff": mean_d,
        "ci95": ci,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "wilcoxon_p_two_sided": p_val,
    }


def _summarize_group(group_by_inst: dict[str, dict[str, dict[str, Any]]], rng: np.random.Generator) -> dict[str, Any]:
    inst_ids = sorted(group_by_inst.keys())
    n = len(inst_ids)
    per_config: dict[str, Any] = {}
    for cfg in CONFIGS:
        rows = [group_by_inst[iid][cfg] for iid in inst_ids]
        sizes = [r["size"] for r in rows]
        times = [r["elapsed_ms"] for r in rows]
        raw_times = [r["raw_ms"] for r in rows]
        energies = [r["update_energy"] for r in rows if r["update_energy"] is not None]
        pcts = [r["pct_opt"] for r in rows if r["pct_opt"] is not None]
        ok_sr = [r["spectral_radius_est"] for r in rows if r["spectral_status"] == "ok" and r["spectral_radius_est"] is not None]
        # Eligible denominator: instances where Pure-BP was initially unstable (>1.02)
        unstable_rows = [r for r in rows if r["pure_bp_initially_unstable"]]
        stab_lt_098 = sum(
            1 for r in unstable_rows
            if r["spectral_status"] == "ok"
            and r["spectral_radius_est"] is not None
            and r["spectral_radius_est"] < 0.98
        )
        per_config[cfg] = {
            "n": n,
            "feasible": sum(1 for r in rows if r["verified"]),
            "coverage": sum(1 for r in rows if r["verified"]) / n if n else 0.0,
            "mean_size": float(mean(sizes)) if sizes else None,
            "mean_pct_opt": float(mean(pcts)) if pcts else None,
            "median_elapsed_ms": float(median(times)) if times else None,
            "median_raw_ms": float(median(raw_times)) if raw_times else None,
            "mean_forward_passes": float(mean(r["forward_passes"] for r in rows)) if rows else None,
            "median_update_energy": float(median(energies)) if energies else None,
            "interior_ok_count": len(ok_sr),
            "median_spectral_radius": float(median(ok_sr)) if ok_sr else None,
            "max_spectral_radius": float(max(ok_sr)) if ok_sr else None,
            "pure_bp_unstable_denom": len(unstable_rows),
            "stabilized_lt_098": int(stab_lt_098),
        }

    # Paired comparisons centered on mechanism isolation
    sz_map = {cfg: [group_by_inst[iid][cfg]["size"] for iid in inst_ids] for cfg in CONFIGS}
    comparisons = {
        "trw_full_minus_pure_bp": _paired_stats(sz_map["trw_full"], sz_map["pure_bp"], rng),
        "trw_full_minus_fixed_trw_bp": _paired_stats(sz_map["trw_full"], sz_map["fixed_trw_bp"], rng),
        "fixed_trw_bp_minus_pure_bp": _paired_stats(sz_map["fixed_trw_bp"], sz_map["pure_bp"], rng),
        "trw_full_minus_trw_fixed_peel": _paired_stats(sz_map["trw_full"], sz_map["trw_fixed_peel"], rng),
    }
    return {
        "instances": n,
        "mean_transitivity": float(mean(group_by_inst[iid]["trw_full"]["transitivity"] for iid in inst_ids)) if n else None,
        "configs": per_config,
        "paired_comparisons": comparisons,
    }


def build_stratified_summary(rows: list[dict[str, Any]], manifest_sha: str) -> dict[str, Any]:
    rng = np.random.default_rng(20261209)
    by_inst: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        by_inst.setdefault(r["instance_id"], {})[r["config"]] = r
    for iid, cfg_map in by_inst.items():
        if set(cfg_map.keys()) != set(CONFIGS):
            raise ValueError(f"Incomplete config set for {iid}: {sorted(cfg_map.keys())}")

    # 1. Overall
    overall = _summarize_group(by_inst, rng)

    # 2. By family (in canonical order)
    by_family: dict[str, Any] = {}
    present_families = [f for f in FAMILIES if any(cfg_map["trw_full"]["family"] == f for cfg_map in by_inst.values())]
    for fam in present_families:
        sub = {iid: m for iid, m in by_inst.items() if m["trw_full"]["family"] == fam}
        by_family[fam] = _summarize_group(sub, rng)

    # 3. By transitivity tertiles (low / medium / high)
    trans_vals = np.array([m["trw_full"]["transitivity"] for m in by_inst.values()], dtype=np.float64)
    q1, q2 = np.quantile(trans_vals, [1.0 / 3.0, 2.0 / 3.0]) if len(trans_vals) >= 3 else (0.05, 0.25)
    t_bins = {
        "low_transitivity": {},
        "mid_transitivity": {},
        "high_transitivity": {},
    }
    for iid, m in by_inst.items():
        t = m["trw_full"]["transitivity"]
        if t <= q1:
            t_bins["low_transitivity"][iid] = m
        elif t <= q2:
            t_bins["mid_transitivity"][iid] = m
        else:
            t_bins["high_transitivity"][iid] = m
    by_transitivity = {
        "tertile_cutoffs": [float(q1), float(q2)],
        "strata": {k: _summarize_group(v, rng) for k, v in t_bins.items()},
    }

    # 4. By initial Pure-BP spectral stability
    unstable_sub = {iid: m for iid, m in by_inst.items() if m["trw_full"]["pure_bp_initially_unstable"]}
    stable_or_noninterior = {iid: m for iid, m in by_inst.items() if not m["trw_full"]["pure_bp_initially_unstable"]}
    by_bp_stability = {
        "pure_bp_initially_unstable": _summarize_group(unstable_sub, rng),
        "pure_bp_stable_or_non_interior": _summarize_group(stable_or_noninterior, rng),
    }

    return {
        "schema_version": 1,
        "run_manifest_sha256": manifest_sha,
        "overall": overall,
        "by_family": by_family,
        "by_transitivity": by_transitivity,
        "by_bp_stability": by_bp_stability,
    }


def render_ablation_figure(summary: dict[str, Any], out_pdf: Path) -> Path:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    families = list(summary["by_family"].keys())
    x = np.arange(len(families))

    fig = Figure(figsize=(8.6, 5.2), layout="constrained")
    FigureCanvasAgg(fig)
    ax_top, ax_bot = fig.subplots(2, 1, sharex=True)

    # Top panel: Mean size difference vs Pure-BP (with 95% bootstrap CI)
    series = [
        ("trw_full_minus_pure_bp", "TRW-NCBP (Full) − Pure-BP", "#0f766e", -0.25),
        ("fixed_trw_bp_minus_pure_bp", "Fixed-TRW-BP (γ=0.425) − Pure-BP", "#b45309", 0.0),
        ("trw_full_minus_trw_fixed_peel", "TRW-NCBP (Full) − TRW (Fixed 6% peel)", "#5b4b8a", 0.25),
    ]
    width = 0.24
    ax_top.axhline(0.0, color="#334155", linewidth=0.9, linestyle="--")
    for key, label, color, offset in series:
        means = []
        err_lo = []
        err_hi = []
        for fam in families:
            st = summary["by_family"][fam]["paired_comparisons"][key]
            m = st["mean_diff"] if st["mean_diff"] is not None else 0.0
            lo, hi = st["ci95"] if st["ci95"] is not None else (m, m)
            means.append(m)
            err_lo.append(max(0.0, m - lo))
            err_hi.append(max(0.0, hi - m))
        ax_top.bar(
            x + offset,
            means,
            width=width,
            color=color,
            alpha=0.88,
            label=label,
            yerr=[err_lo, err_hi],
            capsize=2.5,
            error_kw={"elinewidth": 0.9, "ecolor": "#0f172a"},
        )
    ax_top.set_ylabel("Mean MIS size diff (nodes)")
    ax_top.set_title("Same-Budget Mechanism Ablation Across All 305 Test Graphs (K=32, L_warm=6, Seed 42)")
    ax_top.grid(axis="y", alpha=0.25, linestyle="--")
    ax_top.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#ffffff", framealpha=0.9)

    # Bottom panel: Median interior frozen-map spectral radius (where interior ok exists)
    sr_series = [
        ("pure_bp", "Pure-BP", "#625893", -0.25),
        ("fixed_trw_bp", "Fixed-TRW-BP (γ=0.425)", "#b45309", 0.0),
        ("trw_full", "TRW-NCBP (Learned)", "#0f766e", 0.25),
    ]
    ax_bot.axhline(1.0, color="#b91c1c", linewidth=1.0, linestyle="--", label="Instability threshold (ρ = 1.0)")
    for cfg, label, color, offset in sr_series:
        vals = []
        for fam in families:
            v = summary["by_family"][fam]["configs"][cfg]["median_spectral_radius"]
            vals.append(v if v is not None else 0.0)
        bars = ax_bot.bar(x + offset, vals, width=width, color=color, alpha=0.88, label=label)
        for idx, fam in enumerate(families):
            v = summary["by_family"][fam]["configs"][cfg]["median_spectral_radius"]
            if v is None:
                bars[idx].set_alpha(0.15)
                bars[idx].set_hatch("//")
    ax_bot.set_ylabel("Median interior spectral radius")
    ax_bot.set_ylim(0.0, 2.08)
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels(families, rotation=20, ha="right", fontsize=8.5)
    ax_bot.grid(axis="y", alpha=0.25, linestyle="--")
    ax_bot.legend(loc="upper right", fontsize=7.6, ncol=2, frameon=True, facecolor="#ffffff", framealpha=0.95)

    fig.savefig(out_pdf, bbox_inches="tight")
    return out_pdf


def write_ablation_run(
    out_dir: Path,
    manifest: dict[str, Any],
    rows: list[dict[str, Any]],
) -> tuple[Path, Path, Path]:
    resolved = out_dir.resolve()
    if resolved.is_relative_to(RESULTS.resolve()):
        raise ValueError("Ablation outputs must be written outside 03_results_and_checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)

    obs_bytes = (json.dumps(rows, indent=2, allow_nan=False) + "\n").encode("utf-8")
    obs_path = out_dir / "observations.json"
    obs_path.write_bytes(obs_bytes)

    manifest["artifacts_sha256"] = {"observations.json": hashlib.sha256(obs_bytes).hexdigest()}
    manifest_bytes = (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode("utf-8")
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_bytes(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

    summary = build_stratified_summary(rows, manifest_sha)
    summary_path = out_dir / "stratified_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    fig_path = render_ablation_figure(summary, out_dir / "fig_asoc_ablation_stratified.pdf")
    return manifest_path, summary_path, fig_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--data-cache", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--families", nargs="+", default=list(FAMILIES), choices=FAMILIES)
    parser.add_argument("--limit-per-family", type=int, default=None)
    parser.add_argument("--k-replicas", type=int, default=DEFAULT_K)
    parser.add_argument("--l-warm", type=int, default=DEFAULT_L_WARM)
    parser.add_argument("--fixed-ratio", type=float, default=DEFAULT_FIXED_RATIO)
    parser.add_argument("--fixed-rho-gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--skip-spectral", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")

    ckpt_path, ckpt_sha, source_manifest_sha = verified_checkpoint(args.model_seed)
    learned_model = load_trw_checkpoint(str(ckpt_path), device=device)
    fixed_model = TreeReweightedNCBP(
        num_layers=learned_model.num_layers,
        hidden_dim=learned_model.hidden_dim,
        base_mu=float(learned_model.base_mu.item()),
        use_gate=True,
        use_rho=True,
        use_learned_alpha=False,
        use_delta_h=False,
        fixed_rho_gamma=args.fixed_rho_gamma,
    ).to(device)
    fixed_model.eval()

    instances = load_instances(args.families, args.data_cache, args.limit_per_family)
    print(f"Loaded {len(instances)} verified instances across {len(args.families)} families on {device}", flush=True)

    # GPU warmup on first instance (outside recorded timings)
    if device.type == "cuda" and instances:
        gd0 = graph_to_directed_edges(instances[0].graph, device=device)
        _ = solve_trw_replicas(learned_model, gd0, K=4, L_warm=args.l_warm, use_correction=True, seed=args.model_seed)
        torch.cuda.synchronize(device)

    all_rows: list[dict[str, Any]] = []
    t_start = perf_counter()
    for idx, inst in enumerate(instances, 1):
        inst_rows = evaluate_instance(
            inst,
            learned_model=learned_model,
            fixed_model=fixed_model,
            device=device,
            k_replicas=args.k_replicas,
            l_warm=args.l_warm,
            fixed_ratio=args.fixed_ratio,
            model_seed=args.model_seed,
            skip_spectral=args.skip_spectral,
        )
        all_rows.extend(inst_rows)
        if idx % 20 == 0 or idx == len(instances):
            elapsed = perf_counter() - t_start
            print(f"[{idx}/{len(instances)}] {inst.family}/{inst.instance_id} elapsed={elapsed:.1f}s", flush=True)

    manifest = {
        "schema_version": 1,
        "source_run": SOURCE_RUN,
        "source_manifest_sha256": source_manifest_sha,
        "pilot": args.limit_per_family is not None or len(args.families) < len(FAMILIES),
        "instances": len(instances),
        "families": list(args.families),
        "limit_per_family": args.limit_per_family,
        "configs": list(CONFIGS),
        "effort_k": args.k_replicas,
        "l_warm": args.l_warm,
        "fixed_ratio": args.fixed_ratio,
        "fixed_rho_gamma": args.fixed_rho_gamma,
        "model_seed": args.model_seed,
        "checkpoint_file": ckpt_path.name,
        "checkpoint_sha256": ckpt_sha,
        "runner_sha256": sha256(Path(__file__)),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "torch_threads": args.threads,
        "timing_protocol": (
            "Inference elapsed_ms and raw_ms are measured with audit_spectral=False and synchronized CUDA; "
            "Theorem 2 step-0 frozen-operator spectral audits run separately outside inference timing."
        ),
        "pure_bp_unstable_rule": "pure_bp step-0 spectral_status == 'ok' and spectral_radius_est > 1.02",
        "total_wall_s": perf_counter() - t_start,
    }
    manifest_path, summary_path, fig_path = write_ablation_run(args.out_dir, manifest, all_rows)
    print(f"DONE: {manifest_path} (sha256={sha256(manifest_path)})", flush=True)
    print(f"SUMMARY: {summary_path}", flush=True)
    print(f"FIGURE: {fig_path}", flush=True)


if __name__ == "__main__":
    main()
