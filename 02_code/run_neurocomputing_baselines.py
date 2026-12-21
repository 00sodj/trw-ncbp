"""Run Option B Neurocomputing external GPU baselines on SHA-256 locked benchmark instances.

Evaluates on the exact same 90 instances (`RB-Inspired-500`, `SATLIB`, `DIMACS`) as the
single-machine RTX 4070 comparison:
  1. X2GNN (ICLR 2025, unsupervised GNN) using official pretrained checkpoints (`rb200-300.pt`
     and `er750.pt`) in pure PyTorch.
  2. pCQO-MIS (ICML 2025) using official Appendix E.1 DIMACS hyperparameters (`PCQO_DIMACS`)
     under both a short budget (1.0 s) and the published DIMACS 30.0 s budget.

Historical archives (`03_results_and_checkpoints/`, `05_cor_experiments/`, `05_asoc_experiments/`)
are strictly read-only and never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
from statistics import mean, median
from typing import Any

import networkx as nx
import torch

from run_cor_benchmark import (
    RESULTS,
    ROOT,
    SOURCE_RUN,
    load_instances,
    sha256,
)
from trw_ncbp.external_baselines import (
    PCQO_DIMACS,
    load_x2gnn_checkpoint,
    solve_pcqo_budget,
    solve_x2gnn,
)
from trw_ncbp.graphs import derive_seed


DEFAULT_DATA_CACHE = Path(r"C:\Users\YZH\.cache\trw_ncbp_public_benchmarks")
DEFAULT_X2GNN_DIR = Path(r"C:\Users\YZH\.cache\trw_ncbp_external_baselines\x2gnn")
DEFAULT_COR_OBS = ROOT / "05_cor_experiments" / "rtx4070_full_a100_seed42" / "observations.json"


def _parse_x2gnn_profile(spec: str) -> tuple[str, int, int]:
    parts = spec.split(":")
    if len(parts) != 3:
        raise ValueError(f"Expected X2GNN profile 'ckpt_stem:k2:R', got {spec!r}")
    return parts[0], int(parts[1]), int(parts[2])


def summarize_observations(
    rows: list[dict[str, Any]],
    trw_ref_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["family"], row["profile"]), []).append(row)

    by_family_profile: list[dict[str, Any]] = []
    for (family, profile), grp in sorted(groups.items()):
        feas_rows = [r for r in grp if r["feasible"] and r["size"] is not None]
        pcts = [r["pct_opt"] for r in feas_rows if r["pct_opt"] is not None]
        vrams = [r["peak_vram_mb"] for r in grp if r["peak_vram_mb"] is not None]
        batches = [r["extra"]["batches_completed"] for r in grp if "batches_completed" in r.get("extra", {})]

        # Paired comparison against archived RTX 4070 TRW-NCBP K=32 seed-42 where feasible
        paired_diffs = []
        wins = ties = losses = 0
        for r in feas_rows:
            ref = trw_ref_by_id.get(r["instance_id"])
            if ref is not None and ref.get("size") is not None:
                diff = ref["size"] - r["size"]  # TRW minus baseline
                paired_diffs.append(diff)
                if diff > 0:
                    wins += 1
                elif diff < 0:
                    losses += 1
                else:
                    ties += 1

        by_family_profile.append(
            {
                "family": family,
                "profile": profile,
                "method": grp[0]["method"],
                "checkpoint_name": grp[0]["checkpoint_name"],
                "instances": len(grp),
                "feasible": len(feas_rows),
                "coverage": len(feas_rows) / len(grp),
                "mean_size_when_feasible": mean(r["size"] for r in feas_rows) if feas_rows else None,
                "mean_pct_opt_when_feasible": mean(pcts) if pcts else None,
                "median_elapsed_ms": median(r["elapsed_ms"] for r in grp),
                "mean_elapsed_ms": mean(r["elapsed_ms"] for r in grp),
                "max_peak_vram_mb": max(vrams) if vrams else None,
                "median_batches_completed": median(batches) if batches else None,
                "trw_minus_baseline_mean_on_feasible": mean(paired_diffs) if paired_diffs else None,
                "trw_wins_ties_losses_on_feasible": [wins, ties, losses] if paired_diffs else None,
            }
        )

    return {
        "schema_version": 1,
        "by_family_profile": by_family_profile,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--data-cache", type=Path, default=DEFAULT_DATA_CACHE)
    parser.add_argument("--x2gnn-dir", type=Path, default=DEFAULT_X2GNN_DIR)
    parser.add_argument("--families", nargs="+", default=["RB-Inspired-500", "SATLIB", "DIMACS"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--x2gnn-profiles",
        nargs="*",
        default=["rb200-300:8:64", "rb200-300:8:256", "er750:8:64"],
        help="X2GNN profiles as ckpt_stem:k2:R",
    )
    parser.add_argument(
        "--pcqo-dimacs-budgets",
        type=float,
        nargs="*",
        default=[1.0, 30.0],
        help="Wall-clock budgets (seconds) for PCQO_DIMACS on DIMACS",
    )
    parser.add_argument(
        "--pcqo-rb-budget",
        type=float,
        default=1.0,
        help="Optional wall-clock budget (seconds) for PCQO_DIMACS on RB-Inspired-500 (<=0 disables)",
    )
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    if out_dir.exists() or out_dir.is_relative_to(RESULTS.resolve()):
        parser.error("Choose a new --out-dir outside 03_results_and_checkpoints")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    instances = load_instances(args.families, args.data_cache, args.limit)
    print(f"Loaded {len(instances)} SHA-256 verified instances across {args.families}", flush=True)

    # Load archived RTX 4070 TRW-NCBP K=32 seed-42 observations for paired reference stats
    trw_ref_by_id: dict[str, dict[str, Any]] = {}
    if DEFAULT_COR_OBS.is_file():
        cor_obs = json.loads(DEFAULT_COR_OBS.read_text(encoding="utf-8"))
        for r in cor_obs:
            if r.get("method") == "trw" and r.get("effort") == 32 and r.get("repeat") == 0:
                trw_ref_by_id[r["instance_id"]] = r

    # Pre-load requested X2GNN checkpoints
    parsed_profiles = [_parse_x2gnn_profile(spec) for spec in args.x2gnn_profiles]
    x2gnn_models: dict[str, tuple[Any, str]] = {}
    for stem, _, _ in parsed_profiles:
        if stem not in x2gnn_models:
            ckpt_path = args.x2gnn_dir / f"{stem}.pt"
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Missing X2GNN checkpoint: {ckpt_path}")
            x2gnn_models[stem] = load_x2gnn_checkpoint(ckpt_path, device)

    # Warm-up CUDA kernels outside timed runs
    tiny = nx.cycle_graph(10)
    for stem, (model, _) in x2gnn_models.items():
        solve_x2gnn(model, tiny, k2=2, R=2, seed=42, device=device)
    if args.pcqo_dimacs_budgets or args.pcqo_rb_budget > 0:
        solve_pcqo_budget(tiny, PCQO_DIMACS, time_budget_s=0.1, max_batches=1, seed=42, device=device)

    rows: list[dict[str, Any]] = []

    # 1. X2GNN profiles across all loaded instances
    for stem, k2, R in parsed_profiles:
        model, ckpt_sha = x2gnn_models[stem]
        profile_name = f"x2gnn_{stem}_k{k2}_R{R}"
        print(f"--- Running {profile_name} ({len(instances)} instances) ---", flush=True)
        for idx, inst in enumerate(instances, 1):
            inst_seed = derive_seed(args.seed, inst.instance_id, profile_name)
            res = solve_x2gnn(model, inst.graph, k2=k2, R=R, target=0.5, seed=inst_seed, device=device)
            size = res["size"]
            if size is not None and inst.known_opt is not None and size > inst.known_opt:
                raise ValueError(f"{profile_name} exceeded certified OPT on {inst.instance_id}")
            pct_opt = (100.0 * size / inst.known_opt) if (size is not None and inst.known_opt) else None
            rows.append(
                {
                    "family": inst.family,
                    "instance_id": inst.instance_id,
                    "graph_hash": inst.graph_hash,
                    "n": len(inst.graph),
                    "edges": inst.graph.number_of_edges(),
                    "known_opt": inst.known_opt,
                    "method": "x2gnn",
                    "checkpoint_name": f"{stem}.pt",
                    "checkpoint_sha256": ckpt_sha,
                    "profile": profile_name,
                    "feasible": res["feasible"],
                    "size": size,
                    "pct_opt": pct_opt,
                    "vertices": res["vertices"],
                    "elapsed_ms": res["elapsed_ms"],
                    "peak_vram_mb": res["peak_vram_mb"],
                    "rng_seed": inst_seed,
                    "extra": {
                        "k2": k2,
                        "R": R,
                        "target": 0.5,
                        "raw_feasible_copies": res["raw_feasible_copies"],
                        "total_copies_evaluated": res["total_copies_evaluated"],
                    },
                }
            )
            if idx % 10 == 0 or idx == len(instances):
                print(
                    f"  [{idx}/{len(instances)}] {inst.instance_id}: size={size} "
                    f"ms={res['elapsed_ms']:.1f} vram={res['peak_vram_mb']}",
                    flush=True,
                )

    # 2. pCQO-MIS Official Appendix E.1 DIMACS config on DIMACS instances
    dimacs_instances = [inst for inst in instances if inst.family == "DIMACS"]
    for budget_s in args.pcqo_dimacs_budgets:
        profile_name = f"pcqo_dimacs_{budget_s:g}s"
        print(f"--- Running {profile_name} ({len(dimacs_instances)} DIMACS instances) ---", flush=True)
        for idx, inst in enumerate(dimacs_instances, 1):
            inst_seed = derive_seed(args.seed, inst.instance_id, profile_name)
            res = solve_pcqo_budget(inst.graph, PCQO_DIMACS, time_budget_s=budget_s, seed=inst_seed, device=device)
            size = res["size"]
            if size is not None and inst.known_opt is not None and size > inst.known_opt:
                raise ValueError(f"{profile_name} exceeded certified OPT on {inst.instance_id}")
            pct_opt = (100.0 * size / inst.known_opt) if (size is not None and inst.known_opt) else None
            rows.append(
                {
                    "family": inst.family,
                    "instance_id": inst.instance_id,
                    "graph_hash": inst.graph_hash,
                    "n": len(inst.graph),
                    "edges": inst.graph.number_of_edges(),
                    "known_opt": inst.known_opt,
                    "method": "pcqo_dimacs_torch",
                    "checkpoint_name": None,
                    "checkpoint_sha256": None,
                    "profile": profile_name,
                    "feasible": res["feasible"],
                    "size": size,
                    "pct_opt": pct_opt,
                    "vertices": res["vertices"],
                    "elapsed_ms": res["elapsed_ms"],
                    "peak_vram_mb": res["peak_vram_mb"],
                    "rng_seed": inst_seed,
                    "extra": {
                        "time_budget_s": budget_s,
                        "batches_completed": res["batches_completed"],
                        "pcqo_params": PCQO_DIMACS,
                    },
                }
            )
            print(
                f"  [{idx}/{len(dimacs_instances)}] {inst.instance_id}: size={size}/{inst.known_opt} "
                f"batches={res['batches_completed']} ms={res['elapsed_ms']:.1f}",
                flush=True,
            )

    # 3. Optional PCQO_DIMACS short probe on RB-Inspired-500
    rb_instances = [inst for inst in instances if inst.family == "RB-Inspired-500"]
    if args.pcqo_rb_budget > 0 and rb_instances:
        budget_s = float(args.pcqo_rb_budget)
        profile_name = f"pcqo_dimacs_{budget_s:g}s"
        print(f"--- Running {profile_name} ({len(rb_instances)} RB-Inspired-500 instances) ---", flush=True)
        for idx, inst in enumerate(rb_instances, 1):
            inst_seed = derive_seed(args.seed, inst.instance_id, profile_name)
            res = solve_pcqo_budget(inst.graph, PCQO_DIMACS, time_budget_s=budget_s, seed=inst_seed, device=device)
            size = res["size"]
            rows.append(
                {
                    "family": inst.family,
                    "instance_id": inst.instance_id,
                    "graph_hash": inst.graph_hash,
                    "n": len(inst.graph),
                    "edges": inst.graph.number_of_edges(),
                    "known_opt": inst.known_opt,
                    "method": "pcqo_dimacs_torch",
                    "checkpoint_name": None,
                    "checkpoint_sha256": None,
                    "profile": profile_name,
                    "feasible": res["feasible"],
                    "size": size,
                    "pct_opt": None,
                    "vertices": res["vertices"],
                    "elapsed_ms": res["elapsed_ms"],
                    "peak_vram_mb": res["peak_vram_mb"],
                    "rng_seed": inst_seed,
                    "extra": {
                        "time_budget_s": budget_s,
                        "batches_completed": res["batches_completed"],
                        "pcqo_params": PCQO_DIMACS,
                    },
                }
            )
            if idx % 10 == 0 or idx == len(rb_instances):
                print(
                    f"  [{idx}/{len(rb_instances)}] {inst.instance_id}: size={size} "
                    f"batches={res['batches_completed']} ms={res['elapsed_ms']:.1f}",
                    flush=True,
                )

    summary = summarize_observations(rows, trw_ref_by_id)
    obs_bytes = (json.dumps(rows, indent=2, allow_nan=False) + "\n").encode("utf-8")
    sum_bytes = (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8")

    manifest = {
        "schema_version": 1,
        "source_run": SOURCE_RUN,
        "pilot": args.limit is not None,
        "instances": len(instances),
        "families": args.families,
        "x2gnn_profiles": args.x2gnn_profiles,
        "x2gnn_checkpoints_sha256": {f"{stem}.pt": sha for stem, (_, sha) in x2gnn_models.items()},
        "pcqo_dimacs_params": PCQO_DIMACS,
        "pcqo_dimacs_budgets_s": args.pcqo_dimacs_budgets,
        "pcqo_rb_budget_s": args.pcqo_rb_budget,
        "device": args.device,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "runner_sha256": sha256(Path(__file__)),
        "external_baselines_sha256": sha256(ROOT / "02_code" / "trw_ncbp" / "external_baselines.py"),
        "artifacts_sha256": {
            "observations.json": hashlib.sha256(obs_bytes).hexdigest(),
            "summary.json": hashlib.sha256(sum_bytes).hexdigest(),
        },
    }

    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "observations.json").write_bytes(obs_bytes)
    (out_dir / "summary.json").write_bytes(sum_bytes)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print("\n=== SUMMARY ===")
    for row in summary["by_family_profile"]:
        msz = f"{row['mean_size_when_feasible']:.2f}" if row["mean_size_when_feasible"] is not None else "--"
        pct = f"{row['mean_pct_opt_when_feasible']:.2f}%" if row["mean_pct_opt_when_feasible"] is not None else "--"
        print(
            f"{row['family']:16s} | {row['profile']:24s} | feas={row['feasible']:2d}/{row['instances']:2d} | "
            f"mean={msz:>6s} | %OPT={pct:>7s} | med_ms={row['median_elapsed_ms']:7.1f} | "
            f"TRW-base={row['trw_minus_baseline_mean_on_feasible']}"
        )


if __name__ == "__main__":
    main()
