"""
Offline CPU smoke-test CLI for TRW-NCBP (ISSUE-014).

Runs entirely offline without Colab or network access:
  1. Verifies strict loading (`map_location='cpu'`, `weights_only=True`) of all archived Round 11 checkpoints.
  2. Builds a tiny synthetic elite pool with isolated RNG streams and trains a 2-epoch CPU model.
  3. Evaluates raw decoding, optional 2-Opt, HiGHS, MS-G(Time), and residual-certified Theorem 2 spectral audit.
  4. Publishes a strict-JSON versioned run directory with SHA-256 `manifest.json` and verifies it via `load_verified_run`.

Usage:
    python 02_code/run_smoke.py --output-dir <tmp_or_runs_dir>
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import networkx as nx
import torch

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from trw_ncbp import (
    RunPublisher,
    build_empirical_elite_pool,
    generate_rb_inspired,
    graph_to_directed_edges,
    load_trw_checkpoint,
    load_verified_run,
    multistart_greedy_2opt,
    solve_highs_mis,
    solve_trw_replicas,
    summarize_per_instance_records,
    summarize_spectral_audits,
    train_trw_model,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="TRW-NCBP offline CPU smoke test")
    parser.add_argument(
        "--checkpoints-dir",
        type=str,
        default=str(PROJECT_ROOT / "03_results_and_checkpoints" / "checkpoints"),
        help="Directory containing archived .pt checkpoints",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="Directory to publish the smoke run_id artifacts (defaults to a temporary directory)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cpu")
    print(f"[Smoke] Running offline CPU smoke test (torch={torch.__version__}, device={device})")

    # 1. Verify archived checkpoints load strictly with map_location='cpu', weights_only=True
    ckpt_dir = Path(args.checkpoints_dir)
    loaded_ckpts = []
    model_eval = None
    checkpoint_paths = sorted(ckpt_dir.glob("*.pt"))
    if not checkpoint_paths:
        parser.error(f"No .pt checkpoints found in {ckpt_dir}")
    default_ckpt_dir = PROJECT_ROOT / "03_results_and_checkpoints" / "checkpoints"
    if ckpt_dir.resolve() == default_ckpt_dir:
        missing = {
            "trw_ncbp_r11_seed42.pt", "trw_ncbp_r11_seed1024.pt",
            "trw_ncbp_r11_seed2026.pt", "trw_ncbp_r11_coldtrained_seed42.pt",
        } - {path.name for path in checkpoint_paths}
        if missing:
            parser.error(f"Default checkpoint archive is incomplete: {', '.join(sorted(missing))}")
    for path in checkpoint_paths:
        model = load_trw_checkpoint(str(path), device=device)
        loaded_ckpts.append(path.name)
        if path.name == "trw_ncbp_r11_seed42.pt":
            model_eval = model
    print(f"[Smoke] Strictly loaded {len(loaded_ckpts)} checkpoint(s): {loaded_ckpts}")

    # 2. Small offline training smoke test
    pool = build_empirical_elite_pool(n_graphs=2, teacher_K=2, L_cold=4, base_seed=args.seed, device=device)
    model_smoke, train_info = train_trw_model(
        pool,
        seed=args.seed,
        num_layers=4,
        hidden_dim=16,
        epochs=2,
        batch_size=2,
        warm_start_train=True,
        warm_train_steps=(2, 4),
        device=device,
    )
    print(f"[Smoke] Trained 2-epoch CPU model: steps={train_info['steps_applied']}, final_loss={train_info['final_loss']:.4f}")

    # 3. Evaluate on small synthetic instances (reusing precomputed GraphData)
    eval_model = model_eval if model_eval is not None else model_smoke
    l_cold = eval_model.num_layers
    l_warm = min(4, l_cold)
    test_graphs = [
        ("smoke_er40", "ER-40", nx.erdos_renyi_graph(40, 0.12, seed=101)),
        ("smoke_rgg40", "RGG-40", nx.random_geometric_graph(40, 0.30, seed=102)),
        ("smoke_rbinsp40", "RB-Inspired-40", generate_rb_inspired(n_cliques=4, k=10, num_pairs=4, p_cross=0.35)),
    ]

    records = []
    spectral_pairs = []
    for gid, fam, G in test_graphs:
        gd = graph_to_directed_edges(G, device=device)
        trw_out = solve_trw_replicas(
            eval_model, gd, K=4, use_correction=True, warm_start=True, L_cold=l_cold, L_warm=l_warm,
            run_postprocess=True, audit_spectral=True, seed=args.seed,
        )
        bp_out = solve_trw_replicas(
            eval_model, gd, K=4, use_correction=False, warm_start=True, L_cold=l_cold, L_warm=l_warm,
            run_postprocess=False, audit_spectral=True, seed=args.seed,
        )
        ms_res = multistart_greedy_2opt(gd.adj_sets, gd.N, time_budget_s=max(0.01, trw_out["raw_ms"] / 1000.0), seed=args.seed)
        hi_res = solve_highs_mis(G, time_limit=0.5)

        records.append({
            "instance_id": gid,
            "family": fam,
            "N": gd.N,
            "M": gd.n_edges,
            "graph_hash": gd.graph_hash,
            "trw_raw": trw_out["raw_best"],
            "trw_opt": trw_out["opt_best"],
            "bp_raw": bp_out["raw_best"],
            "ms_time": ms_res.size,
            "highs": hi_res.size,
            "highs_status": hi_res.status,
            "highs_ub": hi_res.upper_bound,
            "trw_raw_ms": trw_out["raw_ms"],
            "trw_post_ms": trw_out["postprocess_ms"],
            "trw_update_energy": trw_out["final_layer_update_energy"],
            "bp_audit": bp_out["audit"].to_dict(),
            "trw_audit": trw_out["audit"].to_dict(),
        })
        spectral_pairs.append({
            "instance_id": gid,
            "family": fam,
            "bp_audit": bp_out["audit"],
            "trw_audit": trw_out["audit"],
        })
        print(
            f"  {gid:<15} | TRW={trw_out['raw_best']} (+2Opt={trw_out['opt_best']}) | "
            f"BP={bp_out['raw_best']} | HiGHS={hi_res.size} ({hi_res.status}) | "
            f"SR(BP->TRW)={bp_out['audit'].spectral_radius}->{trw_out['audit'].spectral_radius} "
            f"[{bp_out['audit'].status}/{trw_out['audit'].status}]"
        )

    summary = summarize_per_instance_records(records, methods=["trw_raw", "bp_raw", "ms_time", "highs"])
    spec_summary = summarize_spectral_audits(spectral_pairs)

    # 4. Publish strict-JSON run_id manifest and verify
    def _publish(out_root: str) -> None:
        pub = RunPublisher(out_root, config={"mode": "offline_cpu_smoke", "seed": args.seed}, run_mode="smoke")
        pub.write_json_artifact("per_instance.json", records)
        pub.write_json_artifact("summary.json", summary)
        pub.write_json_artifact("spectral_summary.json", spec_summary)
        pub.publish_manifest(extra_metadata={"loaded_checkpoints": loaded_ckpts, "train_info": train_info})
        man = load_verified_run(pub.run_dir, expected_run_mode="smoke")
        print(f"[Smoke] Published and verified run_id={man['run_id']} ({len(man['artifacts_sha256'])} artifacts)")

    if args.output_dir:
        _publish(args.output_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="trw_smoke_") as td:
            _publish(td)

    print("[Smoke] SUCCESS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
