"""Unit tests for X2GNN (ICLR 2025) pure-PyTorch inference and pCQO-MIS DIMACS runner."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import networkx as nx
import torch

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from trw_ncbp.external_baselines import (
    PCQO_DIMACS,
    PureX2GNNEval,
    _PureGATv2PairConv,
    load_x2gnn_checkpoint,
    solve_pcqo_budget,
    solve_x2gnn,
)
from trw_ncbp.solvers import verify_independent_set

DEFAULT_X2GNN_DIR = Path(r"C:\Users\YZH\.cache\trw_ncbp_external_baselines\x2gnn")
DEFAULT_DATA_CACHE = Path(r"C:\Users\YZH\.cache\trw_ncbp_public_benchmarks")


class TestExternalBaselines(unittest.TestCase):
    def test_gatv2_pair_matches_general_edge_softmax(self) -> None:
        torch.manual_seed(123)
        conv = _PureGATv2PairConv(dim_h=64)
        n = 7
        k2 = 4
        x = torch.randn(k2 * n, 64)
        # Build explicit undirected_pair edges (2p <-> 2p+1)
        src_list, dst_list = [], []
        for p in range(k2 // 2):
            a = torch.arange(n) + (2 * p) * n
            b = torch.arange(n) + (2 * p + 1) * n
            src_list.extend([a, b])
            dst_list.extend([b, a])
        src = torch.cat(src_list)
        dst = torch.cat(dst_list)
        copy_ids = torch.arange(k2)
        twin_idx = ((copy_ids ^ 1).unsqueeze(1) * n + torch.arange(n).unsqueeze(0)).reshape(-1)

        out_pair = conv.forward_pairs(x, twin_idx)
        out_ref = conv.forward_edges(x, src, dst)
        max_diff = (out_pair - out_ref).abs().max().item()
        self.assertLess(max_diff, 1e-6, f"GATv2 pair mismatch: {max_diff}")

    def test_x2gnn_official_checkpoints_strict_and_deterministic(self) -> None:
        device = torch.device("cpu")
        for stem in ("rb200-300", "er750"):
            ckpt = DEFAULT_X2GNN_DIR / f"{stem}.pt"
            if not ckpt.is_file():
                self.skipTest(f"Checkpoint not present at {ckpt}")
            model, digest = load_x2gnn_checkpoint(ckpt, device)
            self.assertEqual(len(digest), 64)

            for g in (nx.complete_graph(5), nx.cycle_graph(8), nx.empty_graph(6)):
                r1 = solve_x2gnn(model, g, k2=4, R=4, seed=99, device=device)
                r2 = solve_x2gnn(model, g, k2=4, R=4, seed=99, device=device)
                self.assertEqual(r1["vertices"], r2["vertices"])
                self.assertTrue(r1["feasible"])
                adj = [set(g[u]) for u in range(len(g))]
                self.assertEqual(verify_independent_set(r1["vertices"], adj, len(g)), r1["size"])

    def test_pcqo_dimacs_params_and_budget(self) -> None:
        self.assertEqual(PCQO_DIMACS["learning_rate"], 0.01)
        self.assertEqual(PCQO_DIMACS["momentum"], 0.3)
        self.assertEqual(PCQO_DIMACS["edge_penalty"], 500.0)
        self.assertEqual(PCQO_DIMACS["clique_reward"], 1.0)
        self.assertEqual(PCQO_DIMACS["steps_per_batch"], 500)
        self.assertEqual(PCQO_DIMACS["sampling_std"], 2.25)

        device = torch.device("cpu")
        for g in (nx.complete_graph(5), nx.cycle_graph(6), nx.petersen_graph()):
            res = solve_pcqo_budget(g, PCQO_DIMACS, time_budget_s=1.0, max_batches=2, seed=42, device=device)
            self.assertTrue(res["feasible"])
            self.assertGreaterEqual(res["batches_completed"], 1)
            adj = [set(g[u]) for u in range(len(g))]
            self.assertEqual(verify_independent_set(res["vertices"], adj, len(g)), res["size"])

    def test_runner_cli_smoke(self) -> None:
        if not (DEFAULT_X2GNN_DIR / "rb200-300.pt").is_file() or not DEFAULT_DATA_CACHE.is_dir():
            self.skipTest("External cache not available")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "smoke_out"
            cmd = [
                sys.executable,
                "-B",
                str(CODE_DIR / "run_neurocomputing_baselines.py"),
                "--out-dir",
                str(out_dir),
                "--data-cache",
                str(DEFAULT_DATA_CACHE),
                "--x2gnn-dir",
                str(DEFAULT_X2GNN_DIR),
                "--families",
                "DIMACS",
                "--limit",
                "1",
                "--device",
                "cpu",
                "--x2gnn-profiles",
                "rb200-300:2:2",
                "--pcqo-dimacs-budgets",
                "0.5",
                "--pcqo-rb-budget",
                "0",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"Smoke failed:\n{proc.stdout}\n{proc.stderr}")
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            obs = json.loads((out_dir / "observations.json").read_text(encoding="utf-8"))
            self.assertEqual(len(obs), 2)
            self.assertIn("observations.json", manifest["artifacts_sha256"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
