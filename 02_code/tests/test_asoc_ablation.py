"""Unit tests for the ASOC same-budget mechanism ablation and Fixed-TRW-BP mode."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import networkx as nx
import torch

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from run_asoc_ablation import CONFIGS, build_stratified_summary, evaluate_instance, write_ablation_run
from run_cor_benchmark import Instance, verified_checkpoint
from trw_ncbp.graphs import compute_graph_hash, graph_to_directed_edges
from trw_ncbp.model import TreeReweightedNCBP


class TestAsocAblation(unittest.TestCase):
    def test_fixed_trw_bp_exact_bethe_preservation_on_triangle_free(self) -> None:
        # Cycle C6 is triangle-free => loop_gate == 0 everywhere => fixed_trw_bp must match pure_bp bit-for-bit
        g = nx.cycle_graph(6)
        gd = graph_to_directed_edges(g, device=torch.device("cpu"))
        model = TreeReweightedNCBP(num_layers=6, hidden_dim=12, fixed_rho_gamma=0.425)
        model.eval()
        h0 = torch.linspace(-0.5, 0.5, gd.src.numel()).unsqueeze(0)
        p_fixed, e_fixed, h_fixed, _, rho_fixed, alpha_fixed, dh_fixed = model(
            gd.N, gd.src, gd.dst, gd.rev_idx, gd.tri_norm,
            use_correction=True, h_init=h0.clone(), return_state=True,
        )
        p_bp, e_bp, h_bp, _, rho_bp, alpha_bp, dh_bp = model(
            gd.N, gd.src, gd.dst, gd.rev_idx, gd.tri_norm,
            use_correction=False, h_init=h0.clone(), return_state=True,
        )
        self.assertTrue(torch.allclose(p_fixed, p_bp, atol=1e-7))
        self.assertTrue(torch.allclose(h_fixed, h_bp, atol=1e-7))
        self.assertTrue(torch.allclose(rho_fixed, rho_bp, atol=1e-7))
        self.assertTrue(torch.allclose(alpha_fixed, alpha_bp, atol=1e-7))
        self.assertTrue(torch.allclose(dh_fixed, dh_bp, atol=1e-7))
        self.assertAlmostEqual(float(e_fixed.item()), float(e_bp.item()), places=7)

    def test_fixed_trw_bp_ignores_mlp_weights_on_triangles(self) -> None:
        g = nx.complete_graph(5)
        gd = graph_to_directed_edges(g, device=torch.device("cpu"))
        m1 = TreeReweightedNCBP(num_layers=4, hidden_dim=12, fixed_rho_gamma=0.425)
        m2 = TreeReweightedNCBP(num_layers=4, hidden_dim=12, fixed_rho_gamma=0.425)
        with torch.no_grad():
            for p in m2.parameters():
                p.fill_(9.9)
        h0 = torch.zeros(1, gd.src.numel())
        p1, _, h1, _, rho1, _, _ = m1(gd.N, gd.src, gd.dst, gd.rev_idx, gd.tri_norm, use_correction=True, h_init=h0, return_state=True)
        p2, _, h2, _, rho2, _, _ = m2(gd.N, gd.src, gd.dst, gd.rev_idx, gd.tri_norm, use_correction=True, h_init=h0, return_state=True)
        self.assertTrue(torch.allclose(p1, p2, atol=1e-7))
        self.assertTrue(torch.allclose(h1, h2, atol=1e-7))
        self.assertTrue(torch.allclose(rho1, rho2, atol=1e-7))
        # On K5 every edge has 3 triangles => loop_gate = tanh(log(4)) > 0 => rho < 1.0
        self.assertTrue(bool((rho1 < 0.9).all().item()))

    def test_fixed_rho_gamma_validation(self) -> None:
        with self.assertRaises(ValueError):
            TreeReweightedNCBP(fixed_rho_gamma=-0.1)
        with self.assertRaises(ValueError):
            TreeReweightedNCBP(fixed_rho_gamma=0.9)
        with self.assertRaises(ValueError):
            TreeReweightedNCBP(fixed_rho_gamma=True)  # type: ignore[arg-type]

    def test_verified_a100_checkpoint_binding(self) -> None:
        ckpt, ckpt_sha, manifest_sha = verified_checkpoint(42)
        self.assertEqual(ckpt.name, "trw_ncbp_seed42.pt")
        self.assertEqual(ckpt_sha, "091084a22dac4f376e389544379176326a5f733043601467c0e0718c90400e42")
        self.assertEqual(manifest_sha, "40287e0226f7f84b3c4a32495459e7266d8f3bf24e98ac2cf179fbd027aba990")

    def test_mini_end_to_end_ablation_and_stratification(self) -> None:
        graphs = [
            ("ER-200", "mini_er", nx.erdos_renyi_graph(18, 0.25, seed=1)),
            ("RGG-200", "mini_rgg", nx.complete_graph(8)),
            ("DIMACS", "mini_clique", nx.disjoint_union(nx.complete_graph(5), nx.complete_graph(5))),
        ]
        learned = TreeReweightedNCBP(num_layers=4, hidden_dim=8)
        fixed = TreeReweightedNCBP(num_layers=4, hidden_dim=8, fixed_rho_gamma=0.425)
        rows = []
        for fam, iid, g in graphs:
            edges = sorted(tuple(sorted(e)) for e in g.edges())
            inst = Instance(fam, iid, g, compute_graph_hash(len(g), edges), None)
            rows.extend(
                evaluate_instance(
                    inst, learned, fixed, torch.device("cpu"),
                    k_replicas=4, l_warm=2, fixed_ratio=0.06, model_seed=42, skip_spectral=False,
                )
            )
        self.assertEqual(len(rows), 3 * len(CONFIGS))
        self.assertTrue(all(r["verified"] for r in rows))
        with tempfile.TemporaryDirectory() as tmp:
            m_path, s_path, f_path = write_ablation_run(
                Path(tmp) / "out",
                {"schema_version": 1, "pilot": True, "instances": 3},
                rows,
            )
            self.assertTrue(m_path.exists())
            self.assertTrue(s_path.exists())
            self.assertTrue(f_path.exists())
            summary = build_stratified_summary(rows, "dummy_sha")
            self.assertEqual(summary["overall"]["instances"], 3)
            self.assertEqual(set(summary["by_family"].keys()), {"ER-200", "RGG-200", "DIMACS"})


if __name__ == "__main__":
    unittest.main()
