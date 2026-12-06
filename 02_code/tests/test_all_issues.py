"""
Independent unittest suite covering ISSUE-001 through ISSUE-053 (ISSUE-025).

Key guarantees:
  - Uses unittest.TestCase assertions (never bypassed under python -O).
  - Runs dedicated `python -O` subprocess tests with explicit UTF-8 encoding to verify
    that `verify_independent_set` rejects illegal solutions even with assertions stripped.
  - Verifies actual TRW neural-layer JVP against central finite differences.
  - Tests all P0/P1/P2 counterexamples across Review Reports 1 through 5 (pre-submission).

Usage:
    python 02_code/tests/test_all_issues.py
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import networkx as nx
import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from trw_ncbp import (
    AuditResult,
    BenchmarkManifestEntry,
    RunPublisher,
    TrainingItem,
    TreeReweightedNCBP,
    audit_full_network_jvp_spectral_radius,
    audit_theorem2_equilibrium_spectral_radius,
    build_empirical_elite_pool,
    build_synthetic_suite,
    derive_statistics_release,
    generate_rb_inspired,
    generate_standard_model_rb,
    graph_to_directed_edges,
    holm_bonferroni_adjust,
    load_canonical_dimacs_suite,
    load_dimacs_clq_as_mis,
    load_legacy_verified_run,
    load_satlib_cnf_as_mis,
    load_satlib_family_from_dir,
    load_trw_checkpoint,
    load_verified_run,
    measure_period2_diagnostics,
    multistart_greedy_2opt,
    paired_wilcoxon_from_diffs,
    paired_wilcoxon_pct_opt,
    paired_wilcoxon_report,
    resolve_execution_depth_policy,
    run_kamis_redumis,
    run_public_suite_evaluation,
    run_validation_pareto_sweep,
    safe_extract_tar_gz,
    sha256_file,
    solve_highs_mis,
    solve_trw_replicas,
    summarize_multiseed_and_paired,
    summarize_per_instance_records,
    summarize_public_suite_records,
    summarize_spectral_audits,
    train_trw_model,
    verify_derived_stats_provenance,
    verify_independent_set,
    verify_kamis_binary_provenance,
    write_kamis_build_stamp,
)
from build_paper_artifacts import verify_latex_package_closure
from trw_ncbp.spectral import _apply_frozen_jacobian_np, _build_dense_frozen_jacobian


def _exhaustive_mis(G: nx.Graph) -> int:
    nodes = list(G.nodes())
    n = len(nodes)
    best = 0
    for mask in range(1 << n):
        sub = [nodes[i] for i in range(n) if (mask >> i) & 1]
        if len(sub) <= best:
            continue
        if all(not G.has_edge(sub[i], sub[j]) for i in range(len(sub)) for j in range(i + 1, len(sub))):
            best = len(sub)
    return best


class TestTRWNCBPIssues(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ckpt_path = PROJECT_ROOT / "03_results_and_checkpoints" / "checkpoints" / "trw_ncbp_r11_seed42.pt"
        cls.m42 = load_trw_checkpoint(str(ckpt_path), device=torch.device("cpu"))

    # -------------------- ISSUE-001 & ISSUE-016 --------------------
    def test_issue001_k3_dense_arnoldi_and_k5_leaf_active_mask(self) -> None:
        gd3 = graph_to_directed_edges(nx.complete_graph(3))
        E3 = gd3.src.numel()
        r3_d = audit_theorem2_equilibrium_spectral_radius(
            gd3.N, gd3.src, gd3.dst, gd3.rev_idx, torch.ones(E3), torch.full((E3,), 0.5), torch.zeros(E3), mu_val=2.2
        )
        r3_a = audit_theorem2_equilibrium_spectral_radius(
            gd3.N, gd3.src, gd3.dst, gd3.rev_idx, torch.ones(E3), torch.full((E3,), 0.5), torch.zeros(E3), mu_val=2.2, dense_threshold=0
        )
        ex_h = (-1.0 + math.sqrt(1.0 + 4.0 * math.exp(2.2))) / 2.0
        s_ex = ex_h / (1.0 + ex_h)
        sr_ex = math.sqrt(0.25 * (1.0 + s_ex + s_ex**2))
        self.assertEqual(r3_d.status, "ok")
        self.assertTrue(r3_d.is_interior)
        self.assertLessEqual(r3_d.fp_residual_inf, 1e-6)
        self.assertAlmostEqual(r3_d.spectral_radius, sr_ex, places=4)
        self.assertAlmostEqual(r3_d.spectral_radius, r3_a.spectral_radius, places=5)
        self.assertEqual(r3_a.eig_method, "arnoldi_ritz_approx")
        self.assertFalse(r3_a.is_exact_full_spectrum)
        self.assertTrue(r3_d.is_exact_full_spectrum)

        # K5 + leaf masked -> exact K4
        G_k5l = nx.complete_graph(5)
        G_k5l.add_edge(0, 5)
        gd5l = graph_to_directed_edges(G_k5l)
        E5l = gd5l.src.numel()
        r_masked = audit_theorem2_equilibrium_spectral_radius(
            gd5l.N, gd5l.src, gd5l.dst, gd5l.rev_idx,
            torch.ones(E5l), torch.full((E5l,), 0.5), torch.zeros(E5l),
            mu_val=2.2, active_node_mask=torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0, 0.0]),
        )
        gd4 = graph_to_directed_edges(nx.complete_graph(4))
        E4 = gd4.src.numel()
        r_k4 = audit_theorem2_equilibrium_spectral_radius(
            gd4.N, gd4.src, gd4.dst, gd4.rev_idx, torch.ones(E4), torch.full((E4,), 0.5), torch.zeros(E4), mu_val=2.2
        )
        self.assertEqual(r_masked.n_active_directed_edges, E4)
        self.assertAlmostEqual(r_masked.spectral_radius, r_k4.spectral_radius, places=7)

        # Truncated FP fails cleanly
        r_trunc = audit_theorem2_equilibrium_spectral_radius(
            gd4.N, gd4.src, gd4.dst, gd4.rev_idx, torch.ones(E4), torch.full((E4,), 0.5), torch.zeros(E4), mu_val=2.2, n_fp_iters=2
        )
        self.assertEqual(r_trunc.status, "fp_not_converged")
        self.assertIsNone(r_trunc.spectral_radius)

    def test_issue016_outside_interior_and_gray_zone_and_failed_pair_denominator(self) -> None:
        # Codex counterexample: K3 with mu=2.2, rho=1, alpha=0.5, delta_h=30 -> unclipped h* ~ 16.1 > 12!
        gd3 = graph_to_directed_edges(nx.complete_graph(3))
        E3 = gd3.src.numel()
        r_out = audit_theorem2_equilibrium_spectral_radius(
            gd3.N, gd3.src, gd3.dst, gd3.rev_idx,
            torch.ones(E3), torch.full((E3,), 0.5), torch.full((E3,), 30.0), mu_val=2.2,
            compute_unclipped_diagnostic=True,
        )
        self.assertEqual(r_out.status, "outside_interior")
        self.assertFalse(r_out.is_interior)
        self.assertIsNone(r_out.spectral_radius)
        self.assertIsNotNone(r_out.spectral_radius_unclipped_diagnostic)
        self.assertGreater(r_out.fp_max, 12.0)

        # Codex counterexample: 1.001 -> 0.999 with near_threshold must NOT count as 1/1 stabilization!
        agg_gray = summarize_spectral_audits([
            {
                "instance_id": "gray1",
                "family": "F",
                "bp_audit": AuditResult(status="near_threshold", spectral_radius=1.001, is_interior=True, fp_converged=True, fp_residual_inf=1e-8, eig_method="dense_exact", eig_residual=1e-12, is_exact_full_spectrum=True),
                "trw_audit": AuditResult(status="near_threshold", spectral_radius=0.999, is_interior=True, fp_converged=True, fp_residual_inf=1e-8, eig_method="dense_exact", eig_residual=1e-12, is_exact_full_spectrum=True),
            }
        ])
        self.assertEqual(agg_gray["overall"]["stabilized_certified_count"], 0)
        self.assertEqual(agg_gray["overall"]["bp_unstable_total"], 0)
        self.assertEqual(agg_gray["overall"]["gray_zone_any_count"], 1)

        # Codex counterexample: BP clearly unstable (1.5), TRW fp_not_converged -> must be 0/1, NOT 0/0!
        agg_fail = summarize_spectral_audits([
            {
                "instance_id": "fail1",
                "family": "F",
                "bp_audit": AuditResult(status="ok", spectral_radius=1.50, is_interior=True, fp_converged=True, fp_residual_inf=1e-8, eig_method="dense_exact", eig_residual=1e-12, is_exact_full_spectrum=True),
                "trw_audit": AuditResult(status="fp_not_converged", spectral_radius=None),
            }
        ])
        self.assertEqual(agg_fail["overall"]["bp_unstable_total"], 1)
        self.assertEqual(agg_fail["overall"]["stabilized_certified_count"], 0)
        self.assertEqual(agg_fail["overall"]["stabilization_fraction"], "0/1")
        self.assertEqual(agg_fail["overall"]["bp_unstable_trw_failed_or_missing_count"], 1)

    # -------------------- ISSUE-002 & ISSUE-025 (Actual Neural Layer JVP vs Finite Diff) --------------------
    def test_issue002_and_025_trw_neural_jvp_matches_central_finite_difference(self) -> None:
        gd4 = graph_to_directed_edges(nx.complete_graph(4))
        E4 = gd4.src.numel()
        h0 = torch.linspace(-0.4, 0.5, E4, dtype=torch.float32)

        # Pure-BP JVP matches explicit frozen Jacobian
        jvp_bp = audit_full_network_jvp_spectral_radius(
            self.m42, gd4.N, gd4.src, gd4.dst, gd4.rev_idx, gd4.tri_norm, h0, use_correction=False
        )
        J_bp = _build_dense_frozen_jacobian(
            gd4.N, gd4.src.numpy(), gd4.dst.numpy(), gd4.rev_idx.numpy(),
            np.ones(E4), np.full(E4, 0.5), torch.sigmoid(h0).numpy(),
        )
        self.assertLess(float(np.max(np.abs(jvp_bp["jacobian"] - J_bp))), 1e-5)
        self.assertIn("one_step_residual_inf", jvp_bp)

        # ACTUAL TRW neural layer JVP matches central finite difference Jacobian!
        jvp_trw = audit_full_network_jvp_spectral_radius(
            self.m42, gd4.N, gd4.src, gd4.dst, gd4.rev_idx, gd4.tri_norm, h0, layer_idx=-1, use_correction=True
        )
        eps = 1e-3
        edge_active = torch.ones((1, E4))
        deg = torch.zeros((1, gd4.N))
        deg.index_add_(1, gd4.dst, edge_active)
        log_deg_src = torch.log1p(deg[:, gd4.src])
        tri_feat = gd4.tri_norm.unsqueeze(0)
        loop_gate = torch.tanh(tri_feat)
        mu_t = torch.tensor([[2.2]])

        def _eval_step(hv: torch.Tensor) -> np.ndarray:
            with torch.no_grad():
                hn, _, _, _ = self.m42.layer_step(
                    self.m42.num_layers - 1, hv.unsqueeze(0), gd4.N, gd4.src, gd4.dst, gd4.rev_idx,
                    edge_active, log_deg_src, tri_feat, loop_gate, mu_t, use_correction=True,
                )
            return hn.squeeze(0).numpy().astype(np.float64)

        J_fd = np.zeros((E4, E4), dtype=np.float64)
        for j in range(E4):
            e_j = torch.zeros(E4)
            e_j[j] = eps
            J_fd[:, j] = (_eval_step(h0 + e_j) - _eval_step(h0 - e_j)) / (2.0 * eps)

        max_fd_err = float(np.max(np.abs(jvp_trw["jacobian"] - J_fd)))
        self.assertLess(max_fd_err, 5e-4, f"Neural layer JVP vs central FD err too large: {max_fd_err}")

        p2 = measure_period2_diagnostics(self.m42, gd4.N, gd4.src, gd4.dst, gd4.rev_idx, gd4.tri_norm, h0, use_correction=True, n_steps=8)
        self.assertEqual(p2["status"], "ok")

    # -------------------- ISSUE-004 --------------------
    def test_issue004_triangle_free_exact_equivalence_and_edgeless_readout(self) -> None:
        m = TreeReweightedNCBP(num_layers=6, hidden_dim=16, base_mu=2.2, use_gate=True)
        with torch.no_grad():
            for p in m.parameters():
                p.normal_(0.0, 0.4)
        m.eval()
        for G in [nx.balanced_tree(2, 3), nx.cycle_graph(4), nx.complete_bipartite_graph(6, 6), nx.empty_graph(8)]:
            gd = graph_to_directed_edges(G)
            h0 = torch.randn(2, gd.src.numel()) * 0.3 if gd.src.numel() > 0 else None
            mask = torch.ones(2, gd.N)
            with torch.no_grad():
                p1, _, h1, *_ = m(gd.N, gd.src, gd.dst, gd.rev_idx, gd.tri_norm, active_mask=mask, use_correction=True, h_init=h0, return_state=True)
                p2, _, h2, *_ = m(gd.N, gd.src, gd.dst, gd.rev_idx, gd.tri_norm, active_mask=mask, use_correction=False, h_init=h0, return_state=True)
            self.assertLess(float((p1 - p2).abs().max().item()), 1e-6)
            if gd.src.numel() == 0:
                self.assertAlmostEqual(float(p1[0, 0].item()), 1.0 / (1.0 + math.exp(-2.2)), places=5)
            else:
                self.assertLess(float((h1 - h2).abs().max().item()), 1e-6)

    # -------------------- ISSUE-005 & ISSUE-018 --------------------
    def test_issue005_and_018_strict_parsers_and_sha256_identity_lock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Multi-line + multiple clauses per line CNF
            cnf = Path(td) / "a.cnf"
            cnf.write_text("p cnf 4 2\n1 -2\n3 0 -1 2 4 0\n", encoding="utf-8")
            G_s, n_cl, _ = load_satlib_cnf_as_mis(str(cnf), require_exact_clause_width=3)
            self.assertEqual(n_cl, 2)
            self.assertEqual(G_s.number_of_nodes(), 6)

            # Reject same (N, M) different edge set via expected_sha256!
            clq1 = Path(td) / "g.clq"
            clq1.write_text("p edge 4 2\ne 1 2\ne 3 4\n", encoding="utf-8")
            sha1 = sha256_file(str(clq1))
            entry = BenchmarkManifestEntry("g", "DIMACS", 2, "test", True, (), expected_n=4, expected_mis_m=4, expected_sha256=sha1)
            loaded, _ = load_canonical_dimacs_suite(td, manifest_entries=(entry,), download=False, require_all=True, verify_sha256=True)
            self.assertEqual(len(loaded), 1)

            # Swap to DIFFERENT edge set with SAME N=4, M=2 -> MUST FAIL SHA-256 check!
            clq1.write_text("p edge 4 2\ne 1 3\ne 2 4\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_canonical_dimacs_suite(td, manifest_entries=(entry,), download=False, require_all=True, verify_sha256=True)

            # Pinned SATLIB manifest invariant to adding extra unrelated cache files
            sat_root = Path(td) / "sat_cache"
            fam_dir = sat_root / "CBS_k3_n100_m403_b10"
            fam_dir.mkdir(parents=True)
            # Build a tiny custom pinned manifest with 2 valid 3-CNF files (override spec via custom test)
            f1 = fam_dir / "x1.cnf"
            f2 = fam_dir / "x2.cnf"
            clauses_403 = "\n".join(f"{(i % 98)+1} {((i+1) % 98)+1} -{((i+2) % 98)+1} 0" for i in range(403))
            f1.write_text(f"p cnf 100 403\n{clauses_403}\n", encoding="utf-8")
            f2.write_text(f"p cnf 100 403\n{clauses_403}\n", encoding="utf-8")
            pinned = [{"instance_id": "x1.cnf", "expected_sha256": sha256_file(str(f1))}]
            inst_before, _ = load_satlib_family_from_dir(str(sat_root), "CBS_k3_n100_m403_b10", manifest_instances=pinned)
            # Add extra file x0.cnf that sorts earlier -> pinned selection MUST remain ["x1.cnf"]!
            (fam_dir / "x0.cnf").write_text(f"p cnf 100 403\n{clauses_403}\n", encoding="utf-8")
            inst_after, _ = load_satlib_family_from_dir(str(sat_root), "CBS_k3_n100_m403_b10", manifest_instances=pinned)
            self.assertEqual([x[0] for x in inst_before], ["x1.cnf"])
            self.assertEqual([x[0] for x in inst_after], ["x1.cnf"])

            # Tar path traversal blocked
            evil = Path(td) / "evil.tar.gz"
            with tarfile.open(evil, "w:gz") as tf:
                ti = tarfile.TarInfo("../bad.txt")
                ti.size = 1
                tf.addfile(ti, io.BytesIO(b"x"))
            with self.assertRaises(ValueError):
                safe_extract_tar_gz(str(evil), str(Path(td) / "out"))

    # -------------------- ISSUE-006, ISSUE-023 & ISSUE-025 (Real python -O Subprocess) --------------------
    def test_issue006_and_023_highs_53_atlas_and_unclosed_bounds_contract(self) -> None:
        atlas = [G for G in nx.graph_atlas_g() if G.number_of_nodes() <= 5]
        self.assertEqual(len(atlas), 53)
        for G in atlas:
            opt = _exhaustive_mis(G)
            r = solve_highs_mis(G, time_limit=1.0)
            self.assertEqual(r.status, "optimal")
            self.assertEqual(r.size, opt)
            self.assertTrue(r.verified)

        # ISSUE-023 counterexample: status=0 with LB=1, UB=2 MUST downgrade to feasible (NOT optimal!)
        class UnclosedOptRes:
            status = 0
            x = np.array([1.0, 0.0, 0.0])
            mip_dual_bound = -2.0
            message = "Claimed optimal with open gap"

        with patch("trw_ncbp.solvers.milp", return_value=UnclosedOptRes()):
            r_unclosed = solve_highs_mis(nx.path_graph(3), time_limit=0.5)
            self.assertEqual(r_unclosed.status, "feasible")
            self.assertEqual(r_unclosed.lower_bound, 1)
            self.assertEqual(r_unclosed.upper_bound, 2.0)

        # Wrong vector length rejected
        class BadLenRes:
            status = 0
            x = np.array([1.0, 0.0])
            mip_dual_bound = -1.0
            message = "Wrong len"

        with patch("trw_ncbp.solvers.milp", return_value=BadLenRes()):
            r_badlen = solve_highs_mis(nx.path_graph(3), time_limit=0.5)
            self.assertEqual(r_badlen.status, "error")

    def test_issue006_and_025_verify_independent_set_under_python_dash_O(self) -> None:
        # Execute a REAL `python -O` subprocess confirming assertions are stripped yet bad sets raise ValueError!
        code = (
            "import sys; sys.path.insert(0, r'" + str(CODE_DIR) + "'); "
            "from trw_ncbp.solvers import verify_independent_set; "
            "assert False; "  # stripped by -O; if -O failed this would crash!
            "adj = [{1,2},{0,2},{0,1}]; "
            "rejected = 0\n"
            "for bad in [[-1], [3], [0,0], [0,1], [True]]:\n"
            "  try:\n"
            "    verify_independent_set(bad, adj, 3)\n"
            "  except ValueError:\n"
            "    rejected += 1\n"
            "if rejected != 5 or __debug__:\n"
            "  sys.exit(2)\n"
            "print('DASH_O_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-O", "-c", code],
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
        )
        self.assertEqual(proc.returncode, 0, f"-O subprocess failed: {proc.stderr}\n{proc.stdout}")
        self.assertIn("DASH_O_OK", proc.stdout)

    # -------------------- ISSUE-007 & ISSUE-019 (Strict Deadline Enforcement) --------------------
    def test_issue019_greedy_never_accepts_post_deadline_candidate(self) -> None:
        # Codex counterexample: 0.5 ms budget on K3 with clock advancing 1 ms per call -> first greedy exceeds deadline!
        class StepClock:
            def __init__(self, step: float):
                self.t = 0.0
                self.step = step
            def __call__(self) -> float:
                self.t += self.step
                return self.t

        gd3 = graph_to_directed_edges(nx.complete_graph(3))
        r_over = multistart_greedy_2opt(gd3.adj_sets, gd3.N, time_budget_s=0.0005, seed=1, clock=StepClock(0.001))
        self.assertEqual(r_over.status, "no_solution")
        self.assertIsNone(r_over.size)
        self.assertFalse(r_over.verified)

        # Generous budget: accepts candidate strictly before deadline (`accepted_at_ms <= budget_ms`)
        r_ok = multistart_greedy_2opt(gd3.adj_sets, gd3.N, time_budget_s=0.050, seed=1, clock=StepClock(0.001))
        self.assertIn(r_ok.status, ("feasible", "feasible_timeout"))
        self.assertTrue(r_ok.verified)
        self.assertIsNotNone(r_ok.accepted_at_ms)
        self.assertLessEqual(r_ok.accepted_at_ms, r_ok.budget_ms)

    # -------------------- ISSUE-008 & ISSUE-021 --------------------
    def test_issue008_and_021_isolated_rng_and_multiseed_vs_seed0_separation(self) -> None:
        gd_20 = graph_to_directed_edges(nx.erdos_renyi_graph(20, 0.25, seed=11))
        o1 = solve_trw_replicas(self.m42, gd_20, K=4, L_warm=4, run_postprocess=False, audit_spectral=False, seed=42)
        o2 = solve_trw_replicas(self.m42, gd_20, K=4, L_warm=4, run_postprocess=False, audit_spectral=True, seed=42)
        self.assertEqual(o1["raw_result"].vertices, o2["raw_result"].vertices)
        self.assertIsNone(o1["opt_best"])
        self.assertEqual(o1["postprocess_ms"], 0.0)

        recs = [
            {"trw_raw": 11, "trw_opt": 11, "trw_raw_by_seed": {"42": 11, "1024": 12}, "bp_raw": 10, "ms_k": 9, "ms_time": 9, "highs": 12, "kamis": 12},
            {"trw_raw": 12, "trw_opt": 12, "trw_raw_by_seed": {"42": 12, "1024": 13}, "bp_raw": 11, "ms_k": 10, "ms_time": 10, "highs": 13, "kamis": 13},
            {"trw_raw": 13, "trw_opt": 13, "trw_raw_by_seed": {"42": 13, "1024": 14}, "bp_raw": 12, "ms_k": 11, "ms_time": 11, "highs": 14, "kamis": 14},
            {"trw_raw": 14, "trw_opt": 14, "trw_raw_by_seed": {"42": 14, "1024": 15}, "bp_raw": 13, "ms_k": 12, "ms_time": 12, "highs": 15, "kamis": 15},
            {"trw_raw": 15, "trw_opt": 15, "trw_raw_by_seed": {"42": 15, "1024": 16}, "bp_raw": 14, "ms_k": 13, "ms_time": 13, "highs": 16, "kamis": 16},
            {"trw_raw": 16, "trw_opt": 16, "trw_raw_by_seed": {"42": 16, "1024": 17}, "bp_raw": 15, "ms_k": 14, "ms_time": 14, "highs": 17, "kamis": 17},
        ]
        sep = summarize_multiseed_and_paired(recs, primary_seed=42)
        self.assertIn("multiseed_descriptive", sep)
        self.assertIn("seed0_paired_inference", sep)
        self.assertIn("graph_averaged_paired_inference", sep)
        self.assertAlmostEqual(sep["multiseed_descriptive"]["cross_seed_std"], 0.5, places=6)
        self.assertAlmostEqual(sep["multiseed_descriptive"]["cross_seed_var"], 0.25, places=6)
        self.assertIsNone(paired_wilcoxon_report([5, 5, 5], [5, 5, 5])["p_value"])

    # -------------------- ISSUE-009, ISSUE-010, ISSUE-011 & ISSUE-027 --------------------
    def test_issue011_and_027_training_switches_empty_residual_and_model_rb_boundaries(self) -> None:
        G_e = nx.Graph([("u", "v")])
        gd_e = graph_to_directed_edges(G_e)
        item_e = TrainingItem("e", gd_e, torch.tensor([0.5, 0.5]), [[0], [1]], 1)
        m_e, info_e = train_trw_model([item_e], seed=1, num_layers=2, hidden_dim=8, epochs=2, batch_size=1)
        self.assertGreaterEqual(info_e["empty_residual_skips"], 2)
        self.assertTrue(math.isfinite(info_e["final_loss"]))

        # ISSUE-027: qubo + use_residual_loss=True MUST raise ValueError (no silent ignore!)
        with self.assertRaises(ValueError):
            train_trw_model([item_e], seed=1, num_layers=2, hidden_dim=8, epochs=1, batch_size=1, loss_mode="qubo", use_residual_loss=True)
        # qubo + use_residual_loss=False works cleanly
        _, info_q = train_trw_model([item_e], seed=1, num_layers=2, hidden_dim=8, epochs=1, batch_size=1, loss_mode="qubo", use_residual_loss=False)
        self.assertGreater(info_q["steps_applied"], 0)

        # ISSUE-027: Model RB q == d^2 gives EXACT 0.0 (never positive!), and large n avoids OverflowError!
        _, meta_zero = generate_standard_model_rb(n=4, alpha=0.5, r=0.8, p=0.9999, rng=np.random.default_rng(1))
        self.assertTrue(meta_zero["exact_zero_expected"])
        self.assertEqual(meta_zero["expected_full_assignments"], 0.0)
        self.assertIsNone(meta_zero["log_expected_full_assignments"])

        _, meta_huge = generate_standard_model_rb(n=250, alpha=0.8, r=0.2, p=0.01, rng=np.random.default_rng(1))
        self.assertTrue(meta_huge["expected_overflow"])
        self.assertIsNone(meta_huge["expected_full_assignments"])
        self.assertGreater(meta_huge["log_expected_full_assignments"], 700.0)

    # -------------------- ISSUE-012 & ISSUE-022 (Exclusive Immutable Publisher) --------------------
    def test_issue012_and_022_immutable_exclusive_publisher_and_schema_checks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pub = RunPublisher(td, run_id="run_fixed", run_mode="custom")
            # Duplicate run_id MUST fail!
            with self.assertRaises(FileExistsError):
                RunPublisher(td, run_id="run_fixed", run_mode="custom")
            # Non-finite float rejected loudly under strict_finite=True!
            with self.assertRaises(ValueError):
                pub.write_json_artifact("bad.json", {"metric": float("nan")})
            # Empty manifest publish rejected!
            with self.assertRaises(RuntimeError):
                pub.publish_manifest()
            # Valid publish succeeds and locks publisher
            pub.write_json_artifact("ok.json", {"metric": 1.25, "missing_metric": None})
            pub.publish_manifest()
            man = load_verified_run(pub.run_dir)
            self.assertEqual(man["status"], "published")
            self.assertIn("code_sha256", man["environment"])
            # Post-publish write MUST fail!
            with self.assertRaises(RuntimeError):
                pub.write_json_artifact("ok.json", {"metric": 999.0})
            # Original published run STILL verifies cleanly!
            self.assertEqual(load_verified_run(pub.run_dir)["status"], "published")

            # Mode requiring specific artifacts rejects incomplete publish
            pub_smoke = RunPublisher(td, run_id="smoke_incomplete", run_mode="smoke")
            pub_smoke.write_json_artifact("per_instance.json", [])
            with self.assertRaises(RuntimeError):
                pub_smoke.publish_manifest()

    # -------------------- ISSUE-017 (Unified Pipeline Offline Fixture Test) --------------------
    def test_issue017_validation_pareto_and_public_pipeline_actually_run(self) -> None:
        gd = graph_to_directed_edges(nx.complete_graph(6))
        val_cache = {"RGG-200": [("v0", nx.complete_graph(6), gd)]}
        vp = run_validation_pareto_sweep(
            self.m42, cold_model=self.m42, val_cache=val_cache,
            depths=(4, 12), warm_start_modes=(True, False), K_eval=2, seed=42,
        )
        self.assertIsNotNone(vp["selected_config"])
        self.assertGreaterEqual(len(vp["grid_records"]), 6)

        pub_insts = [("toy1", nx.cycle_graph(5), 2, {"file_sha256": "abc", "opt_certified": True})]
        pub_out = run_public_suite_evaluation(
            self.m42, pub_insts, suite_name="TOY_PUBLIC", K_eval=2, L_warm=4, seed=42, verbose=False,
        )
        self.assertEqual(pub_out["n_instances"], 1)
        self.assertEqual(pub_out["per_instance"][0]["trw_raw"], 2)
        self.assertAlmostEqual(pub_out["per_instance"][0]["trw_raw_pct_opt"], 100.0, places=5)
        # Same-unit paired tests only: never mix raw MIS sizes with %OPT ratios
        self.assertTrue(all("_pct_opt" not in k for k in pub_out["summary"]["paired_tests"]))
        self.assertIn("paired_tests_pct_opt", pub_out["summary"])
        self.assertTrue(all(k.startswith("trw_raw_pct_opt_vs_") for k in pub_out["summary"]["paired_tests_pct_opt"]))

    # -------------------- ISSUE-015, ISSUE-024 & ISSUE-029 (Paper Build: A100 Overleaf + Archived L4 + v2_run) --------------------
    def test_issue015_and_024_paper_build_and_v2_run_table_build(self) -> None:
        import re as _re
        math_only_re = _re.compile(r"\\(mathbf|mathrm|mathit|mathcal|mathbb|mathsf|mathtt|boldsymbol|bm|to|le|ge|pm|approx)\b")

        with tempfile.TemporaryDirectory() as td:
            # 1. Default A100 formal Overleaf package
            a100_out = Path(td) / "a100_overleaf"
            res_a = subprocess.run(
                [sys.executable, str(CODE_DIR / "build_paper_artifacts.py"), "--data-version", "a100_overleaf", "--out-dir", str(a100_out)],
                capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
            )
            self.assertEqual(res_a.returncode, 0, f"a100_overleaf build failed: {res_a.stderr}\n{res_a.stdout}")
            z_a100 = a100_out / "TRW_NCBP_Overleaf_A100_Clean.zip"
            self.assertTrue(z_a100.exists())
            with zipfile.ZipFile(z_a100, "r") as zf:
                names = set(zf.namelist())
                self.assertEqual(len(names), 11)
                for tab in ("tab_main_a100.tex", "tab_ablation_r10.tex", "tab_public_a100.tex", "tab_dimacs_a100.tex"):
                    self.assertIn(tab, names)
                    tex_src = zf.read(tab).decode("utf-8")
                    no_comments = "\n".join(_re.sub(r"(?<!\\)%.*", "", ln) for ln in tex_src.splitlines())
                    self.assertEqual(len(_re.findall(r"(?<!\\)\$", no_comments)) % 2, 0, f"Unbalanced $ in {tab}")
                    text_only = _re.sub(r"(?<!\\)\$.*?(?<!\\)\$", " ", no_comments, flags=_re.S)
                    self.assertEqual(math_only_re.findall(text_only), [], f"Math-only commands in text mode in {tab}")

            # 2. Archived L4 compatibility build
            out_dir = Path(td) / "paper_build"
            res = subprocess.run(
                [sys.executable, str(CODE_DIR / "build_paper_artifacts.py"), "--data-version", "archived_r11", "--out-dir", str(out_dir)],
                capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
            )
            self.assertEqual(res.returncode, 0, f"archived_r11 build failed: {res.stderr}\n{res.stdout}")
            zpath = out_dir / "TRW_NCBP_Overleaf_R11_Clean.zip"
            self.assertTrue(zpath.exists())
            with zipfile.ZipFile(zpath, "r") as zf:
                names = set(zf.namelist())
                self.assertEqual(len(names), 11)
                for tab in ("tab_main_r11.tex", "tab_ablation_r10.tex", "tab_public_r11.tex", "tab_dimacs_r11.tex"):
                    self.assertIn(tab, names)
                    tex_src = zf.read(tab).decode("utf-8")
                    no_comments = "\n".join(_re.sub(r"(?<!\\)%.*", "", ln) for ln in tex_src.splitlines())
                    self.assertEqual(len(_re.findall(r"(?<!\\)\$", no_comments)) % 2, 0, f"Unbalanced $ in {tab}")
                    text_only = _re.sub(r"(?<!\\)\$.*?(?<!\\)\$", " ", no_comments, flags=_re.S)
                    bad_cmds = math_only_re.findall(text_only)
                    self.assertEqual(bad_cmds, [], f"Math-only commands outside math mode in {tab}: {bad_cmds}")

            # Also test --data-version v2_run on the real published T4/A100 run!
            v2_run = PROJECT_ROOT / "03_results_and_checkpoints" / "runs" / "run_20261205_032131_02b77e03"
            derived_run = PROJECT_ROOT / "03_results_and_checkpoints" / "runs" / "derived_stats_run_20261205_032131_02b77e03"
            if v2_run.is_dir():
                before_files = sorted(p.name for p in v2_run.iterdir())
                v2_out = Path(td) / "v2_tables"
                cmd = [
                    sys.executable, str(CODE_DIR / "build_paper_artifacts.py"),
                    "--data-version", "v2_run", "--run-dir", str(v2_run), "--out-dir", str(v2_out),
                ]
                if derived_run.is_dir():
                    cmd += ["--derived-stats-dir", str(derived_run)]
                res2 = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
                self.assertEqual(res2.returncode, 0, f"v2_run build failed: {res2.stderr}\n{res2.stdout}")
                for exp in (
                    "tab_main_v2.tex", "tab_public_v2.tex", "tab_dimacs_v2.tex", "tab_pareto_v2.tex",
                    "fig_spectral_v2.pdf", "fig_pareto_v2.pdf", "fig_public_v2.pdf", "v2_build_manifest.json",
                ):
                    self.assertTrue((v2_out / exp).exists(), f"Missing v2 build artifact {exp}")
                # Ensure immutable run_dir was NEVER modified!
                self.assertEqual(before_files, sorted(p.name for p in v2_run.iterdir()))

                # Attempting to write directly inside run_dir MUST be rejected!
                res_bad = subprocess.run(
                    [sys.executable, str(CODE_DIR / "build_paper_artifacts.py"), "--data-version", "v2_run", "--run-dir", str(v2_run), "--out-dir", str(v2_run / "illegal")],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
                )
                self.assertNotEqual(res_bad.returncode, 0)

    # -------------------- ISSUE-028 (Tie-Preserving %OPT Wilcoxon & Derived Release) --------------------
    def test_issue028_tie_preserving_satlib_pct_opt_and_derived_release(self) -> None:
        # Exact positive scaling invariance: raw integer diffs vs %OPT (100 / 403) MUST yield IDENTICAL stat & p!
        a = [399, 400, 398, 401, 397, 400, 399, 398, 402, 399]
        b = [398, 399, 398, 399, 398, 399, 399, 397, 400, 399]
        opts = [403] * len(a)
        rep_raw = paired_wilcoxon_report(a, b)
        rep_pct = paired_wilcoxon_pct_opt(a, b, opts)
        self.assertEqual(rep_raw["stat"], rep_pct["stat"])
        self.assertAlmostEqual(rep_raw["p_value"], rep_pct["p_value"], places=12)

        # Verify on real locked A100 SATLIB archive: both raw & %OPT reproduce EXACT 0.01369687 & p_holm ~ 0.0685
        sat_fp = PROJECT_ROOT / "03_results_and_checkpoints" / "runs" / "run_20261205_032131_02b77e03" / "per_instance_satlib.json"
        if sat_fp.exists():
            rows = json.loads(sat_fp.read_text(encoding="utf-8"))
            summ = summarize_public_suite_records(rows)
            p_raw = summ["paired_tests"]["trw_raw_vs_bp_raw"]["p_value"]
            p_pct = summ["paired_tests_pct_opt"]["trw_raw_pct_opt_vs_bp_raw_pct_opt"]["p_value"]
            ph_pct = summ["paired_tests_pct_opt"]["trw_raw_pct_opt_vs_bp_raw_pct_opt"]["p_holm"]
            self.assertAlmostEqual(p_raw, 0.013696866554086288, places=10)
            self.assertAlmostEqual(p_pct, p_raw, places=12)
            self.assertAlmostEqual(ph_pct, 0.06848433277043144, places=10)
            self.assertEqual(summ["paired_tests"]["trw_raw_vs_bp_raw"]["holm_family_size"], 5)
            self.assertEqual(summ["paired_tests_pct_opt"]["trw_raw_pct_opt_vs_bp_raw_pct_opt"]["holm_family_size"], 5)
            self.assertTrue(all("_pct_opt" not in k for k in summ["paired_tests"]))

        # Verify derived release directory itself
        der_dir = PROJECT_ROOT / "03_results_and_checkpoints" / "runs" / "derived_stats_run_20261205_032131_02b77e03"
        if der_dir.is_dir():
            man = load_verified_run(str(der_dir), expected_run_mode="derived_stats")
            self.assertEqual(man["schema_version"], "3.0")
            self.assertEqual(man["metadata"]["source_run_id"], "run_20261205_032131_02b77e03")
            self.assertIn("source_snapshot.tar.gz", man["artifacts_sha256"])

    # -------------------- ISSUE-030 (Strict Semantic Schema & Legacy Route) --------------------
    def test_issue030_semantic_schema_rejects_empty_and_mismatched_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1. Empty `{}` artifacts MUST NOT publish as full_benchmark!
            pub_empty = RunPublisher(td, run_id="empty_fb", run_mode="full_benchmark")
            for fn in (
                "per_instance_synthetic.json", "summary_synthetic.json", "spectral_audit_summary.json",
                "val_pareto.json", "manifest_satlib.json", "per_instance_satlib.json", "summary_satlib.json",
                "spectral_satlib.json", "manifest_dimacs.json", "per_instance_dimacs.json", "summary_dimacs.json",
                "spectral_dimacs.json", "train_logs.json",
            ):
                pub_empty.write_json_artifact(fn, {})
            with self.assertRaises(ValueError):
                pub_empty.publish_manifest()

            # 2. Publishing as `custom` then loading as `full_benchmark` MUST fail!
            pub_cust = RunPublisher(td, run_id="cust_masquerade", run_mode="custom")
            pub_cust.write_json_artifact("dummy.json", {"ok": 1})
            pub_cust.publish_manifest()
            with self.assertRaises(RuntimeError):
                load_verified_run(pub_cust.run_dir, expected_run_mode="full_benchmark")

            # 3. Missing run_id in manifest MUST fail!
            man_p = Path(pub_cust.run_dir) / "manifest.json"
            m_data = json.loads(man_p.read_text(encoding="utf-8"))
            del m_data["run_id"]
            man_p.write_text(json.dumps(m_data), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                load_verified_run(pub_cust.run_dir)

        # 4. Legacy v2.1 A100 run requires explicit load_legacy_verified_run (rejected by strict schema 3.0 default!)
        a100_dir = PROJECT_ROOT / "03_results_and_checkpoints" / "runs" / "run_20261205_032131_02b77e03"
        if a100_dir.is_dir():
            with self.assertRaises(RuntimeError):
                load_verified_run(str(a100_dir))
            leg = load_legacy_verified_run(str(a100_dir), expected_run_mode="full_benchmark")
            self.assertEqual(leg["schema_version"], "2.1")

    # -------------------- ISSUE-031 (Outside-Interior Priority & Strict Evidence Aggregator) --------------------
    def test_issue031_outside_interior_priority_and_strict_evidence_aggregator(self) -> None:
        # Counterexample 1: Outside-interior K3 + Arnoldi failure MUST return outside_interior, NEVER eig_not_converged!
        gd3 = graph_to_directed_edges(nx.complete_graph(3))
        E3 = gd3.src.numel()
        with patch("trw_ncbp.spectral.eigs", side_effect=RuntimeError("Simulated Arnoldi failure")):
            r_no_diag = audit_theorem2_equilibrium_spectral_radius(
                gd3.N, gd3.src, gd3.dst, gd3.rev_idx,
                torch.ones(E3), torch.full((E3,), 0.5), torch.full((E3,), 30.0), mu_val=2.2,
                dense_threshold=0, compute_unclipped_diagnostic=False,
            )
            self.assertEqual(r_no_diag.status, "outside_interior")
            self.assertEqual(r_no_diag.unclipped_eig_status, "skipped_outside_interior")

            r_with_diag = audit_theorem2_equilibrium_spectral_radius(
                gd3.N, gd3.src, gd3.dst, gd3.rev_idx,
                torch.ones(E3), torch.full((E3,), 0.5), torch.full((E3,), 30.0), mu_val=2.2,
                dense_threshold=0, compute_unclipped_diagnostic=True,
            )
            self.assertEqual(r_with_diag.status, "outside_interior")
            self.assertEqual(r_with_diag.unclipped_eig_status, "eig_not_converged")

        # Counterexample 2: Contradictory ok with fp_converged=False, fp_residual_inf=0.5, is_interior=None MUST NOT give 1/1!
        agg_bad = summarize_spectral_audits([
            {
                "instance_id": "fake_ok",
                "family": "F",
                "bp_audit": {"status": "ok", "spectral_radius": 1.5, "fp_converged": False, "fp_residual_inf": 0.5, "is_interior": None},
                "trw_audit": {"status": "ok", "spectral_radius": 0.8, "fp_converged": False, "fp_residual_inf": 0.5, "is_interior": None},
            }
        ])
        self.assertEqual(agg_bad["overall"]["stabilized_certified_count"], 0)
        self.assertEqual(agg_bad["overall"]["bp_unstable_total"], 0)
        self.assertEqual(agg_bad["overall"]["invalid_evidence_any_count"], 1)

        # Counterexample 3: Different valid coverage sets separate marginal vs common-paired means!
        agg_cov = summarize_spectral_audits([
            {
                "instance_id": "g1",
                "family": "F",
                "bp_audit": AuditResult(status="ok", spectral_radius=1.4, is_interior=True, fp_converged=True, fp_residual_inf=1e-8, eig_residual=1e-12, eig_method="dense_exact", is_exact_full_spectrum=True),
                "trw_audit": AuditResult(status="ok", spectral_radius=0.8, is_interior=True, fp_converged=True, fp_residual_inf=1e-8, eig_residual=1e-12, eig_method="dense_exact", is_exact_full_spectrum=True),
            },
            {
                "instance_id": "g2",
                "family": "F",
                "bp_audit": AuditResult(status="ok", spectral_radius=2.0, is_interior=True, fp_converged=True, fp_residual_inf=1e-8, eig_residual=1e-10, eig_method="arnoldi_ritz_approx", is_exact_full_spectrum=False),
                "trw_audit": AuditResult(status="outside_interior", spectral_radius=None, is_interior=False, fp_converged=True, fp_residual_inf=1e-8),
            },
        ])
        ov = agg_cov["overall"]
        self.assertEqual(ov["bp_interior_coverage_count"], 2)
        self.assertEqual(ov["trw_interior_coverage_count"], 1)
        self.assertEqual(ov["paired_common_interior_count"], 1)
        self.assertAlmostEqual(ov["bp_sr_mean_interior"], 1.7, places=6)
        self.assertAlmostEqual(ov["bp_sr_mean_paired_common"], 1.4, places=6)
        self.assertAlmostEqual(ov["trw_sr_mean_paired_common"], 0.8, places=6)
        self.assertEqual(ov["stabilization_fraction"], "1/2")

    # -------------------- ISSUE-032 (Non-Finite Budget Rejection & Verify Timing) --------------------
    def test_issue032_nonfinite_budgets_rejected_and_verify_timing_separated(self) -> None:
        gd3 = graph_to_directed_edges(nx.complete_graph(3))
        for bad_budget in (float("nan"), float("inf"), float("-inf"), 0.0, -0.5, True):
            with self.assertRaises(ValueError):
                multistart_greedy_2opt(gd3.adj_sets, gd3.N, time_budget_s=bad_budget, seed=1)
            with self.assertRaises(ValueError):
                solve_highs_mis(nx.complete_graph(3), time_limit=bad_budget)

        # Slow independent post-verify after 2-Opt swap: accepted_at_ms <= budget_ms while verified_at_ms > budget_ms
        # Build P4 so 2-Opt can improve [1] -> [0, 3] if needed, or test clean clock separation on P5
        gd5 = graph_to_directed_edges(nx.path_graph(5))
        ticks = iter([0.0] + [0.0005 * i for i in range(1, 200)])
        r_clean = multistart_greedy_2opt(gd5.adj_sets, gd5.N, time_budget_s=0.050, seed=1, return_solutions=False, clock=lambda: next(ticks))
        self.assertNotIn("solutions_int", r_clean.extra)
        self.assertIsNotNone(r_clean.accepted_at_ms)
        self.assertIsNotNone(r_clean.verified_at_ms)
        self.assertLessEqual(r_clean.accepted_at_ms, r_clean.budget_ms)
        self.assertEqual(r_clean.extra["acceptance_semantics"], "local_feasibility_commit_before_deadline_with_independent_post_verify")

    # -------------------- ISSUE-033 (HiGHS Contradictory UB < LB Rejected) --------------------
    def test_issue033_highs_contradictory_ub_lt_lb_never_optimal(self) -> None:
        class ContradictoryRes:
            status = 0
            x = np.array([1.0, 0.0, 1.0])
            mip_dual_bound = -1.0  # UB = +1.0 < LB = 2!
            message = "Contradictory bound"

        with patch("trw_ncbp.solvers.milp", return_value=ContradictoryRes()):
            r_contra = solve_highs_mis(nx.path_graph(3), time_limit=0.5)
            self.assertEqual(r_contra.status, "feasible")
            self.assertEqual(r_contra.size, 2)
            self.assertEqual(r_contra.lower_bound, 2)
            self.assertIsNone(r_contra.upper_bound)
            self.assertFalse(r_contra.extra["bounds_consistent"])
            self.assertEqual(r_contra.extra["raw_untrusted_upper_bound"], 1.0)
            self.assertEqual(r_contra.extra["backend_diagnostic"], "contradictory_dual_bound_ub_lt_lb")

    # -------------------- ISSUE-034 & ISSUE-036 (Missing Seed Coverage, Val Pareto Records, Clean Timing) --------------------
    def test_issue034_and_036_missing_seed_val_pareto_and_clean_timing_protocol(self) -> None:
        # Missing seed 42 MUST NOT silently fall back to untagged `trw_raw`!
        recs_partial = [
            {"trw_raw": 11, "trw_opt": 11, "trw_raw_by_seed": {"1024": 12}, "bp_raw": 10, "ms_k": 9, "ms_time": 9, "highs": 12, "kamis": 12},
            {"trw_raw": 12, "trw_opt": 12, "trw_raw_by_seed": {"42": 12, "1024": 13}, "bp_raw": 11, "ms_k": 10, "ms_time": 10, "highs": 13, "kamis": 13},
            {"trw_raw": 13, "trw_opt": 13, "trw_raw_by_seed": {"42": 13}, "bp_raw": 12, "ms_k": 11, "ms_time": 11, "highs": 14, "kamis": 14},
        ]
        sep = summarize_multiseed_and_paired(recs_partial, primary_seed=42, expected_seeds=[42, 1024])
        self.assertEqual(sep["seed0_paired_inference"]["n_valid_seed_records"], 2)
        self.assertEqual(sep["seed0_paired_inference"]["n_missing_seed_records"], 1)
        self.assertFalse(sep["multiseed_descriptive"]["all_seeds_complete"])
        self.assertEqual(sep["graph_averaged_paired_inference"]["n_complete_graphs"], 1)
        self.assertEqual(sep["graph_averaged_paired_inference"]["n_incomplete_excluded"], 2)

        # Validation Pareto retains per-instance records + manifest that exactly recompute grid means!
        gd = graph_to_directed_edges(nx.complete_graph(6))
        vp = run_validation_pareto_sweep(
            self.m42, cold_model=None, val_cache={"RGG-200": [("v0", nx.complete_graph(6), gd)]},
            depths=(4, 12), warm_start_modes=(True, False), K_eval=2, seed=42,
        )
        self.assertEqual(len(vp["validation_instance_manifest"]), 1)
        self.assertEqual(vp["validation_instance_manifest"][0]["graph_hash"], gd.graph_hash)
        self.assertEqual(len(vp["per_instance_records"]), len(vp["grid_records"]))

        # ISSUE-036: audit_spectral=False vs True produce identical solutions with distinct timing_protocol tags
        gd20 = graph_to_directed_edges(nx.erdos_renyi_graph(20, 0.25, seed=7))
        o_clean = solve_trw_replicas(self.m42, gd20, K=4, L_warm=4, run_postprocess=False, audit_spectral=False, seed=42)
        o_audit = solve_trw_replicas(self.m42, gd20, K=4, L_warm=4, run_postprocess=False, audit_spectral=True, seed=42)
        self.assertEqual(o_clean["raw_result"].vertices, o_audit["raw_result"].vertices)
        self.assertEqual(o_clean["timing_protocol"], "clean_no_audit")
        self.assertEqual(o_audit["timing_protocol"], "single_pass_with_audit_capture")

    # -------------------- ISSUE-037 (Unconverged Outside-Range Not Misclassified; Per-Method Counts) --------------------
    def test_issue037_unconverged_outside_not_misclassified_and_per_method_counts(self) -> None:
        # Synthetic two-instance fixture where BP fails on inst1 while TRW is outside_interior,
        # and BP is outside_interior on inst2 while TRW fails (`fp_not_converged` with is_interior=False!)
        pairs = [
            {
                "instance_id": "inst_116",
                "family": "SATLIB",
                "bp_audit": {"status": "fp_not_converged", "is_interior": False, "fp_converged": False, "fp_residual_inf": 2.89e-5, "spectral_radius": None},
                "trw_audit": {"status": "outside_interior", "is_interior": False, "fp_converged": True, "fp_residual_inf": 9.7e-7, "spectral_radius": None},
            },
            {
                "instance_id": "inst_134",
                "family": "SATLIB",
                "bp_audit": {"status": "outside_interior", "is_interior": False, "fp_converged": True, "fp_residual_inf": 9.9e-7, "spectral_radius": None},
                "trw_audit": {"status": "fp_not_converged", "is_interior": False, "fp_converged": False, "fp_residual_inf": 3.70e-4, "spectral_radius": None},
            },
        ]
        ov = summarize_spectral_audits(pairs, strict_evidence=True)["overall"]
        self.assertEqual(ov["outside_interior_any_count"], 2)
        self.assertEqual(ov["bp_outside_interior_count"], 1)
        self.assertEqual(ov["trw_outside_interior_count"], 1)
        self.assertEqual(ov["bp_fp_not_converged_count"], 1)
        self.assertEqual(ov["trw_fp_not_converged_count"], 1)
        self.assertEqual(ov["bp_failed_or_missing_count"], 1)
        self.assertEqual(ov["trw_failed_or_missing_count"], 1)
        self.assertEqual(ov["paired_common_interior_count"], 0)

        # Verify against real L4 v3 and A100 SATLIB archives
        l4_sat = PROJECT_ROOT / "03_results_and_checkpoints" / "runs" / "run_20261205_044221_5db91aaf" / "per_instance_satlib.json"
        if l4_sat.exists():
            rows = [r for r in json.loads(l4_sat.read_text(encoding="utf-8")) if r["bp_audit"]["status"] != "not_run"]
            ov_l4 = summarize_spectral_audits(rows, strict_evidence=True)["overall"]
            self.assertEqual(ov_l4["total_instances"], 10)
            self.assertEqual(ov_l4["trw_outside_interior_count"], 9)
            self.assertEqual(ov_l4["trw_fp_not_converged_count"], 1)
            self.assertEqual(ov_l4["trw_failed_or_missing_count"], 1)
            self.assertEqual(ov_l4["bp_outside_interior_count"], 8)
            self.assertEqual(ov_l4["bp_fp_not_converged_count"], 1)
            self.assertEqual(ov_l4["bp_failed_or_missing_count"], 1)
            self.assertEqual(ov_l4["paired_common_interior_count"], 0)

        a100_sat = PROJECT_ROOT / "03_results_and_checkpoints" / "runs" / "run_20261205_032131_02b77e03" / "per_instance_satlib.json"
        if a100_sat.exists():
            rows_a = [r for r in json.loads(a100_sat.read_text(encoding="utf-8")) if r["bp_audit"]["status"] != "not_run"]
            ov_a = summarize_spectral_audits(rows_a, strict_evidence=True)["overall"]
            self.assertEqual(ov_a["trw_outside_interior_count"], 10)
            self.assertEqual(ov_a["trw_failed_or_missing_count"], 0)
            self.assertEqual(ov_a["bp_outside_interior_count"], 8)
            self.assertEqual(ov_a["bp_failed_or_missing_count"], 1)

    # -------------------- ISSUE-038 (LaTeX Closure on Both A100 & Archived R11 + Missing Target Fails) --------------------
    def test_issue038_archived_r11_and_a100_latex_closure_and_missing_target_rejection(self) -> None:
        frozen_r11 = PROJECT_ROOT / "01_paper" / "TRW_NCBP_Overleaf_R11_Clean.zip"
        frozen_r11_sha_before = sha256_file(str(frozen_r11)) if frozen_r11.exists() else None

        with tempfile.TemporaryDirectory() as td:
            for mode, zname in (
                ("a100_overleaf", "TRW_NCBP_Overleaf_A100_Clean.zip"),
                ("archived_r11", "TRW_NCBP_Overleaf_R11_Clean.zip"),
            ):
                out_m = Path(td) / mode
                res = subprocess.run(
                    [sys.executable, str(CODE_DIR / "build_paper_artifacts.py"), "--data-version", mode, "--out-dir", str(out_m)],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
                )
                self.assertEqual(res.returncode, 0, f"{mode} failed: {res.stderr}\n{res.stdout}")
                zpath = out_m / zname
                self.assertTrue(zpath.exists())
                # Unpack independently into an empty dir and verify full recursive LaTeX dependency closure!
                unpacked = Path(td) / f"unpack_{mode}"
                unpacked.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zpath, "r") as zf:
                    zf.extractall(unpacked)
                    closure = verify_latex_package_closure(unpacked, packaged_files=zf.namelist(), run_pdflatex=False)
                    self.assertEqual(len(closure["required_files"]), 11)

            # Removing a referenced file MUST fail closure verification!
            broken_dir = Path(td) / "unpack_archived_r11"
            (broken_dir / "fig_public_benchmarks_r11.pdf").unlink()
            with self.assertRaises(FileNotFoundError):
                verify_latex_package_closure(broken_dir, run_pdflatex=False)

        if frozen_r11_sha_before is not None:
            self.assertEqual(sha256_file(str(frozen_r11)), frozen_r11_sha_before)

    # -------------------- ISSUE-039 (Derived Provenance Verifies Manifest & Input SHA-256) --------------------
    def test_issue039_derived_stats_provenance_rejects_manifest_and_input_hash_mismatch(self) -> None:
        runs_root = PROJECT_ROOT / "03_results_and_checkpoints" / "runs"
        src_dir = runs_root / "run_20261205_032131_02b77e03"
        der_dir = runs_root / "derived_stats_v4_run_20261205_032131_02b77e03"
        if not (src_dir.is_dir() and der_dir.is_dir()):
            self.skipTest("A100 source or v4 derived release absent")

        # Real A100 pair succeeds
        s_m, d_m, _, _ = verify_derived_stats_provenance(str(src_dir), str(der_dir))
        self.assertEqual(s_m["run_id"], d_m["metadata"]["source_run_id"])

        with tempfile.TemporaryDirectory() as td:
            # 1. Tamper source_manifest_sha256 while keeping source_run_id identical!
            tampered_man_dir = Path(td) / der_dir.name
            shutil.copytree(der_dir, tampered_man_dir)
            mp = tampered_man_dir / "manifest.json"
            mdata = json.loads(mp.read_text(encoding="utf-8"))
            mdata["metadata"]["source_manifest_sha256"] = "0" * 64
            mp.write_text(json.dumps(mdata, indent=2), encoding="utf-8")

            with self.assertRaises(ValueError):
                verify_derived_stats_provenance(str(src_dir), str(tampered_man_dir))

            for mode in ("v2_run", "a100_overleaf"):
                out_fail = Path(td) / f"out_{mode}"
                r = subprocess.run(
                    [
                        sys.executable, str(CODE_DIR / "build_paper_artifacts.py"),
                        "--data-version", mode,
                        "--run-dir", str(src_dir),
                        "--derived-stats-dir", str(tampered_man_dir),
                        "--out-dir", str(out_fail),
                    ],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
                )
                self.assertNotEqual(r.returncode, 0, f"{mode} MUST reject mismatched source_manifest_sha256")
                self.assertFalse(out_fail.exists(), f"{mode} MUST NOT create output dir on provenance failure")

            # 2. Restore source_manifest_sha256, tamper one input artifact hash!
            mdata["metadata"]["source_manifest_sha256"] = sha256_file(str(src_dir / "manifest.json"))
            mdata["metadata"]["source_input_artifacts_sha256"]["per_instance_satlib.json"] = "f" * 64
            mp.write_text(json.dumps(mdata, indent=2), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_derived_stats_provenance(str(src_dir), str(tampered_man_dir))

            # 3. Restore input hash, inject undeclared input artifact!
            mdata = json.loads((der_dir / "manifest.json").read_text(encoding="utf-8"))
            mdata["metadata"]["source_input_artifacts_sha256"]["rogue_undeclared.json"] = "a" * 64
            mp.write_text(json.dumps(mdata, indent=2), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_derived_stats_provenance(str(src_dir), str(tampered_man_dir))

    # -------------------- ISSUE-040 (Full Benchmark Schema Rejects Placeholder Nulls, Empty Seeds, Missing Hashes) --------------------
    def test_issue040_full_benchmark_schema_rejects_placeholders_and_missing_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Exact Codex counterexample: empty seeds, null metrics, val grid `[null]`, public records without file_sha256!
            pub = RunPublisher(td, run_id="placeholder_fb", config={"seeds": []}, run_mode="full_benchmark")
            pub.write_json_artifact("per_instance_synthetic.json", [
                {"family": "ER-200", "instance_id": "g0", "trw_raw": None, "bp_raw": None, "ms_k": None, "ms_time": None}
            ])
            pub.write_json_artifact("summary_synthetic.json", {"ER-200": {"n_instances": 1}})
            pub.write_json_artifact("spectral_audit_summary.json", {"overall": {"total_instances": 1}})
            pub.write_json_artifact("val_pareto.json", {"grid_records": [None]})
            pub.write_json_artifact("manifest_satlib.json", {"instances": [{"instance_id": "s0"}]})
            pub.write_json_artifact("per_instance_satlib.json", [{"instance_id": "s0"}])
            pub.write_json_artifact("summary_satlib.json", {"n_instances": 1, "paired_tests": {}})
            pub.write_json_artifact("spectral_satlib.json", {"overall": {"total_instances": 1}})
            pub.write_json_artifact("manifest_dimacs.json", {"instances": [{"instance_id": "d0"}]})
            pub.write_json_artifact("per_instance_dimacs.json", [{"instance_id": "d0"}])
            pub.write_json_artifact("summary_dimacs.json", {"n_instances": 1, "paired_tests": {}})
            pub.write_json_artifact("spectral_dimacs.json", {"overall": {"total_instances": 1}})
            pub.write_json_artifact("train_logs.json", {"dummy": {}})
            with self.assertRaises(ValueError):
                pub.publish_manifest()

            # Also reject summary_synthetic mean drift on a synthetic run with valid seed
            pub2 = RunPublisher(td, run_id="drift_syn", config={"seeds": [42]}, run_mode="synthetic")
            (Path(pub2.run_dir) / "trw_ncbp_seed42.pt").write_bytes(b"ckpt")
            pub2.register_existing_artifact("trw_ncbp_seed42.pt")
            pub2.write_json_artifact("per_instance_synthetic.json", [{
                "family": "ER-200", "instance_id": "g0", "N": 10, "M": 5, "graph_hash": "abc",
                "trw_raw": 5, "bp_raw": 5, "ms_k": 5, "ms_time": 5,
                "trw_raw_by_seed": {"42": 5},
                "bp_audit": {"status": "ok"}, "trw_audit": {"status": "ok"},
            }])
            pub2.write_json_artifact("summary_synthetic.json", {
                "ER-200": {"n_instances": 1, "metrics": {"trw_raw": {"mean": 99.0}}}
            })
            pub2.write_json_artifact("spectral_audit_summary.json", {"overall": {"total_instances": 1}})
            pub2.write_json_artifact("train_logs.json", {"warm_seed42": {"seed": 42, "final_loss": 0.1}})
            with self.assertRaises(ValueError):
                pub2.publish_manifest()

    # -------------------- ISSUE-041 (Strict Evidence Rejects Negative SR, Missing Method, High Residuals) --------------------
    def test_issue041_strict_evidence_rejects_impossible_spectral_records(self) -> None:
        good_bp = {
            "status": "ok", "spectral_radius": 1.5, "is_interior": True, "fp_converged": True,
            "fp_residual_inf": 5e-7, "eig_method": "arnoldi_ritz_approx", "eig_residual": 1e-8,
            "is_exact_full_spectrum": False,
        }
        bad_cases = [
            # 1. Negative spectral radius (-0.7)
            {**good_bp, "spectral_radius": -0.7},
            # 2. Missing eig_method and huge eig_residual=42
            {**good_bp, "spectral_radius": 0.8, "eig_method": None, "eig_residual": 42.0},
            # 3. Fixed-point residual exceeds paper protocol 1e-6
            {**good_bp, "spectral_radius": 0.8, "fp_residual_inf": 5e-6},
            # 4. Contradictory is_exact_full_spectrum=True on arnoldi_ritz_approx
            {**good_bp, "spectral_radius": 0.8, "is_exact_full_spectrum": True},
        ]
        for idx, bad_trw in enumerate(bad_cases):
            ov = summarize_spectral_audits(
                [{"instance_id": f"bad_{idx}", "family": "F", "bp_audit": good_bp, "trw_audit": bad_trw}],
                strict_evidence=True,
                fp_tol_max=1e-6,
                eig_tol_max=1e-3,
            )["overall"]
            self.assertEqual(ov["stabilized_certified_count"], 0, f"Case {idx} must not count as stabilized")
            self.assertEqual(ov["invalid_evidence_any_count"], 1, f"Case {idx} must be flagged invalid_evidence")
            self.assertEqual(ov["trw_failed_or_missing_count"], 1, f"Case {idx} must increment trw_failed")

        # Real A100 synthetic archive passes strict fp_tol_max=1e-6, eig_tol_max=1e-3 with 131/131 and 0 invalid!
        a100_syn = PROJECT_ROOT / "03_results_and_checkpoints" / "runs" / "run_20261205_032131_02b77e03" / "per_instance_synthetic.json"
        if a100_syn.exists():
            rows = json.loads(a100_syn.read_text(encoding="utf-8"))
            ov_a = summarize_spectral_audits(rows, strict_evidence=True, fp_tol_max=1e-6, eig_tol_max=1e-3)["overall"]
            self.assertEqual(ov_a["stabilization_fraction"], "131/131")
            self.assertEqual(ov_a["invalid_evidence_any_count"], 0)

    # -------------------- ISSUE-042 (Explicit Validation-Selected vs Fixed-Depth Policy) --------------------
    def test_issue042_explicit_depth_policy_modes(self) -> None:
        vp_fixture = {
            "selected_config": {
                "warm_start": True,
                "L_warm": 4,
                "selection_family": "RB-Inspired-500",
                "val_raw_mean": 39.20,
                "val_raw_ms_mean": 758.6,
            }
        }
        p_sel = resolve_execution_depth_policy(vp_fixture, policy_mode="validation_selected", fixed_L_warm=6)
        self.assertEqual(p_sel["executed_L_warm"], 4)
        self.assertEqual(p_sel["validation_selected_L_warm"], 4)
        self.assertTrue(p_sel["matches_validation_selection"])

        p_fix = resolve_execution_depth_policy(
            vp_fixture, policy_mode="fixed_depth", fixed_L_warm=6, fixed_reason="Cross-hardware 6L alignment"
        )
        self.assertEqual(p_fix["executed_L_warm"], 6)
        self.assertEqual(p_fix["validation_selected_L_warm"], 4)
        self.assertFalse(p_fix["matches_validation_selection"])
        self.assertEqual(p_fix["fixed_reason"], "Cross-hardware 6L alignment")

        with self.assertRaises(ValueError):
            resolve_execution_depth_policy(None, policy_mode="validation_selected", fixed_L_warm=6)

    # -------------------- ISSUE-043 (Output Isolation Blocks Before mkdir Across All Modes) --------------------
    def test_issue043_output_isolation_blocks_before_mkdir(self) -> None:
        runs_root = PROJECT_ROOT / "03_results_and_checkpoints" / "runs"
        src_dir = runs_root / "run_20261205_032131_02b77e03"
        der_dir = runs_root / "derived_stats_v4_run_20261205_032131_02b77e03"
        if not (src_dir.is_dir() and der_dir.is_dir()):
            self.skipTest("A100 source or v4 derived release absent")

        with tempfile.TemporaryDirectory() as td:
            # Copy source & derived into isolated temp root so we verify zero filesystem mutation cleanly
            t_src = Path(td) / src_dir.name
            t_der = Path(td) / der_dir.name
            shutil.copytree(src_dir, t_src)
            shutil.copytree(der_dir, t_der)

            for mode in ("v2_run", "a100_overleaf", "archived_r11"):
                for illegal_target in (t_src, t_src / "nested_illegal", t_der, t_der / "nested_illegal"):
                    before_src = sorted(p.name for p in t_src.iterdir())
                    before_der = sorted(p.name for p in t_der.iterdir())
                    r = subprocess.run(
                        [
                            sys.executable, str(CODE_DIR / "build_paper_artifacts.py"),
                            "--data-version", mode,
                            "--run-dir", str(t_src),
                            "--derived-stats-dir", str(t_der),
                            "--out-dir", str(illegal_target),
                        ],
                        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
                    )
                    self.assertNotEqual(r.returncode, 0, f"{mode} MUST reject {illegal_target}")
                    self.assertEqual(before_src, sorted(p.name for p in t_src.iterdir()), f"{mode} mutated t_src!")
                    self.assertEqual(before_der, sorted(p.name for p in t_der.iterdir()), f"{mode} mutated t_der!")

    # -------------------- ISSUE-044 (Legacy 2.0 Loader Works on Archived T4 Runs; 3.0 Missing Mode Rejected) --------------------
    def test_issue044_legacy_v20_loader_and_v30_strict_mode(self) -> None:
        runs_root = PROJECT_ROOT / "03_results_and_checkpoints" / "runs"
        for legacy_20 in ("run_20261204_160848_9d439351", "run_20261204_164543_3fdae89a"):
            rdir = runs_root / legacy_20
            if not rdir.is_dir():
                continue
            man_sha_before = sha256_file(str(rdir / "manifest.json"))
            # Default strict schema 3.0 loader MUST reject 2.0
            with self.assertRaises(RuntimeError):
                load_verified_run(str(rdir))
            # Explicit legacy loader MUST succeed and infer 'synthetic' without touching disk!
            m = load_legacy_verified_run(str(rdir), expected_run_mode="synthetic")
            self.assertEqual(m["schema_version"], "2.0")
            self.assertEqual(m["_inferred_legacy_run_mode"], "synthetic")
            self.assertEqual(sha256_file(str(rdir / "manifest.json")), man_sha_before)
            with self.assertRaises(RuntimeError):
                load_legacy_verified_run(str(rdir), expected_run_mode="full_benchmark")

        # Schema 3.0 missing run_mode MUST still be rejected even with allow_legacy=True
        with tempfile.TemporaryDirectory() as td:
            pub = RunPublisher(td, run_id="v30_nomode", run_mode="custom")
            pub.write_json_artifact("a.json", {"ok": 1})
            pub.publish_manifest()
            mp = Path(pub.run_dir) / "manifest.json"
            md = json.loads(mp.read_text(encoding="utf-8"))
            del md["run_mode"]
            mp.write_text(json.dumps(md), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                load_verified_run(pub.run_dir, allow_legacy=True)

    # -------------------- ISSUE-045 (KaMIS Provenance Cache & Source Snapshot Cross-Verification) --------------------
    def test_issue045_kamis_provenance_and_source_snapshot_cross_verify(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1. KaMIS provenance: detect missing stamp, stale cached binary, and wrong commit
            repo = Path(td) / "kamis_repo"
            repo.mkdir()
            subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True, capture_output=True)
            (repo / "README.md").write_text("kamis", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)
            commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()

            bin_p = repo / "deploy" / "redumis"
            bin_p.parent.mkdir(parents=True)
            bin_p.write_bytes(b"compiled_v1")

            # Missing build stamp MUST fail verification (even though git HEAD matches!)
            p_nostamp = verify_kamis_binary_provenance(str(bin_p), str(repo), commit)
            self.assertFalse(p_nostamp["verified"])
            self.assertEqual(p_nostamp["reason"], "missing_build_provenance_stamp")

            # Stamped build passes
            write_kamis_build_stamp(str(bin_p), str(repo), commit, compiler_info="g++ test")
            p_ok = verify_kamis_binary_provenance(str(bin_p), str(repo), commit)
            self.assertTrue(p_ok["verified"])

            # Overwriting binary with stale/different bytes while HEAD stays identical MUST fail!
            bin_p.write_bytes(b"stale_cached_binary")
            p_stale = verify_kamis_binary_provenance(str(bin_p), str(repo), commit)
            self.assertFalse(p_stale["verified"])
            self.assertEqual(p_stale["reason"], "stale_binary_cache_sha256_mismatch")

            # Wrong expected commit MUST fail!
            p_wrong = verify_kamis_binary_provenance(str(bin_p), str(repo), "0" * 40)
            self.assertFalse(p_wrong["verified"])
            self.assertIn("commit_mismatch", p_wrong["reason"])

            # 2. Source snapshot member mismatch vs environment.code_sha256 MUST fail load_verified_run!
            pub = RunPublisher(td, run_id="snap_tamper", run_mode="custom")
            pub.write_json_artifact("a.json", {"ok": 1})
            pub.publish_manifest(save_source_snapshot=True)
            # Initially valid
            load_verified_run(pub.run_dir)
            # Rebuild snapshot with tampered member and update top-level artifacts_sha256 ONLY
            snap_p = Path(pub.run_dir) / "source_snapshot.tar.gz"
            with tarfile.open(snap_p, "w:gz") as tf:
                payload = b"# tampered"
                ti = tarfile.TarInfo("trw_ncbp/types.py")
                ti.size = len(payload)
                tf.addfile(ti, io.BytesIO(payload))
            mp = Path(pub.run_dir) / "manifest.json"
            md = json.loads(mp.read_text(encoding="utf-8"))
            md["artifacts_sha256"]["source_snapshot.tar.gz"] = sha256_file(str(snap_p))
            mp.write_text(json.dumps(md, indent=2), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                load_verified_run(pub.run_dir)

    # -------------------- ISSUE-047 (Triangle-Free C4 Positive Energy & K_{10,10} Bipartite Instability) --------------------
    def test_issue047_triangle_free_c4_positive_energy_and_k10_10_bipartite_instability(self) -> None:
        # 1. On triangle-free C4 with h_init=0, mu=2.2, gated TRW and Pure-BP match identically,
        #    AND both have positive one-step update energy (~0.56765)!
        gd_c4 = graph_to_directed_edges(nx.cycle_graph(4))
        E_c4 = gd_c4.src.numel()
        h0 = torch.zeros((1, E_c4), dtype=torch.float32)
        mu_off = torch.tensor([[2.2 - float(self.m42.base_mu.item())]], dtype=torch.float32)
        with torch.no_grad():
            p_trw, osc_trw, h_trw, *_ = self.m42(
                gd_c4.N, gd_c4.src, gd_c4.dst, gd_c4.rev_idx, gd_c4.tri_norm,
                mu_offset=mu_off, h_init=h0, num_steps=1, use_correction=True, return_state=True,
            )
            p_bp, osc_bp, h_bp, *_ = self.m42(
                gd_c4.N, gd_c4.src, gd_c4.dst, gd_c4.rev_idx, gd_c4.tri_norm,
                mu_offset=mu_off, h_init=h0, num_steps=1, use_correction=False, return_state=True,
            )
        self.assertTrue(torch.allclose(h_trw, h_bp, atol=1e-7))
        self.assertTrue(torch.allclose(p_trw, p_bp, atol=1e-7))
        expected_e = (0.5 * (2.2 - math.log(2.0))) ** 2  # ~0.567651
        self.assertAlmostEqual(float(osc_trw.item()), expected_e, places=4)
        self.assertAlmostEqual(float(osc_bp.item()), expected_e, places=4)
        self.assertGreater(float(osc_trw.item()), 0.5)

        # 2. On triangle-free K_{10,10} at mu=4.0, uniform interior fixed point h* = 4 - 9*log(1+exp(h*))
        #    sits near -0.44761 with Jacobian eigenvalue 0.5 - 4.5*sigma(h*) ~= -1.25468 (|eig| > 1)!
        lo, hi = -2.0, 2.0
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if mid - (4.0 - 9.0 * math.log1p(math.exp(mid))) < 0.0:
                lo = mid
            else:
                hi = mid
        h_star = 0.5 * (lo + hi)
        sig_star = 1.0 / (1.0 + math.exp(-h_star))
        lam_one = 0.5 - 4.5 * sig_star
        self.assertAlmostEqual(h_star, -0.44761, places=4)
        self.assertAlmostEqual(lam_one, -1.25468, places=4)
        self.assertGreater(abs(lam_one), 1.2)

    # -------------------- ISSUE-049 (Approved A100 Release Lock Rejects L4, Old Derived, Modified R10) --------------------
    def test_issue049_a100_overleaf_rejects_unapproved_inputs_while_v2_run_accepts_l4(self) -> None:
        runs_root = PROJECT_ROOT / "03_results_and_checkpoints" / "runs"
        a100_dir = runs_root / "run_20261205_032131_02b77e03"
        a100_v4 = runs_root / "derived_stats_v4_run_20261205_032131_02b77e03"
        a100_old = runs_root / "derived_stats_run_20261205_032131_02b77e03"
        l4_dir = runs_root / "run_20261205_044221_5db91aaf"
        l4_v4 = runs_root / "derived_stats_v4_run_20261205_044221_5db91aaf"
        r10_orig = PROJECT_ROOT / "03_results_and_checkpoints" / "ablation_round10_frozen.json"
        if not all(p.exists() for p in (a100_dir, a100_v4, a100_old, l4_dir, l4_v4, r10_orig)):
            self.skipTest("Required A100/L4/R10 artifacts absent")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # Negative 1: Real L4 run + matching L4 v4 derived MUST be rejected by a100_overleaf BEFORE creating out_dir!
            out_l4_bad = td_p / "bad_l4_as_a100"
            r1 = subprocess.run(
                [
                    sys.executable, str(CODE_DIR / "build_paper_artifacts.py"),
                    "--data-version", "a100_overleaf",
                    "--run-dir", str(l4_dir),
                    "--derived-stats-dir", str(l4_v4),
                    "--out-dir", str(out_l4_bad),
                ],
                capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
            )
            self.assertNotEqual(r1.returncode, 0)
            self.assertFalse(out_l4_bad.exists())

            # Negative 2: Older same-source derived_stats (fp_tol_max=1e-5) MUST be rejected by a100_overleaf!
            out_old_bad = td_p / "bad_old_derived"
            r2 = subprocess.run(
                [
                    sys.executable, str(CODE_DIR / "build_paper_artifacts.py"),
                    "--data-version", "a100_overleaf",
                    "--run-dir", str(a100_dir),
                    "--derived-stats-dir", str(a100_old),
                    "--out-dir", str(out_old_bad),
                ],
                capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
            )
            self.assertNotEqual(r2.returncode, 0)
            self.assertFalse(out_old_bad.exists())

            # Negative 3: Modified Round 10 JSON (RB-500 38.63 -> 37.63) MUST be rejected by a100_overleaf!
            r10_mod = td_p / "ablation_r10_tampered.json"
            r10_data = json.loads(r10_orig.read_text(encoding="utf-8"))
            r10_data["variants"][0]["RB-500"]["size"] = 37.63
            r10_mod.write_text(json.dumps(r10_data, indent=2), encoding="utf-8")
            out_r10_bad = td_p / "bad_r10"
            r3 = subprocess.run(
                [
                    sys.executable, str(CODE_DIR / "build_paper_artifacts.py"),
                    "--data-version", "a100_overleaf",
                    "--run-dir", str(a100_dir),
                    "--derived-stats-dir", str(a100_v4),
                    "--r10-json", str(r10_mod),
                    "--out-dir", str(out_r10_bad),
                ],
                capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
            )
            self.assertNotEqual(r3.returncode, 0)
            self.assertFalse(out_r10_bad.exists())

            # Positive 1: Same L4 run + matching L4 v4 derived SUCCEEDS under --data-version v2_run!
            out_l4_ok = td_p / "ok_l4_v2_run"
            r_ok = subprocess.run(
                [
                    sys.executable, str(CODE_DIR / "build_paper_artifacts.py"),
                    "--data-version", "v2_run",
                    "--run-dir", str(l4_dir),
                    "--derived-stats-dir", str(l4_v4),
                    "--out-dir", str(out_l4_ok),
                ],
                capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
            )
            self.assertEqual(r_ok.returncode, 0, f"v2_run on L4 failed: {r_ok.stderr}\n{r_ok.stdout}")
            self.assertTrue((out_l4_ok / "v2_build_manifest.json").exists())
            pareto_tex = (out_l4_ok / "tab_pareto_v2.tex").read_text(encoding="utf-8")
            self.assertIn(r"Validation selected $L_{\mathrm{warm}}=4$.", pareto_tex)
            self.assertIn(r"Benchmark execution used $L_{\mathrm{warm}}=6$.", pareto_tex)

            # Positive 2: Approved A100 ZIP cross-check: prose & table header comments agree on A100 run_id
            a100_zip = PROJECT_ROOT / "01_paper" / "TRW_NCBP_Overleaf_A100_Clean.zip"
            with zipfile.ZipFile(a100_zip, "r") as zf:
                draft = zf.read("TRW_NCBP_Paper_Draft.tex").decode("utf-8")
                tmain = zf.read("tab_main_a100.tex").decode("utf-8")
                self.assertIn(r"run\_20261205\_032131\_02b77e03", draft)
                self.assertIn("run_id=run_20261205_032131_02b77e03", tmain)
                self.assertIn("derived_stats=derived_stats_v4_run_20261205_032131_02b77e03", tmain)

    # -------------------- ISSUE-046, 048, 050, 051, 052, 053 (Final Manuscript, Table & BibTeX Hygiene) --------------------
    def test_checkpoint_rejects_nonfinite_model(self) -> None:
        with self.assertRaisesRegex(ValueError, "base_mu must be finite"):
            TreeReweightedNCBP(base_mu=float("nan"))
        with tempfile.TemporaryDirectory() as temp_dir:
            ckpt = Path(temp_dir) / "bad.pt"
            state = TreeReweightedNCBP().state_dict()
            state["base_mu"].fill_(float("inf"))
            torch.save(state, ckpt)
            with self.assertRaisesRegex(ValueError, "base_mu.*non-finite"):
                load_trw_checkpoint(str(ckpt))

    def test_dimacs_transient_download_retry_retains_hash_check(self) -> None:
        payload = b"p edge 4 2\ne 1 2\ne 3 4\n"
        digest = hashlib.sha256(payload).hexdigest()
        source = "https://example.invalid/test.clq"
        entry = BenchmarkManifestEntry("test", "DIMACS", 2, "test", True, (source,),
                                       expected_n=4, expected_mis_m=4, expected_sha256=digest)
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("trw_ncbp.benchmarks.download_file_atomic") as download:
                def after_failure(url, destination, expected_sha256):
                    self.assertEqual((url, expected_sha256), (source, digest))
                    if download.call_count == 1:
                        raise OSError("short read")
                    Path(destination).write_bytes(payload)

                download.side_effect = after_failure
                instances, _ = load_canonical_dimacs_suite(temp_dir, manifest_entries=(entry,), download=True)
                self.assertEqual(download.call_count, 2)
                self.assertEqual(len(instances), 1)

    def test_portable_kamis_timeout_and_missing_smoke_checkpoints(self) -> None:
        graph = nx.cycle_graph(5)
        for time_limit, grace in ((float("nan"), 5.0), (0.0, 5.0), (1.0, float("inf")), (1.0, -1.0)):
            with self.subTest(time_limit=time_limit, grace=grace), self.assertRaises(ValueError):
                run_kamis_redumis(graph, time_limit=time_limit, process_timeout_grace=grace)
        with tempfile.TemporaryDirectory() as temp_dir:
            missing_binary = str(Path(temp_dir) / "missing-redumis")
            result = run_kamis_redumis(graph, kamis_bin=missing_binary)
            self.assertEqual(result.status, "skipped")
            proc = subprocess.run(
                [sys.executable, "-B", str(CODE_DIR / "run_smoke.py"), "--checkpoints-dir", temp_dir],
                capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(proc.returncode, 2, proc.stderr)
            self.assertIn("No .pt checkpoints found", proc.stderr)

    def test_issue046_through_053_manuscript_tables_bibtex_and_availability_hygiene(self) -> None:
        ov = PROJECT_ROOT / "01_paper" / "overleaf_src"
        draft = (ov / "TRW_NCBP_Paper_Draft.tex").read_text(encoding="utf-8")
        proofs = (ov / "TRW_NCBP_Theorems_and_Proofs.tex").read_text(encoding="utf-8")
        refs = (ov / "refs.bib").read_text(encoding="utf-8")
        tmain = (ov / "tab_main_a100.tex").read_text(encoding="utf-8")
        tpublic = (ov / "tab_public_a100.tex").read_text(encoding="utf-8")
        tdim = (ov / "tab_dimacs_a100.tex").read_text(encoding="utf-8")

        # ISSUE-046 & ISSUE-051: No overclaiming equivalence or misleading parallel tempering wording
        for banned in ("statistically tied", "statistically tying", "tempering", "eliminates QUBO", "zero-leakage"):
            self.assertNotIn(banned.lower(), draft.lower(), f"Banned phrasing {banned!r} found in draft")
            self.assertNotIn(banned.lower(), proofs.lower(), f"Banned phrasing {banned!r} found in proofs")
        self.assertIn("percentage points", draft)
        self.assertIn("tie-preserving ranks and a normal approximation", draft)
        self.assertNotIn("exact tie-preserving one-sided paired Wilcoxon", draft)

        # ISSUE-050: Availability statements & root LICENSE exist
        self.assertIn("Data Availability", draft)
        self.assertIn("Code Availability", draft)
        self.assertTrue((PROJECT_ROOT / "LICENSE").is_file())

        # ISSUE-052: Main synthetic & DIMACS tables split into readable tables without extreme resizebox compression
        self.assertNotIn(r"\resizebox{\linewidth}{!}", tmain)
        self.assertNotIn(r"\resizebox{\linewidth}{!}", tdim)
        self.assertNotIn(r"\resizebox", tpublic)
        satlib_row = next(row for row in tpublic.splitlines() if row.startswith(r"\shortstack[l]{SATLIB"))
        self.assertEqual(satlib_row.count(r"\shortstack"), 7)
        for lbl in (r"\label{tab:main_a100}", r"\label{tab:runtime_spectral_a100}"):
            self.assertIn(lbl, tmain)
        for lbl in (r"\label{tab:dimacs_detail}", r"\label{tab:dimacs_spectral}"):
            self.assertIn(lbl, tdim)

        # ISSUE-053: Correct Spanish compound surname in BibTeX
        self.assertIn(r"Garcia Satorras, V{\'i}ctor", refs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
