import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import networkx as nx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_cor_submission import latex_text, load_submission_summary
from run_cor_benchmark import RUN, SOURCE_RUN, Instance, budget_summary, measure, sha256, verified_checkpoint, verify_run_checkpoint_provenance
from trw_ncbp.cor_baselines import maximal_rows, solve_pcqo_torch


class TestCorBenchmark(unittest.TestCase):
    def test_checkpoint_is_bound_to_formal_a100_seed42(self):
        path, digest, manifest_sha = verified_checkpoint(42)
        self.assertEqual(path, RUN / "trw_ncbp_seed42.pt")
        self.assertEqual(path.parent.name, "run_20261205_032131_02b77e03")
        self.assertEqual(digest, "091084a22dac4f376e389544379176326a5f733043601467c0e0718c90400e42")
        metadata = {"model_seed": 42, "source_run": SOURCE_RUN, "source_manifest_sha256": manifest_sha,
                    "checkpoint_file": path.name, "checkpoint_sha256": digest}
        verify_run_checkpoint_provenance(metadata)
        with self.assertRaisesRegex(ValueError, "checkpoint provenance"):
            verify_run_checkpoint_provenance(metadata | {"checkpoint_sha256": "31218a1f64706a2f9fba8ec78d0218ec4a3f1e7575c52c845f28dabe6fcf4d79"})

    def test_checkpoint_hash_mismatch_fails_before_deserialization(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "manifest.json").write_bytes((RUN / "manifest.json").read_bytes())
            (run / "trw_ncbp_seed42.pt").write_bytes(b"not the approved checkpoint")
            with patch("run_cor_benchmark.RUN", run):
                with self.assertRaisesRegex(ValueError, "checkpoint SHA-256 mismatch"):
                    verified_checkpoint(42)

    def test_greedy_solver_and_final_verifier_share_adjacency(self):
        instance = Instance("test", "edge", nx.path_graph(2), "unused", 1)
        with patch("run_cor_benchmark.multistart_greedy_2opt", return_value=SimpleNamespace(vertices=[0])) as solve:
            with patch("run_cor_benchmark.verify_independent_set", return_value=1) as verify:
                row = measure(instance, "greedy_2opt", 8, 777, 42, 0, torch.device("cpu"))
        self.assertIs(solve.call_args.args[0], verify.call_args.args[1])
        self.assertEqual(row["size"], 1)

    def test_submission_provenance_accepts_an_alternate_cuda_device(self):
        checkpoint, digest, source_digest = verified_checkpoint(42)
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            checksums = {}
            for name in ("observations.json", "budget_summary.json"):
                (run / name).write_text("[]", encoding="utf-8")
                checksums[name] = sha256(run / name)
            manifest = {"pilot": False, "instances": 90, "device": "cuda", "gpu": "Alternative GPU & model_1",
                        "model_seed": 42, "source_run": SOURCE_RUN, "source_manifest_sha256": source_digest,
                        "checkpoint_file": checkpoint.name, "checkpoint_sha256": digest, "artifacts_sha256": checksums}
            path = run / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            summary = run / "summary.json"
            summary.write_text(json.dumps({"run_manifest_sha256": sha256(path)}), encoding="utf-8")
            verified, _ = load_submission_summary(run, summary)
            self.assertEqual(latex_text(verified["gpu"]), r"Alternative GPU \& model\_1")
            (run / "observations.json").write_text("[1]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Run artifact SHA-256 mismatch"):
                load_submission_summary(run, summary)

    def test_budget_summary_keeps_late_and_missing_results_out_of_quality(self):
        point = {"family": "test", "method": "pcqo_torch", "effort": 1, "model_seed": 42, "known_opt": 8}
        rows = [point | {"size": size, "elapsed_ms": elapsed} for size, elapsed in [(4, 5.0), (8, 12.0), (None, 1.0)]]
        summary, late = budget_summary(rows, [5.0, 15.0])
        self.assertEqual((summary["completed"], summary["observations"], summary["mean_pct_opt_when_completed"]), (1, 3, 50))
        self.assertEqual((late["completed"], late["mean_size_when_completed"]), (2, 6))

    def test_pcqo_checks_maximality_as_well_as_feasibility(self):
        adjacency = torch.tensor([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]])
        candidates = torch.tensor([[1, 0, 0], [1, 1, 0], [0, 1, 0], [1, 0, 1]], dtype=torch.bool)
        self.assertEqual(maximal_rows(candidates, adjacency).tolist(), [False, False, True, True])

    def test_pcqo_returns_a_complete_set_on_an_edgeless_graph(self):
        graph = nx.empty_graph(3)
        result = solve_pcqo_torch(graph, 8, 42, torch.device("cpu"))
        self.assertEqual(result, [0, 1, 2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
