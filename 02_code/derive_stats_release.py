"""
Deterministic CLI to generate an immutable derived statistics release from a hash-verified
source benchmark run without modifying the source run directory (ISSUE-028, ISSUE-031).

Usage:
  python 02_code/derive_stats_release.py \
      --source-run-dir 03_results_and_checkpoints/runs/run_20261205_032131_02b77e03
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from trw_ncbp.reporting import derive_statistics_release, verify_derived_stats_provenance


def main() -> int:
    parser = argparse.ArgumentParser(description="Create an immutable derived_stats release from a verified run.")
    parser.add_argument(
        "--source-run-dir",
        type=str,
        default=str(PROJECT_ROOT / "03_results_and_checkpoints" / "runs" / "run_20261205_032131_02b77e03"),
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=str(PROJECT_ROOT / "03_results_and_checkpoints" / "runs"),
    )
    parser.add_argument("--run-id", type=str, default="", help="Optional explicit derived run_id")
    parser.add_argument("--fp-tol-max", type=float, default=1e-6, help="Strict fixed-point residual tolerance")
    parser.add_argument("--eig-tol-max", type=float, default=1e-3, help="Strict eigenpair residual tolerance")
    args = parser.parse_args()

    out_dir = derive_statistics_release(
        source_run_dir=args.source_run_dir,
        output_root=args.output_root,
        run_id=args.run_id or None,
        extra_source_files=[str(Path(__file__).resolve())],
        fp_tol_max=args.fp_tol_max,
        eig_tol_max=args.eig_tol_max,
    )
    _src_man, man, _src_sha, _der_sha = verify_derived_stats_provenance(
        args.source_run_dir, out_dir, expected_source_mode="full_benchmark"
    )
    print("Published and provenance-verified derived_stats release:", out_dir)
    print(json.dumps({
        "run_id": man["run_id"],
        "schema_version": man["schema_version"],
        "source_run_id": man["metadata"]["source_run_id"],
        "source_manifest_sha256": man["metadata"]["source_manifest_sha256"],
        "artifacts": sorted(man["artifacts_sha256"].keys()),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
