"""
Statistical reporting (tie-preserving paired Wilcoxon from exact differences/rationals,
bootstrap CI, Holm-Bonferroni, strict multi-seed coverage separation), source/environment
provenance, semantic-checked immutable RunPublisher (schema 3.0), legacy run loader, and
derived statistics release publisher
(ISSUE-008, ISSUE-012, ISSUE-020, ISSUE-021, ISSUE-022, ISSUE-028, ISSUE-030, ISSUE-034, ISSUE-035).
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tarfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon

from .spectral import summarize_spectral_audits
from .types import check_all_finite, dump_strict_json


STATS_IMPL_VERSION = "3.0"
CURRENT_SCHEMA_VERSION = "3.0"
LEGACY_SCHEMA_VERSIONS = ("2.0", "2.1")

REQUIRED_ARTIFACTS_BY_MODE: Dict[str, Tuple[str, ...]] = {
    "smoke": ("per_instance.json", "summary.json", "spectral_summary.json"),
    "synthetic": (
        "per_instance_synthetic.json",
        "summary_synthetic.json",
        "spectral_audit_summary.json",
        "train_logs.json",
    ),
    "full_benchmark": (
        "per_instance_synthetic.json",
        "summary_synthetic.json",
        "spectral_audit_summary.json",
        "val_pareto.json",
        "manifest_satlib.json",
        "per_instance_satlib.json",
        "summary_satlib.json",
        "spectral_satlib.json",
        "manifest_dimacs.json",
        "per_instance_dimacs.json",
        "summary_dimacs.json",
        "spectral_dimacs.json",
        "train_logs.json",
    ),
    "derived_stats": (
        "summary_satlib.json",
        "summary_dimacs.json",
        "spectral_audit_summary.json",
        "spectral_dimacs.json",
        "spectral_satlib.json",
    ),
    "custom": (),
}

LEGACY_REQUIRED_ARTIFACTS_BY_MODE: Dict[str, Tuple[str, ...]] = {
    "smoke": ("per_instance.json", "summary.json", "spectral_summary.json"),
    "synthetic": (
        "per_instance_synthetic.json",
        "summary_synthetic.json",
        "spectral_audit_summary.json",
        "train_logs.json",
    ),
    "full_benchmark": (
        "per_instance_synthetic.json",
        "summary_synthetic.json",
        "spectral_audit_summary.json",
        "val_pareto.json",
        "per_instance_satlib.json",
        "summary_satlib.json",
        "per_instance_dimacs.json",
        "summary_dimacs.json",
        "train_logs.json",
    ),
    "custom": (),
}


def _exact_signed_rank_keys(fractions_seq: Sequence[Fraction]) -> np.ndarray:
    """
    Map exact Fraction differences to signed integer order keys preserving exact equality ties
    and ordering of |d_i| with zero floating-point rounding distortion and zero overflow.
    Since Wilcoxon signed-rank depends solely on signs and exact ranks of |d_i|, this yields
    tie-preserving rank statistics. SciPy calibrates p-values with its automatic method.
    """
    unique_pos = sorted({abs(f) for f in fractions_seq if f != 0})
    rank_map = {val: idx + 1 for idx, val in enumerate(unique_pos)}
    keys = []
    for f in fractions_seq:
        if f == 0:
            keys.append(0.0)
        elif f > 0:
            keys.append(float(rank_map[abs(f)]))
        else:
            keys.append(-float(rank_map[abs(f)]))
    return np.asarray(keys, dtype=np.float64)


def paired_wilcoxon_from_diffs(
    diffs: Sequence[Optional[float]],
    alternative: str = "greater",
    n_bootstrap: int = 2000,
    seed: int = 0,
    exact_rank_diffs: Optional[Sequence[Optional[Fraction]]] = None,
) -> Dict[str, Any]:
    """
    ISSUE-028: Paired Wilcoxon signed-rank test directly on defined paired differences.
    When `exact_rank_diffs` (exact `Fraction` values) are provided, Wilcoxon ranks are computed
    from exact tie-preserving signed order keys while effect sizes/CIs use `diffs`.
    """
    if exact_rank_diffs is not None and len(exact_rank_diffs) != len(diffs):
        raise ValueError("exact_rank_diffs must have same length as diffs")

    n_total = len(diffs)
    valid_diffs: List[float] = []
    valid_fracs: List[Fraction] = []
    for i, d in enumerate(diffs):
        if d is None:
            continue
        fd = float(d)
        if not math.isfinite(fd):
            continue
        if exact_rank_diffs is not None:
            fr = exact_rank_diffs[i]
            if fr is None:
                continue
            valid_fracs.append(fr)
        valid_diffs.append(fd)

    n_pairs = len(valid_diffs)
    if n_pairs == 0:
        return {
            "status": "no_valid_pairs",
            "n_total": n_total,
            "n_pairs": 0,
            "stat": None,
            "p_value": None,
            "mean_diff": None,
            "median_diff": None,
            "ci95_low": None,
            "ci95_high": None,
            "tie_mode": "exact_rational" if exact_rank_diffs is not None else "direct_diff",
        }

    diff_arr = np.asarray(valid_diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_pairs, size=(n_bootstrap, n_pairs))
    boot_means = diff_arr[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

    base = {
        "n_total": n_total,
        "n_pairs": n_pairs,
        "mean_diff": float(np.mean(diff_arr)),
        "median_diff": float(np.median(diff_arr)),
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "tie_mode": "exact_rational" if exact_rank_diffs is not None else "direct_diff",
    }

    if exact_rank_diffs is not None:
        if all(f == 0 for f in valid_fracs):
            return {**base, "status": "all_zero_differences", "stat": 0.0, "p_value": None}
        rank_input = _exact_signed_rank_keys(valid_fracs)
    else:
        if np.all(diff_arr == 0.0):
            return {**base, "status": "all_zero_differences", "stat": 0.0, "p_value": None}
        rank_input = diff_arr

    try:
        res = wilcoxon(rank_input, alternative=alternative, method="auto")
        return {
            **base,
            "status": "ok",
            "stat": float(res.statistic),
            "p_value": float(res.pvalue),
        }
    except Exception as exc:
        return {
            **base,
            "status": "test_failed",
            "stat": None,
            "p_value": None,
            "error_reason": str(exc),
        }


def paired_wilcoxon_report(
    a: Sequence[Optional[float]],
    b: Sequence[Optional[float]],
    alternative: str = "greater",
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Rigorous paired Wilcoxon signed-rank test on finite paired observations (never swallows errors)."""
    if len(a) != len(b):
        raise ValueError(f"Paired arrays must have equal length, got {len(a)} vs {len(b)}")

    diffs: List[Optional[float]] = []
    fracs: List[Optional[Fraction]] = []
    all_int_like = True
    for xa, xb in zip(a, b):
        if xa is None or xb is None:
            diffs.append(None)
            fracs.append(None)
            continue
        fa, fb = float(xa), float(xb)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            diffs.append(None)
            fracs.append(None)
            continue
        diffs.append(fa - fb)
        if isinstance(xa, int) and not isinstance(xa, bool) and isinstance(xb, int) and not isinstance(xb, bool):
            fracs.append(Fraction(xa - xb, 1))
        else:
            all_int_like = False
            fracs.append(None)

    return paired_wilcoxon_from_diffs(
        diffs,
        alternative=alternative,
        n_bootstrap=n_bootstrap,
        seed=seed,
        exact_rank_diffs=fracs if all_int_like else None,
    )


def paired_wilcoxon_pct_opt(
    a_raw: Sequence[Optional[float]],
    b_raw: Sequence[Optional[float]],
    opts: Sequence[Optional[float]],
    alternative: str = "greater",
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> Dict[str, Any]:
    """
    ISSUE-028: Tie-preserving paired Wilcoxon test for %OPT ratios.
    Computes exact rational differences `Fraction(a - b) / Fraction(opt)` so:
      - For fixed OPT (e.g. SATLIB OPT=403), ranks & p-values are 100% identical to integer count diffs.
      - For variable OPT (e.g. DIMACS), exact rational ties are preserved without float subtraction drift.
    """
    if not (len(a_raw) == len(b_raw) == len(opts)):
        raise ValueError("a_raw, b_raw, and opts must have equal length")

    diffs_pct: List[Optional[float]] = []
    exact_fracs: List[Optional[Fraction]] = []
    for xa, xb, xo in zip(a_raw, b_raw, opts):
        if xa is None or xb is None or xo is None:
            diffs_pct.append(None)
            exact_fracs.append(None)
            continue
        fa, fb, fo = float(xa), float(xb), float(xo)
        if not (math.isfinite(fa) and math.isfinite(fb) and math.isfinite(fo) and fo > 0.0):
            diffs_pct.append(None)
            exact_fracs.append(None)
            continue
        if (
            isinstance(xa, int) and not isinstance(xa, bool)
            and isinstance(xb, int) and not isinstance(xb, bool)
            and isinstance(xo, int) and not isinstance(xo, bool)
        ):
            fr = Fraction(xa - xb, xo)
        else:
            fr = Fraction(str(fa - fb)) / Fraction(str(fo))
        exact_fracs.append(fr)
        diffs_pct.append(float(fr) * 100.0)

    return paired_wilcoxon_from_diffs(
        diffs_pct,
        alternative=alternative,
        n_bootstrap=n_bootstrap,
        seed=seed,
        exact_rank_diffs=exact_fracs,
    )


def holm_bonferroni_adjust(p_values: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
    """Apply Holm-Bonferroni FWER adjustment across a named comparison family."""
    valid = [(k, float(v)) for k, v in p_values.items() if v is not None and math.isfinite(float(v))]
    valid.sort(key=lambda kv: kv[1])
    m = len(valid)
    adjusted: Dict[str, Optional[float]] = {k: None for k in p_values}
    running_max = 0.0
    for rank, (k, p) in enumerate(valid):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        adjusted[k] = running_max
    return adjusted


def summarize_per_instance_records(
    records: Sequence[Dict[str, Any]],
    methods: Sequence[str],
    primary_method: str = "trw_raw",
    holm_family_name: str = "per_benchmark_valid_baselines",
) -> Dict[str, Any]:
    """Derive summaries strictly from per-instance records, separating coverage and paired inference."""
    n_total = len(records)
    metrics: Dict[str, Any] = {}
    for m in methods:
        vals = []
        missing = 0
        for rec in records:
            v = rec.get(m)
            if v is not None and isinstance(v, (int, float)) and (not isinstance(v, bool)) and math.isfinite(float(v)):
                vals.append(float(v))
            else:
                missing += 1
        metrics[m] = {
            "n_total": n_total,
            "n_valid": len(vals),
            "n_missing_or_failed": missing,
            "mean": float(np.mean(vals)) if vals else None,
            "std": float(np.std(vals)) if vals else None,
        }

    paired_tests: Dict[str, Any] = {}
    raw_p: Dict[str, Optional[float]] = {}
    if primary_method in methods:
        a_seq = [r.get(primary_method) for r in records]
        for other in methods:
            if other == primary_method:
                continue
            b_seq = [r.get(other) for r in records]
            rep = paired_wilcoxon_report(a_seq, b_seq)
            paired_tests[f"{primary_method}_vs_{other}"] = rep
            raw_p[f"{primary_method}_vs_{other}"] = rep["p_value"]

    holm = holm_bonferroni_adjust(raw_p)
    n_family = sum(1 for v in raw_p.values() if v is not None)
    for k, adj_p in holm.items():
        paired_tests[k]["p_holm"] = adj_p
        paired_tests[k]["holm_family"] = holm_family_name
        paired_tests[k]["holm_family_size"] = n_family

    return {
        "n_instances": n_total,
        "stats_impl_version": STATS_IMPL_VERSION,
        "metrics": metrics,
        "paired_tests": paired_tests,
    }


def summarize_public_suite_records(
    records: Sequence[Dict[str, Any]],
    raw_methods: Sequence[str] = ("trw_raw", "trw_opt", "bp_raw", "ms_k", "ms_time", "kamis"),
    primary_method: str = "trw_raw",
    opt_key: str = "known_opt",
) -> Dict[str, Any]:
    """
    ISSUE-028: Clean same-unit public suite aggregator.
      - `paired_tests`: count-level paired Wilcoxon with tie-preserving ranks (`holm_family_size <= len(raw_methods) - 1`).
      - `paired_tests_pct_opt`: paired Wilcoxon on `%OPT` with exact rational tie handling (`holm_family_size <= 5`),
        guaranteed identical p-value to raw counts whenever OPT is constant across instances (e.g. SATLIB=403).
      - Never creates cross-unit `trw_raw_vs_*_pct_opt` comparisons!
    """
    pct_methods = [f"{m}_pct_opt" for m in raw_methods]
    raw_summary = summarize_per_instance_records(
        records,
        methods=raw_methods,
        primary_method=primary_method,
        holm_family_name="public_raw_vs_baselines",
    )
    pct_metrics_only = summarize_per_instance_records(
        records,
        methods=pct_methods,
        primary_method="__none__",
        holm_family_name="public_pct_opt_vs_baselines",
    )["metrics"]

    opts = [r.get(opt_key) for r in records]
    a_raw = [r.get(primary_method) for r in records]
    paired_pct: Dict[str, Any] = {}
    raw_p_pct: Dict[str, Optional[float]] = {}
    for other in raw_methods:
        if other == primary_method:
            continue
        b_raw = [r.get(other) for r in records]
        rep = paired_wilcoxon_pct_opt(a_raw, b_raw, opts)
        key = f"{primary_method}_pct_opt_vs_{other}_pct_opt"
        paired_pct[key] = rep
        raw_p_pct[key] = rep["p_value"]

    holm_pct = holm_bonferroni_adjust(raw_p_pct)
    n_fam_pct = sum(1 for v in raw_p_pct.values() if v is not None)
    for k, adj_p in holm_pct.items():
        paired_pct[k]["p_holm"] = adj_p
        paired_pct[k]["holm_family"] = "public_pct_opt_vs_baselines"
        paired_pct[k]["holm_family_size"] = n_fam_pct

    return {
        "n_instances": len(records),
        "stats_impl_version": STATS_IMPL_VERSION,
        "metrics": {**raw_summary["metrics"], **pct_metrics_only},
        "paired_tests": raw_summary["paired_tests"],
        "paired_tests_pct_opt": paired_pct,
    }


def summarize_multiseed_and_paired(
    records: Sequence[Dict[str, Any]],
    primary_seed: int,
    baselines: Sequence[str] = ("bp_raw", "ms_k", "ms_time", "highs", "kamis"),
    expected_seeds: Optional[Sequence[int]] = None,
    allow_legacy_scalar_fallback: bool = False,
    graph_avg_missing_policy: str = "require_complete",
) -> Dict[str, Any]:
    """
    ISSUE-021 & ISSUE-034: Strictly separate multi-seed descriptive statistics from single-seed
    paired inference and graph-averaged paired inference with explicit seed coverage contracts.
      - Never attributes missing `primary_seed` records to untagged `trw_raw` unless
        `allow_legacy_scalar_fallback=True` AND `record.get("trw_raw_seed") == primary_seed`.
      - Under `graph_avg_missing_policy == "require_complete"` (default), only graphs carrying ALL
        `expected_seeds` enter the graph-averaged cross-seed test (avoiding heterogeneous seed subsets).
    """
    if graph_avg_missing_policy not in ("require_complete", "available_mean"):
        raise ValueError(f"Unknown graph_avg_missing_policy: {graph_avg_missing_policy!r}")

    n_total = len(records)
    observed_seeds = sorted({str(s) for r in records for s in r.get("trw_raw_by_seed", {}).keys()})
    if expected_seeds is not None:
        seed_list = sorted({str(int(s)) for s in expected_seeds} | set(observed_seeds))
        required_seed_set = [str(int(s)) for s in expected_seeds]
    else:
        seed_list = observed_seeds
        required_seed_set = list(observed_seeds)

    # 1. Multi-seed descriptive statistics + explicit per-seed coverage
    per_seed_means: Dict[str, Optional[float]] = {}
    per_seed_coverage: Dict[str, Dict[str, int]] = {}
    for sd in seed_list:
        vals = [
            float(r["trw_raw_by_seed"][sd])
            for r in records
            if sd in r.get("trw_raw_by_seed", {})
            and r["trw_raw_by_seed"][sd] is not None
            and math.isfinite(float(r["trw_raw_by_seed"][sd]))
        ]
        per_seed_means[sd] = float(np.mean(vals)) if vals else None
        per_seed_coverage[sd] = {
            "n_total": n_total,
            "n_valid": len(vals),
            "n_missing": n_total - len(vals),
        }

    complete_seed_means = [
        per_seed_means[sd]
        for sd in required_seed_set
        if per_seed_means.get(sd) is not None and per_seed_coverage[sd]["n_valid"] == n_total
    ]
    valid_seed_means = [v for v in per_seed_means.values() if v is not None]
    all_seeds_complete = bool(required_seed_set) and all(
        per_seed_coverage[sd]["n_valid"] == n_total for sd in required_seed_set
    )

    multiseed_desc = {
        "seeds": seed_list,
        "expected_seeds": required_seed_set,
        "n_seeds": len(valid_seed_means),
        "all_seeds_complete": all_seeds_complete,
        "per_seed_coverage": per_seed_coverage,
        "per_seed_means": per_seed_means,
        "cross_seed_mean": float(np.mean(valid_seed_means)) if valid_seed_means else None,
        "cross_seed_std": float(np.std(valid_seed_means)) if valid_seed_means else None,
        "cross_seed_var": float(np.var(valid_seed_means)) if valid_seed_means else None,
        "complete_seeds_cross_mean": float(np.mean(complete_seed_means)) if complete_seed_means else None,
    }

    # 2. Seed-0 (primary_seed) paired inference vs baselines (NO silent fallback to untagged scalar!)
    seed0_str = str(primary_seed)
    seed0_trw: List[Optional[float]] = []
    seed0_valid_count = 0
    for r in records:
        by_s = r.get("trw_raw_by_seed") or {}
        if seed0_str in by_s and by_s[seed0_str] is not None:
            seed0_trw.append(by_s[seed0_str])
            seed0_valid_count += 1
        elif allow_legacy_scalar_fallback and r.get("trw_raw_seed") == primary_seed and r.get("trw_raw") is not None:
            seed0_trw.append(r["trw_raw"])
            seed0_valid_count += 1
        else:
            seed0_trw.append(None)

    seed0_tests: Dict[str, Any] = {}
    raw_p_s0: Dict[str, Optional[float]] = {}
    for b in baselines:
        rep = paired_wilcoxon_report(seed0_trw, [r.get(b) for r in records])
        seed0_tests[f"seed{primary_seed}_trw_raw_vs_{b}"] = rep
        raw_p_s0[f"seed{primary_seed}_trw_raw_vs_{b}"] = rep["p_value"]
    holm_s0 = holm_bonferroni_adjust(raw_p_s0)
    fam_sz_s0 = sum(1 for v in raw_p_s0.values() if v is not None)
    for k, adj in holm_s0.items():
        seed0_tests[k]["p_holm"] = adj
        seed0_tests[k]["holm_family"] = f"seed{primary_seed}_vs_baselines"
        seed0_tests[k]["holm_family_size"] = fam_sz_s0

    # 3. Graph-level seed-averaged TRW paired inference (explicit missing-seed policy!)
    graph_avg_trw: List[Optional[float]] = []
    n_complete_graphs = 0
    n_incomplete_excluded = 0
    for r in records:
        by_s = r.get("trw_raw_by_seed") or {}
        if graph_avg_missing_policy == "require_complete" and required_seed_set:
            if all(sd in by_s and by_s[sd] is not None and math.isfinite(float(by_s[sd])) for sd in required_seed_set):
                vals = [float(by_s[sd]) for sd in required_seed_set]
                graph_avg_trw.append(float(np.mean(vals)))
                n_complete_graphs += 1
            else:
                graph_avg_trw.append(None)
                n_incomplete_excluded += 1
        else:
            vals = [float(v) for v in by_s.values() if v is not None and math.isfinite(float(v))]
            if vals:
                graph_avg_trw.append(float(np.mean(vals)))
                if required_seed_set and all(sd in by_s and by_s[sd] is not None for sd in required_seed_set):
                    n_complete_graphs += 1
            else:
                graph_avg_trw.append(None)
                n_incomplete_excluded += 1

    gavg_tests: Dict[str, Any] = {}
    raw_p_ga: Dict[str, Optional[float]] = {}
    for b in baselines:
        rep = paired_wilcoxon_report(graph_avg_trw, [r.get(b) for r in records])
        gavg_tests[f"graph_seed_mean_trw_vs_{b}"] = rep
        raw_p_ga[f"graph_seed_mean_trw_vs_{b}"] = rep["p_value"]
    holm_ga = holm_bonferroni_adjust(raw_p_ga)
    fam_sz_ga = sum(1 for v in raw_p_ga.values() if v is not None)
    for k, adj in holm_ga.items():
        gavg_tests[k]["p_holm"] = adj
        gavg_tests[k]["holm_family"] = "graph_seed_mean_vs_baselines"
        gavg_tests[k]["holm_family_size"] = fam_sz_ga

    base_summary = summarize_per_instance_records(records, methods=["trw_raw", "trw_opt", *baselines], primary_method="trw_raw")
    return {
        "n_instances": n_total,
        "stats_impl_version": STATS_IMPL_VERSION,
        "multiseed_descriptive": multiseed_desc,
        "seed0_paired_inference": {
            "seed": primary_seed,
            "n_valid_seed_records": seed0_valid_count,
            "n_missing_seed_records": n_total - seed0_valid_count,
            "tests": seed0_tests,
        },
        "graph_averaged_paired_inference": {
            "seeds": required_seed_set,
            "missing_policy": graph_avg_missing_policy,
            "n_complete_graphs": n_complete_graphs,
            "n_incomplete_excluded": n_incomplete_excluded,
            "tests": gavg_tests,
        },
        "metrics": base_summary["metrics"],
    }


def _sha256_bytes(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_code_hashes(extra_files: Sequence[str] = ()) -> Dict[str, str]:
    """Compute SHA-256 hashes of all Python source files in trw_ncbp/ plus optional notebook/script paths."""
    pkg_dir = Path(__file__).resolve().parent
    hashes: Dict[str, str] = {}
    for py_fp in sorted(pkg_dir.glob("*.py")):
        hashes[f"trw_ncbp/{py_fp.name}"] = _sha256_bytes(str(py_fp))
    man_fp = pkg_dir / "manifests" / "canonical_public_manifest.json"
    if man_fp.exists():
        hashes["trw_ncbp/manifests/canonical_public_manifest.json"] = _sha256_bytes(str(man_fp))
    for extra in extra_files:
        if extra and os.path.exists(extra):
            hashes[os.path.basename(extra)] = _sha256_bytes(extra)
    return hashes


def bundle_source_snapshot(dest_tar_gz: str, extra_files: Sequence[str] = ()) -> str:
    """ISSUE-035: Create a recoverable source snapshot tarball of trw_ncbp/ and extra scripts/notebooks."""
    pkg_dir = Path(__file__).resolve().parent
    with tarfile.open(dest_tar_gz, "w:gz") as tf:
        for py_fp in sorted(pkg_dir.glob("*.py")):
            tf.add(str(py_fp), arcname=f"trw_ncbp/{py_fp.name}")
        man_fp = pkg_dir / "manifests" / "canonical_public_manifest.json"
        if man_fp.exists():
            tf.add(str(man_fp), arcname="trw_ncbp/manifests/canonical_public_manifest.json")
        for extra in extra_files:
            if extra and os.path.exists(extra):
                tf.add(extra, arcname=os.path.basename(extra))
    return dest_tar_gz


def collect_environment_metadata(
    kamis_bin: Optional[str] = None,
    extra_source_files: Sequence[str] = (),
) -> Dict[str, Any]:
    """Collect full reproducible software, hardware, determinism, KaMIS, and source-code provenance (ISSUE-020)."""
    meta: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stats_impl_version": STATS_IMPL_VERSION,
        "code_sha256": collect_code_hashes(extra_files=extra_source_files),
    }
    for pkg in ("numpy", "scipy", "networkx", "matplotlib", "torch", "nbformat"):
        try:
            mod = __import__(pkg)
            meta[f"{pkg}_version"] = getattr(mod, "__version__", "unknown")
        except Exception:
            meta[f"{pkg}_version"] = None
    try:
        import torch

        meta["cuda_available"] = bool(torch.cuda.is_available())
        meta["cuda_device_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        meta["torch_num_threads"] = int(torch.get_num_threads())
        meta["torch_deterministic_algorithms"] = bool(torch.are_deterministic_algorithms_enabled())
        meta["cudnn_deterministic"] = bool(torch.backends.cudnn.deterministic)
        meta["cudnn_benchmark"] = bool(torch.backends.cudnn.benchmark)
    except Exception:
        pass

    if kamis_bin and os.path.exists(kamis_bin):
        meta["kamis_bin_sha256"] = _sha256_bytes(kamis_bin)
        repo_dir = Path(kamis_bin).resolve().parents[1]
        try:
            rev = subprocess.run(
                ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5, check=False,
            )
            meta["kamis_git_commit"] = rev.stdout.strip() if rev.returncode == 0 else None
        except Exception:
            meta["kamis_git_commit"] = None
    else:
        meta["kamis_bin_sha256"] = None
        meta["kamis_git_commit"] = None

    return meta


def _load_strict_json_file(path: str) -> Any:
    def _reject_const(c: str):
        raise ValueError(f"Non-standard JSON constant not allowed: {c}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f, parse_constant=_reject_const)


def _is_valid_sha256(val: Any) -> bool:
    return (
        isinstance(val, str)
        and len(val) == 64
        and all(c in "0123456789abcdefABCDEF" for c in val)
    )


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and (not isinstance(val, bool)) and math.isfinite(float(val))


def verify_source_snapshot_members(
    snapshot_tar_gz: str,
    expected_code_sha256: Dict[str, str],
) -> Dict[str, str]:
    """
    ISSUE-045: Cross-verify every member inside `source_snapshot.tar.gz` against
    `manifest["environment"]["code_sha256"]` (exact member set and byte-level SHA-256 parity).
    """
    if not isinstance(expected_code_sha256, dict) or len(expected_code_sha256) == 0:
        raise RuntimeError("Cannot verify source snapshot against empty expected_code_sha256.")
    actual: Dict[str, str] = {}
    with tarfile.open(snapshot_tar_gz, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            norm_name = member.name.replace("\\", "/").lstrip("./")
            if norm_name in actual:
                raise RuntimeError(f"Duplicate member {norm_name!r} inside source_snapshot.tar.gz")
            fobj = tf.extractfile(member)
            if fobj is None:
                raise RuntimeError(f"Unreadable member {norm_name!r} inside source_snapshot.tar.gz")
            h = hashlib.sha256()
            for chunk in iter(lambda: fobj.read(65536), b""):
                h.update(chunk)
            actual[norm_name] = h.hexdigest()

    exp_norm = {str(k).replace("\\", "/").lstrip("./"): str(v).lower() for k, v in expected_code_sha256.items()}
    missing = sorted(set(exp_norm.keys()) - set(actual.keys()))
    extra = sorted(set(actual.keys()) - set(exp_norm.keys()))
    if missing or extra:
        raise RuntimeError(
            f"source_snapshot.tar.gz member mismatch vs environment.code_sha256: "
            f"missing={missing}, unexpected={extra}"
        )
    for k, exp_sha in exp_norm.items():
        if not _is_valid_sha256(exp_sha):
            raise RuntimeError(f"Invalid SHA-256 format in environment.code_sha256[{k!r}]: {exp_sha!r}")
        if actual[k].lower() != exp_sha:
            raise RuntimeError(
                f"source_snapshot.tar.gz hash mismatch for {k!r}: expected {exp_sha}, got {actual[k]}"
            )
    return actual


def _load_canonical_public_expected_hashes() -> Tuple[Dict[str, str], Dict[str, str]]:
    """Load canonical expected SHA-256 maps for DIMACS (10) and SATLIB CBS (50)."""
    man_fp = Path(__file__).resolve().parent / "manifests" / "canonical_public_manifest.json"
    data = _load_strict_json_file(str(man_fp))
    dimacs_map = {
        str(e["instance_id"]): str(e["expected_sha256"]).lower()
        for e in data.get("dimacs_canonical_10", [])
    }
    satlib_map = {
        str(e["instance_id"]): str(e["expected_sha256"]).lower()
        for e in data.get("satlib_cbs_50", {}).get("instances", [])
    }
    return dimacs_map, satlib_map


EXPECTED_FULL_SYNTHETIC_FAMILIES: Tuple[str, ...] = (
    "ER-200",
    "5-Reg-200",
    "RGG-200",
    "RB-Inspired-200",
    "RB-Inspired-500",
    "ER-1000",
)

REQUIRED_DERIVED_SOURCE_INPUTS: Tuple[str, ...] = (
    "per_instance_synthetic.json",
    "per_instance_satlib.json",
    "per_instance_dimacs.json",
)


def validate_run_semantics(
    run_dir: str,
    run_mode: str,
    artifacts: Dict[str, str],
    config: Dict[str, Any],
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """
    ISSUE-030 & ISSUE-040: Strict structured semantic & cross-artifact consistency validation.
    Rejects empty `{}` / `[]`, placeholder `null` metrics, missing/empty seeds, invalid or missing
    SHA-256 hashes (preventing `None == None` bypass), wrong public benchmark membership,
    summary-vs-per-instance mean drift, and incomplete derived provenance metadata.
    """
    if run_mode == "custom":
        return

    meta = metadata if isinstance(metadata, dict) else {}

    def _read(name: str) -> Any:
        return _load_strict_json_file(os.path.join(run_dir, name))

    if run_mode == "smoke":
        per_i = _read("per_instance.json")
        summ = _read("summary.json")
        spec = _read("spectral_summary.json")
        if not isinstance(per_i, list) or len(per_i) == 0:
            raise ValueError("smoke run: per_instance.json must be a non-empty list")
        if not isinstance(summ, dict) or summ.get("n_instances") != len(per_i):
            raise ValueError("smoke run: summary.json n_instances mismatch")
        if not isinstance(spec, dict) or int(spec.get("overall", {}).get("total_instances", 0)) <= 0:
            raise ValueError("smoke run: spectral_summary.json missing overall.total_instances > 0")
        return

    if run_mode == "derived_stats":
        if not isinstance(meta.get("source_run_id"), str) or not meta["source_run_id"].strip():
            raise ValueError("derived_stats: metadata.source_run_id must be a non-empty string")
        if not _is_valid_sha256(meta.get("source_manifest_sha256")):
            raise ValueError("derived_stats: metadata.source_manifest_sha256 must be a valid 64-hex SHA-256")
        src_inputs = meta.get("source_input_artifacts_sha256")
        if not isinstance(src_inputs, dict):
            raise ValueError("derived_stats: metadata.source_input_artifacts_sha256 must be a dict")
        for req_in in REQUIRED_DERIVED_SOURCE_INPUTS:
            if req_in not in src_inputs or not _is_valid_sha256(src_inputs[req_in]):
                raise ValueError(f"derived_stats: metadata.source_input_artifacts_sha256 missing valid SHA-256 for {req_in!r}")
        for fn in ("summary_satlib.json", "summary_dimacs.json"):
            s = _read(fn)
            if not isinstance(s, dict) or int(s.get("n_instances", 0)) <= 0:
                raise ValueError(f"derived_stats: {fn} must contain n_instances > 0")
            if not isinstance(s.get("metrics"), dict) or len(s["metrics"]) == 0:
                raise ValueError(f"derived_stats: {fn} missing non-empty metrics")
            pt = s.get("paired_tests")
            pt_pct = s.get("paired_tests_pct_opt")
            if not isinstance(pt, dict) or not isinstance(pt_pct, dict):
                raise ValueError(f"derived_stats: {fn} must contain paired_tests and paired_tests_pct_opt dicts")
            if any("_pct_opt" in k for k in pt):
                raise ValueError(f"derived_stats: {fn} contains cross-unit paired test key in paired_tests")
        for fn in ("spectral_audit_summary.json", "spectral_dimacs.json", "spectral_satlib.json"):
            sp = _read(fn)
            if not isinstance(sp, dict) or int(sp.get("overall", {}).get("total_instances", 0)) <= 0:
                raise ValueError(f"derived_stats: {fn} missing overall.total_instances > 0")
        return

    # Synthetic & full_benchmark checks
    if run_mode in ("synthetic", "full_benchmark"):
        raw_seeds = config.get("seeds")
        if (
            not isinstance(raw_seeds, list)
            or len(raw_seeds) == 0
            or any((not isinstance(s, int)) or isinstance(s, bool) for s in raw_seeds)
        ):
            raise ValueError(f"{run_mode}: config.seeds must be a non-empty list of integers")
        seeds_cfg = [str(int(s)) for s in raw_seeds]
        if len(set(seeds_cfg)) != len(seeds_cfg):
            raise ValueError(f"{run_mode}: config.seeds contains duplicate entries")

        per_syn = _read("per_instance_synthetic.json")
        summ_syn = _read("summary_synthetic.json")
        spec_syn = _read("spectral_audit_summary.json")
        tlogs = _read("train_logs.json")

        if not isinstance(per_syn, list) or len(per_syn) == 0:
            raise ValueError(f"{run_mode}: per_instance_synthetic.json must be a non-empty list")
        if not isinstance(summ_syn, dict) or len(summ_syn) == 0:
            raise ValueError(f"{run_mode}: summary_synthetic.json must be a non-empty dict")
        if not isinstance(spec_syn, dict) or int(spec_syn.get("overall", {}).get("total_instances", 0)) != len(per_syn):
            raise ValueError(f"{run_mode}: spectral_audit_summary.json total_instances != len(per_instance_synthetic)")
        if not isinstance(tlogs, dict) or len(tlogs) == 0:
            raise ValueError(f"{run_mode}: train_logs.json must be a non-empty dict")

        # Validate per-seed training logs exist with finite final_loss
        for sd in seeds_cfg:
            matched_keys = [
                k for k, v in tlogs.items()
                if isinstance(v, dict) and (k == sd or k.endswith(f"seed{sd}") or str(v.get("seed")) == sd)
            ]
            if not matched_keys:
                raise ValueError(f"{run_mode}: train_logs.json missing entry for declared seed {sd!r}")
            if not any(_is_finite_number(tlogs[k].get("final_loss")) for k in matched_keys):
                raise ValueError(f"{run_mode}: train_logs.json entry for seed {sd!r} missing finite final_loss")

        seen_ids = set()
        fam_rows: Dict[str, List[Dict[str, Any]]] = {}
        for idx, rec in enumerate(per_syn):
            if not isinstance(rec, dict):
                raise ValueError(f"{run_mode}: per_instance_synthetic[{idx}] is not a dict")
            key = (rec.get("family"), rec.get("instance_id"))
            if not isinstance(key[0], str) or not key[0].strip() or not isinstance(key[1], str) or not key[1].strip() or key in seen_ids:
                raise ValueError(f"{run_mode}: invalid or duplicate synthetic record key {key}")
            seen_ids.add(key)
            fam_rows.setdefault(key[0], []).append(rec)

            if not isinstance(rec.get("N"), int) or isinstance(rec.get("N"), bool) or rec["N"] <= 0:
                raise ValueError(f"{run_mode}: synthetic record {key} missing positive int N")
            if not isinstance(rec.get("M"), int) or isinstance(rec.get("M"), bool) or rec["M"] < 0:
                raise ValueError(f"{run_mode}: synthetic record {key} missing non-negative int M")
            if not isinstance(rec.get("graph_hash"), str) or not rec["graph_hash"].strip():
                raise ValueError(f"{run_mode}: synthetic record {key} missing non-empty graph_hash")

            for req_f in ("trw_raw", "bp_raw", "ms_k", "ms_time"):
                if req_f not in rec or (not _is_finite_number(rec[req_f])) or float(rec[req_f]) < 0.0:
                    raise ValueError(f"{run_mode}: synthetic record {key} field {req_f!r} must be a finite non-negative number")

            by_s = rec.get("trw_raw_by_seed")
            if not isinstance(by_s, dict):
                raise ValueError(f"{run_mode}: synthetic record {key} missing trw_raw_by_seed dict")
            for sd in seeds_cfg:
                if sd not in by_s or (not _is_finite_number(by_s[sd])) or float(by_s[sd]) < 0.0:
                    raise ValueError(f"{run_mode}: synthetic record {key} missing valid numeric value for declared seed {sd!r}")

            for ak in ("bp_audit", "trw_audit"):
                au = rec.get(ak)
                if not isinstance(au, dict) or not isinstance(au.get("status"), str) or not au["status"].strip():
                    raise ValueError(f"{run_mode}: synthetic record {key} missing structured {ak} with status")

        for fam, rows_f in fam_rows.items():
            if fam not in summ_syn or not isinstance(summ_syn[fam], dict):
                raise ValueError(f"{run_mode}: summary_synthetic.json missing family {fam!r}")
            if summ_syn[fam].get("n_instances") != len(rows_f):
                raise ValueError(f"{run_mode}: summary_synthetic[{fam}].n_instances != {len(rows_f)}")
            s_metrics = summ_syn[fam].get("metrics")
            if not isinstance(s_metrics, dict) or not isinstance(s_metrics.get("trw_raw"), dict):
                raise ValueError(f"{run_mode}: summary_synthetic[{fam}] missing metrics.trw_raw")
            obs_mean = float(np.mean([float(r["trw_raw"]) for r in rows_f]))
            rep_mean = s_metrics["trw_raw"].get("mean")
            if (not _is_finite_number(rep_mean)) or abs(float(rep_mean) - obs_mean) > 1e-6:
                raise ValueError(
                    f"{run_mode}: summary_synthetic[{fam}].metrics.trw_raw.mean={rep_mean!r} != per-instance mean {obs_mean:.6f}"
                )

        if all(k in config for k in ("n_eval_200", "n_eval_500", "n_eval_1000")):
            exp_total = 4 * int(config["n_eval_200"]) + int(config["n_eval_500"]) + int(config["n_eval_1000"])
            if len(per_syn) != exp_total:
                raise ValueError(f"{run_mode}: len(per_instance_synthetic)={len(per_syn)} != config expected {exp_total}")

        for sd in seeds_cfg:
            ckpt_name = f"trw_ncbp_seed{sd}.pt"
            if ckpt_name not in artifacts:
                raise ValueError(f"{run_mode}: missing required checkpoint artifact {ckpt_name!r} for declared seed {sd}")

    if run_mode == "full_benchmark":
        missing_fams = [f for f in EXPECTED_FULL_SYNTHETIC_FAMILIES if f not in fam_rows]
        if missing_fams:
            raise ValueError(f"full_benchmark: missing required synthetic benchmark families {missing_fams}")

        vp = _read("val_pareto.json")
        if not isinstance(vp, dict):
            raise ValueError("full_benchmark: val_pareto.json must be a dict")
        val_man = vp.get("validation_instance_manifest")
        if not isinstance(val_man, list) or len(val_man) == 0:
            raise ValueError("full_benchmark: val_pareto.json missing non-empty validation_instance_manifest")
        for idx, vm in enumerate(val_man):
            if (
                not isinstance(vm, dict)
                or not isinstance(vm.get("family"), str)
                or not isinstance(vm.get("instance_id"), str)
                or not isinstance(vm.get("graph_hash"), str)
                or not vm["graph_hash"].strip()
            ):
                raise ValueError(f"full_benchmark: val_pareto.validation_instance_manifest[{idx}] invalid")

        grid_recs = vp.get("grid_records")
        if not isinstance(grid_recs, list) or len(grid_recs) == 0:
            raise ValueError("full_benchmark: val_pareto.json must contain non-empty grid_records list")
        for idx, gr in enumerate(grid_recs):
            if (
                not isinstance(gr, dict)
                or not isinstance(gr.get("variant"), str)
                or not isinstance(gr.get("family"), str)
                or not isinstance(gr.get("warm_start"), bool)
                or not isinstance(gr.get("L_warm"), int)
                or isinstance(gr.get("L_warm"), bool)
                or not _is_finite_number(gr.get("raw_mean"))
                or not _is_finite_number(gr.get("raw_ms_mean"))
            ):
                raise ValueError(f"full_benchmark: val_pareto.grid_records[{idx}] invalid or placeholder entry")

        vp_per = vp.get("per_instance_records")
        if not isinstance(vp_per, list) or len(vp_per) == 0:
            raise ValueError("full_benchmark: val_pareto.json missing non-empty per_instance_records")
        for idx, vr in enumerate(vp_per):
            if not isinstance(vr, dict) or not _is_finite_number(vr.get("raw_best")) or not _is_finite_number(vr.get("raw_ms")):
                raise ValueError(f"full_benchmark: val_pareto.per_instance_records[{idx}] invalid")

        sel_cfg = vp.get("selected_config")
        if (
            not isinstance(sel_cfg, dict)
            or not isinstance(sel_cfg.get("warm_start"), bool)
            or not isinstance(sel_cfg.get("L_warm"), int)
            or isinstance(sel_cfg.get("L_warm"), bool)
            or not _is_finite_number(sel_cfg.get("val_raw_mean"))
        ):
            raise ValueError("full_benchmark: val_pareto.json missing valid selected_config")

        dimacs_expected_sha, satlib_expected_sha = _load_canonical_public_expected_hashes()

        for suite_key, man_fn, per_fn, sum_fn, sp_fn, canonical_map in (
            ("SATLIB", "manifest_satlib.json", "per_instance_satlib.json", "summary_satlib.json", "spectral_satlib.json", satlib_expected_sha),
            ("DIMACS", "manifest_dimacs.json", "per_instance_dimacs.json", "summary_dimacs.json", "spectral_dimacs.json", dimacs_expected_sha),
        ):
            man_pub = _read(man_fn)
            per_pub = _read(per_fn)
            sum_pub = _read(sum_fn)
            sp_pub = _read(sp_fn)

            if not isinstance(man_pub, dict) or not isinstance(man_pub.get("instances"), list) or len(man_pub["instances"]) == 0:
                raise ValueError(f"full_benchmark: {man_fn} missing non-empty instances list")
            if not isinstance(per_pub, list) or len(per_pub) == 0:
                raise ValueError(f"full_benchmark: {per_fn} must be a non-empty list")
            if len(per_pub) != len(man_pub["instances"]):
                raise ValueError(f"full_benchmark: {suite_key} per_instance count {len(per_pub)} != manifest count {len(man_pub['instances'])}")
            if suite_key == "DIMACS" and len(per_pub) != len(canonical_map):
                raise ValueError(f"full_benchmark: DIMACS must cover all {len(canonical_map)} canonical instances (got {len(per_pub)})")
            if not isinstance(sum_pub, dict) or sum_pub.get("n_instances") != len(per_pub):
                raise ValueError(f"full_benchmark: {sum_fn} n_instances != {len(per_pub)}")
            if not isinstance(sum_pub.get("paired_tests"), dict) or not isinstance(sum_pub.get("paired_tests_pct_opt"), dict):
                raise ValueError(f"full_benchmark: {sum_fn} missing paired_tests / paired_tests_pct_opt")
            if any("_pct_opt" in k for k in sum_pub["paired_tests"]):
                raise ValueError(f"full_benchmark: {sum_fn} contains cross-unit key in paired_tests")

            man_by_id: Dict[str, str] = {}
            for x in man_pub["instances"]:
                if not isinstance(x, dict):
                    raise ValueError(f"full_benchmark: {man_fn} contains non-dict instance entry")
                iid = x.get("instance_id")
                fsha = x.get("file_sha256")
                if not isinstance(iid, str) or not iid.strip() or iid in man_by_id:
                    raise ValueError(f"full_benchmark: {man_fn} invalid or duplicate instance_id {iid!r}")
                if not _is_valid_sha256(fsha):
                    raise ValueError(f"full_benchmark: {man_fn} instance {iid!r} missing valid 64-hex file_sha256")
                if iid not in canonical_map:
                    raise ValueError(f"full_benchmark: {suite_key} instance {iid!r} is not in canonical_public_manifest.json")
                if fsha.lower() != canonical_map[iid]:
                    raise ValueError(
                        f"full_benchmark: {suite_key} instance {iid!r} file_sha256 {fsha} != canonical {canonical_map[iid]}"
                    )
                man_by_id[iid] = fsha.lower()

            seen_pub = set()
            audited_count = 0
            trw_vals_pub: List[float] = []
            for r in per_pub:
                if not isinstance(r, dict):
                    raise ValueError(f"full_benchmark: {per_fn} contains non-dict record")
                iid = r.get("instance_id")
                if not isinstance(iid, str) or not iid.strip() or iid in seen_pub or iid not in man_by_id:
                    raise ValueError(f"full_benchmark: {suite_key} invalid/duplicate/unlisted instance_id {iid!r}")
                seen_pub.add(iid)
                rsha = r.get("file_sha256")
                if (not _is_valid_sha256(rsha)) or rsha.lower() != man_by_id[iid]:
                    raise ValueError(f"full_benchmark: {suite_key} file_sha256 mismatch or invalid for {iid!r}")
                if not isinstance(r.get("known_opt"), int) or isinstance(r.get("known_opt"), bool) or r["known_opt"] <= 0:
                    raise ValueError(f"full_benchmark: {suite_key} {iid!r} missing positive int known_opt")
                for req_f in ("trw_raw", "bp_raw", "ms_k", "ms_time", "trw_raw_pct_opt"):
                    if (not _is_finite_number(r.get(req_f))) or float(r[req_f]) < 0.0:
                        raise ValueError(f"full_benchmark: {suite_key} {iid!r} field {req_f!r} must be finite non-negative")
                trw_vals_pub.append(float(r["trw_raw"]))
                ba = r.get("bp_audit")
                ta = r.get("trw_audit")
                if (isinstance(ba, dict) and ba.get("status") not in (None, "not_run")) or (
                    isinstance(ta, dict) and ta.get("status") not in (None, "not_run")
                ):
                    audited_count += 1

            pub_metrics = sum_pub.get("metrics")
            if not isinstance(pub_metrics, dict) or not isinstance(pub_metrics.get("trw_raw"), dict):
                raise ValueError(f"full_benchmark: {sum_fn} missing metrics.trw_raw")
            obs_pub_mean = float(np.mean(trw_vals_pub))
            rep_pub_mean = pub_metrics["trw_raw"].get("mean")
            if (not _is_finite_number(rep_pub_mean)) or abs(float(rep_pub_mean) - obs_pub_mean) > 1e-6:
                raise ValueError(
                    f"full_benchmark: {sum_fn} metrics.trw_raw.mean={rep_pub_mean!r} != per-instance mean {obs_pub_mean:.6f}"
                )

            if not isinstance(sp_pub, dict) or int(sp_pub.get("overall", {}).get("total_instances", 0)) != audited_count or audited_count <= 0:
                raise ValueError(
                    f"full_benchmark: {sp_fn} overall.total_instances={sp_pub.get('overall', {}).get('total_instances') if isinstance(sp_pub, dict) else None} "
                    f"!= audited per-instance count {audited_count}"
                )

        if "n_eval_satlib" in config:
            per_sat = _read("per_instance_satlib.json")
            if len(per_sat) != int(config["n_eval_satlib"]):
                raise ValueError(f"full_benchmark: SATLIB count {len(per_sat)} != config.n_eval_satlib {config['n_eval_satlib']}")


class RunPublisher:
    """
    Immutable, exclusive versioned run_id publisher (ISSUE-012, ISSUE-022, ISSUE-030, ISSUE-035).

    Safety invariants:
      - Creates `output_root/<run_id>` exclusively (`exist_ok=False`), refusing to reuse/overwrite an existing run_id.
      - Rejects NaN/Inf floats by default (`strict_finite=True`).
      - Enforces required artifacts AND semantic content consistency for `run_mode` before publishing.
      - Optionally bundles a recoverable `source_snapshot.tar.gz` of `trw_ncbp/` inside the run.
      - Once `publish_manifest()` succeeds, locks the publisher so any post-publish write/register raises RuntimeError.
    """

    def __init__(
        self,
        output_root: str,
        run_id: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        run_mode: str = "custom",
    ):
        if run_mode not in REQUIRED_ARTIFACTS_BY_MODE:
            raise ValueError(f"Unknown run_mode {run_mode!r}; expected one of {list(REQUIRED_ARTIFACTS_BY_MODE)}")
        self.run_mode = run_mode
        self.run_id = run_id or f"run_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}_{uuid.uuid4().hex[:8]}"
        os.makedirs(os.path.abspath(output_root), exist_ok=True)
        self.run_dir = os.path.join(os.path.abspath(output_root), self.run_id)
        os.makedirs(self.run_dir, exist_ok=False)
        check_all_finite(config or {}, path="config")
        self.config = dict(config or {})
        self.artifacts: Dict[str, str] = {}
        self.published = False

    def _ensure_mutable(self) -> None:
        if self.published or os.path.exists(os.path.join(self.run_dir, "manifest.json")):
            raise RuntimeError(f"Run {self.run_id!r} is already published and immutable.")

    def write_json_artifact(self, rel_name: str, obj: Any, strict_finite: bool = True) -> str:
        self._ensure_mutable()
        full_path = os.path.join(self.run_dir, rel_name)
        dump_strict_json(obj, full_path, indent=2, strict_finite=strict_finite)
        self.artifacts[rel_name] = _sha256_bytes(full_path)
        return full_path

    def register_existing_artifact(self, rel_name: str) -> str:
        self._ensure_mutable()
        full_path = os.path.join(self.run_dir, rel_name)
        if not os.path.exists(full_path):
            raise FileNotFoundError(f"Artifact does not exist: {full_path}")
        self.artifacts[rel_name] = _sha256_bytes(full_path)
        return full_path

    def publish_manifest(
        self,
        extra_metadata: Optional[Dict[str, Any]] = None,
        kamis_bin: Optional[str] = None,
        extra_source_files: Sequence[str] = (),
        save_source_snapshot: bool = False,
    ) -> str:
        self._ensure_mutable()
        if not self.artifacts:
            raise RuntimeError("Refusing to publish an empty manifest with zero registered artifacts.")

        required = REQUIRED_ARTIFACTS_BY_MODE[self.run_mode]
        missing_req = [r for r in required if r not in self.artifacts]
        if missing_req:
            raise RuntimeError(f"Cannot publish run_mode={self.run_mode!r}: missing required artifacts {missing_req}")

        meta_clean = extra_metadata or {}
        check_all_finite(meta_clean, path="extra_metadata")

        # Semantic & cross-artifact contract check BEFORE publishing!
        validate_run_semantics(self.run_dir, self.run_mode, self.artifacts, self.config, metadata=meta_clean)

        if save_source_snapshot:
            snap_path = os.path.join(self.run_dir, "source_snapshot.tar.gz")
            bundle_source_snapshot(snap_path, extra_files=extra_source_files)
            self.artifacts["source_snapshot.tar.gz"] = _sha256_bytes(snap_path)

        verified_hashes: Dict[str, str] = {}
        for rel_name, expected_hash in self.artifacts.items():
            full_path = os.path.join(self.run_dir, rel_name)
            actual_hash = _sha256_bytes(full_path)
            if actual_hash != expected_hash:
                raise RuntimeError(f"Artifact {rel_name} modified before publish!")
            verified_hashes[rel_name] = actual_hash

        manifest = {
            "schema_version": CURRENT_SCHEMA_VERSION,
            "run_id": self.run_id,
            "run_mode": self.run_mode,
            "status": "published",
            "environment": collect_environment_metadata(kamis_bin=kamis_bin, extra_source_files=extra_source_files),
            "config": self.config,
            "artifacts_sha256": verified_hashes,
            "metadata": meta_clean,
        }
        manifest_path = os.path.join(self.run_dir, "manifest.json")
        dump_strict_json(manifest, manifest_path, indent=2, strict_finite=True)
        self.published = True
        return manifest_path


def _infer_legacy_v20_run_mode(arts: Dict[str, str]) -> str:
    """
    ISSUE-044: For historical schema_version=="2.0" manifests that predate the `run_mode` field,
    infer the legacy mode strictly from registered artifact sets without modifying the manifest on disk.
    """
    for candidate in ("full_benchmark", "synthetic", "smoke"):
        req = LEGACY_REQUIRED_ARTIFACTS_BY_MODE[candidate]
        if all(r in arts for r in req):
            return candidate
    raise RuntimeError(
        f"Legacy schema 2.0 manifest without run_mode does not match any known legacy artifact set: {sorted(arts.keys())}"
    )


def load_legacy_verified_run(
    run_dir: str,
    expected_run_mode: Optional[str] = None,
    validate_json_artifacts: bool = True,
) -> Dict[str, Any]:
    """
    ISSUE-030 & ISSUE-044: Explicit compatibility loader for historical schema_version 2.0 / 2.1 runs.
    Verifies manifest status, run_id, declared (or schema-2.0 inferred) run_mode equality,
    legacy required artifact keys, every artifact SHA-256, and strict RFC 8259 JSON parsing.
    """
    return load_verified_run(
        run_dir,
        expected_run_mode=expected_run_mode,
        validate_json_artifacts=validate_json_artifacts,
        allow_legacy=True,
    )


def load_verified_run(
    run_dir: str,
    expected_run_mode: Optional[str] = None,
    validate_json_artifacts: bool = True,
    allow_legacy: bool = False,
) -> Dict[str, Any]:
    """
    Strictly load and verify a published run directory (ISSUE-012, ISSUE-022, ISSUE-030, ISSUE-040, ISSUE-044, ISSUE-045):
      - Enforces known `schema_version` (`"3.0"`, or `"2.0"`/`"2.1"` ONLY when `allow_legacy=True`).
      - Enforces mandatory non-empty `run_id` matching directory basename.
      - Enforces `manifest["run_mode"] == expected_run_mode` whenever `expected_run_mode` is requested
        (schema `"2.0"` legacy runs without `run_mode` are inferred strictly when `allow_legacy=True`;
        schema `"3.0"` and `"2.1"` always require explicit `run_mode`).
      - Verifies SHA-256 of EVERY declared artifact and strict RFC 8259 JSON parsing of all `.json` artifacts.
      - Cross-verifies `source_snapshot.tar.gz` members against `environment.code_sha256` whenever present.
      - For schema 3.0 runs, enforces full structured semantic & cross-artifact consistency via `validate_run_semantics`.
    """
    manifest_path = os.path.join(run_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        raise RuntimeError(f"Incomplete or unpublished run directory (missing manifest.json): {run_dir}")

    manifest = _load_strict_json_file(manifest_path)
    if not isinstance(manifest, dict):
        raise RuntimeError(f"Manifest must be a JSON object: {manifest_path}")

    schema_ver = manifest.get("schema_version")
    if schema_ver == CURRENT_SCHEMA_VERSION:
        is_legacy = False
    elif allow_legacy and schema_ver in LEGACY_SCHEMA_VERSIONS:
        is_legacy = True
    else:
        raise RuntimeError(
            f"Unsupported or legacy schema_version {schema_ver!r} in {manifest_path} "
            f"(expected {CURRENT_SCHEMA_VERSION!r}; use load_legacy_verified_run for {LEGACY_SCHEMA_VERSIONS})"
        )

    if manifest.get("status") != "published":
        raise RuntimeError(f"Run {run_dir} status is not 'published': {manifest.get('status')!r}")

    run_id = manifest.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise RuntimeError(f"Manifest missing mandatory non-empty run_id: {manifest_path}")

    dir_name = os.path.basename(os.path.abspath(run_dir))
    if run_id != dir_name:
        raise RuntimeError(f"Manifest run_id {run_id!r} != directory name {dir_name!r}")

    arts = manifest.get("artifacts_sha256")
    if not isinstance(arts, dict) or len(arts) == 0:
        raise RuntimeError(f"Refusing manifest with empty artifacts_sha256: {manifest_path}")

    declared_mode = manifest.get("run_mode")
    req_table = LEGACY_REQUIRED_ARTIFACTS_BY_MODE if is_legacy else REQUIRED_ARTIFACTS_BY_MODE
    inferred_legacy_mode: Optional[str] = None
    if declared_mode is None and is_legacy and schema_ver == "2.0":
        declared_mode = _infer_legacy_v20_run_mode(arts)
        inferred_legacy_mode = declared_mode
    elif declared_mode not in req_table:
        raise RuntimeError(f"Unknown declared run_mode {declared_mode!r} in {manifest_path}")

    if expected_run_mode is not None and declared_mode != expected_run_mode:
        raise RuntimeError(
            f"Manifest declared run_mode={declared_mode!r} != expected_run_mode={expected_run_mode!r}"
        )

    missing_req = [r for r in req_table[declared_mode] if r not in arts]
    if missing_req:
        raise RuntimeError(f"Manifest missing required artifacts for mode={declared_mode!r}: {missing_req}")

    for rel_name, expected_sha in arts.items():
        fp = os.path.join(run_dir, rel_name)
        if not os.path.exists(fp):
            raise RuntimeError(f"Missing artifact declared in manifest: {rel_name}")
        actual_sha = _sha256_bytes(fp)
        if actual_sha != expected_sha:
            raise RuntimeError(f"Checksum mismatch for {rel_name}: expected {expected_sha}, got {actual_sha}")
        if validate_json_artifacts and rel_name.endswith(".json"):
            _load_strict_json_file(fp)

    # ISSUE-045: Cross-verify source_snapshot.tar.gz members against environment.code_sha256 on read!
    if "source_snapshot.tar.gz" in arts:
        env_code = (manifest.get("environment") or {}).get("code_sha256")
        if not isinstance(env_code, dict) or len(env_code) == 0:
            raise RuntimeError(f"Manifest declares source_snapshot.tar.gz without environment.code_sha256: {manifest_path}")
        verify_source_snapshot_members(os.path.join(run_dir, "source_snapshot.tar.gz"), env_code)

    if not is_legacy:
        validate_run_semantics(
            run_dir,
            declared_mode,
            arts,
            manifest.get("config") or {},
            metadata=manifest.get("metadata") or {},
        )

    if inferred_legacy_mode is not None:
        manifest = dict(manifest)
        manifest["_inferred_legacy_run_mode"] = inferred_legacy_mode

    return manifest


def verify_derived_stats_provenance(
    source_run_dir: str,
    derived_stats_dir: str,
    expected_source_mode: str = "full_benchmark",
) -> Tuple[Dict[str, Any], Dict[str, Any], str, str]:
    """
    ISSUE-039: Shared strict provenance verification pairing a source benchmark run with a
    `derived_stats` release. Verifies:
      1. `source_run_dir` is a hash-verified run of `expected_source_mode` (allows legacy v2.1).
      2. `derived_stats_dir` is a hash-verified schema 3.0 `derived_stats` run.
      3. `source_run_id` matches `src_man["run_id"]`.
      4. `source_manifest_sha256` matches the actual SHA-256 of `source_run_dir/manifest.json`.
      5. Every required input (`per_instance_synthetic.json`, `per_instance_satlib.json`,
         `per_instance_dimacs.json`) AND every input declared in `source_input_artifacts_sha256`
         exists in `src_man["artifacts_sha256"]` with an exact SHA-256 match.
    Returns `(src_man, der_man, src_manifest_sha, derived_manifest_sha)`.
    """
    src_path = os.path.abspath(source_run_dir)
    der_path = os.path.abspath(derived_stats_dir)

    src_man = load_verified_run(src_path, expected_run_mode=expected_source_mode, allow_legacy=True)
    der_man = load_verified_run(der_path, expected_run_mode="derived_stats")

    src_manifest_sha = _sha256_bytes(os.path.join(src_path, "manifest.json"))
    der_manifest_sha = _sha256_bytes(os.path.join(der_path, "manifest.json"))
    meta = der_man.get("metadata") or {}

    if meta.get("source_run_id") != src_man["run_id"]:
        raise ValueError(
            f"derived_stats source_run_id {meta.get('source_run_id')!r} != source run_id {src_man['run_id']!r}"
        )

    rec_man_sha = meta.get("source_manifest_sha256")
    if (not _is_valid_sha256(rec_man_sha)) or rec_man_sha.lower() != src_manifest_sha.lower():
        raise ValueError(
            f"derived_stats source_manifest_sha256 {rec_man_sha!r} != actual source manifest SHA-256 {src_manifest_sha!r}"
        )

    rec_inputs = meta.get("source_input_artifacts_sha256")
    if not isinstance(rec_inputs, dict) or len(rec_inputs) == 0:
        raise ValueError("derived_stats metadata missing non-empty source_input_artifacts_sha256")

    src_arts = src_man["artifacts_sha256"]
    for req_in in REQUIRED_DERIVED_SOURCE_INPUTS:
        if req_in not in src_arts:
            raise ValueError(f"Source run {src_man['run_id']!r} manifest does not declare required input {req_in!r}")
        if req_in not in rec_inputs:
            raise ValueError(f"derived_stats metadata missing required input hash for {req_in!r}")

    for inp_name, inp_sha in rec_inputs.items():
        if inp_name not in src_arts:
            raise ValueError(
                f"derived_stats references undeclared input artifact {inp_name!r} absent from source manifest {src_man['run_id']!r}"
            )
        if (not _is_valid_sha256(inp_sha)) or inp_sha.lower() != src_arts[inp_name].lower():
            raise ValueError(
                f"derived_stats input hash mismatch for {inp_name!r}: derived={inp_sha!r} vs source={src_arts[inp_name]!r}"
            )

    return src_man, der_man, src_manifest_sha, der_manifest_sha


def derive_statistics_release(
    source_run_dir: str,
    output_root: str,
    run_id: Optional[str] = None,
    extra_source_files: Sequence[str] = (),
    fp_tol_max: float = 1e-6,
    eig_tol_max: float = 1e-3,
) -> str:
    """
    ISSUE-028, ISSUE-031, ISSUE-037, ISSUE-039 & ISSUE-041: Produce an immutable derived statistics
    release from a hash-verified `full_benchmark` source run WITHOUT mutating the source run.
    Recomputes:
      - `summary_satlib.json` & `summary_dimacs.json`: same-unit paired Wilcoxon (tie-preserving ranks, SciPy auto) + Holm(5)
      - `spectral_audit_summary.json`, `spectral_dimacs.json`, `spectral_satlib.json`:
        strict-evidence (fp_tol_max=1e-6, eig_tol_max=1e-3, status-before-interior classification,
        per-method outside_interior counts, paired-common vs marginal means, eig_method breakdown)
    Verifies every input belongs to `src_man["artifacts_sha256"]` and runs `verify_derived_stats_provenance`
    after publishing.
    """
    src_path = os.path.abspath(source_run_dir)
    src_man = load_verified_run(src_path, expected_run_mode="full_benchmark", allow_legacy=True)
    src_arts = src_man["artifacts_sha256"]
    for req_in in REQUIRED_DERIVED_SOURCE_INPUTS:
        if req_in not in src_arts:
            raise ValueError(f"Source run {src_man['run_id']!r} manifest missing required input artifact {req_in!r}")
    src_manifest_sha = _sha256_bytes(os.path.join(src_path, "manifest.json"))

    per_syn = _load_strict_json_file(os.path.join(src_path, "per_instance_synthetic.json"))
    per_sat = _load_strict_json_file(os.path.join(src_path, "per_instance_satlib.json"))
    per_dim = _load_strict_json_file(os.path.join(src_path, "per_instance_dimacs.json"))

    sum_sat = summarize_public_suite_records(per_sat)
    sum_dim = summarize_public_suite_records(per_dim)

    def _to_spec_pairs(rows: Sequence[Dict[str, Any]], default_fam: str) -> List[Dict[str, Any]]:
        out = []
        for r in rows:
            ba = r.get("bp_audit")
            ta = r.get("trw_audit")
            if ba is None and ta is None:
                continue
            if (isinstance(ba, dict) and ba.get("status") == "not_run") and (
                isinstance(ta, dict) and ta.get("status") == "not_run"
            ):
                continue
            out.append({
                "instance_id": r.get("instance_id"),
                "family": r.get("family", r.get("suite", default_fam)),
                "bp_audit": ba,
                "trw_audit": ta,
            })
        return out

    spec_syn = summarize_spectral_audits(
        _to_spec_pairs(per_syn, "SYNTHETIC"),
        strict_evidence=True,
        fp_tol_max=fp_tol_max,
        eig_tol_max=eig_tol_max,
    )
    spec_dim = summarize_spectral_audits(
        _to_spec_pairs(per_dim, "DIMACS"),
        strict_evidence=True,
        fp_tol_max=fp_tol_max,
        eig_tol_max=eig_tol_max,
    )
    spec_sat = summarize_spectral_audits(
        _to_spec_pairs(per_sat, "SATLIB"),
        strict_evidence=True,
        fp_tol_max=fp_tol_max,
        eig_tol_max=eig_tol_max,
    )

    derived_id = run_id or f"derived_stats_{src_man['run_id']}"
    pub = RunPublisher(
        output_root=output_root,
        run_id=derived_id,
        config={
            "source_run_id": src_man["run_id"],
            "source_schema_version": src_man.get("schema_version"),
            "stats_impl_version": STATS_IMPL_VERSION,
            "spectral_fp_tol_max": float(fp_tol_max),
            "spectral_eig_tol_max": float(eig_tol_max),
        },
        run_mode="derived_stats",
    )
    pub.write_json_artifact("summary_satlib.json", sum_sat)
    pub.write_json_artifact("summary_dimacs.json", sum_dim)
    pub.write_json_artifact("spectral_audit_summary.json", spec_syn)
    pub.write_json_artifact("spectral_dimacs.json", spec_dim)
    pub.write_json_artifact("spectral_satlib.json", spec_sat)

    pub.publish_manifest(
        extra_metadata={
            "derivation_type": "public_stats_and_strict_spectral_reaggregation",
            "source_run_id": src_man["run_id"],
            "source_manifest_sha256": src_manifest_sha,
            "source_input_artifacts_sha256": {
                k: src_arts[k]
                for k in ("per_instance_synthetic.json", "per_instance_satlib.json", "per_instance_dimacs.json", "manifest_satlib.json", "manifest_dimacs.json")
                if k in src_arts
            },
            "stats_impl_version": STATS_IMPL_VERSION,
            "spectral_protocol": {
                "strict_evidence": True,
                "fp_tol_max": float(fp_tol_max),
                "eig_tol_max": float(eig_tol_max),
            },
            "holm_families": {
                "public_raw": "public_raw_vs_baselines (m<=5)",
                "public_pct_opt": "public_pct_opt_vs_baselines (m<=5, exact rational tie-preserving)",
            },
        },
        extra_source_files=extra_source_files,
        save_source_snapshot=True,
    )
    verify_derived_stats_provenance(src_path, pub.run_dir, expected_source_mode="full_benchmark")
    return pub.run_dir
