"""Verify a C&OR run and derive fixed-profile and jointly completed comparisons."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median

from run_cor_benchmark import ROOT, RUN, load_instances, sha256, verify_run_checkpoint_provenance
from trw_ncbp.solvers import verify_independent_set


def archived_a100_agreement(rows: list[dict], manifest: dict) -> list[dict]:
    """Compare like-for-like first-repeat raw K=32 observations with Tables 4 and 6."""
    if manifest["model_seed"] != 42 or 32 not in manifest["efforts"]:
        return []
    names = {"SATLIB": "satlib", "DIMACS": "dimacs"}
    by_family = defaultdict(list)
    for row in rows:
        if row["method"] in ("trw", "pure_bp") and row["effort"] == 32 and row["repeat"] == 0:
            if row["rng_seed"] != 42:
                raise ValueError("The K=32 comparability check requires the archived decoding seed")
            by_family[(row["family"], row["method"])].append(row)
    sources = {}
    comparisons = []
    for (family, method), group in sorted(by_family.items()):
        suite = names.get(family, "synthetic")
        if suite not in sources:
            records = json.loads((RUN / f"per_instance_{suite}.json").read_text(encoding="utf-8"))
            sources[suite] = {record["instance_id"]: record for record in records}
        field = "trw_raw" if method == "trw" else "bp_raw"
        archived = [sources[suite][row["instance_id"]][field] for row in group]
        observed = [row["size"] for row in group]
        differences = [new - old for new, old in zip(observed, archived)]
        comparisons.append({
            "family": family, "method": method, "instances": len(group),
            "exact_size_matches": sum(delta == 0 for delta in differences),
            "archived_mean": mean(archived), "observed_mean": mean(observed),
            "max_abs_size_difference": max(map(abs, differences)),
        })
    return comparisons


def summarize(run: Path, data_cache: Path) -> dict:
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    verify_run_checkpoint_provenance(manifest)
    for name in ("observations.json", "budget_summary.json"):
        if sha256(run / name) != manifest["artifacts_sha256"][name]:
            raise ValueError(f"Artifact hash mismatch: {name}")
    rows = json.loads((run / "observations.json").read_text(encoding="utf-8"))
    instances = {i.instance_id: i for i in load_instances(manifest["families"], data_cache, manifest["limit_per_family"])}
    adjacency = {name: [set(i.graph[u]) for u in range(len(i.graph))] for name, i in instances.items()}
    profiles = {(method, effort) for method in manifest["methods"] if method != "pcqo_torch" for effort in manifest["efforts"]}
    profiles.update(("pcqo_torch", effort) for effort in manifest["pcqo_batches"])
    expected = {(iid, r, method, effort) for iid in instances for r in range(manifest["repeats"]) for method, effort in profiles}
    points = defaultdict(list)
    pairs = defaultdict(dict)
    for row in rows:
        iid, method, effort, repeat = row["instance_id"], row["method"], row["effort"], row["repeat"]
        key = (iid, repeat, method, effort)
        if key not in expected:
            raise ValueError(f"Duplicate or unexpected observation: {key}")
        expected.remove(key)
        instance = instances[iid]
        if row["model_seed"] != manifest["model_seed"]:
            raise ValueError(f"Incorrect model seed: {key}")
        if (row["graph_hash"], row["family"], row["known_opt"]) != (instance.graph_hash, instance.family, instance.known_opt):
            raise ValueError(f"Incorrect instance identity: {iid}")
        size = None if row["vertices"] is None else verify_independent_set(row["vertices"], adjacency[iid])
        if size != row["size"] or (size is None and method != "pcqo_torch"):
            raise ValueError(f"Incorrect candidate size: {key}")
        points[(instance.family, method, effort)].append(row)
        pairs[(instance.family, iid, repeat)][(method, effort)] = row
    if expected:
        raise ValueError(f"Missing {len(expected)} observations")

    frontier = []
    for (family, method, effort), group in sorted(points.items()):
        completed = [row for row in group if row["size"] is not None]
        frontier.append({
            "family": family, "method": method, "effort": effort,
            "attempts": len(group), "feasible": len(completed),
            "median_elapsed_ms": median(row["elapsed_ms"] for row in group),
            "mean_size": mean(row["size"] for row in completed) if completed else None,
        })

    comparisons = []
    if manifest["pcqo_batches"]:
        trw_profile = ("trw", max(manifest["efforts"]))
        pcqo_profile = ("pcqo_torch", max(manifest["pcqo_batches"]))
        for family in manifest["families"]:
            family_pairs = [values for key, values in pairs.items() if key[0] == family]
            for budget in sorted(set(manifest["budgets_ms"])):
                diffs = []
                left_done = right_done = 0
                for profile_results in family_pairs:
                    left, right = profile_results[trw_profile], profile_results[pcqo_profile]
                    both = []
                    for row in (left, right):
                        both.append(row["size"] is not None and row["elapsed_ms"] <= budget)
                    left_done += both[0]
                    right_done += both[1]
                    if all(both):
                        diffs.append(left["size"] - right["size"])
                comparisons.append({
                    "family": family, "budget_ms": budget, "pairs": len(family_pairs), "trw_done": left_done,
                    "pcqo_done": right_done, "joint_done": len(diffs),
                    "mean_trw_minus_pcqo_nodes": mean(diffs) if diffs else None,
                    "wins": sum(delta > 0 for delta in diffs), "ties": sum(delta == 0 for delta in diffs),
                    "losses": sum(delta < 0 for delta in diffs),
                })
    return {"run_manifest_sha256": sha256(run / "manifest.json"), "observations": len(rows),
            "profiles": frontier, "highest_effort_joint_deadlines": comparisons,
            "archived_a100_raw_k32": archived_a100_agreement(rows, manifest)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--data-cache", type=Path, default=ROOT / ".cache/public_benchmarks")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to((ROOT / "03_results_and_checkpoints").resolve()):
        parser.error("write outside the historical results directory")
    report = summarize(args.run, args.data_cache)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Verified {report['observations']} candidates and incomplete attempts against the original graphs.")


if __name__ == "__main__":
    main()
