"""Explore graph structure and paired seed-42 quality on the archived synthetic test set."""

import argparse
import json
from pathlib import Path
from statistics import mean

import networkx as nx
from scipy.stats import spearmanr

from run_cor_benchmark import RESULTS, ROOT, RUN, SOURCE_RUN, load_instances, sha256


def rank_correlation(x: list[float], y: list[float]) -> float | None:
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(spearmanr(x, y).statistic)


def analyze() -> dict:
    source = RUN / "per_instance_synthetic.json"
    archived = {row["instance_id"]: row for row in json.loads(source.read_text(encoding="utf-8"))}
    families = list(dict.fromkeys(row["family"] for row in archived.values()))
    instances = load_instances(families, ROOT / ".cache", None)
    groups: dict[str, list[dict]] = {}
    for instance in instances:
        row = archived[instance.instance_id]
        groups.setdefault(instance.family, []).append({
            "instance_id": instance.instance_id, "graph_hash": instance.graph_hash,
            "transitivity": nx.transitivity(instance.graph), "density": nx.density(instance.graph),
            "trw_minus_bp_nodes": row["trw_raw"] - row["bp_raw"],
            "bp_minus_trw_update_energy": row["bp_update_energy"] - row["trw_update_energy"],
        })
    summaries = {}
    for family, rows in groups.items():
        transitivity = [row["transitivity"] for row in rows]
        quality = [row["trw_minus_bp_nodes"] for row in rows]
        energy = [row["bp_minus_trw_update_energy"] for row in rows]
        summaries[family] = {
            "n": len(rows), "mean_transitivity": mean(transitivity), "mean_quality_gain_nodes": mean(quality),
            "wins": sum(gain > 0 for gain in quality), "ties": sum(gain == 0 for gain in quality),
            "losses": sum(gain < 0 for gain in quality),
            "spearman_transitivity_vs_quality_gain": rank_correlation(transitivity, quality),
            "spearman_transitivity_vs_energy_reduction": rank_correlation(transitivity, energy),
        }
    return {
        "source_run": SOURCE_RUN, "source_sha256": sha256(source), "analysis_sha256": sha256(Path(__file__)),
        "protocol": "Exploratory within-family association on archived seed-42 pairs. Transitivity is three times triangles divided by connected triples. No significance tests, pooling across families, or causal attribution.",
        "summary": summaries, "per_instance": [row | {"family": name} for name, rows in groups.items() for row in rows],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(RESULTS.resolve()):
        parser.error("write outside the historical results directory")
    report = analyze()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Verified {len(report['per_instance'])} graph fingerprints across {len(report['summary'])} families.")


if __name__ == "__main__":
    main()
