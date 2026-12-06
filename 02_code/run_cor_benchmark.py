"""Run paired, fixed-effort MIS comparisons without changing archived experiments."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
from statistics import mean, median
from time import perf_counter

import networkx as nx
import torch

from trw_ncbp.benchmarks import load_canonical_dimacs_suite, load_satlib_family_from_dir
from trw_ncbp.cor_baselines import PCQO_SATLIB, solve_pcqo_torch
from trw_ncbp.graphs import build_synthetic_suite, compute_graph_hash, derive_seed, graph_to_directed_edges
from trw_ncbp.model import load_trw_checkpoint
from trw_ncbp.solvers import multistart_greedy_2opt, solve_trw_replicas, verify_independent_set


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "03_results_and_checkpoints"
SOURCE_RUN = "run_20261205_032131_02b77e03"
RUN = RESULTS / "runs" / SOURCE_RUN
RELEASE_LOCK = ROOT / "02_code" / "approved_a100_release.json"
FAMILIES = ("ER-200", "5-Reg-200", "RGG-200", "RB-Inspired-200", "RB-Inspired-500", "ER-1000", "SATLIB", "DIMACS")


@dataclass(frozen=True)
class Instance:
    family: str
    instance_id: str
    graph: nx.Graph
    graph_hash: str
    known_opt: int | None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_checkpoint(model_seed: int) -> tuple[Path, str, str]:
    """Bind the checkpoint to the approved A100 manifest before deserialization."""
    if type(model_seed) is not int or model_seed not in (42, 1024, 2026):
        raise ValueError(f"Unsupported A100 model seed: {model_seed!r}")
    lock = json.loads(RELEASE_LOCK.read_text(encoding="utf-8"))
    path = RUN / "manifest.json"
    manifest_sha = sha256(path)
    if lock["source_run_id"] != SOURCE_RUN or manifest_sha != lock["source_manifest_sha256"]:
        raise ValueError("Approved A100 source manifest does not match the C&OR source run")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["run_id"] != SOURCE_RUN:
        raise ValueError("Unexpected A100 source run ID")
    checkpoint = RUN / f"trw_ncbp_seed{model_seed}.pt"
    checkpoint_sha = sha256(checkpoint)
    if checkpoint_sha != manifest["artifacts_sha256"].get(checkpoint.name):
        raise ValueError(f"A100 checkpoint SHA-256 mismatch: {checkpoint.name}")
    return checkpoint, checkpoint_sha, manifest_sha


def verify_run_checkpoint_provenance(manifest: dict) -> None:
    checkpoint, checkpoint_sha, source_sha = verified_checkpoint(manifest["model_seed"])
    if (manifest.get("source_run"), manifest.get("source_manifest_sha256"),
            manifest.get("checkpoint_file"), manifest.get("checkpoint_sha256")) != (
            SOURCE_RUN, source_sha, checkpoint.name, checkpoint_sha):
        raise ValueError("C&OR run checkpoint provenance does not match the approved A100 checkpoint")


def load_instances(families: list[str], data_cache: Path, limit: int | None) -> list[Instance]:
    sources = {}
    if any(family not in ("SATLIB", "DIMACS") for family in families):
        for name, graphs in build_synthetic_suite().items():
            sources[name] = [(name, graph, None) for name, graph in graphs]
    if "SATLIB" in families:
        public, _ = load_satlib_family_from_dir(str(data_cache / "satlib"))
        sources["SATLIB"] = [(name, graph, opt) for name, graph, opt, _ in public]
    if "DIMACS" in families:
        public, _ = load_canonical_dimacs_suite(str(data_cache / "dimacs"))
        sources["DIMACS"] = [(name, graph, opt) for name, graph, opt, _ in public]

    archives = {"SATLIB": "satlib", "DIMACS": "dimacs"}
    hashes = {}
    for name in {archives.get(family, "synthetic") for family in families}:
        rows = json.loads((RUN / f"per_instance_{name}.json").read_text(encoding="utf-8"))
        hashes.update((row["instance_id"], row["graph_hash"]) for row in rows)

    instances = []
    for family in families:
        for name, graph, opt in sources[family][:limit]:
            canonical = nx.convert_node_labels_to_integers(graph, ordering="sorted")
            edges = sorted(tuple(sorted(edge)) for edge in canonical.edges())
            fingerprint = compute_graph_hash(len(canonical), edges)
            if fingerprint != hashes.get(name):
                raise ValueError(f"{name}: graph does not match the archived test instance")
            instances.append(Instance(family, name, canonical, fingerprint, opt))
    return instances


def budget_summary(rows: list[dict], budgets_ms: list[float]) -> list[dict]:
    """Report coverage and conditional quality instead of imputing missed deadlines."""
    groups = {}
    for row in rows:
        groups.setdefault((row["family"], row["method"], row["effort"], row["model_seed"]), []).append(row)
    output = []
    for (family, method, effort, seed), group in sorted(groups.items()):
        for budget in budgets_ms:
            available = [row for row in group if row["size"] is not None and row["elapsed_ms"] <= budget]
            percentages = [100 * row["size"] / row["known_opt"] for row in available if row["known_opt"]]
            output.append({
                "family": family, "method": method, "effort": effort, "model_seed": seed,
                "budget_ms": budget, "observations": len(group), "completed": len(available),
                "coverage": len(available) / len(group),
                "mean_size_when_completed": mean(row["size"] for row in available) if available else None,
                "mean_pct_opt_when_completed": mean(percentages) if percentages else None,
                "median_elapsed_ms": median(row["elapsed_ms"] for row in group),
            })
    return output


def internal_solver(method: str, graph: nx.Graph, effort: int, seed: int, model, device: torch.device):
    if method == "pcqo_torch":
        return solve_pcqo_torch(graph, effort, seed, device), None, None
    if method == "greedy_2opt":
        adjacency = [set(graph[u]) for u in range(len(graph))]
        return multistart_greedy_2opt(adjacency, len(graph), K=effort, seed=seed).vertices, None, adjacency
    gd = graph_to_directed_edges(graph, device=device)
    result = solve_trw_replicas(model, gd, K=effort, L_warm=6, run_postprocess=False,
                                use_correction=method == "trw", seed=seed)
    return result["raw_result"].vertices, result["forward_passes"], gd.adj_sets


def measure(instance: Instance, method: str, effort: int, seed: int, model_seed: int,
            repeat: int, device: torch.device, model=None) -> dict:
    if method in ("trw", "pure_bp") and repeat == 0:
        solver_seed = model_seed
    else:
        solver_seed = derive_seed(seed, instance.instance_id, repeat)
    gpu_method = device.type == "cuda" and method != "greedy_2opt"
    if gpu_method:
        torch.cuda.synchronize(device)
    start = perf_counter()
    vertices, calls, adjacency = internal_solver(method, instance.graph, effort, solver_seed, model, device)
    if gpu_method:
        torch.cuda.synchronize(device)
    if vertices is None and method != "pcqo_torch":
        raise ValueError(f"{method} returned no candidate for {instance.instance_id}")
    count = None
    if vertices is not None:
        if adjacency is None:
            adjacency = [set(instance.graph[u]) for u in range(len(instance.graph))]
        count = verify_independent_set(vertices, adjacency)
    elapsed_ms = 1000 * (perf_counter() - start)
    if count is not None and instance.known_opt is not None and count > instance.known_opt:
        raise ValueError(f"{method}: candidate exceeds the certified optimum for {instance.instance_id}")
    return {
        "family": instance.family, "instance_id": instance.instance_id, "graph_hash": instance.graph_hash,
        "n": len(instance.graph), "edges": instance.graph.number_of_edges(), "known_opt": instance.known_opt,
        "method": method, "effort": effort, "model_seed": model_seed, "repeat": repeat,
        "device": str(device) if gpu_method else "cpu", "rng_seed": solver_seed, "size": count,
        "vertices": None if vertices is None else sorted(map(int, vertices)),
        "elapsed_ms": elapsed_ms, "forward_passes": calls,
    }


def write_run(destination: Path, manifest: dict, rows: list[dict], summary: list[dict]) -> None:
    """Publish once, after all rows pass verification."""
    lock = destination.resolve()
    if lock.is_relative_to(RESULTS.resolve()):
        raise ValueError("Benchmark outputs must be outside the historical results directory")
    data = {"observations.json": rows, "budget_summary.json": summary}
    encoded = {name: (json.dumps(record, indent=2, allow_nan=False) + "\n").encode() for name, record in data.items()}
    manifest["artifacts_sha256"] = {name: hashlib.sha256(value).hexdigest() for name, value in encoded.items()}
    lock.mkdir(parents=True, exist_ok=False)
    for name, value in encoded.items():
        (lock / name).write_bytes(value)
    with (lock / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--data-cache", type=Path, default=ROOT / ".cache/public_benchmarks")
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=["RB-Inspired-500", "SATLIB", "DIMACS"])
    parser.add_argument("--limit", type=int, help="Take this many archived IDs per family for a pilot")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--efforts", type=int, nargs="+", default=[8, 32], help="Replicas or starts for internal solvers")
    parser.add_argument("--pcqo-batches", type=int, nargs="+", default=[], help="Enable FP32 pCQO-MIS with these batch counts")
    parser.add_argument("--budgets-ms", type=float, nargs="+", default=[250, 500, 1000, 3000])
    parser.add_argument("--model-seed", choices=(42, 1024, 2026), type=int, default=42)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if any(len(values) != len(set(values)) for values in (args.families, args.efforts, args.pcqo_batches)):
        parser.error("families and effort lists must not contain duplicates")
    if min(args.efforts + args.pcqo_batches + [args.repeats, args.threads, args.limit if args.limit is not None else 1]) <= 0:
        parser.error("efforts, repeats, threads and optional limit must be positive")
    if any(not math.isfinite(budget) or budget <= 0 for budget in args.budgets_ms):
        parser.error("budgets must be finite and positive")
    destination = args.out_dir.resolve()
    if destination.exists() or destination.is_relative_to(RESULTS.resolve()):
        parser.error("choose a new output directory outside the historical results directory")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    checkpoint, checkpoint_sha, source_sha = verified_checkpoint(args.model_seed)
    model = load_trw_checkpoint(str(checkpoint), device=device).eval()
    instances = load_instances(args.families, args.data_cache, args.limit)
    methods = ["trw", "pure_bp", "greedy_2opt"]
    tiny = nx.cycle_graph(10)
    for method in methods:
        internal_solver(method, tiny, 2, 42, model, device)
    pairs = [(m, k) for k in args.efforts for m in methods]
    if args.pcqo_batches:
        internal_solver("pcqo_torch", tiny, 1, 42, model, device)
        methods.append("pcqo_torch")
        pairs.extend(("pcqo_torch", batches) for batches in args.pcqo_batches)
    rows = []
    for i, instance in enumerate(instances):
        for repeat in range(args.repeats):
            shift = (i + repeat) % len(pairs)
            for method, effort in pairs[shift:] + pairs[:shift]:
                rows.append(measure(instance, method, effort, 777, args.model_seed, repeat, device, model=model))
        print(f"{i + 1}/{len(instances)} {instance.instance_id}", flush=True)
    manifest = {
        "schema_version": 2, "source_run": SOURCE_RUN, "source_manifest_sha256": source_sha,
        "pilot": args.limit is not None,
        "instances": len(instances), "families": args.families, "limit_per_family": args.limit,
        "efforts": args.efforts, "budgets_ms": args.budgets_ms, "repeats": args.repeats,
        "pcqo_batches": args.pcqo_batches, "pcqo_config": PCQO_SATLIB if args.pcqo_batches else None,
        "methods": methods, "device": args.device,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "platform": platform.platform(), "cpu": platform.processor(), "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "torch_threads": args.threads, "model_seed": args.model_seed,
        "checkpoint_file": checkpoint.name, "checkpoint_sha256": checkpoint_sha,
        "runner_sha256": sha256(Path(__file__)),
        "seed_protocol": "First TRW and Pure-BP repeat uses the model seed as in the A100 protocol. Other attempts use instance-derived seeds.",
        "timing": "Fixed effort; elapsed from in-memory graph conversion through synchronized solve and final candidate verification. The final verifier reuses solver adjacency when available. The deadline analysis admits only completed candidates.",
    }
    write_run(destination, manifest, rows, budget_summary(rows, sorted(set(args.budgets_ms))))


if __name__ == "__main__":
    main()
