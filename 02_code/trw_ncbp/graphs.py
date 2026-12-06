"""Graph validation, O(|E|) directed-edge representation, RNG stream derivation, and generators."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import torch

from .types import GraphData


def derive_seed(base_seed: int, *tags: Any) -> int:
    """Deterministically derive a 32-bit child seed from base_seed and hierarchical tags."""
    h = hashlib.sha256()
    h.update(str(int(base_seed)).encode("utf-8"))
    for tag in tags:
        h.update(b"|")
        h.update(str(tag).encode("utf-8"))
    return int.from_bytes(h.digest()[:4], "big")


def derive_np_rng(base_seed: int, *tags: Any) -> np.random.Generator:
    """Create an isolated NumPy Generator without touching global np.random state."""
    return np.random.default_rng(derive_seed(base_seed, *tags))


def derive_torch_generator(base_seed: int, device: torch.device, *tags: Any) -> torch.Generator:
    """Create an isolated torch.Generator on the target device without touching global RNG."""
    gen = torch.Generator(device=device if device.type == "cuda" else "cpu")
    gen.manual_seed(derive_seed(base_seed, *tags))
    return gen


def compute_graph_hash(N: int, canonical_edges: List[Tuple[int, int]]) -> str:
    """Compute a deterministic SHA-256 fingerprint for a canonicalized simple undirected graph."""
    h = hashlib.sha256()
    h.update(f"N={N};M={len(canonical_edges)};".encode("utf-8"))
    for u, v in canonical_edges:
        h.update(f"{u}-{v},".encode("utf-8"))
    return h.hexdigest()


def graph_to_directed_edges(
    G: nx.Graph,
    device: Optional[torch.device] = None,
    selfloop_policy: str = "error",
) -> GraphData:
    """
    Validate an undirected simple graph and construct its 2|E| directed-edge representation.

    Parameters
    ----------
    G : nx.Graph
        Must be an undirected simple graph (not DiGraph, MultiGraph, or MultiDiGraph).
    device : torch.device, optional
        Target tensor device (defaults to CPU).
    selfloop_policy : {"error", "strip"}
        "error" (default) raises ValueError on self-loops; "strip" removes them and records count.
    """
    if not isinstance(G, nx.Graph) or isinstance(G, (nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)):
        raise TypeError(f"Expected simple undirected nx.Graph, got {type(G).__name__}")
    if selfloop_policy not in ("error", "strip"):
        raise ValueError(f"selfloop_policy must be 'error' or 'strip', got {selfloop_policy!r}")

    if device is None:
        device = torch.device("cpu")

    # Preserve deterministic mapping between original node labels and 0..N-1
    try:
        orig_nodes = sorted(G.nodes())
    except TypeError:
        orig_nodes = sorted(G.nodes(), key=lambda x: (type(x).__name__, str(x)))
    orig_to_idx = {node: idx for idx, node in enumerate(orig_nodes)}
    N = len(orig_nodes)

    selfloops = list(nx.selfloop_edges(G))
    if selfloops and selfloop_policy == "error":
        raise ValueError(f"Graph contains {len(selfloops)} self-loop(s); pass selfloop_policy='strip' to drop them.")

    adj_sets: List[set] = [set() for _ in range(N)]
    canonical_edges_set = set()
    for u_orig, v_orig in G.edges():
        u = orig_to_idx[u_orig]
        v = orig_to_idx[v_orig]
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        canonical_edges_set.add((a, b))
        adj_sets[u].add(v)
        adj_sets[v].add(u)

    edges = sorted(canonical_edges_set)
    M = len(edges)
    ghash = compute_graph_hash(N, edges)

    if M == 0:
        empty_long = torch.zeros(0, dtype=torch.long, device=device)
        empty_float = torch.zeros(0, dtype=torch.float32, device=device)
        return GraphData(
            N=N,
            src=empty_long,
            dst=empty_long,
            rev_idx=empty_long,
            tri_norm=empty_float,
            adj_sets=adj_sets,
            idx_to_orig=orig_nodes,
            orig_to_idx=orig_to_idx,
            n_edges=0,
            n_selfloops_removed=len(selfloops),
            graph_hash=ghash,
        )

    u_list = [e[0] for e in edges]
    v_list = [e[1] for e in edges]
    # Triangle count per undirected edge: O(sum_{u,v} min(d_u, d_v))
    tri = [len(adj_sets[u] & adj_sets[v]) for u, v in edges]

    src = torch.tensor(u_list + v_list, dtype=torch.long, device=device)
    dst = torch.tensor(v_list + u_list, dtype=torch.long, device=device)
    rev_idx = torch.cat([
        torch.arange(M, 2 * M, dtype=torch.long, device=device),
        torch.arange(0, M, dtype=torch.long, device=device),
    ])
    tri_norm = torch.log1p(torch.tensor(tri + tri, dtype=torch.float32, device=device))

    return GraphData(
        N=N,
        src=src,
        dst=dst,
        rev_idx=rev_idx,
        tri_norm=tri_norm,
        adj_sets=adj_sets,
        idx_to_orig=orig_nodes,
        orig_to_idx=orig_to_idx,
        n_edges=M,
        n_selfloops_removed=len(selfloops),
        graph_hash=ghash,
    )


def filter_active_directed_edges(
    src: torch.Tensor,
    dst: torch.Tensor,
    active_node_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Extract the active directed edges induced by a 1D boolean/float node mask (shape (N,))
    and rebuild an exact reverse-edge index `rev_idx_act` on the compacted edge array.

    Returns
    -------
    act_edge_idx : LongTensor of indices into the original directed-edge arrays
    src_act : LongTensor of active source node IDs (in 0..N-1)
    dst_act : LongTensor of active destination node IDs (in 0..N-1)
    rev_idx_act : LongTensor such that (src_act[rev_idx_act[e]], dst_act[rev_idx_act[e]]) == (dst_act[e], src_act[e])
    """
    if active_node_mask.ndim != 1:
        raise ValueError(f"active_node_mask must be 1D (N,), got shape {tuple(active_node_mask.shape)}")
    edge_mask = (active_node_mask[src] > 0.5) & (active_node_mask[dst] > 0.5)
    act_edge_idx = torch.nonzero(edge_mask, as_tuple=False).squeeze(-1)
    if act_edge_idx.numel() == 0:
        empty = torch.zeros(0, dtype=torch.long, device=src.device)
        return empty, empty, empty, empty

    src_act = src[act_edge_idx]
    dst_act = dst[act_edge_idx]
    E_act = int(act_edge_idx.numel())

    # Exact reverse-edge lookup via pair map (valid even if original edge ordering was arbitrary)
    src_list = src_act.detach().cpu().tolist()
    dst_list = dst_act.detach().cpu().tolist()
    edge_to_pos = {(u, v): i for i, (u, v) in enumerate(zip(src_list, dst_list))}
    rev_list = []
    for u, v in zip(src_list, dst_list):
        if (v, u) not in edge_to_pos:
            raise ValueError(f"Active directed edge ({u}->{v}) is missing its reverse ({v}->{u}).")
        rev_list.append(edge_to_pos[(v, u)])
    rev_idx_act = torch.tensor(rev_list, dtype=torch.long, device=src.device)
    assert rev_idx_act.numel() == E_act
    return act_edge_idx, src_act, dst_act, rev_idx_act


# ==================== SYNTHETIC GENERATORS (ISSUE-009) ====================


def generate_rb_inspired(
    n_cliques: int = 20,
    k: int = 10,
    num_pairs: int = 115,
    p_cross: float = 0.38,
    rng: Optional[np.random.Generator] = None,
) -> nx.Graph:
    """
    RB-inspired fixed-clique-size constraint graph generator (historical Round 10/11 protocol).

    Creates `n_cliques` disjoint K_k cliques, selects `num_pairs` distinct clique pairs without
    replacement, and adds each cross-clique edge independently with probability `p_cross`.
    Note: Differs from Xu & Li's standard Model RB (where domain size grows as n^alpha and
    each constraint forbids an exact count of tuples with scope repetition allowed).
    """
    if n_cliques < 1 or k < 1:
        raise ValueError("n_cliques and k must be >= 1")
    if not (0.0 <= p_cross <= 1.0):
        raise ValueError("p_cross must be in [0, 1]")
    if rng is None:
        rng = np.random.default_rng()

    N = n_cliques * k
    G = nx.Graph()
    G.add_nodes_from(range(N))
    for c in range(n_cliques):
        base = c * k
        for i in range(k):
            for j in range(i + 1, k):
                G.add_edge(base + i, base + j)

    pairs = [(i, j) for i in range(n_cliques) for j in range(i + 1, n_cliques)]
    n_select = min(int(num_pairs), len(pairs))
    if n_select > 0:
        chosen = rng.choice(len(pairs), size=n_select, replace=False)
        for idx in chosen:
            c1, c2 = pairs[int(idx)]
            mask = rng.random((k, k)) < p_cross
            xs, ys = np.nonzero(mask)
            for i, j in zip(xs.tolist(), ys.tolist()):
                G.add_edge(c1 * k + i, c2 * k + j)
    return G


def generate_rb_inspired_500(rng: Optional[np.random.Generator] = None) -> nx.Graph:
    """Historical RB-inspired-500 configuration (50 cliques of size 10, 420 pairs, p_cross=0.34)."""
    return generate_rb_inspired(n_cliques=50, k=10, num_pairs=420, p_cross=0.34, rng=rng)


def generate_standard_model_rb(
    n: int,
    alpha: float = 0.8,
    r: float = 0.8,
    p: float = 0.25,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[nx.Graph, Dict[str, Any]]:
    """
    Exact Xu & Li (2000/2007) binary Model RB generator for MIS (k=2 arity):
      - n variables, each with domain size d = round(n^alpha) forming an n-clique partition (n cliques of size d).
      - m = round(r * n * ln(n)) binary constraints sampled with replacement over distinct variable pairs (u, v).
      - For each constraint, exactly q = round(p * d^2) forbidden value pairs are sampled without replacement
        from d x d and added as conflict edges.

    Returns (G, metadata) where metadata records exact (n, d, m, q, p, alpha, r, p_cr, expected_full_sols).
    """
    if n < 2 or alpha <= 0 or r <= 0 or not (0.0 < p < 1.0):
        raise ValueError("Invalid Model RB parameters: require n>=2, alpha>0, r>0, 0<p<1")
    if rng is None:
        rng = np.random.default_rng()

    d = max(2, int(round(n ** alpha)))
    m = max(1, int(round(r * n * math.log(n))))
    q = max(1, min(d * d, int(round(p * d * d))))

    G = nx.Graph()
    G.add_nodes_from(range(n * d))
    for c in range(n):
        base = c * d
        for i in range(d):
            for j in range(i + 1, d):
                G.add_edge(base + i, base + j)

    # Sample m binary constraint scopes with replacement from unordered distinct pairs
    all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    scope_indices = rng.integers(0, len(all_pairs), size=m)
    for s_idx in scope_indices.tolist():
        c1, c2 = all_pairs[s_idx]
        forb = rng.choice(d * d, size=q, replace=False)
        for flat in forb.tolist():
            i, j = divmod(flat, d)
            G.add_edge(c1 * d + i, c2 * d + j)

    p_cr = 1.0 - math.exp(-alpha / r)
    p_eff = q / float(d * d)
    # Exact theoretical expectation of full n-variable satisfying assignments: d^n * (1 - q / d^2)^m
    # ISSUE-027: When q >= d^2, every constraint forbids all pairs -> exact expectation is strictly 0.0.
    if q >= d * d:
        log_expected: Optional[float] = None
        expected_full: Optional[float] = 0.0
        exact_zero = True
        overflow = False
    else:
        log_expected = float(n * math.log(d) + m * math.log(1.0 - p_eff))
        exact_zero = False
        if log_expected > 700.0:
            expected_full = None
            overflow = True
        elif log_expected < -745.0:
            expected_full = 0.0
            overflow = False
        else:
            expected_full = float(math.exp(log_expected))
            overflow = False

    meta = {
        "generator": "standard_model_rb",
        "n": n,
        "d": d,
        "alpha": alpha,
        "r": r,
        "p_requested": p,
        "p_effective_rounded": p_eff,
        "m_constraints": m,
        "q_forbidden_per_constraint": q,
        "theoretical_p_cr_asymptotic": p_cr,
        "asymptotic_theory_applicable": bool(alpha > 0.5 and r > 0.0 and 0.0 < p < 1.0),
        "exact_zero_expected": exact_zero,
        "expected_overflow": overflow,
        "log_expected_full_assignments": log_expected,
        "expected_full_assignments": expected_full,
    }
    return G, meta


def build_synthetic_suite(
    base_seed: int = 777,
    split_name: str = "test",
    n_eval_200: int = 50,
    n_eval_500: int = 30,
    n_eval_1000: int = 15,
) -> Dict[str, List[Tuple[str, nx.Graph]]]:
    """
    Build a deterministic synthetic benchmark suite with isolated per-instance RNG streams.
    Changing one benchmark's count or order never perturbs any other benchmark's instances.
    """
    suite: Dict[str, List[Tuple[str, nx.Graph]]] = {}

    def _make_list(family: str, count: int, builder) -> List[Tuple[str, nx.Graph]]:
        items = []
        for idx in range(count):
            seed_i = derive_seed(base_seed, split_name, family, idx)
            rng_i = np.random.default_rng(seed_i)
            G = builder(seed_i, rng_i)
            items.append((f"{family}_{split_name}_{idx:03d}", G))
        return items

    suite["ER-200"] = _make_list("ER-200", n_eval_200, lambda s, r: nx.erdos_renyi_graph(200, 0.05, seed=s))
    suite["5-Reg-200"] = _make_list("5-Reg-200", n_eval_200, lambda s, r: nx.random_regular_graph(5, 200, seed=s))
    suite["RGG-200"] = _make_list("RGG-200", n_eval_200, lambda s, r: nx.random_geometric_graph(200, 0.18, seed=s))
    suite["RB-Inspired-200"] = _make_list(
        "RB-Inspired-200", n_eval_200, lambda s, r: generate_rb_inspired(20, 10, 115, 0.38, rng=r)
    )
    suite["RB-Inspired-500"] = _make_list(
        "RB-Inspired-500", n_eval_500, lambda s, r: generate_rb_inspired_500(rng=r)
    )
    suite["ER-1000"] = _make_list("ER-1000", n_eval_1000, lambda s, r: nx.erdos_renyi_graph(1000, 0.01, seed=s))
    return suite
