"""
Verified MIS solvers & baselines with unified SolveResult, strict non-assert verification,
in-loop deadline enforcement (never accepting post-deadline candidates), certifiable HiGHS
optimality, and decoupled GPU hot-path decoding
(ISSUE-006, ISSUE-007, ISSUE-008, ISSUE-011, ISSUE-013, ISSUE-019, ISSUE-023, ISSUE-026).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import torch
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from .graphs import derive_np_rng, derive_torch_generator, graph_to_directed_edges
from .model import TreeReweightedNCBP
from .spectral import audit_theorem2_equilibrium_spectral_radius
from .types import AuditResult, GraphData, SolveResult


def verify_independent_set(
    S: Sequence[int],
    adj_sets: Sequence[set],
    N: Optional[int] = None,
) -> int:
    """
    Deterministically validate an independent set WITHOUT `assert` (safe under `python -O`).
    Explicitly rejects non-integers/bools, negative/out-of-range IDs, duplicates, and edge conflicts.
    """
    n_nodes = len(adj_sets) if N is None else int(N)
    if len(adj_sets) != n_nodes:
        raise ValueError(f"adj_sets length {len(adj_sets)} != N={n_nodes}")

    seen = set()
    for raw_u in S:
        if isinstance(raw_u, bool) or not isinstance(raw_u, (int, np.integer)):
            raise ValueError(f"Vertex ID must be an integer, got {raw_u!r} ({type(raw_u).__name__})")
        u = int(raw_u)
        if u < 0 or u >= n_nodes:
            raise ValueError(f"Vertex ID {u} out of bounds [0, {n_nodes})")
        if u in seen:
            raise ValueError(f"Duplicate vertex ID {u} in independent set")
        seen.add(u)

    for u in seen:
        conflict = adj_sets[u] & seen
        if conflict:
            raise ValueError(f"Edge conflict detected in independent set: vertex {u} adjacent to {sorted(conflict)}")

    return len(seen)


def local_search_2opt(
    S_init: Sequence[int],
    adj_sets: Sequence[set],
    N: int,
    deadline: Optional[float] = None,
    clock: Callable[[], float] = time.perf_counter,
) -> Tuple[List[int], bool, float, float, float]:
    """
    1-2 swap local search with strict inner-loop wall-clock deadline checking (ISSUE-019, ISSUE-032).
    NEVER commits a swap after `clock() > deadline`.
    Explicitly separates local-feasibility swap commit timestamp (`last_commit_t`) from full
    independent verification completion timestamp (`verify_end_t`) and duration (`verify_ms`).
    Returns (verified_sorted_vertices, hit_deadline, last_commit_t, verify_end_t, verify_ms).
    """
    verify_independent_set(S_init, adj_sets, N)
    S = set(int(u) for u in S_init)
    last_commit_t = clock()
    hit_deadline = False
    improved = True

    while improved:
        if deadline is not None and clock() >= deadline:
            hit_deadline = True
            break
        improved = False
        tight_by_u: Dict[int, List[int]] = {u: [] for u in S}
        for v in range(N):
            if v not in S:
                s_nbrs = adj_sets[v] & S
                if len(s_nbrs) == 1:
                    tight_by_u[next(iter(s_nbrs))].append(v)

        for u, cands in tight_by_u.items():
            if deadline is not None and clock() >= deadline:
                hit_deadline = True
                break
            if len(cands) < 2:
                continue
            found = None
            for i in range(len(cands)):
                if deadline is not None and clock() >= deadline:
                    hit_deadline = True
                    break
                ci = cands[i]
                for j in range(i + 1, len(cands)):
                    if deadline is not None and clock() >= deadline:
                        hit_deadline = True
                        break
                    if cands[j] not in adj_sets[ci]:
                        found = (ci, cands[j])
                        break
                if found is not None or hit_deadline:
                    break
            if hit_deadline:
                break
            if found is not None:
                # Re-check deadline right before accepting the swap
                now_t = clock()
                if deadline is not None and now_t > deadline:
                    hit_deadline = True
                    break
                S.remove(u)
                S.add(found[0])
                S.add(found[1])
                last_commit_t = now_t
                improved = True
                break
        if hit_deadline:
            break

    t_v0 = clock()
    S_list = sorted(S)
    verify_independent_set(S_list, adj_sets, N)
    t_v1 = clock()
    post_verify_ms = max(0.0, (t_v1 - t_v0) * 1000.0)
    return S_list, hit_deadline, last_commit_t, t_v1, post_verify_ms


def multistart_greedy_2opt(
    adj_sets: Sequence[set],
    N: int,
    K: int = 32,
    time_budget_s: Optional[float] = None,
    seed: int = 0,
    return_solutions: bool = False,
    idx_to_orig: Optional[Sequence[Any]] = None,
    clock: Callable[[], float] = time.perf_counter,
) -> SolveResult:
    """
    Multi-start randomized Min-Degree Greedy + 1-2 swap 2-Opt with strict deadline enforcement
    (ISSUE-019, ISSUE-032).

    Strict budget & timing contract:
      - Rejects NaN, +/-Inf, bool, and non-positive `time_budget_s`.
      - Checks `deadline` inside BOTH greedy construction AND 2-Opt inner search.
      - NEVER accepts a swap/greedy candidate committed after `clock() > deadline`:
        * `accepted_at_ms` records the local-feasibility commit timestamp (strictly `<= budget_ms`).
        * `verified_at_ms` records when full independent `verify_independent_set` finished.
        * Any independent verification extending past deadline is reported explicitly in
          `verify_ms`, `overrun_ms`, and `extra["post_deadline_verify_ms"]`.
      - Only accumulates per-restart solution list when `return_solutions=True`.
    """
    if K < 1 and time_budget_s is None:
        raise ValueError(f"K must be >= 1 when time_budget_s is None, got {K}")
    if time_budget_s is not None:
        if isinstance(time_budget_s, bool) or not isinstance(time_budget_s, (int, float)):
            raise ValueError(f"time_budget_s must be a finite positive float, got {time_budget_s!r}")
        tb = float(time_budget_s)
        if (not math.isfinite(tb)) or tb <= 0.0:
            raise ValueError(f"time_budget_s must be finite and > 0, got {time_budget_s!r}")

    rng = derive_np_rng(seed, "ms_greedy_2opt", N)
    t_e2e_start = clock()
    deadline = (t_e2e_start + float(time_budget_s)) if time_budget_s is not None else None

    sols: List[List[int]] = []
    best_S: Optional[List[int]] = None
    accepted_at_ms: Optional[float] = None
    verified_at_ms: Optional[float] = None
    post_deadline_verify_ms = 0.0
    raw_ms_acc = 0.0
    post_ms_acc = 0.0
    verify_ms_acc = 0.0
    restarts_started = 0
    restarts_accepted = 0
    timed_out = False

    while True:
        if deadline is not None:
            if clock() >= deadline:
                timed_out = True
                break
        elif restarts_started >= K:
            break

        restarts_started += 1
        t_g0 = clock()
        active = set(range(N))
        degs = [len(adj_sets[i]) for i in range(N)]
        S: List[int] = []
        aborted_greedy = False
        while active:
            if deadline is not None and clock() >= deadline:
                aborted_greedy = True
                timed_out = True
                break
            min_d = min(degs[u] for u in active)
            min_nodes = [u for u in active if degs[u] == min_d]
            u = min_nodes[int(rng.integers(0, len(min_nodes)))]
            S.append(u)
            to_remove = {u} | (adj_sets[u] & active)
            active -= to_remove
            for r in to_remove:
                for w in adj_sets[r] & active:
                    degs[w] -= 1
        t_g1 = clock()
        raw_ms_acc += (t_g1 - t_g0) * 1000.0

        # Do not accept partial/over-budget greedy construction after deadline
        if aborted_greedy or (deadline is not None and t_g1 > deadline):
            timed_out = True
            break

        # Accept verified greedy incumbent strictly before deadline
        t_v0 = clock()
        S_sorted = sorted(S)
        verify_independent_set(S_sorted, adj_sets, N)
        t_v1 = clock()
        verify_ms_acc += (t_v1 - t_v0) * 1000.0

        if deadline is not None and t_v1 > deadline:
            timed_out = True
            break

        restarts_accepted += 1
        if best_S is None or len(S_sorted) > len(best_S):
            best_S = S_sorted
            accepted_at_ms = (t_v1 - t_e2e_start) * 1000.0
            verified_at_ms = accepted_at_ms

        # Run 2-Opt within the remaining deadline
        t_p0 = clock()
        S_opt, hit_dl, commit_t, v_end_t, p_ver_ms = local_search_2opt(
            S_sorted, adj_sets, N, deadline=deadline, clock=clock
        )
        t_p1 = clock()
        verify_ms_acc += p_ver_ms
        post_ms_acc += max(0.0, (t_p1 - t_p0) * 1000.0 - p_ver_ms)

        if return_solutions:
            sols.append(S_opt)
        if (deadline is None or commit_t <= deadline) and (best_S is None or len(S_opt) > len(best_S)):
            best_S = S_opt
            accepted_at_ms = (commit_t - t_e2e_start) * 1000.0
            verified_at_ms = (v_end_t - t_e2e_start) * 1000.0
            if deadline is not None and v_end_t > deadline:
                post_deadline_verify_ms = max(post_deadline_verify_ms, (v_end_t - deadline) * 1000.0)
        if hit_dl:
            timed_out = True
            break

    e2e_ms = (clock() - t_e2e_start) * 1000.0
    budget_ms = float(time_budget_s) * 1000.0 if time_budget_s is not None else None
    overrun_ms = max(0.0, e2e_ms - budget_ms) if budget_ms is not None else 0.0

    extra: Dict[str, Any] = {
        "restarts_started": restarts_started,
        "restarts_accepted": restarts_accepted,
        "timed_out": timed_out,
        "acceptance_semantics": "local_feasibility_commit_before_deadline_with_independent_post_verify",
        "post_deadline_verify_ms": post_deadline_verify_ms,
    }
    if return_solutions:
        extra["solutions_int"] = sols

    if best_S is None:
        return SolveResult(
            solver="ms_greedy_2opt_time" if time_budget_s is not None else "ms_greedy_2opt_k",
            status="no_solution",
            size=None,
            lower_bound=None,
            upper_bound=None,
            vertices=None,
            verified=False,
            end_to_end_ms=e2e_ms,
            raw_ms=raw_ms_acc,
            postprocess_ms=post_ms_acc,
            verify_ms=verify_ms_acc,
            budget_ms=budget_ms,
            overrun_ms=overrun_ms,
            accepted_at_ms=None,
            verified_at_ms=None,
            error_reason="Deadline expired before first verified candidate completed.",
            extra=extra,
        )

    mapped_best = [idx_to_orig[i] for i in best_S] if idx_to_orig is not None else list(best_S)
    return SolveResult(
        solver="ms_greedy_2opt_time" if time_budget_s is not None else "ms_greedy_2opt_k",
        status="feasible_timeout" if timed_out else "feasible",
        size=len(best_S),
        lower_bound=len(best_S),
        upper_bound=None,
        vertices=mapped_best,
        verified=True,
        end_to_end_ms=e2e_ms,
        raw_ms=raw_ms_acc,
        postprocess_ms=post_ms_acc,
        verify_ms=verify_ms_acc,
        budget_ms=budget_ms,
        overrun_ms=overrun_ms,
        accepted_at_ms=accepted_at_ms,
        verified_at_ms=verified_at_ms,
        extra=extra,
    )


def solve_highs_mis(
    G: nx.Graph,
    time_limit: float = 0.5,
    selfloop_policy: str = "error",
    integrality_tol: float = 1e-5,
) -> SolveResult:
    """
    HiGHS MILP solver with greedy maximal clique cover cuts and certifiable optimality checks (ISSUE-023).

    `status == "optimal"` is emitted ONLY when ALL of the following hold:
      1. `res.status == 0`
      2. `res.x` has exact length `N`, all finite, and `max(|x - round(x)|) <= integrality_tol`
      3. Rounded binary solution passes non-assert `verify_independent_set`
      4. Dual upper bound `UB = -mip_dual_bound` is finite and closes the integer gap:
         `math.floor(UB + integrality_tol) <= |S|`
    If `res.status == 0` but bounds are not closed, downgrades cleanly to `status = "feasible"`.
    """
    if isinstance(time_limit, bool) or not isinstance(time_limit, (int, float)) or (not math.isfinite(float(time_limit))) or float(time_limit) <= 0.0:
        raise ValueError(f"time_limit must be finite and > 0, got {time_limit!r}")

    t0 = time.perf_counter()
    gd = graph_to_directed_edges(G, device=torch.device("cpu"), selfloop_policy=selfloop_policy)
    N = gd.N
    adj = gd.adj_sets

    if N == 0:
        e2e = (time.perf_counter() - t0) * 1000.0
        return SolveResult(
            solver="highs_milp",
            status="optimal",
            size=0,
            lower_bound=0,
            upper_bound=0.0,
            vertices=[],
            verified=True,
            end_to_end_ms=e2e,
            raw_ms=0.0,
            verify_ms=0.0,
            budget_ms=time_limit * 1000.0,
            extra={"clique_cover_ms": 0.0, "milp_solve_ms": 0.0},
        )

    t_cc0 = time.perf_counter()
    uncovered = set()
    for u in range(N):
        for v in adj[u]:
            if u < v:
                uncovered.add((u, v))

    if not uncovered:
        S_all = list(range(N))
        e2e = (time.perf_counter() - t0) * 1000.0
        return SolveResult(
            solver="highs_milp",
            status="optimal",
            size=N,
            lower_bound=N,
            upper_bound=float(N),
            vertices=gd.map_indices_to_original(S_all),
            verified=True,
            end_to_end_ms=e2e,
            raw_ms=0.0,
            verify_ms=0.0,
            budget_ms=time_limit * 1000.0,
            extra={"clique_cover_ms": (time.perf_counter() - t_cc0) * 1000.0, "milp_solve_ms": 0.0},
        )

    cliques: List[List[int]] = []
    while uncovered:
        u, v = next(iter(uncovered))
        clq = {u, v}
        cand = adj[u] & adj[v]
        while cand:
            w = max(cand, key=lambda x: len(adj[x] & cand))
            clq.add(w)
            cand = cand & adj[w]
        clq_list = list(clq)
        cliques.append(clq_list)
        for i in range(len(clq_list)):
            for j in range(i + 1, len(clq_list)):
                a, b = clq_list[i], clq_list[j]
                uncovered.discard((a, b))
                uncovered.discard((b, a))
    cc_ms = (time.perf_counter() - t_cc0) * 1000.0

    rows, cols, vals = [], [], []
    for r, clq in enumerate(cliques):
        for u in clq:
            rows.append(r)
            cols.append(u)
            vals.append(1.0)
    A = csc_matrix((vals, (rows, cols)), shape=(len(cliques), N))
    c = -np.ones(N, dtype=np.float64)

    t_solve0 = time.perf_counter()
    res = milp(
        c=c,
        integrality=np.ones(N, dtype=np.int8),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(A, -np.inf, np.ones(len(cliques), dtype=np.float64)),
        options={"time_limit": float(time_limit)},
    )
    milp_ms = (time.perf_counter() - t_solve0) * 1000.0

    upper_bound: Optional[float] = None
    dual_raw = getattr(res, "mip_dual_bound", None)
    if dual_raw is not None and math.isfinite(float(dual_raw)):
        upper_bound = float(-dual_raw)

    status_code = int(getattr(res, "status", 4))
    extra_base = {
        "scipy_status": status_code,
        "message": str(getattr(res, "message", "")),
        "n_cliques": len(cliques),
        "clique_cover_ms": cc_ms,
        "milp_solve_ms": milp_ms,
    }

    if res.x is not None:
        x_arr = np.asarray(res.x, dtype=np.float64)
        if x_arr.ndim != 1 or x_arr.shape[0] != N or (not np.all(np.isfinite(x_arr))):
            e2e = (time.perf_counter() - t0) * 1000.0
            return SolveResult(
                solver="highs_milp",
                status="error",
                upper_bound=upper_bound,
                verified=False,
                end_to_end_ms=e2e,
                raw_ms=milp_ms,
                budget_ms=time_limit * 1000.0,
                error_reason=f"Invalid HiGHS vector shape/finiteness: shape={x_arr.shape}, expected=({N},)",
                extra=extra_base,
            )

        rounded = np.rint(x_arr)
        int_err = float(np.max(np.abs(x_arr - rounded)))
        if int_err > float(integrality_tol) or float(np.min(rounded)) < 0.0 or float(np.max(rounded)) > 1.0:
            e2e = (time.perf_counter() - t0) * 1000.0
            return SolveResult(
                solver="highs_milp",
                status="error",
                upper_bound=upper_bound,
                verified=False,
                end_to_end_ms=e2e,
                raw_ms=milp_ms,
                budget_ms=time_limit * 1000.0,
                error_reason=f"HiGHS solution violated binary integrality tolerance: max_err={int_err:.3e}",
                extra=extra_base,
            )

        S_int = [i for i, val in enumerate(rounded.tolist()) if val >= 0.5]
        t_v0 = time.perf_counter()
        try:
            sz = verify_independent_set(S_int, adj, N)
            v_ms = (time.perf_counter() - t_v0) * 1000.0
        except ValueError as exc:
            v_ms = (time.perf_counter() - t_v0) * 1000.0
            e2e = (time.perf_counter() - t0) * 1000.0
            return SolveResult(
                solver="highs_milp",
                status="error",
                upper_bound=upper_bound,
                verified=False,
                end_to_end_ms=e2e,
                raw_ms=milp_ms,
                verify_ms=v_ms,
                budget_ms=time_limit * 1000.0,
                error_reason=f"HiGHS returned invalid independent set: {exc}",
                extra=extra_base,
            )

        # ISSUE-023 & ISSUE-033: Certifiable optimality requires BOTH bound consistency (UB >= LB - tol)
        # AND closed integer gap (floor(UB + tol) <= LB)! Contradictory UB < LB - tol is NEVER optimal!
        bounds_consistent = (upper_bound is not None) and (upper_bound >= float(sz) - float(integrality_tol))
        bounds_closed = bounds_consistent and (math.floor(upper_bound + integrality_tol) <= sz)
        trusted_ub: Optional[float] = upper_bound if bounds_consistent else None
        backend_diag: Optional[str] = None
        err_note: Optional[str] = None
        if upper_bound is not None and not bounds_consistent:
            st = "feasible"
            backend_diag = "contradictory_dual_bound_ub_lt_lb"
            err_note = (
                f"Backend reported contradictory dual upper bound UB={upper_bound} < LB={sz} - tol; "
                f"discarded untrusted UB and downgraded to feasible."
            )
        elif status_code == 0 and bounds_closed:
            st = "optimal"
        elif status_code == 0 and not bounds_closed:
            st = "feasible"
            backend_diag = "unclosed_integer_gap"
            err_note = (
                f"Backend reported status=0 but integer bounds are NOT closed "
                f"(LB={sz}, UB={upper_bound}); downgraded from optimal to feasible."
            )
        elif status_code == 1:
            st = "feasible_timeout"
        else:
            st = "feasible"

        e2e = (time.perf_counter() - t0) * 1000.0
        extra_out = {
            **extra_base,
            "bounds_consistent": bounds_consistent,
            "bounds_closed": bounds_closed,
            "integrality_err": int_err,
        }
        if backend_diag is not None:
            extra_out["backend_diagnostic"] = backend_diag
        if upper_bound is not None and not bounds_consistent:
            extra_out["raw_untrusted_upper_bound"] = upper_bound
        return SolveResult(
            solver="highs_milp",
            status=st,
            size=sz,
            lower_bound=sz,
            upper_bound=trusted_ub,
            vertices=gd.map_indices_to_original(S_int),
            verified=True,
            end_to_end_ms=e2e,
            raw_ms=milp_ms,
            verify_ms=v_ms,
            budget_ms=time_limit * 1000.0,
            overrun_ms=max(0.0, milp_ms - time_limit * 1000.0),
            error_reason=err_note,
            extra=extra_out,
        )

    e2e = (time.perf_counter() - t0) * 1000.0
    if status_code == 2:
        st = "infeasible"
    elif status_code == 1:
        st = "no_solution"
    else:
        st = "error"

    return SolveResult(
        solver="highs_milp",
        status=st,
        size=None,
        lower_bound=None,
        upper_bound=upper_bound,
        vertices=None,
        verified=False,
        end_to_end_ms=e2e,
        raw_ms=milp_ms,
        verify_ms=0.0,
        budget_ms=time_limit * 1000.0,
        error_reason=str(getattr(res, "message", f"scipy_status={status_code}")),
        extra=extra_base,
    )


def _sha256_file_local(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_kamis_build_stamp(
    kamis_bin: str,
    repo_dir: str,
    git_commit: str,
    stamp_path: Optional[str] = None,
    compiler_info: Optional[str] = None,
) -> Dict[str, Any]:
    """
    ISSUE-045: Write a deterministic build provenance stamp tying the compiled KaMIS binary
    SHA-256 directly to the checked-out commit and compiler metadata.
    """
    if not os.path.exists(kamis_bin):
        raise FileNotFoundError(f"Cannot stamp missing KaMIS binary: {kamis_bin}")
    st_path = stamp_path or os.path.join(repo_dir, ".kamis_build_provenance.json")
    stamp = {
        "git_commit": str(git_commit).strip(),
        "bin_path": os.path.abspath(kamis_bin),
        "bin_sha256": _sha256_file_local(kamis_bin),
        "compiler_info": compiler_info or "unknown",
        "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(st_path, "w", encoding="utf-8") as f:
        json.dump(stamp, f, indent=2)
    return stamp


def verify_kamis_binary_provenance(
    kamis_bin: str,
    repo_dir: str,
    expected_commit: str,
    stamp_path: Optional[str] = None,
    require_clean_repo: bool = True,
) -> Dict[str, Any]:
    """
    ISSUE-045: Strictly verify that a KaMIS binary exists, its repository HEAD matches
    `expected_commit` (and is clean if required), AND its `.kamis_build_provenance.json` stamp
    matches both `expected_commit` and the binary's current SHA-256 (blocking stale cached binaries
    that happen to sit inside a matching checkout).
    """
    out: Dict[str, Any] = {
        "verified": False,
        "reason": "",
        "expected_commit": str(expected_commit).strip(),
        "actual_commit": None,
        "repo_clean": None,
        "bin_sha256": None,
        "stamp_path": stamp_path or os.path.join(repo_dir, ".kamis_build_provenance.json"),
        "stamp_commit": None,
        "stamp_bin_sha256": None,
        "compiler_info": None,
    }
    if not os.path.exists(kamis_bin):
        out["reason"] = f"binary_missing:{kamis_bin}"
        return out
    out["bin_sha256"] = _sha256_file_local(kamis_bin)

    try:
        r_head = subprocess.run(
            ["git", "-C", repo_dir, "rev-parse", "HEAD"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5, check=False,
        )
    except Exception as exc:
        out["reason"] = f"git_rev_parse_error:{exc}"
        return out
    if r_head.returncode != 0:
        out["reason"] = f"git_rev_parse_failed:{r_head.stderr.strip()}"
        return out
    actual_commit = r_head.stdout.strip()
    out["actual_commit"] = actual_commit
    if actual_commit != out["expected_commit"]:
        out["reason"] = f"commit_mismatch:{actual_commit}!={out['expected_commit']}"
        return out

    if require_clean_repo:
        try:
            r_stat = subprocess.run(
                ["git", "-C", repo_dir, "status", "--porcelain", "--untracked-files=no"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5, check=False,
            )
            is_clean = (r_stat.returncode == 0 and r_stat.stdout.strip() == "")
        except Exception:
            is_clean = False
        out["repo_clean"] = is_clean
        if not is_clean:
            out["reason"] = "dirty_tracked_repo"
            return out

    st_path = out["stamp_path"]
    if not os.path.exists(st_path):
        out["reason"] = "missing_build_provenance_stamp"
        return out
    try:
        with open(st_path, "r", encoding="utf-8") as f:
            stamp = json.load(f)
    except Exception as exc:
        out["reason"] = f"corrupt_build_provenance_stamp:{exc}"
        return out

    out["stamp_commit"] = stamp.get("git_commit")
    out["stamp_bin_sha256"] = stamp.get("bin_sha256")
    out["compiler_info"] = stamp.get("compiler_info")
    if out["stamp_commit"] != out["expected_commit"]:
        out["reason"] = f"stamp_commit_mismatch:{out['stamp_commit']}!={out['expected_commit']}"
        return out
    if out["stamp_bin_sha256"] != out["bin_sha256"]:
        out["reason"] = "stale_binary_cache_sha256_mismatch"
        return out

    out["verified"] = True
    out["reason"] = "ok"
    return out


def run_kamis_redumis(
    G: nx.Graph,
    kamis_bin: Optional[str] = None,
    time_limit: float = 1.0,
    process_timeout_grace: float = 5.0,
    selfloop_policy: str = "error",
) -> SolveResult:
    """Run ReduMIS using an explicit binary, TRW_KAMIS_BIN, or an executable on PATH."""
    if isinstance(time_limit, bool) or not math.isfinite(time_limit) or time_limit <= 0.0:
        raise ValueError("time_limit must be finite and positive.")
    if isinstance(process_timeout_grace, bool) or not math.isfinite(process_timeout_grace) or process_timeout_grace < 0.0:
        raise ValueError("process_timeout_grace must be finite and non-negative.")
    t0 = time.perf_counter()
    configured_bin = kamis_bin if kamis_bin is not None else os.environ.get("TRW_KAMIS_BIN")
    executable = configured_bin or shutil.which("redumis")
    if executable is None or not os.path.isfile(executable):
        return SolveResult(
            solver="kamis_redumis",
            status="skipped",
            end_to_end_ms=(time.perf_counter() - t0) * 1000.0,
            budget_ms=time_limit * 1000.0,
            error_reason="KaMIS ReduMIS binary not found; configure kamis_bin or TRW_KAMIS_BIN.",
        )

    gd = graph_to_directed_edges(G, device=torch.device("cpu"), selfloop_policy=selfloop_policy)
    N = gd.N
    M = gd.n_edges
    adj_sets = gd.adj_sets

    if N == 0:
        return SolveResult(
            solver="kamis_redumis",
            status="optimal",
            size=0,
            lower_bound=0,
            upper_bound=0.0,
            vertices=[],
            verified=True,
            end_to_end_ms=(time.perf_counter() - t0) * 1000.0,
            raw_ms=0.0,
            verify_ms=0.0,
            budget_ms=time_limit * 1000.0,
        )

    with tempfile.TemporaryDirectory(prefix="kamis_run_") as tmpdir:
        metis_path = os.path.join(tmpdir, "in.graph")
        out_path = os.path.join(tmpdir, "out.txt")
        with open(metis_path, "w", encoding="utf-8") as f:
            f.write(f"{N} {M}\n")
            for u in range(N):
                nbrs = sorted(v + 1 for v in adj_sets[u])
                f.write(" ".join(map(str, nbrs)) + "\n")

        hard_timeout = float(time_limit) + float(process_timeout_grace)
        cmd = [os.path.abspath(executable), metis_path, f"--output={out_path}", f"--time_limit={time_limit}"]
        t_proc0 = time.perf_counter()
        timed_out = False
        returncode: Optional[int] = None
        stdout_txt = ""
        stderr_txt = ""
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=hard_timeout, check=False)
            returncode = proc.returncode
            stdout_txt = (proc.stdout or "")[-2000:]
            stderr_txt = (proc.stderr or "")[-2000:]
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            stdout_txt = (exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))[-2000:]
            stderr_txt = (exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""))[-2000:]
        except Exception as exc:
            return SolveResult(
                solver="kamis_redumis",
                status="error",
                end_to_end_ms=(time.perf_counter() - t0) * 1000.0,
                budget_ms=time_limit * 1000.0,
                error_reason=f"Subprocess launch failed: {exc}",
            )
        raw_ms = (time.perf_counter() - t_proc0) * 1000.0

        if not os.path.exists(out_path):
            return SolveResult(
                solver="kamis_redumis",
                status="no_solution" if timed_out else "error",
                end_to_end_ms=(time.perf_counter() - t0) * 1000.0,
                raw_ms=raw_ms,
                budget_ms=time_limit * 1000.0,
                error_reason=f"No output file produced (timed_out={timed_out}, rc={returncode})",
                extra={"returncode": returncode, "timed_out": timed_out, "stdout_tail": stdout_txt, "stderr_tail": stderr_txt},
            )

        if (not timed_out) and (returncode != 0):
            return SolveResult(
                solver="kamis_redumis",
                status="error",
                end_to_end_ms=(time.perf_counter() - t0) * 1000.0,
                raw_ms=raw_ms,
                budget_ms=time_limit * 1000.0,
                error_reason=f"KaMIS exited with non-zero code {returncode}",
                extra={"returncode": returncode, "stdout_tail": stdout_txt, "stderr_tail": stderr_txt},
            )

        with open(out_path, "r", encoding="utf-8") as f:
            raw_lines = [ln.strip() for ln in f if ln.strip() != ""]

        if len(raw_lines) != N or any(tok not in ("0", "1") for tok in raw_lines):
            return SolveResult(
                solver="kamis_redumis",
                status="error",
                end_to_end_ms=(time.perf_counter() - t0) * 1000.0,
                raw_ms=raw_ms,
                budget_ms=time_limit * 1000.0,
                error_reason=f"Invalid KaMIS bitvector output: expected {N} lines of 0/1, got {len(raw_lines)}",
                extra={"returncode": returncode, "timed_out": timed_out},
            )

        S_int = [i for i, tok in enumerate(raw_lines) if tok == "1"]
        t_v0 = time.perf_counter()
        try:
            sz = verify_independent_set(S_int, adj_sets, N)
            v_ms = (time.perf_counter() - t_v0) * 1000.0
        except ValueError as exc:
            return SolveResult(
                solver="kamis_redumis",
                status="error",
                end_to_end_ms=(time.perf_counter() - t0) * 1000.0,
                raw_ms=raw_ms,
                verify_ms=(time.perf_counter() - t_v0) * 1000.0,
                budget_ms=time_limit * 1000.0,
                error_reason=f"KaMIS output failed independent set check: {exc}",
            )

        return SolveResult(
            solver="kamis_redumis",
            status="feasible_timeout" if timed_out else "feasible",
            size=sz,
            lower_bound=sz,
            vertices=gd.map_indices_to_original(S_int),
            verified=True,
            end_to_end_ms=(time.perf_counter() - t0) * 1000.0,
            raw_ms=raw_ms,
            verify_ms=v_ms,
            budget_ms=time_limit * 1000.0,
            overrun_ms=max(0.0, raw_ms - time_limit * 1000.0),
            extra={"returncode": returncode, "timed_out": timed_out},
        )


@torch.no_grad()
def solve_trw_replicas(
    model: TreeReweightedNCBP,
    graph_data: GraphData,
    K: int = 32,
    eta: float = 0.14,
    use_correction: bool = True,
    warm_start: bool = True,
    L_cold: Optional[int] = None,
    L_warm: int = 6,
    decimation: str = "carowei",
    fixed_ratio: float = 0.06,
    run_postprocess: bool = False,
    audit_spectral: bool = False,
    seed: int = 0,
    return_solutions: bool = False,
) -> Dict[str, Any]:
    """
    Decoupled, strictly validated TRW-NCBP / Pure-BP Multi-mu Caro-Wei decoder.
    ISSUE-026: Static graph tensors are validated once at GraphData creation (`validate_static=False`
    inside the decimation loop), and audit capture time is metered separately and excluded from `raw_ms`.
    """
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}")
    if decimation not in ("carowei", "fixed"):
        raise ValueError(f"Unknown decimation mode {decimation!r}; expected 'carowei' or 'fixed'")
    if not (0.0 < eta <= 1.0):
        raise ValueError(f"eta must be in (0, 1], got {eta}")
    if not (0.0 < fixed_ratio <= 1.0):
        raise ValueError(f"fixed_ratio must be in (0, 1], got {fixed_ratio}")

    l_cold_eff = model.num_layers if L_cold is None else int(L_cold)
    l_warm_eff = int(L_warm)
    if l_cold_eff < 1 or l_cold_eff > model.num_layers:
        raise ValueError(f"L_cold must be in [1, {model.num_layers}], got {l_cold_eff}")
    if l_warm_eff < 1 or l_warm_eff > model.num_layers:
        raise ValueError(f"L_warm must be in [1, {model.num_layers}], got {l_warm_eff}")

    N = graph_data.N
    src, dst, rev_idx, tri_norm = graph_data.src, graph_data.dst, graph_data.rev_idx, graph_data.tri_norm
    adj_sets = graph_data.adj_sets
    device = src.device
    validate_static_in_loop = not bool(graph_data.validated)

    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_e2e_start = time.perf_counter()
    t_raw_start = t_e2e_start

    active_sets = [set(range(N)) for _ in range(K)]
    degs_list = [[len(adj_sets[u]) for u in range(N)] for _ in range(K)]
    selected_list: List[List[int]] = [[] for _ in range(K)]
    mu_offsets = torch.linspace(-0.8, 1.8, K, device=device).view(K, 1)
    base_k = int(torch.argmin(mu_offsets.abs()).item())

    first_update_energy_t: Optional[torch.Tensor] = None
    h_state = None
    audit_payload = None
    audit_capture_host_ms = 0.0
    audit_capture_cuda_events: List[Tuple[Any, Any]] = []
    forward_passes = 0

    while any(active_sets):
        # 1. Exact O(|E|) incremental degree <= 1 kernelization
        for k in range(K):
            act = active_sets[k]
            degs = degs_list[k]
            if not act:
                continue
            low_q = [u for u in act if degs[u] <= 1]
            while low_q:
                u = low_q.pop()
                if u not in act:
                    continue
                selected_list[k].append(u)
                to_rem = {u} | (adj_sets[u] & act)
                act -= to_rem
                for r in to_rem:
                    for w in adj_sets[r] & act:
                        degs[w] -= 1
                        if degs[w] <= 1:
                            low_q.append(w)

        if not any(active_sets):
            break

        # 2. Build active mask & forward pass (no static-tensor host syncs inside loop!)
        mask_t = torch.zeros((K, N), dtype=torch.float32, device=device)
        for k in range(K):
            if active_sets[k]:
                mask_t[k, list(active_sets[k])] = 1.0

        use_warm_now = bool(warm_start) and (h_state is not None)
        step_gen = derive_torch_generator(seed, device, "trw_decode_step", forward_passes)
        probs_t, upd_energy, h_out, _h_prev, rho_out, alpha_out, dh_out = model(
            N,
            src,
            dst,
            rev_idx,
            tri_norm,
            active_mask=mask_t,
            mu_offset=mu_offsets,
            init_noise=0.35,
            use_correction=use_correction,
            h_init=h_state if use_warm_now else None,
            num_steps=l_warm_eff if use_warm_now else l_cold_eff,
            return_state=True,
            generator=step_gen,
            validate_static=validate_static_in_loop,
        )
        h_state = h_out
        forward_passes += 1

        if first_update_energy_t is None:
            first_update_energy_t = upd_energy.detach()
            if audit_spectral:
                ev_s = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
                ev_e = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
                t_cap0 = time.perf_counter()
                if ev_s is not None:
                    ev_s.record()
                audit_payload = (
                    mask_t[base_k].detach().clone(),
                    rho_out[base_k].detach().clone() if rho_out is not None else None,
                    alpha_out[base_k].detach().clone() if alpha_out is not None else None,
                    dh_out[base_k].detach().clone() if dh_out is not None else None,
                )
                if ev_e is not None:
                    ev_e.record()
                    audit_capture_cuda_events.append((ev_s, ev_e))
                audit_capture_host_ms += (time.perf_counter() - t_cap0) * 1000.0

        # 3. Masked argsort
        masked_probs = probs_t.masked_fill(mask_t < 0.5, -1.0)
        orders_cpu = torch.argsort(masked_probs, dim=1, descending=True).cpu().numpy()

        # 4. Adaptive decimation
        for k in range(K):
            act = active_sets[k]
            if not act:
                continue
            degs = degs_list[k]
            if decimation == "carowei":
                cw_bound = sum(1.0 / (degs[u] + 1.0) for u in act)
                n_commit = max(1, int(cw_bound * eta))
            else:
                n_commit = max(1, int(len(act) * fixed_ratio))

            committed = 0
            for u_raw in orders_cpu[k]:
                u = int(u_raw)
                if u in act:
                    selected_list[k].append(u)
                    to_rem = {u} | (adj_sets[u] & act)
                    act -= to_rem
                    for r in to_rem:
                        for w in adj_sets[r] & act:
                            degs[w] -= 1
                    committed += 1
                    if committed >= n_commit:
                        break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    audit_capture_cuda_ms = sum(float(s.elapsed_time(e)) for s, e in audit_capture_cuda_events)
    audit_capture_ms = audit_capture_cuda_ms if device.type == "cuda" and audit_capture_cuda_events else audit_capture_host_ms
    raw_ms = max(0.0, (time.perf_counter() - t_raw_start) * 1000.0 - audit_capture_ms)
    timing_protocol = "clean_no_audit" if not audit_spectral else "single_pass_with_audit_capture"
    first_update_energy = float(first_update_energy_t.item()) if first_update_energy_t is not None else None

    # Strict non-assert verification of all raw replica solutions
    t_v0 = time.perf_counter()
    for S in selected_list:
        verify_independent_set(S, adj_sets, N)
    verify_ms = (time.perf_counter() - t_v0) * 1000.0

    best_raw_S = max(selected_list, key=len)
    raw_best = len(best_raw_S)

    # Optional 2-Opt post-processing (decoupled from raw decoding!)
    post_ms = 0.0
    opt_sols: Optional[List[List[int]]] = None
    best_opt_S: Optional[List[int]] = None
    opt_best: Optional[int] = None
    if run_postprocess:
        t_p0 = time.perf_counter()
        unique_sols = [sorted(s) for s in {frozenset(S) for S in selected_list}]
        opt_sols = []
        for S_u in unique_sols:
            S_opt, _, _, _, _ = local_search_2opt(S_u, adj_sets, N)
            opt_sols.append(S_opt)
        post_ms = (time.perf_counter() - t_p0) * 1000.0
        best_opt_S = max(opt_sols, key=len)
        opt_best = len(best_opt_S)

    # Optional residual-certified interior active-edge Theorem 2 audit (strictly outside raw_ms)
    t_a0 = time.perf_counter()
    if audit_spectral:
        mu_eval = float(model.base_mu.item() + mu_offsets[base_k, 0].item())
        if audit_payload is None:
            audit_res = AuditResult(
                status="no_active_edges",
                spectral_radius=None,
                n_active_nodes=0,
                n_active_directed_edges=0,
                mu_val=mu_eval,
                replica_index=base_k,
                detail="Graph fully solved by initial degree<=1 kernelization before any neural step.",
            )
        else:
            mask_k, rho_k, alpha_k, dh_k = audit_payload
            if rho_k is None:
                audit_res = AuditResult(
                    status="no_active_edges",
                    spectral_radius=None,
                    mu_val=mu_eval,
                    replica_index=base_k,
                    detail="Graph has zero edges.",
                )
            else:
                audit_res = audit_theorem2_equilibrium_spectral_radius(
                    N=N,
                    src=src,
                    dst=dst,
                    rev_idx=rev_idx,
                    rho_vec=rho_k,
                    alpha_vec=alpha_k,
                    delta_h_vec=dh_k,
                    mu_val=mu_eval,
                    active_node_mask=mask_k,
                    replica_index=base_k,
                    seed=seed,
                )
    else:
        audit_res = AuditResult(status="not_run", spectral_radius=None, replica_index=base_k)
    audit_ms = audit_capture_ms + (time.perf_counter() - t_a0) * 1000.0

    e2e_ms = (time.perf_counter() - t_e2e_start) * 1000.0

    raw_result = SolveResult(
        solver="trw_ncbp_raw" if use_correction else "pure_bp_raw",
        status="feasible",
        size=raw_best,
        lower_bound=raw_best,
        vertices=graph_data.map_indices_to_original(sorted(best_raw_S)),
        verified=True,
        end_to_end_ms=e2e_ms,
        raw_ms=raw_ms,
        postprocess_ms=post_ms,
        verify_ms=verify_ms,
        audit_ms=audit_ms,
        extra={
            "warm_start": bool(warm_start),
            "L_cold": l_cold_eff,
            "L_warm": l_warm_eff,
            "K": int(K),
            "decimation": decimation,
            "forward_passes": forward_passes,
            "final_layer_update_energy": first_update_energy,
        },
    )

    out: Dict[str, Any] = {
        "raw_result": raw_result,
        "raw_best": raw_best,
        "opt_best": opt_best,
        "final_layer_update_energy": first_update_energy,
        "audit": audit_res,
        "forward_passes": forward_passes,
        "warm_start": bool(warm_start),
        "L_cold": l_cold_eff,
        "L_warm": l_warm_eff,
        "raw_ms": raw_ms,
        "postprocess_ms": post_ms,
        "verify_ms": verify_ms,
        "audit_ms": audit_ms,
        "audit_capture_ms": audit_capture_ms,
        "audit_capture_host_ms": audit_capture_host_ms,
        "audit_capture_cuda_ms": audit_capture_cuda_ms,
        "timing_protocol": timing_protocol,
        "end_to_end_ms": e2e_ms,
    }
    if run_postprocess and best_opt_S is not None:
        out["postprocess_result"] = SolveResult(
            solver="trw_ncbp_2opt" if use_correction else "pure_bp_2opt",
            status="feasible",
            size=opt_best,
            lower_bound=opt_best,
            vertices=graph_data.map_indices_to_original(sorted(best_opt_S)),
            verified=True,
            end_to_end_ms=e2e_ms,
            raw_ms=raw_ms,
            postprocess_ms=post_ms,
            verify_ms=verify_ms,
            audit_ms=audit_ms,
        )
    if return_solutions:
        out["raw_solutions_int"] = [sorted(S) for S in selected_list]
        out["opt_solutions_int"] = opt_sols
    return out
