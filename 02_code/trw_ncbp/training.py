"""
Label-free empirical elite-solution training pool & Warm-Start trajectory trainer
with independent ablation switches, isolated RNG streams, empty-residual-graph guards,
and non-finite gradient protection (ISSUE-008, ISSUE-010, ISSUE-011).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F

from .graphs import (
    derive_np_rng,
    derive_seed,
    derive_torch_generator,
    generate_rb_inspired,
    graph_to_directed_edges,
)
from .model import TreeReweightedNCBP
from .solvers import multistart_greedy_2opt, solve_trw_replicas, verify_independent_set
from .types import GraphData

logger = logging.getLogger(__name__)


@dataclass
class TrainingItem:
    graph_id: str
    graph_data: GraphData
    empirical_marginal: torch.Tensor  # shape (N,), empirical frequency over deduplicated elite pool
    elites: List[List[int]]  # deduplicated elite solutions (sorted vertex indices)
    elite_best_size: int


def build_empirical_elite_pool(
    n_graphs: int = 96,
    teacher_K: int = 24,
    L_cold: int = 12,
    base_seed: int = 42,
    elite_slack: int = 1,
    deduplicate_elites: bool = True,
    device: Optional[torch.device] = None,
) -> List[TrainingItem]:
    """
    Build the label-free empirical elite-solution training pool on small synthetic clustered graphs.

    ISSUE-008 & ISSUE-010 fixes:
      - Graph generation uses isolated per-graph RNG streams independent of `teacher_K`!
        Changing `teacher_K` never alters which training graphs are generated.
      - Both teacher sources (Pure-BP+2Opt and MS-Greedy+2Opt) are merged under a single
        explicit deduplication policy (`deduplicate_elites=True` by default, weighting each
        unique elite solution equally).
    """
    if device is None:
        device = torch.device("cpu")
    bp_ref = TreeReweightedNCBP(num_layers=L_cold).to(device).eval()
    train_data: List[TrainingItem] = []

    for i in range(int(n_graphs)):
        # Isolated graph-generation stream: strictly independent of teacher_K!
        g_seed = derive_seed(base_seed, "train_graph", i)
        g_rng = np.random.default_rng(g_seed)
        if i % 2 == 0:
            radius = float(g_rng.uniform(0.16, 0.22))
            G = nx.random_geometric_graph(160, radius, seed=g_seed)
            gid = f"train_rgg160_{i:03d}"
        else:
            n_pairs = int(g_rng.integers(70, 88))
            p_cross = float(g_rng.uniform(0.32, 0.42))
            G = generate_rb_inspired(n_cliques=16, k=10, num_pairs=n_pairs, p_cross=p_cross, rng=g_rng)
            gid = f"train_rbinsp160_{i:03d}"

        gd = graph_to_directed_edges(G, device=device)
        t_seed = derive_seed(base_seed, "train_teacher", i, teacher_K)

        bp_out = solve_trw_replicas(
            bp_ref,
            gd,
            K=teacher_K,
            use_correction=False,
            warm_start=True,
            L_cold=L_cold,
            L_warm=min(6, L_cold),
            run_postprocess=True,
            audit_spectral=False,
            seed=t_seed,
            return_solutions=True,
        )
        ms_res = multistart_greedy_2opt(
            gd.adj_sets,
            gd.N,
            K=teacher_K,
            seed=t_seed + 1,
            return_solutions=True,
        )

        bp_sols = bp_out["opt_solutions_int"] or []
        ms_sols = ms_res.extra.get("solutions_int", [])
        all_sols = bp_sols + ms_sols
        global_best = max(len(S) for S in all_sols)
        filtered = [sorted(S) for S in all_sols if len(S) >= global_best - int(elite_slack)]

        if deduplicate_elites:
            elites = sorted({tuple(S) for S in filtered})
            elites_list = [list(S) for S in elites]
        else:
            elites_list = filtered

        for S in elites_list:
            verify_independent_set(S, gd.adj_sets, gd.N)

        emp_marg = np.zeros(gd.N, dtype=np.float32)
        for S in elites_list:
            for u in S:
                emp_marg[u] += 1.0
        emp_marg /= float(len(elites_list))

        train_data.append(
            TrainingItem(
                graph_id=gid,
                graph_data=gd,
                empirical_marginal=torch.tensor(emp_marg, dtype=torch.float32, device=device),
                elites=elites_list,
                elite_best_size=global_best,
            )
        )

    return train_data


def pack_training_batch(
    items: Sequence[TrainingItem],
    rng: np.random.Generator,
    device: torch.device,
) -> Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    """
    Pack a mini-batch of TrainingItems into a single disjoint-union graph with one-step random-peeling
    feasible completion targets (`mask1_b`, `y1_b`).
    """
    src_all, dst_all, rev_all, tri_all = [], [], [], []
    y0_all, mask1_all, y1_all = [], [], []
    graph_ids: List[str] = []
    n_off, e_off = 0, 0

    for item in items:
        gd = item.graph_data
        N = gd.N
        graph_ids.append(item.graph_id)

        src_all.append(gd.src.to(device) + n_off)
        dst_all.append(gd.dst.to(device) + n_off)
        rev_all.append(gd.rev_idx.to(device) + e_off)
        tri_all.append(gd.tri_norm.to(device))
        y0_all.append(item.empirical_marginal.to(device))

        S_pick = list(item.elites[int(rng.integers(0, len(item.elites)))])
        rng.shuffle(S_pick)
        m1 = np.ones(N, dtype=np.float32)
        y1 = np.full(N, 0.05, dtype=np.float32)

        if len(S_pick) > 0:
            peel_frac = float(rng.uniform(0.15, 0.45))
            n_peel = max(1, int(len(S_pick) * peel_frac))
            for u in S_pick[:n_peel]:
                m1[u] = 0.0
                for nb in gd.adj_sets[u]:
                    m1[nb] = 0.0
            for u in S_pick[n_peel:]:
                if m1[u] > 0.5:
                    y1[u] = 0.95

        mask1_all.append(torch.tensor(m1, dtype=torch.float32, device=device))
        y1_all.append(torch.tensor(y1, dtype=torch.float32, device=device))

        n_off += N
        e_off += gd.src.numel()

    if e_off == 0:
        empty_long = torch.zeros(0, dtype=torch.long, device=device)
        empty_float = torch.zeros(0, dtype=torch.float32, device=device)
        src_b, dst_b, rev_b, tri_b = empty_long, empty_long, empty_long, empty_float
    else:
        src_b = torch.cat(src_all)
        dst_b = torch.cat(dst_all)
        rev_b = torch.cat(rev_all)
        tri_b = torch.cat(tri_all)

    y0_b = torch.cat(y0_all) if y0_all else torch.zeros(0, dtype=torch.float32, device=device)
    mask1_b = (torch.cat(mask1_all) if mask1_all else torch.zeros(0, dtype=torch.float32, device=device)).unsqueeze(0)
    y1_b = torch.cat(y1_all) if y1_all else torch.zeros(0, dtype=torch.float32, device=device)

    return n_off, src_b, dst_b, rev_b, tri_b, y0_b, mask1_b, y1_b, graph_ids


def train_trw_model(
    train_data: Sequence[TrainingItem],
    seed: int = 42,
    num_layers: int = 12,
    hidden_dim: int = 24,
    base_mu: float = 2.2,
    epochs: int = 75,
    batch_size: int = 16,
    lr: float = 4e-3,
    use_gate: bool = True,
    use_rho: bool = True,
    use_learned_alpha: bool = True,
    use_delta_h: bool = True,
    loss_mode: str = "elite_bce",
    use_residual_loss: bool = True,
    use_osc_reg: bool = True,
    warm_start_train: bool = True,
    warm_train_steps: Sequence[int] = (4, 6, 8),
    qubo_gamma_start: float = 0.25,
    qubo_gamma_end: float = 2.0,
    device: Optional[torch.device] = None,
) -> Tuple[TreeReweightedNCBP, Dict[str, Any]]:
    """
    Train TRW-NCBP with independent ablation switches and strict numerical/contract guards.

    ISSUE-010 & ISSUE-011 fixes:
      - Independent switches for `use_gate`, `use_rho`, `use_learned_alpha`, `use_delta_h`,
        `loss_mode` ("elite_bce" | "qubo"), `use_residual_loss`, `use_osc_reg`, `warm_start_train`.
      - Empty residual active mask (`not act_idx.any()`) skips residual BCE instead of producing NaN.
      - Pure edgeless / zero-grad batches are detected cleanly before `.backward()` and skipped.
      - Checks finite outputs and loss; uses `clip_grad_norm_(..., error_if_nonfinite=True)` so
        non-finite batches NEVER step the optimizer, logging exact (epoch, batch_idx, graph_ids, seed).
    """
    if loss_mode not in ("elite_bce", "gibbs_osc", "qubo"):
        raise ValueError(f"Unknown loss_mode {loss_mode!r}; expected 'elite_bce', 'gibbs_osc', or 'qubo'")
    # ISSUE-027: Explicit loss-switch support matrix (never silently ignore unsupported switches!)
    if loss_mode == "qubo" and use_residual_loss:
        raise ValueError(
            "Unsupported switch combination: loss_mode='qubo' does not define residual subgraph BCE; "
            "pass use_residual_loss=False explicitly."
        )
    if epochs < 1 or batch_size < 1:
        raise ValueError(f"epochs and batch_size must be >= 1, got epochs={epochs}, batch_size={batch_size}")
    if len(train_data) == 0:
        raise ValueError("train_data must be non-empty")

    if device is None:
        device = torch.device("cpu")

    rng = derive_np_rng(seed, "train_loop")
    init_gen = derive_torch_generator(seed, torch.device("cpu"), "model_init")

    # Deterministic parameter initialization isolated from global torch RNG
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(derive_seed(seed, "model_init"))
        model = TreeReweightedNCBP(
            num_layers=num_layers,
            hidden_dim=hidden_dim,
            base_mu=base_mu,
            use_gate=use_gate,
            use_rho=use_rho,
            use_learned_alpha=use_learned_alpha,
            use_delta_h=use_delta_h,
        ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-4)

    t0 = time.perf_counter()
    skipped_batches: List[Dict[str, Any]] = []
    empty_residual_skips = 0
    steps_applied = 0
    final_loss: Optional[float] = None

    valid_ws_steps = [int(s) for s in warm_train_steps if 1 <= int(s) <= num_layers]
    if not valid_ws_steps:
        valid_ws_steps = [num_layers]

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_steps = 0
        perm = rng.permutation(len(train_data))
        # Per-undirected-edge QUBO penalty coefficient (for hard feasibility at end of annealing,
        # effective penalty per undirected edge is gamma_qubo > 1.0 when loss = -sum p_i + gamma_qubo * sum_{e=(u,v)} p_u p_v).
        gamma_qubo = qubo_gamma_start + (qubo_gamma_end - qubo_gamma_start) * (epoch / float(epochs))

        for batch_idx, start in enumerate(range(0, len(train_data), batch_size)):
            batch_items = [train_data[int(i)] for i in perm[start : start + batch_size]]
            N_b, src_b, dst_b, rev_b, tri_b, y0_b, mask1_b, y1_b, gids = pack_training_batch(
                batch_items, rng=rng, device=device
            )
            if N_b == 0:
                skipped_batches.append({
                    "epoch": epoch, "batch_idx": batch_idx, "graph_ids": gids, "seed": seed, "reason": "empty_batch"
                })
                continue

            optimizer.zero_grad()
            step_gen0 = derive_torch_generator(seed, device, "train_fwd0", epoch, batch_idx)
            probs_0, osc_0, h0_out, _, _, _, _ = model(
                N_b, src_b, dst_b, rev_b, tri_b,
                init_noise=0.1, use_correction=True, return_state=True, generator=step_gen0,
            )

            if not (torch.isfinite(probs_0).all() and torch.isfinite(osc_0)):
                skipped_batches.append({
                    "epoch": epoch, "batch_idx": batch_idx, "graph_ids": gids, "seed": seed, "reason": "nonfinite_forward0"
                })
                logger.warning("Non-finite forward0 at epoch=%d batch=%d graphs=%s seed=%d", epoch, batch_idx, gids, seed)
                continue

            p0 = probs_0.squeeze(0).clamp(1e-5, 1.0 - 1e-5)

            if loss_mode == "qubo":
                # Each undirected edge appears twice in (src_b, dst_b), so * 0.5 yields sum_{undirected {u,v}} p_u p_v.
                edge_pen = (p0[src_b] * p0[dst_b]).sum() * 0.5 if src_b.numel() > 0 else torch.tensor(0.0, device=device)
                loss = (-p0.sum() + gamma_qubo * edge_pen) / float(N_b)
                if use_osc_reg:
                    loss = loss + 0.05 * osc_0
            else:
                loss_bce0 = F.binary_cross_entropy(p0, y0_b)
                loss = loss_bce0
                osc_1 = torch.tensor(0.0, device=device)

                if use_residual_loss:
                    act_idx = mask1_b.squeeze(0) > 0.5
                    if bool(act_idx.any().item()):
                        step_gen1 = derive_torch_generator(seed, device, "train_fwd1", epoch, batch_idx)
                        if warm_start_train and (h0_out is not None) and (rng.random() < 0.70):
                            ws_steps = int(valid_ws_steps[int(rng.integers(0, len(valid_ws_steps)))])
                            probs_1, osc_1 = model(
                                N_b, src_b, dst_b, rev_b, tri_b,
                                active_mask=mask1_b, init_noise=0.1, use_correction=True,
                                h_init=h0_out.detach(), num_steps=ws_steps, generator=step_gen1,
                            )
                        else:
                            probs_1, osc_1 = model(
                                N_b, src_b, dst_b, rev_b, tri_b,
                                active_mask=mask1_b, init_noise=0.1, use_correction=True,
                                generator=step_gen1,
                            )
                        if not (torch.isfinite(probs_1).all() and torch.isfinite(osc_1)):
                            skipped_batches.append({
                                "epoch": epoch, "batch_idx": batch_idx, "graph_ids": gids, "seed": seed, "reason": "nonfinite_forward1"
                            })
                            continue
                        loss_bce1 = F.binary_cross_entropy(
                            probs_1.squeeze(0)[act_idx].clamp(1e-5, 1.0 - 1e-5),
                            y1_b[act_idx],
                        )
                        loss = loss + 0.6 * loss_bce1
                    else:
                        empty_residual_skips += 1

                if use_osc_reg:
                    loss = loss + 0.05 * (osc_0 + osc_1)

            if not torch.isfinite(loss):
                skipped_batches.append({
                    "epoch": epoch, "batch_idx": batch_idx, "graph_ids": gids, "seed": seed, "reason": "nonfinite_loss"
                })
                logger.warning("Non-finite loss at epoch=%d batch=%d graphs=%s seed=%d", epoch, batch_idx, gids, seed)
                continue

            if not loss.requires_grad:
                # Happens cleanly on pure edgeless gated batches (zero edges => parameters unused)
                skipped_batches.append({
                    "epoch": epoch, "batch_idx": batch_idx, "graph_ids": gids, "seed": seed, "reason": "no_grad_graph_e.g._edgeless_batch"
                })
                continue

            loss.backward()
            try:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5, error_if_nonfinite=True)
            except RuntimeError as exc:
                optimizer.zero_grad()
                skipped_batches.append({
                    "epoch": epoch, "batch_idx": batch_idx, "graph_ids": gids, "seed": seed, "reason": f"nonfinite_grad:{exc}"
                })
                logger.warning("Non-finite grad at epoch=%d batch=%d graphs=%s seed=%d", epoch, batch_idx, gids, seed)
                continue

            optimizer.step()
            steps_applied += 1
            epoch_steps += 1
            final_loss = float(loss.item())

        if epoch_steps > 0:
            scheduler.step()

    model.eval()
    info = {
        "elapsed_s": time.perf_counter() - t0,
        "seed": seed,
        "steps_applied": steps_applied,
        "empty_residual_skips": empty_residual_skips,
        "skipped_batches": skipped_batches,
        "final_loss": final_loss,
        "switches": {
            "use_gate": use_gate,
            "use_rho": use_rho,
            "use_learned_alpha": use_learned_alpha,
            "use_delta_h": use_delta_h,
            "loss_mode": loss_mode,
            "use_residual_loss": use_residual_loss,
            "use_osc_reg": use_osc_reg,
            "warm_start_train": warm_start_train,
        },
    }
    return model, info
