"""External neural and quadratic MIS baselines for the Neurocomputing study.

Implements:
  1. Pure-PyTorch exact inference for X2GNN (`GINCrossGATResEval`, Acikalin et al., ICLR 2025),
     loading official pretrained checkpoints (`rb200-300.pt`, `er750.pt`) with `strict=True`
     and zero dependency on PyTorch Geometric, Numba, or W&B.
  2. Official Appendix E.1 DIMACS hyperparameter runner for pCQO-MIS (Alkhouri et al., ICML 2025)
     in FP32 PyTorch with strict wall-clock budget enforcement and exact maximality verification.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from time import perf_counter
from typing import Any

import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cor_baselines import maximal_rows
from .solvers import verify_independent_set


# Official DIMACS hyperparameters from Alkhouri et al. (ICML 2025), Appendix E.1.
# Note: batch_size=256 follows the official public repository's SATLIB configuration,
# as Appendix E.1 does not specify a separate batch size for DIMACS.
PCQO_DIMACS: dict[str, float | int] = {
    "learning_rate": 0.01,
    "momentum": 0.3,
    "edge_penalty": 500.0,
    "clique_reward": 1.0,
    "batch_size": 256,
    "steps_per_batch": 500,
    "sampling_std": 2.25,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _LayerNormNoBias(nn.Module):
    """Exact match to X2GNN's `LayerNorm(ndim, bias=False)`."""

    def __init__(self, ndim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, None, 1e-5)


class _PureGINConv(nn.Module):
    """Exact pure-PyTorch equivalent of PyG `GINConv(nn, train_eps=True)`."""

    def __init__(self, dim_h: int) -> None:
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.nn = nn.Sequential(
            nn.Linear(dim_h, dim_h),
            _LayerNormNoBias(dim_h),
            nn.ReLU(),
            nn.Linear(dim_h, dim_h),
            _LayerNormNoBias(dim_h),
            nn.ReLU(),
        )

    def forward(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        agg = torch.zeros_like(h)
        if src.numel() > 0:
            agg.index_add_(0, dst, h[src])
        return self.nn((1.0 + self.eps) * h + agg)


class _PureGATv2PairConv(nn.Module):
    """Exact pure-PyTorch equivalent of PyG `GATv2Conv(dim_h, dim_h, heads=1)`.

    Matches PyG defaults: `heads=1`, `negative_slope=0.2`, `add_self_loops=True`,
    `share_weights=False`, `bias=True`.
    """

    def __init__(self, dim_h: int, negative_slope: float = 0.2) -> None:
        super().__init__()
        self.dim_h = dim_h
        self.negative_slope = negative_slope
        self.lin_l = nn.Linear(dim_h, dim_h, bias=True)
        self.lin_r = nn.Linear(dim_h, dim_h, bias=True)
        self.att = nn.Parameter(torch.empty(1, 1, dim_h))
        self.bias = nn.Parameter(torch.zeros(dim_h))

    def forward_pairs(self, x: torch.Tensor, twin_idx: torch.Tensor) -> torch.Tensor:
        """Fast exact forward for `undirected_pair` cross-edges (each node has {self, twin})."""
        x_l = self.lin_l(x)
        x_r = self.lin_r(x)
        att = self.att.view(1, self.dim_h)
        e_self = (F.leaky_relu(x_l + x_r, self.negative_slope) * att).sum(dim=-1)
        x_l_twin = x_l[twin_idx]
        e_twin = (F.leaky_relu(x_l_twin + x_r, self.negative_slope) * att).sum(dim=-1)
        # Numerically stable 2-element softmax over [self, twin]
        scores = torch.stack((e_self, e_twin), dim=-1)
        alphas = F.softmax(scores, dim=-1)
        out = alphas[:, 0:1] * x_l + alphas[:, 1:2] * x_l_twin + self.bias
        return out

    def forward_edges(self, x: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        """General sparse-edge reference forward with self-loops (for unit-test verification)."""
        n = x.size(0)
        self_idx = torch.arange(n, device=x.device, dtype=torch.long)
        all_src = torch.cat((src, self_idx), dim=0)
        all_dst = torch.cat((dst, self_idx), dim=0)
        x_l = self.lin_l(x)
        x_r = self.lin_r(x)
        att = self.att.view(1, self.dim_h)
        e = (F.leaky_relu(x_l[all_src] + x_r[all_dst], self.negative_slope) * att).sum(dim=-1)
        # Numerically stable segment softmax grouped by all_dst
        max_per_dst = torch.full((n,), float("-inf"), device=x.device, dtype=e.dtype)
        max_per_dst.scatter_reduce_(0, all_dst, e, reduce="amax", include_self=True)
        exp_e = torch.exp(e - max_per_dst[all_dst])
        sum_exp = torch.zeros((n,), device=x.device, dtype=e.dtype)
        sum_exp.index_add_(0, all_dst, exp_e)
        alpha = exp_e / sum_exp[all_dst].clamp_min(1e-12)
        out = torch.zeros_like(x_l)
        out.index_add_(0, all_dst, x_l[all_src] * alpha.unsqueeze(-1))
        return out + self.bias


class PureX2GNNEval(nn.Module):
    """Exact pure-PyTorch replica of upstream `GINCrossGATResEval` (Acikalin et al., ICLR 2025)."""

    def __init__(self, dim_h: int = 64, n_layer: int = 4, layer_recurrence: int = 2) -> None:
        super().__init__()
        self.dim_h = dim_h
        self.n_layer = n_layer
        self.layer_recurrence = layer_recurrence
        self.wte = nn.Embedding(2, dim_h)
        self.conv = nn.ModuleList([_PureGINConv(dim_h) for _ in range(n_layer)])
        self.conv2 = nn.ModuleList([_PureGATv2PairConv(dim_h) for _ in range(n_layer)])
        self.batch_norms = nn.ModuleList([_LayerNormNoBias(dim_h) for _ in range(n_layer)])
        self.lin1 = nn.Linear(dim_h * n_layer, dim_h)
        self.lin2 = nn.Linear(dim_h, 2)

    def step(
        self,
        h: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        twin_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        for _ in range(self.layer_recurrence):
            hidden = []
            for idx in range(self.n_layer):
                h = h + self.conv[idx](h, src, dst)
                h = h + self.conv2[idx].forward_pairs(self.batch_norms[idx](h), twin_idx)
                hidden.append(h)
            h = self.lin1(torch.cat(hidden, dim=1)).relu()
        logits = self.lin2(h)
        y = F.softmax(logits, dim=1)
        return h, y


def load_x2gnn_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[PureX2GNNEval, str]:
    """Load an official X2GNN pretrained checkpoint with `strict=True` and return (model, sha256)."""
    digest = sha256_file(ckpt_path)
    model = PureX2GNNEval(dim_h=64, n_layer=4, layer_recurrence=2).to(device)
    state = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, digest


def refine_mis_vector_upstream(
    outputs: torch.Tensor,
    probs: torch.Tensor,
    edge_u: torch.Tensor,
    edge_v: torch.Tensor,
) -> torch.Tensor:
    """Exact port of upstream `x2gnn/mis/utils.py::refine_mis_vector` (in-place on copy)."""
    out = outputs.clone()
    if edge_u.numel() == 0:
        return out
    mask = (out[edge_u] + out[edge_v]) == 2
    if mask.any():
        prob_a = probs[edge_u[mask], 1]
        prob_b = probs[edge_v[mask], 1]
        change_a = prob_a < prob_b
        change_b = ~change_a
        outputs2 = torch.zeros_like(out)
        outputs2[edge_u[mask][change_a]] = 1
        outputs2[edge_v[mask][change_b]] = 1
        mask2 = (outputs2[edge_u] + outputs2[edge_v]) == 2
        if mask2.any():
            prob_a2 = probs[edge_u[mask2], 1]
            prob_b2 = probs[edge_v[mask2], 1]
            change_a2 = prob_a2 > prob_b2
            change_b2 = ~change_a2
            out[edge_u[mask2][change_a2]] = 0
            out[edge_v[mask2][change_b2]] = 0

        mask3 = (out[edge_u] + out[edge_v]) == 2
        if mask3.any():
            prob_a3 = probs[edge_u[mask3], 1]
            prob_b3 = probs[edge_v[mask3], 1]
            change_a3 = prob_a3 < prob_b3
            change_b3 = ~change_a3
            out[edge_u[mask3][change_a3]] = 0
            out[edge_v[mask3][change_b3]] = 0
    return out


@torch.inference_mode()
def solve_x2gnn(
    model: PureX2GNNEval,
    graph: nx.Graph,
    *,
    k2: int = 8,
    R: int = 64,
    target: float = 0.5,
    seed: int = 42,
    device: torch.device,
) -> dict[str, Any]:
    """Run official X2GNN (`GINCrossGATResEval`, `undirected_pair`) inference on one graph.

    Only strictly conflict-free independent sets are accepted into `size`/`vertices`.
    """
    if k2 < 2 or k2 % 2 != 0:
        raise ValueError(f"k2 must be an even integer >= 2, got {k2}")
    if R < 1:
        raise ValueError(f"R must be >= 1, got {R}")

    n = len(graph)
    if n == 0:
        return {
            "vertices": [],
            "size": 0,
            "feasible": True,
            "raw_feasible_copies": k2 * R,
            "total_copies_evaluated": k2 * R,
            "elapsed_ms": 0.0,
            "peak_vram_mb": 0.0 if device.type == "cuda" else None,
        }

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = perf_counter()

    edges = list(graph.edges())
    if edges:
        u_base = torch.tensor([u for u, _ in edges] + [v for _, v in edges], dtype=torch.long, device=device)
        v_base = torch.tensor([v for _, v in edges] + [u for u, _ in edges], dtype=torch.long, device=device)
        offsets = (torch.arange(k2, device=device, dtype=torch.long) * n).unsqueeze(1)
        src = (u_base.unsqueeze(0) + offsets).reshape(-1)
        dst = (v_base.unsqueeze(0) + offsets).reshape(-1)
    else:
        src = torch.zeros(0, dtype=torch.long, device=device)
        dst = torch.zeros(0, dtype=torch.long, device=device)

    # Build twin_idx for `undirected_pair`: copy 2p <-> copy 2p+1
    copy_ids = torch.arange(k2, device=device, dtype=torch.long)
    twin_copy = copy_ids ^ 1
    node_ids = torch.arange(n, device=device, dtype=torch.long)
    twin_idx = (twin_copy.unsqueeze(1) * n + node_ids.unsqueeze(0)).reshape(-1)

    total_nodes = k2 * n
    gen = torch.Generator(device=device).manual_seed(int(seed))
    y = torch.full((total_nodes, 2), 0.5, dtype=torch.float32, device=device)
    n_init = int(total_nodes * 0.05)
    if n_init > 0:
        perm = torch.randperm(total_nodes, generator=gen, device=device)
        init_idx = perm[:n_init]
        y[init_idx, 0] = 1.0
        y[init_idx, 1] = 0.0

    h = y @ model.wte.weight
    drop_prob = float(1.0 - target)
    all_zero = torch.tensor([1.0, 0.0], device=device, dtype=torch.float32).view(1, 2)

    best_size = -1
    best_mask_cpu: torch.Tensor | None = None
    raw_feasible_copies = 0
    total_copies = k2 * R

    # Pre-split undirected base edges once for per-copy conflict verification
    if edges:
        eu_base = torch.tensor([u for u, _ in edges], dtype=torch.long, device=device)
        ev_base = torch.tensor([v for _, v in edges], dtype=torch.long, device=device)
    else:
        eu_base = torch.zeros(0, dtype=torch.long, device=device)
        ev_base = torch.zeros(0, dtype=torch.long, device=device)

    for _ in range(R):
        h, y = model.step(h, src, dst, twin_idx)
        raw_bin = torch.argmax(y, dim=-1)
        refined = refine_mis_vector_upstream(raw_bin, y, src, dst)
        refined_2d = refined.view(k2, n)

        if eu_base.numel() > 0:
            conflicts = ((refined_2d[:, eu_base] + refined_2d[:, ev_base]) == 2).any(dim=1)
            feas_mask = ~conflicts
        else:
            feas_mask = torch.ones(k2, dtype=torch.bool, device=device)

        raw_feasible_copies += int(feas_mask.sum().item())
        if feas_mask.any():
            sizes = refined_2d.sum(dim=1).masked_fill(~feas_mask, -1)
            val, idx = sizes.max(dim=0)
            val_int = int(val.item())
            if val_int > best_size:
                best_size = val_int
                best_mask_cpu = refined_2d[int(idx.item())].detach().cpu()

        # Upstream drop_and_normalize for next recurrence step
        drop_mask = (torch.rand(total_nodes, generator=gen, device=device) < drop_prob).unsqueeze(1)
        y_drop = torch.where(drop_mask, all_zero, y)
        h = y_drop @ model.wte.weight

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_mb: float | None = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
    else:
        peak_vram_mb = None

    adjacency = [set(graph[u]) for u in range(n)]
    if best_mask_cpu is not None:
        vertices = sorted(best_mask_cpu.nonzero(as_tuple=True)[0].tolist())
        verified_size = verify_independent_set(vertices, adjacency, n)
        feasible = True
    else:
        vertices = None
        verified_size = None
        feasible = False

    elapsed_ms = (perf_counter() - t0) * 1000.0
    return {
        "vertices": vertices,
        "size": verified_size,
        "feasible": feasible,
        "raw_feasible_copies": raw_feasible_copies,
        "total_copies_evaluated": total_copies,
        "elapsed_ms": elapsed_ms,
        "peak_vram_mb": peak_vram_mb,
    }


@torch.inference_mode()
def solve_pcqo_budget(
    graph: nx.Graph,
    params: dict[str, float | int],
    *,
    time_budget_s: float,
    max_batches: int | None = None,
    seed: int = 42,
    device: torch.device,
) -> dict[str, Any]:
    """Run FP32 PyTorch pCQO-MIS with strict wall-clock budget enforcement.

    No batch candidate committed after `time_budget_s` is accepted.
    """
    if time_budget_s <= 0:
        raise ValueError(f"time_budget_s must be positive, got {time_budget_s}")
    if max_batches is not None and max_batches <= 0:
        raise ValueError(f"max_batches must be positive or None, got {max_batches}")

    n = len(graph)
    if n == 0:
        return {
            "vertices": [],
            "size": 0,
            "feasible": True,
            "batches_completed": 0,
            "elapsed_ms": 0.0,
            "peak_vram_mb": 0.0 if device.type == "cuda" else None,
        }

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = perf_counter()
    deadline = t0 + float(time_budget_s)

    adjacency = torch.as_tensor(nx.to_numpy_array(graph, nodelist=range(n), dtype="float32"), device=device)
    degree = adjacency.sum(dim=1)
    base = 1.0 - degree / degree.max().clamp_min(1.0)
    reward = float(params["clique_reward"])
    edge_penalty = float(params["edge_penalty"])
    lr = float(params["learning_rate"])
    momentum = float(params["momentum"])
    steps_per_batch = int(params["steps_per_batch"])
    batch_size = int(params["batch_size"])
    sampling_std = float(params["sampling_std"])

    gradient_matrix = (edge_penalty + reward) * adjacency + reward * torch.eye(n, device=device)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    position = base.expand(batch_size, n).clone()
    velocity = torch.zeros_like(position)

    best_vec: torch.Tensor | None = None
    best_size = -1
    batches_completed = 0

    while True:
        if max_batches is not None and batches_completed >= max_batches:
            break
        if perf_counter() >= deadline:
            break

        position.add_(torch.randn(position.shape, device=device, generator=generator), alpha=sampling_std)
        for _ in range(steps_per_batch):
            gradient = position @ gradient_matrix - reward * position.sum(dim=1, keepdim=True) - 1.0
            velocity.mul_(momentum).add_(gradient, alpha=lr)
            position.sub_(velocity).clamp_(0.0, 1.0)

        selected = position > 0.5
        sizes = selected.sum(dim=1).masked_fill(~maximal_rows(selected, adjacency), -1)
        value, index = sizes.max(dim=0)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if perf_counter() > deadline:
            break
        batches_completed += 1
        val_int = int(value.item())
        if val_int > best_size:
            best_size = val_int
            best_vec = selected[int(index.item())].detach().clone()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_mb: float | None = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
    else:
        peak_vram_mb = None

    adj_sets = [set(graph[u]) for u in range(n)]
    if best_vec is not None:
        vertices = sorted(best_vec.nonzero(as_tuple=True)[0].cpu().tolist())
        verified_size = verify_independent_set(vertices, adj_sets, n)
        feasible = True
    else:
        vertices = None
        verified_size = None
        feasible = False

    elapsed_ms = (perf_counter() - t0) * 1000.0
    return {
        "vertices": vertices,
        "size": verified_size,
        "feasible": feasible,
        "batches_completed": batches_completed,
        "elapsed_ms": elapsed_ms,
        "peak_vram_mb": peak_vram_mb,
    }
