"""Reference baselines for the independent C&OR experiment track."""

from __future__ import annotations

import networkx as nx
import torch


PCQO_SATLIB = {
    "learning_rate": 0.0003,
    "momentum": 0.875,
    "edge_penalty": 900.0,
    "clique_reward": 1.0,
    "batch_size": 256,
    "steps_per_batch": 30,
    "sampling_std": 2.25,
}


def maximal_rows(selected: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
    """Find conflict-free rows that also dominate every omitted vertex."""
    neighbors = selected.to(adjacency.dtype) @ adjacency
    return torch.where(selected, neighbors == 0, neighbors > 0).all(dim=1)


@torch.inference_mode()
def solve_pcqo_torch(graph: nx.Graph, batches: int, seed: int, device: torch.device) -> list[int] | None:
    """Implement pCQO-MIS projected momentum in FP32, with exact maximality checks.

    The work count is the number of batches of 30 iterations. The published SATLIB
    settings are transferred unchanged to the other pilot families. This implementation
    does not claim matching trajectories or timing with the authors' CUDA C++ build.
    """
    n = len(graph)
    if n == 0:
        return []
    if batches <= 0:
        raise ValueError("pCQO batches must be positive")
    params = PCQO_SATLIB
    adjacency = torch.as_tensor(nx.to_numpy_array(graph, nodelist=range(n), dtype="float32"), device=device)
    degree = adjacency.sum(dim=1)
    base = 1 - degree / degree.max().clamp_min(1)
    # Collapse the two complement-related matrix products into one linear operator.
    reward = params["clique_reward"]
    gradient_matrix = (params["edge_penalty"] + reward) * adjacency + reward * torch.eye(n, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    position = base.expand(int(params["batch_size"]), n).clone()
    velocity = torch.zeros_like(position)
    best = None
    best_size = -1
    for _ in range(batches):
        position.add_(torch.randn(position.shape, device=device, generator=generator), alpha=params["sampling_std"])
        for _ in range(int(params["steps_per_batch"])):
            gradient = position @ gradient_matrix - reward * position.sum(dim=1, keepdim=True) - 1
            velocity.mul_(params["momentum"]).add_(gradient, alpha=params["learning_rate"])
            position.sub_(velocity).clamp_(0, 1)
        selected = position > 0.5
        sizes = selected.sum(dim=1).masked_fill(~maximal_rows(selected, adjacency), -1)
        value, index = sizes.max(dim=0)
        if int(value) > best_size:
            best_size = int(value)
            best = selected[index].clone()
    return None if best is None else best.nonzero(as_tuple=True)[0].cpu().tolist()
