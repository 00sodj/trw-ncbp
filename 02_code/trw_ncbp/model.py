"""Tree-Reweighted Neural Cavity Belief Propagation (TRW-NCBP) neural architecture."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class TreeReweightedNCBP(nn.Module):
    """
    Tree-Reweighted Neural Cavity Belief Propagation (TRW-NCBP).

    Features:
      - O(|E|) directed-edge non-backtracking updates via reverse-edge subtraction
      - Independent ablation switches: `use_gate`, `use_rho`, `use_learned_alpha`, `use_delta_h`
      - Exact Bethe preservation on triangle-free graphs when `use_gate=True`, including E == 0
      - Strict input contract validation and optional deterministic `torch.Generator`
      - Full state export compatible with archived Round 11 checkpoints (`weights_only=True`)
    """

    def __init__(
        self,
        num_layers: int = 12,
        hidden_dim: int = 24,
        base_mu: float = 2.2,
        use_gate: bool = True,
        use_rho: bool = True,
        use_learned_alpha: bool = True,
        use_delta_h: bool = True,
        fixed_rho_gamma: Optional[float] = None,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}")
        if fixed_rho_gamma is not None:
            if isinstance(fixed_rho_gamma, bool) or not math.isfinite(float(fixed_rho_gamma)):
                raise ValueError(f"fixed_rho_gamma must be finite or None, got {fixed_rho_gamma!r}")
            gamma_f = float(fixed_rho_gamma)
            if not (0.0 <= gamma_f <= 0.85):
                raise ValueError(f"fixed_rho_gamma must be in [0.0, 0.85], got {gamma_f}")
            self.fixed_rho_gamma: Optional[float] = gamma_f
        else:
            self.fixed_rho_gamma = None

        self.num_layers = int(num_layers)
        self.hidden_dim = int(hidden_dim)
        self.use_gate = bool(use_gate)
        self.use_rho = bool(use_rho)
        self.use_learned_alpha = bool(use_learned_alpha)
        self.use_delta_h = bool(use_delta_h)
        base_mu_tensor = torch.tensor(float(base_mu))
        if not math.isfinite(base_mu_tensor.item()):
            raise ValueError("base_mu must be finite in the model dtype.")
        self.register_buffer("base_mu", base_mu_tensor)

        self.corr_nets = nn.ModuleList()
        for _ in range(self.num_layers):
            net = nn.Sequential(
                nn.Linear(5, self.hidden_dim),
                nn.GELU(),
                nn.Linear(self.hidden_dim, 3),  # [rho_logit, delta_h, alpha_logit]
            )
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
            net[-1].bias.data[0] = -2.5
            self.corr_nets.append(net)

        self.readout_corr = nn.Sequential(
            nn.Linear(3, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 1),
        )
        nn.init.zeros_(self.readout_corr[-1].weight)
        nn.init.zeros_(self.readout_corr[-1].bias)

    def _validate_inputs(
        self,
        N: int,
        src: torch.Tensor,
        dst: torch.Tensor,
        rev_idx: torch.Tensor,
        tri_norm: torch.Tensor,
        active_mask: Optional[torch.Tensor],
        mu_offset: Optional[torch.Tensor],
        h_init: Optional[torch.Tensor],
        num_steps: Optional[int],
        validate_static: bool = True,
    ) -> None:
        if N < 0:
            raise ValueError(f"N must be >= 0, got {N}")
        E = src.numel()
        if validate_static:
            if dst.numel() != E or rev_idx.numel() != E or tri_norm.numel() != E:
                raise ValueError(
                    f"Edge tensors must share length E={E}; got dst={dst.numel()}, rev={rev_idx.numel()}, tri={tri_norm.numel()}"
                )
            if src.device != dst.device or src.device != rev_idx.device or src.device != tri_norm.device:
                raise ValueError("All graph tensors (src, dst, rev_idx, tri_norm) must reside on the same device.")
            if E > 0:
                if int(src.min().item()) < 0 or int(src.max().item()) >= N:
                    raise ValueError(f"src indices out of bounds for N={N}")
                if int(dst.min().item()) < 0 or int(dst.max().item()) >= N:
                    raise ValueError(f"dst indices out of bounds for N={N}")
                if int(rev_idx.min().item()) < 0 or int(rev_idx.max().item()) >= E:
                    raise ValueError(f"rev_idx out of bounds for E={E}")
                if not torch.isfinite(tri_norm).all():
                    raise ValueError("tri_norm contains non-finite values.")
        if active_mask is not None:
            if active_mask.ndim != 2 or active_mask.shape[1] != N or active_mask.shape[0] < 1:
                raise ValueError(f"active_mask must have shape (K>=1, N={N}), got {tuple(active_mask.shape)}")
            if active_mask.device != src.device:
                raise ValueError("active_mask must reside on the same device as src.")
        if mu_offset is not None and active_mask is not None:
            if mu_offset.ndim != 2 or mu_offset.shape[0] not in (1, active_mask.shape[0]):
                raise ValueError(f"Invalid mu_offset shape {tuple(mu_offset.shape)} for K={active_mask.shape[0]}")
        if num_steps is not None and (num_steps < 1 or num_steps > self.num_layers):
            raise ValueError(f"num_steps must be in [1, {self.num_layers}], got {num_steps}")
        if h_init is not None and E > 0:
            K = active_mask.shape[0] if active_mask is not None else 1
            if h_init.shape != (K, E):
                raise ValueError(f"h_init must have shape ({K}, {E}), got {tuple(h_init.shape)}")
            if validate_static and (not torch.isfinite(h_init).all()):
                raise ValueError("h_init contains non-finite values.")

    def layer_step(
        self,
        layer_idx: int,
        h: torch.Tensor,
        N: int,
        src: torch.Tensor,
        dst: torch.Tensor,
        rev_idx: torch.Tensor,
        edge_active: torch.Tensor,
        log_deg_src: torch.Tensor,
        tri_feat: torch.Tensor,
        loop_gate: torch.Tensor,
        mu: torch.Tensor,
        use_correction: bool = True,
    ):
        """
        Execute a single TRW-NCBP (or Pure-BP) layer map T_theta^(l)(h).
        Exposed cleanly so both forward() and full-network JVP spectral audits use identical math.
        """
        K = h.shape[0]
        E = h.shape[1]
        phi = F.softplus(h) * edge_active

        if use_correction:
            if self.fixed_rho_gamma is not None:
                if self.use_rho:
                    rho = (1.0 - float(self.fixed_rho_gamma) * loop_gate).clamp(min=0.15, max=1.0)
                else:
                    rho = torch.ones_like(loop_gate)
                delta_h = torch.zeros_like(loop_gate)
                alpha = torch.full((K, E), 0.5, device=src.device, dtype=h.dtype)
            else:
                raw_sum = torch.zeros(K, N, device=src.device, dtype=h.dtype)
                raw_sum.index_add_(1, dst, phi)
                raw_cav = (raw_sum[:, src] - phi[:, rev_idx]).clamp(min=0.0)
                h_rev = h[:, rev_idx]

                edge_in = torch.stack([h, h_rev, raw_cav, log_deg_src, tri_feat], dim=-1)
                out = self.corr_nets[layer_idx](edge_in)

                if self.use_rho:
                    rho = 1.0 - 0.85 * loop_gate * torch.sigmoid(out[..., 0])
                else:
                    rho = torch.ones_like(loop_gate)

                if self.use_delta_h:
                    delta_h = loop_gate * out[..., 1]
                else:
                    delta_h = torch.zeros_like(loop_gate)

                if self.use_learned_alpha:
                    alpha = 0.25 + 0.50 * torch.sigmoid(loop_gate * out[..., 2])
                else:
                    alpha = torch.full((K, E), 0.5, device=src.device, dtype=h.dtype)

            w_phi = rho * phi
            node_sum = torch.zeros(K, N, device=src.device, dtype=h.dtype)
            node_sum.index_add_(1, dst, w_phi)
            cavity_sum = (node_sum[:, src] - w_phi[:, rev_idx]).clamp(min=0.0)
            h_target = mu - cavity_sum + delta_h
        else:
            node_sum = torch.zeros(K, N, device=src.device, dtype=h.dtype)
            node_sum.index_add_(1, dst, phi)
            cavity_sum = (node_sum[:, src] - phi[:, rev_idx]).clamp(min=0.0)
            rho = torch.ones((K, E), device=src.device, dtype=h.dtype)
            alpha = torch.full((K, E), 0.5, device=src.device, dtype=h.dtype)
            delta_h = torch.zeros((K, E), device=src.device, dtype=h.dtype)
            h_target = mu - cavity_sum

        h_next = ((1.0 - alpha) * h + alpha * h_target).clamp(-12.0, 12.0) * edge_active
        return h_next, rho, alpha, delta_h

    def forward(
        self,
        N: int,
        src: torch.Tensor,
        dst: torch.Tensor,
        rev_idx: torch.Tensor,
        tri_norm: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        mu_offset: Optional[torch.Tensor] = None,
        init_noise: float = 0.1,
        use_correction: bool = True,
        h_init: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
        return_state: bool = False,
        generator: Optional[torch.Generator] = None,
        validate_static: bool = True,
    ):
        if active_mask is None:
            active_mask = torch.ones(1, N, device=src.device, dtype=torch.float32)

        self._validate_inputs(
            N, src, dst, rev_idx, tri_norm, active_mask, mu_offset, h_init, num_steps,
            validate_static=validate_static,
        )

        K = active_mask.shape[0]
        E = src.numel()
        mu = self.base_mu.to(device=src.device, dtype=active_mask.dtype).view(1, 1)
        if mu_offset is not None:
            mu = mu + mu_offset.to(device=src.device, dtype=active_mask.dtype)

        # ISSUE-004 fix: Exact hard-core Bethe readout on edgeless graphs:
        # p_i = sigmoid(clip_{[-10, 10]}(mu + g_i * psi_theta(0, 0, 0))) * active_mask
        # For triangle-free (including E=0) with use_gate=True, g_i = 0 => sigmoid(clip(mu)) * active_mask.
        if N == 0 or E == 0:
            zero = torch.tensor(0.0, device=src.device, dtype=active_mask.dtype)
            if N == 0:
                probs = torch.zeros((K, 0), device=src.device, dtype=active_mask.dtype)
            else:
                if use_correction and (not self.use_gate) and (self.fixed_rho_gamma is None):
                    zeros_3 = torch.zeros((K, N, 3), device=src.device, dtype=active_mask.dtype)
                    node_delta = self.readout_corr(zeros_3).squeeze(-1)
                else:
                    node_delta = 0.0
                logits = (mu + node_delta).clamp(-10.0, 10.0)
                probs = torch.sigmoid(logits) * active_mask
            if return_state:
                return probs, zero, None, None, None, None, None
            return probs, zero

        edge_active = active_mask[:, src] * active_mask[:, dst]
        deg = torch.zeros(K, N, device=src.device, dtype=active_mask.dtype)
        deg.index_add_(1, dst, edge_active)
        log_deg_src = torch.log1p(deg[:, src])
        tri_feat = tri_norm.to(dtype=active_mask.dtype).unsqueeze(0).expand(K, E)

        if self.use_gate:
            loop_gate = torch.tanh(tri_feat)
        else:
            loop_gate = torch.ones_like(tri_feat)

        node_tri = torch.zeros(K, N, device=src.device, dtype=active_mask.dtype)
        node_tri.index_add_(1, dst, tri_feat * edge_active)
        node_tri = node_tri / (deg + 1.0)
        node_gate = torch.tanh(node_tri) if self.use_gate else torch.ones_like(node_tri)

        if h_init is not None:
            h = h_init * edge_active
        else:
            if generator is not None:
                noise = torch.randn((K, E), device=src.device, dtype=active_mask.dtype, generator=generator)
            else:
                noise = torch.randn((K, E), device=src.device, dtype=active_mask.dtype)
            h = noise * float(init_noise) * edge_active

        steps = self.num_layers if num_steps is None else int(num_steps)
        start_layer = self.num_layers - steps

        h_prev = h
        last_rho = torch.ones((K, E), device=src.device, dtype=active_mask.dtype)
        last_alpha = torch.full((K, E), 0.5, device=src.device, dtype=active_mask.dtype)
        last_delta_h = torch.zeros((K, E), device=src.device, dtype=active_mask.dtype)

        for l in range(start_layer, self.num_layers):
            h_prev = h
            h, last_rho, last_alpha, last_delta_h = self.layer_step(
                layer_idx=l,
                h=h,
                N=N,
                src=src,
                dst=dst,
                rev_idx=rev_idx,
                edge_active=edge_active,
                log_deg_src=log_deg_src,
                tri_feat=tri_feat,
                loop_gate=loop_gate,
                mu=mu,
                use_correction=use_correction,
            )

        # Final-layer update energy (tensor-only to avoid host GPU sync inside hot decoding loop)
        act_edge_count = edge_active.sum()
        update_energy = ((h - h_prev).pow(2) * edge_active).sum() / act_edge_count.clamp(min=1.0)

        phi = F.softplus(h) * edge_active
        w_phi = (last_rho * phi) if (use_correction and self.use_rho) else phi
        node_sum = torch.zeros(K, N, device=src.device, dtype=active_mask.dtype)
        node_sum.index_add_(1, dst, w_phi)

        if use_correction and (self.fixed_rho_gamma is None):
            node_in = torch.stack([node_sum, torch.log1p(deg), node_tri], dim=-1)
            node_delta = node_gate * self.readout_corr(node_in).squeeze(-1)
        else:
            node_delta = 0.0

        logits = (mu - node_sum + node_delta).clamp(-10.0, 10.0)
        probs = torch.sigmoid(logits) * active_mask
        if return_state:
            return (
                probs,
                update_energy,
                h.detach(),
                h_prev.detach(),
                last_rho.detach(),
                last_alpha.detach(),
                last_delta_h.detach(),
            )
        return probs, update_energy


def load_trw_checkpoint(
    ckpt_path: str,
    device: Optional[torch.device] = None,
    **model_kwargs,
) -> TreeReweightedNCBP:
    """Safely load a TRW-NCBP checkpoint using weights_only=True and map_location."""
    if device is None:
        device = torch.device("cpu")
    model = TreeReweightedNCBP(**model_kwargs).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    for name, value in model.state_dict().items():
        if not torch.isfinite(value).all():
            raise ValueError(f"Checkpoint tensor {name!r} contains non-finite values.")
    model.eval()
    return model
