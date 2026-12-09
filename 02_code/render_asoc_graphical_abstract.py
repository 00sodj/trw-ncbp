"""Render the 300 DPI Graphical Abstract for Applied Soft Computing (ASOC)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "01_paper" / "asoc_submission" / "TRW_NCBP_ASOC_Graphical_Abstract.png"


def _box(ax, x, y, w, h, fc, ec, lw=1.2, radius=0.02, zorder=2):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _arrow(ax, x0, y0, x1, y1, color="#334155", lw=1.3, ms=10, zorder=4):
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=0.42,head_width=0.26",
        color=color,
        linewidth=lw,
        mutation_scale=ms,
        zorder=zorder,
    )
    ax.add_patch(arr)


def render_graphical_abstract(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # 8.0 x 3.2 in @ 300 DPI => 2400 x 960 px (5:2 ratio, exceeds Elsevier >=1328x531 @ 300 DPI)
    fig = plt.figure(figsize=(8.0, 3.2), dpi=300, facecolor="#ffffff")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Palette
    navy = "#0f172a"
    slate = "#334155"
    muted = "#64748b"
    teal = "#0f766e"
    teal_bg = "#f0fdfa"
    teal_bd = "#5eead4"
    purple = "#5b4b8a"
    purple_bg = "#f5f3ff"
    amber = "#b45309"
    amber_bg = "#fffbeb"
    panel_bg = "#f8fafc"
    panel_bd = "#cbd5e1"

    # Header bar
    _box(ax, 0.015, 0.855, 0.970, 0.125, fc=navy, ec=navy, lw=0.0, radius=0.018, zorder=1)
    ax.text(
        0.50,
        0.935,
        "TRW-NCBP: Triangle-Gated Neural Cavity Belief Propagation for Maximum Independent Set",
        ha="center",
        va="center",
        fontsize=9.4,
        fontweight="bold",
        color="#ffffff",
        family="DejaVu Sans",
        zorder=3,
    )
    ax.text(
        0.50,
        0.884,
        "Exact Bethe Preservation on Triangle-Free Graphs  |  Local Clique Contraction  |  Caro-Wei Adaptive Multi-Replica Decoding",
        ha="center",
        va="center",
        fontsize=6.5,
        color="#cbd5e1",
        family="DejaVu Sans",
        zorder=3,
    )

    # Three main panels
    y0, ph = 0.035, 0.790
    p1x, p1w = 0.015, 0.312
    p2x, p2w = 0.344, 0.302
    p3x, p3w = 0.663, 0.322

    for px, pw, title, badge in [
        (p1x, p1w, "1. Structural Triangle Gate", "Exact Invariance + Contraction"),
        (p2x, p2w, "2. Hybrid Soft-Computing Decoder", "Label-Free (96 Small Graphs)"),
        (p3x, p3w, "3. Stability & Cross-Family Evidence", "A100 & RTX 4070 Verified"),
    ]:
        _box(ax, px, y0, pw, ph, fc=panel_bg, ec=panel_bd, lw=0.9, radius=0.018, zorder=1)
        ax.text(
            px + 0.014,
            y0 + ph - 0.048,
            title,
            ha="left",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color=navy,
            family="DejaVu Sans",
            zorder=3,
        )
        ax.text(
            px + 0.014,
            y0 + ph - 0.095,
            badge,
            ha="left",
            va="center",
            fontsize=6.0,
            color=teal,
            fontweight="bold",
            family="DejaVu Sans",
            zorder=3,
        )

    # Arrows between panels
    _arrow(ax, p1x + p1w + 0.002, 0.43, p2x - 0.002, 0.43, color=teal, lw=1.6, ms=12)
    _arrow(ax, p2x + p2w + 0.002, 0.43, p3x - 0.002, 0.43, color=teal, lw=1.6, ms=12)

    # ---------------- PANEL 1: Graphs + Gate Equations ----------------
    # Left mini-box: Triangle-free tree
    _box(ax, p1x + 0.014, 0.465, 0.136, 0.235, fc="#ffffff", ec="#cbd5e1", lw=0.8, radius=0.012, zorder=2)
    ax.text(p1x + 0.082, 0.678, "Triangle-Free", ha="center", va="center", fontsize=6.1, fontweight="bold", color=purple, zorder=3)
    # Draw small tree
    t_pts = [(p1x + 0.082, 0.625), (p1x + 0.048, 0.565), (p1x + 0.116, 0.565), (p1x + 0.034, 0.515), (p1x + 0.068, 0.515)]
    for u, v in [(0, 1), (0, 2), (1, 3), (1, 4)]:
        ax.plot([t_pts[u][0], t_pts[v][0]], [t_pts[u][1], t_pts[v][1]], color=purple, lw=1.2, zorder=3)
    for cx, cy in t_pts:
        ax.scatter([cx], [cy], s=22, color=purple, edgecolor="#ffffff", linewidth=0.6, zorder=4)
    ax.text(p1x + 0.082, 0.486, r"$t_{ij}=0 \Rightarrow g_{ij}=0$", ha="center", va="center", fontsize=5.8, color=slate, zorder=3)

    # Right mini-box: Dense clique/triangles
    _box(ax, p1x + 0.162, 0.465, 0.136, 0.235, fc=teal_bg, ec=teal_bd, lw=0.9, radius=0.012, zorder=2)
    ax.text(p1x + 0.230, 0.678, "Clustered / Clique", ha="center", va="center", fontsize=6.1, fontweight="bold", color=teal, zorder=3)
    # Draw K4 clique
    c_pts = [(p1x + 0.200, 0.620), (p1x + 0.260, 0.620), (p1x + 0.200, 0.528), (p1x + 0.260, 0.528)]
    for i in range(4):
        for j in range(i + 1, 4):
            ax.plot([c_pts[i][0], c_pts[j][0]], [c_pts[i][1], c_pts[j][1]], color=teal, lw=1.1, zorder=3)
    for cx, cy in c_pts:
        ax.scatter([cx], [cy], s=24, color=teal, edgecolor="#ffffff", linewidth=0.6, zorder=4)
    ax.text(p1x + 0.230, 0.486, r"$t_{ij}>0 \Rightarrow g_{ij}\in(0,1)$", ha="center", va="center", fontsize=5.8, color=teal, zorder=3)

    # Gate & Cavity Equations Box
    _box(ax, p1x + 0.014, 0.195, p1w - 0.028, 0.245, fc="#ffffff", ec="#cbd5e1", lw=0.8, radius=0.012, zorder=2)
    ax.text(p1x + 0.024, 0.410, r"$g_{ij}=\tanh(\log(1+t_{ij}))$", ha="left", va="center", fontsize=6.4, color=navy, zorder=3)
    ax.text(p1x + 0.024, 0.345, r"$\rho_{i\to j}=1 - 0.85\,g_{ij}\,\sigma(r_\theta) \in (0.15,1]$", ha="left", va="center", fontsize=6.2, color=teal, zorder=3)
    ax.text(p1x + 0.024, 0.280, r"$\alpha_{i\to j}=0.25 + 0.50\,\sigma(g_{ij}\,u_\theta) \in [0.25,0.75]$", ha="left", va="center", fontsize=6.0, color=slate, zorder=3)
    ax.text(p1x + 0.024, 0.222, r"$O(|E|)$ non-backtracking reverse-edge sum", ha="left", va="center", fontsize=5.8, color=muted, zorder=3)

    # Theorem pill at bottom of Panel 1
    _box(ax, p1x + 0.014, 0.055, p1w - 0.028, 0.120, fc=purple_bg, ec="#c4b5fd", lw=0.8, radius=0.012, zorder=2)
    ax.text(p1x + 0.156, 0.135, "Theoretical Guarantees", ha="center", va="center", fontsize=6.2, fontweight="bold", color=purple, zorder=3)
    ax.text(p1x + 0.156, 0.085, "Exact Bethe trajectory on triangle-free graphs\nClique local contraction bound (Theorem 2)", ha="center", va="center", fontsize=5.5, color=slate, linespacing=1.25, zorder=3)

    # ---------------- PANEL 2: Hybrid Decoding Pipeline ----------------
    steps = [
        ("Step 1: Exact Degree ≤ 1 Reduction", "Incremental O(|E|) optimality-preserving kernelization", "#ffffff", "#94a3b8", navy),
        ("Step 2: K = 32 Multi-μ Parallel Replicas", "Warm-Start 6L refinement (1.43×–2.14× faster vs 12L)", teal_bg, teal_bd, teal),
        ("Step 3: Caro–Wei Adaptive Decimation", r"Commit $\max(1, \lfloor \eta \sum (d_v+1)^{-1} \rfloor)$ non-adjacent nodes", "#ffffff", "#94a3b8", navy),
        ("Step 4: Verified Independent Set", "Zero conflicts guaranteed; optional 1–2 swap 2-Opt", amber_bg, "#fcd34d", amber),
    ]
    sy = 0.580
    sh = 0.120
    gap = 0.032
    for idx, (st_title, st_sub, fc, ec, tc) in enumerate(steps):
        cy = sy - idx * (sh + gap)
        _box(ax, p2x + 0.015, cy, p2w - 0.030, sh, fc=fc, ec=ec, lw=0.9, radius=0.012, zorder=2)
        ax.text(p2x + 0.026, cy + 0.080, st_title, ha="left", va="center", fontsize=6.2, fontweight="bold", color=tc, family="DejaVu Sans", zorder=3)
        ax.text(p2x + 0.026, cy + 0.034, st_sub, ha="left", va="center", fontsize=5.2, color=slate, family="DejaVu Sans", zorder=3)
        if idx < len(steps) - 1:
            _arrow(ax, p2x + p2w / 2, cy - 0.004, p2x + p2w / 2, cy - gap + 0.004, color="#64748b", lw=1.2, ms=9)

    # ---------------- PANEL 3: Key Verified Results ----------------
    # Card 1: Spectral Stabilization
    _box(ax, p3x + 0.014, 0.500, p3w - 0.028, 0.200, fc=teal_bg, ec=teal_bd, lw=0.9, radius=0.012, zorder=2)
    ax.text(p3x + 0.024, 0.668, "Frozen-Map Spectral Stabilization", ha="left", va="center", fontsize=6.3, fontweight="bold", color=teal, zorder=3)
    ax.text(p3x + 0.024, 0.608, "131 / 131 synthetic  &  5 / 5 DIMACS", ha="left", va="center", fontsize=6.8, fontweight="bold", color=navy, zorder=3)
    ax.text(p3x + 0.024, 0.542, "All eligible BP-unstable instances reduced to\nspectral radius < 0.98 (29×–77× update-energy drop)", ha="left", va="center", fontsize=5.3, color=slate, linespacing=1.25, zorder=3)

    # Card 2: Zero-Shot OOD Public Benchmarks
    _box(ax, p3x + 0.014, 0.275, p3w - 0.028, 0.202, fc="#ffffff", ec="#cbd5e1", lw=0.8, radius=0.012, zorder=2)
    ax.text(p3x + 0.024, 0.448, "Zero-Shot Public Benchmarks (A100)", ha="left", va="center", fontsize=6.3, fontweight="bold", color=navy, zorder=3)
    # Mini horizontal bars for SATLIB & DIMACS
    bar_x = p3x + 0.095
    bar_w = 0.112
    # SATLIB
    ax.text(p3x + 0.024, 0.388, "SATLIB (50)", ha="left", va="center", fontsize=5.4, color=slate, fontweight="bold", zorder=3)
    _box(ax, bar_x, 0.372, bar_w, 0.030, fc="#e2e8f0", ec="none", lw=0, radius=0.006, zorder=2)
    _box(ax, bar_x, 0.372, bar_w * 0.9894, 0.030, fc=teal, ec="none", lw=0, radius=0.006, zorder=3)
    ax.text(bar_x + bar_w + 0.008, 0.387, "98.94% OPT", ha="left", va="center", fontsize=5.3, fontweight="bold", color=teal, zorder=3)
    # DIMACS TRW vs Pure-BP
    ax.text(p3x + 0.024, 0.328, "DIMACS (10)", ha="left", va="center", fontsize=5.4, color=slate, fontweight="bold", zorder=3)
    _box(ax, bar_x, 0.312, bar_w, 0.030, fc="#e2e8f0", ec="none", lw=0, radius=0.006, zorder=2)
    _box(ax, bar_x, 0.312, bar_w * 0.9287, 0.030, fc=teal, ec="none", lw=0, radius=0.006, zorder=3)
    ax.text(bar_x + bar_w + 0.008, 0.327, "92.87% (+2-Opt)", ha="left", va="center", fontsize=5.1, fontweight="bold", color=teal, zorder=3)
    ax.text(p3x + 0.024, 0.292, "vs. Pure-BP 90.44% (+2.25 pp raw; keller4: 11/11 vs 7/11)", ha="left", va="center", fontsize=4.8, color=muted, zorder=3)

    # Card 3: Coverage Robustness vs Transferred pCQO-MIS
    _box(ax, p3x + 0.014, 0.055, p3w - 0.028, 0.198, fc=amber_bg, ec="#fcd34d", lw=0.8, radius=0.012, zorder=2)
    ax.text(p3x + 0.024, 0.224, "Cross-Family Coverage Trade-Off (RTX 4070)", ha="left", va="center", fontsize=6.1, fontweight="bold", color=amber, zorder=3)
    ax.text(p3x + 0.024, 0.164, "TRW-NCBP: 100% feasible across all suites\n(RB-500 30/30, SATLIB 50/50, DIMACS 10/10)", ha="left", va="center", fontsize=5.0, fontweight="bold", color=navy, linespacing=1.22, zorder=3)
    ax.text(p3x + 0.024, 0.095, "pCQO-MIS (transferred SATLIB params): faster on SATLIB\n(50/50), but low coverage on RB-500 (0/30) & DIMACS (1/10)", ha="left", va="center", fontsize=4.85, color=slate, linespacing=1.22, zorder=3)

    fig.savefig(out_path, dpi=300, facecolor="#ffffff")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render ASOC 300 DPI Graphical Abstract.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = render_graphical_abstract(args.out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
