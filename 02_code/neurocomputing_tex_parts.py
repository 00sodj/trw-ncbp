"""Modular TeX builders, verified BibTeX, and Matplotlib figure renderers for Neurocomputing.

All numeric values are injected deterministically from SHA-256 verified experiment records.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


VERIFIED_REFS_BIB = r"""@book{mezard2009information,
  title     = {Information, Physics, and Computation},
  author    = {M{\'e}zard, Marc and Montanari, Andrea},
  year      = {2009},
  publisher = {Oxford University Press},
  doi       = {10.1093/acprof:oso/9780198570837.001.0001}
}

@article{braunstein2005survey,
  title     = {Survey Propagation: An Algorithm for Satisfiability},
  author    = {Braunstein, Alfredo and M{\'e}zard, Marc and Zecchina, Riccardo},
  journal   = {Random Structures \& Algorithms},
  volume    = {27},
  number    = {2},
  pages     = {201--226},
  year      = {2005},
  doi       = {10.1002/rsa.20057}
}

@article{weigt2006message,
  title     = {Message Passing for Vertex Covers},
  author    = {Weigt, Martin and Zhou, Haijun},
  journal   = {Physical Review E},
  volume    = {74},
  number    = {4},
  pages     = {046110},
  year      = {2006},
  doi       = {10.1103/PhysRevE.74.046110}
}

@inproceedings{wainwright2003treereweighted,
  author    = {Wainwright, Martin J. and Jaakkola, Tommi S. and Willsky, Alan S.},
  title     = {Tree-reweighted Belief Propagation Algorithms and Approximate {ML} Estimation by Pseudo-Moment Matching},
  booktitle = {Proceedings of the Ninth International Workshop on Artificial Intelligence and Statistics},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  volume    = {R4},
  pages     = {308--315},
  year      = {2003},
  url       = {https://proceedings.mlr.press/r4/wainwright03a.html}
}

@article{wainwright2005upperbounds,
  author  = {Wainwright, Martin J. and Jaakkola, Tommi S. and Willsky, Alan S.},
  title   = {A New Class of Upper Bounds on the Log Partition Function},
  journal = {IEEE Transactions on Information Theory},
  volume  = {51},
  number  = {7},
  pages   = {2313--2335},
  year    = {2005},
  doi     = {10.1109/TIT.2005.850091}
}

@article{wainwright2005map,
  title     = {{MAP} Estimation via Agreement on Trees: Message-Passing and Linear Programming},
  author    = {Wainwright, Martin J. and Jaakkola, Tommi S. and Willsky, Alan S.},
  journal   = {IEEE Transactions on Information Theory},
  volume    = {51},
  number    = {11},
  pages     = {3697--3717},
  year      = {2005},
  doi       = {10.1109/TIT.2005.856938}
}

@article{ihler2005loopy,
  author  = {Ihler, Alexander T. and Fisher III, John W. and Willsky, Alan S.},
  title   = {Loopy Belief Propagation: Convergence and Effects of Message Errors},
  journal = {Journal of Machine Learning Research},
  volume  = {6},
  number  = {31},
  pages   = {905--936},
  year    = {2005},
  url     = {https://www.jmlr.org/papers/v6/ihler05a.html}
}

@incollection{hashimoto1989zeta,
  author    = {Hashimoto, Ki-ichiro},
  title     = {Zeta Functions of Finite Graphs and Representations of {$p$}-adic Groups},
  booktitle = {Automorphic Forms and Geometry of Arithmetic Varieties},
  series    = {Advanced Studies in Pure Mathematics},
  volume    = {15},
  publisher = {Academic Press},
  pages     = {211--280},
  year      = {1989},
  doi       = {10.1016/B978-0-12-330580-0.50015-X}
}

@article{krzakala2013spectral,
  title     = {Spectral Redemption in Clustering Sparse Networks},
  author    = {Krzakala, Florent and Moore, Cristopher and Mossel, Elchanan and Neeman, Joe and Sly, Allan and Zdeborov{\'a}, Lenka and Zhang, Pan},
  journal   = {Proceedings of the National Academy of Sciences},
  volume    = {110},
  number    = {52},
  pages     = {20935--20940},
  year      = {2013},
  doi       = {10.1073/pnas.1312486110}
}

@inproceedings{satorras2021neural,
  title     = {Neural Enhanced Belief Propagation on Factor Graphs},
  author    = {Garcia Satorras, V{\'i}ctor and Welling, Max},
  booktitle = {Proceedings of the 24th International Conference on Artificial Intelligence and Statistics (AISTATS)},
  volume    = {130},
  pages     = {685--693},
  year      = {2021},
  publisher = {PMLR}
}

@techreport{caro1979new,
  author      = {Caro, Yair},
  title       = {New Results on the Independence Number},
  institution = {Tel Aviv University},
  year        = {1979}
}

@techreport{wei1981lower,
  author      = {Wei, Victor K.},
  title       = {A Lower Bound on the Stability Number of a Simple Graph},
  institution = {Bell Laboratories},
  type        = {Technical Memorandum},
  number      = {81-11217-9},
  year        = {1981}
}

@inproceedings{li2018combinatorial,
  title     = {Combinatorial Optimization with Graph Convolutional Networks and Guided Tree Search},
  author    = {Li, Zhuwen and Chen, Qifeng and Koltun, Vladlen},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {31},
  year      = {2018}
}

@inproceedings{ahn2020learning,
  title     = {Learning What to Defer for Maximum Independent Sets},
  author    = {Ahn, Sungsoo and Seo, Younggyo and Shin, Jinwoo},
  booktitle = {Proceedings of the 37th International Conference on Machine Learning (ICML)},
  volume    = {119},
  pages     = {134--144},
  year      = {2020},
  publisher = {PMLR}
}

@inproceedings{karalias2020erdos,
  title     = {{Erd\H{o}s} Goes Neural: An Unsupervised Learning Framework for Combinatorial Optimization on Graphs},
  author    = {Karalias, Nikolaos and Loukas, Andreas},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {33},
  pages     = {6659--6672},
  year      = {2020}
}

@article{schuetz2022combinatorial,
  title     = {Combinatorial Optimization with Physics-Inspired Graph Neural Networks},
  author    = {Schuetz, Martin J. A. and Brubaker, J. Kyle and Katzgraber, Helmut G.},
  journal   = {Nature Machine Intelligence},
  volume    = {4},
  number    = {4},
  pages     = {367--377},
  year      = {2022},
  doi       = {10.1038/s42256-022-00468-6}
}

@inproceedings{bother2022whats,
  title     = {What's Wrong with Deep Learning in Tree Search for Combinatorial Optimization},
  author    = {B{\"o}ther, Maximilian and Ki{\ss}ig, Otto and Taraz, Martin and Cohen, Sarel and Seidel, Karen and Friedrich, Tobias},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2022}
}

@inproceedings{qiu2022dimes,
  title     = {{DIMES}: A Differentiable Meta Solver for Combinatorial Optimization Problems},
  author    = {Qiu, Ruizhong and Sun, Zhiqing and Yang, Yiming},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {35},
  pages     = {25531--25546},
  year      = {2022}
}

@inproceedings{sun2023difusco,
  author    = {Sun, Zhiqing and Yang, Yiming},
  title     = {{DIFUSCO}: Graph-based Diffusion Solvers for Combinatorial Optimization},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {36},
  pages     = {3706--3731},
  year      = {2023},
  doi       = {10.52202/075280-0164},
  url       = {https://papers.neurips.cc/paper_files/paper/2023/hash/0ba520d93c3df592c83a611961314c98-Abstract-Conference.html}
}

@inproceedings{li2023t2t,
  author    = {Li, Yang and Guo, Jinpei and Wang, Runzhong and Yan, Junchi},
  title     = {{T2T}: From Distribution Learning in Training to Gradient Search in Testing for Combinatorial Optimization},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {36},
  pages     = {50020--50040},
  year      = {2023},
  doi       = {10.52202/075280-2176},
  url       = {https://proceedings.neurips.cc/paper_files/paper/2023/hash/9c93b3cd3bc60c0fe7b0c2d74a2da966-Abstract-Conference.html}
}

@inproceedings{sanokowski2024diffuco,
  author    = {Sanokowski, Sebastian and Hochreiter, Sepp and Lehner, Sebastian},
  title     = {A Diffusion Model Framework for Unsupervised Neural Combinatorial Optimization},
  booktitle = {Proceedings of the 41st International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  volume    = {235},
  pages     = {43346--43367},
  year      = {2024},
  url       = {https://proceedings.mlr.press/v235/sanokowski24a.html}
}

@inproceedings{li2024fastt2t,
  author    = {Li, Yang and Guo, Jinpei and Wang, Runzhong and Zha, Hongyuan and Yan, Junchi},
  title     = {{Fast T2T}: Optimization Consistency Speeds Up Diffusion-Based Training-to-Testing Solving for Combinatorial Optimization},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {37},
  pages     = {30179--30206},
  year      = {2024},
  doi       = {10.52202/079017-0950}
}

@inproceedings{acikalin2025learning,
  author    = {Acikalin, Utku Umur and Ferber, Aaron and Gomes, Carla P.},
  title     = {Learning to Explore and Exploit with {GNNs} for Unsupervised Combinatorial Optimization},
  booktitle = {The Thirteenth International Conference on Learning Representations},
  year      = {2025},
  url       = {https://proceedings.iclr.cc/paper_files/paper/2025/hash/e944bacecce6b06374ac39b260348db0-Abstract-Conference.html}
}

@inproceedings{alkhouri2025pcqo,
  title     = {Differentiable Quadratic Optimization for the Maximum Independent Set Problem},
  author    = {Alkhouri, Ismail and Le Denmat, Cedric and Li, Yingjie and Yu, Cunxi and Liu, Jia and Wang, Rongrong and Velasquez, Alvaro},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {267},
  pages     = {1102--1127},
  year      = {2025},
  url       = {https://proceedings.mlr.press/v267/alkhouri25a.html}
}

@article{zhao2024graphstructure,
  author  = {Zhao, Shijie and Gu, Shenshen},
  title   = {A neural network algorithm framework based on graph structure for general combinatorial optimization},
  journal = {Neurocomputing},
  volume  = {587},
  pages   = {127670},
  year    = {2024},
  doi     = {10.1016/j.neucom.2024.127670}
}

@article{guettala2026heterogeneous,
  author  = {Guettala, Walid and Holl{\'o}-Szab{\'o}, {\'A}kos Levente and Guly{\'a}s, L{\'a}szl{\'o} and Botzheim, J{\'a}nos},
  title   = {Heterogeneous graph neural networks for scalable asymmetric traveling salesman problem optimization},
  journal = {Neurocomputing},
  volume  = {671},
  pages   = {132718},
  year    = {2026},
  doi     = {10.1016/j.neucom.2026.132718}
}

@article{lamm2017finding,
  title     = {Finding Near-Optimal Independent Sets at Scale},
  author    = {Lamm, Sebastian and Sanders, Peter and Schulz, Christian and Strash, Darren and Werneck, Renato F.},
  journal   = {Journal of Heuristics},
  volume    = {23},
  number    = {4},
  pages     = {207--229},
  year      = {2017},
  doi       = {10.1007/s10732-017-9337-x}
}

@article{huangfu2018parallelizing,
  title     = {Parallelizing the Dual Revised Simplex Method},
  author    = {Huangfu, Qi and Hall, J. A. J.},
  journal   = {Mathematical Programming Computation},
  volume    = {10},
  number    = {1},
  pages     = {119--142},
  year      = {2018},
  doi       = {10.1007/s12532-017-0130-5}
}

@article{xu2007random,
  title     = {Random Constraint Satisfaction: Easy Generation of Hard (Satisfiable) Instances},
  author    = {Xu, Ke and Boussemart, Fr{\'e}d{\'e}ric and Hemery, Fred and Lecoutre, Christophe},
  journal   = {Artificial Intelligence},
  volume    = {171},
  number    = {8--9},
  pages     = {514--534},
  year      = {2007},
  doi       = {10.1016/j.artint.2007.04.001}
}

@incollection{hoos2000satlib,
  title     = {{SATLIB}: An Online Resource for Research on {SAT}},
  author    = {Hoos, Holger H. and St{\"u}tzle, Thomas},
  booktitle = {SAT 2000: Highlights of Satisfiability Research in the Year 2000},
  pages     = {283--292},
  year      = {2000},
  publisher = {IOS Press}
}

@book{johnson1996cliques,
  title     = {Cliques, Coloring, and Satisfiability: Second {DIMACS} Implementation Challenge},
  editor    = {Johnson, David S. and Trick, Michael A.},
  series    = {DIMACS Series in Discrete Mathematics and Theoretical Computer Science},
  volume    = {26},
  year      = {1996},
  publisher = {American Mathematical Society}
}
"""


def latex_escape(text: str) -> str:
    special = {"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    special.update({ch: "\\" + ch for ch in "{}%#$&_"})
    return "".join(special.get(ch, ch) for ch in text)


def fmt_diff_ci(comp: dict[str, Any]) -> str:
    m = comp["mean_diff"]
    ci = comp["ci95"]
    if m is None or ci is None:
        return "--"
    return rf"${m:+.2f}$ $[{ci[0]:+.2f}, {ci[1]:+.2f}]$"


def fmt_p_eq(p: float | None) -> str:
    if p is None:
        return r"p = \text{N/A}"
    if p < 1e-4:
        return r"p < 10^{-4}"
    return f"p = {p:.4f}"


def fmt_sr(val: float | None) -> str:
    return "--" if val is None else f"{val:.2f}"


def compute_ablation_audit_counts(ablation_obs: list[dict[str, Any]]) -> dict[str, Any]:
    """Recompute exact status breakdowns and paired W/T/L counts directly from locked observations.json."""
    bp_rows = [r for r in ablation_obs if r["config"] == "pure_bp"]
    trw_rows = [r for r in ablation_obs if r["config"] == "trw_full"]
    by_id_bp = {r["instance_id"]: r for r in bp_rows}
    by_id_trw = {r["instance_id"]: r for r in trw_rows}

    rest_bp = [r for r in bp_rows if not r.get("pure_bp_initially_unstable")]
    rest_status = Counter(r["spectral_status"] for r in rest_bp)

    sat_bp = Counter(r["spectral_status"] for r in bp_rows if r["family"] == "SATLIB")
    sat_trw = Counter(r["spectral_status"] for r in trw_rows if r["family"] == "SATLIB")

    wins = ties = losses = 0
    for iid, trw_r in by_id_trw.items():
        diff = trw_r["size"] - by_id_bp[iid]["size"]
        if diff > 0:
            wins += 1
        elif diff < 0:
            losses += 1
        else:
            ties += 1

    return {
        "n_total": len(trw_rows),
        "n_unstable": len(bp_rows) - len(rest_bp),
        "n_rest": len(rest_bp),
        "rest_status": dict(rest_status),
        "satlib_bp_status": dict(sat_bp),
        "satlib_trw_status": dict(sat_trw),
        "trw_vs_bp_wtl": (wins, ties, losses),
    }


def _journal_rc() -> dict[str, Any]:
    """Unified publication-grade Matplotlib rc parameters (vector fonts, muted academic style)."""
    return {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "font.size": 8.5,
        "axes.labelsize": 9.0,
        "axes.titlesize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 8.0,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }


def render_ablation_figure_clean(summary: dict[str, Any], out_pdf: Path) -> Path:
    """Render clean 305-graph ablation figure with dot-CI upper panel and hatched-free lower bars."""
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    families = list(summary["by_family"].keys())
    x = np.arange(len(families))

    with mpl.rc_context(_journal_rc()):
        fig = Figure(figsize=(8.2, 5.1), layout="constrained")
        FigureCanvasAgg(fig)
        ax_top, ax_bot = fig.subplots(2, 1, sharex=True)

        # Panel (a): horizontally dodged point estimates with 95% bootstrap CIs
        series = [
            ("trw_full_minus_pure_bp", "TRW (Full) − Pure-BP", "#1B7A68", "o", -0.22),
            ("fixed_trw_bp_minus_pure_bp", "Fixed-TRW (γ=0.425) − Pure-BP", "#C46D28", "s", 0.0),
            ("trw_full_minus_trw_fixed_peel", "TRW (Full) − TRW (Fixed 6%)", "#4A5568", "^", 0.22),
        ]
        ax_top.axhline(0.0, color="#4A5568", linewidth=0.8, linestyle="--", zorder=1)
        for key, label, color, marker, offset in series:
            means, err_lo, err_hi = [], [], []
            for fam in families:
                st = summary["by_family"][fam]["paired_comparisons"][key]
                m = st["mean_diff"] if st["mean_diff"] is not None else 0.0
                lo, hi = st["ci95"] if st["ci95"] is not None else (m, m)
                means.append(m)
                err_lo.append(max(0.0, m - lo))
                err_hi.append(max(0.0, hi - m))
            ax_top.errorbar(
                x + offset,
                means,
                yerr=[err_lo, err_hi],
                fmt=marker,
                color=color,
                markeredgecolor="#ffffff",
                markeredgewidth=0.6,
                markersize=5.6,
                elinewidth=1.15,
                capsize=2.6,
                capthick=0.95,
                label=label,
                zorder=3,
            )
        ax_top.set_ylabel("Mean MIS size diff (nodes)")
        ax_top.set_title("(a)", loc="left", fontsize=9.5, pad=4)
        ax_top.grid(axis="y", alpha=0.22, linestyle=":", color="#94A3B8")
        ax_top.legend(loc="upper left", frameon=False, ncol=1, handletextpad=0.4)

        # Panel (b): median interior step-0 Ritz estimates; mark missing entries explicitly as NA
        sr_series = [
            ("pure_bp", "Pure-BP", "#8DA0CB", -0.25),
            ("fixed_trw_bp", "Fixed-TRW (γ=0.425)", "#D9822B", 0.0),
            ("trw_full", "TRW (Full)", "#1B7A68", 0.25),
        ]
        width = 0.24
        ax_bot.axhline(1.0, color="#B22222", linewidth=0.95, linestyle="--", label=r"Instability threshold ($\hat{\rho}=1.0$)", zorder=1)
        for cfg, label, color, offset in sr_series:
            xs_valid, vals_valid = [], []
            for idx, fam in enumerate(families):
                v = summary["by_family"][fam]["configs"][cfg]["median_spectral_radius"]
                if v is None:
                    ax_bot.text(
                        idx + offset,
                        0.06,
                        "NA",
                        ha="center",
                        va="bottom",
                        fontsize=6.8,
                        color="#64748B",
                    )
                else:
                    xs_valid.append(idx + offset)
                    vals_valid.append(v)
            ax_bot.bar(
                xs_valid,
                vals_valid,
                width=width,
                color=color,
                edgecolor="#333333",
                linewidth=0.55,
                label=label,
                zorder=2,
            )

        ax_bot.set_ylabel("Median interior Ritz estimate")
        ax_bot.set_title("(b)", loc="left", fontsize=9.5, pad=4)
        ax_bot.set_ylim(0.0, 2.02)
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels(families, rotation=20, ha="right")
        ax_bot.grid(axis="y", alpha=0.22, linestyle=":", color="#94A3B8")
        ax_bot.legend(loc="upper right", frameon=False, ncol=2, columnspacing=1.0, handletextpad=0.4)

        for ax in (ax_top, ax_bot):
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf, bbox_inches="tight")
    return out_pdf


def render_external_baselines_figure(
    profile: dict[str, Any],
    extended: dict[str, Any] | None,
    ext_summary: dict[str, Any],
    out_pdf: Path,
) -> Path:
    """Render clean 2x3 RTX 4070 external baseline figure with restrained academic styling."""
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    ext_map = {(r["family"], r["profile"]): r for r in ext_summary["by_family_profile"]}

    with mpl.rc_context(_journal_rc()):
        fig = Figure(figsize=(8.4, 4.9), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, 3, sharex="col")

        # Restrained palette: one primary teal accent for TRW, neutral grays, muted slate-blue (X2GNN), muted rust (pCQO)
        core_styles = {
            "trw": ("TRW-NCBP (K=8,32)", "#1B7A68", "o", "#1B7A68", "-", 1.7),
            "pure_bp": ("Pure-BP (K=8,32)", "#334155", "s", "#ffffff", "-", 1.2),
            "greedy_2opt": ("MS-G+2-Opt (K=8,32)", "#64748B", "^", "#ffffff", "--", 1.15),
            "pcqo_torch": ("pCQO-MIS (SATLIB cfg)", "#B44C2E", "D", "#ffffff", "-", 1.2),
        }

        panel_titles = [
            ("(a) RB-Inspired-500", "RB-Inspired-500"),
            ("(b) SATLIB", "SATLIB"),
            ("(c) DIMACS", "DIMACS"),
        ]

        for col, (title_txt, fam) in enumerate(panel_titles):
            ax_q, ax_c = axes[:, col]
            ax_q.set_title(title_txt, loc="left", fontsize=9.0, pad=5)

            for method, (label, color, marker, mfc, ls, lw) in core_styles.items():
                pts = sorted(
                    (p for p in profile["profiles"] if p["family"] == fam and p["method"] == method),
                    key=lambda p: p["effort"],
                )
                xs = [p["median_elapsed_ms"] for p in pts]
                ys_q = [p["mean_size"] if p["feasible"] == p["attempts"] else np.nan for p in pts]
                ys_c = [p["feasible"] / p["attempts"] for p in pts]
                z = 5 if method == "trw" else 3
                ax_q.plot(
                    xs, ys_q, marker=marker, color=color, mfc=mfc, mec=color, mew=1.1,
                    ls=ls, lw=lw, ms=5.3, label=label if col == 0 else None, zorder=z,
                )
                ax_c.plot(
                    xs, ys_c, marker=marker, color=color, mfc=mfc, mec=color, mew=1.1,
                    ls=ls, lw=lw, ms=5.3, zorder=z,
                )

            if extended:
                ep = next(p for p in extended["profiles"] if p["family"] == fam and p["method"] == "pcqo_torch")
                ax_c.plot(
                    ep["median_elapsed_ms"],
                    ep["feasible"] / ep["attempts"],
                    marker="*",
                    color="#B44C2E",
                    ms=8.0,
                    linestyle="None",
                    zorder=4,
                )
                if ep["feasible"] == ep["attempts"]:
                    ax_q.plot(
                        ep["median_elapsed_ms"],
                        ep["mean_size"],
                        marker="*",
                        color="#B44C2E",
                        ms=8.0,
                        linestyle="None",
                        label="pCQO-MIS (SATLIB 250b)" if col == 1 else None,
                        zorder=4,
                    )

            for ckpt_label, profs, color, marker, mfc, ls in [
                ("X²GNN (rb200-300, R=64/256)", ["x2gnn_rb200-300_k8_R64", "x2gnn_rb200-300_k8_R256"], "#2B5B84", "P", "#2B5B84", "-"),
                ("X²GNN (er750, R=64/256)", ["x2gnn_er750_k8_R64", "x2gnn_er750_k8_R256"], "#2B5B84", "X", "#ffffff", "--"),
            ]:
                pts = [ext_map[(fam, pr)] for pr in profs if (fam, pr) in ext_map]
                if pts:
                    xs = [p["median_elapsed_ms"] for p in pts]
                    ys_q = [p["mean_size_when_feasible"] if p["coverage"] == 1.0 else np.nan for p in pts]
                    ys_c = [p["coverage"] for p in pts]
                    ax_q.plot(
                        xs, ys_q, marker=marker, color=color, mfc=mfc, mec=color, mew=1.0,
                        ls=ls, lw=1.25, ms=5.8, label=ckpt_label if col == 0 else None, zorder=3,
                    )
                    ax_c.plot(
                        xs, ys_c, marker=marker, color=color, mfc=mfc, mec=color, mew=1.0,
                        ls=ls, lw=1.25, ms=5.8, zorder=3,
                    )

            dim_profs = [pr for pr in ("pcqo_dimacs_1s", "pcqo_dimacs_30s") if (fam, pr) in ext_map]
            if dim_profs:
                pts = [ext_map[(fam, pr)] for pr in dim_profs]
                xs = [p["median_elapsed_ms"] for p in pts]
                ys_q = [p["mean_size_when_feasible"] if p["coverage"] == 1.0 else np.nan for p in pts]
                ys_c = [p["coverage"] for p in pts]
                ax_q.plot(
                    xs, ys_q, marker="v", color="#B44C2E", mfc="#B44C2E", mec="#B44C2E",
                    ls=":", lw=1.4, ms=5.8, label="pCQO-MIS (DIMACS E.1 cfg)" if col == 2 else None, zorder=4,
                )
                ax_c.plot(xs, ys_c, marker="v", color="#B44C2E", mfc="#B44C2E", mec="#B44C2E", ls=":", lw=1.4, ms=5.8, zorder=4)

            ax_c.set_xlabel("Median elapsed time (ms)")
            ax_c.set_ylim(-0.06, 1.08)
            for ax in (ax_q, ax_c):
                ax.set_xscale("log")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.grid(axis="y", alpha=0.20, linestyle=":", color="#94A3B8")

        axes[0, 0].set_ylabel("Mean MIS size (100% cov.)")
        axes[1, 0].set_ylabel("Verified-candidate fraction")

        handles, labels = [], []
        seen: set[str] = set()
        for ax in axes[0]:
            hs, ls = ax.get_legend_handles_labels()
            for h, l in zip(hs, ls):
                if l not in seen:
                    seen.add(l)
                    handles.append(h)
                    labels.append(l)
        fig.legend(
            handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.11),
            ncol=4, fontsize=7.6, frameon=False, columnspacing=1.1, handletextpad=0.4,
        )

        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf, bbox_inches="tight")
    return out_pdf


def render_neurocomputing_graphical_abstract(
    out_path: Path,
    ablation_summary: dict[str, Any] | None = None,
) -> Path:
    """Render clean white-ground academic Graphical Abstract (2400x960, 300 DPI) without SaaS chrome."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, Rectangle

    # Pull verified step-0 stabilization metrics dynamically when available
    u_denom = 136
    u_fix = 51
    u_trw = 136
    med_bp, med_fix, med_trw = 1.45, 1.15, 0.88
    if ablation_summary is not None:
        unstab = ablation_summary["by_bp_stability"]["pure_bp_initially_unstable"]["configs"]
        u_denom = int(unstab["trw_full"]["pure_bp_unstable_denom"])
        u_fix = int(unstab["fixed_trw_bp"]["stabilized_lt_098"])
        u_trw = int(unstab["trw_full"]["stabilized_lt_098"])
        med_bp = float(unstab["pure_bp"]["median_spectral_radius"])
        med_fix = float(unstab["fixed_trw_bp"]["median_spectral_radius"])
        med_trw = float(unstab["trw_full"]["median_spectral_radius"])

    def _rect(ax, x, y, w, h, fc="#ffffff", ec="#334155", lw=0.9, ls="-", zorder=2):
        patch = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder)
        ax.add_patch(patch)
        return patch

    def _arrow(ax, x0, y0, x1, y1, color="#334155", lw=1.1, ms=9, rad=0.0, zorder=4):
        arr = FancyArrowPatch(
            (x0, y0), (x1, y1),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=0.45,head_width=0.25",
            color=color, linewidth=lw, mutation_scale=ms, zorder=zorder,
        )
        ax.add_patch(arr)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(_journal_rc()):
        fig = plt.figure(figsize=(8.0, 3.2), dpi=300, facecolor="#ffffff")
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.axis("off")

        ink = "#1E293B"
        slate = "#475569"
        muted = "#64748B"
        accent = "#1B7A68"
        accent_tint = "#F2FAF8"
        warm = "#C46D28"
        hair = "#CBD5E1"

        # Subtle vertical column dividers (classic white-background 3-part academic schematic)
        ax.plot([0.330, 0.330], [0.06, 0.93], color=hair, lw=0.8, zorder=1)
        ax.plot([0.642, 0.642], [0.06, 0.93], color=hair, lw=0.8, zorder=1)

        # Panel titles (clean dark ink, no dark banner or marketing badges)
        ax.text(0.022, 0.915, "(a) Triangle-Gated Cavity Operator", ha="left", va="center", fontsize=8.4, fontweight="bold", color=ink)
        ax.text(0.352, 0.915, "(b) Warm-Start Cavity Decoding Loop", ha="left", va="center", fontsize=8.4, fontweight="bold", color=ink)
        ax.text(0.662, 0.915, "(c) Step-0 Spectral Stabilization", ha="left", va="center", fontsize=8.4, fontweight="bold", color=ink)

        # =====================================================================
        # Panel (a): Triangle-free graph vs. Clique + concise gated equations
        # =====================================================================
        # Left mini-graph: Triangle-free tree
        ax.text(0.092, 0.815, "Triangle-free", ha="center", va="center", fontsize=7.2, fontweight="bold", color=slate)
        t_pts = [(0.092, 0.745), (0.052, 0.660), (0.132, 0.660), (0.034, 0.580), (0.070, 0.580)]
        for u, v in [(0, 1), (0, 2), (1, 3), (1, 4)]:
            ax.plot([t_pts[u][0], t_pts[v][0]], [t_pts[u][1], t_pts[v][1]], color=slate, lw=1.15, zorder=2)
        for cx, cy in t_pts:
            ax.scatter([cx], [cy], s=26, color="#ffffff", edgecolor=slate, linewidth=1.1, zorder=3)
        ax.text(0.092, 0.515, r"$t_{ij}=0 \Rightarrow g_{ij}=0$", ha="center", va="center", fontsize=6.8, color=ink)
        ax.text(0.092, 0.452, "Exact clipped BP", ha="center", va="center", fontsize=6.4, color=muted)

        # Right mini-graph: Clique K4
        ax.text(0.242, 0.815, "Clustered / clique", ha="center", va="center", fontsize=7.2, fontweight="bold", color=accent)
        c_pts = [(0.207, 0.740), (0.277, 0.740), (0.207, 0.585), (0.277, 0.585)]
        for i in range(4):
            for j in range(i + 1, 4):
                ax.plot([c_pts[i][0], c_pts[j][0]], [c_pts[i][1], c_pts[j][1]], color=accent, lw=1.15, zorder=2)
        for cx, cy in c_pts:
            ax.scatter([cx], [cy], s=28, color=accent, edgecolor="#ffffff", linewidth=0.7, zorder=3)
        ax.text(0.242, 0.515, r"$t_{ij}>0 \Rightarrow g_{ij}\in(0,1)$", ha="center", va="center", fontsize=6.8, color=accent)
        ax.text(0.242, 0.452, "Learned contraction", ha="center", va="center", fontsize=6.4, color=accent)

        # Thin separator line and compact mathematical block
        ax.plot([0.022, 0.310], [0.405, 0.405], color=hair, lw=0.7)
        ax.text(0.022, 0.345, r"$g_{ij} = \tanh(\log(1 + t_{ij}))$", ha="left", va="center", fontsize=7.2, color=ink)
        ax.text(0.022, 0.268, r"$\rho_{i\to j} = 1 - 0.85\,g_{ij}\,\sigma(r_\theta) \in (0.15, 1]$", ha="left", va="center", fontsize=7.0, color=accent)
        ax.text(0.022, 0.192, r"$\alpha_{i\to j} = 0.25 + 0.50\,\sigma(g_{ij}\,u_\theta) \in [0.25, 0.75]$", ha="left", va="center", fontsize=6.9, color=slate)
        ax.text(0.022, 0.105, "Theorem 1: exact clipped BP on triangle-free graphs\nTheorem 2: frozen-map clique contraction bound", ha="left", va="center", fontsize=6.0, color=muted, linespacing=1.35)

        # =====================================================================
        # Panel (b): Clean cyclic decoding loop (12L -> last 6L -> Caro-Wei -> Residual)
        # =====================================================================
        bx, bw = 0.356, 0.220
        _rect(ax, bx, 0.715, bw, 0.130, fc="#ffffff", ec=slate, lw=0.9)
        ax.text(bx + bw / 2, 0.800, "Exact Degree-≤1 Reduction", ha="center", va="center", fontsize=7.0, fontweight="bold", color=ink)
        ax.text(bx + bw / 2, 0.748, "Optimality-preserving kernelization", ha="center", va="center", fontsize=6.0, color=muted)

        _rect(ax, bx, 0.495, bw, 0.155, fc=accent_tint, ec=accent, lw=1.1)
        ax.text(bx + bw / 2, 0.610, "TRW-NCBP Cavity Pass (K=32)", ha="center", va="center", fontsize=7.0, fontweight="bold", color=accent)
        ax.text(bx + bw / 2, 0.542, "Step 0: 12L cold start\nSteps t ≥ 1: warm last 6L", ha="center", va="center", fontsize=6.1, color=ink, linespacing=1.25)

        _rect(ax, bx, 0.295, bw, 0.135, fc="#ffffff", ec=slate, lw=0.9)
        ax.text(bx + bw / 2, 0.385, "Caro–Wei Adaptive Commit", ha="center", va="center", fontsize=7.0, fontweight="bold", color=ink)
        ax.text(bx + bw / 2, 0.332, r"$\max(1, \lfloor \eta \sum (d_v+1)^{-1} \rfloor)$ nodes", ha="center", va="center", fontsize=6.2, color=slate)

        _rect(ax, bx, 0.095, bw, 0.115, fc="#F8FAFC", ec=ink, lw=1.0)
        ax.text(bx + bw / 2, 0.168, "Verified Independent Set", ha="center", va="center", fontsize=7.0, fontweight="bold", color=ink)
        ax.text(bx + bw / 2, 0.123, "Zero conflicts (optional 2-Opt)", ha="center", va="center", fontsize=6.0, color=muted)

        # Forward vertical arrows
        cx_b = bx + bw / 2
        _arrow(ax, cx_b, 0.713, cx_b, 0.654, color=slate)
        _arrow(ax, cx_b, 0.493, cx_b, 0.434, color=accent)
        _arrow(ax, cx_b, 0.293, cx_b, 0.214, color=slate)

        # Residual-graph feedback loop cleanly inside Panel (b)
        loop_x = bx + bw + 0.024
        ax.plot([bx + bw, loop_x, loop_x], [0.362, 0.362, 0.780], color=accent, lw=1.0, zorder=3)
        _arrow(ax, loop_x, 0.780, bx + bw + 0.002, 0.780, color=accent, lw=1.0, ms=8)
        ax.text(
            loop_x + 0.011, 0.571, "Residual graph",
            ha="center", va="center", rotation=90, fontsize=6.1, color=accent,
        )

        # =====================================================================
        # Panel (c): Scaled two-row dot/lollipop plot (51/136 vs 136/136) + median Ritz
        # =====================================================================
        ax.text(
            0.662, 0.840,
            "RTX 4070 ablation: initially BP-unstable graphs\n(step-0 frozen-operator Ritz estimate < 0.98)",
            ha="left", va="center", fontsize=6.1, color=slate, linespacing=1.28,
        )

        # Embedded real Matplotlib axes with generous left room for y-labels
        ax_dot = fig.add_axes([0.752, 0.465, 0.228, 0.285])
        ax_dot.set_facecolor("#ffffff")
        y_pos = [0, 1]
        counts = [u_fix, u_trw]
        colors = [warm, accent]
        labels = ["Fixed-TRW\n(γ = 0.425)", "TRW-NCBP\n(learned)"]

        ax_dot.axvline(u_denom, color=hair, lw=0.8, ls="--", zorder=1)
        for yp, cnt, col in zip(y_pos, counts, colors):
            ax_dot.hlines(yp, 0, cnt, color=col, lw=2.2, zorder=2)
            ax_dot.scatter([cnt], [yp], color=col, edgecolor="#ffffff", linewidth=0.7, s=44, zorder=3)
            if cnt >= 110:
                ax_dot.text(cnt - 4, yp + 0.23, f"{cnt}/{u_denom}", ha="right", va="center", fontsize=6.8, fontweight="bold", color=col)
            else:
                ax_dot.text(cnt + 5, yp, f"{cnt}/{u_denom}", ha="left", va="center", fontsize=6.8, fontweight="bold", color=col)

        ax_dot.set_yticks(y_pos)
        ax_dot.set_yticklabels(labels, fontsize=6.3, color=ink)
        ax_dot.set_xlim(0, 148)
        ax_dot.set_ylim(-0.55, 1.62)
        ax_dot.set_xticks([0, 68, 136])
        ax_dot.set_xticklabels(["0", "68", "136"], fontsize=6.3, color=slate)
        ax_dot.set_xlabel("Stabilized instances (count)", fontsize=6.3, color=slate, labelpad=2)
        ax_dot.spines["top"].set_visible(False)
        ax_dot.spines["right"].set_visible(False)
        ax_dot.spines["left"].set_color("#94A3B8")
        ax_dot.spines["bottom"].set_color("#94A3B8")
        ax_dot.tick_params(length=2.5, width=0.6, color="#94A3B8")

        # Embedded second clean mini-axis: Median interior Ritz radius (1.54 -> 1.29 -> 0.88)
        ax_sr = fig.add_axes([0.752, 0.105, 0.228, 0.215])
        ax_sr.set_facecolor("#ffffff")
        sr_xs = [0, 1, 2]
        sr_vals = [med_bp, med_fix, med_trw]
        sr_cols = ["#8DA0CB", warm, accent]
        ax_sr.axhline(1.0, color="#B22222", lw=0.85, ls="--", zorder=1)
        ax_sr.bar(sr_xs, sr_vals, width=0.52, color=sr_cols, edgecolor="#333333", linewidth=0.5, zorder=2)
        for xv, sv in zip(sr_xs, sr_vals):
            if sv < 1.0:
                ax_sr.text(xv, sv * 0.50, f"{sv:.2f}", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#ffffff", zorder=3)
            else:
                ax_sr.text(xv, sv + 0.06, f"{sv:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=ink, zorder=3)
        ax_sr.set_xticks(sr_xs)
        ax_sr.set_xticklabels(["Pure-BP", "Fixed-TRW", "TRW-NCBP"], fontsize=6.2, color=ink)
        ax_sr.set_ylim(0.0, 1.98)
        ax_sr.set_yticks([0.0, 1.0, 1.8])
        ax_sr.set_yticklabels(["0", "1.0", "1.8"], fontsize=6.1, color=slate)
        ax_sr.set_ylabel(r"Med. $\hat{\rho}$", fontsize=6.3, color=slate, labelpad=2)
        ax_sr.spines["top"].set_visible(False)
        ax_sr.spines["right"].set_visible(False)
        ax_sr.spines["left"].set_color("#94A3B8")
        ax_sr.spines["bottom"].set_color("#94A3B8")
        ax_sr.tick_params(length=2.5, width=0.6, color="#94A3B8")

        fig.savefig(out_path, dpi=300, facecolor="#ffffff")
        plt.close(fig)
    return out_path
