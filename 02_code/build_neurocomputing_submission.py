"""Build the Elsevier *Neurocomputing* submission package (elsarticle, single-anonymized).

All quantitative results are loaded deterministically from SHA-256 verified archives:
  - 03_results_and_checkpoints/runs/run_20261205_032131_02b77e03/ (A100 primary suite)
  - 05_asoc_experiments/rtx4070_mechanism_ablation_a100_seed42/ (305-graph same-budget ablation)
  - 05_cor_experiments/rtx4070_full_a100_seed42/ & rtx4070_pcqo_extended_a100_seed42/ (pCQO SATLIB grid)
  - 05_neurocomputing_experiments/rtx4070_external_baselines/ (X2GNN ICLR 2025 & pCQO DIMACS E.1)

Historical archives and previous submission directories are strictly read-only and never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

try:
    import docx
    from docx.shared import Pt, RGBColor
except ImportError:
    docx = None
    Pt = RGBColor = None

from neurocomputing_tex_parts import (
    VERIFIED_REFS_BIB,
    compute_ablation_audit_counts,
    fmt_diff_ci,
    fmt_p_eq,
    fmt_sr,
    latex_escape,
    render_ablation_figure_clean,
    render_external_baselines_figure,
    render_neurocomputing_graphical_abstract,
)

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "01_paper"
RESULTS = ROOT / "03_results_and_checkpoints"
MAIN_TEX = "TRW_NCBP_Neurocomputing.tex"
DEFAULT_ZENODO_CONCEPT_DOI = "https://doi.org/10.5281/zenodo.24868287"
DEFAULT_GITHUB_URL = "https://github.com/00sodj/trw-ncbp"
DEFAULT_POSTAL_ADDRESS = (
    "Qingshuihe Campus, No. 2006 Xiyuan Avenue, West Hi-Tech Zone, "
    "Chengdu, Sichuan 611731, China"
)
DEFAULT_DATE = "December 21, 2026"


# Five Highlights, strictly <= 85 characters each (Elsevier Neurocomputing guideline)
HIGHLIGHTS: tuple[str, ...] = (
    "Triangle-gated cavity updates preserve clipped damped BP on triangle-free graphs.",
    "Of 136 BP-unstable step-0 maps, learned vs. fixed decay stabilize 136 vs. 51.",
    "Caro-Wei adaptive decimation gains 0.96 nodes on average over fixed 6% peeling.",
    "On SATLIB, zero-shot TRW-NCBP matches X2GNN (rb200-300, R=256) at 4.9x speed.",
    "OOD tests show X2GNN (er750) drop and pCQO-MIS variation across tested settings.",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _replace_once(text: str, old: str, new: str) -> str:
    cnt = text.count(old)
    if cnt != 1:
        raise ValueError(f"Expected 1 occurrence of anchor, found {cnt}: {old[:120]!r}")
    return text.replace(old, new, 1)


def _load_external_baselines(ext_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    manifest_p = ext_dir / "manifest.json"
    obs_p = ext_dir / "observations.json"
    sum_p = ext_dir / "summary.json"
    for p in (manifest_p, obs_p, sum_p):
        if not p.is_file():
            raise FileNotFoundError(f"Missing external baseline artifact: {p}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    if _sha256(obs_p) != manifest["artifacts_sha256"]["observations.json"]:
        raise ValueError("External baseline observations.json SHA-256 mismatch")
    if _sha256(sum_p) != manifest["artifacts_sha256"]["summary.json"]:
        raise ValueError("External baseline summary.json SHA-256 mismatch")
    return manifest, json.loads(obs_p.read_text(encoding="utf-8")), json.loads(sum_p.read_text(encoding="utf-8"))


def build_abstract_tex(
    ablation_summary: dict[str, Any],
    ext_summary: dict[str, Any],
) -> str:
    """Single-paragraph Neurocomputing abstract, strictly <= 250 words."""
    ov_cmp = ablation_summary["overall"]["paired_comparisons"]
    unstab = ablation_summary["by_bp_stability"]["pure_bp_initially_unstable"]
    u_cfg = unstab["configs"]
    u_denom = u_cfg["trw_full"]["pure_bp_unstable_denom"]
    u_fix = u_cfg["fixed_trw_bp"]["stabilized_lt_098"]
    u_trw = u_cfg["trw_full"]["stabilized_lt_098"]
    fix_gain = ov_cmp["trw_full_minus_fixed_trw_bp"]["mean_diff"]
    cw_gain = ov_cmp["trw_full_minus_trw_fixed_peel"]["mean_diff"]

    ext_map = {(r["family"], r["profile"]): r for r in ext_summary["by_family_profile"]}
    x2_sat_256 = ext_map[("SATLIB", "x2gnn_rb200-300_k8_R256")]
    pcqo_dim_30 = ext_map[("DIMACS", "pcqo_dimacs_30s")]

    return (
        "Hard-core cavity belief propagation (BP) is accurate on locally tree-like instances of the maximum "
        "independent set (MIS) problem, yet loses fixed-point stability on clustered or clique-rich graphs where "
        "short cycles amplify feedback. We propose Tree-Reweighted Neural Cavity Belief Propagation (TRW-NCBP), "
        "a directed-edge cavity architecture coupling non-backtracking neighbor aggregation with learned "
        "multiplicative attenuation, additive field shifts, and bounded damping modulated by a structural triangle "
        "gate. Under matched initialization and clipping, the gate preserves clipped, damped BP identically on "
        "triangle-free graphs, while a frozen-parameter linearization yields a Hashimoto spectral contraction "
        "condition on isolated cliques. Decoding combines $K=32$ parallel replicas, exact degree-$\\le 1$ "
        "kernelization, and Caro--Wei adaptive decimation with Warm-Start continuation, trained self-supervised "
        "on 96 small synthetic graphs ($N=160$) without exact labels. On archival A100 benchmarks ($N\\le 1{,}209$), "
        "step-0 frozen-operator Ritz estimates fall below $0.98$ on all $131/131$ eligible synthetic and $5/5$ "
        "DIMACS instances initially unstable under Pure-BP; raw decoding attains $98.94\\%$ of optimum on SATLIB "
        "and $92.69\\%$ ($92.87\\%$ with 2-Opt) on DIMACS. A same-budget $305$-graph RTX~4070 ablation confirms "
        f"$100\\%$ feasibility and separates joint learned corrections ({u_trw}/{u_denom} stabilized vs.\\ "
        f"{u_fix}/{u_denom} for fixed decay $\\gamma=0.425$; ${fix_gain:+.2f}$ nodes) from Caro--Wei decimation "
        f"(${cw_gain:+.2f}$ nodes over fixed $6\\%$ peeling). Paired $90$-graph RTX~4070 comparisons against "
        "X$^2$GNN (ICLR~2025) and pCQO-MIS (ICML~2025) map cross-distribution accuracy and latency trade-offs: "
        f"TRW-NCBP matches X$^2$GNN (\\texttt{{rb200-300}}, {x2_sat_256['mean_size_when_feasible']:.2f}) on SATLIB "
        f"at $4.9\\times$ lower latency, while pCQO-MIS reaches {pcqo_dim_30['mean_pct_opt_when_feasible']:.2f}\\% "
        "on DIMACS under Appendix~E.1 settings."
    )


def build_theorems_tex(src_overleaf: Path) -> str:
    """Clean deduplicated Theoretical Analysis section (removes §3.1/§4.1 equation duplication and fixes notation)."""
    raw = (src_overleaf / "TRW_NCBP_Theorems_and_Proofs.tex").read_text(encoding="utf-8")

    # Replace redundant Section 4.1 setup with concise cross-reference to Section 3.1 Eqs.
    old_setup_start = raw.index(r"\subsection{Setup and Operator Notation}")
    old_thm1_start = raw.index(r"\subsection{Theorem 1: Exact Bethe Preservation on Triangle-Free Graphs}")
    clean_setup = r"""\subsection{Setup and Operator Notation}
Let $G = (V, E)$ be an undirected simple graph with $|V| = N$, $|E| = M$, directed edge set $\vec{E}$ ($|\vec{E}| = 2M$), precomputed graph-level triangle counts $t_{ij} = |\mathcal{N}_G(i) \cap \mathcal{N}_G(j)|$, structural edge gates $g_{ij} = \tanh(\log(1+t_{ij})) \in [0, 1)$, and active node gates $g_i = \tanh(\bar{c}_i)$ as defined in Section~\ref{sec:method}. Each TRW-NCBP layer applies the clipped operator $\mathcal{T}_\theta^{(\ell)} : \mathbb{R}^{2M} \to \mathbb{R}^{2M}$ given by Eqs.~\eqref{eq:rho_def}--\eqref{eq:trw_update}, followed by the final-layer node marginal readout Eq.~\eqref{eq:readout}. Whenever $|\vec{E}| = 0$ (edgeless graphs), cavity updates are vacuous and the readout reduces directly to $p_i = \sigma(\mathrm{clip}_{[-10,10]}(\mu + g_i \psi_\theta(0,0,0)))\,m_i$.

"""
    text = raw[:old_setup_start] + clean_setup + raw[old_thm1_start:]

    # Fix legacy citations (\citep -> \cite) and Round 10 phrase
    text = text.replace(
        r"under the Round~10 \textsc{5-Reg-200} controlled ablation protocol",
        r"under the historical L4 \textsc{5-Reg-200} controlled ablation protocol (Appendix~\ref{app:l4_ablation})",
    )
    text = text.replace(r"~\citep{", r"~\cite{")
    text = text.replace(r"\citep{", r"\cite{")
    text = text.replace(r"Caro-Wei", r"Caro--Wei")

    # Clarify empty-edge convention and uniform damping in Theorem 2 statement
    text = _replace_once(
        text,
        r"Let $h^* \in (-12, 12)^{2M}$ be an interior fixed point of the frozen-parameter map $\mathcal{F}_{\rho,\alpha,\Delta h}$, let $s_e = \sigma(h_e^*) \in (0, 1)$, and set $s_{\max} = \max_{e \in \vec{E}} s_e$ and $\bar{\rho} = \max_{e \in \vec{E}} \rho_e$. Then:",
        r"Assume $|\vec{E}| > 0$ (if $|\vec{E}| = 0$, the update is vacuous and $\rho_{\mathrm{spec}} = 0$). Let $h^* \in (-12, 12)^{2M}$ be an interior fixed point of the frozen-parameter map $\mathcal{F}_{\rho,\alpha,\Delta h}$, let $s_e = \sigma(h_e^*) \in (0, 1)$ denote the directed-edge cavity response (distinct from the node marginal $p_i$), and set $s_{\max} = \max_{e \in \vec{E}} s_e$ and $\bar{\rho} = \max_{e \in \vec{E}} \rho_e$. Then:",
    )
    text = _replace_once(
        text,
        r"\item \textbf{Sufficient Contraction Condition.} For uniform damping $\alpha \in (0, 1]$,",
        r"\item \textbf{Sufficient Contraction Condition (Uniform Damping).} Under uniform damping $\alpha_{e} \equiv \alpha \in (0, 1]$,",
    )
    text = _replace_once(
        text,
        r"Note that in the full neural network~\eqref{eq:trw_update}, $\rho^{(\ell)}$, $\alpha^{(\ell)}$, and $\Delta h^{(\ell)}$ depend on $(h^{(\ell-1)}, h^{(\ell-1)}_{\mathrm{rev}}, \tilde{S}^{(\ell-1)})$",
        r"Note that in the full neural network~\eqref{eq:trw_update}, $\rho^{(\ell)}$, $\alpha^{(\ell)}$, and $\Delta h^{(\ell)}$ depend on $(h^{(\ell-1)}, h^{(\ell-1)}_{\mathrm{rev}}, \tilde{S}^{(\ell-1)})$ (introducing reverse-edge dependence through the MLP parameters)",
    )
    return text


def build_complexity_tex() -> str:
    """Exact complexity breakdown matching graphs.py and solvers.py."""
    return r"""\subsection{Computational Complexity and Memory Footprint}
\label{sec:complexity}
To clarify practical scaling alongside Theorems~\ref{thm:bethe_preservation}--\ref{thm:kernel_carowei}, we summarize the asymptotic time and memory costs of TRW-NCBP on an undirected graph $G=(V,E)$ with $|V|=N$, $|E|=M$, hidden width $H=24$, message-passing depth $L \in \{L_{\mathrm{cold}}, L_{\mathrm{warm}}\}$, and $K$ parallel replicas:
\begin{itemize}
    \item \textbf{One-Time Triangle Preprocessing.} Computing exact edge triangle counts $t_{ij}=|\mathcal{N}_G(i)\cap\mathcal{N}_G(j)|$ via hash-set adjacency intersection (\texttt{adj\_sets[u] \& adj\_sets[v]}) takes expected $O\!\big(\sum_{\{i,j\}\in E}\min(d_i, d_j)\big) \subseteq O(M^{3/2})$ host time once per graph and stores one scalar $c_{ij}=\log(1+t_{ij})$ per directed edge ($O(M)$ memory).
    \item \textbf{Single Batched Directed-Edge Cavity Pass.} Because Eq.~\eqref{eq:cavity_sum} uses reverse-edge subtraction over $2M$ directed edges rather than materializing the $2M\times 2M$ Hashimoto matrix, each layer performs $O(K(MH + N))$ work and a single batched $L$-layer forward call requires $O\!\big(K[L(MH + N) + NH]\big)$ time and $O(K(MH + N))$ device memory. With $H=24$, $K=32$, and $L_{\mathrm{warm}}=6$, all tested instances ($N \le 1{,}209$) fit comfortably within $8\text{\,GB}$ laptop GPU memory.
    \item \textbf{Incremental Kernelization and Sequential Decimation Overhead.} Across all $T$ decimation rounds of $K$ replicas, each vertex and edge is deleted at most once per replica, so cumulative vertex/edge deletions and neighbor-degree updates cost $O(K(N + M))$ host time. In the current Python/PyTorch implementation, each decimation round additionally rescans active sets to initialize low-degree queues, builds the $K\times N$ active mask, computes Caro--Wei sums, and transfers length-$N$ sorted indices from GPU to CPU, adding $O(TKN)$ worst-case host/transfer work and $O(TKN \log N)$ GPU argsort work. By Theorem~\ref{thm:kernel_carowei}, $T = O(\log N)$ whenever residual average degrees remain bounded for fixed $\eta > 0$, yielding $O\!\big(T K [L_{\mathrm{warm}}(MH+N)+NH]\big)$ cumulative neural work. All empirical runtime claims are scoped to the tested graph scales ($N \le 1{,}000$ synthetic, $N \le 1{,}209$ public).
\end{itemize}
"""


def build_evidence_tex(
    ablation_manifest: dict[str, Any],
    ablation_summary: dict[str, Any],
    ablation_audit: dict[str, Any],
    profile: dict[str, Any],
    budget_summary_rows: list[dict[str, Any]],
    structure: dict[str, Any],
    cor_manifest: dict[str, Any],
    extended: dict[str, Any] | None,
    ext_manifest: dict[str, Any],
    ext_summary: dict[str, Any],
) -> str:
    """Build Sections 5.5 (305-graph ablation) and 5.6 (90-graph RTX 4070 external baselines + transitivity)."""
    overall = ablation_summary["overall"]
    ov_cfg = overall["configs"]
    ov_cmp = overall["paired_comparisons"]
    unstab = ablation_summary["by_bp_stability"]["pure_bp_initially_unstable"]
    u_cfg = unstab["configs"]
    u_cmp = unstab["paired_comparisons"]
    gpu_abl = latex_escape(ablation_manifest["gpu"])
    gamma = ablation_manifest["fixed_rho_gamma"]

    w_bp, t_bp, l_bp = ablation_audit["trw_vs_bp_wtl"]
    rest_st = ablation_audit["rest_status"]
    sat_bp_st = ablation_audit["satlib_bp_status"]
    sat_trw_st = ablation_audit["satlib_trw_status"]

    fam_rows = []
    for fam, rec in ablation_summary["by_family"].items():
        c = rec["configs"]
        p = rec["paired_comparisons"]
        fam_rows.append(
            f"{latex_escape(fam)} ({rec['instances']}) & "
            f"{c['pure_bp']['mean_size']:.2f} & "
            f"{c['fixed_trw_bp']['mean_size']:.2f} & "
            f"{c['trw_fixed_peel']['mean_size']:.2f} & "
            f"\\textbf{{{c['trw_full']['mean_size']:.2f}}} & "
            f"{fmt_diff_ci(p['trw_full_minus_fixed_trw_bp'])} & "
            f"{fmt_diff_ci(p['trw_full_minus_trw_fixed_peel'])} & "
            f"{fmt_sr(c['pure_bp']['median_spectral_radius'])} / "
            f"{fmt_sr(c['fixed_trw_bp']['median_spectral_radius'])} / "
            f"{fmt_sr(c['trw_full']['median_spectral_radius'])} \\\\"
        )

    strata_rows = []
    t_cuts = ablation_summary["by_transitivity"]["tertile_cutoffs"]
    strata_defs = [
        (f"Low transitivity ($\\le {t_cuts[0]:.3f}$)", ablation_summary["by_transitivity"]["strata"]["low_transitivity"]),
        (f"Mid transitivity ($({t_cuts[0]:.3f}, {t_cuts[1]:.3f}]$)", ablation_summary["by_transitivity"]["strata"]["mid_transitivity"]),
        (f"High transitivity ($> {t_cuts[1]:.3f}$)", ablation_summary["by_transitivity"]["strata"]["high_transitivity"]),
        ("Pure-BP initially unstable ($\\hat{\\rho}_{\\mathrm{BP}} > 1.02$)", unstab),
        ("Not initially BP-unstable$^{\\ddagger}$", ablation_summary["by_bp_stability"]["pure_bp_stable_or_non_interior"]),
    ]
    for label, rec in strata_defs:
        c = rec["configs"]
        p = rec["paired_comparisons"]
        denom = c["trw_full"]["pure_bp_unstable_denom"]
        stab_txt = (
            f"{c['fixed_trw_bp']['stabilized_lt_098']}/{denom} vs.\\ {c['trw_full']['stabilized_lt_098']}/{denom}"
            if denom > 0
            else "--"
        )
        strata_rows.append(
            f"{label} ({rec['instances']}) & "
            f"{fmt_diff_ci(p['trw_full_minus_pure_bp'])} & "
            f"{fmt_diff_ci(p['trw_full_minus_fixed_trw_bp'])} & "
            f"{fmt_diff_ci(p['trw_full_minus_trw_fixed_peel'])} & "
            f"{stab_txt} & "
            f"{c['trw_full']['median_elapsed_ms']:.0f} \\\\"
        )

    # Section 5.6 unified RTX 4070 external baseline table (all 90 instances)
    ext_map = {(r["family"], r["profile"]): r for r in ext_summary["by_family_profile"]}
    core_map = {(p["family"], p["method"], p["effort"]): p for p in profile["profiles"]}
    ext_pcqo_250 = (
        {p["family"]: p for p in extended["profiles"] if p["method"] == "pcqo_torch" and p["effort"] == 250}
        if extended
        else {}
    )

    ext_rows: list[str] = []
    for fam in ("RB-Inspired-500", "SATLIB", "DIMACS"):
        def _add_core(method: str, effort: int, label: str) -> None:
            p = core_map[(fam, method, effort)]
            feas = f"{p['feasible']}/{p['attempts']}"
            sz = "--" if p["mean_size"] is None else f"{p['mean_size']:.2f}"
            if p["feasible"] < p["attempts"]:
                feas += r"$^{\dagger}$"
                if p["mean_size"] is not None:
                    sz += r"$^{\dagger}$"
            pct = "--"
            if fam == "SATLIB" and p["mean_size"] is not None:
                pct = f"{100.0 * p['mean_size'] / 403.0:.2f}\\%"
            elif fam == "DIMACS" and method in ("trw", "pure_bp") and p["feasible"] == p["attempts"]:
                # Pull verified %OPT from 305-graph RTX ablation summary for TRW/Pure-BP
                cfg_key = "trw_full" if method == "trw" else "pure_bp"
                pct = f"{ablation_summary['by_family']['DIMACS']['configs'][cfg_key]['mean_pct_opt']:.2f}\\%"
            ext_rows.append(
                f"{latex_escape(fam)} & {label} & {feas} & {sz} & {pct} & {p['median_elapsed_ms']:.0f} \\\\"
            )

        _add_core("trw", 32, r"\textbf{TRW-NCBP ($K=32$)}")
        _add_core("pure_bp", 32, r"Pure-BP ($K=32$)")
        _add_core("greedy_2opt", 32, r"MS-G+2-Opt ($K=32$, CPU)")

        for prof_key, label in [
            ("x2gnn_rb200-300_k8_R64", r"X$^2$GNN (\texttt{rb200-300}, $8\times 64$)"),
            ("x2gnn_rb200-300_k8_R256", r"X$^2$GNN (\texttt{rb200-300}, $8\times 256$)"),
            ("x2gnn_er750_k8_R64", r"X$^2$GNN (\texttt{er750}, $8\times 64$)"),
            ("x2gnn_er750_k8_R256", r"X$^2$GNN (\texttt{er750}, $8\times 256$)"),
        ]:
            r = ext_map[(fam, prof_key)]
            pct = "--" if r["mean_pct_opt_when_feasible"] is None else f"{r['mean_pct_opt_when_feasible']:.2f}\\%"
            ext_rows.append(
                f"{latex_escape(fam)} & {label} & {r['feasible']}/{r['instances']} & "
                f"{r['mean_size_when_feasible']:.2f} & {pct} & {r['median_elapsed_ms']:.0f} \\\\"
            )

        _add_core("pcqo_torch", 32, r"pCQO-MIS FP32 (SATLIB cfg, 32b)")
        if fam in ext_pcqo_250:
            ep = ext_pcqo_250[fam]
            feas = f"{ep['feasible']}/{ep['attempts']}"
            sz = "--" if ep["mean_size"] is None else f"{ep['mean_size']:.2f}"
            if ep["feasible"] < ep["attempts"]:
                feas += r"$^{\dagger}$"
                if ep["mean_size"] is not None:
                    sz += r"$^{\dagger}$"
            pct = f"{100.0 * ep['mean_size'] / 403.0:.2f}\\%" if (fam == "SATLIB" and ep["mean_size"] is not None) else "--"
            ext_rows.append(
                f"{latex_escape(fam)} & pCQO-MIS FP32 (SATLIB cfg, 250b) & {feas} & {sz} & {pct} & {ep['median_elapsed_ms']:.0f} \\\\"
            )
        for prof_key, label in [
            ("pcqo_dimacs_1s", r"pCQO-MIS FP32 (DIMACS E.1, 1\,s)"),
            ("pcqo_dimacs_30s", r"pCQO-MIS FP32 (DIMACS E.1, 30\,s)"),
        ]:
            if (fam, prof_key) in ext_map:
                r = ext_map[(fam, prof_key)]
                pct = "--" if r["mean_pct_opt_when_feasible"] is None else f"{r['mean_pct_opt_when_feasible']:.2f}\\%"
                ext_rows.append(
                    f"{latex_escape(fam)} & {label} & {r['feasible']}/{r['instances']} & "
                    f"{r['mean_size_when_feasible']:.2f} & {pct} & {r['median_elapsed_ms']:.0f} \\\\"
                )
        if fam != "DIMACS":
            ext_rows.append(r"\midrule")

    # Key numbers for prose in Section 5.6
    sat_trw = core_map[("SATLIB", "trw", 32)]
    sat_pcqo32 = core_map[("SATLIB", "pcqo_torch", 32)]
    sat_pcqo250 = ext_pcqo_250["SATLIB"]
    x2_sat_64 = ext_map[("SATLIB", "x2gnn_rb200-300_k8_R64")]
    x2_sat_256 = ext_map[("SATLIB", "x2gnn_rb200-300_k8_R256")]
    x2_sat_er64 = ext_map[("SATLIB", "x2gnn_er750_k8_R64")]
    x2_sat_er256 = ext_map[("SATLIB", "x2gnn_er750_k8_R256")]
    x2_rb_64 = ext_map[("RB-Inspired-500", "x2gnn_rb200-300_k8_R64")]
    x2_rb_256 = ext_map[("RB-Inspired-500", "x2gnn_rb200-300_k8_R256")]
    x2_rb_er64 = ext_map[("RB-Inspired-500", "x2gnn_er750_k8_R64")]
    x2_dim_64 = ext_map[("DIMACS", "x2gnn_rb200-300_k8_R64")]
    x2_dim_256 = ext_map[("DIMACS", "x2gnn_rb200-300_k8_R256")]
    x2_dim_er64 = ext_map[("DIMACS", "x2gnn_er750_k8_R64")]
    pcqo_dim_1 = ext_map[("DIMACS", "pcqo_dimacs_1s")]
    pcqo_dim_30 = ext_map[("DIMACS", "pcqo_dimacs_30s")]
    pcqo_rb_1 = ext_map[("RB-Inspired-500", "pcqo_dimacs_1s")]
    rb_trw = core_map[("RB-Inspired-500", "trw", 32)]
    dim_trw = core_map[("DIMACS", "trw", 32)]

    sat_pair = min(
        (p for p in profile["highest_effort_joint_deadlines"] if p["family"] == "SATLIB"),
        key=lambda p: abs(p["budget_ms"] - 1000),
    )
    rb_1s_trw = next(
        p for p in budget_summary_rows
        if p["family"] == "RB-Inspired-500" and p["method"] == "trw" and p["effort"] == 32 and p["budget_ms"] == 1000
    )

    agreement = [row for row in profile.get("archived_a100_raw_k32", []) if row["method"] == "trw"]
    matched_a100 = sum(row["exact_size_matches"] for row in agreement)
    total_a100 = sum(row["instances"] for row in agreement)
    max_diff_a100 = max(row["max_abs_size_difference"] for row in agreement)

    corr_rows = []
    for family, p in structure["summary"].items():
        rho = p["spearman_transitivity_vs_quality_gain"]
        coeff = "--" if rho is None else f"${rho:.2f}$"
        corr_rows.append(
            f"{latex_escape(family)} & {p['n']} & {p['mean_transitivity']:.3f} & ${p['mean_quality_gain_nodes']:+.2f}$ & {coeff} \\\\"
        )

    u_denom = u_cfg["trw_full"]["pure_bp_unstable_denom"]
    u_fixed_stab = u_cfg["fixed_trw_bp"]["stabilized_lt_098"]
    u_trw_stab = u_cfg["trw_full"]["stabilized_lt_098"]
    gpu_cor = latex_escape(ext_manifest["gpu"] or cor_manifest["gpu"])
    sat_speedup_256 = x2_sat_256["median_elapsed_ms"] / sat_trw["median_elapsed_ms"]

    return (
        r"""\subsection{Same-Budget Mechanism Ablation Across All 305 Test Graphs}
\label{sec:mechanism_ablation}
To separate the effects of joint learned neural corrections $(\rho_\theta, \Delta h_\theta, \alpha_\theta, \psi_\theta)$, a single unlearned analytical reweighting rule, and Caro--Wei adaptive decimation under a strictly matched decoding budget, we evaluated all $305$ held-out and public test graphs ($245$ synthetic across six families, $50$ \textsc{SATLIB}, and $10$ \textsc{DIMACS}) on """
        + gpu_abl
        + rf""" using the verified A100 seed-42 weights, identical degree-$\le 1$ kernelization, $K=32$ replicas, $L_{{\mathrm{{warm}}}}=6$, and decoding seed~$42$. Four configurations were paired on every instance: (i) \textsc{{Pure-BP}} with Caro--Wei decimation; (ii) \textsc{{Fixed-TRW-BP}}, an unlearned analytical baseline retaining the identical triangle gate $g_{{ij}}$ with fixed attenuation $\rho_{{i\to j}} = 1 - {gamma:.3f}\,g_{{ij}}$ (the midpoint of TRW-NCBP's $[0, 0.85]$ attenuation range), $\Delta h=0$, $\alpha=0.5$, and zero readout correction; (iii) \textsc{{TRW (Fixed-6\%)}} combining the learned A100 checkpoint with fixed $6\%$ peeling; and (iv) \textsc{{TRW (Full)}} combining the learned checkpoint with Caro--Wei decimation. Wall-clock timings were synchronized on pre-converted graph tensors with \texttt{{audit\_spectral=False}}, while step-0 Theorem~\ref{{thm:contraction}} frozen-operator spectral audits ran separately outside inference timing.

All four configurations achieved $305/305$ ($100\%$) verified independent-set feasibility across all eight suites ($1{{,}}220/1{{,}}220$ runs). Across the $305$-graph pool (weighted equally per graph from $N=125$ to $1{{,}}209$), \textsc{{TRW (Full)}} averaged {ov_cfg['trw_full']['mean_size']:.2f} nodes (median {ov_cfg['trw_full']['median_elapsed_ms']:.1f}\,ms) versus {ov_cfg['pure_bp']['mean_size']:.2f} for \textsc{{Pure-BP}} (median {ov_cfg['pure_bp']['median_elapsed_ms']:.1f}\,ms; {fmt_diff_ci(ov_cmp['trw_full_minus_pure_bp'])}, two-sided paired Wilcoxon ${fmt_p_eq(ov_cmp['trw_full_minus_pure_bp']['wilcoxon_p_two_sided'])}$; {w_bp} wins, {t_bp} ties, {l_bp} losses), {ov_cfg['fixed_trw_bp']['mean_size']:.2f} for unlearned \textsc{{Fixed-TRW-BP}} (median {ov_cfg['fixed_trw_bp']['median_elapsed_ms']:.1f}\,ms; {fmt_diff_ci(ov_cmp['trw_full_minus_fixed_trw_bp'])}, ${fmt_p_eq(ov_cmp['trw_full_minus_fixed_trw_bp']['wilcoxon_p_two_sided'])}$), and {ov_cfg['trw_fixed_peel']['mean_size']:.2f} for \textsc{{TRW (Fixed-6\%)}} (median {ov_cfg['trw_fixed_peel']['median_elapsed_ms']:.1f}\,ms; {fmt_diff_ci(ov_cmp['trw_full_minus_trw_fixed_peel'])}, ${fmt_p_eq(ov_cmp['trw_full_minus_trw_fixed_peel']['wilcoxon_p_two_sided'])}$). Because both \textsc{{Fixed-TRW-BP}} and \textsc{{TRW (Full)}} share the same structural gate $g_{{ij}}$, their contrast isolates the joint learned neural corrections against a single fixed analytical attenuation setting rather than isolating $g_{{ij}}$ alone. On the {u_denom} instances where \textsc{{Pure-BP}}'s step-0 frozen map was initially unstable ($\hat{{\rho}}_{{\mathrm{{BP}}}} > 1.02$), \textsc{{Fixed-TRW-BP}} brought {u_fixed_stab}/{u_denom} Ritz estimates below $0.98$, whereas learned \textsc{{TRW (Full)}} brought {u_trw_stab}/{u_denom} below $0.98$ (median interior $\hat{{\rho}}$: {fmt_sr(u_cfg['pure_bp']['median_spectral_radius'])} $\to$ {fmt_sr(u_cfg['fixed_trw_bp']['median_spectral_radius'])} $\to$ {fmt_sr(u_cfg['trw_full']['median_spectral_radius'])}) while yielding {fmt_diff_ci(u_cmp['trw_full_minus_fixed_trw_bp'])} nodes over \textsc{{Fixed-TRW-BP}} and {fmt_diff_ci(u_cmp['trw_full_minus_trw_fixed_peel'])} over fixed $6\%$ peeling. Note also that on \textsc{{DIMACS}}, \textsc{{Pure-BP}} and \textsc{{TRW (Full)}} share the same raw mean size ($26.00$ vs.\ $26.00$ nodes on RTX~4070) even though \textsc{{TRW (Full)}} achieves higher mean approximation ratio ($92.69\%$ vs.\ $90.67\%$ on RTX~4070; $90.44\%$ on A100), because percentage-of-OPT weights small-optimum instances such as \texttt{{keller4}} ($11/11$ vs.\ $7/11$) more heavily than larger-optimum instances such as \texttt{{p\_hat300-3}} ($34/36$ vs.\ $36/36$). Tables~\ref{{tab:ablation_305_family}}--\ref{{tab:ablation_305_strata}} and Fig.~\ref{{fig:ablation_305}} report the complete family-level and stratified breakdowns.

\begin{{table}}[tbp]
\centering\scriptsize
\setlength{{\tabcolsep}}{{3pt}}
\caption{{Same-budget $305$-graph mechanism ablation on {gpu_abl} ($K=32$, $L_{{\mathrm{{warm}}}}=6$, A100 seed-42 weights; $100\%$ verified feasibility across $1{{,}}220$ runs). Paired differences give mean and $95\%$ percentile bootstrap CI ($2{{,}}000$ resamples). The rightmost column lists median interior step-0 frozen-operator Ritz estimates ($\hat{{\rho}}$) for Pure-BP / Fixed-TRW ($\gamma={gamma:.3f}$) / TRW (Full); dashes mark (method, family) cells with no interior fixed point (on \textsc{{SATLIB}}, Pure-BP has {sat_bp_st.get('ok', 0)}/50 interior \texttt{{ok}}, {sat_bp_st.get('outside_interior', 0)} \texttt{{outside\_interior}}, and {sat_bp_st.get('fp_not_converged', 0)} \texttt{{fp\_not\_converged}}; TRW (Full) has {sat_trw_st.get('outside_interior', 0)} \texttt{{outside\_interior}} and {sat_trw_st.get('fp_not_converged', 0)} \texttt{{fp\_not\_converged}}).}}
\label{{tab:ablation_305_family}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrccc}}
\toprule
Family ($n$) & Pure-BP & Fixed-TRW & TRW (6\%) & \textbf{{TRW (Full)}} & Full $-$ Fixed-TRW [95\% CI] & Full $-$ TRW (6\%) [95\% CI] & Med.\ $\hat{{\rho}}$ (BP / Fix / TRW) \\
\midrule
"""
        + "\n".join(fam_rows)
        + rf"""
\bottomrule
\end{{tabular}}}}
\end{{table}}

\begin{{table}}[tbp]
\centering\scriptsize
\setlength{{\tabcolsep}}{{3.5pt}}
\caption{{Stratified mechanism ablation across transitivity tertiles and step-0 Pure-BP spectral classification ($305$ graphs, $K=32$, $L_{{\mathrm{{warm}}}}=6$). ``Stab.\ $<0.98$'' compares frozen-operator Ritz counts below $0.98$ on initially Pure-BP unstable instances ($\hat{{\rho}}_{{\mathrm{{BP}}}} > 1.02$): unlearned Fixed-TRW-BP ($\gamma={gamma:.3f}$) vs.\ learned TRW (Full). $^{{\ddagger}}$The {ablation_audit['n_rest']} instances not classified as initially BP-unstable comprise {rest_st.get('ok', 0)} interior \texttt{{ok}} ($\hat{{\rho}}_{{\mathrm{{BP}}}} \le 1.02$), {rest_st.get('outside_interior', 0)} \texttt{{outside\_interior}}, {rest_st.get('fp_not_converged', 0)} \texttt{{fp\_not\_converged}}, and {rest_st.get('eig_not_converged', 0)} \texttt{{eig\_not\_converged}}.}}
\label{{tab:ablation_305_strata}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lccccc}}
\toprule
Stratum ($n$) & Full $-$ Pure-BP [95\% CI] & Full $-$ Fixed-TRW [95\% CI] & Full $-$ TRW (6\%) [95\% CI] & Stab.\ $<0.98$ (Fix vs.\ TRW) & Med.\ ms (TRW) \\
\midrule
"""
        + "\n".join(strata_rows)
        + r"""
\bottomrule
\end{tabular}}
\end{table}

\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth,height=0.46\textheight,keepaspectratio]{fig_mechanism_ablation_305.pdf}
\caption{Same-budget mechanism ablation across $305$ test graphs ($K=32$, $L_{\mathrm{warm}}=6$, seed~$42$). (a) Family-wise paired mean MIS size differences with $95\%$ bootstrap CIs. (b) Median interior step-0 frozen-operator Ritz estimates; \texttt{NA} marks (method, family) entries with no interior fixed point (\textsc{SATLIB} Fixed-TRW and TRW).}
\label{fig:ablation_305}
\end{figure}

\subsection{Single-Machine External Neural and Continuous Baselines}
\label{sec:external_baselines}
To benchmark TRW-NCBP directly against modern learning-based and continuous GPU MIS solvers under a unified single-machine timing boundary, we evaluated all $30$ \textsc{RB-Inspired-500}, $50$ \textsc{SATLIB}, and $10$ \textsc{DIMACS} instances ($90$ graphs matching the archived A100 edge-set hashes) on """
        + gpu_cor
        + rf""". Wall-clock timing spans per-instance graph-to-tensor conversion, device transfers, solving, and synchronized independent verification; common graph parsing and one-time model loading lie outside that window. Alongside \textsc{{TRW-NCBP}} (A100 seed-42 weights), \textsc{{Pure-BP}}, and CPU \textsc{{MS-G+2-Opt}}, we evaluate two recent open-source GPU baselines:
\begin{{enumerate}}
    \item \textbf{{X$^2$GNN (ICLR~2025, Unsupervised GNN)~\cite{{acikalin2025learning}}.}} Using a verified pure-PyTorch inference port of the upstream \texttt{{GINCrossGATResEval}} (\texttt{{undirected\_pair}}) architecture with \texttt{{strict=True}} loading of two official pretrained checkpoints---\texttt{{rb200-300.pt}} (trained unsupervised on RB~$200$--$300$) and \texttt{{er750.pt}} (trained unsupervised on ER~$700$--$800$)---we evaluate both a fast recurrence profile ($k_2=8, R=64$) and the official \texttt{{pretrained.sh}} profile ($k_2=8, R=256$), accepting only candidates passing exact edge-conflict verification after upstream \texttt{{refine\_mis\_vector}} (peak VRAM $\le 155$\,MiB).
    \item \textbf{{pCQO-MIS (ICML~2025, FP32 PyTorch)~\cite{{alkhouri2025pcqo}}.}} Following the upstream C++ implementation's thresholding (\texttt{{position > 0.5}}, as opposed to \texttt{{> 0}} in the paper's Algorithm~1) and exact maximality check (which is equivalent in exact arithmetic to the upstream $nA - A_{{\bar{{G}}}}$ fixed-point filter on simple graphs), we test both: (a) a \emph{{fixed-parameter cross-distribution stress test}} applying the published \textsc{{SATLIB}} configuration ($\alpha=0.0003, \beta=0.875, \gamma=900, T=30, \sigma=2.25$, $256$ starts; $1, 8, 32$ batches plus a separate $250$-batch run) across all three suites, and (b) the \emph{{official Appendix~E.1 \textsc{{DIMACS}} configuration}} ($\alpha=0.01, \beta=0.3, \gamma=500, \gamma'=1, T=500, \sigma=2.25$, retaining $256$ starts from the public repository) under $1\,\text{{s}}$ and official $30\,\text{{s}}$ per-graph budgets on \textsc{{DIMACS}} (and $1\,\text{{s}}$ on \textsc{{RB-Inspired-500}}), discarding any batch finishing after deadline.
\end{{enumerate}}

Table~\ref{{tab:external_baselines}} and Fig.~\ref{{fig:external_baselines}} summarize the $90$-instance single-machine comparison:
\begin{{itemize}}
    \item \textbf{{Comparison vs.\ X$^2$GNN (ICLR~2025).}} Every X$^2$GNN run achieved $100\%$ verified feasibility ($360/360$ runs). On \textsc{{SATLIB}}, \textsc{{TRW-NCBP}} ({sat_trw['mean_size']:.2f} in {sat_trw['median_elapsed_ms']:.0f}\,ms) outperforms X$^2$GNN (\texttt{{rb200-300}}, $8\times 64$: {x2_sat_64['mean_size_when_feasible']:.2f} in {x2_sat_64['median_elapsed_ms']:.0f}\,ms) by ${x2_sat_64['trw_minus_baseline_mean_on_feasible']:+.2f}$ nodes ($38$ wins, $3$ ties, $9$ losses) at comparable latency, and matches the $8\times 256$ official setting ({x2_sat_256['mean_size_when_feasible']:.2f} in {x2_sat_256['median_elapsed_ms']:.0f}\,ms; ${x2_sat_256['trw_minus_baseline_mean_on_feasible']:+.2f}$ nodes) at ${sat_speedup_256:.1f}\times$ lower median latency. On \textsc{{RB-Inspired-500}} and \textsc{{DIMACS}}, the RB-trained \texttt{{rb200-300}} checkpoint ties or surpasses \textsc{{TRW-NCBP}} (\textsc{{RB-Inspired-500}}: {x2_rb_64['mean_size_when_feasible']:.2f} at $R=64$ and {x2_rb_256['mean_size_when_feasible']:.2f} at $R=256$ vs.\ {rb_trw['mean_size']:.2f}; \textsc{{DIMACS}}: {x2_dim_64['mean_pct_opt_when_feasible']:.2f}\% at $R=64$ and {x2_dim_256['mean_pct_opt_when_feasible']:.2f}\% at $R=256$ vs.\ $92.69\%$, at $2.0\times$--$11.0\times$ higher latency). By contrast, X$^2$GNN's ER-trained \texttt{{er750}} checkpoint degrades across all three suites (\textsc{{SATLIB}}: {x2_sat_er64['mean_size_when_feasible']:.2f} at $R=64$ and {x2_sat_er256['mean_size_when_feasible']:.2f} at $R=256$, where TRW-NCBP wins $50/50$ by ${x2_sat_er64['trw_minus_baseline_mean_on_feasible']:+.2f}$ to ${x2_sat_er256['trw_minus_baseline_mean_on_feasible']:+.2f}$ nodes; \textsc{{RB-Inspired-500}}: {x2_rb_er64['mean_size_when_feasible']:.2f}, TRW wins $30/30$ by ${x2_rb_er64['trw_minus_baseline_mean_on_feasible']:+.2f}$; \textsc{{DIMACS}}: {x2_dim_er64['mean_pct_opt_when_feasible']:.2f}\%, TRW wins $7/10$). Across the two evaluated X$^2$GNN checkpoints (\texttt{{rb200-300}} and \texttt{{er750}}) and these three benchmarks, performance depends strongly on training-distribution match, whereas TRW-NCBP retains consistent zero-shot accuracy across both sparse and dense regimes from $96$ training graphs.
    \item \textbf{{Comparison vs.\ pCQO-MIS (ICML~2025).}} On \textsc{{SATLIB}}, FP32 \textsc{{pCQO-MIS}} with its published \textsc{{SATLIB}} settings is faster and larger than \textsc{{TRW-NCBP}} ({sat_pcqo32['mean_size']:.2f} in {sat_pcqo32['median_elapsed_ms']:.0f}\,ms at $32$ batches, and {sat_pcqo250['mean_size']:.2f} in {sat_pcqo250['median_elapsed_ms']:.0f}\,ms at $250$ batches; at the $1\,\text{{s}}$ post-hoc cutoff, both completed {sat_pair['joint_done']}/{sat_pair['pairs']} graphs with TRW-NCBP recording {sat_pair['wins']} wins, {sat_pair['ties']} ties, and {sat_pair['losses']} losses). When those \textsc{{SATLIB}} settings are transferred unchanged without retuning, candidate coverage under the maximality filter drops to $0/30$ on \textsc{{RB-Inspired-500}} and $1/10$ ($32$ batches) or $4/10$ ($250$ batches) on \textsc{{DIMACS}}. Switching to the official Appendix~E.1 \textsc{{DIMACS}} hyperparameters restores $100\%$ verified coverage: on \textsc{{DIMACS}}, \textsc{{pCQO-MIS}} attains {pcqo_dim_1['mean_size_when_feasible']:.2f} ({pcqo_dim_1['mean_pct_opt_when_feasible']:.2f}\% OPT, median {pcqo_dim_1['median_batches_completed']:.0f} batches) in $1\,\text{{s}}$ and {pcqo_dim_30['mean_size_when_feasible']:.2f} ({pcqo_dim_30['mean_pct_opt_when_feasible']:.2f}\% OPT, exact OPT on $9/10$ instances, median {pcqo_dim_30['median_batches_completed']:.1f} batches) in $30\,\text{{s}}$, outperforming \textsc{{TRW-NCBP}} ($26.00$, $92.69\%$ OPT in {dim_trw['median_elapsed_ms']:.0f}\,ms). Conversely, on \textsc{{RB-Inspired-500}} under fixed-effort \textsc{{TRW-NCBP}} ($K=32$, median end-to-end {rb_trw['median_elapsed_ms']:.0f}\,ms; {rb_1s_trw['completed']}/{rb_1s_trw['observations']} runs strictly under $1{{,}}000$\,ms) versus \textsc{{pCQO-MIS}} (Appendix~E.1, $1\,\text{{s}}$ internal batch budget, median end-to-end {pcqo_rb_1['median_elapsed_ms']:.0f}\,ms including conversion and verification; $0/30$ joint completion under a strict $1{{,}}000$\,ms end-to-end cutoff), \textsc{{pCQO-MIS}} reaches $30/30$ feasible with mean {pcqo_rb_1['mean_size_when_feasible']:.2f}, whereas \textsc{{TRW-NCBP}} ({rb_trw['mean_size']:.2f}) leads by ${pcqo_rb_1['trw_minus_baseline_mean_on_feasible']:+.2f}$ nodes across all $30$ graphs ($27$ wins, $3$ ties, $0$ losses). Thus pCQO-MIS excels when family-matched parameters and sufficient budget are supplied, whereas TRW-NCBP maintains $100\%$ feasibility across all tested regimes without retuning. Across all $90$ instances, RTX~4070 seed-42 \textsc{{TRW-NCBP}} matched archival A100 raw sizes identically on {matched_a100}/{total_a100} graphs (max difference {max_diff_a100} nodes).
\end{{itemize}}

\begin{{table}}[tbp]
\centering\scriptsize
\setlength{{\tabcolsep}}{{3.5pt}}
\caption{{Single-machine RTX~4070 external baseline comparison across all $90$ SHA-256 verified instances (\textsc{{RB-Inspired-500}}, \textsc{{SATLIB}}, \textsc{{DIMACS}}). Latency is the median elapsed time across all attempts (conversion, transfer, solving, and synchronized verification). $^{{\dagger}}$ denotes incomplete verified-candidate coverage; conditional means on incomplete rows are not directly comparable to full-coverage means.}}
\label{{tab:external_baselines}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{llrrrr}}
\toprule
Benchmark & Solver / Configuration & Feasible & Mean size & Mean \%OPT & Med.\ ms \\
\midrule
"""
        + "\n".join(ext_rows)
        + r"""
\bottomrule
\end{tabular}}
\end{table}

\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth,height=0.48\textheight,keepaspectratio]{fig_external_baselines_rtx4070.pdf}
\caption{Single-machine RTX~4070 quality, median elapsed time, and verified-candidate coverage across \textsc{RB-Inspired-500} ($30$), \textsc{SATLIB} ($50$), and \textsc{DIMACS} ($10$). Upper panels show mean MIS size only at $100\%$ verified coverage; lower panels show verified-candidate fraction for all profiles. Curves contrast \textsc{TRW-NCBP}, \textsc{Pure-BP}, CPU \textsc{MS-G+2-Opt}, unsupervised \textsc{X$^2$GNN} (\texttt{rb200-300} and \texttt{er750} checkpoints at $R\in\{64, 256\}$), and FP32 \textsc{pCQO-MIS} under both transferred \textsc{SATLIB} settings (diamonds/stars) and official Appendix~E.1 \textsc{DIMACS} settings (triangles).}
\label{fig:external_baselines}
\end{figure}

Finally, as an exploratory structural check on the archived A100 synthetic runs, Table~\ref{tab:transitivity_spearman} reports the within-family Spearman rank correlation between graph transitivity and raw \textsc{TRW-NCBP} minus \textsc{Pure-BP} size difference. Correlations vary in sign across families, confirming that while triangle-gated neural reweighting consistently stabilizes step-0 frozen cavity maps on clustered graphs, higher graph transitivity alone does not linearly predict larger decoded set sizes over multi-$\mu$ \textsc{Pure-BP}.

\begin{table}[tbp]
\centering\footnotesize
\caption{Within-family Spearman rank correlation between graph transitivity and raw seed-42 \textsc{TRW-NCBP} minus \textsc{Pure-BP} size difference on archived A100 synthetic test graphs.}
\label{tab:transitivity_spearman}
\begin{tabular}{lrrrr}
\toprule
Family & Graphs & Mean transitivity & Mean gain & Spearman $\rho_s$ \\
\midrule
"""
        + "\n".join(corr_rows)
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )


def build_legacy_l4_appendix_tex(src_overleaf: Path) -> str:
    """Move historical L4 cold-trained ablation (formerly Table 3 / Fig. 2) cleanly into Appendix B."""
    tab_raw = (src_overleaf / "tab_ablation_r10.tex").read_text(encoding="utf-8")
    tab_clean = tab_raw.replace(
        "Five-group controlled ablation study from the frozen Round~10 Cold-Trained protocol",
        "Controlled ablation comparing five variants against the base configuration under the historical L4 cold-trained protocol",
    )
    tab_clean = tab_clean.replace("RB-Crit-200", "RB-Inspired-200").replace("RB-500", "RB-Inspired-500")
    tab_clean = tab_clean.replace(r"\label{tab:ablation_results}", r"\label{tab:legacy_l4_ablation}")
    tab_clean = tab_clean.replace(r"Figure~\ref{fig:pareto_a100}", r"Fig.~\ref{fig:pareto_a100}")
    return (
        r"""\section{Historical L4 Cold-Trained Component Ablation}
\label{app:l4_ablation}
Alongside the matched-budget $305$-graph RTX~4070 ablation in Section~\ref{sec:mechanism_ablation}, Table~\ref{tab:legacy_l4_ablation} and Fig.~\ref{fig:legacy_l4_ablation} archive our earlier L4 cold-trained component ablation (five variants compared against the base configuration, seed~$42$). Because this historical protocol preceded our A100 warm-start recipe ($70$ epochs, $K_{\mathrm{teacher}}=12$ without cross-teacher deduplication, residual loss weight $0.5$, and $L_{\mathrm{warm}}=4$ without warm-start trajectory training), its absolute means are not pooled with the A100 or RTX~4070 tables. Directional trends agree with Section~\ref{sec:mechanism_ablation}: annealed QUBO loss causes update-energy blow-up ($146.3$--$285.2$) and drops \textsc{RB-Inspired-500} by $-4.80$ nodes ($38.63 \to 33.83$); disabling multiplicative $\rho$ degrades all clustered families ($-0.50$ on \textsc{RB-Inspired-500}); fixed $6\%$ peeling drops \textsc{RB-Inspired-500} by $-5.03$ nodes; and retaining the triangle gate lowers \textsc{5-Reg-200} update energy $18.8\times$ ($0.075 \to 0.004$) while lifting \textsc{5-Reg-200} size ($74.28 \to 74.36$). In this cold-trained L4 run, removing the triangle gate gave a higher observed \textsc{RB-Inspired-500} mean ($39.07$ vs.\ $38.63$) at the cost of higher OOD update energy on \textsc{5-Reg-200}.

"""
        + tab_clean
        + r"""
\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth,height=0.34\textheight,keepaspectratio]{fig_legacy_l4_ablation.pdf}
\caption{Historical L4 cold-trained component ablation (five variants plus the base configuration) on \textsc{RB-Inspired-200} (labeled \textsc{RB-Crit-200} in the legacy archive) and \textsc{RB-Inspired-500} ($L_{\mathrm{warm}}=4$, seed~$42$).}
\label{fig:legacy_l4_ablation}
\end{figure}
"""
    )


def build_elsarticle_main_tex(
    src_overleaf: Path,
    ablation_summary: dict[str, Any],
    ext_summary: dict[str, Any],
    repository_url: str,
    github_url: str,
    ai_tools: str,
) -> str:
    """Assemble the complete, polished Elsevier `elsarticle` manuscript from verified sources."""
    abstract_tex = build_abstract_tex(ablation_summary, ext_summary)

    # Read A100 main results / public results prose from overleaf_src and apply all P0/P1 fixes
    orig = (src_overleaf / "TRW_NCBP_Paper_Draft.tex").read_text(encoding="utf-8")

    # Extract Sections 5.1, 5.2, 5.4 and clean them rigorously
    s5_start = orig.index(r"\section{Experiments}")
    s5_3_start = orig.index(r"\subsection{Controlled Round~10 Ablations")
    s5_4_start = orig.index(r"\subsection{Zero-Shot Generalization on External Public Benchmarks")
    conc_start = orig.index(r"\section{Conclusion and Limitations}")

    sec5_1_2 = orig[s5_start:s5_3_start]
    sec5_4 = orig[s5_4_start:conc_start]

    # Fix P0-5 in sec5_1_2: align seed-42 Pure-BP against seed-42 TRW (never mix 3-seed raw with seed-42 +2Opt)
    sec5_1_2 = _replace_once(
        sec5_1_2,
        r"(\textsc{RB-Inspired-200}: $17.34$ vs.\ $17.11$; \textsc{RB-Inspired-500}: $38.97$ vs.\ $38.86$ raw and $39.00$ with 2-Opt; \textsc{ER-1000}: $317.00$ vs.\ $316.80$).",
        r"(paired seed-$42$ raw comparisons: \textsc{RB-Inspired-200} $17.34$ vs.\ $17.12$ [$3$-seed raw $17.11 \pm 0.01$]; \textsc{RB-Inspired-500} $38.97$ vs.\ $38.90$ raw and $39.00$ with 2-Opt [$3$-seed raw $38.86 \pm 0.04$]; \textsc{ER-1000} $317.00$ vs.\ $316.80$ [$3$-seed raw $316.80 \pm 0.00$]).",
    )
    # Clarify KaMIS solver time limit vs measured total wall-clock time
    sec5_1_2 = _replace_once(
        sec5_1_2,
        r"CPU \textsc{KaMIS} takes $2.77\times$--$3.58\times$ as long as TRW-NCBP on \textsc{ER-200}, \textsc{5-Reg-200}, \textsc{RB-Inspired-500}, and \textsc{ER-1000} under the stated hardware and budget protocol.",
        r"Under the configured $0.5\text{s}$/$1.0\text{s}$ solver-limit parameters (actual measured end-to-end wall-clock times reach $549$--$2{,}491\text{ms}$ including I/O and reduction phases), CPU \textsc{KaMIS} takes $2.77\times$--$3.58\times$ as long as GPU-assisted TRW-NCBP on \textsc{ER-200}, \textsc{5-Reg-200}, \textsc{RB-Inspired-500}, and \textsc{ER-1000}.",
    )
    sec5_1_2 = sec5_1_2.replace(
        r"\textbf{Honest Comparison vs.\ Pure-BP and Runtime Overhead.}",
        r"\textbf{Pure-BP Comparison and Decoding Time.}",
    )
    sec5_1_2 = sec5_1_2.replace(r"Section~\ref{sec:ablation}", r"Section~\ref{sec:pareto_val}")
    sec5_1_2 = sec5_1_2.replace(r"Figure~\ref{fig:osc_spectral}", r"Fig.~\ref{fig:osc_spectral}")
    sec5_1_2 = sec5_1_2.replace(r"~\citep{", r"~\cite{").replace(r"\citep{", r"\cite{")

    sec5_4 = sec5_4.replace(
        r"we evaluate our A100 seed-$42$ model---trained \emph{solely} on $96$ small synthetic $N=160$ graphs with zero retraining---on SHA-256 locked",
        r"we evaluate our A100 seed-$42$ model (trained solely on $96$ small synthetic $N=160$ graphs without retraining) on SHA-256 locked",
    )
    sec5_4 = sec5_4.replace(
        r", underscoring why our Theorem~\ref{thm:contraction} interior-domain guard reports \texttt{outside\_interior} transparently rather than extrapolating unclipped Jacobians onto saturated sparse 3-SAT graphs.",
        r"; accordingly, the Theorem~\ref{thm:contraction} audit labels these instances \texttt{outside\_interior} rather than applying an unclipped Jacobian outside its interior domain.",
    )
    sec5_4 = _replace_once(
        sec5_4,
        r"\caption{Zero-shot OOD evaluation on SHA-256 locked external public benchmarks (A100). (a) Mean approximation ratio ($\%$ of known exact OPT) on \textsc{SATLIB} ($50$ instances) and \textsc{DIMACS} ($10$ classic clique complements). (b) Interior frozen-operator Arnoldi Ritz spectral estimates on the $5$ initially BP-unstable eligible \textsc{DIMACS} instances ($8/10$ common-paired interior; single near-base replica, $\|h^*-\mathcal{F}(h^*)\|_\infty \le 10^{-6}$, eigenpair residual $\le 10^{-3}$): the TRW estimate falls below $0.98$ on all $5/5$ instances, and the TRW-NCBP decoder attains the optimum of $11$ on \texttt{keller4} (on \texttt{p\_hat300-2/3}, \textsc{Pure-BP} exits $(-12,12)$ while TRW has interior Ritz estimates of $0.85$ and $0.81$).}",
        r"\caption{Zero-shot A100 evaluation on external public benchmarks. (a) Mean approximation ratio ($\%$ of exact OPT) on \textsc{SATLIB} ($50$ instances) and \textsc{DIMACS} ($10$ clique complements). (b) Step-0 interior frozen-operator Arnoldi Ritz spectral estimates on the $5$ initially BP-unstable eligible \textsc{DIMACS} instances (single near-base replica; TRW falls below $0.98$ on all $5/5$).}",
    )
    sec5_4 = sec5_4.replace(r"Figure~\ref{fig:public_benchmarks}", r"Fig.~\ref{fig:public_benchmarks}")
    sec5_4 = sec5_4.replace(r"~\citep{", r"~\cite{").replace(r"\citep{", r"\cite{")

    # Clean Warm-Start validation Pareto subsection (Section 5.3) pointing to Appendix B for historical L4 table
    sec5_3 = r"""\subsection{Held-Out A100 Validation Warm-Start Pareto Analysis}
\label{sec:pareto_val}
Before evaluating any test suite, we performed a Warm-Start depth sweep ($L_{\mathrm{warm}} \in \{4, 6, 8, 12\}$) on the disjoint A100 held-out validation suite ($10$ graphs each from \textsc{RGG-200}, \textsc{RB-Inspired-200}, and \textsc{RB-Inspired-500}; Fig.~\ref{fig:pareto_a100}). On \textsc{RB-Inspired-500}, Warm-Start trajectory training lifts $L_{\mathrm{warm}}=6$ quality from $38.80$ ($854\,\text{ms}$, Cold-Trained) to \textbf{$39.50$} ($853\,\text{ms}$, Warm-Trained), matching Cold-Start $12\text{L}$ ($39.50$ at $1{,}442\,\text{ms}$) at $1.69\times$ lower latency and exceeding Cold \textsc{Pure-BP} ($39.00$) by $+0.50$; $L_{\mathrm{warm}}=4$ attains $39.30$ at $2.14\times$ lower latency ($675\,\text{ms}$). Across the three clustered validation families, Warm-Start ($4\text{L}$/$6\text{L}$) reduces raw decoding latency by $1.43\times$--$2.14\times$ relative to Cold-Start $12\text{L}$, so we froze $L_{\mathrm{warm}}=6$ before all A100 and RTX~4070 test evaluations. An earlier L4 cold-trained ablation comparing five variants against the base configuration under our historical training recipe is archived in Appendix~\ref{app:l4_ablation} (Table~\ref{tab:legacy_l4_ablation} and Fig.~\ref{fig:legacy_l4_ablation}), while the primary matched-budget $305$-graph ablation under the frozen A100 checkpoint appears in Section~\ref{sec:mechanism_ablation}.

\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth,height=0.45\textheight,keepaspectratio]{fig_warmstart_pareto_a100.pdf}
\caption{(a) Held-out A100 validation Pareto sweep on \textsc{RB-Inspired-500} ($10$ graphs): Warm-Start trajectory training at $L_{\mathrm{warm}}=6$ attains $39.50$ in $853\,\text{ms}$, matching Cold-Start $12\text{L}$ ($39.50$, $1{,}442\,\text{ms}$) and outperforming Cold-Trained $6\text{L}$ ($38.80$) and Cold \textsc{Pure-BP} ($39.00$). (b) Warm-Start raw latency speedups ($1.43\times$--$2.14\times$ over Cold-Start $12\text{L}$) across the three clustered validation families.}
\label{fig:pareto_a100}
\end{figure}

"""

    # Assemble full elsarticle manuscript
    ov_cmp = ablation_summary["overall"]["paired_comparisons"]
    unstab = ablation_summary["by_bp_stability"]["pure_bp_initially_unstable"]
    u_cfg = unstab["configs"]
    u_denom = u_cfg["trw_full"]["pure_bp_unstable_denom"]
    u_fix = u_cfg["fixed_trw_bp"]["stabilized_lt_098"]
    u_trw = u_cfg["trw_full"]["stabilized_lt_098"]
    ext_map = {(r["family"], r["profile"]): r for r in ext_summary["by_family_profile"]}
    pcqo_dim_30 = ext_map[("DIMACS", "pcqo_dimacs_30s")]
    pcqo_rb_1 = ext_map[("RB-Inspired-500", "pcqo_dimacs_1s")]
    x2_sat_256 = ext_map[("SATLIB", "x2gnn_rb200-300_k8_R256")]
    x2_sat_er64 = ext_map[("SATLIB", "x2gnn_er750_k8_R64")]

    return rf"""\documentclass[preprint,11pt,number,sort&compress]{{elsarticle}}
\usepackage[T1]{{fontenc}}
\usepackage{{lmodern}}
\usepackage{{microtype}}
\usepackage[margin=1in]{{geometry}}
\usepackage{{amsmath,amssymb,amsthm}}
\usepackage{{booktabs}}
\usepackage{{graphicx}}
\usepackage{{algorithm}}
\usepackage{{caption}}
\captionsetup{{labelfont=bf,labelsep=space}}
\captionsetup[figure]{{name=Fig.}}
\renewcommand{{\topfraction}}{{0.86}}
\renewcommand{{\bottomfraction}}{{0.70}}
\renewcommand{{\textfraction}}{{0.12}}
\renewcommand{{\floatpagefraction}}{{0.74}}
\usepackage{{hyperref}}
\newcommand{{\doi}}[1]{{\href{{https://doi.org/#1}}{{\nolinkurl{{https://doi.org/#1}}}}}}

\hypersetup{{
    colorlinks=true,
    linkcolor=blue,
    citecolor=blue,
    urlcolor=blue
}}

\newtheorem{{theorem}}{{Theorem}}
\newtheorem{{proposition}}{{Proposition}}
\newtheorem{{corollary}}{{Corollary}}
\theoremstyle{{remark}}
\newtheorem{{remark}}{{Remark}}

\journal{{Neurocomputing}}

\begin{{document}}

\begin{{frontmatter}}

\title{{Tree-Reweighted Neural Cavity Belief Propagation with Caro--Wei Adaptive Decimation for Maximum Independent Set}}

\author[1]{{Zihan Yin\corref{{cor1}}}}
\ead{{2024080910001@std.uestc.edu.cn}}
\cortext[cor1]{{Corresponding author.}}

\affiliation[1]{{
    organization={{University of Electronic Science and Technology of China (UESTC)}},
    addressline={{Qingshuihe Campus, No. 2006 Xiyuan Avenue, West Hi-Tech Zone}},
    city={{Chengdu}},
    postcode={{611731}},
    state={{Sichuan}},
    country={{China}}
}}

\begin{{abstract}}
{abstract_tex}
\end{{abstract}}

\begin{{keyword}}
Maximum independent set \sep Graph neural networks \sep Belief propagation \sep Tree-reweighted message passing \sep Spectral stability
\end{{keyword}}

\end{{frontmatter}}

\section{{Introduction}}
Given an undirected graph $G=(V,E)$, the Maximum Independent Set (MIS) problem asks for a largest subset $S \subseteq V$ of pairwise non-adjacent vertices. MIS is $\mathrm{{NP}}$-hard and arises in scheduling, wireless resource allocation, bioinformatics, and formal verification. Neural Combinatorial Optimization (NCO) solvers train graph neural networks (GNNs) or generative diffusion models to estimate node marginals or iteratively construct feasible solutions~\cite{{li2018combinatorial,ahn2020learning,karalias2020erdos,schuetz2022combinatorial,qiu2022dimes,sun2023difusco,li2023t2t,sanokowski2024diffuco,li2024fastt2t,acikalin2025learning}}. Alongside neural solvers, statistical-physics hard-core cavity belief propagation (BP)~\cite{{weigt2006message,mezard2009information}} provides an analytically grounded message-passing baseline that is exact on trees and accurate on locally tree-like sparse graphs. Combining neural solvers with cavity BP raises three practical issues:

\begin{{enumerate}}
    \item \textbf{{Objective mismatch and training-distribution sensitivity in unsupervised GNNs.}} Continuous QUBO surrogates $\mathcal{{L}}_{{\mathrm{{QUBO}}}}(p) = -\sum_i p_i + \gamma\sum_{{\{{i,j\}}\in E}} p_i p_j$~\cite{{schuetz2022combinatorial}} rely on soft edge penalties whose landscape differs from the hard-core Bethe free energy, while unsupervised GNN checkpoints can lose accuracy outside their training graph family (as verified for \textsc{{X$^2$GNN}}~\cite{{acikalin2025learning}} in Section~\ref{{sec:external_baselines}}). Moreover, unconstrained neural corrections trained on clustered graphs leak into sparse tree-like graphs, degrading out-of-distribution (OOD) accuracy.
    \item \textbf{{Short-cycle fixed-point instability in classical Cavity BP.}} On graphs with high clustering or dense cliques, including random geometric graphs (RGG), phase-transition RB instances~\cite{{xu2007random}}, and classic \textsc{{DIMACS}} complements~\cite{{johnson1996cliques}}, classical hard-core cavity BP updates oscillate or exhibit locally unstable fixed points ($\rho_{{\mathrm{{spec}}}}(J) > 1$). Classical tree-reweighted (TRW) variational message passing~\cite{{wainwright2003treereweighted,wainwright2005upperbounds,wainwright2005map}} addresses loopy overcounting via spanning-tree edge appearance probabilities, whereas loopy BP convergence analyses~\cite{{ihler2005loopy}} tie stability to contraction of message-update Jacobians.
    \item \textbf{{Fixed-ratio decimation blind-sweeping on dense cliques.}} Committing a fixed fraction of active vertices per neural pass works on sparse graphs, but locks over half the independent set in a single stale step on dense clique graphs whose independence number is small.
\end{{enumerate}}

\paragraph{{Contributions.}} This paper introduces \textbf{{TRW-NCBP}} with four main contributions:
\begin{{itemize}}
    \item \textbf{{Triangle-Gated Directed-Edge Cavity Architecture.}} TRW-NCBP operates on $2|E|$ directed edges using $O(|E|)$ reverse-edge subtraction for non-backtracking neighbor aggregation without forming the $2|E|\times 2|E|$ Hashimoto matrix~\cite{{hashimoto1989zeta}}. A precomputed structural triangle gate $g_{{ij}} = \tanh(\log(1+t_{{ij}}))$ modulates TRW-inspired multiplicative edge attenuations $\rho_{{i\to j}} \in (0.15, 1]$, additive field shifts $\Delta h_{{i\to j}}$, and bounded damping $\alpha_{{i\to j}} \in [0.25, 0.75]$.
    \item \textbf{{Label-Free Empirical Elite-Solution Alignment with Warm-Start Trajectory Training.}} Replacing QUBO surrogates with cross-solver empirical elite-solution marginal alignment, one-step random-peeling feasible completion supervision with Warm-Start continuation rollouts, and final-layer update-energy regularization trains solely on $96$ small synthetic graphs ($N=160$, $\approx 31\,\text{{s}}$ per seed on A100) with zero exact MILP labels.
    \item \textbf{{Caro--Wei Adaptive Decimation with Warm-Start Continuation.}} Coupling exact degree-$\le 1$ incremental kernelization with Caro--Wei~\cite{{caro1979new,wei1981lower}} step sizing adapts automatically from single-node precision peeling on dense cliques ($+4.60$ nodes on \textsc{{RB-Inspired-500}} and $+0.96$ overall vs.\ fixed $6\%$ peeling in our matched-budget $305$-graph ablation) to at most $O(\log N)$ batched neural passes under bounded residual average degree, while Warm-Start continuation ($L_{{\mathrm{{warm}}}}=6$) cuts raw latency by $1.43\times$--$2.14\times$ on held-out validation.
    \item \textbf{{Theoretical Guarantees, Frozen-Operator Spectral Audits, and Modern External Benchmarks.}} We prove exact clipped, damped BP trajectory invariance on triangle-free graphs (Theorem~\ref{{thm:bethe_preservation}}), a frozen-parameter Hashimoto Jacobian local contraction condition on isolated cliques (Theorem~\ref{{thm:contraction}}), and optimality preservation plus $O(\log N)$ pass complexity for low-degree kernelization and Caro--Wei decimation (Theorem~\ref{{thm:kernel_carowei}}). Across $245$ held-out synthetic graphs, $50$ \textsc{{SATLIB}}~\cite{{hoos2000satlib}}, and $10$ \textsc{{DIMACS}}~\cite{{johnson1996cliques}} instances, we pair MIS evaluation with residual-verified step-0 frozen-operator spectral audits, a $305$-graph matched-budget mechanism ablation, and single-machine RTX~4070 comparisons against unsupervised \textsc{{X$^2$GNN}}~\cite{{acikalin2025learning}} and continuous \textsc{{pCQO-MIS}}~\cite{{alkhouri2025pcqo}} (under both transferred \textsc{{SATLIB}} and official Appendix~E.1 \textsc{{DIMACS}} settings).
\end{{itemize}}

\section{{Related Work}}
\paragraph{{Neural and Continuous Combinatorial Optimization for MIS.}} Early learning-based MIS solvers combined supervised GNNs with guided tree search~\cite{{li2018combinatorial}}, although follow-up audits showed that classical reduction kernels carried much of the observed strength~\cite{{bother2022whats}}. Unsupervised frameworks such as Erd\H{{o}}s Goes Neural~\cite{{karalias2020erdos}} and PI-GNN~\cite{{schuetz2022combinatorial}} optimize continuous probabilistic or QUBO relaxations without exact labels, while recent unsupervised architectures explore multi-copy graph message passing with diversity regularization (\textsc{{X$^2$GNN}}~\cite{{acikalin2025learning}}) and unsupervised discrete diffusion (\textsc{{DiffUCO}}~\cite{{sanokowski2024diffuco}}). Reinforcement learning with iterative deferring (\textsc{{LwD}}~\cite{{ahn2020learning}}), differentiable meta-solvers (\textsc{{DIMES}}~\cite{{qiu2022dimes}}), and supervised graph diffusion solvers (\textsc{{DIFUSCO}}~\cite{{sun2023difusco}}, \textsc{{T2T}}~\cite{{li2023t2t}}, and consistency-accelerated \textsc{{Fast T2T}}~\cite{{li2024fastt2t}}) achieve strong performance on RB and \textsc{{SATLIB}} benchmarks. In the \emph{{Neurocomputing}} literature, graph-structure-driven neural solvers~\cite{{zhao2024graphstructure}} and heterogeneous GNNs for scalable combinatorial optimization~\cite{{guettala2026heterogeneous}} similarly emphasize embedding structural graph priors into message-passing architectures. Beyond learned models, differentiable projected-momentum quadratic optimization (\textsc{{pCQO-MIS}}~\cite{{alkhouri2025pcqo}}) achieves strong GPU throughput with family-tuned schedules, while specialized C++ branch-and-reduce evolutionary solvers (\textsc{{KaMIS}}/\textsc{{ReduMIS}}~\cite{{lamm2017finding}}) and MILP solvers (\textsc{{HiGHS}}~\cite{{huangfu2018parallelizing}}) serve as classical references. TRW-NCBP complements these approaches by grounding its neural correction directly in directed-edge hard-core cavity equations with exact triangle-free BP preservation.

\paragraph{{Belief Propagation, Tree-Reweighted Inference, and Spectral Stability.}} Hard-core lattice-gas Cavity BP and Survey Propagation originate in statistical physics for random MIS, vertex cover, and $k$-SAT~\cite{{braunstein2005survey,weigt2006message,mezard2009information}}. Tree-Reweighted Message Passing (TRW)~\cite{{wainwright2003treereweighted,wainwright2005upperbounds,wainwright2005map}} mitigates loopy overcounting via spanning-tree edge appearance probabilities to yield convex upper bounds on the log-partition function and MAP relaxations, while contraction analyses of loopy BP~\cite{{ihler2005loopy}} characterize when message-passing maps converge uniquely despite cycles. Neural-enhanced BP~\cite{{satorras2021neural}} learns edge-level message corrections on factor graphs, and the Hashimoto non-backtracking matrix~\cite{{hashimoto1989zeta}} eliminates backtracking echo in sparse spectral inference~\cite{{krzakala2013spectral}}. TRW-NCBP borrows the attenuation form of TRW without imposing global spanning-tree polytope constraints on $\rho_{{i\to j}}$. It combines triangle-gated invariance on graphs of girth $g(G)\ge 4$, bounded damping that avoids message freezing, and a frozen-operator Hashimoto contraction condition.

\section{{Methodology: TRW-NCBP and Caro--Wei Warm-Start Decoding}}
\label{{sec:method}}

\subsection{{Triangle-Gated Directed-Edge Cavity Update}}
Given an undirected simple graph $G=(V,E)$, split each edge $\{{i,j\}} \in E$ into opposite directed edges $(i\to j)$ and $(j\to i)$. Let $t_{{ij}} = |\mathcal{{N}}_G(i) \cap \mathcal{{N}}_G(j)|$ be the number of shared triangles containing $\{{i,j\}}$. We compute $t_{{ij}}$ once on $G$, set $c_{{ij}} = \log(1+t_{{ij}})$, and define the structural triangle gate $g_{{ij}} = \tanh(c_{{ij}}) \in [0, 1)$. At layer $\ell \in \{{1, \dots, L\}}$ ($L=12$), each active directed edge forms the local feature vector
\begin{{equation}}
\label{{eq:edge_feat}}
z_{{i\to j}}^{{(\ell)}} = \Big(h_{{i\to j}}^{{(\ell-1)}},\; h_{{j\to i}}^{{(\ell-1)}},\; \tilde{{S}}_{{i\to j}}^{{(\ell-1)}},\; \log(1 + d_i),\; c_{{ij}}\Big) \in \mathbb{{R}}^5,
\end{{equation}}
where $d_i$ is the active degree of $i$ in the current residual subgraph and $\tilde{{S}}_{{i\to j}}^{{(\ell-1)}} = \max\!\big(0, \sum_{{k \in \mathcal{{N}}_{{\mathrm{{act}}}}(i)\setminus\{{j\}}}} \log(1 + e^{{h_{{k\to i}}^{{(\ell-1)}}}})\big)$ is the unweighted active non-backtracking cavity sum (clamped at zero to guard against floating-point cancellation). A lightweight two-layer MLP $m_\theta^{{(\ell)}}$ (hidden width $H=24$, GELU activation, zero-initialized output weights with $\rho$-logit bias $-2.5$ so epoch~$0$ begins near classical BP) outputs three raw heads $(r_\theta^{{(\ell)}}, \delta_\theta^{{(\ell)}}, u_\theta^{{(\ell)}})$ that define gated multiplicative attenuation $\rho_{{i\to j}}^{{(\ell)}}$ (inspired by tree reweighting, though unconstrained by a spanning-tree polytope), additive shift $\Delta h_{{i\to j}}^{{(\ell)}}$, and bounded damping $\alpha_{{i\to j}}^{{(\ell)}}$:
\begin{{align}}
\rho_{{i\to j}}^{{(\ell)}} &= 1 - 0.85\, g_{{ij}}\, \sigma\!\big(r_\theta^{{(\ell)}}(z_{{i\to j}}^{{(\ell)}})\big) \in (0.15, 1], \label{{eq:rho_def}} \\
\Delta h_{{i\to j}}^{{(\ell)}} &= g_{{ij}}\, \delta_\theta^{{(\ell)}}(z_{{i\to j}}^{{(\ell)}}), \label{{eq:dh_def}} \\
\alpha_{{i\to j}}^{{(\ell)}} &= 0.25 + 0.50\, \sigma\!\big(g_{{ij}}\, u_\theta^{{(\ell)}}(z_{{i\to j}}^{{(\ell)}})\big) \in [0.25, 0.75]. \label{{eq:alpha_def}}
\end{{align}}
Using $O(|E|)$ reverse-edge subtraction (with $\max(0,\cdot)$ numerical protection), we form the non-backtracking reweighted neighbor sum without materializing the $2|E|\times 2|E|$ Hashimoto matrix:
\begin{{equation}}
\label{{eq:cavity_sum}}
S_i^{{(\ell)}} = \sum_{{k \in \mathcal{{N}}_{{\mathrm{{act}}}}(i)}} \rho_{{k\to i}}^{{(\ell)}} \log\!\left(1 + e^{{h_{{k\to i}}^{{(\ell-1)}}}}\right), \qquad \mathrm{{CavitySum}}_{{i\to j}}^{{(\ell)}} = \max\!\Big(0,\; S_i^{{(\ell)}} - \rho_{{j\to i}}^{{(\ell)}} \log\!\left(1 + e^{{h_{{j\to i}}^{{(\ell-1)}}}}\right)\Big),
\end{{equation}}
and update the cavity field with clipping to $[-12, 12]$ (masked to zero on inactive edges):
\begin{{equation}}
\label{{eq:trw_update}}
h_{{i\to j}}^{{(\ell)}} = \mathrm{{clip}}_{{[-12,12]}}\!\Big(\big(1 - \alpha_{{i\to j}}^{{(\ell)}}\big) h_{{i\to j}}^{{(\ell-1)}} + \alpha_{{i\to j}}^{{(\ell)}}\!\left(\mu - \mathrm{{CavitySum}}_{{i\to j}}^{{(\ell)}} + \Delta h_{{i\to j}}^{{(\ell)}}\right)\Big)\, m_i m_j.
\end{{equation}}
Note that while the neighbor aggregation~\eqref{{eq:cavity_sum}} is strictly non-backtracking, the MLP input~\eqref{{eq:edge_feat}} includes the reverse cavity field $h_{{j\to i}}^{{(\ell-1)}}$, so the full neural layer exhibits reverse-edge dependence through $(\rho, \Delta h, \alpha)$; strict non-backtracking Hashimoto Jacobian structure applies to the frozen-parameter map analyzed in Theorem~\ref{{thm:contraction}}. After $L$ layers, final-layer node marginals are read out from $h^{{(L)}}$ via
\begin{{equation}}
\label{{eq:readout}}
S_i^{{\mathrm{{out}}}} = \sum_{{k \in \mathcal{{N}}_{{\mathrm{{act}}}}(i)}} \rho_{{k\to i}}^{{(L)}} \log\!\left(1 + e^{{h_{{k\to i}}^{{(L)}}}}\right), \qquad p_i = \sigma\!\Big(\mathrm{{clip}}_{{[-10,10]}}\!\big(\mu - S_i^{{\mathrm{{out}}}} + g_i \psi_\theta(S_i^{{\mathrm{{out}}}}, \log(1+d_i), \bar{{c}}_i)\big)\Big)\, m_i,
\end{{equation}}
where $\bar{{c}}_i = \frac{{1}}{{d_i + 1}}\sum_{{k \in \mathcal{{N}}_{{\mathrm{{act}}}}(i)}} c_{{ik}}$ averages the precomputed graph-level log triangle counts over currently active incident edges and $g_i = \tanh(\bar{{c}}_i)$. We denote the complete $L$-layer TRW-NCBP network by $f_\theta$.

\subsection{{Label-Free Empirical Elite-Solution Alignment and Warm-Start Residual Supervision}}
To avoid both external MILP labels and QUBO objective mismatch, we construct a heuristic elite pool $\mathcal{{E}} = \{{S \in \mathcal{{C}} : |S| \ge \max_{{S'\in\mathcal{{C}}}} |S'| - 1\}}$ on each training graph by merging solutions from multi-$\mu$ \textsc{{Pure-BP}}+2-Opt and multi-start Greedy+2-Opt ($K_{{\mathrm{{teacher}}}}=24$ each, deduplicated across both teachers so every unique elite solution receives equal weight). The empirical elite-solution marginal $\bar{{y}}_i = \frac{{1}}{{|\mathcal{{E}}|}}\sum_{{S\in\mathcal{{E}}}} \mathbb{{I}}(i \in S)$ supervises the full-graph cold-start pass ($L_{{\mathrm{{cold}}}}=12$, producing readout $p_{{\mathrm{{full}}}}$ and terminal cavity state $h_{{\mathrm{{full}}}}^{{(L)}}$). To align training with Warm-Start decimation, we sample $S_{{\mathrm{{pick}}}} \in \mathcal{{E}}$ and peel $15\%$--$45\%$ of its vertices (removing closed neighborhoods) to form a residual subgraph with soft target $y_{{\mathrm{{res}}}}$ equal to $0.95$ on remaining vertices of $S_{{\mathrm{{pick}}}}$ and $0.05$ on other active vertices. We skip residual BCE on empty residual batches; with probability $0.70$, the residual pass initializes from the detached full-graph terminal state $h_{{\mathrm{{init}}}} = \mathrm{{sg}}(h_{{\mathrm{{full}}}}^{{(L)}})$ and executes the last $L_{{\mathrm{{ws}}}} \sim \mathrm{{Unif}}\{{4, 6, 8\}}$ layers of $f_\theta$ (and all $12$ cold-start layers with probability $0.30$). We minimize
\begin{{equation}}
\label{{eq:loss}}
\mathcal{{L}}(\theta) = \mathcal{{L}}_{{\mathrm{{BCE}}}}\!\big(p_{{\mathrm{{full}}}}, \bar{{y}}\big) + 0.6\,\mathcal{{L}}_{{\mathrm{{BCE}}}}\!\big(p_{{\mathrm{{res}}}}, y_{{\mathrm{{res}}}}\big) + 0.05\big(\mathcal{{O}}_{{\mathrm{{full}}}} + \mathcal{{O}}_{{\mathrm{{res}}}}\big),
\end{{equation}}
where each pass's final-layer update energy $\mathcal{{O}}$ averages $(h_e^{{(L)}}-h_e^{{(L-1)}})^2$ over the active directed edges of the packed batch with denominator $\max(1, |\vec{{E}}_{{\mathrm{{act}}}}|)$.

\subsection{{Warm-Start Multi-\texorpdfstring{{$\mu$}}{{mu}} Caro--Wei Decoding}}
Algorithm~\ref{{alg:decoding}} details the inference procedure. Parallel replicas ($K=32$) run independently at linearly spaced chemical potential offsets $\Delta \mu_k \in [-0.8, 1.8]$ around $\mu_{{\mathrm{{base}}}} = 2.2$ ($\mu_k = 2.2 + \Delta\mu_k$, without replica exchange) to diversify search trajectories and return the largest verified independent set. Before every neural step, an exact degree-$\le 1$ kernelization pass peels all active vertices of degree $\le 1$ and updates residual degrees incrementally. On step~$0$ (Cold-Start), active directed edges are initialized with Gaussian noise $\mathcal{{N}}(0, 0.35^2)$ and TRW-NCBP executes all $L_{{\mathrm{{cold}}}} = 12$ layers ($\ell=1,\dots,12$). On subsequent decimation steps (Warm-Start), each replica reuses its own previous terminal cavity state $h_{{\mathrm{{state}}}}$ (masked to surviving active edges) and executes the \emph{{last}} $L_{{\mathrm{{warm}}}}$ trained layers ($\ell = L - L_{{\mathrm{{warm}}}} + 1, \dots, L$, with $L_{{\mathrm{{warm}}}} = 6$ frozen on held-out validation). Each replica sorts active probabilities on GPU and greedily commits up to $n_{{\mathrm{{commit}}}} = \max(1, \lfloor \eta \sum_{{v \in V_{{\mathrm{{act}}}}}} \frac{{1}}{{d_{{\mathrm{{act}}}}(v)+1}} \rfloor)$ ($\eta = 0.14$) mutually non-adjacent vertices.

\begin{{algorithm}}[t]
\caption{{Warm-Start Multi-$\mu$ Caro--Wei Decoding with TRW-NCBP}}
\label{{alg:decoding}}
\small
\textbf{{Input:}} Graph $G=(V,E)$ with precomputed $c_{{ij}}=\log(1+t_{{ij}})$, trained $L$-layer TRW-NCBP $f_\theta$ ($\mu_{{\mathrm{{base}}}}=2.2$, $L=12$), replicas $K=32$, $\eta=0.14$, $L_{{\mathrm{{cold}}}}=12$, $L_{{\mathrm{{warm}}}}=6$.
\begin{{enumerate}}\setlength{{\itemsep}}{{2pt}}
    \item Initialize $V_{{\mathrm{{act}}}}^{{(k)}} \leftarrow V$, $S^{{(k)}} \leftarrow \emptyset$, linearly spaced $\Delta\mu_k \in [-0.8, 1.8]$ ($\mu_k = 2.2 + \Delta\mu_k$, $k=1,\dots,K$), and $h_{{\mathrm{{state}}}} \leftarrow \mathrm{{None}}$.
    \item \textbf{{while}} $\exists k$ such that $V_{{\mathrm{{act}}}}^{{(k)}} \neq \emptyset$ \textbf{{do}}
    \item \quad Apply exact incremental degree-$\le 1$ kernelization $\mathcal{{K}}$ to each $V_{{\mathrm{{act}}}}^{{(k)}}$ and append committed nodes to $S^{{(k)}}$.
    \item \quad \textbf{{if}} all $V_{{\mathrm{{act}}}}^{{(k)}} = \emptyset$ \textbf{{then break}}
    \item \quad \textbf{{if}} $h_{{\mathrm{{state}}}} = \mathrm{{None}}$ \textbf{{then}} set $h_{{\mathrm{{init}}}} \sim \mathcal{{N}}(0, 0.35^2)$ on active edges and layer range $\mathcal{{I}} = \{{1,\dots,L_{{\mathrm{{cold}}}}\}}$; \textbf{{else}} set $h_{{\mathrm{{init}}}}$ to $h_{{\mathrm{{state}}}}$ masked to surviving active edges and $\mathcal{{I}} = \{{L-L_{{\mathrm{{warm}}}}+1,\dots,L\}}$.
    \item \quad $(p, h_{{\mathrm{{state}}}}) \leftarrow f_\theta(G, V_{{\mathrm{{act}}}}, \mu, h_{{\mathrm{{init}}}}; \mathcal{{I}})$.
    \item \quad \textbf{{for}} each active replica $k = 1, \dots, K$ \textbf{{do}}
    \item \qquad Compute $n_{{\mathrm{{commit}}}} \leftarrow \max\!\big(1, \lfloor \eta \sum_{{v \in V_{{\mathrm{{act}}}}^{{(k)}}}} \frac{{1}}{{d_{{\mathrm{{act}}}}^{{(k)}}(v)+1}} \rfloor\big)$.
    \item \qquad Greedily commit up to $n_{{\mathrm{{commit}}}}$ mutually non-adjacent nodes in descending order of $p^{{(k)}}$; delete closed neighborhoods.
    \item \textbf{{return}} a largest verified independent set among $\{{S^{{(k)}}\}}_{{k=1}}^K$ (optionally refined by $1$--$2$ swap 2-Opt).
\end{{enumerate}}
\end{{algorithm}}

""" + build_complexity_tex() + r"""
\input{TRW_NCBP_Theorems_and_Proofs.tex}

""" + sec5_1_2 + sec5_3 + sec5_4 + r"""
\input{neurocomputing_evidence.tex}

\section{Conclusion and Limitations}
We presented TRW-NCBP, a triangle-gated directed-edge neural cavity solver for the maximum independent set problem. The method combines exact clipped-BP trajectory preservation on triangle-free graphs (Theorem~\ref{thm:bethe_preservation}), a frozen-parameter Hashimoto contraction condition on isolated cliques (Theorem~\ref{thm:contraction}), label-free empirical elite-solution alignment with Warm-Start trajectory training, and Caro--Wei adaptive decimation (Theorem~\ref{thm:kernel_carowei}). Across the archival A100 benchmarks, raw decoding improves over wall-clock-matched Greedy+2-Opt on five of six held-out synthetic families ($p_{\mathrm{holm}} \le 1.22\times 10^{-3}$; no detected advantage on \textsc{RGG-200}, $p_{\mathrm{holm}} = 1.00$), attains $98.94\%$ OPT on \textsc{SATLIB} and $92.69\%$ raw ($92.87\%$ +2-Opt) on \textsc{DIMACS}, and brings step-0 frozen-operator Ritz estimates below $0.98$ on all $131/131$ eligible synthetic and $5/5$ eligible \textsc{DIMACS} instances initially unstable under \textsc{Pure-BP}.

The matched-budget $305$-graph RTX~4070 ablation (Section~\ref{sec:mechanism_ablation}) confirms $100\%$ verified feasibility across all $1{,}220$ runs and separates joint learned neural corrections (""" + f"{u_trw}/{u_denom}" + r""" initially BP-unstable step-0 maps stabilized below $0.98$ vs.\ """ + f"{u_fix}/{u_denom}" + r""" for fixed decay $\gamma=0.425$; """ + f"${ov_cmp['trw_full_minus_fixed_trw_bp']['mean_diff']:+.2f}$" + r""" nodes overall) from Caro--Wei adaptive decimation (""" + f"${ov_cmp['trw_full_minus_trw_fixed_peel']['mean_diff']:+.2f}$" + r""" nodes over fixed $6\%$ peeling). In paired $90$-graph RTX~4070 comparisons against \textsc{X$^2$GNN} and \textsc{pCQO-MIS} (Section~\ref{sec:external_baselines}), \textsc{TRW-NCBP} matches \textsc{X$^2$GNN} (\texttt{rb200-300}, $R=256$) on \textsc{SATLIB} at $4.9\times$ lower latency and avoids the out-of-distribution drop of \textsc{X$^2$GNN} (\texttt{er750}), while \textsc{pCQO-MIS} achieves stronger \textsc{DIMACS} recovery (""" + f"{pcqo_dim_30['mean_pct_opt_when_feasible']:.2f}\\%" + r""" OPT) under its official Appendix~E.1 settings yet loses coverage when \textsc{SATLIB} settings are transferred without retuning.

\paragraph{Limitations and Future Work.} First, because $g_{ij}$ depends on $3$-cycle counts $t_{ij}$, TRW-NCBP reduces identically to clipped $0.5$-damped BP on triangle-free graphs with even cycles (e.g., $C_4$ or bipartite graphs); extending the structural gate to $4$-cycle motifs while preserving tree invariance is a natural next step. Second, Theorem~\ref{thm:contraction} characterizes the autonomous frozen-parameter map rather than the full state-dependent neural layer (whose MLP takes $h_{\mathrm{rev}}$ and applies $[-12, 12]$ clipping), saturated sparse 3-SAT fixed points frequently exit $(-12, 12)$, and Arnoldi Ritz estimates verify the dominant candidate eigenpair residual without providing an exhaustive full-spectrum certificate; extending formal stability bounds to full-network JVPs remains open. Third, raw \textsc{TRW-NCBP} remains close to multi-$\mu$ \textsc{Pure-BP} across all $305$ test graphs ($-0.06$ nodes) and trails specialized C++ \textsc{KaMIS} or family-tuned \textsc{pCQO-MIS} on \textsc{DIMACS} and \textsc{SATLIB}. Integrating TRW-NCBP marginals as a fast branching oracle inside exact or branch-and-reduce C++ solvers and evaluating additional supervised diffusion checkpoints (e.g., \textsc{Fast T2T}) under matched training budgets are practical directions for future work.

\section*{Statements and Declarations}
\paragraph{Data and Code Availability} Source code, verified A100 and L4 primary/cold-trained checkpoints (\texttt{run\_20261205\_032131\_02b77e03} and \texttt{run\_20261205\_044221\_5db91aaf}), historical L4 ablation summaries and notebooks, per-instance A100/RTX~4070 observations for the $305$-graph ablation and \textsc{SATLIB}-configuration \textsc{pCQO-MIS} runs, and SHA-256 verification manifests are openly archived under the MIT License on Zenodo at \url{""" + repository_url + r"""} (concept DOI resolving to the latest release; v1 record \texttt{10.5281/zenodo.24868288}) and mirrored on GitHub at \url{""" + github_url + r"""}. The newly added $90$-graph \textsc{X$^2$GNN} and Appendix~E.1 \textsc{pCQO-MIS} evaluation scripts, per-instance records, and SHA-256 manifests are packaged for release under the same Zenodo concept DOI and GitHub repository upon submission. External \textsc{SATLIB} and \textsc{DIMACS} benchmark files, \textsc{KaMIS}, and pretrained \textsc{X$^2$GNN} checkpoints (\texttt{rb200-300.pt}, \texttt{er750.pt}) are obtained from their respective upstream repositories under their original licenses and verified via SHA-256 checksums.

\paragraph{Funding.} This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

\paragraph{Declaration of competing interests.} The author declares that he has no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

\section*{CRediT authorship contribution statement}
Zihan Yin: Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Writing -- original draft, Writing -- review \& editing.

\section*{Declaration of generative AI and AI-assisted technologies in the manuscript preparation process}
During the preparation of this work, the author used """ + latex_escape(ai_tools) + r""" to assist with manuscript editing, software verification checks, and reproducibility-archive auditing. All figures and the graphical abstract were generated programmatically using Python and Matplotlib from verified experiment records rather than generative image models. After using these tools, the author reviewed and edited the content as needed and takes full responsibility for the content of the published article.

\begingroup
\setlength{\bibsep}{1.5pt}
\sloppy
\small
\bibliographystyle{elsarticle-num}
\bibliography{refs}
\endgroup

\clearpage
\appendix
\setcounter{table}{0}
\renewcommand{\thetable}{A.\arabic{table}}
\renewcommand{\theHtable}{appendixA.\arabic{table}}
\section{Per-Instance DIMACS Benchmark Breakdown}
\label{app:dimacs}

Tables~\ref{tab:dimacs_detail} and~\ref{tab:dimacs_spectral} report the complete per-instance quality, graph dimensions, final-layer update energy, step-0 frozen-operator Arnoldi Ritz spectral estimates, and GPU decoding latencies across all $10$ SHA-256 locked canonical \textsc{DIMACS} maximum-clique complement graphs~\cite{johnson1996cliques} evaluated zero-shot by the A100 seed-$42$ \textsc{TRW-NCBP} model ($L_{\mathrm{warm}}=6$, trained solely on $96$ synthetic $N=160$ graphs). Vertex counts $N$, complement edge counts $M$, and reference optima ($\alpha(\bar{G}) = \omega(G)$) follow the pinned benchmark manifest.

\input{tab_dimacs_a100.tex}

\clearpage
\setcounter{table}{0}
\setcounter{figure}{0}
\renewcommand{\thetable}{B.\arabic{table}}
\renewcommand{\theHtable}{appendixB.\arabic{table}}
\renewcommand{\thefigure}{B.\arabic{figure}}
\renewcommand{\theHfigure}{appendixB.\arabic{figure}}
\input{legacy_l4_appendix.tex}

\end{document}
"""


def _add_styled_paragraph(
    doc: Any,
    text: str,
    *,
    bold_prefix: str = "",
    size: int = 11,
    space_after: int = 6,
    color: Any = None,
) -> Any:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.bold = True
        r_pre.font.name = "Calibri"
        r_pre.font.size = Pt(size)
        if color is not None:
            r_pre.font.color.rgb = color
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(size)
    if color is not None:
        r.font.color.rgb = color
    return p


def write_highlights(destination: Path, *, write_docx: bool = True) -> tuple[Path, Path | None]:
    for h in HIGHLIGHTS:
        if len(h) > 85:
            raise ValueError(f"Highlight exceeds 85 characters ({len(h)}): {h}")
    txt_path = destination / "Highlights.txt"
    txt_path.write_text("\n".join(f"- {h}" for h in HIGHLIGHTS) + "\n", encoding="utf-8")
    if not write_docx:
        return txt_path, None
    if docx is None:
        raise RuntimeError("python-docx is required to write Highlights.docx")
    doc = docx.Document()
    hp = doc.add_paragraph()
    r = hp.add_run("Highlights")
    r.bold = True
    r.font.name = "Calibri"
    r.font.size = Pt(14)
    for item in HIGHLIGHTS:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(4)
        run = p.add_run(item)
        run.font.name = "Calibri"
        run.font.size = Pt(11)
    docx_path = destination / "Highlights.docx"
    doc.save(str(docx_path))
    return txt_path, docx_path


def write_coi_docx(destination: Path, date_str: str = DEFAULT_DATE) -> Path:
    doc = docx.Document()
    title = doc.add_paragraph()
    rt = title.add_run("Declaration of Interest Statement")
    rt.bold = True
    rt.font.name = "Calibri"
    rt.font.size = Pt(14)

    _add_styled_paragraph(
        doc,
        "Tree-Reweighted Neural Cavity Belief Propagation with Caro–Wei Adaptive Decimation for Maximum Independent Set",
        bold_prefix="Manuscript Title: ",
    )
    _add_styled_paragraph(
        doc,
        "Zihan Yin (University of Electronic Science and Technology of China, Chengdu, China)",
        bold_prefix="Author: ",
    )
    _add_styled_paragraph(doc, date_str, bold_prefix="Date: ", space_after=10)

    sub = doc.add_paragraph()
    rs = sub.add_run("Declaration of Competing Interests")
    rs.bold = True
    rs.font.name = "Calibri"
    rs.font.size = Pt(12)

    _add_styled_paragraph(
        doc,
        "The author declares that he has no known competing financial interests or personal "
        "relationships that could have appeared to influence the work reported in this paper.",
        bold_prefix="\u2612 ",
    )
    _add_styled_paragraph(
        doc,
        "The author declares the following financial interests/personal relationships which may "
        "be considered as potential competing interests: None.",
        bold_prefix="\u2610 ",
    )
    coi_path = destination / "Declaration_of_Competing_Interests.docx"
    doc.save(str(coi_path))
    return coi_path


def write_cover_letter(
    destination: Path,
    ablation_summary: dict[str, Any],
    ext_summary: dict[str, Any],
    repository_url: str,
    github_url: str,
    postal_address: str,
    date_str: str = DEFAULT_DATE,
    *,
    write_docx: bool = True,
) -> tuple[Path, Path | None]:
    ov_cmp = ablation_summary["overall"]["paired_comparisons"]
    unstab = ablation_summary["by_bp_stability"]["pure_bp_initially_unstable"]
    u_cfg = unstab["configs"]
    u_cmp = unstab["paired_comparisons"]
    u_denom = u_cfg["trw_full"]["pure_bp_unstable_denom"]
    u_fix = u_cfg["fixed_trw_bp"]["stabilized_lt_098"]
    u_trw = u_cfg["trw_full"]["stabilized_lt_098"]

    ext_map = {(r["family"], r["profile"]): r for r in ext_summary["by_family_profile"]}
    x2_sat_256 = ext_map[("SATLIB", "x2gnn_rb200-300_k8_R256")]
    x2_sat_er64 = ext_map[("SATLIB", "x2gnn_er750_k8_R64")]
    pcqo_dim_30 = ext_map[("DIMACS", "pcqo_dimacs_30s")]
    pcqo_rb_1 = ext_map[("RB-Inspired-500", "pcqo_dimacs_1s")]

    paragraphs = [
        ("Cover Letter — Neurocomputing", True, 14, 10),
        (f"Date: {date_str}", False, 11, 2),
        ("To: Professor Zidong Wang, Editor-in-Chief, Neurocomputing", False, 11, 2),
        (f"From: Zihan Yin, University of Electronic Science and Technology of China (UESTC), {postal_address}", False, 11, 2),
        ("Email: 2024080910001@std.uestc.edu.cn", False, 11, 10),
        ("Dear Professor Wang and Editorial Board,", False, 11, 8),
        (
            'We are submitting our manuscript, "Tree-Reweighted Neural Cavity Belief Propagation with '
            'Caro–Wei Adaptive Decimation for Maximum Independent Set," to Neurocomputing via Elsevier\'s '
            "Article Transfer Service (transferred from Applied Soft Computing, ASOC-D-26-22600), and we "
            "request subscription (non-open-access) publication. We study when learned cavity updates can "
            "stabilize hard-core belief propagation on clustered graphs without exact-solver training labels.",
            False, 11, 8,
        ),
        ("Summary of Main Contributions", True, 12, 4),
        (
            "We train the neural correction on 96 small synthetic graphs (N=160) without MILP labels and prove "
            "that TRW-NCBP reproduces clipped, damped BP trajectories identically on triangle-free graphs while "
            "admitting a local frozen-map contraction condition on isolated cliques.",
            False, 11, 6,
        ),
        (
            "1. Cavity updates and local contraction: TRW-NCBP performs O(|E|) non-backtracking neighbor "
            "aggregation (O(K[L(|E|H+|V|)+|V|H]) per batched L-layer forward pass) without forming the "
            "2|E|x2|E| Hashimoto matrix. On archival A100 benchmarks, step-0 frozen-operator Arnoldi Ritz "
            "estimates drop below 0.98 on 131/131 eligible synthetic and 5/5 eligible DIMACS instances "
            "initially unstable under Pure-BP (Theorems 1–2).",
            False, 11, 4,
        ),
        (
            "2. Same-budget ablation on 305 graphs (Section 5.5): Across 305 test graphs on RTX 4070 (1,220 "
            f"verified runs, 100% feasible), joint learned neural corrections stabilize {u_trw}/{u_denom} "
            f"initially BP-unstable step-0 frozen maps below 0.98 versus {u_fix}/{u_denom} for an unlearned "
            f"fixed-decay baseline sharing the same triangle gate (gamma = 0.425; "
            f"{ov_cmp['trw_full_minus_fixed_trw_bp']['mean_diff']:+.2f} nodes overall). Caro–Wei adaptive "
            f"decimation gains {ov_cmp['trw_full_minus_trw_fixed_peel']['mean_diff']:+.2f} nodes on average "
            f"({u_cmp['trw_full_minus_trw_fixed_peel']['mean_diff']:+.2f} on unstable graphs) over fixed 6% peeling.",
            False, 11, 4,
        ),
        (
            "3. GPU comparisons on 90 instances (Section 5.6): On 90 SHA-256 verified instances "
            "(RB-Inspired-500, SATLIB, DIMACS) on RTX 4070, we compare against unsupervised X2GNN (ICLR 2025; "
            "official rb200-300 and er750 checkpoints) and FP32 pCQO-MIS (ICML 2025; transferred SATLIB and "
            f"official Appendix E.1 DIMACS settings). TRW-NCBP matches X2GNN (rb200-300, R=256: "
            f"{x2_sat_256['mean_size_when_feasible']:.2f}) on SATLIB at 4.9x lower median latency and avoids "
            f"the out-of-distribution drop of X2GNN (er750: {x2_sat_er64['mean_size_when_feasible']:.2f} on "
            f"SATLIB). Under official Appendix E.1 settings, pCQO-MIS reaches "
            f"{pcqo_dim_30['mean_pct_opt_when_feasible']:.2f}% OPT on DIMACS in 30 s, whereas on "
            "RB-Inspired-500 fixed-effort TRW-NCBP (K=32, median 1,080 ms) leads pCQO-MIS (1 s internal batch "
            f"budget, median 1,025 ms) by {pcqo_rb_1['trw_minus_baseline_mean_on_feasible']:+.2f} nodes across "
            "all 30 graphs while retaining 100% zero-retuning feasibility across all suites.",
            False, 11, 8,
        ),
        ("Author Declarations and Open-Science Materials", True, 12, 4),
        ("- This manuscript is original, has not been published elsewhere, and is not under consideration by any other journal.", False, 11, 3),
        ("- The sole author declares no competing financial or non-financial interests and received no external funding.", False, 11, 3),
        (
            f"- Source code, verified checkpoints, archived per-instance A100/RTX 4070 benchmark records (305-graph "
            f"ablation and SATLIB-configuration pCQO-MIS), and SHA-256 manifests are archived on Zenodo ({repository_url}) "
            f"and mirrored on GitHub ({github_url}); the newly added 90-graph X2GNN and Appendix E.1 pCQO-MIS "
            f"evaluation scripts and records are prepared for release under the same Zenodo concept DOI and GitHub "
            f"repository upon submission.",
            False, 11, 8,
        ),
        ("Thank you for your time and consideration.", False, 11, 8),
        ("Sincerely,", False, 11, 2),
        ("Zihan Yin", True, 11, 2),
        ("University of Electronic Science and Technology of China (UESTC)", False, 11, 2),
        ("2024080910001@std.uestc.edu.cn", False, 11, 2),
    ]

    md_path = destination / "COVER_LETTER.md"
    md_path.write_text("\n\n".join(txt for txt, _, _, _ in paragraphs) + "\n", encoding="utf-8")
    if not write_docx:
        return md_path, None
    if docx is None:
        raise RuntimeError("python-docx is required to write COVER_LETTER.docx")
    doc = docx.Document()
    for txt, is_bold, sz, after in paragraphs:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(after)
        run = p.add_run(txt)
        run.bold = is_bold
        run.font.name = "Calibri"
        run.font.size = Pt(sz)
    docx_path = destination / "COVER_LETTER.docx"
    doc.save(str(docx_path))
    return md_path, docx_path


def _write_clean_zip_atomic(src_dir: Path, files: list[str], out_zip: Path) -> Path:
    from zipfile import ZIP_DEFLATED, ZipFile

    main_fp = src_dir / MAIN_TEX
    if not main_fp.is_file():
        raise FileNotFoundError(f"Main LaTeX entry missing: {main_fp}")
    # Verify every \input{} and \includegraphics{} target exists in packaged files
    file_set = set(files)
    all_tex = "\n".join((src_dir / f).read_text(encoding="utf-8") for f in files if f.endswith(".tex"))
    for inc in re.findall(r"\\input\{([^}]+)\}", all_tex):
        target = inc if inc.endswith(".tex") else f"{inc}.tex"
        if target not in file_set:
            raise FileNotFoundError(f"Missing \\input target in ZIP: {target}")
    for gfx in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", all_tex):
        if gfx not in file_set:
            raise FileNotFoundError(f"Missing \\includegraphics target in ZIP: {gfx}")

    tmp_zip = out_zip.with_suffix(".zip.tmp")
    with ZipFile(tmp_zip, "w", compression=ZIP_DEFLATED) as zf:
        for name in sorted(files):
            zf.write(src_dir / name, arcname=name)
    tmp_zip.replace(out_zip)
    return out_zip


def _compile_elsarticle_pdf(source_zip: Path, out_pdf: Path, tectonic: str) -> Path:
    import tempfile
    from zipfile import ZipFile

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with ZipFile(source_zip, "r") as zf:
            zf.extractall(tmp_dir)
        cmd = [tectonic, "--outdir", str(tmp_dir), str(tmp_dir / MAIN_TEX)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Tectonic compilation failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        built = tmp_dir / MAIN_TEX.replace(".tex", ".pdf")
        if not built.is_file():
            raise FileNotFoundError(f"Expected compiled PDF at {built}")
        shutil.copyfile(built, out_pdf)
    return out_pdf


def build_source_zip(
    destination: Path,
    ablation_manifest: dict[str, Any],
    ablation_summary: dict[str, Any],
    ablation_audit: dict[str, Any],
    ablation_fig: Path,
    profile: dict[str, Any],
    budget_summary_rows: list[dict[str, Any]],
    structure: dict[str, Any],
    cor_manifest: dict[str, Any],
    ext_fig: Path,
    extended: dict[str, Any] | None,
    ext_manifest: dict[str, Any],
    ext_summary: dict[str, Any],
    repository_url: str,
    github_url: str,
    ai_tools: str,
    write_zip_fn: Any,
) -> Path:
    src = destination / "neurocomputing_elsarticle_src"
    if src.exists():
        shutil.rmtree(src)
    src.mkdir(parents=True, exist_ok=True)

    overleaf_src = PAPER / "overleaf_src"

    # Copy ONLY clean A100 figures & tables with clean Neurocomputing filenames (zero asoc/cor/r10 traces!)
    for fname in (
        "fig_oscillation_spectral_a100.pdf",
        "fig_warmstart_pareto_a100.pdf",
        "fig_public_benchmarks_a100.pdf",
        "tab_main_a100.tex",
        "tab_public_a100.tex",
        "tab_dimacs_a100.tex",
    ):
        shutil.copyfile(overleaf_src / fname, src / fname)

    # Rename historical L4 figure cleanly
    shutil.copyfile(overleaf_src / "fig_ablation_comparison.pdf", src / "fig_legacy_l4_ablation.pdf")
    # Copy freshly rendered Neurocomputing figures
    shutil.copyfile(ablation_fig, src / "fig_mechanism_ablation_305.pdf")
    shutil.copyfile(ext_fig, src / "fig_external_baselines_rtx4070.pdf")

    # Write clean TeX modules & verified 31-entry BibTeX
    (src / "refs.bib").write_text(VERIFIED_REFS_BIB.strip() + "\n", encoding="utf-8")
    (src / "TRW_NCBP_Theorems_and_Proofs.tex").write_text(build_theorems_tex(overleaf_src), encoding="utf-8")
    (src / "neurocomputing_evidence.tex").write_text(
        build_evidence_tex(
            ablation_manifest,
            ablation_summary,
            ablation_audit,
            profile,
            budget_summary_rows,
            structure,
            cor_manifest,
            extended,
            ext_manifest,
            ext_summary,
        ),
        encoding="utf-8",
    )
    (src / "legacy_l4_appendix.tex").write_text(build_legacy_l4_appendix_tex(overleaf_src), encoding="utf-8")
    main_tex_str = build_elsarticle_main_tex(
        overleaf_src,
        ablation_summary,
        ext_summary,
        repository_url,
        github_url,
        ai_tools,
    )
    # elsarticle automatically appends a period to \paragraph{...} and prefixes "Appendix " to appendix \ref{...}
    main_tex_str = re.sub(r"\\paragraph\{([^}]+)\.\}", r"\\paragraph{\1}", main_tex_str)
    main_tex_str = re.sub(r"Appendix~\\ref\{(app:[^}]+)\}", r"\\ref{\1}", main_tex_str)
    (src / MAIN_TEX).write_text(main_tex_str, encoding="utf-8")

    # Tighten copied A100 table captions and remove whole-column bolding in tab_public_a100 (overleaf_src stays frozen)
    tab_main_p = src / "tab_main_a100.tex"
    tab_main_txt = tab_main_p.read_text(encoding="utf-8")
    tab_main_txt = _replace_once(
        tab_main_txt,
        r"\caption{Main $3$-seed held-out synthetic MIS quality ($K=32$, Warm-Trained TRW-NCBP, $L_{\mathrm{warm}}=6$ frozen on held-out validation, verified \texttt{run\_20261205\_032131\_02b77e03} on NVIDIA A100-SXM4-40GB; $50$/$30$/$15$ test graphs). TRW 3-Seed reports cross-seed mean $\pm$ std across seeds $42,1024,2026$ (all sharing the same $96$-graph training pool); TRW s42 (raw/+2Opt) and all baselines use seed~$42$. Within-family Holm--Bonferroni one-sided paired Wilcoxon tests on seed~$42$ ($m=5$ baselines on $N\le 500$; $m=4$ on \textsc{ER-1000}) detect an advantage for raw TRW decoding over \textsc{MS-G(Time)} on $5/6$ families ($p_{\mathrm{holm}}\le 1.22\times 10^{-3}$) and do not detect an advantage on \textsc{RGG-200} ($p_{\mathrm{holm}}=1.00$). \textsc{KaMIS} ($0.5\text{s}$ for $N\le 300$, $1.0\text{s}$ for $N>300$ on CPU) is reported descriptively under the stated hardware/budget protocol; update energy, frozen-operator spectral estimates, and latencies appear in Table~\ref{tab:runtime_spectral_a100}.}",
        r"\caption{Held-out synthetic MIS quality on NVIDIA A100-SXM4-40GB ($K=32$, $L_{\mathrm{warm}}=6$; $50$/$30$/$15$ graphs per family). TRW 3-seed reports mean $\pm$ std across seeds $42, 1024, 2026$ on the shared $96$-graph training pool; TRW s42 (raw/+2Opt) and all baselines use seed~$42$, with CPU \textsc{KaMIS} ($0.5\text{s}$ for $N\le 300$, $1.0\text{s}$ for $N>300$) reported descriptively. Update energy, spectral estimates, and latencies appear in Table~\ref{tab:runtime_spectral_a100}.}",
    )
    tab_main_txt = _replace_once(
        tab_main_txt,
        r"\caption{Synthetic final-layer update energy (Upd.\,E), frozen-operator interior Arnoldi Ritz spectral estimates (seed~$42$, single near-base replica, residual-verified interior fixed points $\|h^*-\mathcal{F}(h^*)\|_\infty \le 10^{-6}$, $h^*\in(-12,12)$, candidate eigenpair residual $\le 10^{-3}$; complete dense spectra are used for $|\vec E_{\mathrm{act}}|\le 400$ and Arnoldi Ritz estimates for $|\vec E_{\mathrm{act}}|>400$, which covers all $245$ test graphs), and mean decoding latencies (\texttt{raw\_ms} for Pure-BP/TRW decoding on NVIDIA A100-SXM4-40GB, including CPU decimation, vs.\ CPU \textsc{KaMIS} under $0.5\text{s}$/$1.0\text{s}$ limits). ``Eligible / Common'' lists pairs classifiable outside the $\pm 0.02$ gray zone out of common-paired interior instances; ``Below threshold'' counts initially BP-unstable eligible graphs whose TRW Ritz estimate is $< 0.98$.}",
        r"\caption{Synthetic final-layer update energy (Upd.\,E), step-0 interior frozen-operator Ritz spectral estimates (seed~$42$, single near-base replica; audit tolerances in Section~\ref{sec:experiments}), and mean decoding times (\texttt{raw\_ms} on A100 vs.\ CPU \textsc{KaMIS} under $0.5\text{s}$/$1.0\text{s}$ solver limits). ``Eligible / common'' counts pairs outside the $\pm 0.02$ gray zone out of common-paired interior instances; ``Below threshold'' counts initially BP-unstable eligible graphs with TRW Ritz estimate $< 0.98$.}",
    )
    tab_main_p.write_text(tab_main_txt, encoding="utf-8")

    tab_pub_p = src / "tab_public_a100.tex"
    tab_pub_txt = tab_pub_p.read_text(encoding="utf-8")
    tab_pub_txt = _replace_once(
        tab_pub_txt,
        r"\caption{Zero-shot out-of-distribution generalization on SHA-256 locked external public benchmarks (seed-$42$ model trained solely on $96$ synthetic $N=160$ graphs; verified A100 run \texttt{run\_20261205\_032131\_02b77e03}). \textsc{SATLIB} raw decoding reaches $398.74$ in $525$\,ms ($398.78$ with optional 2-Opt; $+0.30$ nodes over \textsc{Pure-BP}, one-sided paired Wilcoxon with a normal approximation, unadjusted $p=0.0137$, within-family Holm-$5$ $p_{\mathrm{holm}}=0.0685$); on the $10$-instance spectral audit subset, \textsc{Pure-BP} has $8$ \texttt{outside\_interior}, $1$ \texttt{fp\_not\_converged}, and $1$ interior point, while TRW has $10/10$ \texttt{outside\_interior} ($0$ common-paired interior instances). \textsc{DIMACS} reports mean Approximation Ratio ($\%$ of proven exact OPT; descriptive $+2.25$ percentage points for raw TRW over \textsc{Pure-BP}, Holm-$5$ $p_{\mathrm{holm}}=1.00$); per-instance metrics appear in Appendix~\ref{app:dimacs}.}",
        r"\caption{Zero-shot A100 generalization on public benchmarks (seed-$42$ model trained on $96$ synthetic $N=160$ graphs). \textsc{SATLIB} lists mean MIS size with percentage of exact OPT in parentheses; \textsc{DIMACS} lists per-instance mean \%OPT for raw and $+2$-Opt decoding (per-instance rows in \ref{app:dimacs}).}",
    )
    tab_pub_txt = tab_pub_txt.replace(
        r"\shortstack{\textbf{398.74}\\\textbf{(98.94\%)}} & \shortstack{\textbf{398.78}\\\textbf{(98.95\%)}}",
        r"\shortstack{398.74\\(98.94\%)} & \shortstack{398.78\\(98.95\%)}",
    ).replace(
        r"& \textbf{92.69\%} & \textbf{92.87\%} &",
        r"& 92.69\% & 92.87\% &",
    )
    tab_pub_p.write_text(tab_pub_txt, encoding="utf-8")

    # Also fix Appendix~\ref{app:...} inside included TeX files (Theorems and tab_public_a100)
    for inc_name in ("TRW_NCBP_Theorems_and_Proofs.tex", "tab_public_a100.tex"):
        inc_p = src / inc_name
        inc_txt = inc_p.read_text(encoding="utf-8")
        inc_txt = re.sub(r"Appendix~\\ref\{(app:[^}]+)\}", r"\\ref{\1}", inc_txt)
        inc_p.write_text(inc_txt, encoding="utf-8")

    # Guard: ensure zero legacy journal/round filenames or labels enter the source ZIP
    for p in src.iterdir():
        if re.search(r"asoc|cor_|r10", p.name, re.I):
            raise ValueError(f"Legacy filename leaked into Neurocomputing source dir: {p.name}")
        if p.suffix == ".tex":
            labels = re.findall(r"\\label\{([^}]+)\}", p.read_text(encoding="utf-8"))
            bad_labels = [l for l in labels if re.search(r"asoc|cor[-_]|[-_]cor\b|r10", l, re.I)]
            if bad_labels:
                raise ValueError(f"Legacy LaTeX labels leaked in {p.name}: {bad_labels}")

    source_zip = destination / "TRW_NCBP_Neurocomputing_Source.zip"
    write_zip_fn(src, sorted(p.name for p in src.iterdir() if p.is_file()), source_zip)
    shutil.rmtree(src)
    return source_zip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation-dir", type=Path, default=ROOT / "05_asoc_experiments" / "rtx4070_mechanism_ablation_a100_seed42")
    parser.add_argument("--cor-run", type=Path, default=ROOT / "05_cor_experiments" / "rtx4070_full_a100_seed42")
    parser.add_argument("--cor-summary", type=Path, default=ROOT / "05_cor_experiments" / "rtx4070_full_a100_seed42" / "rtx_summary.json")
    parser.add_argument("--structure", type=Path, default=ROOT / "05_cor_experiments" / "rtx4070_full_a100_seed42" / "archived_structure.json")
    parser.add_argument("--extended-run", type=Path, default=ROOT / "05_cor_experiments" / "rtx4070_pcqo_extended_a100_seed42")
    parser.add_argument("--extended-summary", type=Path, default=ROOT / "05_cor_experiments" / "rtx4070_pcqo_extended_a100_seed42" / "rtx_pcqo_extended_summary.json")
    parser.add_argument("--external-dir", type=Path, default=ROOT / "05_neurocomputing_experiments" / "rtx4070_external_baselines")
    parser.add_argument("--output", type=Path, default=PAPER / "neurocomputing_submission")
    parser.add_argument("--repository-url", default=DEFAULT_ZENODO_CONCEPT_DOI)
    parser.add_argument("--github-url", default=DEFAULT_GITHUB_URL)
    parser.add_argument("--postal-address", default=DEFAULT_POSTAL_ADDRESS)
    parser.add_argument("--ai-tools", default="OpenAI Codex and Google Antigravity")
    parser.add_argument("--tectonic", default=r"C:\Users\YZH\.local\bin\tectonic.exe")
    parser.add_argument("--skip-pdf", action="store_true")
    parser.add_argument("--skip-docx", action="store_true")
    parser.add_argument("--only-docx", action="store_true")
    args = parser.parse_args()

    if args.output.resolve().is_relative_to(RESULTS.resolve()):
        parser.error("output must be outside 03_results_and_checkpoints")

    if args.only_docx:
        ablation_summary = json.loads((args.ablation_dir / "stratified_summary.json").read_text(encoding="utf-8"))
        _, _, ext_summary = _load_external_baselines(args.external_dir)
        args.output.mkdir(parents=True, exist_ok=True)
        cover_md, cover_docx = write_cover_letter(
            args.output, ablation_summary, ext_summary, args.repository_url, args.github_url, args.postal_address, write_docx=True
        )
        hl_txt, hl_docx = write_highlights(args.output, write_docx=True)
        coi_docx = write_coi_docx(args.output)
        for p in (cover_md, cover_docx, hl_txt, hl_docx, coi_docx):
            if p and p.is_file():
                print(f"{_sha256(p)}  {p.name}")
        return

    from build_asoc_submission import RUN, SOURCE_RUN, load_asoc_ablation
    from build_cor_submission import load_submission_summary

    ablation_manifest, ablation_summary, _ = load_asoc_ablation(args.ablation_dir)
    ablation_obs = json.loads((args.ablation_dir / "observations.json").read_text(encoding="utf-8"))
    ablation_audit = compute_ablation_audit_counts(ablation_obs)

    cor_manifest, profile = load_submission_summary(args.cor_run, args.cor_summary)
    budget_path = args.cor_run / "budget_summary.json"
    if _sha256(budget_path) != cor_manifest["artifacts_sha256"]["budget_summary.json"]:
        raise ValueError("budget_summary.json SHA-256 mismatch")
    budget_summary_rows = json.loads(budget_path.read_text(encoding="utf-8"))
    ext_cor_manifest, extended = load_submission_summary(args.extended_run, args.extended_summary)
    if ext_cor_manifest["checkpoint_sha256"] != cor_manifest["checkpoint_sha256"]:
        raise ValueError("Primary and extended pCQO runs disagree on checkpoint SHA-256")
    if ablation_manifest["checkpoint_sha256"] != cor_manifest["checkpoint_sha256"]:
        raise ValueError("Ablation and pCQO runs disagree on checkpoint SHA-256")
    structure = json.loads(args.structure.read_text(encoding="utf-8"))
    if structure["source_run"] != SOURCE_RUN or structure["source_sha256"] != _sha256(RUN / "per_instance_synthetic.json"):
        raise ValueError("Structure summary does not match approved A100 synthetic results")

    ext_manifest, _, ext_summary = _load_external_baselines(args.external_dir)

    args.output.mkdir(parents=True, exist_ok=True)
    # Remove superseded old standalone figure names if present
    for stale in ("TRW_NCBP_Neurocomputing_Quality_Time.pdf", "TRW_NCBP_Neurocomputing_Ablation_Stratified.pdf"):
        sp = args.output / stale
        if sp.is_file():
            sp.unlink()

    ga_path = args.output / "TRW_NCBP_Neurocomputing_Graphical_Abstract.png"
    render_neurocomputing_graphical_abstract(ga_path, ablation_summary)

    abl_fig = args.output / "TRW_NCBP_Neurocomputing_Mechanism_Ablation.pdf"
    render_ablation_figure_clean(ablation_summary, abl_fig)

    ext_fig = args.output / "TRW_NCBP_Neurocomputing_External_Baselines.pdf"
    render_external_baselines_figure(profile, extended, ext_summary, ext_fig)

    source_zip = build_source_zip(
        args.output,
        ablation_manifest,
        ablation_summary,
        ablation_audit,
        abl_fig,
        profile,
        budget_summary_rows,
        structure,
        cor_manifest,
        ext_fig,
        extended,
        ext_manifest,
        ext_summary,
        args.repository_url,
        args.github_url,
        args.ai_tools.strip(),
        _write_clean_zip_atomic,
    )

    pdf_path = args.output / "TRW_NCBP_Neurocomputing_Manuscript.pdf"
    if not args.skip_pdf:
        _compile_elsarticle_pdf(source_zip, pdf_path, args.tectonic)

    do_docx = not args.skip_docx
    cover_md, cover_docx = write_cover_letter(
        args.output, ablation_summary, ext_summary, args.repository_url, args.github_url, args.postal_address, write_docx=do_docx
    )
    hl_txt, hl_docx = write_highlights(args.output, write_docx=do_docx)
    coi_docx = write_coi_docx(args.output) if do_docx else None

    for p in (source_zip, pdf_path, abl_fig, ext_fig, ga_path, cover_md, cover_docx, hl_txt, hl_docx, coi_docx):
        if p and p.is_file():
            print(f"{_sha256(p)}  {p.name}")


if __name__ == "__main__":
    main()
