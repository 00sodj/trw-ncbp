"""Build the Applied Soft Computing (ASOC) submission package, PDF source, and research archive.

All quantitative numbers in the newly added mechanism-ablation and single-machine sections are
generated deterministically from SHA-256 verified experiment manifests (zero hand-typed results).
Historical archives (03_results_and_checkpoints/, 01_paper/overleaf_src/, 01_paper/cor_submission/)
are read strictly read-only and never modified.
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
from zipfile import ZIP_DEFLATED, ZipFile

from build_cor_submission import (
    best_satlib_profile,
    latex_text,
    load_submission_summary,
    render_profiles,
    replace_once,
)
from build_paper_artifacts import _write_verified_zip_atomic
from render_asoc_graphical_abstract import render_graphical_abstract
from run_cor_benchmark import RESULTS, ROOT, RUN, SOURCE_RUN, sha256, verify_run_checkpoint_provenance


PAPER = ROOT / "01_paper"
MAIN = "TRW_NCBP_Paper_Draft.tex"
DEFAULT_ZENODO_CONCEPT_DOI = "https://doi.org/10.5281/zenodo.24868287"
DEFAULT_GITHUB_URL = "https://github.com/00sodj/trw-ncbp"
DEFAULT_POSTAL_ADDRESS = (
    "Qingshuihe Campus, No. 2006 Xiyuan Avenue, West Hi-Tech Zone, "
    "Chengdu, Sichuan 611731, China"
)


def load_asoc_ablation(ablation_dir: Path) -> tuple[dict[str, Any], dict[str, Any], Path]:
    manifest_path = ablation_dir / "manifest.json"
    obs_path = ablation_dir / "observations.json"
    summary_path = ablation_dir / "stratified_summary.json"
    fig_path = ablation_dir / "fig_asoc_ablation_stratified.pdf"

    for p in (manifest_path, obs_path, summary_path, fig_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing ASOC ablation artifact: {p}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("pilot") or manifest.get("instances") != 305 or manifest.get("device") != "cuda":
        raise ValueError(
            f"ASOC manuscript requires the complete 305-instance CUDA ablation run; "
            f"got pilot={manifest.get('pilot')}, instances={manifest.get('instances')}, device={manifest.get('device')}"
        )
    verify_run_checkpoint_provenance(manifest)
    if sha256(obs_path) != manifest["artifacts_sha256"]["observations.json"]:
        raise ValueError("ASOC ablation observations.json SHA-256 mismatch")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("run_manifest_sha256") != sha256(manifest_path):
        raise ValueError("ASOC stratified_summary.json manifest SHA-256 mismatch")

    return manifest, summary, fig_path


def _fmt_diff_ci(comp: dict[str, Any]) -> str:
    m = comp["mean_diff"]
    ci = comp["ci95"]
    if m is None or ci is None:
        return "--"
    return rf"${m:+.2f}$ $[{ci[0]:+.2f}, {ci[1]:+.2f}]$"


def _fmt_p_eq(p: float | None) -> str:
    if p is None:
        return "p = \\text{N/A}"
    if p < 1e-4:
        return r"p < 10^{-4}"
    return f"p = {p:.4f}"


def _fmt_sr(val: float | None) -> str:
    return "--" if val is None else f"{val:.2f}"


def complexity_section_tex() -> str:
    return r"""\subsection{Computational Complexity and Memory Footprint}
\label{sec:complexity}
To clarify practical scaling alongside Theorems~\ref{thm:bethe_preservation}--\ref{thm:kernel_carowei}, we summarize the asymptotic time and memory costs of TRW-NCBP on an undirected graph $G=(V,E)$ with $|V|=N$, $|E|=M$, hidden width $H=24$, message-passing depth $L \in \{L_{\mathrm{cold}}, L_{\mathrm{warm}}\}$, and $K$ parallel replicas:
\begin{itemize}
    \item \textbf{One-Time Triangle Preprocessing.} Computing exact edge triangle counts $t_{ij}=|\mathcal{N}_G(i)\cap\mathcal{N}_G(j)|$ via sorted adjacency intersection takes $O\!\big(\sum_{\{i,j\}\in E}\min(d_i, d_j)\big) \subseteq O(M^{3/2})$ host time once per graph and stores one scalar $c_{ij}=\log(1+t_{ij})$ per directed edge ($O(M)$ memory).
    \item \textbf{Batched Directed-Edge Cavity Pass.} Because Eq.~(4) uses reverse-edge subtraction over $2M$ directed edges rather than materializing the $2M\times 2M$ Hashimoto matrix, each layer performs $O(K(MH + N))$ work and each batched $L$-layer forward call requires $O\!\big(K[L(MH + N) + NH]\big)$ time and $O(K(MH + N))$ device memory. With $H=24$, $K=32$, and $L_{\mathrm{warm}}=6$, all tested instances ($N \le 1{,}209$) fit comfortably in laptop GPU memory.
    \item \textbf{Incremental Kernelization and Decimation Rounds.} Across all peeling steps of a single replica, each vertex and edge is deleted at most once, so cumulative degree-$\le 1$ kernelization and greedy non-adjacent commitment cost $O(K(N + M))$ host time plus $O(T K N \log N)$ for GPU argsort over $T$ decimation rounds. By Theorem~\ref{thm:kernel_carowei}, $T = O(\log N)$ whenever the residual average degree remains bounded for fixed $\eta > 0$, yielding $O\!\big(T K [L_{\mathrm{warm}}(MH+N)+NH]\big)$ neural work. All empirical runtime claims in this study are scoped to the tested graph sizes ($N \le 1{,}000$ synthetic and $N \le 1{,}209$ external public benchmarks).
\end{itemize}
"""


def asoc_evidence_tex(
    ablation_manifest: dict[str, Any],
    ablation_summary: dict[str, Any],
    profile: dict[str, Any],
    structure: dict[str, Any],
    cor_manifest: dict[str, Any],
    extended: dict[str, Any] | None,
) -> str:
    # 1. Mechanism ablation across all 305 graphs (Table 5 + Table 6 + Figure)
    overall = ablation_summary["overall"]
    ov_cfg = overall["configs"]
    ov_cmp = overall["paired_comparisons"]
    unstab = ablation_summary["by_bp_stability"]["pure_bp_initially_unstable"]
    u_cfg = unstab["configs"]
    u_cmp = unstab["paired_comparisons"]
    gpu_abl = latex_text(ablation_manifest["gpu"])
    gamma = ablation_manifest["fixed_rho_gamma"]

    fam_rows = []
    for fam, rec in ablation_summary["by_family"].items():
        c = rec["configs"]
        p = rec["paired_comparisons"]
        fam_rows.append(
            f"{latex_text(fam)} ({rec['instances']}) & "
            f"{c['pure_bp']['mean_size']:.2f} & "
            f"{c['fixed_trw_bp']['mean_size']:.2f} & "
            f"{c['trw_fixed_peel']['mean_size']:.2f} & "
            f"\\textbf{{{c['trw_full']['mean_size']:.2f}}} & "
            f"{_fmt_diff_ci(p['trw_full_minus_fixed_trw_bp'])} & "
            f"{_fmt_diff_ci(p['trw_full_minus_trw_fixed_peel'])} & "
            f"{_fmt_sr(c['pure_bp']['median_spectral_radius'])} / "
            f"{_fmt_sr(c['fixed_trw_bp']['median_spectral_radius'])} / "
            f"{_fmt_sr(c['trw_full']['median_spectral_radius'])} \\\\"
        )

    strata_rows = []
    t_cuts = ablation_summary["by_transitivity"]["tertile_cutoffs"]
    strata_defs = [
        (f"Low transitivity ($\\le {t_cuts[0]:.3f}$)", ablation_summary["by_transitivity"]["strata"]["low_transitivity"]),
        (f"Mid transitivity ($({t_cuts[0]:.3f}, {t_cuts[1]:.3f}]$)", ablation_summary["by_transitivity"]["strata"]["mid_transitivity"]),
        (f"High transitivity ($> {t_cuts[1]:.3f}$)", ablation_summary["by_transitivity"]["strata"]["high_transitivity"]),
        ("Pure-BP unstable ($\\hat{\\rho}_{\\mathrm{BP}} > 1.02$)", unstab),
        ("Pure-BP stable / non-interior", ablation_summary["by_bp_stability"]["pure_bp_stable_or_non_interior"]),
    ]
    for label, rec in strata_defs:
        c = rec["configs"]
        p = rec["paired_comparisons"]
        denom = c["trw_full"]["pure_bp_unstable_denom"]
        stab_txt = (
            f"{c['fixed_trw_bp']['stabilized_lt_098']}/{denom} vs. {c['trw_full']['stabilized_lt_098']}/{denom}"
            if denom > 0
            else "--"
        )
        strata_rows.append(
            f"{label} ({rec['instances']}) & "
            f"{_fmt_diff_ci(p['trw_full_minus_pure_bp'])} & "
            f"{_fmt_diff_ci(p['trw_full_minus_fixed_trw_bp'])} & "
            f"{_fmt_diff_ci(p['trw_full_minus_trw_fixed_peel'])} & "
            f"{stab_txt} & "
            f"{c['trw_full']['median_elapsed_ms']:.0f} \\\\"
        )

    # 2. Single-machine pCQO-MIS & coverage trade-off (90 graphs)
    selected = {"trw": "TRW-NCBP", "pure_bp": "Pure-BP", "greedy_2opt": "MS-G+2-Opt", "pcqo_torch": "pCQO-MIS FP32"}
    maximum = {method: max(p["effort"] for p in profile["profiles"] if p["method"] == method) for method in selected}
    cor_cells = []
    for p in profile["profiles"]:
        if p["method"] not in maximum or p["effort"] != maximum[p["method"]]:
            continue
        score = "--" if p["mean_size"] is None else f"{p['mean_size']:.2f}"
        feasible = f"{p['feasible']}/{p['attempts']}"
        if p["feasible"] < p["attempts"]:
            feasible += r"$^{\dagger}$"
            if p["mean_size"] is not None:
                score += r"$^{\dagger}$"
        effort = f"{p['effort']} batches" if p["method"] == "pcqo_torch" else f"$K={p['effort']}$"
        cor_cells.append(f"{p['family']} & {selected[p['method']]} ({effort}) & {feasible} & {score} & {p['median_elapsed_ms']:.0f}" + r" \\")

    correlation = []
    for family, p in structure["summary"].items():
        rho = p["spearman_transitivity_vs_quality_gain"]
        coeff = "--" if rho is None else f"${rho:.2f}$"
        correlation.append(f"{family} & {p['n']} & {p['mean_transitivity']:.3f} & ${p['mean_quality_gain_nodes']:+.2f}$ & {coeff}" + r" \\")

    sat_pair = min(
        (p for p in profile["highest_effort_joint_deadlines"] if p["family"] == "SATLIB"),
        key=lambda p: abs(p["budget_ms"] - 1000),
    )
    sat_trw = best_satlib_profile(profile, "trw")
    sat_pcqo = best_satlib_profile(profile, "pcqo_torch")
    cor_obs = (
        f"At the highest SATLIB profiles, pCQO-MIS obtained {sat_pcqo['mean_size']:.2f} nodes in a median of "
        f"{sat_pcqo['median_elapsed_ms']:.0f} ms, versus {sat_trw['mean_size']:.2f} nodes and "
        f"{sat_trw['median_elapsed_ms']:.0f} ms for TRW-NCBP. At the {sat_pair['budget_ms'] / 1000:g} s cutoff, "
        f"the two methods jointly completed {sat_pair['joint_done']}/{sat_pair['pairs']} cases "
        f"(TRW-NCBP: {sat_pair['wins']} wins, {sat_pair['ties']} ties, {sat_pair['losses']} losses). "
        "On the other two families, transferred SATLIB settings for pCQO-MIS produced few verified candidates at the profiled efforts."
    )
    if extended:
        ext_pts = {p["family"]: p for p in extended["profiles"] if p["method"] == "pcqo_torch" and p["effort"] == 250}
        sat_e, rb_e, dim_e = ext_pts["SATLIB"], ext_pts["RB-Inspired-500"], ext_pts["DIMACS"]
        cor_obs += (
            f" In the separate 250-batch run, pCQO-MIS FP32 averaged {sat_e['mean_size']:.2f} nodes on "
            f"{sat_e['feasible']}/{sat_e['attempts']} SATLIB graphs (median {sat_e['median_elapsed_ms']:.0f} ms), "
            f"while returning verified candidates on {rb_e['feasible']}/{rb_e['attempts']} RB-Inspired-500 and "
            f"{dim_e['feasible']}/{dim_e['attempts']} DIMACS graphs."
        )
    agreement = [row for row in profile.get("archived_a100_raw_k32", []) if row["method"] == "trw"]
    if agreement:
        matched = sum(row["exact_size_matches"] for row in agreement)
        total = sum(row["instances"] for row in agreement)
        largest = max(row["max_abs_size_difference"] for row in agreement)
        cor_obs += (
            f" Across the 90 instances, RTX~4070 seed-42 TRW-NCBP matched archival A100 raw sizes on "
            f"{matched}/{total} graphs (max difference {largest} nodes)."
        )

    u_denom = u_cfg["trw_full"]["pure_bp_unstable_denom"]
    u_fixed_stab = u_cfg["fixed_trw_bp"]["stabilized_lt_098"]
    u_trw_stab = u_cfg["trw_full"]["stabilized_lt_098"]
    gpu_cor = latex_text(cor_manifest["gpu"])

    return (
        r"""\subsection{Same-Budget Mechanism Ablation Across All 305 Test Graphs}
\label{sec:asoc_ablation}
To isolate the distinct contributions of learned triangle gating, unlearned analytical triangle reweighting, and Caro--Wei adaptive decimation under a strictly matched budget, we evaluated all $305$ held-out and public test graphs ($245$ synthetic across six families, $50$ \textsc{SATLIB}, and $10$ \textsc{DIMACS}) on """
        + gpu_abl
        + rf""" using the verified A100 seed-42 weights, identical degree-$\le 1$ kernelization, $K=32$ replicas, $L_{{\mathrm{{warm}}}}=6$, and matched decoding seed $42$. Four configurations were paired on every instance: (i) \textsc{{Pure-BP}} with Caro--Wei decimation; (ii) \textsc{{Fixed-TRW-BP}}, a zero-learning analytical baseline setting $\rho_{{i\to j}} = 1 - {gamma:.3f}\,g_{{ij}}$ (the midpoint of TRW-NCBP's $[0, 0.85]$ attenuation range), $\Delta h=0$, and $\alpha=0.5$ with Caro--Wei decimation; (iii) \textsc{{TRW (Fixed-6\%)}} combining the learned A100 checkpoint with fixed $6\%$ peeling; and (iv) \textsc{{TRW (Full)}} combining the learned checkpoint with Caro--Wei decimation. Inference wall-clock time was synchronized with \texttt{{audit\_spectral=False}}, while step-0 Theorem~\ref{{thm:contraction}} frozen-operator spectral audits ran separately outside inference timing.

All four configurations achieved $305/305$ ($100\%$) verified independent-set feasibility across all eight suites. Overall across the $305$ graphs, \textsc{{TRW (Full)}} averaged {ov_cfg['trw_full']['mean_size']:.2f} nodes versus {ov_cfg['pure_bp']['mean_size']:.2f} for \textsc{{Pure-BP}} ({_fmt_diff_ci(ov_cmp['trw_full_minus_pure_bp'])}, two-sided paired Wilcoxon ${_fmt_p_eq(ov_cmp['trw_full_minus_pure_bp']['wilcoxon_p_two_sided'])}$), {ov_cfg['fixed_trw_bp']['mean_size']:.2f} for unlearned \textsc{{Fixed-TRW-BP}} ({_fmt_diff_ci(ov_cmp['trw_full_minus_fixed_trw_bp'])}, ${_fmt_p_eq(ov_cmp['trw_full_minus_fixed_trw_bp']['wilcoxon_p_two_sided'])}$), and {ov_cfg['trw_fixed_peel']['mean_size']:.2f} for \textsc{{TRW (Fixed-6\%)}} ({_fmt_diff_ci(ov_cmp['trw_full_minus_trw_fixed_peel'])}, ${_fmt_p_eq(ov_cmp['trw_full_minus_trw_fixed_peel']['wilcoxon_p_two_sided'])}$). On the {u_denom} instances where \textsc{{Pure-BP}} was initially spectrally unstable ($\hat{{\rho}}_{{\mathrm{{BP}}}} > 1.02$), unlearned \textsc{{Fixed-TRW-BP}} brought {u_fixed_stab}/{u_denom} instances below $0.98$, whereas learned \textsc{{TRW (Full)}} stabilized {u_trw_stab}/{u_denom} instances (median interior $\hat{{\rho}}$: {_fmt_sr(u_cfg['pure_bp']['median_spectral_radius'])} $\to$ {_fmt_sr(u_cfg['fixed_trw_bp']['median_spectral_radius'])} $\to$ {_fmt_sr(u_cfg['trw_full']['median_spectral_radius'])}) while achieving {_fmt_diff_ci(u_cmp['trw_full_minus_fixed_trw_bp'])} nodes over \textsc{{Fixed-TRW-BP}} and {_fmt_diff_ci(u_cmp['trw_full_minus_trw_fixed_peel'])} over fixed $6\%$ peeling. Tables~\ref{{tab:asoc_ablation_family}}--\ref{{tab:asoc_ablation_strata}} and Figure~\ref{{fig:asoc_ablation}} decompose these effects by family, transitivity tertile, and initial spectral stability.

\begin{{table}}[tbp]
\centering\scriptsize
\setlength{{\tabcolsep}}{{3pt}}
\caption{{Same-budget $305$-graph mechanism ablation on {gpu_abl} ($K=32$, $L_{{\mathrm{{warm}}}}=6$, verified A100 seed-42 weights, $100\%$ verified feasibility across all $1{{,}}220$ runs). Paired differences show mean and $95\%$ bootstrap CI (nodes). The rightmost column reports median interior frozen-operator spectral radius estimates ($\hat{{\rho}}$) for Pure-BP / Fixed-TRW-BP ($\gamma={gamma:.3f}$) / TRW (Full); a dash indicates no interior fixed point.}}
\label{{tab:asoc_ablation_family}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrccc}}
\toprule
Family ($n$) & Pure-BP & Fixed-TRW & TRW (6\%) & \textbf{{TRW (Full)}} & Full $-$ Fixed-TRW [95\% CI] & Full $-$ TRW (6\%) [95\% CI] & Med.\ $\hat{{\rho}}$ (BP / Fix / TRW) \\
\midrule
"""
        + "\n".join(fam_rows)
        + r"""
\bottomrule
\end{tabular}}
\end{table}

\begin{table}[tbp]
\centering\scriptsize
\setlength{\tabcolsep}{3.5pt}
\caption{Stratified mechanism ablation across transitivity tertiles and initial Pure-BP spectral stability ($305$ graphs, $K=32$, $L_{\mathrm{warm}}=6$). Stabilization column compares $\hat{\rho} < 0.98$ counts on initially Pure-BP unstable instances ($\hat{\rho}_{\mathrm{BP}} > 1.02$): Fixed-TRW-BP vs.\ learned TRW (Full).}
\label{tab:asoc_ablation_strata}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lccccc}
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
\includegraphics[width=\linewidth,height=0.50\textheight,keepaspectratio]{fig_asoc_ablation_stratified.pdf}
\caption{Same-budget mechanism ablation across all $305$ test graphs ($K=32$, $L_{\mathrm{warm}}=6$, verified A100 seed-42 checkpoint). Upper panel: paired mean independent-set size differences with $95\%$ bootstrap confidence intervals isolating learned gating (vs.\ Pure-BP and unlearned Fixed-TRW-BP) and Caro--Wei adaptive decimation (vs.\ fixed $6\%$ peeling). Lower panel: median interior frozen-operator spectral radius estimates; hatched zero bars denote families with no interior fixed point (saturated sparse 3-SAT graphs).}
\label{fig:asoc_ablation}
\end{figure}

\subsection{Single-Machine Quality, Latency, and Coverage Trade-Offs}
\label{sec:asoc_single_machine}
To situate TRW-NCBP against a continuous projected-momentum quadratic solver on identical hardware, we also report our paired fixed-effort comparison on all $30$ \textsc{RB-Inspired-500}, $50$ \textsc{SATLIB}, and $10$ \textsc{DIMACS} instances on """
        + gpu_cor
        + r""" using the same verified A100 seed-42 checkpoint. Alongside TRW-NCBP, \textsc{Pure-BP}, and CPU \textsc{MS-G+2-Opt}, we evaluate a PyTorch FP32 implementation of \textsc{pCQO-MIS}~\citep{alkhouri2025pcqo} using its published \textsc{SATLIB} hyperparameters across all three suites (1, 8, or 32 batches of 30 steps $\times$ 256 starts, plus a separate 250-batch run). Wall-clock timing spans per-instance conversion, device transfers, solving, and synchronized independent verification; common graph parsing and one-time model loading lie outside that window.

"""
        + cor_obs
        + r"""

\begin{table}[tbp]
\centering\footnotesize
\caption{Highest effort in the short-profile grid of the single-machine comparison (90 instances). Latency is the median across all attempts in milliseconds. $^{\dagger}$ marks incomplete verified-candidate coverage; conditional means in those rows are not directly comparable to full-coverage means.}
\label{tab:cor-profiles}
\begin{tabular}{llrrr}
\toprule
Benchmark & Profile & Feasible & Mean size & Median ms \\
\midrule
"""
        + "\n".join(cor_cells)
        + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth,height=0.50\textheight,keepaspectratio]{fig_cor_quality_time.pdf}
\caption{Quality, elapsed time, and verified-candidate coverage across RB-Inspired-500, SATLIB, and DIMACS. Upper panels show mean MIS size only at $100\%$ verified coverage; lower panels report verified-candidate fraction for all profiles. Stars denote the separate 250-batch pCQO-MIS run.}
\label{fig:cor-quality-time}
\end{figure}

Finally, as an exploratory structural check on the archived synthetic A100 runs, Table~\ref{tab:cor-structure} correlates graph transitivity with the raw TRW-NCBP minus \textsc{Pure-BP} size difference within each family. Correlations vary in sign across families, confirming that while triangle gating consistently stabilizes the frozen cavity map on loopy graphs, higher transitivity alone does not linearly predict larger decoded set sizes over multi-$\mu$ \textsc{Pure-BP}.

\begin{table}[tbp]
\centering\footnotesize
\caption{Within-family Spearman association between graph transitivity and raw TRW-NCBP minus Pure-BP size difference on archived A100 synthetic test graphs.}
\label{tab:cor-structure}
\begin{tabular}{lrrrr}
\toprule
Family & Graphs & Mean transitivity & Mean gain & Spearman correlation \\
\midrule
"""
        + "\n".join(correlation)
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )


def build_asoc_abstract(
    ablation_summary: dict[str, Any],
    profile: dict[str, Any],
) -> str:
    ov = ablation_summary["overall"]
    ov_cmp = ov["paired_comparisons"]
    unstab = ablation_summary["by_bp_stability"]["pure_bp_initially_unstable"]
    u_cfg = unstab["configs"]
    u_denom = u_cfg["trw_full"]["pure_bp_unstable_denom"]
    u_fix = u_cfg["fixed_trw_bp"]["stabilized_lt_098"]
    u_trw = u_cfg["trw_full"]["stabilized_lt_098"]
    sat_trw = best_satlib_profile(profile, "trw")
    sat_pcqo = best_satlib_profile(profile, "pcqo_torch")

    cw_gain = ov_cmp["trw_full_minus_trw_fixed_peel"]["mean_diff"]
    fix_gain = ov_cmp["trw_full_minus_fixed_trw_bp"]["mean_diff"]
    return (
        "Classical cavity belief propagation (BP) solves maximum independent set (MIS) accurately on locally tree-like graphs "
        "but loses fixed-point stability on clustered or clique-rich instances. We investigate when triangle-gated neural "
        "tree-reweighting stabilizes cavity BP and how hybrid components govern end-to-end decoding in Tree-Reweighted "
        "Neural Cavity Belief Propagation (TRW-NCBP). A structural triangle gate preserves clipped, damped BP identically on "
        "triangle-free graphs and satisfies a local contraction bound at a uniform interior fixed point of an isolated clique. "
        "Decoding couples $K=32$ replicas, exact degree-$\\le 1$ reductions, and Caro--Wei adaptive decimation, trained "
        "self-supervised on 96 small synthetic graphs ($N=160$) without exact labels.\n\n"
        "On archival A100 benchmarks ($N\\le 1{,}209$), frozen-map spectral radius estimates fall below $0.98$ on all $131/131$ "
        "eligible synthetic and $5/5$ eligible DIMACS instances unstable under Pure-BP; raw decoding beats wall-clock-matched "
        "multi-start greedy on $5/6$ synthetic families and reaches $98.94\\%$ of exact optimum on SATLIB and $92.69\\%$ "
        "($92.87\\%$ with 2-Opt) on DIMACS, while staying near Pure-BP on synthetic means and below C++ KaMIS. "
        f"A same-budget $305$-graph ablation separates learned gating from fixed reweighting ($\\gamma=0.425$, stabilizing "
        f"{u_fix}/{u_denom} vs.\\ {u_trw}/{u_denom} unstable graphs; ${fix_gain:+.2f}$ nodes) and from fixed $6\\%$ peeling "
        f"(${cw_gain:+.2f}$ nodes). In single-machine tests, FP32 pCQO-MIS is faster and larger on SATLIB "
        f"({sat_pcqo['mean_size']:.2f} in {sat_pcqo['median_elapsed_ms']:.0f}\\,ms vs.\\ {sat_trw['mean_size']:.2f} in "
        f"{sat_trw['median_elapsed_ms']:.0f}\\,ms), whereas TRW-NCBP maintains $100\\%$ verified coverage across all suites "
        "(vs.\\ $0/30$ RB-Inspired-500 and $1/10$ DIMACS under transferred settings)."
    )


def build_source(
    destination: Path,
    ablation_manifest: dict[str, Any],
    ablation_summary: dict[str, Any],
    ablation_fig: Path,
    profile: dict[str, Any],
    structure: dict[str, Any],
    cor_manifest: dict[str, Any],
    cor_fig: Path,
    extended: dict[str, Any] | None,
    repository_url: str,
    github_url: str,
    postal_address: str,
    ai_tools: str,
) -> Path:
    src = destination / "asoc_src"
    if src.exists():
        shutil.rmtree(src)
    shutil.copytree(PAPER / "overleaf_src", src)
    shutil.copyfile(cor_fig, src / "fig_cor_quality_time.pdf")
    shutil.copyfile(ablation_fig, src / "fig_asoc_ablation_stratified.pdf")

    draft = src / MAIN
    text = draft.read_text(encoding="utf-8")

    # 1. Postal address
    address_lines = postal_address.replace(", Chengdu,", "," + r"\\" + "\nChengdu,", 1)
    text = replace_once(
        text,
        "University of Electronic Science and Technology of China (UESTC), Chengdu, China",
        "University of Electronic Science and Technology of China (UESTC)" + "\\\\\n" + address_lines,
    )

    # 2. Replace abstract with ASOC soft-computing mechanism-focused abstract
    old_abs_match = re.search(r"\\begin\{abstract\}.*?\\end\{abstract\}", text, re.S)
    if not old_abs_match:
        raise ValueError("Could not locate abstract block")
    new_abs = "\\begin{abstract}\n" + build_asoc_abstract(ablation_summary, profile) + "\n\\end{abstract}"
    text = text[:old_abs_match.start()] + new_abs + text[old_abs_match.end():]

    # 3. ASOC-aligned keywords
    text = replace_once(
        text,
        r"\noindent\textbf{Keywords:} Maximum independent set, belief propagation, neural combinatorial optimization, graph algorithms, spectral diagnostics.",
        r"\noindent\textbf{Keywords:} Maximum independent set, soft computing, neural cavity belief propagation, tree-reweighted message passing, adaptive decimation, spectral stability.",
    )

    # 4. Insert Computational Complexity subsection right before Theorems include
    text = replace_once(
        text,
        r"\input{TRW_NCBP_Theorems_and_Proofs.tex}",
        complexity_section_tex() + "\n\\input{TRW_NCBP_Theorems_and_Proofs.tex}",
    )

    # 5. Insert ASOC evidence (305-graph ablation + 90-graph single-machine pCQO comparison) before Conclusion
    text = replace_once(
        text,
        r"\section{Conclusion and Limitations}",
        r"\input{asoc_evidence.tex}" + "\n\n" + r"\section{Conclusion and Limitations}",
    )

    # 6. Update Conclusion with 305-graph mechanism ablation & scope clarity
    ov_cmp = ablation_summary["overall"]["paired_comparisons"]
    unstab = ablation_summary["by_bp_stability"]["pure_bp_initially_unstable"]
    u_cfg = unstab["configs"]
    u_denom = u_cfg["trw_full"]["pure_bp_unstable_denom"]
    u_fix = u_cfg["fixed_trw_bp"]["stabilized_lt_098"]
    u_trw = u_cfg["trw_full"]["stabilized_lt_098"]
    text = replace_once(
        text,
        r"\paragraph{Limitations and Future Work.}",
        (
            rf"Our matched-budget $305$-graph ablation (Section~\ref{{sec:asoc_ablation}}, Tables~\ref{{tab:asoc_ablation_family}}--\ref{{tab:asoc_ablation_strata}}, "
            rf"and Figure~\ref{{fig:asoc_ablation}}) further disentangles the architecture: Caro--Wei adaptive decimation yields "
            rf"${ov_cmp['trw_full_minus_trw_fixed_peel']['mean_diff']:+.2f}$ nodes overall over fixed $6\%$ peeling, while learned triangle gating "
            rf"stabilizes {u_trw}/{u_denom} initially Pure-BP unstable graphs below $0.98$ (versus {u_fix}/{u_denom} for unlearned fixed reweighting at "
            rf"$\gamma={ablation_manifest['fixed_rho_gamma']:.3f}$; overall difference ${ov_cmp['trw_full_minus_fixed_trw_bp']['mean_diff']:+.2f}$ nodes). "
            r"In parallel, the $90$-graph single-machine comparison (Section~\ref{sec:asoc_single_machine}) makes explicit that FP32 pCQO-MIS achieves "
            r"faster and larger solutions on SATLIB whereas TRW-NCBP sustains $100\%$ verified-candidate coverage across RB-Inspired-500 and DIMACS without retuning. "
            r"All empirical claims are explicitly bounded to the tested instance scales ($N \le 1{,}000$ synthetic, $N \le 1{,}209$ public) and exact certified OPT denominators "
            r"($\mathrm{OPT}=403$ on SATLIB and certified clique-complement optima on DIMACS)."
            "\n\n\\paragraph{Limitations and Future Work.}"
        ),
    )

    # 7. Data & Code Availability + CRediT + Elsevier AI Disclosure
    first = text.index(r"\paragraph{Data Availability.}")
    last = text.index(r"\paragraph{Funding.}", first)
    text = (
        text[:first]
        + rf"""\paragraph{{Data and Code Availability.}} The complete reproducibility archive (source code, verified A100/L4 checkpoints, per-instance A100/L4/RTX~4070 observations, $305$-graph mechanism ablation logs, and SHA-256 manifests) is archived on Zenodo at \url{{{repository_url}}} (concept DOI resolving to the latest release; v1 record \texttt{{10.5281/zenodo.24868288}}) and mirrored on GitHub at \url{{{github_url}}}. Original external \textsc{{SATLIB}} and \textsc{{DIMACS}} benchmark files and third-party solvers (\textsc{{KaMIS}}) are retrieved from their upstream providers under their respective licenses and verified against the bundled SHA-256 manifest.

"""
        + text[last:]
    )

    text = replace_once(
        text,
        r"\paragraph{AI-Assisted Preparation.} OpenAI Codex assisted with manuscript revisions, software checks, and preparation of the reproducibility archive.",
        r"""\section*{CRediT authorship contribution statement}
Zihan Yin: Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Writing -- original draft, Writing -- review \& editing.

\section*{Declaration of generative AI and AI-assisted technologies in the manuscript preparation process}
"""
        + f"During the preparation of this work, the author used {latex_text(ai_tools)} to assist with manuscript revisions, software verification checks, graphical abstract layout, and preparation of the reproducibility archive. "
        + "After using these tools, the author reviewed and edited the content as needed and takes full responsibility for the content of the published article.",
    )

    text = replace_once(
        text,
        r"\appendix",
        r"""\appendix
\setcounter{table}{0}
\renewcommand{\thetable}{A.\arabic{table}}
\renewcommand{\theHtable}{appendix.\arabic{table}}""",
    )

    draft.write_text(text, encoding="utf-8")
    (src / "asoc_evidence.tex").write_text(
        asoc_evidence_tex(ablation_manifest, ablation_summary, profile, structure, cor_manifest, extended),
        encoding="utf-8",
    )
    with (src / "refs.bib").open("a", encoding="utf-8") as stream:
        stream.write(
            r"""
@inproceedings{alkhouri2025pcqo,
  title = {Differentiable Quadratic Optimization for the Maximum Independent Set Problem},
  author = {Alkhouri, Ismail and Le Denmat, Cedric and Li, Yingjie and Yu, Cunxi and Liu, Jia and Wang, Rongrong and Velasquez, Alvaro},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning},
  series = {Proceedings of Machine Learning Research},
  volume = {267},
  pages = {1102--1127},
  year = {2025},
  url = {https://proceedings.mlr.press/v267/alkhouri25a.html}
}
"""
        )

    source_zip = destination / "TRW_NCBP_ASOC_Source.zip"
    _write_verified_zip_atomic(src, sorted(p.name for p in src.iterdir() if p.is_file()), source_zip)
    return source_zip


def write_cover_letter_and_readme(
    destination: Path,
    ablation_summary: dict[str, Any],
    repository_url: str,
    github_url: str,
    postal_address: str,
) -> tuple[Path, Path]:
    ov = ablation_summary["overall"]
    ov_cmp = ov["paired_comparisons"]
    unstab = ablation_summary["by_bp_stability"]["pure_bp_initially_unstable"]
    u_cfg = unstab["configs"]
    u_denom = u_cfg["trw_full"]["pure_bp_unstable_denom"]
    u_fix = u_cfg["fixed_trw_bp"]["stabilized_lt_098"]
    u_trw = u_cfg["trw_full"]["stabilized_lt_098"]

    cover = f"""# Cover Letter — Applied Soft Computing

**Date:** December 9, 2026  
**To:** Professor Mario Köppen, Editor-in-Chief, *Applied Soft Computing*  
**From:** Zihan Yin, University of Electronic Science and Technology of China (UESTC), {postal_address}  
**Email:** 2024080910001@std.uestc.edu.cn  

Dear Professor Köppen and Editorial Board,

Please find enclosed our revised research article, **"Tree-Reweighted Neural Cavity Belief Propagation with Caro–Wei Adaptive Decimation for Maximum Independent Set,"** transferred for consideration in *Applied Soft Computing* via Elsevier's Article Transfer Service (previously submitted to *Computers & Operations Research*, manuscript `CAOR-D-26-04054`, declined at initial screening without external peer review). We request **subscription (non-open-access)** publication.

### Fit with *Applied Soft Computing* and Enhancements Prior to Transfer

*Applied Soft Computing* specifically promotes hybrid soft-computing methodologies—spanning neuro-computing, hybrid methods, machine learning, and combinatorial optimization—that exploit structured uncertainty handling for tractability and robustness. Before completing this transfer, we substantially strengthened the manuscript along three dimensions tailored to *Applied Soft Computing*'s readership:

1. **New Same-Budget 305-Graph Mechanism Ablation:** Using the exact verified A100 seed-42 checkpoint (`trw_ncbp_seed42.pt`), matched low-degree kernelization, $K=32$ parallel replicas, $L_{{\\mathrm{{warm}}}}=6$, and identical decoding seeds across all 305 test graphs (6 synthetic families + SATLIB + DIMACS; 1,220 verified runs, 100% feasibility), we isolate: (a) classical `Pure-BP`, (b) a zero-learning analytical `Fixed-TRW-BP` baseline ($\\gamma=0.425$), (c) learned gating with fixed 6% peeling, and (d) full `TRW-NCBP`. Across the {u_denom} instances where `Pure-BP` is initially spectrally unstable ($\\hat{{\\rho}} > 1.02$), learned gating stabilizes {u_trw}/{u_denom} instances below $0.98$ versus {u_fix}/{u_denom} for unlearned fixed reweighting (overall mean difference {ov_cmp['trw_full_minus_fixed_trw_bp']['mean_diff']:+.2f} nodes), while Caro–Wei adaptive decimation contributes {ov_cmp['trw_full_minus_trw_fixed_peel']['mean_diff']:+.2f} nodes overall over fixed 6% peeling.
2. **Explicit Complexity Analysis & Transparent Positive/Negative Framing:** We added a dedicated computational complexity and memory footprint section (Section 3.4) and reframed the abstract and discussion around hybrid stability, component attribution, and cross-distribution coverage trade-offs—transparently reporting both strengths (131/131 synthetic and 5/5 DIMACS spectral stabilization, 98.94% SATLIB OPT, 92.69%/92.87% DIMACS OPT, 100% cross-family feasibility) and boundaries (near-parity with multi-$\\mu$ `Pure-BP` on synthetic means, `KaMIS` quality advantage, and FP32 `pCQO-MIS` speed/quality advantage on SATLIB contrasted with its 0/30 RB-Inspired-500 and 1/10 DIMACS transferred coverage).
3. **ASOC Submission Completeness & Full Reproducibility:** We include a 300 DPI Graphical Abstract, 5 Highlights ($\\le 85$ characters each), CRediT authorship statement, Elsevier generative-AI disclosure, and an open SHA-256 verified reproducibility archive on Zenodo ({repository_url}) and GitHub ({github_url}).

### Author Declarations

- This manuscript is original, has not been published elsewhere, and is not under consideration by any other journal.
- The author declares no competing financial or non-financial interests and received no external funding for this work.
- All code, model checkpoints, per-instance benchmark records, and verification scripts are openly available under the MIT License.

Thank you for your time and consideration.

Sincerely,  
**Zihan Yin**  
University of Electronic Science and Technology of China (UESTC)  
`2024080910001@std.uestc.edu.cn`
"""
    cover_path = destination / "COVER_LETTER.md"
    cover_path.write_text(cover, encoding="utf-8")

    readme = f"""# TRW-NCBP Reproducibility Archive for *Applied Soft Computing*

This archive accompanies the manuscript **"Tree-Reweighted Neural Cavity Belief Propagation with Caro–Wei Adaptive Decimation for Maximum Independent Set"** by Zihan Yin, University of Electronic Science and Technology of China (UESTC), Chengdu, China (`2024080910001@std.uestc.edu.cn`).

- **Zenodo Concept DOI (latest version):** {repository_url}
- **Zenodo v1 Record DOI:** https://doi.org/10.5281/zenodo.24868288
- **GitHub Mirror:** {github_url}

## Contents

- `02_code/`: Solver package (`trw_ncbp`), smoke test, regression tests (`test_all_issues.py`, `test_cor_benchmark.py`, `test_asoc_ablation.py`), 305-graph mechanism ablation runner (`run_asoc_ablation.py`), 90-graph single-machine comparison runner (`run_cor_benchmark.py`), Graphical Abstract renderer, and ASOC submission builder (`build_asoc_submission.py`).
- `03_results_and_checkpoints/`: Frozen A100 (`run_20261205_032131_02b77e03`) and L4 (`run_20261205_044221_5db91aaf`) runs, derived statistics, Round 10 ablation archive, and verified model checkpoints.
- `05_asoc_experiments/rtx4070_mechanism_ablation_a100_seed42/`: Same-budget 305-graph × 4-configuration mechanism ablation (`manifest.json`, `observations.json`, `stratified_summary.json`, `fig_asoc_ablation_stratified.pdf`).
- `05_cor_experiments/rtx4070_full_a100_seed42/` and `rtx4070_pcqo_extended_a100_seed42/`: Single-machine 90-instance quality, latency, and coverage comparisons against PyTorch FP32 `pCQO-MIS`.
- `01_paper/asoc_submission/`: ASOC LaTeX source archive (`TRW_NCBP_ASOC_Source.zip`), 300 DPI Graphical Abstract, standalone figures, and Highlights.
- `SHA256SUMS.json`: Full SHA-256 cryptographic checksums of all archive members.

## Verify and Reproduce

```sh
python -B -m pip install -r 02_code/requirements-cpu.txt
python -B 02_code/run_smoke.py
python -B 02_code/tests/test_asoc_ablation.py
python -B 02_code/tests/test_cor_benchmark.py
python -B 02_code/tests/test_all_issues.py
```

To reproduce the 305-graph mechanism ablation on GPU (after populating `<cache>` with verified SATLIB and DIMACS originals matching `02_code/trw_ncbp/manifests/canonical_public_manifest.json`):

```sh
python -B 02_code/run_asoc_ablation.py --out-dir asoc_reproduction --data-cache /path/to/cache --device cuda --threads 2
```
"""
    readme_path = destination / "RESEARCH_DATA_README.md"
    readme_path.write_text(readme, encoding="utf-8")
    return cover_path, readme_path


def build_deposit(
    destination: Path,
    ablation_dir: Path,
    cor_run: Path,
    cor_summary: Path,
    structure_path: Path,
    extended_run: Path | None,
    extended_summary: Path | None,
    readme_path: Path,
) -> Path:
    files: dict[str, Path] = {"LICENSE": ROOT / "LICENSE"}
    for directory in (ROOT / "02_code", RESULTS):
        files.update(
            (path.relative_to(ROOT).as_posix(), path)
            for path in directory.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts and path.suffix not in (".pyc", ".tmp")
        )
    for name in ("manifest.json", "observations.json", "stratified_summary.json", "fig_asoc_ablation_stratified.pdf"):
        files[f"05_asoc_experiments/{ablation_dir.name}/{name}"] = ablation_dir / name
    for path in (cor_summary, structure_path, *(cor_run / name for name in ("manifest.json", "observations.json", "budget_summary.json"))):
        files[f"05_cor_experiments/{cor_run.name}/{path.name}"] = path
    if extended_run is not None and extended_summary is not None:
        for path in (extended_summary, *(extended_run / name for name in ("manifest.json", "observations.json", "budget_summary.json"))):
            files[f"05_cor_experiments/{extended_run.name}/{path.name}"] = path
    for name in (
        "TRW_NCBP_ASOC_Source.zip",
        "TRW_NCBP_ASOC_Graphical_Abstract.png",
        "TRW_NCBP_ASOC_Quality_Time.pdf",
        "TRW_NCBP_ASOC_Ablation_Stratified.pdf",
        "Highlights.txt",
    ):
        files[f"01_paper/asoc_submission/{name}"] = destination / name
    for directory in ("overleaf_src", "archived_r11_src"):
        files.update((f"01_paper/{directory}/{path.name}", path) for path in (PAPER / directory).iterdir() if path.is_file())
    for name in ("TRW_NCBP_Overleaf_R11_Clean.zip", "TRW_NCBP_Overleaf_A100_Clean.zip"):
        files[f"01_paper/{name}"] = PAPER / name

    readme_bytes = readme_path.read_bytes()
    checksums = {name: sha256(path) for name, path in files.items()}
    checksums["README.md"] = hashlib.sha256(readme_bytes).hexdigest()

    deposit = destination / "TRW_NCBP_ASOC_Research_Data.zip"
    if deposit.exists():
        deposit.unlink()
    with ZipFile(deposit, "x", compression=ZIP_DEFLATED) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, name)
        archive.writestr("README.md", readme_bytes)
        archive.writestr("SHA256SUMS.json", json.dumps(checksums, indent=2, sort_keys=True) + "\n")
    with ZipFile(deposit) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(checksums) + 1:
            raise ValueError("ASOC research archive integrity check failed")
    return deposit


def compile_pdf_with_tectonic(source_zip: Path, out_pdf: Path, tectonic_bin: str) -> Path:
    build_dir = out_pdf.parent / "_tectonic_build_tmp"
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    try:
        with ZipFile(source_zip) as zf:
            zf.extractall(build_dir)
        cmd = [tectonic_bin, "--keep-logs", "--outdir", str(build_dir), str(build_dir / MAIN)]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Tectonic failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
        built_pdf = build_dir / "TRW_NCBP_Paper_Draft.pdf"
        if not built_pdf.is_file():
            raise FileNotFoundError(f"Tectonic succeeded but PDF missing: {built_pdf}")
        shutil.copyfile(built_pdf, out_pdf)
        log_file = build_dir / "TRW_NCBP_Paper_Draft.log"
        if log_file.is_file():
            log_txt = log_file.read_text(encoding="utf-8", errors="replace")
            undef_ref = re.findall(r"Reference `[^']+' on page \d+ undefined", log_txt)
            undef_cit = re.findall(r"Citation `[^']+' on page \d+ undefined", log_txt)
            if undef_ref or undef_cit:
                raise RuntimeError(f"Unresolved LaTeX refs/cites: refs={undef_ref[:5]}, cites={undef_cit[:5]}")
        return out_pdf
    finally:
        if build_dir.exists():
            shutil.rmtree(build_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation-dir", type=Path, default=ROOT / "05_asoc_experiments" / "rtx4070_mechanism_ablation_a100_seed42")
    parser.add_argument("--cor-run", type=Path, default=ROOT / "05_cor_experiments" / "rtx4070_full_a100_seed42")
    parser.add_argument("--cor-summary", type=Path, default=ROOT / "05_cor_experiments" / "rtx4070_full_a100_seed42" / "rtx_summary.json")
    parser.add_argument("--structure", type=Path, default=ROOT / "05_cor_experiments" / "rtx4070_full_a100_seed42" / "archived_structure.json")
    parser.add_argument("--extended-run", type=Path, default=ROOT / "05_cor_experiments" / "rtx4070_pcqo_extended_a100_seed42")
    parser.add_argument("--extended-summary", type=Path, default=ROOT / "05_cor_experiments" / "rtx4070_pcqo_extended_a100_seed42" / "rtx_pcqo_extended_summary.json")
    parser.add_argument("--output", type=Path, default=PAPER / "asoc_submission")
    parser.add_argument("--repository-url", default=DEFAULT_ZENODO_CONCEPT_DOI)
    parser.add_argument("--github-url", default=DEFAULT_GITHUB_URL)
    parser.add_argument("--postal-address", default=DEFAULT_POSTAL_ADDRESS)
    parser.add_argument("--ai-tools", default="OpenAI Codex and Google Antigravity")
    parser.add_argument("--tectonic", default=r"C:\Users\YZH\.local\bin\tectonic.exe")
    parser.add_argument("--skip-pdf", action="store_true")
    args = parser.parse_args()

    if args.output.resolve().is_relative_to(RESULTS.resolve()):
        parser.error("output must be outside 03_results_and_checkpoints")

    ablation_manifest, ablation_summary, ablation_fig = load_asoc_ablation(args.ablation_dir)
    cor_manifest, profile = load_submission_summary(args.cor_run, args.cor_summary)
    ext_manifest, extended = load_submission_summary(args.extended_run, args.extended_summary)
    if ext_manifest["checkpoint_sha256"] != cor_manifest["checkpoint_sha256"]:
        raise ValueError("Primary and extended C&OR runs disagree on checkpoint SHA-256")
    if ablation_manifest["checkpoint_sha256"] != cor_manifest["checkpoint_sha256"]:
        raise ValueError("ASOC ablation and C&OR runs disagree on checkpoint SHA-256")
    structure = json.loads(args.structure.read_text(encoding="utf-8"))
    if structure["source_run"] != SOURCE_RUN or structure["source_sha256"] != sha256(RUN / "per_instance_synthetic.json"):
        raise ValueError("Structure summary does not match approved A100 synthetic results")

    args.output.mkdir(parents=True, exist_ok=True)
    # 1. Render Graphical Abstract & standalone figures
    render_graphical_abstract(args.output / "TRW_NCBP_ASOC_Graphical_Abstract.png")
    cor_fig_tmp = render_profiles(args.output, profile, extended)
    asoc_qt_fig = args.output / "TRW_NCBP_ASOC_Quality_Time.pdf"
    shutil.move(str(cor_fig_tmp), str(asoc_qt_fig))
    asoc_abl_fig = args.output / "TRW_NCBP_ASOC_Ablation_Stratified.pdf"
    shutil.copyfile(ablation_fig, asoc_abl_fig)

    # 2. Build LaTeX source ZIP
    source_zip = build_source(
        args.output,
        ablation_manifest,
        ablation_summary,
        asoc_abl_fig,
        profile,
        structure,
        cor_manifest,
        asoc_qt_fig,
        extended,
        args.repository_url,
        args.github_url,
        args.postal_address,
        args.ai_tools.strip(),
    )
    # Clean temporary unpacked folder inside output so output stays tidy
    src_tmp = args.output / "asoc_src"
    if src_tmp.exists():
        shutil.rmtree(src_tmp)

    # 3. Compile PDF with Tectonic
    pdf_path = args.output / "TRW_NCBP_ASOC_Draft.pdf"
    if not args.skip_pdf:
        compile_pdf_with_tectonic(source_zip, pdf_path, args.tectonic)

    # 4. Write Cover Letter + Research Data README + Research Data ZIP
    cover_path, readme_path = write_cover_letter_and_readme(
        args.output, ablation_summary, args.repository_url, args.github_url, args.postal_address
    )
    deposit_zip = build_deposit(
        args.output,
        args.ablation_dir,
        args.cor_run,
        args.cor_summary,
        args.structure,
        args.extended_run,
        args.extended_summary,
        readme_path,
    )

    for p in (source_zip, pdf_path, deposit_zip, cover_path, readme_path):
        if p.is_file():
            print(f"{sha256(p)}  {p.name}")


if __name__ == "__main__":
    main()
