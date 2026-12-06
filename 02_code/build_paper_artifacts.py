"""
Single unified build entry point for all paper table fragments, publication vector PDF figures,
and Overleaf submission ZIPs (ISSUE-015, ISSUE-017, ISSUE-024, ISSUE-029, ISSUE-038, ISSUE-039, ISSUE-043).

Supports three explicit, version-tagged data modes:
  1. `--data-version a100_overleaf` (default): builds the complete 11-file formal A100 Overleaf
     package strictly from verified `run_dir` + provenance-matched `derived_stats_dir` + frozen
     Round 10 ablation JSON, using `01_paper/overleaf_src/`.
  2. `--data-version v2_run`: builds an isolated v2 table/figure pack (`01_paper/v2_build/<run_id>/`
     by default) from a verified run + optional provenance-matched `derived_stats_dir`.
  3. `--data-version archived_r11`: rebuilds the historical L4 Round 11 11-file Overleaf package
     using its dedicated historical template source `01_paper/archived_r11_src/` into an isolated
     build directory (`01_paper/archived_r11_build/` by default) so the frozen historical ZIP and
     active A100 `overleaf_src/` are never overwritten.

All modes enforce output-path isolation BEFORE creating any directory, verify derived-stats
manifest & input SHA-256 provenance BEFORE writing, and verify recursive LaTeX dependency closure
before atomically committing any Overleaf ZIP.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from trw_ncbp.reporting import (
    load_verified_run,
    summarize_public_suite_records,
    verify_derived_stats_provenance,
)
from trw_ncbp.types import dump_strict_json


def load_strict_json(path: Path) -> Dict[str, Any]:
    def _reject(c: str):
        raise ValueError(f"Non-standard JSON constant {c!r} in {path}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_same_or_inside(candidate: Path, protected: Path) -> bool:
    """Case- and symlink-aware check whether `candidate` equals or lies inside `protected`."""
    cand_real = os.path.normcase(os.path.realpath(str(candidate)))
    prot_real = os.path.normcase(os.path.realpath(str(protected)))
    try:
        common = os.path.commonpath([cand_real, prot_real])
    except ValueError:
        return False
    return common == prot_real


def _assert_isolated_output_dir(
    out_dir: Path,
    protected_dirs: Sequence[Optional[Path]] = (),
) -> None:
    """
    ISSUE-043: Reject any output path targeting or residing inside a source run directory,
    derived-stats run directory, or the immutable published runs tree BEFORE creating any
    directory or writing any file.
    """
    runs_root = PROJECT_ROOT / "03_results_and_checkpoints" / "runs"
    check_list: List[Path] = []
    for p in protected_dirs:
        if p is not None:
            check_list.append(p)
    if runs_root.exists():
        check_list.append(runs_root)
    for prot in check_list:
        if _is_same_or_inside(out_dir, prot):
            raise ValueError(
                f"Refusing to write build outputs into or inside immutable run directory {prot}: {out_dir}"
            )


_LATEX_MATH_ONLY_RE = re.compile(
    r"\\(mathbf|mathrm|mathit|mathcal|mathbb|mathsf|mathtt|boldsymbol|bm|to|le|ge|pm|approx)\b"
)


def verify_latex_package_closure(
    src_dir: Path,
    main_tex: str = "TRW_NCBP_Paper_Draft.tex",
    packaged_files: Optional[Sequence[str]] = None,
    run_pdflatex: bool = True,
) -> Dict[str, Any]:
    """
    ISSUE-038: Recursively verify LaTeX dependency closure (`\\input`, `\\include`,
    `\\includegraphics`, `\\bibliography`), label/ref/cite completeness, math-mode cleanliness,
    and optional `pdflatex` compilation in a temporary directory BEFORE committing an Overleaf ZIP.
    """
    main_fp = src_dir / main_tex
    if not main_fp.exists():
        raise FileNotFoundError(f"Main LaTeX entry missing: {main_fp}")

    pkg_set: Optional[Set[str]] = set(packaged_files) if packaged_files is not None else None
    if pkg_set is not None and main_tex not in pkg_set:
        raise ValueError(f"Main LaTeX entry {main_tex!r} missing from packaged file list")

    visited_tex: Set[str] = set()
    required_files: Set[str] = {main_tex}
    labels: Set[str] = set()
    refs: Set[str] = set()
    cites: Set[str] = set()
    bib_files: Set[str] = set()

    def _strip_comments(text: str) -> str:
        return "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in text.splitlines())

    def _walk_tex(rel_name: str) -> None:
        if rel_name in visited_tex:
            return
        fp = src_dir / rel_name
        if not fp.exists():
            raise FileNotFoundError(f"Missing referenced TeX file {rel_name!r} in {src_dir}")
        visited_tex.add(rel_name)
        required_files.add(rel_name)

        raw = fp.read_text(encoding="utf-8")
        no_comments = _strip_comments(raw)

        # Math-mode lint on generated table fragments & TeX inputs
        if rel_name.startswith("tab_"):
            if len(re.findall(r"(?<!\\)\$", no_comments)) % 2 != 0:
                raise ValueError(f"Unbalanced '$' math delimiters in {rel_name}")
            text_only = re.sub(r"(?<!\\)\$.*?(?<!\\)\$", " ", no_comments, flags=re.S)
            bad_cmds = _LATEX_MATH_ONLY_RE.findall(text_only)
            if bad_cmds:
                raise ValueError(f"Math-only LaTeX commands outside math mode in {rel_name}: {bad_cmds}")

        for m in re.finditer(r"\\(?:input|include)\{([^}]+)\}", no_comments):
            target = m.group(1).strip()
            if not target.endswith(".tex"):
                target = target + ".tex"
            _walk_tex(target)

        for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", no_comments):
            fig = m.group(1).strip()
            if not (src_dir / fig).exists():
                found = None
                for ext in (".pdf", ".png", ".jpg", ".eps"):
                    if (src_dir / (fig + ext)).exists():
                        found = fig + ext
                        break
                if found is None:
                    raise FileNotFoundError(f"Missing referenced figure {fig!r} in {src_dir}")
                fig = found
            required_files.add(fig)

        for m in re.finditer(r"\\bibliography\{([^}]+)\}", no_comments):
            for part in m.group(1).split(","):
                b = part.strip()
                if not b:
                    continue
                if not b.endswith(".bib"):
                    b = b + ".bib"
                if not (src_dir / b).exists():
                    raise FileNotFoundError(f"Missing referenced bibliography {b!r} in {src_dir}")
                bib_files.add(b)
                required_files.add(b)

        for m in re.finditer(r"\\label\{([^}]+)\}", no_comments):
            labels.add(m.group(1).strip())
        for m in re.finditer(r"\\(?:eq)?ref\{([^}]+)\}", no_comments):
            refs.add(m.group(1).strip())
        for m in re.finditer(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", no_comments):
            for k in m.group(1).split(","):
                if k.strip():
                    cites.add(k.strip())

    _walk_tex(main_tex)

    missing_refs = sorted(refs - labels)
    if missing_refs:
        raise ValueError(f"Unresolved LaTeX \\ref targets in {src_dir}: {missing_refs}")

    bib_keys: Set[str] = set()
    for bf in bib_files:
        btxt = (src_dir / bf).read_text(encoding="utf-8")
        for m in re.finditer(r"@\w+\s*\{\s*([^,\s]+)\s*,", btxt):
            bib_keys.add(m.group(1).strip())
    if cites:
        missing_cites = sorted(cites - bib_keys)
        if missing_cites:
            raise ValueError(f"Unresolved LaTeX \\cite keys in {src_dir}: {missing_cites}")

    if pkg_set is not None:
        missing_in_zip = sorted(required_files - pkg_set)
        if missing_in_zip:
            raise FileNotFoundError(
                f"Overleaf package is not dependency-closed; missing required files in package: {missing_in_zip}"
            )

    pdflatex_bin = shutil.which("pdflatex") if run_pdflatex else None
    pdflatex_ok: Optional[bool] = None
    if pdflatex_bin:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            for fn in sorted(required_files):
                shutil.copy2(src_dir / fn, td_path / fn)
            r = subprocess.run(
                [pdflatex_bin, "-interaction=nonstopmode", "-halt-on-error", main_tex],
                cwd=str(td_path),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if r.returncode != 0:
                raise RuntimeError(f"pdflatex compilation check failed:\n{r.stdout[-1500:]}\n{r.stderr[-500:]}")
            pdflatex_ok = True

    return {
        "main_tex": main_tex,
        "required_files": sorted(required_files),
        "n_labels": len(labels),
        "n_refs": len(refs),
        "n_cites": len(cites),
        "pdflatex_checked": pdflatex_ok is True,
    }


def _write_verified_zip_atomic(src_dir: Path, expected_files: Sequence[str], zip_path: Path) -> Dict[str, str]:
    """Verify LaTeX closure, build ZIP into a temp file, verify parity, then atomically commit."""
    verify_latex_package_closure(src_dir, main_tex="TRW_NCBP_Paper_Draft.tex", packaged_files=expected_files)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.with_suffix(zip_path.suffix + ".tmp")
    hashes: Dict[str, str] = {}
    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fname in expected_files:
                fp = src_dir / fname
                if not fp.exists():
                    raise FileNotFoundError(f"Required Overleaf file missing: {fp}")
                zf.write(fp, arcname=fname)
                hashes[fname] = sha256_file(fp)
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            if sorted(zf.namelist()) != sorted(expected_files):
                raise RuntimeError("ZIP entry list mismatch after write")
            for fname in expected_files:
                z_sha = hashlib.sha256(zf.read(fname)).hexdigest()
                if z_sha != hashes[fname]:
                    raise RuntimeError(f"ZIP parity mismatch for {fname}")
        os.replace(str(tmp_zip), str(zip_path))
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()
    return hashes


def configure_matplotlib() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.titlesize": 11.0,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def render_fig1_osc_spectral(r11: Dict[str, Any], out_path: Path) -> None:
    base = r11["main_results_seed0"]
    bnames = ["ER-200", "5-Reg-200", "RGG-200", "RB-Crit-200", "RB-500", "ER-1000"]
    x = np.arange(len(bnames))
    w = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.35))

    bp_oscs = [max(1e-3, base[b]["bp_osc"]["mean"]) for b in bnames]
    trw_oscs = [max(1e-3, base[b]["trw_osc"]["mean"]) for b in bnames]
    axes[0].bar(x - w / 2, bp_oscs, w, label="Pure-BP", color="#8c96c6", edgecolor="#2b2b2b", linewidth=0.6)
    axes[0].bar(x + w / 2, trw_oscs, w, label="TRW-NCBP", color="#1b9e77", edgecolor="#2b2b2b", linewidth=0.6)
    axes[0].set_yscale("log")
    axes[0].set_ylim(1e-3, 80.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(bnames, rotation=18, ha="right")
    axes[0].set_ylabel("Final-Layer Update Energy (log)")
    axes[0].set_title("(a) Final-Layer Cavity Update Energy")
    axes[0].legend(frameon=False, loc="upper left", ncol=2)
    axes[0].grid(axis="y", alpha=0.28, linestyle="--")

    for i, b in enumerate(bnames):
        if b in ("RGG-200", "RB-Crit-200", "RB-500"):
            ratio = base[b]["bp_osc"]["mean"] / max(1e-6, base[b]["trw_osc"]["mean"])
            axes[0].annotate(
                f"{ratio:.0f}x\nlower",
                xy=(x[i] + w / 2, trw_oscs[i]),
                xytext=(x[i] + w / 2, trw_oscs[i] * 3.8),
                ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0f6b4f",
            )

    bp_srs = [base[b]["bp_sr"]["mean"] for b in bnames]
    trw_srs = [base[b]["trw_sr"]["mean"] for b in bnames]
    axes[1].bar(x - w / 2, bp_srs, w, label="Pure-BP", color="#8c96c6", edgecolor="#2b2b2b", linewidth=0.6)
    axes[1].bar(x + w / 2, trw_srs, w, label="TRW-NCBP", color="#d95f02", edgecolor="#2b2b2b", linewidth=0.6)
    axes[1].axhline(1.0, color="#c0392b", linestyle="--", linewidth=1.4, label=r"Stability Threshold ($\rho_{\mathrm{spec}}=1$)")
    axes[1].set_ylim(0.0, 2.05)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(bnames, rotation=18, ha="right")
    axes[1].set_ylabel(r"Family-Mean Eq. Spectral Estimate $\rho_{\mathrm{spec}}(J(h^*))$")
    axes[1].set_title("(b) Archived Frozen-Param. Spectral Diagnostic")
    axes[1].legend(frameon=False, loc="upper left", ncol=1)
    axes[1].grid(axis="y", alpha=0.28, linestyle="--")

    for i, (bv, tv) in enumerate(zip(bp_srs, trw_srs)):
        if bv > 1.0:
            axes[1].text(x[i] - w / 2, bv + 0.04, f"{bv:.2f}", ha="center", va="bottom", fontsize=8.0, color="#4a4e7c")
            axes[1].text(x[i] + w / 2, tv + 0.04, f"{tv:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#a84300")

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_fig2_ablation(r10_abl: Dict[str, Any], out_path: Path, *, submission: bool = False) -> None:
    variants = r10_abl["variants"]
    labels = [v["label"] for v in variants]
    rb200 = [v["RB-Crit-200"]["size"] for v in variants]
    rb500 = [v["RB-500"]["size"] for v in variants]
    x = np.arange(len(variants))
    colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#e6ab02", "#386cb0"]

    if submission:
        labels = ["Base", "QUBO", "No gate", r"No $\rho$", "Fixed ratio", "Cold start"]
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.5))
    else:
        fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2))
    for ax, vals, title, ylim in [
        (axes[0], rb200, "(a) RB-Crit-200 (Base Cold-Trained Ablations)", (14.5, 18.0)),
        (axes[1], rb500, "(b) RB-500 (Base Cold-Trained Ablations)", (31.5, 41.0)),
    ]:
        bars = ax.bar(x, vals, width=0.58, color=colors, edgecolor="#2b2b2b", linewidth=0.6)
        ax.axhline(vals[0], color="#1b9e77", linestyle="--", linewidth=1.1, alpha=0.8)
        ax.set_xticks(x)
        if submission:
            ax.set_xticklabels(labels, fontsize=10)
            for bar, pattern in zip(bars, ("", "/", "\\", "xx", "..", "oo")):
                bar.set_hatch(pattern)
        else:
            ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.0)
        ax.set_ylim(*ylim)
        ax.set_ylabel("Mean Raw MIS Size")
        ax.set_title(title[:3] if submission else title, loc="left" if submission else "center")
        ax.grid(axis="y", alpha=0.28, linestyle="--")
        for label, b_obj, val in zip(labels, bars, vals):
            text = ax.text(
                b_obj.get_x() + b_obj.get_width() / 2,
                val + 0.08 * (ylim[1] - ylim[0]) / 3.5,
                f"{val:.2f}",
                ha="center", va="bottom", fontsize=10 if submission else 8.2, fontweight="bold",
            )
            if submission and label == r"No $\rho$":
                text.set_bbox(dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.8))
                text.set_zorder(5)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_fig3_pareto(r11: Dict[str, Any], out_path: Path) -> None:
    pr = r11["pareto_results"]
    Ls_wt = [4, 6, 8, 12]
    Ls_ct = [4, 6, 12]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.35))
    bn = "RB-500"
    wt_ms = [pr["warm_trained"][str(L)][bn]["trw_ms"]["mean"] for L in Ls_wt]
    wt_sz = [pr["warm_trained"][str(L)][bn]["trw_raw"]["mean"] for L in Ls_wt]
    ct_ms = [pr["cold_trained"][str(L)][bn]["trw_ms"]["mean"] for L in Ls_ct]
    ct_sz = [pr["cold_trained"][str(L)][bn]["trw_raw"]["mean"] for L in Ls_ct]
    bp_cold = pr["pure_bp"]["12"][bn]["mean"]

    axes[0].plot(wt_ms, wt_sz, "o-", color="#1b9e77", linewidth=2.0, markersize=7, label="Warm-Trained TRW-NCBP")
    axes[0].plot(ct_ms, ct_sz, "s--", color="#7570b3", linewidth=1.7, markersize=6.5, label="Cold-Trained TRW-NCBP")
    axes[0].axhline(bp_cold, color="#666666", linestyle=":", linewidth=1.5, label=f"Cold Pure-BP 12L ({bp_cold:.2f})")

    offsets_wt = {4: (10, 6), 6: (10, 6), 8: (10, -14), 12: (-54, -14)}
    for L, xm, ys in zip(Ls_wt, wt_ms, wt_sz):
        lbl = f"{L}L (Warm)" if L < 12 else "12L (Cold)"
        dx, dy = offsets_wt[L]
        axes[0].annotate(lbl, (xm, ys), xytext=(dx, dy), textcoords="offset points", fontsize=8.3, color="#0f6b4f", fontweight="bold")

    axes[0].set_xlabel("Pure Forward Decoding Latency (ms)")
    axes[0].set_ylabel("Mean Raw MIS Size (RB-500)")
    axes[0].set_title("(a) RB-500 Warm-Start Speed-Accuracy Trade-off")
    axes[0].set_ylim(38.45, 39.48)
    axes[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0))
    axes[0].grid(alpha=0.28, linestyle="--")

    fams = ["RGG-200", "RB-Crit-200", "RB-500"]
    x = np.arange(len(fams))
    w = 0.34
    sp4 = [pr["warm_trained"]["12"][f]["trw_ms"]["mean"] / pr["warm_trained"]["4"][f]["trw_ms"]["mean"] for f in fams]
    sp6 = [pr["warm_trained"]["12"][f]["trw_ms"]["mean"] / pr["warm_trained"]["6"][f]["trw_ms"]["mean"] for f in fams]
    b1 = axes[1].bar(x - w / 2, sp4, w, label=r"$L_{\mathrm{warm}}=4$ vs Cold-12L", color="#1b9e77", edgecolor="#2b2b2b", linewidth=0.6)
    b2 = axes[1].bar(x + w / 2, sp6, w, label=r"$L_{\mathrm{warm}}=6$ vs Cold-12L", color="#386cb0", edgecolor="#2b2b2b", linewidth=0.6)
    axes[1].axhline(1.0, color="#666666", linestyle=":", linewidth=1.1)
    axes[1].set_ylim(0.0, 2.75)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(fams)
    axes[1].set_ylabel("Raw Latency Speedup vs. Cold-12L")
    axes[1].set_title("(b) Warm-Start Latency Speedup (vs. Cold-12L)")
    axes[1].legend(frameon=False, loc="upper left")
    axes[1].grid(axis="y", alpha=0.28, linestyle="--")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.05, f"{v:.2f}x", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_fig4_public(r11: Dict[str, Any], out_path: Path) -> None:
    sat = r11["public_results"]["satlib"]
    dimacs = r11["public_results"]["dimacs"]
    opt_s = sat["opt"]["mean"]

    def _davg(key: str) -> float:
        vals = [x[key] / x["opt"] * 100.0 for x in dimacs if x[key] is not None]
        return float(np.mean(vals))

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.45))
    methods = [
        ("Pure-BP", [sat["bp_raw"]["mean"] / opt_s * 100.0, _davg("bp_raw")], "#8c96c6"),
        ("TRW-NCBP (raw)", [sat["trw_raw"]["mean"] / opt_s * 100.0, _davg("trw_raw")], "#1b9e77"),
        ("MS-G(K=32)", [sat["ms_k"]["mean"] / opt_s * 100.0, _davg("ms_k")], "#7570b3"),
        ("MS-G(Time)", [sat["ms_time"]["mean"] / opt_s * 100.0, _davg("ms_time")], "#e6ab02"),
        ("KaMIS (C++)", [sat["kamis"]["mean"] / opt_s * 100.0, _davg("kamis")], "#666666"),
    ]
    x = np.arange(2)
    w = 0.15
    for idx, (m_lbl, vals, col) in enumerate(methods):
        offs = (idx - 2) * w
        bars = axes[0].bar(x + offs, vals, w, label=m_lbl, color=col, edgecolor="#2b2b2b", linewidth=0.5)
        for bar, v in zip(bars, vals):
            axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, rotation=90)

    axes[0].set_ylim(85.0, 108.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["SATLIB (50 inst.)", "DIMACS (10 inst.)"])
    axes[0].set_ylabel("Mean Approximation Ratio (% Exact OPT)")
    axes[0].set_title("(a) Zero-Shot Public Benchmark Quality")
    axes[0].legend(frameon=False, loc="upper center", ncol=3, fontsize=8.0)
    axes[0].grid(axis="y", alpha=0.28, linestyle="--")

    unstable = [d for d in dimacs if d["bp_sr"] > 1.0]
    names = [d["name"] for d in unstable]
    bp_s = [d["bp_sr"] for d in unstable]
    trw_s = [d["trw_sr"] for d in unstable]
    xd = np.arange(len(names))
    wd = 0.36
    axes[1].bar(xd - wd / 2, bp_s, wd, label="Pure-BP", color="#8c96c6", edgecolor="#2b2b2b", linewidth=0.6)
    axes[1].bar(xd + wd / 2, trw_s, wd, label="TRW-NCBP", color="#d95f02", edgecolor="#2b2b2b", linewidth=0.6)
    axes[1].axhline(1.0, color="#c0392b", linestyle="--", linewidth=1.3, label=r"Threshold ($\rho_{\mathrm{spec}}=1$)")
    axes[1].set_ylim(0.0, 2.95)
    axes[1].set_xticks(xd)
    axes[1].set_xticklabels(names, rotation=24, ha="right", fontsize=8.4)
    axes[1].set_ylabel(r"Archived Eq. Spectral Estimate $\rho_{\mathrm{spec}}(J(h^*))$")
    axes[1].set_title("(b) DIMACS Spectral Diagnostic (7 Unstable Inst.)")
    axes[1].legend(frameon=False, loc="upper left", fontsize=8.1)
    axes[1].grid(axis="y", alpha=0.28, linestyle="--")

    if "keller4" in names:
        k_idx = names.index("keller4")
        axes[1].annotate(
            "keller4 rescue:\nPure-BP 7/11 -> TRW 11/11 (100% OPT)",
            xy=(xd[k_idx], bp_s[k_idx]),
            xytext=(xd[k_idx] - 0.85, 2.50),
            fontsize=7.9,
            fontweight="bold",
            color="#0f6b4f",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#eefaf5", edgecolor="#1b9e77", linewidth=0.8),
            arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.1),
        )

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _generate_table_fragments_archived(r11: Dict[str, Any], r10_abl: Dict[str, Any], out_dir: Path) -> List[str]:
    """Generate all 4 LaTeX table fragments directly included via \\input{} in TRW_NCBP_Paper_Draft.tex."""
    base = r11["main_results_seed0"]
    all_seeds = r11["main_results_all_seeds"]
    cfg = r11["config"]
    bnames = [("ER-200", 50), ("5-Reg-200", 50), ("RGG-200", 50), ("RB-Crit-200", 50), ("RB-500", 30), ("ER-1000", 15)]

    # 1. tab_main_r11.tex
    t1 = [
        "% Auto-generated by 02_code/build_paper_artifacts.py (data_version=archived_r11_l4)",
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Main $3$-seed synthetic benchmark results ($K=32$, Warm-Trained TRW-NCBP, $L_{{\mathrm{{warm}}}}={cfg['L_warm']}$, archived NVIDIA L4 GPU run; $50$/$30$/$15$ test graphs). Baselines, final-layer update energy (Upd.\,E), and archived frozen-parameter family-mean spectral estimates (Eq.\,SR, single base-$\mu$ replica per graph) are computed on seed~$42$. Latency reports pure forward \texttt{{raw\_ms}} (excluding 2-Opt); \textsc{{KaMIS}} runs under $0.5\text{{s}}$ ($N\le 300$) / $1.0\text{{s}}$ ($N>300$) limits.}}",
        r"\label{tab:main_r11}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r"Benchmark & Pure-BP & \textbf{TRW-NCBP} & TRW+2Opt & MS-G($K$) & MS-G(Time) & HiGHS & KaMIS & Upd.\,E (BP$\to$TRW) & Eq.\,SR (BP$\to$TRW) & Time (BP/TRW ms) \\",
        r"\midrule",
    ]
    for b, cnt in bnames:
        r0 = base[b]
        trw_m = float(np.mean([sr[b]["trw_raw"]["mean"] for sr in all_seeds]))
        trw_s = float(np.std([sr[b]["trw_raw"]["mean"] for sr in all_seeds]))
        trw_o = float(np.mean([sr[b]["trw_opt"]["mean"] for sr in all_seeds]))
        hi = r0["highs"]["mean"]
        hi_s = f"{hi:.2f}" if hi is not None else "N/A"
        km = r0["kamis"]["mean"]
        km_s = f"{km:.2f}" if km is not None else "--"
        osc_trw = f"\\mathbf{{{r0['trw_osc']['mean']:.3f}}}" if b in ("5-Reg-200", "RGG-200", "RB-Crit-200", "RB-500") else f"{r0['trw_osc']['mean']:.3f}"
        sr_trw = f"\\mathbf{{{r0['trw_sr']['mean']:.2f}}}" if r0["bp_sr"]["mean"] > 1.0 else f"{r0['trw_sr']['mean']:.2f}"
        t_trw = f"\\textbf{{{r0['trw_ms']['mean']:.0f}}}" if b == "ER-1000" else f"{r0['trw_ms']['mean']:.0f}"
        t1.append(
            f"{b} (${cnt}$) & {r0['bp_raw']['mean']:.2f} & \\textbf{{{trw_m:.2f} $\\pm$ {trw_s:.2f}}} & {trw_o:.2f} & "
            f"{r0['ms_k']['mean']:.2f} & {r0['ms_time']['mean']:.2f} & {hi_s} & {km_s} & "
            f"${r0['bp_osc']['mean']:.2f} \\to {osc_trw}$ & "
            f"${r0['bp_sr']['mean']:.2f} \\to {sr_trw}$ & "
            f"{r0['bp_ms']['mean']:.0f} / {t_trw} \\\\"
        )
    t1 += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (out_dir / "tab_main_r11.tex").write_text("\n".join(t1) + "\n", encoding="utf-8")

    # 2. tab_ablation_r10.tex
    t2 = [
        "% Auto-generated by 02_code/build_paper_artifacts.py (data_version=ablation_round10_frozen)",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Five-group controlled ablation study (seed $42$, base Cold-Trained protocol with $L_{\mathrm{warm}}=4$ unless noted; Upd.\,E denotes final-layer update energy) isolating loss, Bethe gate, multiplicative $\rho$, Caro--Wei decimation, and Warm-Start initialization. Adding Warm-Start trajectory training further lifts \textsc{RB-500} from $38.63$ to $38.83 \pm 0.07$ (Table~\ref{tab:main_r11} and Figure~\ref{fig:pareto_r11}).}",
        r"\label{tab:ablation_results}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Variant & 5-Reg-200 (Size / Upd.\,E) & RGG-200 (Size / Upd.\,E) & RB-Crit-200 (Size / Time) & RB-500 (Size / Time) \\",
        r"\midrule",
    ]
    for v in r10_abl["variants"]:
        r5 = v["5-Reg-200"]
        rg = v["RGG-200"]
        r2 = v["RB-Crit-200"]
        r500 = v["RB-500"]
        e5 = f"\\textbf{{{r5['update_energy']:.3f}}}" if v["id"] == "base_cold_trained_4l" else f"{r5['update_energy']:.3f}"
        sg = f"\\textbf{{{rg['size']:.2f}}}" if v["id"] == "base_cold_trained_4l" else f"{rg['size']:.2f}"
        eg = f"{rg['update_energy']:.2f}" if rg["update_energy"] >= 10 else f"{rg['update_energy']:.3f}"
        s2 = f"\\textbf{{{r2['size']:.2f}}}" if v["id"] == "ablation5_cold_12l" else f"{r2['size']:.2f}"
        s500 = f"\\textbf{{{r500['size']:.2f}}}" if v["id"] in ("ablation2_ungated", "ablation5_cold_12l") else f"{r500['size']:.2f}"
        t2.append(
            f"{v['latex_label']} & {r5['size']:.2f} / {e5} & {sg} / {eg} & "
            f"{s2} / {r2['time_ms']:.0f}\\,ms & {s500} / {r500['time_ms']:.0f}\\,ms \\\\"
        )
    t2 += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (out_dir / "tab_ablation_r10.tex").write_text("\n".join(t2) + "\n", encoding="utf-8")

    # 3. tab_public_r11.tex
    sat = r11["public_results"]["satlib"]
    dl = r11["public_results"]["dimacs"]
    opt_m = sat["opt"]["mean"]

    def _fmt_d(key: str) -> str:
        vals = [x[key] / x["opt"] * 100.0 for x in dl if x[key] is not None]
        return f"{np.mean(vals):.2f}\\%" if vals else "--"

    t3 = [
        "% Auto-generated by 02_code/build_paper_artifacts.py (data_version=archived_r11_l4)",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Zero-shot out-of-distribution generalization on external public benchmarks (seed-$42$ model trained solely on $96$ synthetic $N=160$ graphs; archived Round~11 L4 run). SATLIB raw decoding is $398.44$ in $474$\,ms ($398.48$ with optional 2-Opt). \textsc{DIMACS} reports mean Approximation Ratio ($\%$ of proven exact OPT) across all $10$ canonical instances; per-instance metrics appear in Appendix~\ref{app:dimacs}.}",
        r"\label{tab:public_r11}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Public Benchmark & Known OPT & Pure-BP & \textbf{TRW-NCBP} & \textbf{TRW+2Opt} & MS-G($K$) & MS-G(Time) & KaMIS (C++) \\",
        r"\midrule",
        (
            f"SATLIB ($50$ inst., $N\\approx 1209$) & {opt_m:.1f} & "
            f"{sat['bp_raw']['mean']:.2f} ({sat['bp_raw']['mean']/opt_m*100:.1f}\\%) & "
            f"\\textbf{{{sat['trw_raw']['mean']:.2f} ({sat['trw_raw']['mean']/opt_m*100:.1f}\\%)}} & "
            f"\\textbf{{{sat['trw_opt']['mean']:.2f} ({sat['trw_opt']['mean']/opt_m*100:.1f}\\%)}} & "
            f"{sat['ms_k']['mean']:.2f} ({sat['ms_k']['mean']/opt_m*100:.1f}\\%) & "
            f"{sat['ms_time']['mean']:.2f} ({sat['ms_time']['mean']/opt_m*100:.1f}\\%) & "
            f"{sat['kamis']['mean']:.2f} ({sat['kamis']['mean']/opt_m*100:.1f}\\%) \\\\"
        ),
        (
            f"DIMACS (${len(dl)}$ inst., Avg \\%OPT) & 100.0\\% & {_fmt_d('bp_raw')} & "
            f"\\textbf{{{_fmt_d('trw_raw')}}} & \\textbf{{{_fmt_d('trw_opt')}}} & "
            f"{_fmt_d('ms_k')} & {_fmt_d('ms_time')} & {_fmt_d('kamis')} \\\\"
        ),
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    (out_dir / "tab_public_r11.tex").write_text("\n".join(t3) + "\n", encoding="utf-8")

    # 4. tab_dimacs_r11.tex
    t4 = [
        "% Auto-generated by 02_code/build_paper_artifacts.py (data_version=archived_r11_l4)",
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Zero-shot per-instance results on $10$ canonical \textsc{DIMACS} maximum-clique complements (archived Round~11 L4 run). \textsc{TRW-NCBP} recovers exact $100\%$ OPT on $4/10$ instances (\texttt{C125.9}, \texttt{keller4}, \texttt{p\_hat300-1}, \texttt{p\_hat300-2}) and reduces the archived frozen-parameter spectral estimate below $1.0$ on all $7$ instances where \textsc{Pure-BP} exceeded $1.0$.}",
        r"\label{tab:dimacs_detail}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrcccccccrr}",
        r"\toprule",
        r"Instance & $N$ & $M$ & OPT & Pure-BP & \textbf{TRW} & TRW+2Opt & MS-G($K$) & MS-G(Time) & KaMIS & Upd.\,E (BP$\to$TRW) & Eq.\,SR (BP$\to$TRW) & Time (ms) \\",
        r"\midrule",
    ]
    for d in dl:
        nm = d["name"].replace("_", r"\_")
        m_fmt = f"{d['M']:,}"
        trw_s = f"\\textbf{{{d['trw_raw']}}}" if d["trw_raw"] >= d["bp_raw"] and d["trw_raw"] >= d["ms_time"] else f"{d['trw_raw']}"
        opt_s = f"\\textbf{{{d['trw_opt']}}}" if d["name"] in ("keller4", "p_hat300-1", "p_hat300-2") else f"{d['trw_opt']}"
        osc_t = f"\\mathbf{{{d['trw_osc']:.3f}}}" if d["name"] in ("keller4", "p_hat300-1") else f"{d['trw_osc']:.3f}"
        sr_t = f"\\mathbf{{{d['trw_sr']:.2f}}}" if d["bp_sr"] > 1.0 else f"{d['trw_sr']:.2f}"
        t4.append(
            f"\\texttt{{{nm}}} & {d['N']} & {m_fmt} & {d['opt']} & {d['bp_raw']} & {trw_s} & {opt_s} & "
            f"{d['ms_k']} & {d['ms_time']} & {d['kamis']} & "
            f"${d['bp_osc']:.2f} \\to {osc_t}$ & ${d['bp_sr']:.2f} \\to {sr_t}$ & {d['trw_ms']:.0f} \\\\"
        )
    avg_ms = float(np.mean([d["trw_ms"] for d in dl]))
    t4 += [
        r"\midrule",
        (
            f"\\textbf{{Mean \\% OPT}} & -- & -- & \\textbf{{100.0\\%}} & {_fmt_d('bp_raw')} & "
            f"\\textbf{{{_fmt_d('trw_raw')}}} & \\textbf{{{_fmt_d('trw_opt')}}} & "
            f"{_fmt_d('ms_k')} & {_fmt_d('ms_time')} & {_fmt_d('kamis')} & -- & -- & {avg_ms:.0f} \\\\"
        ),
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    (out_dir / "tab_dimacs_r11.tex").write_text("\n".join(t4) + "\n", encoding="utf-8")

    return t1 + [""] + t3


def _render_v2_figures(
    summ_syn: Dict[str, Any],
    spec_syn: Dict[str, Any],
    val_pareto: Optional[Dict[str, Any]],
    sum_sat: Optional[Dict[str, Any]],
    sum_dim: Optional[Dict[str, Any]],
    per_dim: Optional[List[Dict[str, Any]]],
    out_dir: Path,
) -> List[str]:
    """Generate Type-42 vector PDF figures directly from a verified v2_run + derived stats."""
    generated: List[str] = []

    # 1. fig_spectral_v2.pdf (paired common interior means across synthetic families)
    fams = list(summ_syn.keys())
    by_f = spec_syn.get("by_family", {})
    bp_sr = [by_f.get(f, {}).get("bp_sr_mean_paired_common") or by_f.get(f, {}).get("bp_sr_mean_interior") or 0.0 for f in fams]
    trw_sr = [by_f.get(f, {}).get("trw_sr_mean_paired_common") or by_f.get(f, {}).get("trw_sr_mean_interior") or 0.0 for f in fams]
    x = np.arange(len(fams))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    ax.bar(x - w / 2, bp_sr, w, label="Pure-BP (paired interior)", color="#8c96c6", edgecolor="#2b2b2b", linewidth=0.6)
    ax.bar(x + w / 2, trw_sr, w, label="TRW-NCBP (paired interior)", color="#d95f02", edgecolor="#2b2b2b", linewidth=0.6)
    ax.axhline(1.0, color="#c0392b", linestyle="--", linewidth=1.3, label=r"Threshold ($\rho_{\mathrm{spec}}=1$)")
    ax.set_xticks(x)
    ax.set_xticklabels(fams, rotation=18, ha="right")
    ax.set_ylabel(r"Common-Paired Interior $\rho_{\mathrm{spec}}(J(h^*))$")
    ax.set_title("v2 Held-Out Synthetic Certified Interior Spectral Diagnostic")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.28, linestyle="--")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_spectral_v2.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated.append("fig_spectral_v2.pdf")

    # 2. fig_pareto_v2.pdf (if val_pareto present)
    if val_pareto and val_pareto.get("grid_records"):
        recs = val_pareto["grid_records"]
        sel_fam = (val_pareto.get("selected_config") or {}).get("selection_family") or "RB-Inspired-500"
        wt = sorted([r for r in recs if r["variant"] == "warm_trained" and r["family"] == sel_fam and r["warm_start"]], key=lambda r: r["L_warm"])
        ct = sorted([r for r in recs if r["variant"] == "cold_trained" and r["family"] == sel_fam and r["warm_start"]], key=lambda r: r["L_warm"])
        bp_c = [r for r in recs if r["variant"] == "pure_bp" and r["family"] == sel_fam and not r["warm_start"]]
        fig, ax = plt.subplots(figsize=(6.8, 3.9))
        if wt:
            ax.plot([r["raw_ms_mean"] for r in wt], [r["raw_mean"] for r in wt], "o-", color="#1b9e77", linewidth=2.0, label="Warm-Trained TRW (warm start)")
            for r in wt:
                ax.annotate(f"{r['L_warm']}L", (r["raw_ms_mean"], r["raw_mean"]), xytext=(6, 4), textcoords="offset points", fontsize=8.5, fontweight="bold", color="#0f6b4f")
        if ct:
            ax.plot([r["raw_ms_mean"] for r in ct], [r["raw_mean"] for r in ct], "s--", color="#7570b3", linewidth=1.7, label="Cold-Trained TRW (warm start)")
        if bp_c and bp_c[0].get("raw_mean") is not None:
            ax.axhline(bp_c[0]["raw_mean"], color="#666666", linestyle=":", linewidth=1.4, label=f"Cold Pure-BP 12L ({bp_c[0]['raw_mean']:.2f})")
        ax.set_xlabel("Pure Forward Decoding Latency (ms)")
        ax.set_ylabel(f"Validation Raw MIS Size ({sel_fam})")
        ax.set_title(f"v2 Validation Pareto Sweep ({sel_fam})")
        ax.legend(frameon=False, loc="best")
        ax.grid(alpha=0.28, linestyle="--")
        fig.tight_layout()
        fig.savefig(out_dir / "fig_pareto_v2.pdf", dpi=300, bbox_inches="tight")
        plt.close(fig)
        generated.append("fig_pareto_v2.pdf")

    # 3. fig_public_v2.pdf (if SATLIB + DIMACS present)
    if sum_sat and sum_dim:
        sm = sum_sat["metrics"]
        dm = sum_dim["metrics"]
        methods = [
            ("Pure-BP", [sm["bp_raw_pct_opt"]["mean"], dm["bp_raw_pct_opt"]["mean"]], "#8c96c6"),
            ("TRW-NCBP (raw)", [sm["trw_raw_pct_opt"]["mean"], dm["trw_raw_pct_opt"]["mean"]], "#1b9e77"),
            ("MS-G(K=32)", [sm["ms_k_pct_opt"]["mean"], dm["ms_k_pct_opt"]["mean"]], "#7570b3"),
            ("MS-G(Time)", [sm["ms_time_pct_opt"]["mean"], dm["ms_time_pct_opt"]["mean"]], "#e6ab02"),
            ("KaMIS (C++)", [sm["kamis_pct_opt"]["mean"], dm["kamis_pct_opt"]["mean"]], "#666666"),
        ]
        xp = np.arange(2)
        wp = 0.15
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        for idx, (lbl, vals, col) in enumerate(methods):
            bars = ax.bar(xp + (idx - 2) * wp, vals, wp, label=lbl, color=col, edgecolor="#2b2b2b", linewidth=0.5)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, rotation=90)
        ax.set_ylim(85.0, 108.5)
        ax.set_xticks(xp)
        ax.set_xticklabels([f"SATLIB ({sum_sat['n_instances']} inst.)", f"DIMACS ({sum_dim['n_instances']} inst.)"])
        ax.set_ylabel("Mean Approximation Ratio (% Exact OPT)")
        ax.set_title("v2 Zero-Shot Public Benchmark Quality")
        ax.legend(frameon=False, loc="upper center", ncol=3, fontsize=8.0)
        ax.grid(axis="y", alpha=0.28, linestyle="--")
        fig.tight_layout()
        fig.savefig(out_dir / "fig_public_v2.pdf", dpi=300, bbox_inches="tight")
        plt.close(fig)
        generated.append("fig_public_v2.pdf")

    return generated


def _build_from_v2_run_dir(
    run_dir: Path,
    out_dir: Path,
    derived_stats_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    ISSUE-017, ISSUE-029, ISSUE-039 & ISSUE-043: Build a complete, provenance-traced v2 A100
    artifact pack (4 LaTeX tables + 3 Type-42 PDF figures + v2_build_manifest.json) in an isolated
    `out_dir` WITHOUT ever creating directories inside or writing into immutable published runs.
    """
    _assert_isolated_output_dir(out_dir, protected_dirs=[run_dir, derived_stats_dir])

    derived_man = None
    derived_manifest_sha = None
    if derived_stats_dir is not None:
        man, derived_man, src_manifest_sha, derived_manifest_sha = verify_derived_stats_provenance(
            str(run_dir), str(derived_stats_dir), expected_source_mode="full_benchmark"
        )
    else:
        man = load_verified_run(str(run_dir), allow_legacy=True)
        src_manifest_sha = sha256_file(run_dir / "manifest.json")

    arts = man["artifacts_sha256"]
    out_dir.mkdir(parents=True, exist_ok=True)

    stats_root = derived_stats_dir if derived_stats_dir is not None else run_dir

    summ_syn = load_strict_json(run_dir / "summary_synthetic.json")
    spec_syn = load_strict_json(stats_root / "spectral_audit_summary.json")
    val_pareto = load_strict_json(run_dir / "val_pareto.json") if "val_pareto.json" in arts else None
    per_dim = load_strict_json(run_dir / "per_instance_dimacs.json") if "per_instance_dimacs.json" in arts else None
    per_sat = load_strict_json(run_dir / "per_instance_satlib.json") if "per_instance_satlib.json" in arts else None
    spec_dim = load_strict_json(stats_root / "spectral_dimacs.json") if (stats_root / "spectral_dimacs.json").exists() else None
    spec_sat = load_strict_json(stats_root / "spectral_satlib.json") if (stats_root / "spectral_satlib.json").exists() else None

    # Use clean same-unit public stats (preferring derived_stats_dir; recompute safely if legacy summary has cross-unit keys)
    sum_sat = load_strict_json(stats_root / "summary_satlib.json") if (stats_root / "summary_satlib.json").exists() else None
    if sum_sat is not None and any("_pct_opt" in k for k in sum_sat.get("paired_tests", {})) and per_sat is not None:
        sum_sat = summarize_public_suite_records(per_sat)
    sum_dim = load_strict_json(stats_root / "summary_dimacs.json") if (stats_root / "summary_dimacs.json").exists() else None
    if sum_dim is not None and any("_pct_opt" in k for k in sum_dim.get("paired_tests", {})) and per_dim is not None:
        sum_dim = summarize_public_suite_records(per_dim)

    run_id_tex = man["run_id"].replace("_", r"\_")
    gpu_tex = str(man["environment"].get("cuda_device_name") or "CPU").replace("_", r"\_")
    generated_files: List[str] = []

    rgg_note = ""
    if "RGG-200" in summ_syn:
        rgg_fd = summ_syn["RGG-200"]
        rgg_ms = rgg_fd.get("multiseed_descriptive") or {}
        rgg_3s = rgg_ms.get("cross_seed_mean")
        rgg_mst = rgg_fd["metrics"]["ms_time"]["mean"]
        rgg_p = (rgg_fd.get("seed0_paired_inference", {}).get("tests", {}).get("seed42_trw_raw_vs_ms_time", {}).get("p_holm"))
        if rgg_3s is not None and rgg_mst is not None:
            p_str = f"; seed-42 Holm $p={rgg_p:.2f}$" if rgg_p is not None else ""
            rgg_note = f" On \\textsc{{RGG-200}}, 3-seed TRW (${rgg_3s:.2f}$) vs.\\ MS-G(Time) (${rgg_mst:.2f}${p_str})."

    # 1. tab_main_v2.tex (explicitly distinguishes 3-seed TRW raw from seed-42 TRW raw / +2Opt!)
    t1 = [
        f"% Auto-generated from verified v2 run_id={man['run_id']} ({man['environment'].get('cuda_device_name')})",
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Held-out synthetic benchmark results from verified v2 run \texttt{{{run_id_tex}}} ({gpu_tex}). TRW 3-Seed reports cross-seed mean $\pm$ std across seeds $42,1024,2026$; TRW (s42 raw / +2Opt) and all baselines use seed~$42$ so raw vs.\ 2-Opt are compared on the exact same seed. Certified Spec.\ reports residual-certified interior stabilization (BP-unstable $\to$ TRW-contractive).{rgg_note}}}",
        r"\label{tab:main_v2}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        r"Benchmark & Pure-BP & \textbf{TRW 3-Seed (raw)} & TRW s42 (raw / +2Opt) & MS-G($K$) & MS-G(Time) & HiGHS & KaMIS & Certified Spec. \\",
        r"\midrule",
    ]
    for fam, fd in summ_syn.items():
        m = fd["metrics"]
        ms = fd.get("multiseed_descriptive")
        if ms and ms.get("cross_seed_mean") is not None:
            trw_3s = f"\\textbf{{{ms['cross_seed_mean']:.2f} $\\pm$ {ms['cross_seed_std']:.2f}}}"
        else:
            trw_3s = f"\\textbf{{{m['trw_raw']['mean']:.2f}}}"
        s42_pair = f"{m['trw_raw']['mean']:.2f} / {m['trw_opt']['mean']:.2f}"
        hi_s = f"{m['highs']['mean']:.2f}" if m["highs"]["mean"] is not None else "N/A"
        km_s = f"{m['kamis']['mean']:.2f}" if m["kamis"]["mean"] is not None else "--"
        sp = spec_syn["by_family"].get(fam, {})
        sp_s = sp.get("stabilization_fraction", "0/0")
        t1.append(
            f"{fam} (${fd['n_instances']}$) & {m['bp_raw']['mean']:.2f} & {trw_3s} & {s42_pair} & "
            f"{m['ms_k']['mean']:.2f} & {m['ms_time']['mean']:.2f} & {hi_s} & {km_s} & {sp_s} \\\\"
        )
    t1 += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (out_dir / "tab_main_v2.tex").write_text("\n".join(t1) + "\n", encoding="utf-8")
    generated_files.append("tab_main_v2.tex")

    # 2. tab_public_v2.tex
    if sum_sat is not None and sum_dim is not None:
        sm = sum_sat["metrics"]
        dm = sum_dim["metrics"]
        sat_sp_note = ""
        if spec_sat:
            so = spec_sat["overall"]
            trw_out_cnt = so.get("trw_outside_interior_count", so["outside_interior_any_count"])
            trw_fp_nc = so.get("trw_fp_not_converged_count", 0)
            nc_part = f" and ${trw_fp_nc}/{so['total_instances']}$ fail fixed-point convergence" if trw_fp_nc > 0 else ""
            sat_sp_note = (
                f" Spectral auditing covers the first ${so['total_instances']}$ SATLIB instances "
                f"(${trw_out_cnt}/{so['total_instances']}$ TRW fixed points saturate "
                f"$|h^*|\\ge 12$ and are flagged outside-interior{nc_part})."
            )
        t_pub = [
            f"% Auto-generated from verified v2 run_id={man['run_id']}",
            r"\begin{table}[t]",
            r"\centering",
            rf"\caption{{Zero-shot public benchmark results from verified v2 run \texttt{{{run_id_tex}}} (seed~$42$, SHA-256 locked manifests).{sat_sp_note}}}",
            r"\label{tab:public_v2}",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{lccccccc}",
            r"\toprule",
            r"Public Benchmark & Known OPT & Pure-BP & \textbf{TRW-NCBP} & \textbf{TRW+2Opt} & MS-G($K$) & MS-G(Time) & KaMIS (C++) \\",
            r"\midrule",
            (
                f"SATLIB (${sum_sat['n_instances']}$ inst.) & 403.0 & "
                f"{sm['bp_raw']['mean']:.2f} ({sm['bp_raw_pct_opt']['mean']:.2f}\\%) & "
                f"\\textbf{{{sm['trw_raw']['mean']:.2f} ({sm['trw_raw_pct_opt']['mean']:.2f}\\%)}} & "
                f"\\textbf{{{sm['trw_opt']['mean']:.2f} ({sm['trw_opt_pct_opt']['mean']:.2f}\\%)}} & "
                f"{sm['ms_k']['mean']:.2f} ({sm['ms_k_pct_opt']['mean']:.2f}\\%) & "
                f"{sm['ms_time']['mean']:.2f} ({sm['ms_time_pct_opt']['mean']:.2f}\\%) & "
                f"{sm['kamis']['mean']:.2f} ({sm['kamis_pct_opt']['mean']:.2f}\\%) \\\\"
            ),
            (
                f"DIMACS (${sum_dim['n_instances']}$ inst., Avg \\%OPT) & 100.0\\% & "
                f"{dm['bp_raw_pct_opt']['mean']:.2f}\\% & "
                f"\\textbf{{{dm['trw_raw_pct_opt']['mean']:.2f}\\%}} & "
                f"\\textbf{{{dm['trw_opt_pct_opt']['mean']:.2f}\\%}} & "
                f"{dm['ms_k_pct_opt']['mean']:.2f}\\% & "
                f"{dm['ms_time_pct_opt']['mean']:.2f}\\% & "
                f"{dm['kamis_pct_opt']['mean']:.2f}\\% \\\\"
            ),
            r"\bottomrule",
            r"\end{tabular}}",
            r"\end{table}",
        ]
        (out_dir / "tab_public_v2.tex").write_text("\n".join(t_pub) + "\n", encoding="utf-8")
        generated_files.append("tab_public_v2.tex")

    # 3. tab_dimacs_v2.tex
    if per_dim is not None and sum_dim is not None:
        dm = sum_dim["metrics"]
        stab_str = spec_dim["overall"]["stabilization_fraction"] if spec_dim else "--"
        t_dim = [
            f"% Auto-generated from verified v2 run_id={man['run_id']}",
            r"\begin{table}[h]",
            r"\centering",
            rf"\caption{{Zero-shot per-instance \textsc{{DIMACS}} results from verified v2 run \texttt{{{run_id_tex}}} (certified interior stabilization: {stab_str}; \texttt{{p\_hat300-2}} and \texttt{{p\_hat300-3}} Pure-BP fixed points fall outside $(-12,12)$ while TRW remains interior-contractive).}}",
            r"\label{tab:dimacs_v2}",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{lrrrcccccccr}",
            r"\toprule",
            r"Instance & $N$ & $M$ & OPT & Pure-BP & \textbf{TRW} & TRW+2Opt & MS-G($K$) & MS-G(Time) & KaMIS & Eq.\,SR (BP$\to$TRW) & Time (ms) \\",
            r"\midrule",
        ]
        for d in per_dim:
            nm = str(d["instance_id"]).replace("_", r"\_")
            ba = d.get("bp_audit") or {}
            ta = d.get("trw_audit") or {}
            bs = f"{ba['spectral_radius']:.2f}" if ba.get("spectral_radius") is not None else r"\text{out}"
            ts = f"{ta['spectral_radius']:.2f}" if ta.get("spectral_radius") is not None else r"\text{out}"
            t_dim.append(
                f"\\texttt{{{nm}}} & {d['N']} & {d['M']:,} & {d['known_opt']} & {d['bp_raw']} & "
                f"\\textbf{{{d['trw_raw']}}} & {d['trw_opt']} & {d['ms_k']} & {d['ms_time']} & {d['kamis']} & "
                f"${bs} \\to {ts}$ & {d['trw_raw_ms']:.0f} \\\\"
            )
        avg_ms = float(np.mean([d["trw_raw_ms"] for d in per_dim]))
        t_dim += [
            r"\midrule",
            (
                f"\\textbf{{Mean \\% OPT}} & -- & -- & \\textbf{{100.0\\%}} & {dm['bp_raw_pct_opt']['mean']:.2f}\\% & "
                f"\\textbf{{{dm['trw_raw_pct_opt']['mean']:.2f}\\%}} & \\textbf{{{dm['trw_opt_pct_opt']['mean']:.2f}\\%}} & "
                f"{dm['ms_k_pct_opt']['mean']:.2f}\\% & {dm['ms_time_pct_opt']['mean']:.2f}\\% & "
                f"{dm['kamis_pct_opt']['mean']:.2f}\\% & -- & {avg_ms:.0f} \\\\"
            ),
            r"\bottomrule",
            r"\end{tabular}}",
            r"\end{table}",
        ]
        (out_dir / "tab_dimacs_v2.tex").write_text("\n".join(t_dim) + "\n", encoding="utf-8")
        generated_files.append("tab_dimacs_v2.tex")

    # 4. tab_pareto_v2.tex
    if val_pareto and val_pareto.get("grid_records"):
        sel = val_pareto.get("selected_config") or {}
        sel_fam = sel.get("selection_family") or "RB-Inspired-500"
        rows_p = [r for r in val_pareto["grid_records"] if r["family"] == sel_fam]
        metadata = man.get("metadata") or {}
        depth_policy = metadata.get("depth_policy") or {}
        executed_depth = depth_policy.get("executed_L_warm", metadata.get("L_warm_frozen"))
        selected_depth = sel.get("L_warm")
        validation_note = (
            rf"Validation selected $L_{{\mathrm{{warm}}}}={selected_depth}$."
            if type(selected_depth) is int else "The validation-selected depth is unrecorded."
        )
        benchmark_note = (
            rf" Benchmark execution used $L_{{\mathrm{{warm}}}}={executed_depth}$."
            if type(executed_depth) is int else " The executed benchmark depth is unrecorded."
        )
        t_par = [
            f"% Auto-generated from verified v2 run_id={man['run_id']}",
            r"\begin{table}[t]",
            r"\centering",
            rf"\caption{{Held-out validation Pareto sweep on \textsc{{{sel_fam}}} from verified v2 run \texttt{{{run_id_tex}}}. {validation_note}{benchmark_note}}}",
            r"\label{tab:pareto_v2}",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{lcccc}",
            r"\toprule",
            r"Variant & Warm Start & $L_{\mathrm{warm}}$ & Val Mean MIS & Val Mean Latency (ms) \\",
            r"\midrule",
        ]
        for r in rows_p:
            v_lbl = str(r["variant"]).replace("_", r"\_")
            ws_lbl = "Yes" if r["warm_start"] else "No (Cold)"
            t_par.append(
                f"\\texttt{{{v_lbl}}} & {ws_lbl} & {r['L_warm']} & {r['raw_mean']:.2f} & {r['raw_ms_mean']:.1f} \\\\"
            )
        t_par += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
        (out_dir / "tab_pareto_v2.tex").write_text("\n".join(t_par) + "\n", encoding="utf-8")
        generated_files.append("tab_pareto_v2.tex")

    # 5. Figures
    fig_files = _render_v2_figures(summ_syn, spec_syn, val_pareto, sum_sat, sum_dim, per_dim, out_dir)
    generated_files.extend(fig_files)

    # 6. Provenance build manifest
    build_man = {
        "schema_version": "3.0",
        "data_version": "v2_run",
        "source_run_id": man["run_id"],
        "source_manifest_sha256": src_manifest_sha,
        "derived_stats_run_id": derived_man["run_id"] if derived_man else None,
        "derived_stats_manifest_sha256": derived_manifest_sha,
        "generated_artifacts_sha256": {fn: sha256_file(out_dir / fn) for fn in generated_files},
    }
    dump_strict_json(build_man, str(out_dir / "v2_build_manifest.json"), indent=2, strict_finite=True)

    return {
        "run_id": man["run_id"],
        "derived_stats_run_id": derived_man["run_id"] if derived_man else None,
        "out_dir": str(out_dir),
        "generated_files": generated_files,
        "has_val_pareto": val_pareto is not None,
        "has_satlib": sum_sat is not None,
        "has_dimacs": sum_dim is not None,
    }


def build_overleaf_zip(src_dir: Path, zip_path: Path) -> Dict[str, str]:
    expected_files = [
        "TRW_NCBP_Paper_Draft.tex",
        "TRW_NCBP_Theorems_and_Proofs.tex",
        "refs.bib",
        "tab_main_r11.tex",
        "tab_ablation_r10.tex",
        "tab_public_r11.tex",
        "tab_dimacs_r11.tex",
        "fig_oscillation_spectral_r11.pdf",
        "fig_ablation_comparison.pdf",
        "fig_warmstart_pareto_r11.pdf",
        "fig_public_benchmarks_r11.pdf",
    ]
    return _write_verified_zip_atomic(src_dir, expected_files, zip_path)


def _render_a100_fig1_osc_spectral(
    per_syn: List[Dict[str, Any]],
    summ_syn: Dict[str, Any],
    spec_syn: Dict[str, Any],
    out_path: Path,
) -> None:
    """2-panel publication Fig 1 from verified A100 run + strict-evidence derived spectral stats."""
    fams = list(summ_syn.keys())
    x = np.arange(len(fams))
    w = 0.36
    by_f = spec_syn["by_family"]

    bp_oscs, trw_oscs = [], []
    for fam in fams:
        rows = [r for r in per_syn if r["family"] == fam]
        bp_oscs.append(max(1e-3, float(np.mean([r["bp_update_energy"] for r in rows]))))
        trw_oscs.append(max(1e-3, float(np.mean([r["trw_update_energy"] for r in rows]))))

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.5))
    axes[0].bar(x - w / 2, bp_oscs, w, label="Pure-BP", color="#8c96c6", edgecolor="#2b2b2b", linewidth=0.6)
    axes[0].bar(x + w / 2, trw_oscs, w, label="TRW-NCBP", color="#1b9e77", hatch="//", edgecolor="#2b2b2b", linewidth=0.6)
    axes[0].set_yscale("log")
    axes[0].set_ylim(1e-3, 95.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(fams, rotation=18, ha="right")
    axes[0].set_ylabel("Final-Layer Update Energy")
    axes[0].set_title("(a)", loc="left")
    axes[0].legend(frameon=False, loc="upper left", ncol=2)
    axes[0].grid(axis="y", alpha=0.28, linestyle="--")

    for i, fam in enumerate(fams):
        if bp_oscs[i] > 1.0 and trw_oscs[i] > 0:
            ratio = bp_oscs[i] / trw_oscs[i]
            axes[0].annotate(
                f"{ratio:.0f}x\nlower",
                xy=(x[i] + w / 2, trw_oscs[i] * 3.6),
                xytext=(7, 0), textcoords="offset points",
                ha="center", va="bottom", fontsize=10.0, fontweight="bold", color="#0f6b4f",
            )

    bp_srs = [by_f[f].get("bp_sr_mean_paired_common") or by_f[f].get("bp_sr_mean_interior") or 0.0 for f in fams]
    trw_srs = [by_f[f].get("trw_sr_mean_paired_common") or by_f[f].get("trw_sr_mean_interior") or 0.0 for f in fams]
    axes[1].bar(x - w / 2, bp_srs, w, label="Pure-BP (paired interior)", color="#8c96c6", edgecolor="#2b2b2b", linewidth=0.6)
    axes[1].bar(x + w / 2, trw_srs, w, label="TRW-NCBP (paired interior)", color="#d95f02", hatch="//", edgecolor="#2b2b2b", linewidth=0.6)
    axes[1].axhline(1.0, color="#c0392b", linestyle="--", linewidth=1.4, label=r"Stability Threshold ($\rho_{\mathrm{spec}}=1$)")
    axes[1].set_ylim(0.0, 2.15)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(fams, rotation=18, ha="right")
    axes[1].set_ylabel(r"Common-Paired Interior $\rho_{\mathrm{spec}}(J(h^*))$")
    axes[1].set_title("(b)", loc="left")
    axes[1].legend(frameon=False, loc="upper left", ncol=1)
    axes[1].grid(axis="y", alpha=0.28, linestyle="--")

    for i, (fam, bv, tv) in enumerate(zip(fams, bp_srs, trw_srs)):
        if bv > 1.0:
            axes[1].text(x[i] - w / 2, bv + 0.04, f"{bv:.2f}", ha="center", va="bottom", fontsize=9.5, color="#4a4e7c")
            axes[1].text(x[i] + w / 2, max(1.04, tv + 0.04), f"{tv:.2f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#a84300")

    fig.tight_layout(h_pad=1.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _render_a100_fig3_pareto(val_pareto: Dict[str, Any], out_path: Path) -> None:
    """2-panel publication Fig 3 from verified A100 held-out validation Pareto sweep."""
    recs = val_pareto["grid_records"]
    sel = val_pareto.get("selected_config") or {}
    bn = sel.get("selection_family") or "RB-Inspired-500"

    wt = sorted([r for r in recs if r["variant"] == "warm_trained" and r["family"] == bn and r["warm_start"]], key=lambda r: r["L_warm"])
    wt_cold = [r for r in recs if r["variant"] == "warm_trained" and r["family"] == bn and not r["warm_start"]]
    ct = sorted([r for r in recs if r["variant"] == "cold_trained" and r["family"] == bn and r["warm_start"]], key=lambda r: r["L_warm"])
    bp_c = [r for r in recs if r["variant"] == "pure_bp" and r["family"] == bn and not r["warm_start"]]

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.5))
    wt_plot = [r for r in wt if r["L_warm"] in (4, 6, 8)] + wt_cold
    ct_plot = [r for r in ct if r["L_warm"] in (4, 6, 8)] + [r for r in recs if r["variant"] == "cold_trained" and r["family"] == bn and not r["warm_start"]]

    axes[0].plot([r["raw_ms_mean"] for r in wt_plot], [r["raw_mean"] for r in wt_plot], "o-", color="#1b9e77", linewidth=2.0, markersize=7, label="Warm-Trained TRW-NCBP")
    axes[0].plot([r["raw_ms_mean"] for r in ct_plot], [r["raw_mean"] for r in ct_plot], "s--", color="#7570b3", linewidth=1.7, markersize=6.5, label="Cold-Trained TRW-NCBP")
    if bp_c:
        axes[0].axhline(bp_c[0]["raw_mean"], color="#666666", linestyle=":", linewidth=1.5, label=f"Cold Pure-BP 12L ({bp_c[0]['raw_mean']:.2f})")

    offsets = {4: (12, -30), 6: (8, 6), 8: (8, 8), 12: (-58, -15)}
    for r in wt_plot:
        lbl = f"{r['L_warm']}L (Warm)" if r["warm_start"] else "12L (Cold)"
        dx, dy = offsets.get(r["L_warm"], (6, 6))
        annotation = axes[0].annotate(
            lbl, (r["raw_ms_mean"], r["raw_mean"]), xytext=(dx, dy),
            textcoords="offset points", fontsize=10.0, color="#0f6b4f", fontweight="bold",
        )
        if r["warm_start"] and r["L_warm"] == 4:
            annotation.set_bbox(dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.8))
            annotation.set_zorder(5)

    axes[0].set_xlabel("Raw Decoding Time (ms)")
    axes[0].set_ylabel("Validation Mean Raw MIS Size")
    axes[0].set_title("(a)", loc="left")
    axes[0].set_ylim(38.6, 39.85)
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].grid(alpha=0.28, linestyle="--")

    fams = ["RGG-200", "RB-Inspired-200", "RB-Inspired-500"]
    x = np.arange(len(fams))
    w = 0.34
    def _ms(fam: str, ws: bool, L: int) -> float:
        m = [r["raw_ms_mean"] for r in recs if r["variant"] == "warm_trained" and r["family"] == fam and r["warm_start"] == ws and r["L_warm"] == L]
        return float(m[0])

    sp4 = [_ms(f, False, 12) / _ms(f, True, 4) for f in fams]
    sp6 = [_ms(f, False, 12) / _ms(f, True, 6) for f in fams]
    b1 = axes[1].bar(x - w / 2, sp4, w, label=r"$L_{\mathrm{warm}}=4$ vs Cold-12L", color="#1b9e77", edgecolor="#2b2b2b", linewidth=0.6)
    b2 = axes[1].bar(x + w / 2, sp6, w, label=r"$L_{\mathrm{warm}}=6$ vs Cold-12L", color="#386cb0", hatch="//", edgecolor="#2b2b2b", linewidth=0.6)
    axes[1].axhline(1.0, color="#666666", linestyle=":", linewidth=1.1)
    axes[1].set_ylim(0.0, 2.65)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(fams)
    axes[1].set_ylabel("Raw Latency Speedup vs. Cold-12L")
    axes[1].set_title("(b)", loc="left")
    axes[1].legend(frameon=False, loc="upper left")
    axes[1].grid(axis="y", alpha=0.28, linestyle="--")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.05, f"{v:.2f}x", ha="center", va="bottom", fontsize=10.0, fontweight="bold")

    fig.tight_layout(h_pad=1.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _render_a100_fig4_public(
    sum_sat: Dict[str, Any],
    sum_dim: Dict[str, Any],
    per_dim: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    """2-panel publication Fig 4 from verified A100 derived public stats & DIMACS certified audits."""
    sm = sum_sat["metrics"]
    dm = sum_dim["metrics"]

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.5))
    methods = [
        ("Pure-BP", [sm["bp_raw_pct_opt"]["mean"], dm["bp_raw_pct_opt"]["mean"]], "#8c96c6"),
        ("TRW-NCBP (raw)", [sm["trw_raw_pct_opt"]["mean"], dm["trw_raw_pct_opt"]["mean"]], "#1b9e77"),
        ("MS-G(K=32)", [sm["ms_k_pct_opt"]["mean"], dm["ms_k_pct_opt"]["mean"]], "#7570b3"),
        ("MS-G(Time)", [sm["ms_time_pct_opt"]["mean"], dm["ms_time_pct_opt"]["mean"]], "#e6ab02"),
        ("KaMIS (C++)", [sm["kamis_pct_opt"]["mean"], dm["kamis_pct_opt"]["mean"]], "#666666"),
    ]
    x = np.arange(2)
    w = 0.15
    for idx, (m_lbl, vals, col) in enumerate(methods):
        offs = (idx - 2) * w
        bars = axes[0].bar(x + offs, vals, w, label=m_lbl, color=col, hatch=("", "/", "\\", "xx", "..")[idx], edgecolor="#2b2b2b", linewidth=0.5)
        for bar, v in zip(bars, vals):
            axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=9.5, rotation=90)

    axes[0].set_ylim(85.0, 110.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"SATLIB ({sum_sat['n_instances']} inst.)", f"DIMACS ({sum_dim['n_instances']} inst.)"])
    axes[0].set_ylabel("Mean Approximation Ratio (% OPT)")
    axes[0].set_title("(a)", loc="left")
    axes[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.53, 1.0), ncol=3, fontsize=10.0)
    axes[0].grid(axis="y", alpha=0.28, linestyle="--")

    unstable = [
        d for d in per_dim
        if d.get("bp_audit", {}).get("status") == "ok"
        and d["bp_audit"].get("is_interior") is True
        and (d["bp_audit"].get("spectral_radius") or 0.0) > 1.02
    ]
    names = [d["instance_id"] for d in unstable]
    bp_s = [d["bp_audit"]["spectral_radius"] for d in unstable]
    trw_s = [d["trw_audit"]["spectral_radius"] for d in unstable]
    xd = np.arange(len(names))
    wd = 0.36
    axes[1].bar(xd - wd / 2, bp_s, wd, label="Pure-BP (interior)", color="#8c96c6", edgecolor="#2b2b2b", linewidth=0.6)
    axes[1].bar(xd + wd / 2, trw_s, wd, label="TRW-NCBP (interior)", color="#d95f02", hatch="//", edgecolor="#2b2b2b", linewidth=0.6)
    axes[1].axhline(1.0, color="#c0392b", linestyle="--", linewidth=1.3, label=r"Threshold ($\rho_{\mathrm{spec}}=1$)")
    axes[1].set_ylim(0.0, 2.95)
    axes[1].set_xticks(xd)
    axes[1].set_xticklabels(names, rotation=20, ha="right", fontsize=10.0)
    axes[1].set_ylabel(r"Interior $\rho_{\mathrm{spec}}(J(h^*))$")
    axes[1].set_title("(b)", loc="left")
    axes[1].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.53, 1.0), ncol=3, fontsize=9.5)
    axes[1].grid(axis="y", alpha=0.28, linestyle="--")

    fig.tight_layout(h_pad=1.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


APPROVED_A100_RELEASE_CONFIG_PATH = CODE_DIR / "approved_a100_release.json"


def load_approved_a100_release_config(config_path: Path = APPROVED_A100_RELEASE_CONFIG_PATH) -> Dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Approved A100 release lockfile missing: {config_path}")
    return load_strict_json(config_path)


def verify_approved_a100_release_inputs(
    run_dir: Path,
    derived_stats_dir: Path,
    r10_json_path: Path,
    config_path: Path = APPROVED_A100_RELEASE_CONFIG_PATH,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    ISSUE-049: Strictly bind `--data-version a100_overleaf` to the exact approved immutable inputs
    listed in `02_code/approved_a100_release.json` (source run_id & manifest SHA-256, derived_stats
    run_id & manifest SHA-256, and frozen Round 10 ablation JSON SHA-256) BEFORE creating any
    output directory or writing any file. Other valid runs must use `--data-version v2_run`.
    """
    cfg = load_approved_a100_release_config(config_path)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Approved A100 source run_dir missing: {run_dir}")
    if not derived_stats_dir.is_dir():
        raise FileNotFoundError(
            f"Approved A100 derived_stats_dir missing: {derived_stats_dir} "
            f"(expected {cfg['derived_stats_run_id']!r}; refusing to fall back to older derived releases)"
        )
    if not r10_json_path.is_file():
        raise FileNotFoundError(f"Approved Round 10 ablation JSON missing: {r10_json_path}")

    man, dman, src_man_sha, der_man_sha = verify_derived_stats_provenance(
        str(run_dir), str(derived_stats_dir), expected_source_mode="full_benchmark"
    )

    if man["run_id"] != cfg["source_run_id"] or src_man_sha.lower() != str(cfg["source_manifest_sha256"]).lower():
        raise ValueError(
            f"a100_overleaf refuses unapproved source run {man['run_id']!r} (manifest sha={src_man_sha}); "
            f"expected approved {cfg['source_run_id']!r} (sha={cfg['source_manifest_sha256']}). "
            "Use --data-version v2_run to build tables/figures for other verified runs."
        )
    if dman["run_id"] != cfg["derived_stats_run_id"] or der_man_sha.lower() != str(cfg["derived_stats_manifest_sha256"]).lower():
        raise ValueError(
            f"a100_overleaf refuses unapproved derived_stats {dman['run_id']!r} (manifest sha={der_man_sha}); "
            f"expected approved {cfg['derived_stats_run_id']!r} (sha={cfg['derived_stats_manifest_sha256']}). "
            "Use --data-version v2_run for other derived releases."
        )
    r10_sha = sha256_file(r10_json_path)
    if r10_sha.lower() != str(cfg["r10_ablation_sha256"]).lower():
        raise ValueError(
            f"a100_overleaf refuses modified/unapproved Round 10 ablation JSON {r10_json_path} "
            f"(sha={r10_sha} != approved {cfg['r10_ablation_sha256']})."
        )
    r10_abl = load_strict_json(r10_json_path)
    return man, dman, r10_abl


def _generate_a100_overleaf_pack(
    run_dir: Path,
    derived_stats_dir: Path,
    r10_json_path: Path,
    src_dir: Path,
    zip_path: Path,
    template_src_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Generate the complete 11-file A100 formal Overleaf submission package into `src_dir` + `zip_path`
    strictly from the locked inputs in `02_code/approved_a100_release.json`, verifying output path
    isolation and approved input hashes BEFORE creating any directory, and verifying LaTeX closure
    before atomically committing `zip_path`.
    """
    _assert_isolated_output_dir(src_dir, protected_dirs=[run_dir, derived_stats_dir])
    _assert_isolated_output_dir(zip_path.parent, protected_dirs=[run_dir, derived_stats_dir])

    man, dman, r10_abl = verify_approved_a100_release_inputs(run_dir, derived_stats_dir, r10_json_path)

    src_dir.mkdir(parents=True, exist_ok=True)
    if template_src_dir is not None and template_src_dir.resolve() != src_dir.resolve():
        for tex_fn in ("TRW_NCBP_Paper_Draft.tex", "TRW_NCBP_Theorems_and_Proofs.tex", "refs.bib"):
            shutil.copy2(template_src_dir / tex_fn, src_dir / tex_fn)

    per_syn = load_strict_json(run_dir / "per_instance_synthetic.json")
    summ_syn = load_strict_json(run_dir / "summary_synthetic.json")
    val_pareto = load_strict_json(run_dir / "val_pareto.json")
    per_sat = load_strict_json(run_dir / "per_instance_satlib.json")
    per_dim = load_strict_json(run_dir / "per_instance_dimacs.json")

    spec_syn = load_strict_json(derived_stats_dir / "spectral_audit_summary.json")
    spec_dim = load_strict_json(derived_stats_dir / "spectral_dimacs.json")
    spec_sat = load_strict_json(derived_stats_dir / "spectral_satlib.json")
    sum_sat = load_strict_json(derived_stats_dir / "summary_satlib.json")
    sum_dim = load_strict_json(derived_stats_dir / "summary_dimacs.json")

    run_id_tex = man["run_id"].replace("_", r"\_")
    gpu_tex = str(man["environment"].get("cuda_device_name") or "A100").replace("_", r"\_")

    # 1. tab_main_a100.tex (ISSUE-052: split into two readable full-size tables: Quality + Runtime/Spectral!)
    t1 = [
        f"% Auto-generated from approved A100 run_id={man['run_id']} + derived_stats={dman['run_id']}",
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        rf"\caption{{Main $3$-seed held-out synthetic MIS quality ($K=32$, Warm-Trained TRW-NCBP, $L_{{\mathrm{{warm}}}}=6$ frozen on held-out validation, verified \texttt{{{run_id_tex}}} on {gpu_tex}; $50$/$30$/$15$ test graphs). TRW 3-Seed reports cross-seed mean $\pm$ std across seeds $42,1024,2026$ (all sharing the same $96$-graph training pool); TRW s42 (raw/+2Opt) and all baselines use seed~$42$. Within-family Holm--Bonferroni one-sided paired Wilcoxon tests on seed~$42$ ($m=5$ baselines on $N\le 500$; $m=4$ on \textsc{{ER-1000}}) detect an advantage for raw TRW decoding over \textsc{{MS-G(Time)}} on $5/6$ families ($p_{{\mathrm{{holm}}}}\le 1.22\times 10^{{-3}}$) and do not detect an advantage on \textsc{{RGG-200}} ($p_{{\mathrm{{holm}}}}=1.00$). \textsc{{KaMIS}} ($0.5\text{{s}}$ for $N\le 300$, $1.0\text{{s}}$ for $N>300$ on CPU) is reported descriptively under the stated hardware/budget protocol; update energy, frozen-operator spectral estimates, and latencies appear in Table~\ref{{tab:runtime_spectral_a100}}.}}",
        r"\label{tab:main_a100}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Benchmark & Pure-BP & \shortstack{\textbf{TRW 3-seed}\\raw} & \shortstack{TRW s42\\raw / +2Opt} & \shortstack{MS-G\\($K$)} & \shortstack{MS-G\\(Time)} & HiGHS & KaMIS \\",
        r"\midrule",
    ]
    for fam, fd in summ_syn.items():
        m = fd["metrics"]
        ms = fd["multiseed_descriptive"]
        hi_s = f"{m['highs']['mean']:.2f}" if m["highs"]["mean"] is not None else "N/A"
        km_s = f"{m['kamis']['mean']:.2f}" if m["kamis"]["mean"] is not None else "--"
        t1.append(
            f"{fam} (${fd['n_instances']}$) & {m['bp_raw']['mean']:.2f} & "
            f"\\textbf{{{ms['cross_seed_mean']:.2f} $\\pm$ {ms['cross_seed_std']:.2f}}} & "
            f"{m['trw_raw']['mean']:.2f} / {m['trw_opt']['mean']:.2f} & "
            f"{m['ms_k']['mean']:.2f} & {m['ms_time']['mean']:.2f} & {hi_s} & {km_s} \\\\"
        )
    t1 += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        rf"\caption{{Synthetic final-layer update energy (Upd.\,E), frozen-operator interior Arnoldi Ritz spectral estimates (seed~$42$, single near-base replica, residual-verified interior fixed points $\|h^*-\mathcal{{F}}(h^*)\|_\infty \le 10^{{-6}}$, $h^*\in(-12,12)$, candidate eigenpair residual $\le 10^{{-3}}$; complete dense spectra are used for $|\vec E_{{\mathrm{{act}}}}|\le 400$ and Arnoldi Ritz estimates for $|\vec E_{{\mathrm{{act}}}}|>400$, which covers all $245$ test graphs), and mean decoding latencies (\texttt{{raw\_ms}} for Pure-BP/TRW decoding on {gpu_tex}, including CPU decimation, vs.\ CPU \textsc{{KaMIS}} under $0.5\text{{s}}$/$1.0\text{{s}}$ limits). ``Eligible / Common'' lists pairs classifiable outside the $\pm 0.02$ gray zone out of common-paired interior instances; ``Below threshold'' counts initially BP-unstable eligible graphs whose TRW Ritz estimate is $< 0.98$.}}",
        r"\label{tab:runtime_spectral_a100}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Benchmark & \shortstack{Upd.\,E\\BP$\to$TRW} & \shortstack{Paired SR est.\\BP$\to$TRW} & \shortstack{Eligible /\\common} & \shortstack{Below\\threshold} & \shortstack{Time (ms)\\BP / TRW / KaMIS} \\",
        r"\midrule",
    ]
    for fam, fd in summ_syn.items():
        rows = [r for r in per_syn if r["family"] == fam]
        sp = spec_syn["by_family"][fam]
        bp_osc = float(np.mean([r["bp_update_energy"] for r in rows]))
        trw_osc = float(np.mean([r["trw_update_energy"] for r in rows]))
        bp_ms = float(np.mean([r["bp_raw_ms"] for r in rows]))
        trw_ms = float(np.mean([r["trw_raw_ms"] for r in rows]))
        km_ms_vals = [r["kamis_ms"] for r in rows if r.get("kamis_ms") is not None]
        km_ms_s = f"{float(np.mean(km_ms_vals)):.0f}" if km_ms_vals else "--"
        osc_trw = f"\\mathbf{{{trw_osc:.3f}}}" if bp_osc > 1.0 or fam == "5-Reg-200" else f"{trw_osc:.3f}"
        bp_sr = sp["bp_sr_mean_paired_common"]
        trw_sr = sp["trw_sr_mean_paired_common"]
        sr_trw = f"\\mathbf{{{trw_sr:.2f}}}" if bp_sr > 1.0 else f"{trw_sr:.2f}"
        elig_str = f"{sp['both_certified_interior_count']} / {sp['paired_common_interior_count']}"
        stab = f"\\textbf{{{sp['stabilization_fraction']}}}" if sp["bp_unstable_total"] >= 10 else sp["stabilization_fraction"]
        t_trw = f"\\textbf{{{trw_ms:.0f}}}" if fam == "ER-1000" else f"{trw_ms:.0f}"
        t1.append(
            f"{fam} (${fd['n_instances']}$) & ${bp_osc:.2f} \\to {osc_trw}$ & "
            f"${bp_sr:.2f} \\to {sr_trw}$ & {elig_str} & {stab} & {bp_ms:.0f} / {t_trw} / {km_ms_s} \\\\"
        )
    t1 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (src_dir / "tab_main_a100.tex").write_text("\n".join(t1) + "\n", encoding="utf-8")

    # 2. tab_ablation_r10.tex (frozen Round 10 Cold-Trained controlled ablation, clearly provenance-tagged!)
    t2 = [
        "% Auto-generated by 02_code/build_paper_artifacts.py (data_version=ablation_round10_frozen)",
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Five-group controlled ablation study from the frozen Round~10 Cold-Trained protocol (NVIDIA L4, seed $42$, $L_{\mathrm{warm}}=4$ unless noted; Upd.\,E denotes final-layer update energy), evaluating the combined elite-alignment/residual/update-energy training scheme, Bethe gate, multiplicative $\rho$, Caro--Wei decimation, and Warm-Start initialization. Held-out A100 Warm-Start Pareto sweeps appear in Figure~\ref{fig:pareto_a100}.}",
        r"\label{tab:ablation_results}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Variant & \shortstack{5-Reg-200\\Size / Upd.\,E} & \shortstack{RGG-200\\Size / Upd.\,E} & \shortstack{RB-Crit-200\\Size / time} & \shortstack{RB-500\\Size / time} \\",
        r"\midrule",
    ]
    variant_table_labels = {
        "base_cold_trained_4l": r"\textbf{Base: cold-trained, 4L}",
        "ablation1_qubo": "1: QUBO loss",
        "ablation2_ungated": "2: No triangle gate",
        "ablation3_no_rho": r"3: No $\rho$",
        "ablation4_fixed_ratio": r"4: Fixed-ratio peeling (6\%)",
        "ablation5_cold_12l": "5: Cold start (12L/step)",
    }
    for v in r10_abl["variants"]:
        r5, rg, r2, r500 = v["5-Reg-200"], v["RGG-200"], v["RB-Crit-200"], v["RB-500"]
        e5 = f"\\textbf{{{r5['update_energy']:.3f}}}" if v["id"] == "base_cold_trained_4l" else f"{r5['update_energy']:.3f}"
        sg = f"\\textbf{{{rg['size']:.2f}}}" if v["id"] == "base_cold_trained_4l" else f"{rg['size']:.2f}"
        eg = f"{rg['update_energy']:.2f}" if rg["update_energy"] >= 10 else f"{rg['update_energy']:.3f}"
        s2 = f"\\textbf{{{r2['size']:.2f}}}" if v["id"] == "ablation5_cold_12l" else f"{r2['size']:.2f}"
        s500 = f"\\textbf{{{r500['size']:.2f}}}" if v["id"] in ("ablation2_ungated", "ablation5_cold_12l") else f"{r500['size']:.2f}"
        t2.append(
            f"{variant_table_labels[v['id']]} & {r5['size']:.2f} / {e5} & {sg} / {eg} & "
            f"{s2} / {r2['time_ms']:.0f}\\,ms & {s500} / {r500['time_ms']:.0f}\\,ms \\\\"
        )
    t2 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (src_dir / "tab_ablation_r10.tex").write_text("\n".join(t2) + "\n", encoding="utf-8")

    # 3. tab_public_a100.tex
    sm = sum_sat["metrics"]
    dm = sum_dim["metrics"]
    sat_trw_ms = float(np.mean([r["trw_raw_ms"] for r in per_sat]))
    sat_so = spec_sat["overall"]
    sat_bp_test = sum_sat["paired_tests"]["trw_raw_vs_bp_raw"]
    satlib_cells = []
    for metric in ("bp_raw", "trw_raw", "trw_opt", "ms_k", "ms_time", "kamis"):
        size = f"{sm[metric]['mean']:.2f}"
        pct = rf"({sm[f'{metric}_pct_opt']['mean']:.2f}\%)"
        if metric in ("trw_raw", "trw_opt"):
            size, pct = rf"\textbf{{{size}}}", rf"\textbf{{{pct}}}"
        satlib_cells.append(rf"\shortstack{{{size}\\{pct}}}")
    t3 = [
        f"% Auto-generated from approved A100 run_id={man['run_id']} + derived_stats={dman['run_id']}",
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        rf"\caption{{Zero-shot out-of-distribution generalization on SHA-256 locked external public benchmarks (seed-$42$ model trained solely on $96$ synthetic $N=160$ graphs; verified A100 run \texttt{{{run_id_tex}}}). \textsc{{SATLIB}} raw decoding reaches ${sm['trw_raw']['mean']:.2f}$ in ${sat_trw_ms:.0f}$\,ms (${sm['trw_opt']['mean']:.2f}$ with optional 2-Opt; $+0.30$ nodes over \textsc{{Pure-BP}}, one-sided paired Wilcoxon with a normal approximation, unadjusted $p={sat_bp_test['p_value']:.4f}$, within-family Holm-${sat_bp_test['holm_family_size']}$ $p_{{\mathrm{{holm}}}}={sat_bp_test['p_holm']:.4f}$); on the $10$-instance spectral audit subset, \textsc{{Pure-BP}} has ${sat_so['bp_outside_interior_count']}$ \texttt{{outside\_interior}}, ${sat_so['bp_fp_not_converged_count']}$ \texttt{{fp\_not\_converged}}, and ${sat_so['bp_interior_coverage_count']}$ interior point, while TRW has ${sat_so['trw_outside_interior_count']}/10$ \texttt{{outside\_interior}} ($0$ common-paired interior instances). \textsc{{DIMACS}} reports mean Approximation Ratio ($\%$ of proven exact OPT; descriptive $+2.25$ percentage points for raw TRW over \textsc{{Pure-BP}}, Holm-$5$ $p_{{\mathrm{{holm}}}}=1.00$); per-instance metrics appear in Appendix~\ref{{app:dimacs}}.}}",
        r"\label{tab:public_a100}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Public Benchmark & \shortstack{Known\\OPT} & Pure-BP & \textbf{TRW-NCBP} & \textbf{TRW+2Opt} & MS-G($K$) & \shortstack{MS-G\\(Time)} & \shortstack{KaMIS\\(C++)} \\",
        r"\midrule",
        r"\shortstack[l]{SATLIB\\($50$ inst., $N=1209$)} & 403.0 & "
        + " & ".join(satlib_cells) + r" \\",
        r"\addlinespace[2pt]",
        (
            rf"\shortstack[l]{{DIMACS\\($10$ inst., Avg \%OPT)}} & 100.0\% & {dm['bp_raw_pct_opt']['mean']:.2f}\% & "
            f"\\textbf{{{dm['trw_raw_pct_opt']['mean']:.2f}\\%}} & \\textbf{{{dm['trw_opt_pct_opt']['mean']:.2f}\\%}} & "
            f"{dm['ms_k_pct_opt']['mean']:.2f}\\% & {dm['ms_time_pct_opt']['mean']:.2f}\\% & {dm['kamis_pct_opt']['mean']:.2f}\\% \\\\"
        ),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (src_dir / "tab_public_a100.tex").write_text("\n".join(t3) + "\n", encoding="utf-8")

    # 4. tab_dimacs_a100.tex (ISSUE-052: split into two readable tables: Quality + Spectral/Runtime!)
    t4 = [
        f"% Auto-generated from approved A100 run_id={man['run_id']} + derived_stats={dman['run_id']}",
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        rf"\caption{{Zero-shot per-instance MIS quality on $10$ SHA-256 locked canonical \textsc{{DIMACS}} maximum-clique complements (verified A100 run \texttt{{{run_id_tex}}}, seed~$42$). \textsc{{TRW-NCBP}} recovers exact $100\%$ OPT on $4/10$ instances (\texttt{{C125.9}}, \texttt{{keller4}}, \texttt{{p\_hat300-1}}, \texttt{{p\_hat300-2}}); mean raw \%OPT is $92.69\%$ vs.\ $90.44\%$ for \textsc{{Pure-BP}} (descriptive $+2.25$ percentage points; within-family Holm-$5$ $p_{{\mathrm{{holm}}}}=1.00$). Update energy, frozen-operator Ritz spectral estimates, and latencies appear in Table~\ref{{tab:dimacs_spectral}}.}}",
        r"\label{tab:dimacs_detail}",
        r"\begin{tabular}{lrccccccc}",
        r"\toprule",
        r"Instance & $N$ & OPT & Pure-BP & \textbf{TRW} & TRW+2Opt & MS-G($K$) & MS-G(Time) & KaMIS \\",
        r"\midrule",
    ]
    for d in per_dim:
        nm = str(d["instance_id"]).replace("_", r"\_")
        trw_s = f"\\textbf{{{d['trw_raw']}}}" if d["trw_raw"] >= d["bp_raw"] and d["trw_raw"] >= d["ms_time"] else f"{d['trw_raw']}"
        opt_s = f"\\textbf{{{d['trw_opt']}}}" if d["instance_id"] in ("keller4", "p_hat300-1", "p_hat300-2", "gen200_p0.9_55") else f"{d['trw_opt']}"
        t4.append(
            f"\\texttt{{{nm}}} & {d['N']} & {d['known_opt']} & {d['bp_raw']} & {trw_s} & {opt_s} & "
            f"{d['ms_k']} & {d['ms_time']} & {d['kamis']} \\\\"
        )
    t4 += [
        r"\midrule",
        (
            f"\\textbf{{Mean \\% OPT}} & -- & \\textbf{{100.0\\%}} & {dm['bp_raw_pct_opt']['mean']:.2f}\\% & "
            f"\\textbf{{{dm['trw_raw_pct_opt']['mean']:.2f}\\%}} & \\textbf{{{dm['trw_opt_pct_opt']['mean']:.2f}\\%}} & "
            f"{dm['ms_k_pct_opt']['mean']:.2f}\\% & {dm['ms_time_pct_opt']['mean']:.2f}\\% & "
            f"{dm['kamis_pct_opt']['mean']:.2f}\\% \\\\"
        ),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{5.0pt}",
        rf"\caption{{Per-instance complement graph sizes ($N, M$), final-layer update energy (Upd.\,E), frozen-operator interior Arnoldi Ritz spectral estimates on the audited near-base replica ($\|h^*-\mathcal{{F}}(h^*)\|_\infty \le 10^{{-6}}$, $h^*\in(-12,12)$, eigenpair residual $\le 5.06\times 10^{{-7}}$), and raw \textsc{{TRW-NCBP}} decoding latency (\texttt{{raw\_ms}} on {gpu_tex}) across the $10$ canonical \textsc{{DIMACS}} instances. On all $5/5$ initially BP-unstable eligible instances ($8/10$ common-paired interior), the TRW Ritz estimate falls below $0.98$ (common-paired mean $1.44 \to 0.84$). On \texttt{{p\_hat300-2}} and \texttt{{p\_hat300-3}}, \textsc{{Pure-BP}}'s fixed point exits $(-12,12)$ (\texttt{{out}}) while TRW has an interior Ritz estimate below $0.98$.}}",
        r"\label{tab:dimacs_spectral}",
        r"\begin{tabular}{lrrccr}",
        r"\toprule",
        r"Instance & $N$ & $M$ & Upd.\,E (BP$\to$TRW) & Est.\,SR (BP$\to$TRW) & TRW Time (ms) \\",
        r"\midrule",
    ]
    for d in per_dim:
        nm = str(d["instance_id"]).replace("_", r"\_")
        m_fmt = f"{d['M']:,}"
        osc_t = f"\\mathbf{{{d['trw_update_energy']:.3f}}}" if d["instance_id"] in ("keller4", "p_hat300-1") else f"{d['trw_update_energy']:.3f}"
        ba = d["bp_audit"]
        ta = d["trw_audit"]
        bs_s = f"{ba['spectral_radius']:.2f}" if ba.get("spectral_radius") is not None else r"\text{out}"
        ts_val = ta.get("spectral_radius")
        ts_s = f"\\mathbf{{{ts_val:.2f}}}" if (ba.get("spectral_radius") is None or ba["spectral_radius"] > 1.02) and ts_val is not None else (f"{ts_val:.2f}" if ts_val is not None else r"\text{out}")
        t4.append(
            f"\\texttt{{{nm}}} & {d['N']} & {m_fmt} & "
            f"${d['bp_update_energy']:.2f} \\to {osc_t}$ & ${bs_s} \\to {ts_s}$ & {d['trw_raw_ms']:.0f} \\\\"
        )
    avg_ms = float(np.mean([d["trw_raw_ms"] for d in per_dim]))
    t4 += [
        r"\midrule",
        f"\\textbf{{Mean}} & -- & -- & -- & $1.44 \\to 0.84$ (8 paired) & {avg_ms:.0f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (src_dir / "tab_dimacs_a100.tex").write_text("\n".join(t4) + "\n", encoding="utf-8")

    # 5. All 4 Type-42 vector PDF figures
    _render_a100_fig1_osc_spectral(per_syn, summ_syn, spec_syn, src_dir / "fig_oscillation_spectral_a100.pdf")
    render_fig2_ablation(r10_abl, src_dir / "fig_ablation_comparison.pdf", submission=True)
    _render_a100_fig3_pareto(val_pareto, src_dir / "fig_warmstart_pareto_a100.pdf")
    _render_a100_fig4_public(sum_sat, sum_dim, per_dim, src_dir / "fig_public_benchmarks_a100.pdf")

    # 6. Build & verify 11-file Overleaf ZIP atomically with LaTeX closure verification
    expected_files = [
        "TRW_NCBP_Paper_Draft.tex",
        "TRW_NCBP_Theorems_and_Proofs.tex",
        "refs.bib",
        "tab_main_a100.tex",
        "tab_ablation_r10.tex",
        "tab_public_a100.tex",
        "tab_dimacs_a100.tex",
        "fig_oscillation_spectral_a100.pdf",
        "fig_ablation_comparison.pdf",
        "fig_warmstart_pareto_a100.pdf",
        "fig_public_benchmarks_a100.pdf",
    ]
    hashes = _write_verified_zip_atomic(src_dir, expected_files, zip_path)

    return {
        "source_run_id": man["run_id"],
        "derived_stats_run_id": dman["run_id"],
        "zip_path": str(zip_path),
        "zip_bytes": zip_path.stat().st_size,
        "files": hashes,
    }


def _default_a100_derived_dir() -> Path:
    cfg = load_approved_a100_release_config()
    return PROJECT_ROOT / "03_results_and_checkpoints" / "runs" / cfg["derived_stats_run_id"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build TRW-NCBP paper tables, figures, and Overleaf ZIP.")
    parser.add_argument("--data-version", choices=["a100_overleaf", "archived_r11", "v2_run"], default="a100_overleaf")
    parser.add_argument("--run-dir", type=str, default=str(PROJECT_ROOT / "03_results_and_checkpoints" / "runs" / load_approved_a100_release_config()["source_run_id"]), help="Verified v2/A100 run_id directory")
    parser.add_argument("--derived-stats-dir", type=str, default=str(_default_a100_derived_dir()), help="Verified derived_stats directory")
    parser.add_argument("--r11-json", type=str, default=str(PROJECT_ROOT / "03_results_and_checkpoints" / "results_summary_r11.json"))
    parser.add_argument("--r10-json", type=str, default=str(PROJECT_ROOT / "03_results_and_checkpoints" / "ablation_round10_frozen.json"))
    parser.add_argument("--out-dir", type=str, default="", help="Optional isolated output directory")
    args = parser.parse_args()

    configure_matplotlib()

    if args.data_version == "a100_overleaf":
        run_path = Path(args.run_dir)
        derived_p = Path(args.derived_stats_dir)
        r10_path = Path(args.r10_json)
        overleaf_src = PROJECT_ROOT / "01_paper" / "overleaf_src"
        if args.out_dir:
            out_root = Path(args.out_dir)
            _assert_isolated_output_dir(out_root, protected_dirs=[run_path, derived_p])
            src_dir = out_root / "overleaf_src"
            zip_path = out_root / "TRW_NCBP_Overleaf_A100_Clean.zip"
            tpl_dir = overleaf_src
        else:
            src_dir = overleaf_src
            zip_path = PROJECT_ROOT / "01_paper" / "TRW_NCBP_Overleaf_A100_Clean.zip"
            tpl_dir = None
        info = _generate_a100_overleaf_pack(run_path, derived_p, r10_path, src_dir, zip_path, template_src_dir=tpl_dir)
        print("Built and verified complete 11-file A100 Overleaf package:")
        for k, v in info["files"].items():
            print(f"  {k:<36} sha256={v[:16]}...")
        print(f"  ZIP: {info['zip_path']} ({info['zip_bytes']} bytes)")
        return 0

    if args.data_version == "v2_run":
        if not args.run_dir:
            raise ValueError("--run-dir is required when --data-version=v2_run")
        run_path = Path(args.run_dir)
        derived_p = Path(args.derived_stats_dir) if args.derived_stats_dir else None
        out_root = Path(args.out_dir) if args.out_dir else (PROJECT_ROOT / "01_paper" / "v2_build" / run_path.name)
        # ISSUE-043: Isolate check BEFORE any mkdir or file write!
        _assert_isolated_output_dir(out_root, protected_dirs=[run_path, derived_p])
        info = _build_from_v2_run_dir(run_path, out_root, derived_stats_dir=derived_p)
        print("Built verified v2 artifact pack:", json.dumps(info, indent=2))
        return 0

    # ISSUE-038: Historical L4 Round 11 rebuild uses its dedicated historical template directory
    # (`01_paper/archived_r11_src/`) and defaults to an isolated build directory so neither active
    # A100 `overleaf_src/` nor the frozen historical `TRW_NCBP_Overleaf_R11_Clean.zip` is overwritten.
    archived_tpl = PROJECT_ROOT / "01_paper" / "archived_r11_src"
    if not archived_tpl.is_dir():
        raise FileNotFoundError(
            f"Historical Round 11 template directory missing: {archived_tpl}. "
            "Historical L4 Overleaf package is preserved read-only at 01_paper/TRW_NCBP_Overleaf_R11_Clean.zip."
        )
    out_root = Path(args.out_dir) if args.out_dir else (PROJECT_ROOT / "01_paper" / "archived_r11_build")
    _assert_isolated_output_dir(out_root, protected_dirs=[Path(args.run_dir), Path(args.derived_stats_dir)])

    r11 = load_strict_json(Path(args.r11_json))
    r10_abl = load_strict_json(Path(args.r10_json))

    fig_dir = out_root / "overleaf_src"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for tex_fn in ("TRW_NCBP_Paper_Draft.tex", "TRW_NCBP_Theorems_and_Proofs.tex", "refs.bib"):
        shutil.copy2(archived_tpl / tex_fn, fig_dir / tex_fn)
    tables_path = out_root / "tables_round11_booktabs.tex"
    zip_path = out_root / "TRW_NCBP_Overleaf_R11_Clean.zip"

    render_fig1_osc_spectral(r11, fig_dir / "fig_oscillation_spectral_r11.pdf")
    render_fig2_ablation(r10_abl, fig_dir / "fig_ablation_comparison.pdf")
    render_fig3_pareto(r11, fig_dir / "fig_warmstart_pareto_r11.pdf")
    render_fig4_public(r11, fig_dir / "fig_public_benchmarks_r11.pdf")
    combined_tex = _generate_table_fragments_archived(r11, r10_abl, fig_dir)
    tables_path.write_text("\n".join(combined_tex) + "\n", encoding="utf-8")
    hashes = build_overleaf_zip(fig_dir, zip_path)

    print("Built and verified all 4 PDF figures, 4 \\input{} table fragments, booktabs archive, and historical R11 Overleaf ZIP:")
    for k, v in hashes.items():
        print(f"  {k:<36} sha256={v[:16]}...")
    print(f"  ZIP: {zip_path} ({zip_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
