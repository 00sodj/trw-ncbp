"""Build the independent C&OR draft and its local research deposit archive."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

from build_paper_artifacts import _write_verified_zip_atomic
from run_cor_benchmark import ROOT, RESULTS, RUN, SOURCE_RUN, sha256, verify_run_checkpoint_provenance


PAPER = ROOT / "01_paper"
DOCS = PAPER / "cor_submission"
MAIN = "TRW_NCBP_Paper_Draft.tex"


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"Expected one manuscript anchor: {old!r}")
    return text.replace(old, new, 1)


def latex_text(text: str) -> str:
    special = {"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    special.update({character: "\\" + character for character in "{}%#$&_"})
    return "".join(special.get(character, character) for character in text)


def best_satlib_profile(profile: dict, method: str) -> dict:
    return max((row for row in profile["profiles"] if row["family"] == "SATLIB" and row["method"] == method),
               key=lambda row: row["effort"])


def evidence_tex(profile: dict, structure: dict, manifest: dict, extended: dict | None = None) -> str:
    selected = {"trw": "TRW-NCBP", "pure_bp": "Pure-BP", "greedy_2opt": "MS-G+2-Opt", "pcqo_torch": "pCQO-MIS FP32"}
    maximum = {method: max(p["effort"] for p in profile["profiles"] if p["method"] == method) for method in selected}
    cells = []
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
        label = f"{selected[p['method']]} ({effort})"
        cells.append(f"{p['family']} & {label} & {feasible} & {score} & {p['median_elapsed_ms']:.0f}" + r" \\")
    correlation = []
    for family, p in structure["summary"].items():
        rho = p["spearman_transitivity_vs_quality_gain"]
        coeff = "--" if rho is None else f"${rho:.2f}$"
        correlation.append(f"{family} & {p['n']} & {p['mean_transitivity']:.3f} & ${p['mean_quality_gain_nodes']:+.2f}$ & {coeff}" + r" \\")
    sat_pair = min((p for p in profile["highest_effort_joint_deadlines"] if p["family"] == "SATLIB"),
                   key=lambda p: abs(p["budget_ms"] - 1000))
    sat_trw = best_satlib_profile(profile, "trw")
    sat_pcqo = best_satlib_profile(profile, "pcqo_torch")
    observations = (
        f"At the highest SATLIB profiles, pCQO-MIS obtained {sat_pcqo['mean_size']:.2f} nodes in a median of "
        f"{sat_pcqo['median_elapsed_ms']:.0f} ms, versus {sat_trw['mean_size']:.2f} nodes and "
        f"{sat_trw['median_elapsed_ms']:.0f} ms for TRW-NCBP. At the {sat_pair['budget_ms'] / 1000:g} s cutoff, the two methods jointly completed "
        f"{sat_pair['joint_done']}/{sat_pair['pairs']} cases. TRW-NCBP won {sat_pair['wins']}, tied {sat_pair['ties']}, "
        f"and lost {sat_pair['losses']} of those pairs. On the other two families, the transferred SATLIB settings "
        "for pCQO-MIS produced few verified candidates at the profiled efforts, limiting paired quality comparisons."
    )
    if extended:
        extended_points = {p["family"]: p for p in extended["profiles"] if p["method"] == "pcqo_torch" and p["effort"] == 250}
        sat = extended_points["SATLIB"]
        rb = extended_points["RB-Inspired-500"]
        dimacs = extended_points["DIMACS"]
        observations += (
            f" In a separate run at the authors' SATLIB work count of 250 batches, the local FP32 implementation "
            f"averaged {sat['mean_size']:.2f} nodes on {sat['feasible']}/{sat['attempts']} SATLIB cases "
            f"(median {sat['median_elapsed_ms']:.0f} ms). It returned verified candidates on "
            f"{rb['feasible']}/{rb['attempts']} RB-Inspired-500 and {dimacs['feasible']}/{dimacs['attempts']} DIMACS cases. "
            "These are transferred settings on the latter two suites."
        )
    agreement = [row for row in profile.get("archived_a100_raw_k32", []) if row["method"] == "trw"]
    if agreement:
        matched = sum(row["exact_size_matches"] for row in agreement)
        total = sum(row["instances"] for row in agreement)
        observations += (f" The seed-42 raw 32-replica TRW-NCBP solution sizes matched the archival A100 results "
                         f"on {matched}/{total} individual instances using the same checkpoint and decoding seed.")
        if matched < total:
            largest = max(row["max_abs_size_difference"] for row in agreement)
            observations += f" The largest absolute difference was {largest} nodes."
        pairs = {(row["family"], row["method"]): row for row in profile["archived_a100_raw_k32"]}
        sat = pairs.get(("SATLIB", "trw"))
        rb = pairs.get(("RB-Inspired-500", "trw"))
        rb_bp = pairs.get(("RB-Inspired-500", "pure_bp"))
        if sat and rb and rb_bp:
            observations += (
                f" On SATLIB, the TRW-NCBP mean was {sat['observed_mean']:.2f} on the new GPU and "
                f"{sat['archived_mean']:.2f} on A100. On RB-Inspired-500, the mean difference versus Pure-BP was "
                f"${rb['observed_mean'] - rb_bp['observed_mean']:+.2f}$ nodes in the new run and "
                f"${rb['archived_mean'] - rb_bp['archived_mean']:+.2f}$ nodes on A100. "
                "The public and structural tables retain the A100 measurements."
            )
    gpu = latex_text(manifest["gpu"])
    figure_note = " Stars identify the separate 250-batch pCQO-MIS run." if extended else ""
    return r"""\subsection{Single-machine comparison and structure analysis}
We ran a separate fixed-effort study on all 30 RB-Inspired-500, 50 SATLIB, and 10 DIMACS test instances, matching their edge-set hashes to the archived experiment. TRW-NCBP used the approved A100 checkpoint for seed~""" + str(manifest["model_seed"]) + r""", and the primary repeat used the archived decoding seed. TRW-NCBP and Pure-BP used raw decoding at 8 or 32 replicas. CPU multi-start greedy used 8 or 32 starts with local search. We also evaluated a PyTorch FP32 implementation of the projected-momentum method of \citet{alkhouri2025pcqo}, using 1, 8, or 32 batches of 30 updates with 256 parallel starts per batch. We used their SATLIB settings throughout, including for out-of-domain graphs. This study compares the local implementation; the original C++/FP16 timings are hardware- and implementation-specific.

The three tensor-based methods ran on the GPU reported as """ + gpu + r""". Wall-clock time includes per-instance conversion, device transfers, solving, and final candidate verification, with device synchronization. The final verifier reuses the solver's adjacency where available. Common graph parsing and one-time model loading are outside that boundary. Table~\ref{tab:cor-profiles} reports the highest effort in the short-profile grid. Figure~\ref{fig:cor-quality-time} shows quality points only for configurations with 100\% verified-candidate coverage in the upper row and coverage for all configurations in the lower row. The research archive retains all attempted solutions and coverage at each preset deadline. Deadline quality is paired on instances where both profiles completed. These measurements are descriptive for this hardware and seed.

""" + observations + r"""

\begin{table}[tbp]
\centering\footnotesize
\caption{Highest effort in the short-profile grid of the separate single-machine comparison. Latency is the median across all attempts in milliseconds. $^{\dagger}$ marks incomplete coverage. A reported mean in those rows is conditional on the verified candidates and is not directly comparable to full-coverage means. A dash denotes no verified candidate.}
\label{tab:cor-profiles}
\begin{tabular}{llrrr}
\toprule
Benchmark & Profile & Feasible & Mean size & Median ms \\
\midrule
""" + "\n".join(cells) + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth,height=0.53\textheight,keepaspectratio]{fig_cor_quality_time.pdf}
\caption{Quality, elapsed time, and verified-candidate coverage on the three common test families. Upper panels display mean independent-set size only at full coverage. Lower panels show the verified-candidate fraction for every profile.""" + figure_note + r"""}
\label{fig:cor-quality-time}
\end{figure}

As an exploratory check on the existing synthetic solvers, Table~\ref{tab:cor-structure} compares graph transitivity with the seed-42 raw quality difference between TRW-NCBP and Pure-BP within each family. Transitivity is three times the triangle count divided by the number of connected triples. The observed correlations vary in sign across families. The evidence supports the spectral diagnostics in their audited domain and leaves open whether higher transitivity predicts larger independent sets under the neural correction.

\begin{table}[tbp]
\centering\footnotesize
\caption{Within-family association between transitivity and the raw TRW-NCBP minus Pure-BP size difference on archived synthetic test graphs. Rank correlation is undefined for constant inputs.}
\label{tab:cor-structure}
\begin{tabular}{lrrrr}
\toprule
Family & Graphs & Mean transitivity & Mean gain & Spearman correlation \\
\midrule
""" + "\n".join(correlation) + r"""
\bottomrule
\end{tabular}
\end{table}
"""


def build_source(destination: Path, profile: dict, structure: dict, manifest: dict, figure: Path,
                 repository_url: str | None, extended: dict | None, postal_address: str | None, ai_tools: str) -> Path:
    src = destination / "overleaf_src"
    shutil.copytree(PAPER / "overleaf_src", src)
    shutil.copyfile(figure, src / "fig_cor_quality_time.pdf")
    draft = src / MAIN
    text = draft.read_text(encoding="utf-8")
    if postal_address:
        if not postal_address.isascii() or any(c in postal_address for c in "\\{}%#$^&~_\r\n"):
            raise ValueError("Use one plain-text English line for the postal address")
        address_lines = postal_address.replace(", Chengdu,", "," + r"\\" + "\nChengdu,", 1)
        text = replace_once(text, "University of Electronic Science and Technology of China (UESTC), Chengdu, China",
                            "University of Electronic Science and Technology of China (UESTC)" + "\\\\\n" + address_lines)
    sat_trw = best_satlib_profile(profile, "trw")
    sat_pcqo = best_satlib_profile(profile, "pcqo_torch")
    sat_finding = ""
    if (sat_pcqo["feasible"] == sat_pcqo["attempts"] and sat_trw["feasible"] == sat_trw["attempts"]
            and sat_pcqo["mean_size"] > sat_trw["mean_size"] and sat_pcqo["median_elapsed_ms"] < sat_trw["median_elapsed_ms"]):
        sat_finding = " The tested pCQO-MIS profile on SATLIB returned larger sets at lower median latency."
    text = replace_once(text, "On 1,000-node Erd\\H{o}s--R\\'enyi graphs, mean solution sizes are 316.80 for TRW-NCBP and 315.87 for the processor-based KaMIS baseline, with mean decoding times of 377 and 1,229 milliseconds under the recorded hardware and budget protocol.",
                        "A separate single-machine comparison on 90 graphs uses the same A100 checkpoint and reports elapsed time, solution quality, and verified-candidate coverage against a PyTorch implementation of pCQO-MIS." + sat_finding)
    text = replace_once(text, r"\section{Conclusion and Limitations}", r"\input{cor_evidence.tex}" + "\n\n" + r"\section{Conclusion and Limitations}")
    text = replace_once(text, r"\paragraph{Limitations and Future Work.}",
                        r"""The single-machine comparison with the approved A100 weights documents the SATLIB quality--latency trade-off against the FP32 pCQO-MIS implementation and the limited coverage of the transferred SATLIB settings on RB-Inspired-500 and DIMACS (Table~\ref{tab:cor-profiles} and Figure~\ref{fig:cor-quality-time}).""" + sat_finding + r""" The exploratory within-family correlations varied in sign (Table~\ref{tab:cor-structure}). These results leave the predictive value of transitivity for solution-quality gains open.

\paragraph{Limitations and Future Work.}""")
    first = text.index(r"\paragraph{Data Availability.}")
    last = text.index(r"\paragraph{Funding.}", first)
    if repository_url:
        if not repository_url.startswith("https://") or any(c in repository_url for c in "{}\r\n "):
            raise ValueError("Supply a public HTTPS repository URL without whitespace or braces")
        availability = rf"The project research archive is available at \url{{{repository_url}}}."
    else:
        availability = "The project research archive is prepared for repository deposit. The repository link is pending in this pre-submission version."
    text = text[:first] + rf"""\paragraph{{Data and Code Availability.}} {availability} It includes the source code, model checkpoints, per-instance solutions and timings for the single-machine comparison, and records associated with the archival A100 and L4 results. The archival A100 validation records contain aggregate grid results and the selected configuration; per-graph records from that validation sweep are unavailable. L4 retains independent per-graph validation records. Public benchmark originals and third-party solvers are obtained from their providers under their respective terms. The supplied manifest records instance identities and file checksums.

""" + text[last:]
    text = replace_once(text, r"\paragraph{AI-Assisted Preparation.} OpenAI Codex assisted with manuscript revisions, software checks, and preparation of the reproducibility archive.",
                        r"""\section*{CRediT authorship contribution statement}
Zihan Yin: Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Writing -- original draft, Writing -- review \& editing.

\section*{Declaration of generative AI and AI-assisted technologies in the manuscript preparation process}
""" + f"During the preparation of this work, the author used {latex_text(ai_tools)} to assist with manuscript revisions, software checks, and preparation of the reproducibility archive. " +
                        "After using this tool, the author reviewed and edited the content as needed and takes full responsibility for the content of the published article.")
    text = replace_once(text, r"\appendix", r"""\appendix
\setcounter{table}{0}
\renewcommand{\thetable}{A.\arabic{table}}
\renewcommand{\theHtable}{appendix.\arabic{table}}""")
    draft.write_text(text, encoding="utf-8")
    (src / "cor_evidence.tex").write_text(evidence_tex(profile, structure, manifest, extended), encoding="utf-8")
    with (src / "refs.bib").open("a", encoding="utf-8") as stream:
        stream.write(r"""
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
""")
    source = destination / "TRW_NCBP_COR_Source.zip"
    _write_verified_zip_atomic(src, sorted(p.name for p in src.iterdir() if p.is_file()), source)
    return source


def render_profiles(destination: Path, profile: dict, extended: dict | None) -> Path:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    labels = {"trw": ("TRW-NCBP", "#16745e", "o"), "pure_bp": ("Pure-BP", "#625893", "s"),
              "greedy_2opt": ("MS-G+2-Opt", "#525252", "^"), "pcqo_torch": ("pCQO-MIS (FP32)", "#ac581c", "D")}
    figure = Figure(figsize=(7.2, 4.45), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 3, sharex="col")
    for column, family in enumerate(("RB-Inspired-500", "SATLIB", "DIMACS")):
        quality, coverage = axes[:, column]
        quality.set_title(family)
        for method, (label, color, marker) in labels.items():
            points = sorted((p for p in profile["profiles"] if p["family"] == family and p["method"] == method),
                            key=lambda p: p["effort"])
            quality.plot([p["median_elapsed_ms"] for p in points],
                         [p["mean_size"] if p["feasible"] == p["attempts"] else None for p in points],
                         marker=marker, color=color, label=label)
            coverage.plot([p["median_elapsed_ms"] for p in points],
                          [p["feasible"] / p["attempts"] for p in points], marker=marker, color=color)
        if extended:
            point = next(p for p in extended["profiles"] if p["family"] == family and p["method"] == "pcqo_torch")
            x = point["median_elapsed_ms"]
            coverage.plot(x, point["feasible"] / point["attempts"], marker="*", color="#ac581c", linestyle="None", markersize=9)
            if point["feasible"] == point["attempts"]:
                quality.plot(x, point["mean_size"], marker="*", color="#ac581c", linestyle="None", markersize=9)
        coverage.set_xlabel("Median time (ms)")
        coverage.set_ylim(-0.05, 1.05)
        for axis in (quality, coverage):
            axis.set_xscale("log")
            axis.grid(alpha=0.25, linestyle="--")
    axes[0, 0].set_ylabel("Mean MIS size")
    axes[1, 0].set_ylabel("Verified fraction")
    handles, names = axes[0, 0].get_legend_handles_labels()
    if extended:
        from matplotlib.lines import Line2D
        handles.append(Line2D([], [], marker="*", linestyle="None", color="#ac581c", markersize=9))
        names.append("pCQO 250 batches (separate run)")
    figure.legend(handles, names, loc="outside upper center", ncol=3, frameon=False, fontsize=9)
    path = destination / "TRW_NCBP_COR_Quality_Time.pdf"
    figure.savefig(path, bbox_inches="tight")
    return path


def deposit_readme(repository_url: str | None) -> bytes:
    draft_sentence = "Its repository link remains pending until deposit."
    published_sentence = "Its public repository record is available at "
    readme = (DOCS / "RESEARCH_DATA_README.md").read_text(encoding="utf-8")
    sentence = f"{published_sentence}{repository_url}." if repository_url else draft_sentence
    readme, count = re.subn(
        rf"{re.escape(draft_sentence)}|{re.escape(published_sentence)}https://[^\s]+\.",
        lambda _: sentence,
        readme,
    )
    if count != 1:
        raise ValueError("Expected one repository-record sentence in the research README")
    return readme.encode("utf-8")


def build_deposit(destination: Path, run: Path, profile_path: Path, structure_path: Path,
                  extended_run: Path | None, extended_summary: Path | None, repository_url: str | None) -> Path:
    files = {"LICENSE": ROOT / "LICENSE"}
    for directory in (ROOT / "02_code", RESULTS):
        files.update((path.relative_to(ROOT).as_posix(), path) for path in directory.rglob("*")
                     if path.is_file() and "__pycache__" not in path.parts and path.suffix not in (".pyc", ".tmp"))
    for path in (profile_path, structure_path, *(run / name for name in ("manifest.json", "observations.json", "budget_summary.json"))):
        files[f"05_cor_experiments/{run.name}/{path.name}"] = path
    if extended_run is not None and extended_summary is not None:
        for path in (extended_summary, *(extended_run / name for name in ("manifest.json", "observations.json", "budget_summary.json"))):
            files[f"05_cor_experiments/{extended_run.name}/{path.name}"] = path
    for name in ("TRW_NCBP_COR_Source.zip", "TRW_NCBP_COR_Quality_Time.pdf"):
        files[f"01_paper/cor_submission/{name}"] = destination / name
    for directory in ("overleaf_src", "archived_r11_src"):
        files.update((f"01_paper/{directory}/{path.name}", path) for path in (PAPER / directory).iterdir() if path.is_file())
    for name in ("TRW_NCBP_Overleaf_R11_Clean.zip", "TRW_NCBP_Overleaf_A100_Clean.zip"):
        files[f"01_paper/{name}"] = PAPER / name
    readme = deposit_readme(repository_url)
    checksums = {name: sha256(path) for name, path in files.items()}
    checksums["README.md"] = hashlib.sha256(readme).hexdigest()
    deposit = destination / "TRW_NCBP_COR_Research_Data.zip"
    with ZipFile(deposit, "x", compression=ZIP_DEFLATED) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, name)
        archive.writestr("README.md", readme)
        archive.writestr("SHA256SUMS.json", json.dumps(checksums, indent=2, sort_keys=True) + "\n")
    with ZipFile(deposit) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(checksums) + 1:
            raise ValueError("Research archive integrity check failed")
    return deposit


def load_submission_summary(run: Path, summary: Path) -> tuple[dict, dict]:
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["pilot"] or manifest["instances"] != 90 or manifest["device"] != "cuda":
        raise ValueError("The draft requires a complete 90-instance CUDA run")
    if not isinstance(manifest.get("gpu"), str) or not manifest["gpu"].strip():
        raise ValueError("The CUDA manifest must identify the GPU")
    verify_run_checkpoint_provenance(manifest)
    for name in ("observations.json", "budget_summary.json"):
        if sha256(run / name) != manifest["artifacts_sha256"][name]:
            raise ValueError(f"Run artifact SHA-256 mismatch: {name}")
    profile = json.loads(summary.read_text(encoding="utf-8"))
    if profile["run_manifest_sha256"] != sha256(manifest_path):
        raise ValueError("Summary and run provenance differ")
    return manifest, profile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--extended-run", type=Path)
    parser.add_argument("--extended-summary", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repository-url", help="Repository URL or reserved DOI for the submission artifacts")
    parser.add_argument("--postal-address", help="Author-confirmed English institutional address and postal code")
    parser.add_argument("--ai-tools", default="OpenAI Codex", help="Author-confirmed tool name in the disclosure")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(RESULTS.resolve()):
        parser.error("output must be outside the historical results directory")
    if bool(args.extended_run) != bool(args.extended_summary):
        parser.error("supply both the extended run and its verified summary")
    if not args.ai_tools.strip() or any(character in args.ai_tools for character in "\r\n"):
        parser.error("provide the AI disclosure tool name on one line")
    manifest, profile = load_submission_summary(args.run, args.summary)
    extended = None
    if args.extended_run:
        if args.extended_run.name == args.run.name:
            parser.error("use distinct directory names for the primary and extended runs")
        extended_manifest, extended = load_submission_summary(args.extended_run, args.extended_summary)
        if extended_manifest["checkpoint_sha256"] != manifest["checkpoint_sha256"]:
            parser.error("primary and extended runs must use the same A100 checkpoint")
    structure = json.loads(args.structure.read_text(encoding="utf-8"))
    if structure["source_run"] != SOURCE_RUN or structure["source_sha256"] != sha256(RUN / "per_instance_synthetic.json"):
        parser.error("structure summary does not match the approved A100 synthetic results")
    args.output.mkdir(parents=True, exist_ok=False)
    figure = render_profiles(args.output, profile, extended)
    source = build_source(args.output, profile, structure, manifest, figure, args.repository_url,
                          extended, args.postal_address, args.ai_tools.strip())
    deposit = build_deposit(args.output, args.run, args.summary, args.structure, args.extended_run,
                            args.extended_summary, args.repository_url)
    for path in (source, deposit):
        print(f"{sha256(path)}  {path.name}")


if __name__ == "__main__":
    main()
