# Tree-Reweighted Neural Cavity Belief Propagation with Caro–Wei Adaptive Decimation for Maximum Independent Set

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24868287.svg)](https://doi.org/10.5281/zenodo.24868287)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Self-contained solver codebase, trained model checkpoints, archived A100 / L4 / RTX 4070 benchmark, mechanism-ablation, and external-baseline records, and LaTeX source bundle accompanying the manuscript:

> **Tree-Reweighted Neural Cavity Belief Propagation with Caro–Wei Adaptive Decimation for Maximum Independent Set**  
> **Author:** Zihan Yin (University of Electronic Science and Technology of China)  
> *Submitted to Neurocomputing (v3.0.0; archival concept DOI covers v1 and v2 releases)*  
> **Archival Research Data (Zenodo Concept DOI — latest v3.0.0):** `https://doi.org/10.5281/zenodo.24868287` (`10.5281/zenodo.24868288` for v1; `10.5281/zenodo.24996938` for v2)

![TRW-NCBP Graphical Abstract](01_paper/neurocomputing_submission/TRW_NCBP_Neurocomputing_Graphical_Abstract.png)

---

## 1. Summary of Verified Results

1. **Triangle-Gated Cavity Message Passing & Local Contraction Guarantee**:
   - **TRW-NCBP** weights directed cavity messages through a learned triangle gate paired with parallel replicas (`K = 32`), exact low-degree reductions (`deg <= 1`), and Caro–Wei adaptive decimation, trained self-supervised on `96` small synthetic graphs (`N = 160`) without external exact-solver labels.
   - Under matched initialization and clipping, the structural triangle gate preserves the exact trajectory of clipped, damped belief propagation (`Pure-BP`) on triangle-free graphs (Theorem 1).
   - A sufficient local contraction condition is proved for the frozen-parameter update operator at a uniform interior fixed point of an isolated clique (Theorem 2).
2. **Held-Out Synthetic MIS Quality & Spectral Stability Audit (NVIDIA A100-SXM4-40GB, `run_20261205_032131_02b77e03`)**:
   - Three model seeds (`42`, `1024`, `2026`) share a `96`-graph synthetic training pool (`N = 160`) and are evaluated on `245` disjoint held-out test graphs across six families (`ER-200`, `5-Reg-200`, `RGG-200`, `RB-Inspired-200`, `RB-Inspired-500`, `ER-1000`).
   - Mean independent-set size exceeds equal-budget multi-start greedy with 2-Opt (`MS-G(K)`) on all `6/6` families, and seed-42 within-family Holm–Bonferroni one-sided paired Wilcoxon tests detect an advantage over wall-clock-matched `MS-G(Time)` on `5/6` families (`p_holm <= 1.22e-3`; `RGG-200`: `p_holm = 1.00`), while remaining close to `Pure-BP` on synthetic means and below C++ `KaMIS`.
   - Step-0 frozen-operator Arnoldi Ritz spectral radius estimates fall below `0.98` for all **`131/131`** eligible synthetic instances and **`5/5`** eligible public clique-complement instances initially classified as unstable under `Pure-BP`.
3. **Zero-Shot Out-of-Distribution Public Generalization (SHA-256 Locked Benchmarks)**:
   - Without retraining, the seed-42 A100 checkpoint reaches **`98.94%`** of the known optimum on **SATLIB** (`398.74 / 403.0` raw; `398.78` / `98.95%` with optional 2-Opt across `50` instances, `N = 1209`) and **`92.69%`** mean approximation ratio on **DIMACS** maximum-clique complements (`92.87%` with optional 2-Opt across `10` instances, vs. `90.44%` for `Pure-BP`).
4. **Same-Budget 305-Graph Mechanism Ablation (RTX 4070 Laptop GPU, `05_asoc_experiments/rtx4070_mechanism_ablation_a100_seed42/`)**:
   - Paired evaluation across `305` graphs (`245` synthetic + `50` SATLIB + `10` DIMACS; `1,220` verified runs, `100%` feasible coverage) separates joint learned neural corrections (`TRW-Full`) from unlearned fixed decay (`Fixed-TRW-BP`, `gamma = 0.425`) and fixed `6%` peeling (`TRW-Fixed-Peel`):
     - **Learned vs. Fixed Reweighting**: `Fixed-TRW-BP` stabilizes `51/136` `Pure-BP`-unstable step-0 maps and loses `-0.46` nodes overall vs. `Pure-BP` (`p = 2.77e-15`); learned `TRW-Full` stabilizes **`136/136`** unstable maps (`max Ritz estimate = 0.976`) and improves by **`+0.40`** nodes over `Fixed-TRW-BP` (`p = 8.02e-9`), while staying close to `Pure-BP` overall (`-0.06` nodes, `p = 0.069`).
     - **Adaptive Caro–Wei vs. Fixed Peeling**: Replacing Caro–Wei adaptive decimation with fixed `6%` peeling drops mean size to `114.30`; `TRW-Full` gains **`+0.96`** nodes overall (`p = 1.44e-24`) and **`+1.65`** nodes on the `136` `Pure-BP`-unstable graphs (`p = 2.78e-16`).
5. **Single-Machine External GPU Baselines (RTX 4070 Laptop GPU, 90 Instances, `05_neurocomputing_experiments/rtx4070_external_baselines/` & `05_cor_experiments/`)**:
   - **vs. X²GNN (ICLR 2025, official `rb200-300.pt` & `er750.pt` checkpoints, `360/360` verified feasible)**: On **SATLIB**, `TRW-NCBP` (`398.60` in `515 ms`) beats `rb200-300` at `8x64` (`396.58` in `470 ms`; `+2.02` nodes) and matches `8x256` (`398.52` in `2,507 ms`) at **`4.9x` lower median latency**, while avoiding the severe out-of-distribution drop of `er750` (`330.90`/`326.62` on SATLIB, `33.13`/`32.93` on RB-Inspired-500, `82.41%`/`78.49%` on DIMACS). On **RB-Inspired-500** and **DIMACS**, the RB-trained `rb200-300` checkpoint ties or surpasses `TRW-NCBP` (`39.00`/`39.90` vs. `38.90`; `93.52%`/`93.92%` vs. `92.69%`, at `2.0x–11.0x` higher latency on DIMACS).
   - **vs. pCQO-MIS (ICML 2025, FP32 PyTorch)**: With its published SATLIB settings, `pCQO-MIS` leads on **SATLIB** (`399.64` in `155 ms` at `32` batches; `402.60` in `1,075 ms` at `250` batches) but drops to `0/30` (RB-Inspired-500) and `1/10` (`4/10` at `250` batches, DIMACS) verified coverage when transferred unchanged. Switching to the official Appendix E.1 DIMACS configuration restores `100%` coverage and achieves **`97.26%` OPT in `1 s`** (`27.80`) and **`99.55%` OPT in `30 s`** (`28.40`, exact OPT on `9/10`) on **DIMACS**, whereas on **RB-Inspired-500** fixed-effort `TRW-NCBP` (`K=32`, median `1,080 ms`) leads `pCQO-MIS` (`1 s` internal batch budget, median `1,025 ms`) by **`+1.37` nodes** (`38.90` vs. `37.53`, `27W / 3T / 0L`).

---

## 2. Repository Layout

```text
trw-ncbp/
├── README.md                                  # Project overview, reproduction guide, and citation
├── LICENSE                                    # MIT License for source code in this repository
├── CITATION.cff                               # Citation File Format 1.2.0 metadata (v3.0.0)
├── SHA256SUMS.json                            # Zenodo v3 (10.5281/zenodo.24868287) SHA-256 manifest
├── .gitattributes                             # Exact-byte EOL preservation (`* -text`) for checksum parity
├── .gitignore                                 # Local environment, cache, and build ignores
├── 01_paper/
│   ├── neurocomputing_submission/             # Neurocomputing elsarticle submission package (public archive)
│   │   ├── TRW_NCBP_Neurocomputing_Source.zip # Neurocomputing LaTeX source bundle (text, tables, figs, refs.bib)
│   │   ├── TRW_NCBP_Neurocomputing_Graphical_Abstract.png # 2400x960 (300 DPI) Graphical Abstract
│   │   ├── TRW_NCBP_Neurocomputing_Mechanism_Ablation.pdf # Standalone Fig. 4 (305-graph mechanism ablation)
│   │   ├── TRW_NCBP_Neurocomputing_External_Baselines.pdf # Standalone Fig. 5 (90-graph external baselines)
│   │   └── Highlights.txt                     # 5 Neurocomputing Highlights bullets (<= 85 chars each)
│   ├── asoc_submission/                       # Historical v2 ASOC submission public archive
│   ├── cor_submission/                        # Historical v1 C&OR LaTeX source bundle & Fig. 5
│   ├── overleaf_src/                          # Base LaTeX template, A100 tables, and vector figures
│   ├── archived_r11_src/                      # Historical Round 11 LaTeX sources
│   ├── TRW_NCBP_Overleaf_A100_Clean.zip       # Frozen A100 Overleaf archive
│   └── TRW_NCBP_Overleaf_R11_Clean.zip        # Frozen Round 11 Overleaf archive
├── 02_code/
│   ├── trw_ncbp/                              # Core Python package (model, solvers, spectral, benchmarks)
│   │   ├── model.py                           # Triangle-gated TRW-NCBP operator + fixed_rho_gamma ablation
│   │   ├── solvers.py                         # Parallel replica decoding, reductions & Caro-Wei peeling
│   │   ├── cor_baselines.py                   # PyTorch FP32 pCQO-MIS (SATLIB cfg) & multi-start greedy
│   │   ├── external_baselines.py              # Pure-PyTorch X2GNN (ICLR 2025) & pCQO-MIS (DIMACS App. E.1)
│   │   ├── spectral.py                        # Frozen-map Arnoldi spectral stability diagnostics
│   │   ├── graphs.py / benchmarks.py          # Synthetic generators & SHA-256 public benchmark loaders
│   │   ├── training.py / pipeline.py          # Self-supervised training & experiment orchestration
│   │   ├── reporting.py / types.py            # Statistical testing, LaTeX tables & schema definitions
│   │   └── manifests/
│   │       └── canonical_public_manifest.json # SHA-256 locked manifest for 50 SATLIB + 10 DIMACS graphs
│   ├── run_smoke.py                           # Offline CPU smoke test (loads checkpoints & runs mini-pipeline)
│   ├── run_neurocomputing_baselines.py        # 90-graph RTX 4070 X2GNN & pCQO-MIS (App. E.1) runner
│   ├── build_neurocomputing_submission.py     # Neurocomputing elsarticle manuscript, Highlights & ZIP builder
│   ├── neurocomputing_tex_parts.py            # Verified 31-entry BibTeX & publication Matplotlib figure renderers
│   ├── run_asoc_ablation.py                   # 305-graph x 4-config mechanism ablation runner & plotter
│   ├── run_cor_benchmark.py                   # Single-machine fixed-effort & budget comparison runner
│   ├── summarize_cor_benchmark.py             # Paired summary & A100 agreement verifier
│   ├── analyze_cor_structure.py               # Exploratory within-family transitivity correlation script
│   ├── render_asoc_graphical_abstract.py      # Historical v2 Graphical Abstract renderer
│   ├── build_asoc_submission.py               # Historical v2 ASOC submission packager
│   ├── build_paper_artifacts.py               # Deterministic table, figure, and source ZIP builder
│   ├── build_cor_submission.py                # Historical v1 C&OR submission packager
│   ├── derive_stats_release.py                # Verified statistical post-processing & Holm-Bonferroni tests
│   ├── approved_a100_release.json             # Locked provenance pointer to approved A100 run
│   ├── tests/
│   │   ├── test_external_baselines.py         # 4-case X2GNN parity & pCQO-MIS App. E.1 deadline unit tests
│   │   ├── test_all_issues.py                 # 34-case end-to-end regression & provenance test suite
│   │   ├── test_asoc_ablation.py              # 5-case mechanism-ablation & fixed_rho_gamma unit tests
│   │   └── test_cor_benchmark.py              # 7-case pCQO-MIS, checkpoint-hash & runner unit tests
│   ├── requirements-cpu.txt                   # Minimal CPU verification dependencies
│   ├── requirements-gpu-colab.txt             # Colab GPU dependencies
│   ├── requirements-a100-snapshot.txt         # Exact A100 environment package snapshot
│   └── TRW_NCBP_Round11_Colab.ipynb           # Full A100 / L4 Colab experiment notebook
├── 03_results_and_checkpoints/
│   ├── runs/
│   │   ├── run_20261205_032131_02b77e03/      # Approved NVIDIA A100 main run (weights, per-instance JSON)
│   │   ├── derived_stats_v4_run_20261205_032131_02b77e03/ # Verified A100 derived statistics
│   │   ├── run_20261205_044221_5db91aaf/      # Independent NVIDIA L4 aligned reproduction
│   │   └── derived_stats_v4_run_20261205_044221_5db91aaf/ # Verified L4 derived statistics
│   ├── checkpoints/                           # Archived Round 11 weights (for regression/legacy checks)
│   └── ablation_round10_frozen.json           # Historical L4 cold-trained component ablation
├── 05_asoc_experiments/
│   └── rtx4070_mechanism_ablation_a100_seed42/ # 305-graph mechanism ablation + stratified summary & figure
├── 05_cor_experiments/
│   ├── rtx4070_full_a100_seed42/              # 90-instance single-machine comparison (A100 seed-42)
│   └── rtx4070_pcqo_extended_a100_seed42/     # 250-batch extended pCQO-MIS comparison on same 90 graphs
└── 05_neurocomputing_experiments/
    └── rtx4070_external_baselines/            # 90-instance X2GNN (ICLR 2025) & pCQO-MIS (DIMACS App. E.1)
```

---

## 3. System Requirements

- **CPU Verification & Artifact Checks**: Python `>= 3.10` (tested on Python `3.12` / `3.13` and Python `3.10`), plus `02_code/requirements-cpu.txt`. Runs fully offline after installation.
- **GPU Benchmark & Ablation Reproduction**: CUDA-enabled PyTorch (tested on NVIDIA GeForce RTX 4070 Laptop GPU with PyTorch `2.6.0+cu124` and NVIDIA A100-SXM4-40GB; exact A100 snapshot in `02_code/requirements-a100-snapshot.txt`).
- **External Public Datasets & Checkpoints**: Original SATLIB (`CBS_k3_n100_m403_b10`, `50` instances), DIMACS (`10` clique instances), and pretrained X²GNN checkpoints (`rb200-300.pt`, `er750.pt` from `utkuumur/X2GNN`) are obtained separately under their upstream licenses and verified via SHA-256 checksums.

---

## 4. One-Command Reproduction Guide

Run all commands from the repository root (`trw-ncbp/`). Setting `PYTHONDONTWRITEBYTECODE=1` and `python -B` keeps the working tree clean.

### Step A: Verify Archive Integrity & Run Unit Verification Suite

**Linux / macOS (bash):**
```bash
export PYTHONDONTWRITEBYTECODE=1
python3 -B -c "import hashlib, json; s=json.load(open('SHA256SUMS.json')); bad=[k for k,v in s.items() if hashlib.sha256(open(k,'rb').read()).hexdigest()!=v]; assert not bad, bad; print(f'Verified {len(s)}/{len(s)} frozen Zenodo v3 artifacts')"

python3 -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -r 02_code/requirements-cpu.txt
python3 -B 02_code/run_smoke.py
python3 -B -m unittest 02_code/tests/test_external_baselines.py 02_code/tests/test_asoc_ablation.py 02_code/tests/test_cor_benchmark.py
python3 -B 02_code/tests/test_all_issues.py
```

**Windows (PowerShell):**
```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
python -B -c "import hashlib, json; s=json.load(open('SHA256SUMS.json')); bad=[k for k,v in s.items() if hashlib.sha256(open(k,'rb').read()).hexdigest()!=v]; assert not bad, bad; print(f'Verified {len(s)}/{len(s)} frozen Zenodo v3 artifacts')"

python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r 02_code/requirements-cpu.txt
python -B 02_code/run_smoke.py
python -B -m unittest 02_code/tests/test_external_baselines.py 02_code/tests/test_asoc_ablation.py 02_code/tests/test_cor_benchmark.py
python -B 02_code/tests/test_all_issues.py
```

> **Checksum Note:** `SHA256SUMS.json` matches the Zenodo v3.0.0 release (Concept DOI `10.5281/zenodo.24868287`) byte-for-byte across all archived code, checkpoint, experiment, and paper-source files.

### Step B: Reproduce the Mechanism Ablation & External GPU Baselines

Populate a local benchmark cache `<cache>` with original SATLIB files under `<cache>/satlib/CBS_k3_n100_m403_b10/` and DIMACS files under `<cache>/dimacs/` matching `02_code/trw_ncbp/manifests/canonical_public_manifest.json`, and place official X²GNN checkpoints (`rb200-300.pt`, `er750.pt`) in `<x2gnn_dir>`.

```bash
# 305-graph x 4-configuration mechanism ablation (Section 5.5)
python -B 02_code/run_asoc_ablation.py \
  --out-dir asoc_reproduction \
  --data-cache /path/to/cache \
  --device cuda \
  --threads 2

# 90-graph single-machine X2GNN (ICLR 2025) & pCQO-MIS (DIMACS App. E.1) comparison (Section 5.6)
python -B 02_code/run_neurocomputing_baselines.py \
  --out-dir neurocomputing_reproduction \
  --data-cache /path/to/cache \
  --x2gnn-dir /path/to/x2gnn_checkpoints \
  --device cuda \
  --threads 2

# 90-graph single-machine TRW-NCBP vs. FP32 pCQO-MIS (SATLIB cfg) comparison (Section 5.6)
python -B 02_code/run_cor_benchmark.py \
  --out-dir cor_reproduction \
  --data-cache /path/to/cache \
  --device cuda \
  --families RB-Inspired-500 SATLIB DIMACS \
  --efforts 8 32 \
  --pcqo-batches 1 8 32 \
  --threads 2 \
  --budgets-ms 50 100 250 500 1000 3000 10000
```

---

## 5. Citation & Licensing

- **License**: Source code in this repository is distributed under the [MIT License](LICENSE). Original external SATLIB and DIMACS instances, pretrained X²GNN checkpoints, and third-party solvers (e.g., KaMIS) must be obtained separately under their respective upstream licenses.
- **Archival Concept DOI (latest, v3.0.0)**: [`10.5281/zenodo.24868287`](https://doi.org/10.5281/zenodo.24868287) (`10.5281/zenodo.24868288` for v1; `10.5281/zenodo.24996938` for v2)
- **Contact**: Zihan Yin (`2024080910001@std.uestc.edu.cn`), Qingshuihe Campus, No. 2006 Xiyuan Avenue, West Hi-Tech Zone, Chengdu, Sichuan 611731, China.
- **BibTeX**:

```bibtex
@dataset{Yin2026TRWNCBP,
  author       = {Yin, Zihan},
  title        = {Tree-Reweighted Neural Cavity Belief Propagation with Caro--Wei Adaptive Decimation for Maximum Independent Set},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v3.0.0},
  doi          = {10.5281/zenodo.24868287},
  url          = {https://doi.org/10.5281/zenodo.24868287},
  note         = {Reproducibility archive accompanying manuscript submitted to Neurocomputing (Concept DOI; v1: 10.5281/zenodo.24868288; v2: 10.5281/zenodo.24996938)}
}
```
