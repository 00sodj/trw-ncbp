# Tree-Reweighted Neural Cavity Belief Propagation with Caro–Wei Adaptive Decimation for Maximum Independent Set

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24868287.svg)](https://doi.org/10.5281/zenodo.24868287)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Self-contained solver codebase, trained model checkpoints, archived A100 / L4 / RTX 4070 benchmark and mechanism-ablation records, and LaTeX source bundle accompanying the manuscript:

> **Tree-Reweighted Neural Cavity Belief Propagation with Caro–Wei Adaptive Decimation for Maximum Independent Set**  
> **Author:** Zihan Yin (University of Electronic Science and Technology of China)  
> *Submitted to Applied Soft Computing (v2.0.0; archival concept DOI covers initial v1 release)*  
> **Archival Research Data (Zenodo Concept DOI — latest v2.0.0):** `https://doi.org/10.5281/zenodo.24868287` (`10.5281/zenodo.24868288` for v1)

![TRW-NCBP Graphical Abstract](01_paper/asoc_submission/TRW_NCBP_ASOC_Graphical_Abstract.png)

---

## 1. Summary of Verified Results

1. **Triangle-Gated Cavity Message Passing & Local Contraction Guarantee**:
   - **TRW-NCBP** weights directed cavity messages through a learned triangle gate paired with parallel replicas (`K = 32`), exact low-degree reductions (`deg <= 1`), and Caro–Wei adaptive decimation, trained self-supervised on `96` small synthetic graphs (`N = 160`) without external exact-solver labels.
   - Under matched initialization, the structural triangle gate preserves the exact trajectory of clipped, damped belief propagation (`Pure-BP`) on triangle-free graphs.
   - A sufficient local contraction condition is proved for the frozen-parameter update operator at a uniform interior fixed point of an isolated clique.
2. **Held-Out Synthetic MIS Quality & Spectral Stability Audit (NVIDIA A100-SXM4-40GB, `run_20261205_032131_02b77e03`)**:
   - Three model seeds (`42`, `1024`, `2026`) share a `96`-graph synthetic training pool (`N = 160`) and are evaluated on `245` disjoint held-out test graphs across six families (`ER-200`, `5-Reg-200`, `RGG-200`, `RB-Inspired-200`, `RB-Inspired-500`, `ER-1000`).
   - Mean independent-set size exceeds equal-budget multi-start greedy with 2-Opt (`MS-G(K)`) on all `6/6` families, and seed-42 within-family Holm–Bonferroni one-sided paired Wilcoxon tests detect an advantage over wall-clock-matched `MS-G(Time)` on `5/6` families (`p_holm <= 1.22e-3`; `RGG-200`: `p_holm = 1.00`), while remaining close to `Pure-BP` on synthetic means and below C++ `KaMIS`.
   - Frozen-map Arnoldi spectral radius estimates fall below `0.98` for all **`131/131`** eligible synthetic instances and **`5/5`** eligible public clique-complement instances initially classified as unstable under `Pure-BP`.
3. **Zero-Shot Out-of-Distribution Public Generalization (SHA-256 Locked Benchmarks)**:
   - Without retraining, the seed-42 A100 checkpoint reaches **`98.94%`** of the known optimum on **SATLIB** (`398.74 / 403.0` raw; `398.78` / `98.95%` with optional 2-Opt across `50` instances, `N = 1209`) and **`92.69%`** mean approximation ratio on **DIMACS** maximum-clique complements (`92.87%` with optional 2-Opt across `10` instances, vs. `90.44%` for `Pure-BP`).
4. **Same-Budget 305-Graph Mechanism Ablation (RTX 4070 Laptop GPU, `05_asoc_experiments/rtx4070_mechanism_ablation_a100_seed42/`)**:
   - Paired evaluation across `305` graphs (`245` synthetic + `50` SATLIB + `10` DIMACS; `1,220` verified runs, `100%` feasible coverage) isolates learned triangle gating (`TRW-Full`) from fixed uniform reweighting (`Fixed-TRW-BP`, `gamma = 0.425`) and fixed `6%` peeling (`TRW-Fixed-Peel`):
     - **Learned vs. Fixed Reweighting**: `Fixed-TRW-BP` stabilizes only `51/136` `Pure-BP`-unstable graphs and loses `-0.46` nodes overall vs. `Pure-BP` (`p = 2.77e-15`); learned `TRW-Full` stabilizes **`136/136`** unstable graphs (`max spectral radius = 0.976`) and improves by **`+0.40`** nodes over `Fixed-TRW-BP` (`p = 8.02e-9`), while staying statistically indistinguishable from `Pure-BP` overall (`-0.06` nodes, `p = 0.069`).
     - **Adaptive Caro–Wei vs. Fixed Peeling**: Replacing Caro–Wei adaptive decimation with fixed `6%` peeling drops mean size to `114.30`; `TRW-Full` gains **`+0.96`** nodes overall (`p = 1.44e-24`) and **`+1.65`** nodes on the `136` `Pure-BP`-unstable graphs (`p = 2.78e-16`).
5. **Single-Machine Quality, Latency & Verified-Candidate Coverage (RTX 4070 Laptop GPU, 90 Instances)**:
   - Against a PyTorch FP32 reimplementation of `pCQO-MIS` with transferred SATLIB settings: on **SATLIB**, `pCQO-MIS` (`32` batches) is faster and achieves higher mean size (`399.64` in `155 ms` median; `402.60` in `1075 ms` at `250` batches, `50/50` feasible) versus `TRW-NCBP` (`398.60` in `515 ms`, `50/50`); on **RB-Inspired-500** and **DIMACS**, `TRW-NCBP` retains `30/30` (`38.90`) and `10/10` (`26.00`) full verified-candidate coverage whereas transferred `pCQO-MIS` achieves `0/30` and `1/10` (`4/10` at `250` batches).

---

## 2. Repository Layout

```text
trw-ncbp/
├── README.md                                  # Project overview, reproduction guide, and citation
├── LICENSE                                    # MIT License for source code in this repository
├── CITATION.cff                               # Citation File Format 1.2.0 metadata (v2.0.0)
├── SHA256SUMS.json                            # Zenodo v2 (10.5281/zenodo.24868287) SHA-256 manifest
├── .gitattributes                             # Exact-byte EOL preservation (`* -text`) for checksum parity
├── .gitignore                                 # Local environment, cache, and build ignores
├── 01_paper/
│   ├── asoc_submission/                       # Applied Soft Computing submission package (public archive)
│   │   ├── TRW_NCBP_ASOC_Source.zip           # ASOC LaTeX source bundle (text, tables, figs, refs.bib)
│   │   ├── TRW_NCBP_ASOC_Graphical_Abstract.png # 2400x960 (~300 DPI) Graphical Abstract
│   │   ├── TRW_NCBP_ASOC_Ablation_Stratified.pdf # Standalone Figure 5 (305-graph mechanism ablation)
│   │   ├── TRW_NCBP_ASOC_Quality_Time.pdf     # Standalone Figure 6 (quality, latency, and coverage)
│   │   └── Highlights.txt                     # 5 ASOC Highlights bullets (<= 85 chars each)
│   ├── cor_submission/                        # Historical v1 C&OR LaTeX source bundle & Fig. 5
│   ├── overleaf_src/                          # Base LaTeX template, A100 tables, and vector figures
│   ├── archived_r11_src/                      # Historical Round 11 LaTeX sources
│   ├── TRW_NCBP_Overleaf_A100_Clean.zip       # Frozen A100 Overleaf archive
│   └── TRW_NCBP_Overleaf_R11_Clean.zip        # Frozen Round 11 Overleaf archive
├── 02_code/
│   ├── trw_ncbp/                              # Core Python package (model, solvers, spectral, benchmarks)
│   │   ├── model.py                           # Triangle-gated TRW-NCBP operator + fixed_rho_gamma ablation
│   │   ├── solvers.py                         # Parallel replica decoding, reductions & Caro-Wei peeling
│   │   ├── cor_baselines.py                   # PyTorch FP32 pCQO-MIS & multi-start greedy baselines
│   │   ├── spectral.py                        # Frozen-map Arnoldi spectral stability diagnostics
│   │   ├── graphs.py / benchmarks.py          # Synthetic generators & SHA-256 public benchmark loaders
│   │   ├── training.py / pipeline.py          # Self-supervised training & experiment orchestration
│   │   ├── reporting.py / types.py            # Statistical testing, LaTeX tables & schema definitions
│   │   └── manifests/
│   │       └── canonical_public_manifest.json # SHA-256 locked manifest for 50 SATLIB + 10 DIMACS graphs
│   ├── run_smoke.py                           # Offline CPU smoke test (loads checkpoints & runs mini-pipeline)
│   ├── run_asoc_ablation.py                   # 305-graph x 4-config mechanism ablation runner & plotter
│   ├── run_cor_benchmark.py                   # Single-machine fixed-effort & budget comparison runner
│   ├── summarize_cor_benchmark.py             # Paired summary & A100 agreement verifier
│   ├── analyze_cor_structure.py               # Exploratory within-family transitivity correlation script
│   ├── render_asoc_graphical_abstract.py      # Deterministic 300 DPI Graphical Abstract renderer
│   ├── build_asoc_submission.py               # ASOC manuscript, Highlights, COI & Zenodo v2 packager
│   ├── build_paper_artifacts.py               # Deterministic table, figure, and source ZIP builder
│   ├── build_cor_submission.py                # Legacy C&OR v1 submission packager
│   ├── derive_stats_release.py                # Verified statistical post-processing & Holm-Bonferroni tests
│   ├── approved_a100_release.json             # Locked provenance pointer to approved A100 run
│   ├── tests/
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
│   └── ablation_round10_frozen.json           # Frozen 5-group controlled ablation study
├── 05_asoc_experiments/
│   └── rtx4070_mechanism_ablation_a100_seed42/ # 305-graph mechanism ablation + stratified summary & figure
└── 05_cor_experiments/
    ├── rtx4070_full_a100_seed42/              # 90-instance single-machine comparison (A100 seed-42)
    └── rtx4070_pcqo_extended_a100_seed42/     # 250-batch extended pCQO-MIS comparison on same 90 graphs
```

---

## 3. System Requirements

- **CPU Verification & Artifact Checks**: Python `>= 3.10` (tested on Python `3.12` / `3.13` and Python `3.10`), plus `02_code/requirements-cpu.txt`. Runs fully offline after installation.
- **GPU Benchmark & Ablation Reproduction**: CUDA-enabled PyTorch (tested on NVIDIA GeForce RTX 4070 Laptop GPU and NVIDIA A100-SXM4-40GB; exact A100 snapshot in `02_code/requirements-a100-snapshot.txt`).
- **External Public Datasets**: Original SATLIB (`CBS_k3_n100_m403_b10`, `50` instances) and DIMACS (`10` clique instances) files are retrieved separately under their upstream terms and verified byte-for-byte against `02_code/trw_ncbp/manifests/canonical_public_manifest.json`.

---

## 4. One-Command Reproduction Guide

Run all commands from the repository root (`trw-ncbp/`). Setting `PYTHONDONTWRITEBYTECODE=1` and `python -B` keeps the working tree clean.

### Step A: Verify Archive Integrity & Run CPU Verification Suite

**Linux / macOS (bash):**
```bash
export PYTHONDONTWRITEBYTECODE=1
python3 -B -c "import hashlib, json; s=json.load(open('SHA256SUMS.json')); bad=[k for k,v in s.items() if k!='README.md' and hashlib.sha256(open(k,'rb').read()).hexdigest()!=v]; assert not bad, bad; print(f'Verified {len(s)-1}/{len(s)-1} frozen Zenodo v2 artifacts')"

python3 -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -r 02_code/requirements-cpu.txt
python3 -B 02_code/run_smoke.py
python3 -B 02_code/tests/test_asoc_ablation.py
python3 -B 02_code/tests/test_cor_benchmark.py
python3 -B 02_code/tests/test_all_issues.py
```

**Windows (PowerShell):**
```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
python -B -c "import hashlib, json; s=json.load(open('SHA256SUMS.json')); bad=[k for k,v in s.items() if k!='README.md' and hashlib.sha256(open(k,'rb').read()).hexdigest()!=v]; assert not bad, bad; print(f'Verified {len(s)-1}/{len(s)-1} frozen Zenodo v2 artifacts')"

python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r 02_code/requirements-cpu.txt
python -B 02_code/run_smoke.py
python -B 02_code/tests/test_asoc_ablation.py
python -B 02_code/tests/test_cor_benchmark.py
python -B 02_code/tests/test_all_issues.py
```

> **Checksum Note:** `SHA256SUMS.json` preserves the exact cryptographic manifest of the Zenodo v2.0.0 release (Concept DOI `10.5281/zenodo.24868287`). All `151` code, checkpoint, experiment, and paper-source artifacts match Zenodo byte-for-byte; only this GitHub top-level `README.md` (plus `.gitattributes`, `.gitignore`, `CITATION.cff`, and the historical `01_paper/cor_submission/` snapshot) was extended for repository presentation.

### Step B: Reproduce the Mechanism Ablation & Single-Machine GPU Comparison

Populate a local benchmark cache `<cache>` with original SATLIB files under `<cache>/satlib/CBS_k3_n100_m403_b10/` and DIMACS files under `<cache>/dimacs/` matching `02_code/trw_ncbp/manifests/canonical_public_manifest.json`. Both runners automatically verify the approved A100 manifest and the seed-42 checkpoint (`03_results_and_checkpoints/runs/run_20261205_032131_02b77e03/trw_ncbp_seed42.pt`, SHA-256 `091084a22dac4f376e389544379176326a5f733043601467c0e0718c90400e42`) before inference.

```bash
# 305-graph x 4-configuration mechanism ablation (Section 5.5)
python -B 02_code/run_asoc_ablation.py \
  --out-dir asoc_reproduction \
  --data-cache /path/to/cache \
  --device cuda \
  --threads 2

# 90-graph single-machine TRW-NCBP vs. FP32 pCQO-MIS comparison (Section 5.6)
python -B 02_code/run_cor_benchmark.py \
  --out-dir cor_reproduction \
  --data-cache /path/to/cache \
  --device cuda \
  --families RB-Inspired-500 SATLIB DIMACS \
  --efforts 8 32 \
  --pcqo-batches 1 8 32 \
  --threads 2 \
  --budgets-ms 50 100 250 500 1000 3000 10000

python -B 02_code/run_cor_benchmark.py \
  --out-dir cor_pcqo_reproduction \
  --data-cache /path/to/cache \
  --device cuda \
  --families RB-Inspired-500 SATLIB DIMACS \
  --efforts 8 \
  --pcqo-batches 250 \
  --threads 2 \
  --budgets-ms 250 500 1000 3000 10000
```

---

## 5. Citation & Licensing

- **License**: Source code in this repository is distributed under the [MIT License](LICENSE). Original external SATLIB and DIMACS instances and third-party solvers (e.g., KaMIS) must be obtained separately under their respective upstream licenses.
- **Archival Concept DOI (latest, v2.0.0)**: [`10.5281/zenodo.24868287`](https://doi.org/10.5281/zenodo.24868287) (`10.5281/zenodo.24868288` for v1)
- **Contact**: Zihan Yin (`2024080910001@std.uestc.edu.cn`), Qingshuihe Campus, No. 2006 Xiyuan Avenue, West Hi-Tech Zone, Chengdu, Sichuan 611731, China.
- **BibTeX**:

```bibtex
@dataset{Yin2026TRWNCBP,
  author       = {Yin, Zihan},
  title        = {Tree-Reweighted Neural Cavity Belief Propagation with Caro--Wei Adaptive Decimation for Maximum Independent Set},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v2.0.0},
  doi          = {10.5281/zenodo.24868287},
  url          = {https://doi.org/10.5281/zenodo.24868287},
  note         = {Reproducibility archive accompanying manuscript submitted to Applied Soft Computing (Concept DOI; v1: 10.5281/zenodo.24868288). MSC 2020: 90C27, 90C35, 90C59, 90-08}
}
```
