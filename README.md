# Tree-Reweighted Neural Cavity Belief Propagation with Caro–Wei Adaptive Decimation for Maximum Independent Set

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24868288.svg)](https://doi.org/10.5281/zenodo.24868288)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Self-contained solver codebase, trained model checkpoints, archived A100 / L4 / RTX 4070 benchmark records, and LaTeX source bundle accompanying the manuscript:

> **Tree-Reweighted Neural Cavity Belief Propagation with Caro–Wei Adaptive Decimation for Maximum Independent Set**  
> **Author:** Zihan Yin (University of Electronic Science and Technology of China)  
> *Submitted to Computers & Operations Research — MSC 2020: `90C27`, `90C35`, `90C59` (Primary); `90-08` (Secondary)*  
> **Archival Research Data (Zenodo):** `https://doi.org/10.5281/zenodo.24868288`

---

## 1. Summary of Verified Results

1. **Triangle-Gated Cavity Message Passing & Local Contraction Guarantee**:
   - **TRW-NCBP** weights directed cavity messages through a learned triangle gate paired with parallel replicas (`K = 32`), exact low-degree reductions, and Caro–Wei adaptive decimation, trained without external exact-solver labels.
   - Under matched initialization, the triangle gate preserves the exact trajectory of clipped, damped belief propagation (`Pure-BP`) on triangle-free graphs.
   - A sufficient local contraction condition is proved for the frozen-parameter update operator at a uniform interior fixed point of an isolated clique.
2. **Held-Out Synthetic MIS Quality & Spectral Stability Audit (NVIDIA A100-SXM4-40GB, `run_20261205_032131_02b77e03`)**:
   - Three model seeds (`42`, `1024`, `2026`) share a `96`-graph synthetic training pool (`N = 160`) and are evaluated on `245` disjoint held-out test graphs across six families (`ER-200`, `5-Reg-200`, `RGG-200`, `RB-Inspired-200`, `RB-Inspired-500`, `ER-1000`).
   - Mean independent-set size exceeds equal-budget multi-start greedy with 2-Opt (`MS-G(K)`) on all `6/6` families, and seed-42 within-family Holm–Bonferroni one-sided paired Wilcoxon tests detect an advantage over wall-clock-matched `MS-G(Time)` on `5/6` families (`p_holm <= 1.22e-3`; `RGG-200`: `p_holm = 1.00`).
   - The diagnostic spectral radius estimate of the frozen map falls below `0.98` for all **`131/131`** eligible synthetic instances and **`5/5`** eligible public clique-complement instances initially classified as unstable under `Pure-BP`.
3. **Zero-Shot Out-of-Distribution Public Generalization (SHA-256 Locked Benchmarks)**:
   - Without retraining, the seed-42 A100 checkpoint reaches **`98.94%`** of the known optimum on **SATLIB** (`398.74 / 403.0` raw; `398.78` / `98.95%` with optional 2-Opt across `50` instances, `N = 1209`) and **`92.69%`** mean approximation ratio on **DIMACS** maximum-clique complements (`92.87%` with optional 2-Opt across `10` instances, vs. `90.44%` for `Pure-BP`).
4. **Single-Machine Quality, Latency & Verified-Candidate Coverage (RTX 4070 Laptop GPU, 90 Instances)**:
   - Using the verified A100 seed-42 checkpoint (`trw_ncbp_seed42.pt`, SHA-256 `091084a2...`) and matched decoding seed, raw `32`-replica TRW-NCBP reproduces archival A100 sizes on `71/90` instances (max absolute difference `2` nodes; DIMACS `10/10` exact `26.00`).
   - Against a PyTorch FP32 reimplementation of `pCQO-MIS` with transferred SATLIB settings: on **SATLIB**, `pCQO-MIS` (`32` batches) returns `399.64` in `155 ms` median (`402.60` in `1075 ms` at `250` batches, `50/50` feasible) versus TRW-NCBP `398.60` in `515 ms` (`50/50`; 1 s joint cutoff: `8` wins / `12` ties / `30` losses); on **RB-Inspired-500** and **DIMACS**, TRW-NCBP retains `30/30` (`38.90`) and `10/10` (`26.00`) full verified-candidate coverage whereas transferred `pCQO-MIS` achieves `0/30` and `1/10` (`4/10` at `250` batches).

---

## 2. Repository Layout

```text
trw-ncbp/
├── README.md                                  # Project overview, reproduction guide, and citation
├── LICENSE                                    # MIT License for source code in this repository
├── CITATION.cff                               # Citation File Format 1.2.0 metadata (GitHub cite widget)
├── SHA256SUMS.json                            # Zenodo v1 (10.5281/zenodo.24868288) SHA-256 manifest
├── .gitattributes                             # Exact-byte EOL preservation (`* -text`) for checksum parity
├── .gitignore                                 # Local environment, cache, and build ignores
├── 01_paper/
│   ├── cor_submission/
│   │   ├── TRW_NCBP_COR_Source.zip            # C&OR LaTeX source bundle (text, tables, Fig. 5, refs.bib)
│   │   └── TRW_NCBP_COR_Quality_Time.pdf      # Standalone Figure 5 (quality, latency, and coverage)
│   ├── overleaf_src/                          # Base LaTeX template, A100 tables, and vector figures
│   ├── archived_r11_src/                      # Historical Round 11 LaTeX sources
│   ├── TRW_NCBP_Overleaf_A100_Clean.zip       # Frozen A100 Overleaf archive
│   └── TRW_NCBP_Overleaf_R11_Clean.zip        # Frozen Round 11 Overleaf archive
├── 02_code/
│   ├── trw_ncbp/                              # Core Python package (model, solvers, spectral, benchmarks)
│   │   ├── model.py                           # Triangle-gated TRW-NCBP neural cavity operator
│   │   ├── solvers.py                         # Parallel replica decoding, reductions & Caro-Wei peeling
│   │   ├── cor_baselines.py                   # PyTorch FP32 pCQO-MIS & multi-start greedy baselines
│   │   ├── spectral.py                        # Frozen-map Arnoldi spectral stability diagnostics
│   │   ├── graphs.py / benchmarks.py          # Synthetic generators & SHA-256 public benchmark loaders
│   │   ├── training.py / pipeline.py          # Self-supervised training & experiment orchestration
│   │   ├── reporting.py / types.py            # Statistical testing, LaTeX tables & schema definitions
│   │   └── manifests/
│   │       └── canonical_public_manifest.json # SHA-256 locked manifest for 50 SATLIB + 10 DIMACS graphs
│   ├── run_smoke.py                           # Offline CPU smoke test (loads checkpoints & runs mini-pipeline)
│   ├── run_cor_benchmark.py                   # Single-machine fixed-effort & budget comparison runner
│   ├── summarize_cor_benchmark.py             # Paired summary & A100 agreement verifier
│   ├── analyze_cor_structure.py               # Exploratory within-family transitivity correlation script
│   ├── build_paper_artifacts.py               # Deterministic table, figure, and source ZIP builder
│   ├── build_cor_submission.py                # C&OR submission artifact & archive packager
│   ├── derive_stats_release.py                # Verified statistical post-processing & Holm-Bonferroni tests
│   ├── approved_a100_release.json             # Locked provenance pointer to approved A100 run
│   ├── tests/
│   │   ├── test_all_issues.py                 # 34-case end-to-end regression & provenance test suite
│   │   └── test_cor_benchmark.py              # 7-case C&OR runner, checkpoint-hash & pCQO unit tests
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
└── 05_cor_experiments/
    ├── rtx4070_full_a100_seed42/              # 90-instance single-machine comparison (A100 seed-42)
    └── rtx4070_pcqo_extended_a100_seed42/     # 250-batch extended pCQO-MIS comparison on same 90 graphs
```

---

## 3. System Requirements

- **CPU Verification & Artifact Checks**: Python `>= 3.10` (tested on Python `3.12` with PyTorch `2.7.1+cpu` and Python `3.10`), plus `02_code/requirements-cpu.txt`. Runs fully offline after installation.
- **GPU Benchmark Reproduction (`run_cor_benchmark.py`)**: CUDA-enabled PyTorch (tested on NVIDIA GeForce RTX 4070 Laptop GPU with PyTorch `2.7.1+cu128` and NVIDIA A100-SXM4-40GB; exact A100 snapshot in `02_code/requirements-a100-snapshot.txt`).
- **External Public Datasets**: Original SATLIB (`CBS_k3_n100_m403_b10`, `50` instances) and DIMACS (`10` clique instances) files are retrieved separately under their upstream terms and verified byte-for-byte against `02_code/trw_ncbp/manifests/canonical_public_manifest.json`.

---

## 4. One-Command Reproduction Guide

Run all commands from the repository root (`trw-ncbp/`). Setting `PYTHONDONTWRITEBYTECODE=1` and `python -B` keeps the working tree clean.

### Step A: Verify Archive Integrity & Run CPU Verification Suite

**Linux / macOS (bash):**
```bash
export PYTHONDONTWRITEBYTECODE=1
python3 -B -c "import hashlib, json; s=json.load(open('SHA256SUMS.json')); bad=[k for k,v in s.items() if k!='README.md' and hashlib.sha256(open(k,'rb').read()).hexdigest()!=v]; assert not bad, bad; print(f'Verified {len(s)-1}/{len(s)-1} frozen Zenodo artifacts')"

python3 -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -r 02_code/requirements-cpu.txt
python3 -B 02_code/run_smoke.py
python3 -B 02_code/tests/test_cor_benchmark.py
python3 -B 02_code/tests/test_all_issues.py
```

**Windows (PowerShell):**
```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
python -B -c "import hashlib, json; s=json.load(open('SHA256SUMS.json')); bad=[k for k,v in s.items() if k!='README.md' and hashlib.sha256(open(k,'rb').read()).hexdigest()!=v]; assert not bad, bad; print(f'Verified {len(s)-1}/{len(s)-1} frozen Zenodo artifacts')"

python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r 02_code/requirements-cpu.txt
python -B 02_code/run_smoke.py
python -B 02_code/tests/test_cor_benchmark.py
python -B 02_code/tests/test_all_issues.py
```

> **Checksum Note:** `SHA256SUMS.json` preserves the exact cryptographic manifest of the Zenodo v1 release (`10.5281/zenodo.24868288`). All `140` code, checkpoint, experiment, and paper-source artifacts match Zenodo byte-for-byte; only this GitHub top-level `README.md` (plus `.gitattributes`, `.gitignore`, and `CITATION.cff`) was extended for repository presentation.

### Step B: Reproduce the Single-Machine GPU Comparison & Verified Summaries

Populate a local benchmark cache `<cache>` with original SATLIB files under `<cache>/satlib/CBS_k3_n100_m403_b10/` and DIMACS files under `<cache>/dimacs/` matching `02_code/trw_ncbp/manifests/canonical_public_manifest.json`. The runner automatically verifies the approved A100 manifest and checks the seed-42 checkpoint (`03_results_and_checkpoints/runs/run_20261205_032131_02b77e03/trw_ncbp_seed42.pt`, SHA-256 `091084a22dac4f376e389544379176326a5f733043601467c0e0718c90400e42`) before inference.

```bash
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

python -B 02_code/summarize_cor_benchmark.py \
  --run 05_cor_experiments/rtx4070_full_a100_seed42 \
  --data-cache /path/to/cache \
  --output verified_summary.json

python -B 02_code/summarize_cor_benchmark.py \
  --run 05_cor_experiments/rtx4070_pcqo_extended_a100_seed42 \
  --data-cache /path/to/cache \
  --output verified_extended_summary.json

python -B 02_code/analyze_cor_structure.py --output verified_structure.json
```

### Step C: Rebuild Manuscript Tables & Figures into an Isolated Directory

```bash
python -B 02_code/build_paper_artifacts.py --data-version a100_overleaf --out-dir tmp_verify_a100
```

---

## 5. Citation & Licensing

- **License**: Source code in this repository is distributed under the [MIT License](LICENSE). Original external SATLIB and DIMACS instances and third-party solvers (e.g., KaMIS) must be obtained separately under their respective upstream licenses.
- **Archival DOI**: [`10.5281/zenodo.24868288`](https://doi.org/10.5281/zenodo.24868288)
- **Contact**: Zihan Yin (`2024080910001@std.uestc.edu.cn`), Qingshuihe Campus, No. 2006 Xiyuan Avenue, West Hi-Tech Zone, Chengdu, Sichuan 611731, China.
- **BibTeX**:

```bibtex
@dataset{Yin2026TRWNCBP,
  author       = {Yin, Zihan},
  title        = {Tree-Reweighted Neural Cavity Belief Propagation with Caro--Wei Adaptive Decimation for Maximum Independent Set},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v1},
  doi          = {10.5281/zenodo.24868288},
  url          = {https://doi.org/10.5281/zenodo.24868288},
  note         = {Reproducibility archive accompanying manuscript submitted to Computers \& Operations Research. MSC 2020: 90C27, 90C35, 90C59, 90-08}
}
```
