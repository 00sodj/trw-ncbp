# TRW-NCBP research archive for Computers & Operations Research

This archive accompanies the article “Tree-Reweighted Neural Cavity Belief Propagation with Caro–Wei Adaptive Decimation for Maximum Independent Set” by Zihan Yin, University of Electronic Science and Technology of China (UESTC), Chengdu, China. Contact 2024080910001@std.uestc.edu.cn.

Institutional address: Qingshuihe Campus, No. 2006 Xiyuan Avenue, West Hi-Tech Zone, Chengdu, Sichuan 611731, China.

## Contents

- `02_code/` contains the solvers, notebooks, verification tests, public-instance manifest, and artifact builders.
- `03_results_and_checkpoints/` contains the archived A100 and L4 experiment data and model weights. The A100 validation artifact contains aggregate grid records and selected settings. Per-instance validation records accompany the later L4 run.
- `05_cor_experiments/rtx4070_full_a100_seed42/` contains the 90-instance comparison, a verified summary with per-instance size agreement against A100, and the exploratory analysis of the archived 245 synthetic pairs. `observations.json` includes graph hashes, selected vertices, timing, and the achieved size. A null size and null vertex list denote an attempt that produced no candidate. `budget_summary.json` reports coverage and conditional quality. Each effort is a separate fixed-effort attempt.
- `05_cor_experiments/rtx4070_pcqo_extended_a100_seed42/` contains the separately timed 250-batch pCQO-MIS comparison on the same graphs. Figure 5 uses only full-coverage configurations for the upper quality panels and all configurations for the lower coverage panels.
- `01_paper/overleaf_src/` and `01_paper/TRW_NCBP_Overleaf_A100_Clean.zip` are the historical JoH template and A100 source archive used by the artifact builder and regression checks. The submission source for C&OR is `01_paper/cor_submission/TRW_NCBP_COR_Source.zip`. It contains the C&OR text, evidence tables, and Figure 5. Its public repository record is available at https://doi.org/10.5281/zenodo.24868288.
- `SHA256SUMS.json` records the archive members' SHA-256 checksums. The code is distributed under the included MIT license. Retrieve the original SATLIB and DIMACS data and third-party solvers separately under their respective terms.

## Verify and reproduce

Use Python 3.12. The CPU checks were tested with PyTorch 2.7.1+cpu and the RTX 4070 Laptop GPU comparison with PyTorch 2.7.1+cu128. Set `PYTHONDONTWRITEBYTECODE=1` before running the commands. Choose and install the matching PyTorch build, then install the remaining requirements.

```sh
python -B -m pip install -r 02_code/requirements-cpu.txt
python -B 02_code/run_smoke.py
python -B 02_code/tests/test_all_issues.py
python -B 02_code/tests/test_cor_benchmark.py
```

Populate a local cache with original files specified in `02_code/trw_ncbp/manifests/canonical_public_manifest.json`. Put SATLIB files in `<cache>/satlib/CBS_k3_n100_m403_b10/` and DIMACS clique files in `<cache>/dimacs/`. The runner verifies the original-byte manifests and compares every reconstructed graph with its archived edge-set hash. It verifies the approved A100 run manifest and checks the selected checkpoint against its SHA-256 before loading it. The seed-42 weight is `runs/run_20261205_032131_02b77e03/trw_ncbp_seed42.pt`, with SHA-256 `091084a22dac4f376e389544379176326a5f733043601467c0e0718c90400e42`. The first TRW-NCBP and Pure-BP repeat uses the corresponding A100 decoding seed. Use a new output path outside `03_results_and_checkpoints/`.

```sh
python -B 02_code/run_cor_benchmark.py --out-dir cor_reproduction --data-cache /path/to/cache --device cuda --families RB-Inspired-500 SATLIB DIMACS --efforts 8 32 --pcqo-batches 1 8 32 --threads 2 --budgets-ms 50 100 250 500 1000 3000 10000
python -B 02_code/run_cor_benchmark.py --out-dir cor_pcqo_reproduction --data-cache /path/to/cache --device cuda --families RB-Inspired-500 SATLIB DIMACS --efforts 8 --pcqo-batches 250 --threads 2 --budgets-ms 250 500 1000 3000 10000
python -B 02_code/summarize_cor_benchmark.py --run 05_cor_experiments/rtx4070_full_a100_seed42 --data-cache /path/to/cache --output verified_summary.json
python -B 02_code/summarize_cor_benchmark.py --run 05_cor_experiments/rtx4070_pcqo_extended_a100_seed42 --data-cache /path/to/cache --output verified_extended_summary.json
python -B 02_code/analyze_cor_structure.py --output verified_structure.json
```

The pCQO-MIS implementation uses FP32 PyTorch, fixed SATLIB hyperparameters transferred to the other two families, and exact maximality checks. It reimplements the published projected-momentum method, and does not contain or import the authors' software. The comparison measures elapsed time from per-instance conversion through synchronized feasibility verification. It excludes one-time model loading and common input parsing. Laptop power and scheduling can change latency. Treat the within-family transitivity correlations as exploratory.
