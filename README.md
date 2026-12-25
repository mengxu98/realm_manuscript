# REALM Manuscript Analysis

Reproducible analysis, benchmark and plotting code for *REALM: iterative manifold learning for tissue and cell partitioning*.

- **R package**: [github.com/mengxu98/realm](https://github.com/mengxu98/realm)
- **Python package**: [github.com/mengxu98/py-realm](https://github.com/mengxu98/py-realm)
- **Plotting style**: [github.com/mengxu98/py-thisplot](https://github.com/mengxu98/py-thisplot)

## Environment and Pinned Versions

Core Python analyses were executed on Linux (Python 3.10.12) with `numpy==1.26.4`, `scipy==1.15.3`, `pandas==2.2.0`, `scikit-learn==1.7.0`, `anndata==0.11.4`, `scanpy==1.11.3`, `python-igraph==0.11.9`, and `leidenalg==0.10.2` (full archive in [`results/region_recovery/versions.txt`](results/region_recovery/versions.txt)). External R comparisons used R 4.4 with `Banksy 1.9.1` and `SpatialExperiment`.

```bash
pip install -r code/requirements/requirements.txt
python3 code/benchmarks/check_environment.py
```

## Path 1: Verify Archived Results and Rebuild Figures (No Raw-Data Download)

All archived result tables under `results/` can be audited and plotted directly from a fresh clone without downloading raw matrices or histology images:

```bash
python3 -B code/benchmarks/final_validation/verify_results.py
bash 03_summarize_results.sh
bash 04_plotting.sh --archived figures_rebuilt
```

| Scope | Figures | Required inputs |
| --- | --- | --- |
| Directly reproducible from Git-tracked archives (`--archived`) | `fig1`, `fig4`, `figS1`, `figS2`, `figS4`, `figS6`, `figS7`, `figS8` (`simulate`), `figS9` (`scaling`), `figS10` (`biology`), `figS11` | Archived tables in `results/` and vector schematic assets in `code/plotting/assets/` (`fig1` requires `xelatex`) |
| Requires excluded H&E histology assets (`--all`) | `fig2`, `fig3`, `figS3`, `figS5` | Public tissue H&E images and scalefactors placed under `results/mechanism_biology/histology/` (excluded from Git due to size) |

## Path 2: Recompute from Raw Public Data

### 2.1 Clean-Directory Public Small-Sample End-to-End Check

To verify the full chain (`Preflight -> Download & verify -> Preprocess -> Phase 1 baselines generating phase1_all_raw.tsv -> Phase 2 ablation -> Summary & plot`) from an empty directory on a single public 10x Visium dataset (HBRC1 plus one synthetic control, 1 seed):

```bash
bash 00_small_sample.sh /tmp/realm_smoke
```

This single-sample run validates end-to-end workflow execution from a clean directory and does not substitute for full multi-cohort recomputation.

### 2.2 Full Multi-Cohort Pipeline

Set `REALM_DATA_ROOT` and `REALM_OUT_DIR` to isolated working directories and run in order:

```bash
export REALM_DATA_ROOT=/path/to/clean_data
export REALM_OUT_DIR=/path/to/clean_results

bash 01_spatial_benchmark.sh
bash 02_scrna_and_wholeslide.sh
bash 03_summarize_results.sh
bash 04_plotting.sh --archived figures_rebuilt
```

- `01_spatial_benchmark.sh` — Preflight check, Phase 0 preprocessing, Phase 1 baselines (`phase1_all_raw.tsv`), Phase 2 ablations, and cross-platform spatial benchmarks
- `02_scrna_and_wholeslide.sh` — Non-spatial scRNA-seq, whole-slide Xenium, and 5k–200k scaling benchmarks
- `03_summarize_results.sh` — Aggregate unified summary tables
- `04_plotting.sh --archived` — Rebuild all archive-reproducible publication figures

For the isolated final-validation replay (development selection, matched cluster counts, Visium HD colorectal cancer and R/Python parity), see [`code/benchmarks/final_validation/README.md`](code/benchmarks/final_validation/README.md) and [`code/benchmarks/region_recovery/README.md`](code/benchmarks/region_recovery/README.md).

## Key Findings and Granularity Conditions

Statistical comparisons across primary cohorts are aggregated at the **donor level** (equal weight per donor; multiple sections from the same donor are never treated as independent replicates). Across the 10 non-calibration donors (`leiden_estimated_k`, [`results/final_validation/endpoints.tsv`](results/final_validation/endpoints.tsv) and [`results/final_validation/contrasts.tsv`](results/final_validation/contrasts.tsv)):

- **Automatic resolution selection**: small-class (`<= 12%`) F1 increases from `0.168` (Initial) to `0.269` (REALM; `+0.101`, 9/9 eligible donors, Holm `P = 0.0273`), accompanied by finer partitioning (mean `k` from `4.03` to `7.08`) and higher large-domain splitting (split entropy from `0.810` to `1.043` nats, 8/10 donors, Holm `P = 0.0469`).
- **Common reachable cluster counts (`shared_k`)**: when restricted to cluster counts jointly reachable by both methods (156 matched pairs across 10 donors, mean `k = 7.16`, [`results/region_recovery/matched.tsv`](results/region_recovery/matched.tsv)), the small-class F1 advantage disappears (`0.286` initial vs `0.275` REALM), while split entropy drops (`1.234` vs `0.972` nats).

Accordingly, small-region recovery gains under automatic resolution reflect a **granularity-dependent trade-off** rather than an unconditional small-region advantage at equal cluster counts.

## Datasets

| Group | Datasets & Accessions |
| --- | --- |
| Core spatial | [DLPFC (`spatialLIBD`)](https://doi.org/10.1038/s41593-020-00787-0), [HER2st](https://doi.org/10.1038/s41467-021-26271-2), [HBRC1 & Mouse Anterior Brain (10x Genomics)](https://www.10xgenomics.com/datasets), [Melanoma](https://doi.org/10.1158/0008-5472.CAN-18-0747) |
| Single-cell imaging | Xenium ([GSE243168](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE243168) / [GSE243275](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE243275)), [STARmap](https://doi.org/10.1126/science.aat5691), [MERFISH](https://doi.org/10.1126/science.aau5324), [seqFISH](https://doi.org/10.1038/s41587-021-01006-2) |
| Label-free tumour | cSCC ([GSE144240](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE144240) / [GSE144239](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE144239)) |
| scRNA-seq & scaling | Paul15 ([GSE72857](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE72857)), [PBMC 3k](https://doi.org/10.1038/ncomms14049), 5k–200k synthetic benchmarks |

See [`data/README.md`](data/README.md) for cohort notes. Raw data (`data/raw/`), exported figures (`figures/`) and large histology images are excluded from Git tracking.

## License

Original code is released under the [MIT License](LICENSE); author-generated tables and figures are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
