# REALM Manuscript Analysis

Reproducible analysis, benchmark and plotting code for *REALM: iterative manifold learning for tissue and cell partitioning*.

- **Python package**: [github.com/mengxu98/py-realm](https://github.com/mengxu98/py-realm)
- **R package**: [github.com/mengxu98/realm](https://github.com/mengxu98/realm)

## Setup

Install dependencies and `py-realm` in a Python environment (Python 3.10+ for model fitting; Python 3.11 with `code/requirements/summary.txt` for table aggregation):

```bash
python3 -m venv /path/to/realm-env
source /path/to/realm-env/bin/activate
python -m pip install -r code/requirements/requirements.txt ../py-realm
python code/benchmarks/check_environment.py --require-realm
```

For the R interface, run `R CMD INSTALL ../realm`.

## Datasets

| Group | Datasets & Accessions |
| --- | --- |
| Core spatial | [DLPFC (`spatialLIBD`)](https://doi.org/10.1038/s41593-020-00787-0), [HER2st](https://doi.org/10.1038/s41467-021-26271-2), [HBRC1 & Mouse Anterior Brain (10x Genomics)](https://www.10xgenomics.com/datasets), [Melanoma](https://doi.org/10.1158/0008-5472.CAN-18-0747) |
| Single-cell imaging | Xenium ([GSE243168](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE243168) / [GSE243275](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE243275)), [STARmap](https://doi.org/10.1126/science.aat5691), [MERFISH](https://doi.org/10.1126/science.aau5324), [seqFISH](https://doi.org/10.1038/s41587-021-01006-2) |
| Label-free tumour | cSCC ([GSE144240](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE144240) / [GSE144239](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE144239)) |
| scRNA-seq & scaling | Paul15 ([GSE72857](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE72857)), [PBMC 3k](https://doi.org/10.1038/ncomms14049), 5k–200k synthetic benchmarks |

See [`data/README.md`](data/README.md) for dataset preprocessing notes. Raw data (`data/raw/`), exported figures (`figures/`), large binary arrays (`results/**/*.npz`) and histology images are excluded from Git tracking.

## Entrypoints

- `00_small_sample.sh CLEAN_DIR` downloads public HBRC1 data and runs an end-to-end smoke test with a synthetic control.
- `01_spatial_benchmark.sh --check` checks that required benchmark result tables exist under `results/g5_frozen` and `results/g5_partitions`; pass `--core` with a fresh `REALM_OUT_DIR` to run a new core benchmark.
- `02_scrna_and_wholeslide.sh {trajectory|blocked|whole}` runs the 30-update trajectory / 13-configuration sensitivity (`trajectory`), cross-block withheld-marker (`blocked`), and whole-slide Xenium (`whole`) experiments.
- `03_summarize_results.sh --out NEW_DIR` rebuilds all 17 summary tables from `results/g5_frozen`, `results/g5_partitions` and `results/unified_g5` without refitting models.
- `04_plotting.sh [--archived|--all] OUT_DIR` regenerates publication figures (`--archived` renders the 8 figures that do not require raw H&E images; `--all` renders all 12 figures when histology images are placed under `results/mechanism_biology/histology/`).

## Rebuilding Summaries and Figures

```bash
# Rebuild all 17 summary tables into a temporary directory
WORK=$(mktemp -d)
bash 01_spatial_benchmark.sh --check
bash 03_summarize_results.sh --out "$WORK/tables"
diff -r results/g5_summary "$WORK/tables"

# Regenerate figures from archived results
bash 04_plotting.sh --archived "$WORK/figures"
```

## Harmonized G5 Evaluation Protocol

All compared embeddings (REALM, internal controls, CPU/GPU baselines and Tessera tile means) are evaluated through `code/benchmarks/g5_protocol.py` using exact float64 Euclidean search (self plus up to 15 non-self neighbours) to construct a common UMAP fuzzy graph, followed by cosine-silhouette automatic Leiden, target-$K$ Leiden, embedding-direct diagonal GMM and $k$-means across five seeds (`11, 19, 29, 41, 53`). Isolated scaling measurements use `python code/benchmarks/profile_scaling.py N` for `N ∈ {5000, 20000, 50000, 100000, 200000}` on 8 OpenMP threads with single-threaded BLAS.

## License

Original code is released under the [MIT License](LICENSE). Author-generated tables and figures are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party datasets, annotations and software remain subject to their respective licenses.
