# REALM Manuscript Analysis

Reproducible analysis, benchmark and plotting code for *REALM: iterative manifold learning for tissue and cell partitioning*.

- **R package**: [github.com/mengxu98/realm](https://github.com/mengxu98/realm)
- **Python package**: [github.com/mengxu98/py-realm](https://github.com/mengxu98/py-realm)
- **Plotting style**: [github.com/mengxu98/py-thisplot](https://github.com/mengxu98/py-thisplot)

## Setup

```bash
pip install -r code/requirements/requirements.txt
```

## Datasets

| Group | Datasets & Accessions |
| --- | --- |
| Core spatial | [DLPFC (`spatialLIBD`)](https://doi.org/10.1038/s41593-020-00787-0), [HER2st](https://doi.org/10.1038/s41467-021-26271-2), [HBRC1 & Mouse Anterior Brain (10x Genomics)](https://www.10xgenomics.com/datasets), [Melanoma](https://doi.org/10.1158/0008-5472.CAN-18-0747) |
| Single-cell imaging | Xenium ([GSE243168](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE243168) / [GSE243275](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE243275)), [STARmap](https://doi.org/10.1126/science.aat5691), [MERFISH](https://doi.org/10.1126/science.aau5324), [seqFISH](https://doi.org/10.1038/s41587-021-01006-2) |
| Label-free tumour | cSCC ([GSE144240](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE144240) / [GSE144239](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE144239)) |
| scRNA-seq & scaling | Paul15 ([GSE72857](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE72857)), [PBMC 3k](https://doi.org/10.1038/ncomms14049), 5k–200k synthetic benchmarks |

See [`data/README.md`](data/README.md) for cohort notes. Raw data (`data/raw/`), exported figures (`figures/`) and large histology images are excluded from Git tracking.

## Entrypoints

- `bash 00_small_sample.sh <clean_dir>` — Clean-directory smoke run using `py-realm` on public HBRC1 and a synthetic control
- `bash 01_spatial_benchmark.sh` — Unified UMAP 15-NN spatial benchmarks (reads `REALM_DATA_ROOT`, writes `REALM_OUT_DIR`)
- `bash 02_scrna_and_wholeslide.sh` — Non-spatial scRNA-seq, whole-slide Xenium and scaling benchmarks
- `bash 03_summarize_results.sh` — Aggregate summary tables from `REALM_OUT_DIR/unified_g5` (defaults to archived `results/unified_g5`)
- `bash 04_plotting.sh [--archived] [out_dir]` — Rebuild figures from `REALM_OUT_DIR` (`--archived` skips excluded H&E histology panels)

## License

Original code is released under the [MIT License](LICENSE); author-generated tables and figures are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
