# REALM input register

Development used five sections from HBRC1 and Br5292. The other 16 primary sections were reviewed before this analysis. They represent two cortical donors and eight breast cancer patients. Terminology in historical configuration files describes the original partition only.

## Additional inputs

- [Ji et al., Cell 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7391009/), [GSE144240](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE144240), GSM4284316–GSM4284327. The twelve ST sections represent four patients with cutaneous squamous cell carcinoma. Of 8,691 selected positions, 8,671 matched expression rows. Registered RGB image patches and 16 genes were withheld for prediction. See the [analysis](../code/benchmarks/balance/README.md) and `results/balance/prepare.tsv`.

- [Visium HD human colorectal cancer](https://www.10xgenomics.com/datasets/visium-hd-cytassist-gene-expression-libraries-of-human-crc) and [16-µm pathology annotations](https://zenodo.org/records/11077886) cover one specimen. All 137,051 filtered barcodes matched. Exclude three Outside bins from scoring. Report the whole section and 32 non-overlapping tiles separately.
- MERFISH uses 73,655 cells across 12 Bregma levels from one mouse. The Squidpy seqFISH object contains 19,416 cells. The targets are `Cell_class` and `celltype_mapped_refined`, respectively. These are cell-type comparisons.
- Xenium matrices are from [GSE243168](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE243168), GSM7780153 and GSM7780154, two sections of one tumour. Supervised labels come from `GSE243275_Barcode_Cell_Type_Matrices.xlsx` in [GSE243275](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE243275). Prior processing excluded unlabeled, omitted and hybrid entries. Earlier ROIs were selected using label diversity. Current comparisons use the complete filtered sections for scale and four coordinate-selected 3,000-cell windows per section for sensitivity.
- Primary manifests are stored in `data/manifests/`. See [the workflow](../code/benchmarks/final_validation/README.md) for the data layout.

## Original cohort register

| Tier | Cohort | Technology | Size / Domains | Public Source |
| --- | --- | --- | --- | --- |
| Tier 1 (Dev) | Human Breast Cancer HBRC1 | 10x Visium | 3,798 spots, 20 domains | 10x Genomics |
| Tier 1 (Dev) | Human DLPFC (Br5292, 4 slices) | 10x Visium | 17,985 spots, 7 layers | `spatialLIBD` (Maynard *et al.*, 2021) |
| Tier 2 (Retrospective) | Human DLPFC (Br5595 & Br8100, 8 slices) | 10x Visium | 29,394 spots, 5–7 layers | `spatialLIBD` (Maynard *et al.*, 2021) |
| Tier 2 (Retrospective) | HER2-positive Breast Cancer (A1–H1, 8 patients) | ST (HER2st) | 3,153 spots, 3–6 domains | Andersson *et al.*, 2021 |
| Tier 3 (Archived) | Human Breast Cancer ROIs & Whole Slides (Rep1, Rep2) | 10x Xenium | 10,762 ROI / 272,513 whole-slide cells | GSE243168 and GSE243275 (Janesick *et al.*, 2023) |
| Tier 3 (Archived) | Mouse Visual Cortex | STARmap | 1,207 cells, 7 layers | Wang *et al.*, 2018 |
| Tier 3 (Archived) | Mouse Sagittal Anterior Brain | 10x Visium | 2,695 spots, 52 Allen regions | 10x Genomics |
| Tier 3 (Archived) | Cutaneous Melanoma (Stage III) | ST | 280 spots, 4 domains | Thrane *et al.*, 2018 |
| Tier 3 (scRNA) | Mouse Myeloid Progenitors ($\omega = 0$) | MARS-seq | 2,730 cells, 19 states | GSE72857 (Paul *et al.*, 2015) |
| Tier 3 (scRNA) | Human PBMC 3k ($\omega = 0$) | 10x Chromium | 2,638 cells, 8 cell types | 10x Genomics (Zheng *et al.*, 2017) |
