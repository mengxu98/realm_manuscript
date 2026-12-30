import argparse
import json
import os
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import anndata as ad
import h5py
import numpy as np
from check_environment import feature_mask
import pandas as pd
import scanpy as sc
from scipy import sparse
import yaml


MAYNARD_DONOR_MAP = {
    "151507": ("Br5292", "tier1_dev"),
    "151508": ("Br5292", "tier1_dev"),
    "151509": ("Br5292", "tier1_dev"),
    "151510": ("Br5292", "tier1_dev"),
    "151669": ("Br5595", "tier2_heldout_validation"),
    "151670": ("Br5595", "tier2_heldout_validation"),
    "151671": ("Br5595", "tier2_heldout_validation"),
    "151672": ("Br5595", "tier2_heldout_validation"),
    "151673": ("Br8100", "tier2_heldout_validation"),
    "151674": ("Br8100", "tier2_heldout_validation"),
    "151675": ("Br8100", "tier2_heldout_validation"),
    "151676": ("Br8100", "tier2_heldout_validation"),
}


def read_10x_h5_manual(h5_path: Path) -> ad.AnnData:
    with h5py.File(h5_path, "r") as f:
        grp = f["matrix"]
        data = grp["data"][:]
        indices = grp["indices"][:]
        indptr = grp["indptr"][:]
        shape = tuple(int(x) for x in grp["shape"][:])
        barcodes = [
            b.decode("utf-8") if isinstance(b, bytes) else str(b)
            for b in grp["barcodes"][:]
        ]
        feat_grp = grp["features"]
        gene_names = [
            g.decode("utf-8") if isinstance(g, bytes) else str(g)
            for g in feat_grp["name"][:]
        ]
        gene_ids = [
            g.decode("utf-8") if isinstance(g, bytes) else str(g)
            for g in feat_grp["id"][:]
        ]
    mat = (
        sparse.csc_matrix((data, indices, indptr), shape=shape)
        .T.tocsr()
        .astype(np.float32)
    )
    adata = ad.AnnData(X=mat)
    adata.obs_names = pd.Index(barcodes, dtype="object")
    adata.var_names = pd.Index(gene_names, dtype="object")
    adata.var["gene_id"] = gene_ids
    adata.var_names_make_unique()
    return adata


def standardize_and_split_genes(
    adata: ad.AnnData,
    cfg: Dict,
    dataset_name: str,
    donor_id: str,
    slice_id: str,
    tier: str,
    modality: str,
    contiguous_domains: bool,
) -> ad.AnnData:
    prep = cfg["preprocessing"]
    adata = adata.copy()
    if sparse.issparse(adata.X):
        adata.X = adata.X.tocsr().astype(np.float32)
    else:
        adata.X = np.asarray(adata.X, dtype=np.float32)
    sc.pp.filter_cells(adata, min_genes=int(prep["min_genes_per_spot"]))
    sc.pp.filter_genes(adata, min_cells=int(prep["min_cells_per_gene"]))
    adata.layers["raw_counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=float(prep["target_sum"]))
    if prep.get("log1p", True):
        sc.pp.log1p(adata)

    n_hvg = min(int(prep["n_hvg"]), max(1, adata.n_vars // 2))
    try:
        sc.pp.highly_variable_genes(adata, n_top_genes=n_hvg, flavor="seurat")
    except Exception:
        X_arr = adata.X.toarray() if sparse.issparse(adata.X) else np.asarray(adata.X)
        variances = np.var(X_arr, axis=0)
        top_idx = np.argsort(variances)[::-1][:n_hvg]
        hv = np.zeros(adata.n_vars, dtype=bool)
        hv[top_idx] = True
        adata.var["highly_variable"] = hv

    hv_mask = feature_mask(adata)
    non_hv_idx = np.where(~hv_mask)[0]
    max_stavag = int(prep["stavag_heldout_genes"]["max_genes"])
    stavag_mask = np.zeros(adata.n_vars, dtype=bool)
    if len(non_hv_idx) > 0:
        sub_X = adata.X[:, non_hv_idx]
        if sparse.issparse(sub_X):
            mean = np.asarray(sub_X.mean(axis=0)).ravel()
            mean_sq = np.asarray(sub_X.power(2).mean(axis=0)).ravel()
            var_non_hv = np.maximum(mean_sq - mean * mean, 0.0)
        else:
            var_non_hv = np.var(sub_X, axis=0)
        order = np.argsort(var_non_hv)[::-1][: min(max_stavag, len(non_hv_idx))]
        stavag_mask[non_hv_idx[order]] = True

    assert not np.any(hv_mask & stavag_mask), (
        "HVG and STAVAG held-out genes must be strictly disjoint"
    )
    adata.var["stavag_heldout"] = stavag_mask

    adata.obs["dataset"] = dataset_name
    adata.obs["donor_id"] = donor_id
    adata.obs["slice_id"] = slice_id
    adata.obs["tier"] = tier
    adata.obs["modality"] = modality
    adata.uns["protocol_version"] = cfg["protocol_version"]
    adata.uns["contiguous_domains"] = bool(contiguous_domains)
    adata.uns["n_hvg"] = int(np.sum(hv_mask))
    adata.uns["n_stavag_heldout"] = int(np.sum(stavag_mask))

    if sparse.issparse(adata.X):
        assert np.all(np.isfinite(adata.X.data)), f"Non-finite values in {slice_id}"
    else:
        assert np.all(np.isfinite(adata.X)), f"Non-finite values in {slice_id}"
    return adata


def build_maynard_dlpfc(src_root: Path, out_dir: Path, cfg: Dict) -> List[Dict]:
    records: List[Dict] = []
    layer_df = pd.read_csv(
        src_root / "layer_map.tsv",
        sep="\t",
        header=None,
        names=["barcode", "slice_id", "domain"],
    )
    layer_df["slice_id"] = layer_df["slice_id"].astype(str)
    for slice_id, (donor_id, tier) in MAYNARD_DONOR_MAP.items():
        sdir = src_root / slice_id
        if not sdir.is_dir():
            continue
        adata = read_10x_h5_manual(sdir / "counts.h5")
        pos_df = pd.read_csv(
            sdir / "positions.csv",
            header=None,
            names=[
                "barcode",
                "in_tissue",
                "array_row",
                "array_col",
                "pxl_row",
                "pxl_col",
            ],
        ).set_index("barcode")
        sub_lbl = layer_df[layer_df["slice_id"] == slice_id].set_index("barcode")[
            "domain"
        ]
        common = adata.obs_names.intersection(pos_df.index)
        adata = adata[common].copy()
        pos_aligned = pos_df.loc[common]
        adata.obs["in_tissue"] = pos_aligned["in_tissue"].astype(int).values
        adata.obs["array_row"] = pos_aligned["array_row"].astype(float).values
        adata.obs["array_col"] = pos_aligned["array_col"].astype(float).values
        adata.obsm["spatial"] = (
            pos_aligned[["pxl_col", "pxl_row"]].astype(np.float64).values
        )
        labels = sub_lbl.reindex(common).fillna("UNLABELED").astype(str).values
        adata.obs["domain"] = labels
        adata = adata[adata.obs["domain"] != "UNLABELED"].copy()
        adata = standardize_and_split_genes(
            adata,
            cfg,
            dataset_name="maynard_dlpfc",
            donor_id=donor_id,
            slice_id=slice_id,
            tier=tier,
            modality="spatial_visium",
            contiguous_domains=True,
        )
        out_path = out_dir / tier / f"maynard_dlpfc_{slice_id}.h5ad"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        adata.write_h5ad(out_path)
        records.append(
            {
                "dataset": "maynard_dlpfc",
                "tier": tier,
                "modality": "spatial_visium",
                "donor_id": donor_id,
                "slice_id": slice_id,
                "n_obs": int(adata.n_obs),
                "n_vars": int(adata.n_vars),
                "n_hvg": int(adata.uns["n_hvg"]),
                "n_stavag_heldout": int(adata.uns["n_stavag_heldout"]),
                "n_domains": int(adata.obs["domain"].nunique()),
                "contiguous_domains": True,
                "path": str(out_path),
            }
        )
    return records


def _generate_synthetic_spatial(
    name: str,
    donor_id: str,
    tier: str,
    mode: str,
    contiguous: bool,
    seed: int,
    cfg: Dict,
    out_dir: Path,
) -> Dict:
    rng = np.random.default_rng(seed)
    grid_h, grid_w = 50, 50
    n_obs = grid_h * grid_w
    xs, ys = np.meshgrid(np.linspace(0.0, 1.0, grid_w), np.linspace(0.0, 1.0, grid_h))
    coords = np.column_stack([xs.ravel(), ys.ravel()])
    x, y = coords[:, 0], coords[:, 1]

    if mode == "thin_curved":
        wave = y - 0.14 * np.sin(2.0 * np.pi * x)
        dom = np.zeros(n_obs, dtype=np.int64)
        dom[wave >= 0.22] = 1
        dom[wave >= 0.42] = 2
        dom[wave >= 0.49] = 3
        dom[wave >= 0.72] = 4
        dropout_rate = 0.25
        signal_scale = 1.6
    elif mode == "disjoint_niches":
        dom = np.zeros(n_obs, dtype=np.int64)
        dom[x > 0.5] = 1
        centers = [(0.22, 0.25), (0.78, 0.75), (0.25, 0.78), (0.75, 0.22), (0.50, 0.50)]
        for idx_c, (cx, cy) in enumerate(centers):
            r2 = (x - cx) ** 2 + (y - cy) ** 2
            dom[r2 < 0.014] = 2 if idx_c < 3 else 3
        dropout_rate = 0.28
        signal_scale = 1.5
    elif mode == "high_dropout":
        wave = y - 0.10 * np.cos(2.5 * np.pi * x)
        dom = np.digitize(wave, [0.20, 0.40, 0.50, 0.75])
        dropout_rate = 0.55
        signal_scale = 1.35
    elif mode == "clean_blocks":
        dom = (x > 0.5).astype(np.int64) + 2 * (y > 0.5).astype(np.int64)
        dropout_rate = 0.05
        signal_scale = 2.6
    else:
        dom = np.digitize(y, [0.25, 0.50, 0.75])
        dropout_rate = 0.05
        signal_scale = 2.6

    n_domains = int(len(np.unique(dom)))
    n_genes = 600
    n_signal = 180
    base_rate = rng.uniform(0.4, 1.0, size=n_genes)
    domain_effects = np.zeros((n_domains, n_genes), dtype=np.float64)
    block = n_signal // n_domains
    for c in range(n_domains):
        start = c * block
        end = min(n_signal, (c + 1) * block)
        domain_effects[c, start:end] = signal_scale
    grad_genes = slice(n_signal, n_signal + 60)
    lam = np.exp(np.log(base_rate)[None, :] + domain_effects[dom])
    lam[:, grad_genes] *= np.exp(0.6 * y[:, None])
    counts = rng.poisson(lam).astype(np.float32)
    drop_mask = rng.uniform(0.0, 1.0, size=counts.shape) < dropout_rate
    counts[drop_mask] = 0.0

    adata = ad.AnnData(X=sparse.csr_matrix(counts))
    adata.obs_names = pd.Index(
        [f"{name}_spot_{i}" for i in range(n_obs)], dtype="object"
    )
    adata.var_names = pd.Index(
        [f"Gene_{j:04d}" for j in range(n_genes)], dtype="object"
    )
    adata.obs["domain"] = [f"D{int(c)}" for c in dom]
    adata.obsm["spatial"] = coords
    cfg_syn = json.loads(json.dumps(cfg))
    cfg_syn["preprocessing"]["n_hvg"] = 250
    cfg_syn["preprocessing"]["stavag_heldout_genes"]["max_genes"] = 250
    adata = standardize_and_split_genes(
        adata,
        cfg_syn,
        dataset_name="synthetic_manifold",
        donor_id=donor_id,
        slice_id=name,
        tier=tier,
        modality="spatial_synthetic",
        contiguous_domains=contiguous,
    )
    out_path = out_dir / tier / f"synthetic_{name}.h5ad"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out_path)
    return {
        "dataset": "synthetic_manifold",
        "tier": tier,
        "modality": "spatial_synthetic",
        "donor_id": donor_id,
        "slice_id": name,
        "n_obs": int(adata.n_obs),
        "n_vars": int(adata.n_vars),
        "n_hvg": int(adata.uns["n_hvg"]),
        "n_stavag_heldout": int(adata.uns["n_stavag_heldout"]),
        "n_domains": int(adata.obs["domain"].nunique()),
        "contiguous_domains": contiguous,
        "path": str(out_path),
    }


def _download_file(url: str, dest: Path, timeout: int = 120, retries: int = 3) -> bool:
    if dest.is_file() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(max(1, retries)):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "REALM-DataPrep/1.0"}
            )
            with (
                urllib.request.urlopen(req, timeout=timeout) as resp,
                dest.open("wb") as out,
            ):
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            if dest.stat().st_size > 0:
                return True
        except Exception:
            if dest.exists():
                dest.unlink()
    return False


def try_build_hbrc1(
    raw_dir: Path, out_dir: Path, cfg: Dict
) -> Tuple[Optional[Dict], str]:
    hdir = raw_dir / "hbrc1"
    h5_url = "https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Breast_Cancer_Block_A_Section_1/V1_Breast_Cancer_Block_A_Section_1_filtered_feature_bc_matrix.h5"
    spatial_url = "https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Breast_Cancer_Block_A_Section_1/V1_Breast_Cancer_Block_A_Section_1_spatial.tar.gz"
    meta_urls = [
        "https://raw.githubusercontent.com/JinmiaoChenLab/SEDR_analyses/master/data/BRCA1/metadata.tsv",
        "https://cdn.jsdelivr.net/gh/JinmiaoChenLab/SEDR_analyses@master/data/BRCA1/metadata.tsv",
        "https://fastly.jsdelivr.net/gh/JinmiaoChenLab/SEDR_analyses@master/data/BRCA1/metadata.tsv",
    ]
    ok_h5 = _download_file(h5_url, hdir / "filtered_feature_bc_matrix.h5")
    ok_sp = _download_file(spatial_url, hdir / "spatial.tar.gz")
    ok_meta = False
    for u in meta_urls:
        if _download_file(u, hdir / "metadata.tsv", timeout=15, retries=1):
            ok_meta = True
            break
    if not (ok_h5 and ok_sp and ok_meta):
        return None, f"download_incomplete(h5={ok_h5},spatial={ok_sp},meta={ok_meta})"

    import tarfile

    with h5py.File(hdir / "filtered_feature_bc_matrix.h5", "r") as hf:
        if "matrix" not in hf:
            return None, "invalid_h5_missing_matrix"
    with tarfile.open(hdir / "spatial.tar.gz", "r:gz") as tf:
        tf.extractall(hdir)
    pos_candidates = list(hdir.rglob("tissue_positions_list.csv"))
    if not pos_candidates:
        return None, "missing_tissue_positions_list.csv"
    adata = read_10x_h5_manual(hdir / "filtered_feature_bc_matrix.h5")
    pos_df = pd.read_csv(
        pos_candidates[0],
        header=None,
        names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"],
    ).set_index("barcode")
    meta_df = pd.read_csv(hdir / "metadata.tsv", sep="\t")
    if "ID" in meta_df.columns:
        meta_df = meta_df.set_index("ID")
    elif meta_df.columns[0] not in ("fine_annot_type", "annot_type", "ground_truth"):
        meta_df = meta_df.set_index(meta_df.columns[0])
    label_col = next(
        (
            c
            for c in ("fine_annot_type", "annot_type", "ground_truth")
            if c in meta_df.columns
        ),
        None,
    )
    if label_col is None:
        return None, f"missing_label_column({list(meta_df.columns)})"
    common = adata.obs_names.intersection(pos_df.index).intersection(meta_df.index)
    adata = adata[common].copy()
    pos_aligned = pos_df.loc[common]
    adata.obsm["spatial"] = (
        pos_aligned[["pxl_col", "pxl_row"]].astype(np.float64).values
    )
    adata.obs["array_row"] = pos_aligned["array_row"].astype(float).values
    adata.obs["array_col"] = pos_aligned["array_col"].astype(float).values
    adata.obs["domain"] = meta_df.loc[common, label_col].astype(str).values
    if "annot_type" in meta_df.columns:
        adata.obs["domain_coarse"] = (
            meta_df.loc[common, "annot_type"].astype(str).values
        )
    adata = adata[~adata.obs["domain"].isin(["nan", "NA", "None", ""])].copy()
    adata = standardize_and_split_genes(
        adata,
        cfg,
        dataset_name="hbrc1_visium",
        donor_id="HBRC1",
        slice_id="V1_Breast_Cancer_Block_A_Section_1",
        tier="tier1_dev",
        modality="spatial_visium",
        contiguous_domains=False,
    )
    out_path = out_dir / "tier1_dev" / "hbrc1_visium_blockA_sec1.h5ad"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out_path)
    return {
        "dataset": "hbrc1_visium",
        "tier": "tier1_dev",
        "modality": "spatial_visium",
        "donor_id": "HBRC1",
        "slice_id": "V1_Breast_Cancer_Block_A_Section_1",
        "n_obs": int(adata.n_obs),
        "n_vars": int(adata.n_vars),
        "n_hvg": int(adata.uns["n_hvg"]),
        "n_stavag_heldout": int(adata.uns["n_stavag_heldout"]),
        "n_domains": int(adata.obs["domain"].nunique()),
        "contiguous_domains": False,
        "path": str(out_path),
    }, "ok"


def try_build_scrna_paul15(
    raw_dir: Path, out_dir: Path, cfg: Dict
) -> Tuple[Optional[Dict], str]:
    sc.settings.datasetdir = raw_dir / "scanpy_cache"
    sc.settings.datasetdir.mkdir(parents=True, exist_ok=True)
    try:
        adata = sc.datasets.paul15()
    except Exception as exc:
        return None, f"scanpy_paul15_error({exc})"
    adata.obs["domain"] = adata.obs["paul15_clusters"].astype(str).values
    cfg_sc = json.loads(json.dumps(cfg))
    cfg_sc["preprocessing"]["n_hvg"] = min(1500, adata.n_vars // 2)
    cfg_sc["preprocessing"]["stavag_heldout_genes"]["max_genes"] = min(
        1500, adata.n_vars // 2
    )
    adata = standardize_and_split_genes(
        adata,
        cfg_sc,
        dataset_name="paul15_scrna",
        donor_id="paul15_bone_marrow",
        slice_id="paul15",
        tier="tier3_locked_test_and_controls",
        modality="scrna_marsseq",
        contiguous_domains=False,
    )
    out_path = (
        out_dir / "tier3_locked_test_and_controls" / "paul15_scrna_secondary.h5ad"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out_path)
    return {
        "dataset": "paul15_scrna",
        "tier": "tier3_locked_test_and_controls",
        "modality": "scrna_marsseq",
        "donor_id": "paul15_bone_marrow",
        "slice_id": "paul15",
        "n_obs": int(adata.n_obs),
        "n_vars": int(adata.n_vars),
        "n_hvg": int(adata.uns["n_hvg"]),
        "n_stavag_heldout": int(adata.uns["n_stavag_heldout"]),
        "n_domains": int(adata.obs["domain"].nunique()),
        "contiguous_domains": False,
        "path": str(out_path),
    }, "ok"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download, verify, and preprocess Phase 0 spatial/scRNA inputs."
    )
    parser.add_argument("--data-root", default=None, help="Override REALM_DATA_ROOT.")
    parser.add_argument(
        "--only",
        choices=["all", "small_sample", "hbrc1", "synthetic", "paul15", "maynard"],
        default="all",
        help="Dataset subset to prepare (small_sample downloads public HBRC1 Visium + 1 synthetic control).",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load(
        (repo_root / "data" / "configs" / "benchmark_protocol.yaml").read_text()
    )
    data_root = Path(args.data_root or os.environ.get("REALM_DATA_ROOT", "data"))
    raw_dir = data_root / "raw"
    out_dir = data_root / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict] = []
    status_log: Dict[str, str] = {}

    if args.only in ("all", "maynard"):
        maynard_src = Path(
            os.environ.get("REALM_MAYNARD_SRC", str(raw_dir / "maynard_dlpfc"))
        )
        if maynard_src.is_dir():
            rec_m = build_maynard_dlpfc(maynard_src, out_dir, cfg)
            records.extend(rec_m)
            status_log["maynard_dlpfc"] = f"ok({len(rec_m)}_slices)"
        else:
            status_log["maynard_dlpfc"] = "source_missing"

    if args.only in ("all", "synthetic", "small_sample"):
        syn_specs = (
            [
                (
                    "syn_clean_blocks",
                    "syn_ctrl_01",
                    "tier3_locked_test_and_controls",
                    "clean_blocks",
                    True,
                    201,
                )
            ]
            if args.only == "small_sample"
            else [
                (
                    "syn_thin_curved",
                    "syn_dev_01",
                    "tier1_dev",
                    "thin_curved",
                    True,
                    101,
                ),
                (
                    "syn_disjoint_niches",
                    "syn_dev_02",
                    "tier1_dev",
                    "disjoint_niches",
                    False,
                    102,
                ),
                (
                    "syn_high_dropout",
                    "syn_dev_03",
                    "tier1_dev",
                    "high_dropout",
                    True,
                    103,
                ),
                (
                    "syn_clean_blocks",
                    "syn_ctrl_01",
                    "tier3_locked_test_and_controls",
                    "clean_blocks",
                    True,
                    201,
                ),
                (
                    "syn_clean_layers",
                    "syn_ctrl_02",
                    "tier3_locked_test_and_controls",
                    "clean_layers",
                    True,
                    202,
                ),
            ]
        )
        for name, donor_id, tier, mode, contig, seed in syn_specs:
            records.append(
                _generate_synthetic_spatial(
                    name, donor_id, tier, mode, contig, seed, cfg, out_dir
                )
            )
        status_log["synthetic_manifold"] = f"ok({len(syn_specs)}_slices)"

    if args.only in ("all", "hbrc1", "small_sample"):
        hbrc_rec, hbrc_st = try_build_hbrc1(raw_dir, out_dir, cfg)
        status_log["hbrc1_visium"] = hbrc_st
        if hbrc_rec is not None:
            records.append(hbrc_rec)
        elif args.only in ("hbrc1", "small_sample"):
            raise RuntimeError(
                f"Failed to download or verify public HBRC1 sample: {hbrc_st}"
            )

    if args.only in ("all", "paul15"):
        sc_rec, sc_st = try_build_scrna_paul15(raw_dir, out_dir, cfg)
        status_log["paul15_scrna"] = sc_st
        if sc_rec is not None:
            records.append(sc_rec)

    df = pd.DataFrame(records)
    df.to_csv(out_dir / "dataset_summary.tsv", sep="\t", index=False)
    manifest_df = df[["dataset", "tier", "donor_id", "slice_id", "path"]]
    manifest_df.to_csv(out_dir / "primary_manifest.tsv", sep="\t", index=False)
    (out_dir / "phase0_build_status.json").write_text(json.dumps(status_log, indent=2))
    print(
        json.dumps({"n_datasets_frozen": len(records), "status": status_log}, indent=2)
    )


if __name__ == "__main__":
    main()
