import json
import os
from pathlib import Path
from typing import Dict, List
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import yaml

from prepare_datasets import standardize_and_split_genes


HER2ST_SLICES = ["A1", "B1", "C1", "D1", "E1", "F1", "G2", "H1"]


def build_her2st_extension(raw_dir: Path, out_dir: Path, cfg: Dict) -> List[Dict]:
    records: List[Dict] = []
    tier = "tier2_heldout_validation"
    target_dir = out_dir / "tier2_ext_her2st"
    target_dir.mkdir(parents=True, exist_ok=True)

    for sid in HER2ST_SLICES:
        cnt_path = raw_dir / f"{sid}.tsv.gz"
        lbl_path = raw_dir / f"{sid}_labeled_coordinates.tsv"
        if not (cnt_path.is_file() and lbl_path.is_file()):
            raise FileNotFoundError(f"Missing HER2st raw files for {sid}")

        cnt_df = pd.read_csv(cnt_path, sep="\t", index_col=0)
        lbl_df = pd.read_csv(lbl_path, sep="\t")
        lbl_df = lbl_df.dropna(subset=["x", "y", "label"]).copy()
        lbl_df["label"] = lbl_df["label"].astype(str).str.strip()
        lbl_df = lbl_df[
            ~lbl_df["label"].isin(["", "nan", "NA", "None", "undetermined"])
        ].copy()
        lbl_df["spot_id"] = (
            lbl_df["x"].round().astype(int).astype(str)
            + "x"
            + lbl_df["y"].round().astype(int).astype(str)
        )
        lbl_df = lbl_df.drop_duplicates(subset=["spot_id"]).set_index("spot_id")

        common = cnt_df.index.intersection(lbl_df.index)
        assert len(common) >= 150, f"Too few matched spots for {sid}: {len(common)}"
        sub_cnt = cnt_df.loc[common]
        sub_lbl = lbl_df.loc[common]

        adata = ad.AnnData(X=sparse.csr_matrix(sub_cnt.values.astype(np.float32)))
        adata.obs_names = pd.Index(common.astype(str), dtype="object")
        adata.var_names = pd.Index(sub_cnt.columns.astype(str), dtype="object")
        adata.var_names_make_unique()
        adata.obs["domain"] = sub_lbl["label"].astype(str).values
        adata.obsm["spatial"] = (
            sub_lbl[["pixel_x", "pixel_y"]].astype(np.float64).values
        )
        adata.obs["array_x"] = sub_lbl["x"].astype(float).values
        adata.obs["array_y"] = sub_lbl["y"].astype(float).values

        donor_id = f"HER2_{sid[0]}"
        adata = standardize_and_split_genes(
            adata,
            cfg,
            dataset_name="her2st_breast_cancer",
            donor_id=donor_id,
            slice_id=f"HER2_{sid}",
            tier=tier,
            modality="spatial_st_array",
            contiguous_domains=False,
        )
        out_path = target_dir / f"her2st_{sid}.h5ad"
        adata.write_h5ad(out_path)
        records.append(
            {
                "dataset": "her2st_breast_cancer",
                "tier": tier,
                "modality": "spatial_st_array",
                "donor_id": donor_id,
                "slice_id": f"HER2_{sid}",
                "n_obs": int(adata.n_obs),
                "n_vars": int(adata.n_vars),
                "n_hvg": int(adata.uns["n_hvg"]),
                "n_stavag_heldout": int(adata.uns["n_stavag_heldout"]),
                "n_domains": int(adata.obs["domain"].nunique()),
                "contiguous_domains": False,
                "path": str(out_path),
            }
        )
    return records


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load(
        (repo_root / "data" / "configs" / "benchmark_protocol.yaml").read_text()
    )
    data_root = Path(os.environ.get("REALM_DATA_ROOT", "data"))
    raw_dir = data_root / "raw" / "her2st"
    out_dir = data_root / "processed"
    records = build_her2st_extension(raw_dir, out_dir, cfg)
    df = pd.DataFrame(records)
    df.to_csv(out_dir / "tier2_ext_her2st_summary.tsv", sep="\t", index=False)
    df[["dataset", "tier", "donor_id", "slice_id", "path"]].to_csv(
        out_dir / "tier2_ext_her2st_manifest.tsv", sep="\t", index=False
    )
    print(
        df[
            [
                "donor_id",
                "slice_id",
                "n_obs",
                "n_vars",
                "n_hvg",
                "n_stavag_heldout",
                "n_domains",
            ]
        ].to_string(index=False)
    )
    print(json.dumps({"n_her2st_frozen": len(records)}, indent=2))


if __name__ == "__main__":
    main()
