"""Summarize Tessera benchmark results alongside the 10 existing CPU/GPU methods."""

from pathlib import Path
import pandas as pd
import numpy as np

RESULTS_ROOT = Path(__file__).resolve().parents[3] / "results"
GRAPH_ROOT = RESULTS_ROOT / "graph_readout"
TESS_ROOT = RESULTS_ROOT / "tessera_comparison"


def dmean(df, col="macro"):
    if len(df) == 0:
        return np.nan
    s1 = df.groupby(["donor", "sample"], as_index=False)[col].mean()
    s2 = s1.groupby("donor", as_index=False)[col].mean()
    return float(s2[col].mean())


def main():
    cpu = pd.read_table(GRAPH_ROOT / "partA_graphs.tsv")
    nat = pd.read_table(GRAPH_ROOT / "partB_native.tsv")
    gpus = [
        pd.read_table(GRAPH_ROOT / f"{m}_graphs.tsv")
        for m in ("STAGATE", "GraphST", "SEDR")
    ]
    t_def = pd.read_table(TESS_ROOT / "tessera_26sections_default.tsv")
    t_fine = pd.read_table(TESS_ROOT / "tessera_26sections_fine15.tsv")

    cols = [
        "sample",
        "cohort",
        "donor",
        "seed",
        "method",
        "graph",
        "protocol",
        "macro",
        "ari",
        "nmi",
        "n_clusters",
        "split",
        "merge",
        "false_cut",
        "missed_cut",
        "cut_f1",
        "island_iou",
    ]
    all_df = pd.concat(
        [d.reindex(columns=cols) for d in [cpu] + gpus + [t_def, t_fine]],
        ignore_index=True,
    )

    cohorts = [
        ("DLPFC_8", lambda d: d["cohort"] == "DLPFC_noncal"),
        ("HER2st_8", lambda d: d["cohort"] == "HER2st"),
        ("STARmap", lambda d: d["cohort"] == "STARmap"),
        ("MouseBrain", lambda d: d["cohort"] == "MouseBrain"),
        ("Melanoma", lambda d: d["cohort"] == "Melanoma"),
        ("XeniumROI", lambda d: d["cohort"] == "XeniumROI"),
        ("HBRC1", lambda d: d["cohort"] == "HBRC1"),
    ]
    noncal6 = ["DLPFC_8", "HER2st_8", "STARmap", "MouseBrain", "Melanoma", "XeniumROI"]
    all7 = noncal6 + ["HBRC1"]
    order = [
        "REALM",
        "Initial",
        "GraphPCA",
        "BANKSY_0.2",
        "BANKSY_0.8",
        "CellCharter_agg",
        "PCA",
        "STAGATE",
        "GraphST",
        "SEDR",
        "Tessera_tile_max50_min5",
        "Tessera_tile_max15_min3",
    ]

    for proto, gname, title in [
        (
            "auto_leiden",
            "G5_umap_fuzzy",
            "TABLE 1(a): AUTO LEIDEN — UMAP 15-NN (G5) MACRO F1",
        ),
        (
            "exact_leiden",
            "G5_umap_fuzzy",
            "TABLE 1(b): EXACT-K LEIDEN — UMAP 15-NN (G5) MACRO F1",
        ),
        ("auto_leiden", "G1_global_avg", "AUTO LEIDEN — GLOBAL-BW (G1) MACRO F1"),
        ("exact_leiden", "G1_global_avg", "EXACT-K LEIDEN — GLOBAL-BW (G1) MACRO F1"),
        ("gmm_oracle_k", "none", "GMM ORACLE-K MACRO F1"),
        ("kmeans_oracle_k", "none", "K-MEANS ORACLE-K MACRO F1"),
    ]:
        print("\n" + "=" * 115)
        print(title)
        print("=" * 115)
        rows = []
        for m in order:
            sub = all_df[
                (all_df["method"] == m)
                & (all_df["protocol"] == proto)
                & (all_df["graph"] == gname)
            ]
            r = {"method": m}
            for c, fn in cohorts:
                r[c] = dmean(sub[fn(sub)], "macro")
            r["DLPFC_12"] = dmean(
                sub[sub["cohort"].isin(["DLPFC_cal", "DLPFC_noncal"])], "macro"
            )
            r["Mean6"] = sum(r[c] for c in noncal6) / 6.0
            r["Mean7"] = sum(r[c] for c in all7) / 7.0
            r["Mean6_ARI"] = (
                sum(dmean(sub[fn(sub)], "ari") for c, fn in cohorts[:6]) / 6.0
            )
            r["Mean7_ARI"] = sum(dmean(sub[fn(sub)], "ari") for c, fn in cohorts) / 7.0
            rows.append(r)
        print(pd.DataFrame(rows).set_index("method").round(3).to_string())

    # Tessera tile diagnostics & boundary metrics
    print("\n" + "=" * 115)
    print(
        "TESSERA DIAGNOSTICS BY COHORT (default max50_min5 vs fine max15_min3, G5 exact_leiden)"
    )
    print("=" * 115)
    for label, df_t in [("default (max50_min5)", t_def), ("fine (max15_min3)", t_fine)]:
        print(f"\n--- {label} ---")
        sub = df_t[
            (df_t["graph"] == "G5_umap_fuzzy") & (df_t["protocol"] == "exact_leiden")
        ]
        rows = []
        for c, fn in cohorts + [
            ("DLPFC_12", lambda d: d["cohort"].isin(["DLPFC_cal", "DLPFC_noncal"]))
        ]:
            sc = sub[fn(sub)]
            rows.append(
                dict(
                    cohort=c,
                    n_cells=sc["n_cells"].mean(),
                    n_tiles=sc["n_tiles"].mean(),
                    med_tile_sz=sc["med_tile_size"].mean(),
                    n_pruned=sc["n_pruned"].mean(),
                    purity=dmean(sc, "tile_purity"),
                    macro=dmean(sc, "macro"),
                    ari=dmean(sc, "ari"),
                    cut_f1=dmean(sc, "cut_f1"),
                    false_cut=dmean(sc, "false_cut"),
                    missed_cut=dmean(sc, "missed_cut"),
                    island_iou=dmean(sc, "island_iou"),
                    fit_s=sc["fit_s"].mean(),
                )
            )
        print(pd.DataFrame(rows).set_index("cohort").round(3).to_string())

    # Boundary metrics comparison on 10 non-calibration core donors (DLPFC_noncal + HER2st)
    print("\n" + "=" * 115)
    print(
        "BOUNDARY & SMALL-REGION METRICS ON 10 NON-CALIBRATION CORE DONORS (G5 exact_leiden)"
    )
    print("=" * 115)
    core10 = all_df[
        (all_df["cohort"].isin(["DLPFC_noncal", "HER2st"]))
        & (all_df["graph"] == "G5_umap_fuzzy")
        & (all_df["protocol"] == "exact_leiden")
    ]
    brows = []
    for m in order:
        sm = core10[core10["method"] == m]
        brows.append(
            dict(
                method=m,
                macro=dmean(sm, "macro"),
                ari=dmean(sm, "ari"),
                cut_f1=dmean(sm, "cut_f1"),
                false_cut=dmean(sm, "false_cut"),
                missed_cut=dmean(sm, "missed_cut"),
                island_iou=dmean(sm, "island_iou"),
                split=dmean(sm, "split"),
                merge=dmean(sm, "merge"),
            )
        )
    print(pd.DataFrame(brows).set_index("method").round(3).to_string())

    ws_path = TESS_ROOT / "tessera_wholeslide_xenium.tsv"
    if ws_path.exists():
        print("\n" + "=" * 115)
        print("WHOLE-SLIDE XENIUM RESULTS (3 seeds)")
        print("=" * 115)
        ws = pd.read_table(ws_path)
        print(
            ws.groupby(["sample", "graph", "protocol"], as_index=False)[
                [
                    "n_tiles",
                    "tile_purity",
                    "macro",
                    "ari",
                    "strict12",
                    "fit_s",
                    "cluster_s",
                ]
            ]
            .mean()
            .round(4)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
