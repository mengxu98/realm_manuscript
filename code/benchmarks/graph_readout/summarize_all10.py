from pathlib import Path
import sys
import pandas as pd

ROOT = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(__file__).resolve().parents[3] / "results" / "graph_readout"
)


def dmean(df, col="macro"):
    s1 = df.groupby(["donor", "sample"], as_index=False)[col].mean()
    s2 = s1.groupby("donor", as_index=False)[col].mean()
    return float(s2[col].mean())


def main():
    cpu = pd.read_table(ROOT / "partA_graphs.tsv")
    nat = pd.read_table(ROOT / "partB_native.tsv")
    gpus = [
        pd.read_table(ROOT / f"{m}_graphs.tsv") for m in ("STAGATE", "GraphST", "SEDR")
    ]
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
    ]
    all_df = pd.concat([cpu[cols]] + [g[cols] for g in gpus], ignore_index=True)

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
        print("\n" + "=" * 105)
        print(title)
        print("=" * 105)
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
            r["Mean6"] = sum(r[c] for c in noncal6) / 6.0
            r["Mean7"] = sum(r[c] for c in all7) / 7.0
            r["Mean6_ARI"] = (
                sum(dmean(sub[fn(sub)], "ari") for c, fn in cohorts[:6]) / 6.0
            )
            r["Mean7_ARI"] = sum(dmean(sub[fn(sub)], "ari") for c, fn in cohorts) / 7.0
            rows.append(r)
        if gname == "G5_umap_fuzzy":
            for cm in ("AT_on_ZT", "A0_on_Z0"):
                sub = nat[(nat["combo"] == cm) & (nat["protocol"] == proto)]
                r = {"method": cm}
                for c, fn in cohorts:
                    r[c] = dmean(sub[fn(sub)], "macro")
                r["Mean6"] = sum(r[c] for c in noncal6) / 6.0
                r["Mean7"] = sum(r[c] for c in all7) / 7.0
                r["Mean6_ARI"] = (
                    sum(dmean(sub[fn(sub)], "ari") for c, fn in cohorts[:6]) / 6.0
                )
                r["Mean7_ARI"] = (
                    sum(dmean(sub[fn(sub)], "ari") for c, fn in cohorts) / 7.0
                )
                rows.append(r)
        print(pd.DataFrame(rows).set_index("method").round(3).to_string())

    print("\n" + "=" * 105)
    print("6-GRAPH FACTORIAL SUMMARY FOR ALL 10 METHODS (DLPFC_8 / HER2st_8 / Mean7)")
    print("=" * 105)
    graphs = [
        "G1_global_avg",
        "G2_locbw_avg",
        "G3_global_rownorm",
        "G4_locbw_rownorm",
        "G5_umap_fuzzy",
        "G6_unweighted",
    ]
    rows = []
    for m in order:
        r = {"method": m}
        for gn in graphs:
            sub = all_df[
                (all_df["method"] == m)
                & (all_df["protocol"] == "exact_leiden")
                & (all_df["graph"] == gn)
            ]
            d8 = dmean(sub[sub["cohort"] == "DLPFC_noncal"], "macro")
            h8 = dmean(sub[sub["cohort"] == "HER2st"], "macro")
            m7 = sum(dmean(sub[fn(sub)], "macro") for _, fn in cohorts) / 7.0
            r[gn.split("_")[0]] = f"{d8:.3f}/{h8:.3f}/{m7:.3f}"
        sub_a = all_df[
            (all_df["method"] == m)
            & (all_df["protocol"] == "auto_leiden")
            & (all_df["graph"] == "G5_umap_fuzzy")
        ]
        r["G5_Auto7"] = (
            f"{sum(dmean(sub_a[fn(sub_a)], 'macro') for _, fn in cohorts) / 7.0:.3f}"
        )
        rows.append(r)
    print(pd.DataFrame(rows).set_index("method").to_string())


if __name__ == "__main__":
    main()
