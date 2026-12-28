from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(__file__).resolve().parents[3] / "results" / "graph_readout"
)


def donor_agg(df, group_cols, val_cols):
    s1 = df.groupby(group_cols + ["donor", "sample"], as_index=False)[val_cols].mean()
    s2 = s1.groupby(group_cols + ["donor"], as_index=False)[val_cols].mean()
    return s2.groupby(group_cols, as_index=False)[val_cols].mean(), s2


def main():
    a = pd.read_table(ROOT / "partA_graphs.tsv")
    b = pd.read_table(ROOT / "partB_native.tsv")
    bs = pd.read_table(ROOT / "partB_scan.tsv")
    c = pd.read_table(ROOT / "partC_rounds.tsv")

    a["is_dlpfc"] = a["cohort"].isin(["DLPFC_cal", "DLPFC_noncal"])
    cohorts_map = [
        ("DLPFC_noncal_8", a["cohort"] == "DLPFC_noncal"),
        ("DLPFC_all_12", a["is_dlpfc"]),
        ("HER2st_8", a["cohort"] == "HER2st"),
        ("NonCal_10", a["cohort"].isin(["DLPFC_noncal", "HER2st"])),
        ("HBRC1", a["cohort"] == "HBRC1"),
        ("STARmap", a["cohort"] == "STARmap"),
        ("MouseBrain", a["cohort"] == "MouseBrain"),
        ("Melanoma", a["cohort"] == "Melanoma"),
        ("XeniumROI", a["cohort"] == "XeniumROI"),
    ]

    print("=" * 90)
    print("PART A: 7 CPU METHODS x 6 GRAPHS (EXACT-K LEIDEN MACRO F1 / ARI)")
    print("=" * 90)
    graphs = [
        "G1_global_avg",
        "G2_locbw_avg",
        "G3_global_rownorm",
        "G4_locbw_rownorm",
        "G5_umap_fuzzy",
        "G6_unweighted",
    ]
    for cname, mask in cohorts_map:
        sub = a[mask & (a["protocol"] == "exact_leiden")]
        agg, _ = donor_agg(sub, ["method", "graph"], ["macro", "ari"])
        piv_f1 = agg.pivot(index="method", columns="graph", values="macro")[graphs]
        piv_ari = agg.pivot(index="method", columns="graph", values="ari")[graphs]
        print(f"\n--- {cname} Exact-K Macro F1 ---")
        print(piv_f1.round(4).to_string())
        if cname in ("DLPFC_noncal_8", "HER2st_8", "NonCal_10"):
            print(
                f"--- {cname} Interaction I_m = (REALM_Gj - REALM_G1) - (m_Gj - m_G1) ---"
            )
            d_realm = piv_f1.loc["REALM"] - piv_f1.loc["REALM", "G1_global_avg"]
            inter = pd.DataFrame(
                {
                    m: d_realm - (piv_f1.loc[m] - piv_f1.loc[m, "G1_global_avg"])
                    for m in piv_f1.index
                    if m != "REALM"
                }
            ).T
            print(
                inter[
                    [
                        "G2_locbw_avg",
                        "G3_global_rownorm",
                        "G4_locbw_rownorm",
                        "G5_umap_fuzzy",
                        "G6_unweighted",
                    ]
                ]
                .round(4)
                .to_string()
            )
            print(f"--- {cname} Exact-K ARI ---")
            print(
                piv_ari[["G1_global_avg", "G4_locbw_rownorm", "G5_umap_fuzzy"]]
                .round(4)
                .to_string()
            )

    print("\n" + "=" * 90)
    print("PART A2: AUTO LEIDEN MACRO F1 ACROSS GRAPHS")
    print("=" * 90)
    for cname, mask in cohorts_map[:5]:
        sub = a[mask & (a["protocol"] == "auto_leiden")]
        agg, _ = donor_agg(sub, ["method", "graph"], ["macro", "ari", "n_clusters"])
        piv_f1 = agg.pivot(index="method", columns="graph", values="macro")[
            ["G1_global_avg", "G4_locbw_rownorm", "G5_umap_fuzzy", "G6_unweighted"]
        ]
        print(f"\n--- {cname} Auto Leiden Macro F1 ---")
        print(piv_f1.round(4).to_string())

    print("\n" + "=" * 90)
    print("PART A3: DLPFC NON-CAL PER-DONOR (Br5595 vs Br8100) CHECK")
    print("=" * 90)
    sub_d8 = a[
        (a["cohort"] == "DLPFC_noncal")
        & (a["protocol"].isin(["exact_leiden", "gmm_oracle_k", "kmeans_oracle_k"]))
    ]
    s_don = sub_d8.groupby(["donor", "method", "protocol", "graph"], as_index=False)[
        "macro"
    ].mean()
    for don in sorted(s_don["donor"].unique()):
        print(f"\nDonor {don}:")
        sd = s_don[
            (s_don["donor"] == don)
            & (
                (
                    s_don["graph"].isin(
                        ["G1_global_avg", "G4_locbw_rownorm", "G5_umap_fuzzy"]
                    )
                )
                | (s_don["protocol"].isin(["gmm_oracle_k", "kmeans_oracle_k"]))
            )
        ]
        sd = sd.copy()
        sd["col"] = np.where(sd["graph"] == "none", sd["protocol"], sd["graph"])
        print(
            sd.pivot(index="method", columns="col", values="macro").round(4).to_string()
        )

    print("\n" + "=" * 90)
    print("PART B: 2x2 DECOUPLED NATIVE AFFINITY AUDIT")
    print("=" * 90)
    b["is_dlpfc"] = b["cohort"].isin(["DLPFC_cal", "DLPFC_noncal"])
    b_map = [
        ("DLPFC_noncal_8", b["cohort"] == "DLPFC_noncal"),
        ("DLPFC_all_12", b["is_dlpfc"]),
        ("HER2st_8", b["cohort"] == "HER2st"),
        ("NonCal_10", b["cohort"].isin(["DLPFC_noncal", "HER2st"])),
        ("HBRC1", b["cohort"] == "HBRC1"),
        ("STARmap", b["cohort"] == "STARmap"),
        ("MouseBrain", b["cohort"] == "MouseBrain"),
        ("Melanoma", b["cohort"] == "Melanoma"),
        ("XeniumROI", b["cohort"] == "XeniumROI"),
    ]
    combos = ["A0_on_Z0", "A0_on_ZT", "AT_on_Z0", "AT_on_ZT", "Ae0_on_Z0", "AeT_on_ZT"]
    for proto in ("exact_leiden", "auto_leiden"):
        print(f"\n--- Native Affinity {proto} (Macro F1) ---")
        rows = []
        for cname, mask in b_map:
            sub = b[mask & (b["protocol"] == proto)]
            agg, _ = donor_agg(sub, ["combo"], ["macro", "ari", "n_clusters"])
            row = {"cohort": cname}
            for cm in combos:
                r = agg[agg["combo"] == cm]
                row[cm] = float(r["macro"].values[0]) if len(r) else np.nan
            row["AT_ZT - A0_Z0"] = row["AT_on_ZT"] - row["A0_on_Z0"]
            rows.append(row)
        print(pd.DataFrame(rows).set_index("cohort").round(4).to_string())

    print(
        "\n--- Native Affinity MATCHED-K (A0 vs AT at identical k within sample & seed) ---"
    )
    bs_a0 = (
        bs[bs["graph"] == "A0"]
        .groupby(["cohort", "donor", "sample", "seed", "k"], as_index=False)[
            ["macro", "ari", "cut_f1"]
        ]
        .mean()
    )
    bs_at = (
        bs[bs["graph"] == "AT"]
        .groupby(["cohort", "donor", "sample", "seed", "k"], as_index=False)[
            ["macro", "ari", "cut_f1"]
        ]
        .mean()
    )
    m = bs_a0.merge(
        bs_at, on=["cohort", "donor", "sample", "seed", "k"], suffixes=("_A0", "_AT")
    )
    m["d_macro"] = m["macro_AT"] - m["macro_A0"]
    m["d_ari"] = m["ari_AT"] - m["ari_A0"]
    m["d_cut_f1"] = m["cut_f1_AT"] - m["cut_f1_A0"]
    for cname, cond in [
        ("DLPFC_noncal_8", m["cohort"] == "DLPFC_noncal"),
        ("DLPFC_all_12", m["cohort"].isin(["DLPFC_cal", "DLPFC_noncal"])),
        ("HER2st_8", m["cohort"] == "HER2st"),
        ("NonCal_10", m["cohort"].isin(["DLPFC_noncal", "HER2st"])),
        ("STARmap", m["cohort"] == "STARmap"),
        ("HBRC1", m["cohort"] == "HBRC1"),
    ]:
        sub = m[cond]
        if len(sub) == 0:
            continue
        s_don = sub.groupby(["donor", "sample"], as_index=False)[
            ["macro_A0", "macro_AT", "d_macro", "d_ari", "d_cut_f1"]
        ].mean()
        s_don = s_don.groupby("donor", as_index=False)[
            ["macro_A0", "macro_AT", "d_macro", "d_ari", "d_cut_f1"]
        ].mean()
        up = int((s_don["d_macro"] > 0).sum())
        print(
            f"  {cname:16s} (pairs={len(sub):4d}, donors up={up}/{len(s_don)}): A0={s_don['macro_A0'].mean():.4f} -> AT={s_don['macro_AT'].mean():.4f} (dF1={s_don['d_macro'].mean():+.4f}, dARI={s_don['d_ari'].mean():+.4f}, dCutF1={s_don['d_cut_f1'].mean():+.4f})"
        )

    print("\n" + "=" * 90)
    print("PART C: ROUND-BY-ROUND EMBEDDING GEOMETRY & CLUSTERING (t=0..7)")
    print("=" * 90)
    cols_c = [
        "knn15_purity",
        "boundary_ratio",
        "bw_ratio",
        "gmm_f1",
        "km_f1",
        "g1_ex_f1",
        "g5_ex_f1",
        "g1_au_f1",
        "g5_au_f1",
    ]
    for cname, cond in [
        ("DLPFC_noncal_8", c["cohort"] == "DLPFC_noncal"),
        ("DLPFC_all_12", c["cohort"].isin(["DLPFC_cal", "DLPFC_noncal"])),
        ("HER2st_8", c["cohort"] == "HER2st"),
    ]:
        sub = c[cond]
        agg, _ = donor_agg(sub, ["iteration"], cols_c)
        print(f"\n--- {cname} Round-by-Round (t=0..7) ---")
        print(agg.set_index("iteration").round(4).to_string())


if __name__ == "__main__":
    main()
