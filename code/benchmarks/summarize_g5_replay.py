import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_unified_g5 import NC10, _exact_signflip_p

GPU = ("STAGATE", "GraphST", "SEDR")
EXTERNAL = [
    "PCA",
    "GraphPCA",
    "BANKSY_0.2",
    "BANKSY_0.8",
    "CellCharter",
    "Tessera",
    *GPU,
]
PRIMARY = ["REALM", *EXTERNAL]
KEY = ["sample", "cohort", "donor", "seed", "method", "protocol"]
METRICS = ["macro", "ari", "nmi"]
STRUCTURE = [
    "k",
    "split",
    "merge",
    "large_kept",
    "false_cut",
    "missed_cut",
    "cut_f1",
    "macro",
    "ari",
    "strict12",
    "island_iou",
]
NC = ["DLPFC_noncal", "HER2st", "STARmap", "MouseBrain", "Melanoma", "XeniumROI"]
PANEL = {"auto_leiden": METRICS, "exact_leiden": METRICS[:2]}
INTERNAL7 = ["ari", "macro", "strict12", "island_iou", "split", "merge", "k_error"]


def load_parts(path, group, name, count):
    files = sorted((path / group).glob("*/" + name + ".tsv"))
    if len(files) != count:
        raise ValueError((group, name, len(files), count))
    return pd.concat([pd.read_table(f) for f in files], ignore_index=True)


def paired(a, b):
    df = pd.concat([a, b], axis=1).dropna()
    d = (df.iloc[:, 0] - df.iloc[:, 1]).to_numpy()
    bs = np.random.default_rng(7141).choice(d, (20000, len(d))).mean(axis=1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return dict(
        realm=df.iloc[:, 0].mean(),
        other_mean=df.iloc[:, 1].mean(),
        change=d.mean(),
        n=len(d),
        wins=(d > 1e-12).sum(),
        lo=lo,
        hi=hi,
        p=_exact_signflip_p(d),
    )


def holm(p):
    order = np.argsort(p)
    out = np.empty_like(p)
    out[order] = np.minimum(
        1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    )
    return out


def donors(df, cols):
    return (
        df.groupby(["method", "donor", "sample"])[cols]
        .mean()
        .groupby(level=[0, 1])
        .mean()
    )


def cohort_means(df):
    return (
        df.groupby(["method", "protocol", "cohort", "donor", "sample"])[METRICS]
        .mean()
        .groupby(level=[0, 1, 2, 3])
        .mean()
        .groupby(level=[0, 1, 2])
        .mean()
        .reset_index()
    )


def stats(data, arm):
    scores = data[data.method.isin(PRIMARY)]
    cm = cohort_means(scores)
    ranks, loo, contrasts = [], [], []
    for head, metrics in PANEL.items():
        eligible = cm[(cm.protocol == head) & cm.cohort.isin(NC)]
        for m in metrics:
            panel = eligible.pivot(index="method", columns="cohort", values=m).loc[
                PRIMARY, NC
            ]
            if panel.isna().any().any():
                raise ValueError("Incomplete primary panel")
            mean = panel.mean(axis=1).sort_values(ascending=False)
            for method, value in mean.items():
                ranks.append(
                    dict(
                        arm=arm,
                        protocol=head,
                        metric=m,
                        method=method,
                        mean=value,
                        rank=int(mean.rank(ascending=False)[method]),
                    )
                )
            for drop in NC:
                vals = panel.drop(columns=drop).mean(axis=1)
                best = vals.loc[EXTERNAL].idxmax()
                loo.append(
                    dict(
                        arm=arm,
                        protocol=head,
                        metric=m,
                        omit=drop,
                        realm=vals.REALM,
                        best=best,
                        margin=vals.REALM - vals[best],
                    )
                )
    heads = (
        cm[cm.cohort.isin(NC)].groupby(["method", "protocol"]).macro.mean().unstack()
    )
    heads["mean_4_heads"] = heads.mean(axis=1)
    for head in ("gmm_oracle_k", "kmeans_oracle_k", "mean_4_heads"):
        vals = heads[head].sort_values(ascending=False)
        for method, value in vals.items():
            ranks.append(
                dict(
                    arm=arm,
                    protocol=head,
                    metric="macro",
                    method=method,
                    mean=value,
                    rank=int(vals.rank(ascending=False)[method]),
                )
            )
    auto = donors(
        scores[(scores.protocol == "auto_leiden") & scores.donor.isin(NC10)], METRICS
    )
    for method in EXTERNAL:
        for m in ("macro", "ari"):
            contrasts.append(
                dict(
                    arm=arm,
                    other=method,
                    metric=m,
                    **paired(auto.loc["REALM", m], auto.loc[method, m]),
                )
            )
    ct = pd.DataFrame(contrasts)
    ct["p_holm"] = holm(ct.p.to_numpy())
    return [cm.assign(arm=arm), pd.DataFrame(ranks), pd.DataFrame(loo), ct]


def internal_stats(data, arm):
    a = data[(data.protocol == "auto_leiden") & data.donor.isin(NC10)]
    fields = [*STRUCTURE, "k_error"]
    ds = donors(a, fields)
    res = []
    for method in sorted(set(a.method) - {"REALM"}):
        for m in fields:
            res.append(
                dict(
                    arm=arm,
                    other=method,
                    metric=m,
                    **paired(ds.loc["REALM", m], ds.loc[method, m]),
                )
            )
    table = pd.DataFrame(res)
    subset = (table.other == "Initial") & table.metric.isin(INTERNAL7)
    if subset.sum() != 7:
        raise ValueError("Missing internal comparison")
    table.loc[subset, "p_holm_final_validation7"] = holm(
        table.loc[subset, "p"].to_numpy()
    )
    return table


def matched(scan, arm):
    fields = ["sample", "donor", "seed"]
    joint = scan[scan.method == "REALM"].merge(
        scan[scan.method != "REALM"], on=fields, suffixes=("_r", "_b")
    )
    out = []
    for other, block in joint.groupby("method_b"):
        for rule, col, eps in [
            ("count", "k", 0),
            ("cut0.02", "false_cut", 0.02),
            ("split0.05", "split", 0.05),
        ]:
            pair = block[(block[col + "_r"] - block[col + "_b"]).abs() <= eps + 1e-12]
            if not len(pair):
                raise ValueError((other, rule))
            cols = [m + s for m in STRUCTURE for s in ("_r", "_b")]
            v = (
                pair.groupby(fields)[cols]
                .mean()
                .groupby(level=[0, 1])
                .mean()
                .groupby(level=1)
                .mean()
            )
            for metric in STRUCTURE:
                l, r = metric + "_r", metric + "_b"
                valid = pair.dropna(subset=[l, r])
                out.append(
                    dict(
                        arm=arm,
                        other=other,
                        rule=rule,
                        metric=metric,
                        pairs=len(pair),
                        valid_pairs=len(valid),
                        valid_runs=len(valid[fields].drop_duplicates()),
                        **paired(v[l], v[r]),
                    )
                )
    return pd.DataFrame(out)


def validate_keys(df, ref):
    a, b = [x.set_index(KEY, verify_integrity=True).sort_index() for x in (df, ref)]
    if not a.index.equals(b.index) or not np.isfinite(a[METRICS]).all().all():
        raise ValueError((a.index.difference(b.index), b.index.difference(a.index)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--readout", type=Path, required=True)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--manual", type=Path, required=True)
    p.add_argument("--verify", type=Path, required=True)
    p.add_argument("--with-ablations", action="store_true")
    args = p.parse_args()
    src = args.archive / "unified_g5"
    args.out.mkdir(parents=True, exist_ok=False)

    def save(df, name):
        df.to_csv(args.out / (name + ".tsv"), sep="\t", index=False)

    base = pd.read_table(src / "unified_26sections_all_methods_g5.tsv")
    internal = pd.read_table(src / "part1_core_g5_scores.tsv")

    def get(group, root=args.readout):
        data = load_parts(root, group, "scores", 130)
        data["origin"] = "replay_" + group
        return data

    for root, expected in (
        (args.readout, "g5-strict"),
        (args.previous, "previous"),
        (args.manual, "manual"),
    ):
        if (root / "protocol.txt").read_text().strip() != expected:
            raise ValueError(f"Incorrect protocol in {root}")
    own, ext = get("internal"), get("external")
    legacy = get("internal", args.previous)
    manual = get("internal", args.manual)
    validate_keys(manual, own)
    paired_manual = manual.merge(
        own, on=KEY, suffixes=("_old", "_new"), validate="one_to_one"
    )
    if (
        not (paired_manual.embedding_hash_old == paired_manual.embedding_hash_new).all()
        or not (paired_manual.input_hash_old == paired_manual.input_hash_new).all()
    ):
        raise ValueError("Manual embedding mismatch")
    verify = pd.concat(
        [
            pd.read_table(args.verify / f"verification_{mode}.tsv")
            for mode in ("cpu", "gpu")
        ],
        ignore_index=True,
    )
    if (
        verify.labels.sum() != 20500
        or verify.max_error.max() > 1e-12
        or verify.duplicated(["arm", "method", "sample", "seed"]).any()
    ):
        raise ValueError("Label verification failed")
    diagnostic = verify[
        (verify.arm == args.readout.name) & (verify.group != "ablations")
    ]
    if (
        len(diagnostic) != 1690
        or diagnostic.strict_bad.isna().any()
        or diagnostic.strict_bad.sum()
    ):
        raise ValueError("Graph verification incomplete")
    save(
        diagnostic.groupby("method")[
            [
                "nodes",
                "raw_nonzero_self",
                "raw_bad",
                "zeroed_bad",
                "strict_bad",
                "strict_edges",
                "unit_edges",
            ]
        ]
        .sum()
        .astype(int)
        .reset_index(),
        "bandwidth_check",
    )
    panels = []
    for root, i, e in [
        (args.readout, own, ext),
        (args.previous, legacy, get("external", args.previous)),
    ]:
        all_scores = pd.concat(
            [i, e, *[get(method, root) for method in GPU]], ignore_index=True
        )
        cur = all_scores[all_scores.method != "Init_dual"]
        if len(cur) != 6240 or len(i) != 2080 or len(e) != 3120:
            raise ValueError("Incorrect primary counts")
        validate_keys(cur, base)
        if all_scores.groupby(["sample", "seed"]).input_hash.nunique().max() != 1:
            raise ValueError("Input mismatch")
        panels.append(all_scores)
    new, old = panels
    cur, mixed = [t[t.method != "Init_dual"].copy() for t in panels]
    all_manual = pd.concat(
        [manual[manual.method != "Init_dual"], mixed[mixed.method.isin(EXTERNAL)]],
        ignore_index=True,
    )
    validate_keys(all_manual, base)
    id_cols = ["sample", "seed", "method"]
    z = new.merge(old, on=KEY, suffixes=("_new", "_old"), validate="one_to_one")
    if (
        len(z) != 6760
        or not (z.embedding_hash_new == z.embedding_hash_old).all()
        or not (z.input_hash_new == z.input_hash_old).all()
    ):
        raise ValueError("Embedding or input mismatch")
    unaffected = z[~z.protocol.isin(PANEL)]
    for m in METRICS:
        np.testing.assert_allclose(
            unaffected[m + "_new"], unaffected[m + "_old"], rtol=0, atol=1e-12
        )
    z = z[z.protocol.isin(PANEL)]
    save(
        z[
            KEY
            + [
                "embedding_hash_new",
                "edges_old",
                "edges_new",
                "res_old",
                "res_new",
                "n_clusters_old",
                "n_clusters_new",
                "macro_old",
                "macro_new",
                "ari_old",
                "ari_new",
                "nmi_old",
                "nmi_new",
            ]
        ],
        "same_embedding",
    )
    cur["graph"] = np.where(cur.protocol.isin(PANEL), "G5_umap_fuzzy", "none")
    save(cur, "unified_26sections_all_methods_g5")
    stages = [
        stats(t, arm)
        for arm, t in (
            ("archive", base),
            ("paired_legacy", mixed),
            ("paired_manual", all_manual),
            ("unified", cur),
        )
    ]
    for name, sets in zip(
        ("cohorts", "rankings", "leave_one_out", "external_tests"), zip(*stages)
    ):
        save(pd.concat(sets, ignore_index=True), name)
    ranking = pd.concat([row[1] for row in stages], ignore_index=True)
    diff = ranking.pivot(
        index=["protocol", "metric", "method"], columns="arm", values=["rank", "mean"]
    )
    diff.columns = ["_".join(c) for c in diff.columns]
    for var in ("rank", "mean"):
        for old in ("archive", "paired_legacy", "paired_manual"):
            diff[f"{var}_change_vs_{old}"] = (
                diff[var + "_unified"] - diff[var + "_" + old]
            )
    save(
        diff.reset_index().sort_values(["protocol", "metric", "rank_unified"]),
        "rank_changes",
    )
    paired_old = legacy
    if args.with_ablations:
        extra = get("ablations")
        if (
            pd.concat([own, extra])
            .groupby(["sample", "seed"])
            .input_hash.nunique()
            .max()
            != 1
        ):
            raise ValueError("Ablation input mismatch")
        own = pd.concat([own, extra], ignore_index=True)
        validate_keys(own, internal)
        checks = pd.read_table(args.verify / "verification_ablations.tsv")
        if checks.labels.sum() != 9800 or checks.max_error.max() > 1e-12:
            raise ValueError("Invalid matched ablations")
        paired_old = pd.concat(
            [legacy, get("ablations", args.previous)], ignore_index=True
        )
        manual = pd.concat([manual, get("ablations", args.manual)], ignore_index=True)
        for alt in [paired_old, manual]:
            validate_keys(alt, internal)
            both = own.merge(
                alt, on=KEY, validate="one_to_one", suffixes=("_strict", "_other")
            )
            if (
                not (both.embedding_hash_strict == both.embedding_hash_other).all()
                or not (both.input_hash_strict == both.input_hash_other).all()
            ):
                raise ValueError("Mismatched internal embeddings")
            controls = both[~both.protocol.isin(PANEL)]
            for m in METRICS:
                np.testing.assert_allclose(
                    controls[m + "_strict"], controls[m + "_other"], rtol=0, atol=1e-12
                )
    save(own, "internal_scores")
    save(
        pd.concat(
            [
                internal_stats(x, arm)
                for arm, x in [
                    ("archive", internal),
                    ("paired_legacy", paired_old),
                    ("paired_manual", manual),
                    ("unified", own),
                ]
            ]
        ),
        "internal_tests",
    )
    save(
        pd.concat(
            [
                cohort_means(x).assign(arm=arm)
                for arm, x in [
                    ("archive", internal),
                    ("paired_legacy", paired_old),
                    ("paired_manual", manual),
                    ("unified", own),
                ]
            ]
        ),
        "internal_cohorts",
    )
    pairs = []
    for group, root in (("internal", args.readout), ("legacy", args.previous)):
        scan = pd.concat(
            [load_parts(root, part, "scan", 80) for part in ("internal", "external")],
            ignore_index=True,
        )
        if len(scan) != 7680 or scan.duplicated(id_cols + ["res"]).any():
            raise ValueError("Invalid resolution grid")
        if group == "internal":
            scan = pd.concat(
                [
                    scan,
                    *[
                        pd.read_table(args.verify / f"extra_scan_{mode}.tsv")
                        for mode in ("cpu", "gpu")
                    ],
                ],
                ignore_index=True,
            )
            if (
                len(scan) != 11520
                or scan.duplicated(id_cols + ["res"]).any()
                or not scan.groupby(id_cols).size().eq(12).all()
            ):
                raise ValueError("Incomplete extra scans")
        auto = new if group == "internal" else mixed
        auto = auto[
            (auto.protocol == "auto_leiden")
            & auto.donor.isin(NC10)
            & auto.method.isin(scan.method)
        ]
        check = auto.merge(scan, on=id_cols + ["res"], validate="one_to_one")
        if len(check) != (960 if group == "internal" else 640):
            raise ValueError("Missing automatic resolution")
        for c in ("macro", "ari", "k"):
            np.testing.assert_allclose(
                check[c + "_x"], check[c + "_y"], atol=1e-12, rtol=0
            )
        if group == "internal":
            save(scan, "structure_scan")
        pairs.append(
            matched(scan, "unified" if group == "internal" else "paired_legacy")
        )
    save(pd.concat(pairs), "structure_tests")
    compare = cur.merge(
        base, on=KEY, suffixes=("_new", "_archive"), validate="one_to_one"
    )
    compare["same"] = np.logical_and.reduce(
        [abs(compare[m + "_new"] - compare[m + "_archive"]) < 1e-8 for m in METRICS]
    )
    save(
        compare.groupby(["method", "protocol"]).same.agg(["sum", "size"]).reset_index(),
        "archive_matches",
    )
    n_verified = 30300 if args.with_ablations else 20500
    print(
        f"Validated 6240 primary records per arm, 3380 paired Leiden outputs, unchanged GMM/k-means controls, {n_verified} label sets, 11520 strict scan records and 960 strict automatic resolution checks"
    )


if __name__ == "__main__":
    main()
