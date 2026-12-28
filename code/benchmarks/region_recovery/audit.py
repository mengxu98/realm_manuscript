import csv
import statistics as st
from pathlib import Path

here = Path(__file__).resolve().parent
repo = here.parents[2]
out = repo / "results" / "region_recovery"


def read(name):
    with (out / (name + ".tsv")).open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def unique(rows, fields):
    d = {tuple(x[k] for k in fields.split()): x for x in rows}
    assert len(d) == len(rows)
    return d


def same(a, b):
    for k in ("macro", "ari", "k", "strict12", "rare5", "island_iou", "split", "merge"):
        if a[k] or b[k]:
            assert abs(float(a[k]) - float(b[k])) < 1e-7, (
                a["sample"],
                a["seed"],
                k,
                a[k],
                b[k],
            )


def audit():
    check = read("primary/parity")
    assert (
        sum(int(x["n"]) for x in check) == sum(int(x["matched"]) for x in check) == 420
    )
    assert not read("primary/mismatches")
    assert len(read("sensitivity/mismatches")) == 149
    assert len(read("primary/support")) == 21
    pairs = unique(read("primary/paired"), "sample seed state head")
    assert len(pairs) == 1050
    pilot = unique(read("pilot"), "sample seed variant target")
    bound = unique(read("boundary"), "sample seed variant target policy")
    local = unique(read("local"), "sample seed iteration target policy")
    assert len(pilot) == len(bound) == 276 and len(local) == 414
    assert len(unique(read("reference_pilot"), "sample seed head method")) == 240
    assert len(unique(read("reference_comparison"), "sample head method")) == 48
    for (sample, seed, variant, target), r in pilot.items():
        assert r["donor"] in ["Br5292", "HBRC1"] or sample in [
            "S" + str(i) for i in range(1, 7)
        ]
        if variant in ("static", "full") and not sample.startswith("S"):
            same(r, pairs[sample, seed, variant, "auto"])
        if variant in ("early2", "full"):
            same(
                r,
                local[
                    sample,
                    seed,
                    {"early2": "2", "full": "7"}[variant],
                    target,
                    "original",
                ],
            )
    for (sample, seed, variant, target, policy), r in bound.items():
        assert int(r["k"]) <= int(bound[sample, seed, variant, target, "original"]["k"])
    for (sample, seed, it, target, policy), r in local.items():
        if policy == "local":
            assert int(r["k"]) >= int(
                local[sample, seed, it, target, "null_check"]["k"]
            )
    persistent = unique(read("persistence"), "sample seed iteration policy")
    assert len(persistent) == 250
    for (sample, seed, it, policy), r in persistent.items():
        if policy in ("original", "local"):
            same(r, local[sample, seed, it, "main", policy])
        assert (
            int(persistent[sample, seed, it, "both"]["added"]) <= int(r["added"])
            if policy != "original"
            else int(r["added"]) == 0
        )
    mech = unique(read("mechanism"), "sample seed variant")
    assert len(mech) == 275
    for (sample, seed, variant), r in mech.items():
        if variant in ["B0_static", "B4_full"]:
            same(r, pairs[sample, seed, variant[3:], "auto"])
    consensus = unique(read("consensus"), "sample seed selector head")
    assert len(consensus) == 100 and all(
        int(r["converged"]) == 1 for r in consensus.values()
    )
    matched = unique(read("matched"), "sample seed head iteration")
    assert len(matched) >= 630
    for (sample, seed, head, it), r in matched.items():
        assert float(r["k"]) == float(
            matched[sample, seed, head, "7" if it == "0" else "0"]["k"]
        )
    sim = unique(read("screen"), "seed target variant")
    assert len(sim) == 3360 and len({s for s, t, v in sim}) == 720
    for (seed, target, variant), r in sim.items():
        assert int(r["k_error"]) == abs(int(r["k"]) - int(r["k_true"]))
        if target == "fine":
            assert r["scenario"] == "S6" and r["k"] == sim[seed, "main", variant]["k"]
    tr = unique(read("primary/trajectory_by_donor"), "group donor iteration")
    donors = sorted({d for g, d, i in tr if g == "historical"})
    assert len(tr) == 96 and len(donors) == 10
    rows = []
    for a, b in [("0", "7"), ("2", "7")]:
        for metric in [
            "macro",
            "strict12",
            "rare5",
            "island_iou",
            "island_hit",
            "k_error",
            "split",
            "merge",
            "large_kept",
            "false_cut",
        ]:
            v = {
                d: float(tr["historical", d, b][metric])
                - float(tr["historical", d, a][metric])
                for d in donors
                if tr["historical", d, b][metric]
            }
            for donor, delta in v.items():
                rows.append(
                    [
                        a,
                        b,
                        metric,
                        len(v),
                        donor,
                        delta,
                        st.mean(v.values()),
                        st.median(v.values()),
                        st.mean(w for d, w in v.items() if d != donor),
                    ]
                )
    with (out / "donor_influence.tsv").open("w") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(
            [
                "start",
                "end",
                "metric",
                "n",
                "excluded",
                "individual_delta",
                "mean_delta",
                "median_delta",
                "mean_without_donor",
            ]
        )
        writer.writerows(rows)
    print(
        "Verified frozen inputs, parity, subset controls, trial keys and donor summaries"
    )


if __name__ == "__main__":
    audit()
