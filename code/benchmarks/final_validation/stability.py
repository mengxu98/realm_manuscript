import itertools
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
from benchmark import root, save, inputs, seeds, heads, original
from score import table


def score(y, p):
    t = table(y, np.unique(p, return_inverse=True)[1])
    a, b = t.sum(1), t.sum(0)
    f = 2 * t / (a[:, None] + b[None, :])
    j, i = linear_sum_assignment(-t.T)
    matched = np.zeros((len(a), 4))
    matched[i, 0] = t[i, j] / b[j]
    matched[i, 1] = t[i, j] / a[i]
    matched[i, 2] = f[i, j]
    matched[i, 3] = t[i, j] > 0
    j2, i2 = linear_sum_assignment(-f.T)
    alt = np.zeros(len(a))
    alt[i2] = f[i2, j2]
    return pd.DataFrame(
        dict(
            domain=np.arange(len(a)),
            frac=a / len(y),
            precision=matched[:, 0],
            recall=matched[:, 1],
            f1=matched[:, 2],
            matched=matched[:, 3],
            alt=alt,
            parts=(t >= 0.10 * a[:, None]).sum(1),
            best=f.max(1),
        )
    )


if __name__ == "__main__":
    rows = []
    stability = []
    for path, donor, h in inputs():
        if donor in ("Br5292", "HBRC1"):
            continue
        sample = path.stem
        y = np.load(original / "confirm/cache" / f"{sample}_11.npz")["y"]
        for fold, methods in [
            ("predictions", ["Initial", "REALM"]),
            (
                "refs",
                ["GraphPCA", "PCA", "BANKSY_0.2", "BANKSY_0.8", "CellCharter_agg"],
            ),
        ]:
            for method, head in itertools.product(methods, heads):
                labels = []
                for seed in seeds:
                    with np.load(root / fold / sample / f"pred_{seed}.npz") as f:
                        p = f[method + "_" + head]
                    labels.append(p)
                    rows.append(
                        score(y, p).assign(
                            sample=sample,
                            donor=donor,
                            seed=seed,
                            head=head,
                            method=method,
                        )
                    )
                vals = [
                    adjusted_rand_score(a, b)
                    for a, b in itertools.combinations(labels, 2)
                ]
                stability.append(
                    dict(
                        sample=sample,
                        donor=donor,
                        method=method,
                        head=head,
                        stability=np.mean(vals),
                        k_sd=np.std([len(np.unique(z)) for z in labels]),
                    )
                )
    df = pd.concat(rows)
    scores = pd.read_table(root / "out/endpoints.tsv")
    chk = (
        df.groupby(["sample", "method", "seed", "head"], as_index=False)
        .f1.mean()
        .merge(scores)
    )
    assert len(chk) == 640
    np.testing.assert_allclose(chk.f1, chk.macro, atol=1e-8)
    df["size"] = np.select(
        [df.frac <= 0.05, df.frac <= 0.12, df.frac < 0.25],
        ["tiny", "small", "medium"],
        default="large",
    )
    summaries = []
    for tag, q in [("small_all", df[df.frac <= 0.12]), ("all", df)] + list(
        df.groupby("size")
    ):
        m = (
            q.groupby(["method", "head", "donor", "sample"])[
                ["precision", "recall", "f1", "matched", "alt", "parts", "best"]
            ]
            .mean()
            .groupby(level=[0, 1, 2])
            .mean()
            .reset_index()
        )
        summaries.append(m.assign(size=tag))
    save(pd.concat(summaries), root / "out/size_donors.tsv")
    save(pd.DataFrame(stability), root / "out/stability.tsv")
    print(len(df), len(chk), len(stability))
