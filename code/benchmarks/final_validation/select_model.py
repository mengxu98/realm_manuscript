from pathlib import Path
import numpy as np
import pandas as pd

d = Path(__file__).resolve().parent / "out"
df = pd.read_table(d / "development.tsv")
df["count_error"] = np.abs(np.log(df.k / df.k_true))
cols = ["strict12", "island_iou", "split", "merge", "macro", "ari", "count_error"]
avg = (
    df.groupby(["donor", "method", "sample"])[cols]
    .mean()
    .groupby(["donor", "method"])
    .mean()
)
delta = avg.sub(avg.xs("full", level=1), level="donor").reset_index()
delta["pass_donor"] = (
    (delta.strict12 > 0)
    & (delta.island_iou > 0)
    & (delta.split < 0)
    & (delta.macro >= -0.01)
    & (delta.ari >= -0.01)
    & (delta["merge"] <= 0.05)
    & (delta.count_error <= 0.05)
)
delta.to_csv(d / "selection.tsv", sep="\t", index=False)
c = delta[delta.method.isin(["low05", "low2", "local", "both", "tube", "exact"])]
print(c.round(4).to_string(index=False))
print(c.groupby("method").pass_donor.all())
