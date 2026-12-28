import csv
import statistics
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parents[3]
out = root / "results" / "region_recovery"


def read(p):
    with p.open() as f:
        yield from csv.DictReader(f, delimiter="\t")


def main():
    older = {}
    for p in [
        "mechanism_biology/phase5_p0_spatial_cpu_raw.tsv",
        "spatial_benchmark/CellCharter_all_raw.tsv",
    ]:
        for r in read(root / "results" / p):
            if r["method"] in ["BANKSY", "GraphPCA", "CellCharter"]:
                key = (r["slice_id"], r["seed"], r["clustering_head"], r["method"])
                assert key not in older
                older[key] = float(r["macro_f1"])
    current = {}
    for r in read(out / "reference_pilot.tsv"):
        key = (r["sample"], r["seed"], r["head"], r["method"])
        assert key not in current
        current[key] = float(r["macro"])
    assert len(current) == 240
    groups = defaultdict(list)
    mapping = {
        "GraphPCA_exact": "GraphPCA",
        "Banksy_0.2": "BANKSY",
        "Banksy_0.8": "BANKSY",
        "CellCharter_aggregate": "CellCharter",
    }
    for (sample, seed, head, method), score in current.items():
        groups[sample, head, method].append(
            (older[sample, seed, head, mapping[method]], score)
        )
    assert len(groups) == 48
    with (out / "reference_comparison.tsv").open("w") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["sample", "head", "method", "legacy_f1", "new_f1", "delta"])
        for key, values in sorted(groups.items()):
            assert len(values) == 5
            a, b = map(statistics.mean, zip(*values))
            writer.writerow([*key, round(a, 6), round(b, 6), round(b - a, 6)])


if __name__ == "__main__":
    main()
