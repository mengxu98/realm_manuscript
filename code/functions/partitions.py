import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

HB = "hbrc1_visium_blockA_sec1"
H1 = "her2st_H1"
MOUSE = "mouse_brain_ant1"
STAR = "starmap_visual_cortex"
WS = "Xenium_Rep1_WS"

HER2 = dict(
    zip(
        [
            "adipose tissue",
            "breast glands",
            "cancer in situ",
            "connective tissue",
            "immune infiltrate",
            "invasive cancer",
        ],
        ["#E69F00", "#56B4E9", "#009E73", "#CC79A7", "#D55E00", "#0072B2"],
    )
)
LAYERS = ["#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E", "#E6AB02", "#2177B8"]
DLPFC = dict(zip(["L1", "L2", "L3", "L4", "L5", "L6", "WM"], LAYERS))
XENIUM = dict(
    zip(
        [
            "B_Cells",
            "CD4+_T_Cells",
            "CD8+_T_Cells",
            "DCIS_1",
            "DCIS_2",
            "Endothelial",
            "IRF7+_DCs",
            "Invasive_Tumor",
            "LAMP3+_DCs",
            "Macrophages_1",
            "Macrophages_2",
            "Mast_Cells",
            "Myoepi_ACTA2+",
            "Myoepi_KRT15+",
            "Perivascular-Like",
            "Prolif_Invasive_Tumor",
            "Stromal",
        ],
        [
            "#2177B8",
            "#6BAED6",
            "#1B9E77",
            "#D95F02",
            "#E7298A",
            "#7570B3",
            "#A6CEE3",
            "#C0392B",
            "#CAB2D6",
            "#E6AB02",
            "#A6761D",
            "#FDBF6F",
            "#66A61E",
            "#00A087",
            "#B15928",
            "#FF7F00",
            "#B2BEC3",
        ],
    )
)
EXTRA = [
    "#CBD5E1",
    "#A8C6DC",
    "#E2C2A8",
    "#B7D8C5",
    "#D6C0D8",
    "#E5D4A1",
    "#B0BEC5",
    "#C5CBE3",
    "#D8C3B8",
    "#C1D9D0",
    "#B18DB4",
    "#A4B57B",
    "#CB9695",
    "#97B7A0",
]


def palette(sample, domains):
    if sample == MOUSE:
        return [
            cmap(i)
            for cmap in (plt.cm.tab20, plt.cm.tab20b, plt.cm.tab20c)
            for i in range(20)
        ][:52]
    if sample == HB:
        return list(plt.cm.tab20.colors)
    if sample == STAR:
        return LAYERS
    if sample == "melanoma_thrane":
        return ["#2177B8", "#D95F02", "#1B9E77", "#B2BEC3"]
    lookup = (
        HER2
        if sample.startswith("her2st_")
        else DLPFC
        if sample.startswith("maynard_")
        else XENIUM
    )
    return [lookup[d] for d in domains]


class PartitionMaps:
    def __init__(self, root):
        self.path = root / "g5_partitions"
        self.arrays = dict(np.load(self.path / "partitions.npz"))
        self.records = pd.read_table(self.path / "manifest.tsv").set_index(
            ["sample", "protocol", "method"], verify_integrity=True
        )

    def coords(self, sample):
        return self.arrays[sample + "__coords"]

    def domains(self, sample):
        return self.arrays[sample + "__domains"].tolist()

    def colors(self, sample):
        return palette(sample, self.domains(sample))

    def draw(self, ax, sample, protocol, method, size, coords=None, mask=None, alpha=1):
        y = self.arrays[sample + "__y_true"]
        xy = self.coords(sample) if coords is None else coords
        pal = self.colors(sample)
        if len(pal) != len(np.unique(y)) or xy.shape != (len(y), 2):
            raise ValueError((sample, method, "reference"))
        row = None
        aligned = y
        if method != "GT":
            key = (sample, protocol, method)
            row = self.records.loc[key]
            pred = self.arrays["__".join(key)]
            _, p = np.unique(pred, return_inverse=True)
            counts = np.zeros((p.max() + 1, len(pal)), int)
            np.add.at(counts, (p, y), 1)
            r, c = linear_sum_assignment(-counts)
            macro = (
                2 * counts[r, c] / (counts.sum(1)[r] + counts.sum(0)[c])
            ).sum() / len(pal)
            np.testing.assert_allclose(
                [
                    len(y),
                    len(pal),
                    len(counts),
                    macro,
                    adjusted_rand_score(y, p),
                    normalized_mutual_info_score(y, p),
                ],
                [row.n, row.k_true, row.k, row.macro, row.ari, row.nmi],
                atol=1e-12,
                rtol=0,
            )
            lut = np.full(len(counts), -1)
            ok = counts[r, c] > 0
            lut[r[ok]] = c[ok]
            extras = np.flatnonzero(lut < 0)
            lut[extras] = len(pal) + np.arange(len(extras))
            if len(extras) > len(EXTRA):
                raise ValueError((sample, method, "insufficient extra colors"))
            pal = pal + EXTRA[: len(extras)]
            aligned = lut[p]
        rgb = np.asarray([to_rgb(color) for color in pal])
        if len(np.unique(np.rint(255 * rgb[np.unique(aligned)]), axis=0)) != (
            len(pal) if row is None else row.k
        ):
            raise ValueError((sample, method, "ambiguous colors"))
        if mask is not None:
            xy, aligned = xy[mask], aligned[mask]
        points = ax.scatter(
            *xy.T, c=rgb[aligned], s=size, linewidths=0, rasterized=True, alpha=alpha
        )
        np.testing.assert_array_equal(points.get_offsets(), xy)
        np.testing.assert_array_equal(points.get_facecolors()[:, :3], rgb[aligned])
        return row
