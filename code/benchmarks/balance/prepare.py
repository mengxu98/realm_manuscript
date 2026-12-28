import gzip
import tarfile
import io
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

root = Path("scc")
source = root / "GSE144240_RAW.tar"
panel = "KRT5 KRT14 KRT1 KRT10 KRT17 MMP10 PTHLH LAMC2 COL1A1 COL3A1 DCN PECAM1 VWF PTPRC CD3D CD74".split()


def prepare(file):
    stem = file.name.split("_stdata")[0]
    gsm, patient, _, rep = stem.split("_")
    loc = pd.read_table(next(root.glob(gsm + "_spot*.gz")))
    loc.index = loc.x.astype(str) + "x" + loc.y.astype(str)
    assert loc.index.is_unique
    head = pd.read_table(file, nrows=0).columns[1:]
    assert head.is_unique
    chunks = []
    for block in pd.read_table(
        file, index_col=0, chunksize=200, dtype={h: np.float32 for h in head}
    ):
        chunks.append(block[block.index.isin(loc.index)])
    data = pd.concat(chunks)
    assert data.index.is_unique
    counts = data.to_numpy(dtype=float)
    assert np.isfinite(counts).all() and counts.min() >= 0
    used = head.isin(panel)
    assert used.sum() >= 12
    depth = counts[:, ~used].sum(1)
    keep = depth > 0
    locs = loc.loc[data.index[keep]]
    x = np.log1p(counts[keep][:, ~used] * (1e4 / depth[keep, None]))
    x = x[:, np.argsort(-x.var(axis=0), kind="stable")[:2000]]
    marker = np.log1p(counts[keep][:, used] * (1e4 / depth[keep, None]))
    xy = locs[["x", "y"]].to_numpy(dtype=float)
    pix = locs[["pixel_x", "pixel_y"]].to_numpy(dtype=float)
    radius = round(np.median(cKDTree(pix).query(pix, k=2)[0][:, 1]) / 4)
    Image.MAX_IMAGE_PIXELS = 300000000
    with tarfile.open(source) as t:
        buf = gzip.decompress(t.extractfile(stem + ".jpg.gz").read())
    im = Image.open(io.BytesIO(buf))
    assert im.mode == "RGB"
    assert (pix > radius).all() and (pix + radius < np.array(im.size)).all()
    desc = []
    for i, j in np.rint(pix).astype(int):
        patch = np.asarray(
            im.crop((i - radius, j - radius, i + radius, j + radius))
        ).reshape(-1, 3)
        desc.append(np.r_[patch.mean(0), patch.std(0)])
    thumb = im.resize((420, 420))
    draw = ImageDraw.Draw(thumb)
    for i, j in pix / np.array(im.size) * 420:
        draw.ellipse((i - 1, j - 1, i + 1, j + 1), outline="cyan")
    thumb.save(root / (stem + ".jpg"))
    target = root / (stem + ".npz")
    np.savez(
        target,
        x=x,
        xy=xy,
        marker=marker,
        image=np.array(desc),
        genes=head[used].to_numpy(str),
    )
    print(stem, len(loc), len(data), len(x), radius, flush=True)
    return dict(
        sample=stem,
        donor=patient,
        selected=len(loc),
        matched=len(data),
        kept=len(x),
        radius=radius,
        genes=",".join(head[used]),
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        df = pd.DataFrame(pool.map(prepare, sorted(root.glob("*stdata.tsv.gz"))))
    assert len(df) == 12 and df.groupby("donor").size().eq(3).all()
    df.to_csv("prepare.tsv", sep="\t", index=False)
