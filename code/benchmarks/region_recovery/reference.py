from hashlib import sha256
import os
from pathlib import Path
import zipfile
import warnings
from typing import Optional, Union
import numpy as np
import scipy.sparse as sps
from scipy.sparse import spdiags
from scipy.spatial import Delaunay
from tqdm.auto import tqdm


def Run_GPCA(*args, **kwargs):
    from gpca import Run_GPCA as run

    return run(*args, **kwargs)


def cellcharter():
    default = (
        Path(__file__).resolve().parent / "packages/cellcharter-0.3.5-py3-none-any.whl"
    )
    wheel = Path(os.environ.get("CELLCHARTER_WHEEL", default))
    expected = "c8fe08da4930704bc10132ca758e7a8c1725e24886f68aaf8f6b968745b2d697"
    with wheel.open("rb") as source:
        if sha256(source.read()).hexdigest() != expected:
            raise ValueError("Unexpected CellCharter wheel checksum")
        with zipfile.ZipFile(source) as archive:
            src = archive.read("cellcharter/gr/_aggr.py").decode()
    code = src[src.index("def _aggregate_mean") : src.index("@d.dedent")]
    ctx = dict(
        np=np,
        sps=sps,
        spdiags=spdiags,
        warnings=warnings,
        tqdm=tqdm,
        Optional=Optional,
        Union=Union,
    )
    exec(compile(code, "cellcharter/gr/_aggr.py", "exec"), ctx)
    return ctx["_aggregate_neighbors"]


def delaunay(x):
    links = Delaunay(x).vertex_neighbor_vertices
    g = sps.csr_matrix(
        (np.ones(len(links[1])), links[1], links[0]), shape=(len(x), len(x))
    ).tocoo()
    d = np.linalg.norm(x[g.row] - x[g.col], axis=1)
    g.data = d <= np.quantile(d, 0.99)
    g.eliminate_zeros()
    return g.tocsr()
