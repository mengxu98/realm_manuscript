import numpy as np
from scipy.spatial import cKDTree


def contextual(z, xy):
    z = np.asarray(z, float)
    if z.ndim != 2 or xy.shape != (len(z), 2) or len(z) < 7 or not np.isfinite(z).all():
        raise ValueError("Expected finite coordinates and at least seven observations")
    dist, idx = cKDTree(xy).query(xy, k=7)
    if dist[:, 1].min() <= 0:
        raise ValueError("Repeated coordinates")
    near = z[idx[:, 1:]]
    delta = near - z[:, None, :]
    d2 = np.einsum("ijk,ijk->ij", delta, delta)
    scale = np.median(d2)
    if scale <= 0:
        scale = np.mean(d2)
    weights = 1 / (1 + d2 / max(scale, np.finfo(float).tiny))
    mean = near.mean(axis=1)
    norm = lambda a: np.linalg.norm(a - a.mean(axis=0))
    ratio = norm(z) / norm(mean) if norm(mean) > 0 else 1.0
    return {
        "Mean": (z + mean) / 2,
        "Adaptive": z + np.mean(weights[:, :, None] * delta, axis=1),
        "Context": np.column_stack([z, mean * ratio]),
    }
