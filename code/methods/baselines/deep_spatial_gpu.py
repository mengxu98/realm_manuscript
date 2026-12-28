import time
from typing import Dict, Tuple
import numpy as np
from scipy import sparse
import torch
import torch.nn as nn
import torch.nn.functional as F

from sparse_graph import build_symmetric_knn_affinity


def _edge_index_from_coords(
    coords: np.ndarray, k_spat: int = 6
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    A = build_symmetric_knn_affinity(coords, k=k_spat)
    A = A + sparse.eye(A.shape[0], format="csr")
    A = ((A + A.T) > 0).astype(np.float32).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0).astype(np.float32)
    D_inv = sparse.diags(inv_sqrt)
    A_norm = (D_inv @ A @ D_inv).tocoo()
    edge_src = torch.from_numpy(A_norm.row.astype(np.int64))
    edge_dst = torch.from_numpy(A_norm.col.astype(np.int64))
    edge_val = torch.from_numpy(A_norm.data.astype(np.float32))
    return edge_src, edge_dst, edge_val


def _edge_softmax(
    logits: torch.Tensor, dst: torch.Tensor, n_nodes: int
) -> torch.Tensor:
    max_per_dst = torch.full((n_nodes,), -1e9, device=logits.device, dtype=logits.dtype)
    max_per_dst.scatter_reduce_(0, dst, logits, reduce="amax", include_self=True)
    exp_l = torch.exp(logits - max_per_dst[dst])
    sum_per_dst = torch.zeros((n_nodes,), device=logits.device, dtype=logits.dtype)
    sum_per_dst.scatter_add_(0, dst, exp_l)
    return exp_l / (sum_per_dst[dst] + 1e-12)


class _SparseGATLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.W = nn.Parameter(torch.empty(in_dim, out_dim))
        self.a_src = nn.Parameter(torch.empty(out_dim))
        self.a_dst = nn.Parameter(torch.empty(out_dim))
        nn.init.xavier_uniform_(self.W)
        nn.init.zeros_(self.a_src)
        nn.init.zeros_(self.a_dst)

    def forward(
        self,
        x: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        tied_W: torch.Tensor = None,
    ) -> torch.Tensor:
        W_use = self.W if tied_W is None else tied_W
        h = x @ W_use
        e = F.leaky_relu(
            (h[src] * self.a_src).sum(dim=-1) + (h[dst] * self.a_dst).sum(dim=-1),
            negative_slope=0.2,
        )
        alpha = _edge_softmax(e, dst, x.shape[0])
        out = torch.zeros_like(h)
        out.index_add_(0, dst, h[src] * alpha.unsqueeze(-1))
        return out


class _STAGATEModel(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int = 512, out_dim: int = 30) -> None:
        super().__init__()
        self.enc1 = _SparseGATLayer(in_dim, hid_dim)
        self.enc2 = _SparseGATLayer(hid_dim, out_dim)
        self.dec1 = _SparseGATLayer(out_dim, hid_dim)
        self.dec2 = _SparseGATLayer(hid_dim, in_dim)

    def forward(
        self, x: torch.Tensor, src: torch.Tensor, dst: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h1 = F.elu(self.enc1(x, src, dst))
        z = self.enc2(h1, src, dst)
        d1 = F.elu(self.dec1(z, src, dst, tied_W=self.enc2.W.t()))
        x_hat = self.dec2(d1, src, dst, tied_W=self.enc1.W.t())
        return z, x_hat


class _GraphSTModel(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 64) -> None:
        super().__init__()
        self.w_enc = nn.Parameter(torch.empty(in_dim, out_dim))
        self.w_dec = nn.Parameter(torch.empty(out_dim, in_dim))
        self.w_disc = nn.Parameter(torch.empty(out_dim, out_dim))
        nn.init.xavier_uniform_(self.w_enc)
        nn.init.xavier_uniform_(self.w_dec)
        nn.init.xavier_uniform_(self.w_disc)

    def encode(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        return F.relu(torch.sparse.mm(adj, x @ self.w_enc))

    def forward(
        self, x: torch.Tensor, x_corrupt: torch.Tensor, adj: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encode(x, adj)
        z_neg = self.encode(x_corrupt, adj)
        x_hat = torch.sparse.mm(adj, z @ self.w_dec)
        summary = torch.sigmoid(torch.sparse.mm(adj, z))
        pos_logits = (z * (summary @ self.w_disc)).sum(dim=-1)
        neg_logits = (z_neg * (summary @ self.w_disc)).sum(dim=-1)
        return z, x_hat, pos_logits, neg_logits


def run_stagate_gpu(
    X: np.ndarray,
    coords: np.ndarray,
    k_spat: int = 6,
    hid_dim: int = 512,
    out_dim: int = 30,
    epochs: int = 500,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 11,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    x_t = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(device)
    src, dst, _ = _edge_index_from_coords(coords, k_spat=k_spat)
    src = src.to(device)
    dst = dst.to(device)

    model = _STAGATEModel(X.shape[1], hid_dim=hid_dim, out_dim=out_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        _, x_hat = model(x_t, src, dst)
        loss = F.mse_loss(x_hat, x_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

    model.eval()
    with torch.no_grad():
        z, _ = model(x_t, src, dst)
        Z = z.detach().cpu().numpy().astype(np.float64)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_gpu_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    else:
        peak_gpu_mb = 0.0
    return {
        "Z": Z,
        "wall_seconds": float(time.perf_counter() - t0),
        "peak_gpu_mb": peak_gpu_mb,
        "device": str(device),
    }


def run_graphst_gpu(
    X: np.ndarray,
    coords: np.ndarray,
    k_spat: int = 6,
    out_dim: int = 64,
    epochs: int = 600,
    lr: float = 1e-3,
    alpha_rec: float = 10.0,
    beta_csl: float = 1.0,
    seed: int = 11,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    x_t = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(device)
    src, dst, val = _edge_index_from_coords(coords, k_spat=k_spat)
    indices = torch.stack([src, dst], dim=0).to(device)
    adj = torch.sparse_coo_tensor(
        indices, val.to(device), size=(X.shape[0], X.shape[0])
    ).coalesce()

    model = _GraphSTModel(X.shape[1], out_dim=out_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
    bce = nn.BCEWithLogitsLoss()
    ones = torch.ones(X.shape[0], device=device)
    zeros = torch.zeros(X.shape[0], device=device)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        perm = torch.randperm(X.shape[0], device=device)
        _, x_hat, pos_l, neg_l = model(x_t, x_t[perm], adj)
        loss_rec = F.mse_loss(x_hat, x_t)
        loss_csl = bce(pos_l, ones) + bce(neg_l, zeros)
        loss = alpha_rec * loss_rec + beta_csl * loss_csl
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        z = model.encode(x_t, adj)
        Z = z.detach().cpu().numpy().astype(np.float64)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_gpu_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    else:
        peak_gpu_mb = 0.0
    return {
        "Z": Z,
        "wall_seconds": float(time.perf_counter() - t0),
        "peak_gpu_mb": peak_gpu_mb,
        "device": str(device),
    }
