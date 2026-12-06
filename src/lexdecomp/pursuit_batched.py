"""Batched float32 MP and OMP in PyTorch, for null baselines and synthetic sweeps.

Same selection rule and the same FVE(k) = 1 - ||r_k||^2 / ||x||^2 as ``pursuit.py``,
whose float64 single-vector path is the reference (T11 checks that they agree).
Runs a fixed k_max picks for every row (no early stop), on CPU or MPS.

OMP is computed by incremental Gram-Schmidt rather than refitting least squares:
with Q = [q_1..q_k] an orthonormal basis of span(d_{i_1}..d_{i_k}),
    q_k = (d_{i_k} - Q c) / ||d_{i_k} - Q c||,  c = Q^T d_{i_k}  (done twice for stability),
    r_k = r_{k-1} - <q_k, r_{k-1}> q_k = x - Q Q^T x,
which is the least-squares residual. With D_S^T = Q R (R upper triangular, R[:, k] = (c, norm)),
the weights solve R w = Q^T x; that triangular solve runs in float64 on CPU.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg
import torch

from lexdecomp.pursuit import METHODS, _atoms_and_ids

_EPS = 1e-12


def decompose_batch(
    X, dictionary, method="omp", k_max=64, device="cpu", dtype=torch.float32, batch_size=256
) -> dict[str, np.ndarray]:
    """Decompose every row of X (B, d) with k_max picks.

    Returns NumPy arrays: ``token_ids`` (B, k_max) in pick order, ``weights`` (B, k_max)
    so that x ~ sum_j weights[j] d_{token_ids[j]}, and ``fve`` (B, k_max). For MP an
    atom can appear more than once and its per-pick weights add up.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    atoms, ids = _atoms_and_ids(dictionary)
    D = torch.as_tensor(atoms, dtype=dtype, device=device)
    X = np.asarray(X, dtype=np.float64)
    run = _mp if method == "mp" else _omp
    parts = [run(X[s : s + batch_size], D, k_max) for s in range(0, len(X), batch_size)]
    rows, weights, fve = (np.concatenate(p) for p in zip(*parts, strict=True))
    return {"token_ids": ids[rows], "weights": weights, "fve": fve}


def _mp(X: np.ndarray, D: torch.Tensor, k_max: int):
    """MP: i = argmax_i |<d_i, r>|, c = <d_i, r>, r <- r - c d_i."""
    x = torch.as_tensor(X, dtype=D.dtype, device=D.device)
    r, xx = x.clone(), (x * x).sum(1)
    rows, coefs, fve = [], [], []
    ar = torch.arange(len(x), device=D.device)
    for _ in range(k_max):
        scores = r @ D.T
        i = scores.abs().argmax(1)
        c = scores[ar, i]
        r = r - c[:, None] * D[i]
        rows.append(i)
        coefs.append(c)
        fve.append(1 - (r * r).sum(1) / xx)
    return tuple(torch.stack(v, 1).cpu().numpy() for v in (rows, coefs, fve))


def _omp(X: np.ndarray, D: torch.Tensor, k_max: int):
    """OMP via incremental Gram-Schmidt (see module docstring); picked atoms are masked."""
    x = torch.as_tensor(X, dtype=D.dtype, device=D.device)
    B, d = x.shape
    r, xx = x.clone(), (x * x).sum(1)
    Q = torch.zeros(B, k_max, d, dtype=D.dtype, device=D.device)
    R = torch.zeros(B, k_max, k_max, dtype=D.dtype, device=D.device)
    mask = torch.zeros(B, len(D), dtype=torch.bool, device=D.device)
    ar = torch.arange(B, device=D.device)
    rows, fve = [], []
    for k in range(k_max):
        scores = (r @ D.T).abs().masked_fill(mask, -1.0)
        i = scores.argmax(1)
        mask[ar, i] = True
        a = D[i]
        c = torch.zeros(B, k_max, dtype=D.dtype, device=D.device)
        v = a
        for _ in range(2):  # classical Gram-Schmidt, repeated once (re-orthogonalization)
            ci = torch.einsum("bkd,bd->bk", Q, v)
            v = v - torch.einsum("bk,bkd->bd", ci, Q)
            c = c + ci
        norm = v.norm(dim=1)
        q = v / norm.clamp_min(_EPS)[:, None]
        Q[:, k] = q
        R[:, :, k] = c
        R[:, k, k] = norm
        r = r - (q * r).sum(1, keepdim=True) * q
        rows.append(i)
        fve.append(1 - (r * r).sum(1) / xx)
    z = torch.einsum("bkd,bd->bk", Q, x).cpu().double().numpy()
    Rn = R.cpu().double().numpy()
    w = np.stack([scipy.linalg.solve_triangular(Rn[b], z[b]) for b in range(B)])
    return torch.stack(rows, 1).cpu().numpy(), w, torch.stack(fve, 1).cpu().numpy()
