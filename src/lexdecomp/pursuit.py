"""Greedy sparse decomposition of a vector over a dictionary of unit-norm atoms.

Notation: x in R^d is the target, D in R^{n x d} holds the atoms d_i as rows with
||d_i|| = 1, r_k is the residual after k picks (r_0 = x), and

    FVE(k) = 1 - ||r_k||^2 / ||x||^2.

Both algorithms pick i_k = argmax_i |<d_i, r_{k-1}>| (largest absolute inner
product, so weights are signed). They differ in how the residual is updated:

- MP:  w_{i_k} += <d_{i_k}, r_{k-1}>,  r_k = r_{k-1} - <d_{i_k}, r_{k-1}> d_{i_k}.
- OMP: refit every selected weight by least squares, w = argmin_w ||x - D_S^T w||^2,
       r_k = x - D_S^T w, so r_k is orthogonal to every selected atom.

NumPy only. Single vectors run in float64.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

METHODS = ("mp", "omp")
RTOL = 1e-10  # stop once ||r_k|| <= RTOL * ||x||: the residual is numerically zero


@dataclass
class Decomposition:
    token_ids: list[int]  # in selection order, de-duplicated
    weights: list[float]  # final weights on unit-norm atoms
    fve: list[float]  # explained variance after each step
    residual: np.ndarray  # final residual


def _atoms_and_ids(dictionary) -> tuple[np.ndarray, np.ndarray]:
    """Accept an (n, d) array or an object with ``.atoms`` (n, d) and ``.token_ids`` (n,).

    Returns D as float64 and the map from atom row to vocabulary id (identity for arrays).
    """
    atoms = np.asarray(getattr(dictionary, "atoms", dictionary), dtype=np.float64)
    ids = getattr(dictionary, "token_ids", None)
    ids = np.arange(len(atoms)) if ids is None else np.asarray(ids)
    return atoms, ids


def _mp_step(x, r, atoms, picked, coef):
    """One MP step: i = argmax_i |<d_i, r>|, c = <d_i, r>, coef[i] += c, r <- r - c d_i.

    An atom may be picked again; its coefficients add up.
    """
    scores = atoms @ r
    i = int(np.argmax(np.abs(scores)))
    if i not in coef:
        picked.append(i)
    coef[i] = coef.get(i, 0.0) + scores[i]
    return r - scores[i] * atoms[i]


def _omp_step(x, r, atoms, picked, coef):
    """One OMP step: i = argmax_{i not in S} |<d_i, r>|, S <- S + {i}, then
    w = argmin_w ||x - D_S^T w||^2 (least squares) and r <- x - D_S^T w.

    Selected atoms are excluded from the argmax; in exact arithmetic their inner
    product with r is already zero, since r is orthogonal to span(D_S).
    """
    scores = np.abs(atoms @ r)
    scores[picked] = -np.inf
    picked.append(int(np.argmax(scores)))
    sub = atoms[picked]  # (k, d)
    w, *_ = np.linalg.lstsq(sub.T, x, rcond=None)
    coef.clear()
    coef.update(zip(picked, w, strict=True))
    return x - sub.T @ w


def decompose(x, dictionary, method="omp", k_max=64, signed=True) -> Decomposition:
    """Greedy decomposition x ~ sum_{i in S} w_i d_i with at most k_max picks.

    Runs k = 1..k_max picks of ``method`` (see module docstring), recording
    FVE(k) = 1 - ||r_k||^2 / ||x||^2 after each. Stops early once
    ||r_k|| <= RTOL ||x||, so len(fve) <= k_max. For OMP, k_max is capped at
    min(n, d), the most atoms that can be linearly independent. A zero target
    returns an empty decomposition. Identity: x = sum_i w_i d_i + residual.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if not signed:
        raise NotImplementedError("non-negative weights are a P1 variant")
    atoms, ids = _atoms_and_ids(dictionary)
    x = np.asarray(x, dtype=np.float64)
    step = _mp_step if method == "mp" else _omp_step
    if method == "omp":
        k_max = min(k_max, *atoms.shape)
    xx = float(x @ x)
    r, picked, coef, fve = x.copy(), [], {}, []
    if xx > 0:
        for _ in range(k_max):
            r = step(x, r, atoms, picked, coef)
            rr = float(r @ r)
            fve.append(1.0 - rr / xx)
            if rr <= RTOL**2 * xx:
                break
    return Decomposition(
        token_ids=[int(ids[i]) for i in picked],
        weights=[float(coef[i]) for i in picked],
        fve=fve,
        residual=r,
    )
