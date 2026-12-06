"""Synthetic sparse mixtures (positive control, RQ1) and null samplers.

Every sampler takes an explicit ``np.random.Generator``; callers seed it from the config.

- Synthetic sparse: x = sum_{j<m} w_j d_{s_j} + n, with m distinct random atoms,
  |w_j| ~ U[lo, hi] and a random sign. With finite SNR the noise n is Gaussian,
  rescaled so ||s||^2 / ||n||^2 = SNR exactly (SNR is a power ratio).
- Isotropic null: x ~ N(0, I_d).
- Covariance-matched null: x ~ N(0, C), C the covariance of the centered token rows.
- Dense-mixture null: the mean of ``size`` distinct random centered token rows.
"""

from __future__ import annotations

import numpy as np

NULLS = ("isotropic", "covariance_matched", "dense_mixture")


def synthetic_batch(atoms, m, weight_range, snr, n_trials, rng):
    """n_trials synthetic targets over unit atoms (n, d).

    Returns X (T, d), supports (T, m) atom rows, and weights (T, m)."""
    atoms = np.asarray(atoms, dtype=np.float64)
    lo, hi = weight_range
    supports = np.stack([rng.choice(len(atoms), size=m, replace=False) for _ in range(n_trials)])
    weights = rng.uniform(lo, hi, size=(n_trials, m)) * rng.choice([-1.0, 1.0], size=(n_trials, m))
    X = np.einsum("tm,tmd->td", weights, atoms[supports])
    if np.isfinite(snr):
        noise = rng.standard_normal(X.shape)
        scale = np.linalg.norm(X, axis=1) / (np.sqrt(snr) * np.linalg.norm(noise, axis=1))
        X = X + scale[:, None] * noise
    return X, supports, weights


def isotropic(n, d, rng):
    """n samples of N(0, I_d)."""
    return rng.standard_normal((n, d))


def covariance_matched(n, rows, rng):
    """n samples of N(0, C), C = cov(rows) (sample covariance, mean removed).

    Sampled as x = V diag(sqrt(lambda)) z with C = V diag(lambda) V^T, z ~ N(0, I)."""
    lam, V = np.linalg.eigh(np.cov(np.asarray(rows, dtype=np.float64).T))
    z = rng.standard_normal((n, len(lam)))
    return (z * np.sqrt(np.clip(lam, 0, None))) @ V.T


def dense_mixture(n, rows, size, rng):
    """n samples, each the mean of ``size`` distinct random rows."""
    rows = np.asarray(rows, dtype=np.float64)
    return np.stack(
        [rows[rng.choice(len(rows), size=size, replace=False)].mean(0) for _ in range(n)]
    )


def sample_null(name, n, rows, rng, dense_size=500):
    """Dispatch to a null sampler by name; rows are the centered (unnormalized) token rows."""
    if name == "isotropic":
        return isotropic(n, np.asarray(rows).shape[1], rng)
    if name == "covariance_matched":
        return covariance_matched(n, rows, rng)
    if name == "dense_mixture":
        return dense_mixture(n, rows, dense_size, rng)
    raise ValueError(f"null must be one of {NULLS}, got {name!r}")


def recall(picks, supports, n_picks):
    """Per trial: |{first n_picks picks} ∩ support| / m."""
    picks, supports = np.asarray(picks), np.asarray(supports)
    pairs = zip(picks, supports, strict=True)
    return np.array([len(set(p[:n_picks].tolist()) & set(s.tolist())) / len(s) for p, s in pairs])
