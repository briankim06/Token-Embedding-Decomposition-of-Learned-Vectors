"""nulls.py: synthetic sparse mixtures, null samplers, support recall."""

import numpy as np
import pytest

from lexdecomp import nulls


def unit_atoms(n=300, d=24, seed=0):
    a = np.random.default_rng(seed).standard_normal((n, d))
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def test_synthetic_noiseless_is_exact_weighted_sum_of_distinct_atoms():
    atoms = unit_atoms()
    X, supports, weights = nulls.synthetic_batch(
        atoms, m=5, weight_range=(0.5, 1.5), snr=float("inf"), n_trials=50,
        rng=np.random.default_rng(1),
    )  # fmt: skip
    assert X.shape == (50, 24) and supports.shape == weights.shape == (50, 5)
    for x, s, w in zip(X, supports, weights, strict=True):
        assert len(set(s.tolist())) == 5
        np.testing.assert_allclose(x, w @ atoms[s], atol=1e-12)
    mags = np.abs(weights)
    assert mags.min() >= 0.5 and mags.max() <= 1.5
    assert (weights < 0).any() and (weights > 0).any()  # random sign


@pytest.mark.parametrize("snr", [10.0, 3.0])
def test_synthetic_noise_has_exact_power_ratio(snr):
    """SNR is a power ratio: ||signal||^2 / ||noise||^2 = snr, exactly, per trial."""
    atoms = unit_atoms()
    rng = np.random.default_rng(2)
    X, supports, weights = nulls.synthetic_batch(atoms, 3, (0.5, 1.5), snr, 40, rng)
    for x, s, w in zip(X, supports, weights, strict=True):
        signal = w @ atoms[s]
        noise = x - signal
        assert signal @ signal / (noise @ noise) == pytest.approx(snr, rel=1e-10)


def test_samplers_are_deterministic_given_seed():
    atoms = unit_atoms()
    rows = atoms * 3.0
    a = nulls.synthetic_batch(atoms, 3, (0.5, 1.5), 10.0, 5, np.random.default_rng(7))
    b = nulls.synthetic_batch(atoms, 3, (0.5, 1.5), 10.0, 5, np.random.default_rng(7))
    for u, v in zip(a, b, strict=True):
        np.testing.assert_array_equal(u, v)
    for name in nulls.NULLS:
        u = nulls.sample_null(name, 6, rows, np.random.default_rng(3), dense_size=10)
        v = nulls.sample_null(name, 6, rows, np.random.default_rng(3), dense_size=10)
        assert u.shape == (6, 24)
        np.testing.assert_array_equal(u, v)


def test_isotropic_is_standard_gaussian():
    X = nulls.isotropic(20000, 4, np.random.default_rng(4))
    np.testing.assert_allclose(np.cov(X.T), np.eye(4), atol=0.05)


def test_covariance_matched_has_covariance_of_rows():
    rng = np.random.default_rng(5)
    A = rng.standard_normal((6, 6))
    rows = rng.standard_normal((5000, 6)) @ A  # anisotropic rows
    X = nulls.covariance_matched(40000, rows, np.random.default_rng(6))
    C = np.cov(rows.T)
    np.testing.assert_allclose(np.cov(X.T), C, atol=0.05 * np.abs(C).max())
    np.testing.assert_allclose(X.mean(axis=0), 0, atol=0.05 * np.sqrt(np.diag(C)).max())


def test_dense_mixture_is_mean_of_size_distinct_rows():
    rows = np.eye(50)  # one-hot rows: a mean of k distinct rows has k entries equal to 1/k
    X = nulls.dense_mixture(8, rows, size=10, rng=np.random.default_rng(8))
    for x in X:
        assert np.count_nonzero(x) == 10
        np.testing.assert_allclose(x[x > 0], 0.1)


def test_recall_counts_true_atoms_among_first_n_picks():
    picks = np.array([[4, 2, 9, 1], [7, 7, 3, 5]])
    supports = np.array([[1, 2], [3, 5]])
    np.testing.assert_allclose(nulls.recall(picks, supports, n_picks=2), [0.5, 0.0])
    np.testing.assert_allclose(nulls.recall(picks, supports, n_picks=4), [1.0, 1.0])


def test_unknown_null_raises():
    with pytest.raises(ValueError):
        nulls.sample_null("bogus", 2, np.eye(3), np.random.default_rng(0))
