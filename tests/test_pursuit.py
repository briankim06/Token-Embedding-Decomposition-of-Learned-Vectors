"""T1-T5: matching pursuit (MP) and orthogonal matching pursuit (OMP)."""

import numpy as np
import pytest

from lexdecomp.pursuit import Decomposition, decompose


def unit_atoms(n: int, d: int, seed: int) -> np.ndarray:
    a = np.random.default_rng(seed).standard_normal((n, d))
    return a / np.linalg.norm(a, axis=1, keepdims=True)


# T1 ---------------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["mp", "omp"])
def test_t1_one_atom_recovery(method):
    atoms = unit_atoms(500, 64, seed=1)
    i = 137
    dec = decompose(2.5 * atoms[i], atoms, method=method, k_max=10)
    assert isinstance(dec, Decomposition)
    assert dec.token_ids[0] == i
    assert abs(dec.weights[0] - 2.5) <= 1e-6
    assert dec.fve[0] == pytest.approx(1.0, abs=1e-12)


def test_t1_negative_weight_and_token_ids_mapping():
    """Signed weights, and dictionary.token_ids map atom rows to vocabulary ids."""

    class Dict:
        atoms = unit_atoms(50, 16, seed=2)
        token_ids = np.arange(50) + 1000

    dec = decompose(-2.5 * Dict.atoms[7], Dict, method="omp", k_max=5)
    assert dec.token_ids[0] == 1007
    assert abs(dec.weights[0] + 2.5) <= 1e-6


# T2 ---------------------------------------------------------------------------------


def test_t2_orthonormal_dictionary_mp_equals_omp():
    rng = np.random.default_rng(3)
    q, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    atoms = q.T[:40]  # 40 orthonormal atoms in 64 dimensions
    for _ in range(20):
        x = rng.standard_normal(64)
        mp = decompose(x, atoms, method="mp", k_max=15)
        omp = decompose(x, atoms, method="omp", k_max=15)
        assert mp.token_ids == omp.token_ids
        np.testing.assert_allclose(mp.weights, omp.weights, rtol=0, atol=1e-10)
        np.testing.assert_allclose(mp.fve, omp.fve, rtol=0, atol=1e-10)


# T3 ---------------------------------------------------------------------------------


def test_t3_omp_residual_orthogonal_to_selected_atoms_after_every_step():
    atoms = unit_atoms(1000, 128, seed=4)
    rng = np.random.default_rng(5)
    for _ in range(5):
        x = rng.standard_normal(128)
        for k in range(1, 41):  # OMP is greedy, so k_max=k gives the state after step k
            dec = decompose(x, atoms, method="omp", k_max=k)
            assert len(dec.token_ids) == k
            inner = atoms[dec.token_ids] @ dec.residual
            assert np.max(np.abs(inner)) < 1e-8


# T4 ---------------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["mp", "omp"])
def test_t4_fve_monotone(method):
    atoms = unit_atoms(2000, 256, seed=6)
    rng = np.random.default_rng(7)
    for _ in range(100):
        dec = decompose(rng.standard_normal(256), atoms, method=method, k_max=64)
        fve = np.asarray(dec.fve)
        assert len(fve) == 64
        assert np.all(np.diff(fve) >= 0)
        assert 0 <= fve[0] and fve[-1] <= 1


# T5 ---------------------------------------------------------------------------------


def test_t5_sparse_recovery_omp():
    atoms = unit_atoms(2000, 512, seed=8)
    rng = np.random.default_rng(9)
    hits = 0
    for _ in range(200):
        support = rng.choice(2000, size=3, replace=False)
        w = rng.uniform(0.5, 1.5, size=3) * rng.choice([-1.0, 1.0], size=3)
        dec = decompose(w @ atoms[support], atoms, method="omp", k_max=3)
        hits += set(dec.token_ids[:3]) == set(support.tolist())
    assert hits / 200 >= 0.95


# Behavior shared by both methods ------------------------------------------------------


def test_mp_sums_weights_of_repeated_atoms():
    """MP may re-pick an atom; token_ids are de-duplicated and weights summed."""
    atoms = np.array([[1.0, 0.0], [np.cos(0.3), np.sin(0.3)]])
    x = np.array([1.0, 0.2])
    dec = decompose(x, atoms, method="mp", k_max=30)
    assert len(dec.token_ids) == len(set(dec.token_ids)) == 2
    assert len(dec.fve) == 30 or dec.fve[-1] == pytest.approx(1.0)
    recon = np.asarray(dec.weights) @ atoms[dec.token_ids]
    np.testing.assert_allclose(recon + dec.residual, x, atol=1e-12)


@pytest.mark.parametrize("method", ["mp", "omp"])
def test_reconstruction_plus_residual_equals_target(method):
    atoms = unit_atoms(300, 32, seed=10)
    x = np.random.default_rng(11).standard_normal(32)
    dec = decompose(x, atoms, method=method, k_max=20)
    recon = np.asarray(dec.weights) @ atoms[dec.token_ids]
    np.testing.assert_allclose(recon + dec.residual, x, atol=1e-10)
    assert dec.fve[-1] == pytest.approx(1 - dec.residual @ dec.residual / (x @ x), abs=1e-12)


def test_omp_stops_when_residual_vanishes():
    atoms = unit_atoms(100, 16, seed=12)
    dec = decompose(atoms[3] - 2 * atoms[9], atoms, method="omp", k_max=10)
    assert sorted(dec.token_ids) == [3, 9]
    assert len(dec.fve) == 2


def test_zero_target_gives_empty_decomposition():
    dec = decompose(np.zeros(8), unit_atoms(20, 8, seed=13), method="omp", k_max=5)
    assert dec.token_ids == [] and dec.weights == [] and dec.fve == []


def test_unknown_or_unimplemented_options_raise():
    atoms = unit_atoms(20, 8, seed=14)
    x = np.ones(8)
    with pytest.raises(ValueError):
        decompose(x, atoms, method="bogus")
    with pytest.raises(NotImplementedError):  # non-negative variant is P1
        decompose(x, atoms, method="omp", signed=False)


@pytest.mark.parametrize("method", ["mp", "omp"])
def test_early_stop_is_relative_to_target_norm(method):
    """The zero-residual test is ||r_k|| <= RTOL * ||x||, so it is scale-invariant."""
    atoms = unit_atoms(200, 32, seed=15)
    x = np.random.default_rng(16).standard_normal(32)
    for scale in (1e-12, 1.0, 1e12):  # a dense target never stops early at any scale
        assert len(decompose(scale * x, atoms, method=method, k_max=10).fve) == 10
    exact = atoms[3] - 2 * atoms[9]
    for scale in (1e-12, 1.0, 1e8):  # an exact 2-atom OMP fit stops at k=2 at any scale
        dec = decompose(scale * exact, atoms, method="omp", k_max=10)
        assert len(dec.fve) == 2
