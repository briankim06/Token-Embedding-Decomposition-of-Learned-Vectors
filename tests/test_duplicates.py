"""duplicates.py: near-duplicate atoms and the cosine between missed and picked atoms."""

import numpy as np
import pytest

from lexdecomp import duplicates


def atoms_with_twins():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((200, 32))
    a[10] = a[3]  # exact duplicate pair (3, 10)
    a[20] = -a[5]  # antipodal pair (5, 20)
    a[30] = a[7] + 0.01 * rng.standard_normal(32)  # near duplicate (7, 30)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


@pytest.mark.parametrize("device", ["cpu"])
def test_max_neighbor_cosine_matches_brute_force(device):
    atoms = atoms_with_twins()
    best, arg = duplicates.max_neighbor_cosine(atoms, device=device, chunk=37)
    G = atoms @ atoms.T
    np.fill_diagonal(G, -np.inf)
    np.testing.assert_allclose(best, G.max(axis=1), atol=1e-5)
    np.testing.assert_array_equal(arg, G.argmax(axis=1))
    assert arg[3] == 10 and arg[10] == 3 and best[3] == pytest.approx(1.0, abs=1e-6)


def test_max_abs_neighbor_cosine_catches_antipodal_pairs():
    atoms = atoms_with_twins()
    best, _ = duplicates.max_neighbor_cosine(atoms, device="cpu", chunk=64, absolute=True)
    assert best[5] == pytest.approx(1.0, abs=1e-6) and best[20] == pytest.approx(1.0, abs=1e-6)


def test_neighbor_counts_above_thresholds():
    best = np.array([0.5, 0.995, 0.9995, 1.0, 0.98])
    assert duplicates.count_above(best, (0.99, 0.999)) == {"0.99": 3, "0.999": 2}


def test_miss_report_lists_each_missed_true_atom_with_best_picked_cosine():
    atoms = atoms_with_twins()
    supports = np.array([[3, 50], [60, 61]])
    picks = np.array([[10, 50, 99, 98], [60, 61, 1, 2]])  # trial 0 missed 3 (picked its twin 10)
    rows = duplicates.miss_report(atoms, picks, supports, n_picks=4)
    assert len(rows) == 1
    r = rows[0]
    assert r["trial"] == 0 and r["missed_row"] == 3 and r["closest_picked_row"] == 10
    assert r["max_cosine_to_picked"] == pytest.approx(1.0, abs=1e-9)
    assert r["max_abs_cosine_to_picked"] == pytest.approx(1.0, abs=1e-9)


def test_miss_report_uses_only_first_n_picks_and_handles_no_misses():
    atoms = atoms_with_twins()
    picks = np.array([[0, 1, 3]])
    supports = np.array([[3, 0]])
    assert duplicates.miss_report(atoms, picks, supports, n_picks=3) == []
    rows = duplicates.miss_report(atoms, picks, supports, n_picks=2)
    assert [r["missed_row"] for r in rows] == [3]
