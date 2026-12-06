"""metrics.py: FVE curves, k@tau, null bands and percentiles, top tokens, stability."""

import math

import numpy as np
import pytest

from lexdecomp import metrics
from lexdecomp.pursuit import Decomposition


def test_pad_fve_extends_early_stopped_curve_with_last_value():
    assert metrics.pad_fve([0.5, 1.0], k_max=4).tolist() == [0.5, 1.0, 1.0, 1.0]
    assert metrics.pad_fve([0.1, 0.2, 0.3], k_max=2).tolist() == [0.1, 0.2]
    assert metrics.pad_fve([], k_max=2).tolist() == [0.0, 0.0]


def test_pad_fve_repeats_last_value_even_below_one():
    assert metrics.pad_fve([0.2, 0.7], k_max=5).tolist() == [0.2, 0.7, 0.7, 0.7, 0.7]


def test_k_at_tau_is_smallest_k_reaching_tau():
    fve = [0.3, 0.5, 0.79, 0.8, 0.95]
    assert metrics.k_at_tau(fve, 0.5) == 2
    assert metrics.k_at_tau(fve, 0.8) == 4
    assert metrics.k_at_tau(fve, 0.9) == 5
    assert metrics.k_at_tau(fve, 0.99) is None


def test_k_at_taus_reports_never_reached_as_greater_than_k_max():
    out = metrics.k_at_taus([0.3, 0.6, 0.85], taus=(0.5, 0.8, 0.9), k_max=3)
    assert out == {"0.5": 2, "0.8": 3, "0.9": "> 3"}


def test_null_band_median_and_percentiles_per_k():
    curves = np.tile(np.arange(101, dtype=float)[:, None] / 100, (1, 3))  # 0.00 .. 1.00
    band = metrics.null_band(curves, percentiles=(5, 95))
    assert band["median"] == pytest.approx([0.5] * 3)
    assert band["p5"] == pytest.approx([0.05] * 3)
    assert band["p95"] == pytest.approx([0.95] * 3)


def test_null_percentile_counts_ties_as_half():
    null = np.array([0.1, 0.2, 0.3, 0.4])
    assert metrics.null_percentile(0.25, null) == 50.0
    assert metrics.null_percentile(0.3, null) == 62.5  # 2 below + half of 1 tie
    assert metrics.null_percentile(0.0, null) == 0.0
    assert metrics.null_percentile(1.0, null) == 100.0


def test_null_percentiles_at_ks_uses_k_as_one_based():
    curves = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    out = metrics.null_percentiles_at([0.3, 0.7], curves, ks=(1, 2))
    assert out == {"1": 50.0, "2": 100.0}


def test_visible_whitespace():
    assert metrics.visible_whitespace(" like") == "␣like"
    assert metrics.visible_whitespace("a\nb\tc") == "a↵b⇥c"


def test_top_tokens_decodes_first_n_with_weights():
    dec = Decomposition(
        token_ids=[5, 3, 9], weights=[1.5, -0.5, 0.25], fve=[0.5, 0.7, 0.8], residual=np.zeros(2)
    )
    vocab = {5: " like", 3: "\n", 9: "so"}
    out = metrics.top_tokens(dec, vocab.__getitem__, n=2)
    assert out == [
        {"token_id": 5, "token": "␣like", "weight": 1.5},
        {"token_id": 3, "token": "↵", "weight": -0.5},
    ]


def test_jaccard():
    assert metrics.jaccard([1, 2, 3], [2, 3, 4]) == 0.5
    assert metrics.jaccard([], []) == 1.0


def test_fold_token_strips_leading_whitespace_and_case():
    assert metrics.fold_token(" Like") == metrics.fold_token("like") == "like"
    assert metrics.fold_token("▁Like") == metrics.fold_token("Ġlike") == "like"


def test_mean_pairwise_jaccard_raw_and_folded():
    sets = [[" like", "so"], ["like", "so"], [" Like", "so"]]
    assert metrics.mean_pairwise_jaccard(sets) == pytest.approx((1 / 3) * 3 / 3)
    assert metrics.mean_pairwise_jaccard(sets, fold=True) == 1.0


def test_cosine_and_mean_pairwise_cosine():
    a, b = np.array([1.0, 0.0]), np.array([1.0, 1.0])
    assert metrics.cosine(a, b) == pytest.approx(1 / math.sqrt(2))
    vs = [np.array([1.0, 0.0]), np.array([0.0, 2.0]), np.array([3.0, 0.0])]
    assert metrics.mean_pairwise_cosine(vs) == pytest.approx((0 + 1 + 0) / 3)
