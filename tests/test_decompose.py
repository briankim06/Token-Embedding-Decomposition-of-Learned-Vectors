"""Decomposition of a trained vector's delta and its comparison with the null bands."""

import json

import numpy as np
import pytest
import yaml

from lexdecomp import cli, decompose
from lexdecomp.dictionary import build_dictionary

DICT_CFG = {"center": False, "drop_norm_percentile": 0.0, "word_start_only": False}
N = 12


def _dictionary():
    """12 orthogonal atoms (the unit vectors), with row norms 1..12 before normalization."""
    td = build_dictionary(np.eye(N) * np.arange(1, N + 1)[:, None], [], DICT_CFG)
    td.tokens = np.array([f"▁tok{i}" for i in range(N)])
    return td


def _bands(k_max=8, median=0.3, lo=0.2, hi=0.4):
    band = {"median": [median] * k_max, "p5": [lo] * k_max, "p95": [hi] * k_max}
    return {"covariance_matched": {"omp": band, "mp": band}, "isotropic": {"omp": band, "mp": band}}


def test_decompose_delta_recovers_the_tokens_and_weights():
    td = _dictionary()
    delta = 2.0 * td.atoms[3] - 1.5 * td.atoms[7]
    out = decompose.decompose_delta(delta, td, "omp", k_max=8)
    assert [t["token_id"] for t in out["top_tokens"]] == [3, 7]
    assert [t["rank"] for t in out["top_tokens"]] == [1, 2]
    assert [t["token"] for t in out["top_tokens"]] == ["▁tok3", "▁tok7"]
    assert [t["weight"] for t in out["top_tokens"]] == pytest.approx([2.0, -1.5])
    # weights on the unnormalized rows divide by the row norm (4 and 8)
    assert [t["raw_weight"] for t in out["top_tokens"]] == pytest.approx([0.5, -0.1875])
    assert out["fve"][:2] == pytest.approx([4 / 6.25, 1.0]) and len(out["fve"]) == 8
    assert out["fve"][2:] == pytest.approx([1.0] * 6)  # padded after the early stop
    assert out["k_at_tau"] == {"0.5": 1, "0.8": 2, "0.9": 2}
    assert out["top10_equal_first_10_of_full_run"] is True


def test_top_weights_come_from_the_refit_at_k_10():
    """Decision 1 (design.md 7): the k-term reconstruction is the run with k_max = k."""
    rng = np.random.default_rng(0)
    td = build_dictionary(rng.normal(size=(60, 16)), [], DICT_CFG)
    delta = rng.normal(size=16)
    out = decompose.decompose_delta(delta, td, "omp", k_max=14)
    ten = decompose.pursuit.decompose(delta, td, method="omp", k_max=10)
    assert [t["token_id"] for t in out["top_tokens"]] == ten.token_ids
    assert [t["weight"] for t in out["top_tokens"]] == pytest.approx(ten.weights)
    assert out["top_tokens"][-1]["fve_after"] == pytest.approx(out["fve"][9])
    assert out["top10_equal_first_10_of_full_run"] is True


def test_compare_to_null_reports_the_band_at_each_k():
    fve = [0.1, 0.25, 0.3, 0.45, 0.5]
    cmp = decompose.compare_to_null(fve, _bands(k_max=5), "omp", [1, 4])
    one, four = cmp["covariance_matched"]["1"], cmp["covariance_matched"]["4"]
    assert one == {
        "fve": 0.1,
        "null_median": 0.3,
        "null_p5": 0.2,
        "null_p95": 0.4,
        "above_band": False,
        "below_band": True,
    }
    assert four["above_band"] is True and four["below_band"] is False
    assert set(cmp) == {"covariance_matched", "isotropic"}


def _fake_run(root, passed, name="use-like-tiny-seed0"):
    run = root / "neologism" / name
    run.mkdir(parents=True)
    td = _dictionary()
    np.save(run / "init_vector.npy", np.ones(N, dtype=np.float32))
    np.save(
        run / "final_vector.npy",
        (np.ones(N) + 2.0 * td.atoms[3] - 1.5 * td.atoms[7]).astype(np.float32),
    )
    gate = {"like_rate": {"closure": 0.1, "passed": passed}}
    metrics = {
        "training_gate_passed": passed,
        "training_gate": gate,
        "concept": "use-like",
        "seed": 0,
    }
    (run / "metrics.json").write_text(json.dumps(metrics))
    (run / "config.yaml").write_text(yaml.safe_dump({"model_id": "x/tiny", "revision": "r0"}))
    nulls = root / "nulls" / "tiny"
    nulls.mkdir(parents=True, exist_ok=True)
    (nulls / "metrics.json").write_text(
        json.dumps({"n_atoms": N, "k_max": 8, "samples_per_null": 5, "bands": _bands()})
    )
    return run


CFG = {"k_max": 8, "null_percentile_k": [1, 5, 20], "dictionary": DICT_CFG, "dictionaries": []}


def test_a_failed_gate_run_needs_the_exploratory_flag(tmp_path):
    run = _fake_run(tmp_path, passed=False)
    with pytest.raises(ValueError, match="failed its training gate"):
        decompose.run_decompose(run, "omp", CFG, tmp_path, td=_dictionary())
    assert not (tmp_path / "exploratory-decompose").exists()


def test_exploratory_decomposition_is_labelled_and_kept_apart(tmp_path):
    run = _fake_run(tmp_path, passed=False)
    out = decompose.run_decompose(run, "omp", CFG, tmp_path, exploratory=True, td=_dictionary())
    assert out == tmp_path / "exploratory-decompose" / "use-like-tiny-seed0-omp"
    m = json.loads((out / "metrics.json").read_text())
    assert m["exploratory"] is True and m["training_gate_passed"] is False
    assert m["label"] == "exploratory; failed-gate run; outside RQ2 to RQ4"
    assert m["target"] == "x_trained - x_init" and m["method"] == "omp" and m["n_atoms"] == N
    assert [t["token_id"] for t in m["top_tokens"]] == [3, 7]
    assert m["delta_norm"] == pytest.approx(2.5) and m["k_max"] == 8
    # reported at the configured k that fit, plus k_max
    assert set(m["null_comparison"]["covariance_matched"]) == {"1", "5", "8"}
    assert m["null_comparison"]["covariance_matched"]["1"]["above_band"] is True
    assert m["null_source"] == "nulls/tiny/metrics.json"
    assert np.load(out / "delta.npy") == pytest.approx(2.0 * np.eye(N)[3] - 1.5 * np.eye(N)[7])
    # the training run's own files are untouched
    assert json.loads((run / "metrics.json").read_text())["training_gate_passed"] is False


def test_a_passed_gate_run_is_not_labelled_exploratory(tmp_path):
    run = _fake_run(tmp_path, passed=True)
    out = decompose.run_decompose(run, "omp", CFG, tmp_path, td=_dictionary())
    assert out.parent.name == "decompose"
    m = json.loads((out / "metrics.json").read_text())
    assert m["exploratory"] is False and m["label"] == "training gate passed"


def test_the_dictionary_must_match_the_null_run(tmp_path):
    run = _fake_run(tmp_path, passed=False)
    small = build_dictionary(np.eye(N)[:5], [], DICT_CFG)
    with pytest.raises(ValueError, match="different dictionary"):
        decompose.run_decompose(run, "omp", CFG, tmp_path, exploratory=True, td=small)


def test_cli_refuses_a_failed_gate_run_without_the_flag(tmp_path, capsys):
    run = _fake_run(tmp_path, passed=False)
    code = cli.main(["decompose", "--run", str(run), "--out-dir", str(tmp_path)])
    assert code == 2 and "failed its training gate" in capsys.readouterr().err
