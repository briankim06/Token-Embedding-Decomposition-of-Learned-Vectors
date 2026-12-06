"""M2 runners (synthetic recovery, nulls, dictionary report) and T12 determinism."""

import json

import numpy as np
import pytest

from lexdecomp import cli, experiments
from lexdecomp.dictionary import build_dictionary
from lexdecomp.runs import REPO_ROOT, apply_smoke, load_config

DCFG = {"center": True, "drop_norm_percentile": 1.0, "word_start_only": False}


@pytest.fixture(scope="module")
def small_dict():
    E = np.random.default_rng(0).standard_normal((3000, 128)) + 2.0
    return build_dictionary(E, drop_ids={0: "special"}, cfg=DCFG)


SYN_CFG = {
    "seed": 0,
    "methods": ["mp", "omp"],
    "m_values": [1, 3],
    "weight_range": [0.5, 1.5],
    "snr": [float("inf"), 3],
    "trials_per_cell": 20,
    "k_max": 64,
    "device": "cpu",
    "gate": {"method": "omp", "m": 3, "snr": float("inf"), "n_picks": 6, "min_recall": 0.9},
}


def test_run_synthetic_covers_grid_and_reports_recall(small_dict):
    metrics, raw = experiments.run_synthetic(small_dict, SYN_CFG)
    cells = metrics["cells"]
    assert len(cells) == 2 * 2 * 2
    keys = {(c["method"], c["m"], c["snr"]) for c in cells}
    assert ("omp", 3, "inf") in keys and ("mp", 1, "3") in keys
    for c in cells:
        assert 0 <= c["recall_at_m"] <= c["recall_at_2m"] <= 1
        assert c["n_trials"] == 20
    assert set(raw) >= {"omp_m3_snrinf_picks", "omp_m3_snrinf_supports"}


def test_gate_reports_float32_and_float64_recall(small_dict):
    metrics, _ = experiments.run_synthetic(small_dict, SYN_CFG)
    gate = metrics["gate"]
    assert gate["n_picks"] == 6 and gate["min_recall"] == 0.9
    assert 0 <= gate["recall_float32_batched"] <= 1 and 0 <= gate["recall_float64"] <= 1
    expected = min(gate["recall_float32_batched"], gate["recall_float64"]) >= 0.9
    assert gate["passed"] is expected


def test_run_nulls_saves_bands_and_curves(small_dict):
    cfg = {
        "seed": 0,
        "nulls": ["isotropic", "covariance_matched", "dense_mixture"],
        "dense_mixture_size": 50,
        "samples_per_null": 30,
        "methods": ["mp", "omp"],
        "k_max": 16,
        "percentile_band": [5, 95],
        "device": "cpu",
    }
    metrics, raw = experiments.run_nulls(small_dict, cfg)
    for null in cfg["nulls"]:
        for method in cfg["methods"]:
            band = metrics["bands"][null][method]
            assert len(band["median"]) == len(band["p5"]) == len(band["p95"]) == 16
            assert all(lo <= hi for lo, hi in zip(band["p5"], band["p95"], strict=True))
            assert raw[f"{null}_{method}_fve"].shape == (30, 16)


def test_runs_are_deterministic_given_seed(small_dict):
    a, _ = experiments.run_synthetic(small_dict, SYN_CFG)
    b, _ = experiments.run_synthetic(small_dict, SYN_CFG)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_run_slug():
    assert experiments.run_slug("google/gemma-3-1b-it", smoke=False) == "gemma-3-1b-it"
    assert experiments.run_slug("openai-community/gpt2", smoke=True) == "gpt2-smoke"


# CLI on the real GPT-2 dictionary (smoke sizes) ----------------------------------------


def run_cli(args):
    return cli.main(args)


def test_t12_synthetic_smoke_is_deterministic(tmp_path):
    for name in ("a", "b"):
        code = run_cli(
            ["synthetic", "--config", "configs/synthetic.yaml", "--smoke",
             "--out-dir", str(tmp_path / name)]
        )  # fmt: skip
        assert code == 0
    files = [tmp_path / n / "synthetic" / "gpt2-smoke" / "metrics.json" for n in ("a", "b")]
    assert files[0].read_text() == files[1].read_text()


@pytest.mark.parametrize("command", ["dictionary", "synthetic", "nulls"])
def test_smoke_commands_write_results_contract(command, tmp_path):
    config = "configs/synthetic.yaml" if command == "dictionary" else f"configs/{command}.yaml"
    assert run_cli([command, "--config", config, "--smoke", "--out-dir", str(tmp_path)]) == 0
    experiment = "dictionaries" if command == "dictionary" else command
    run_dir = tmp_path / experiment / "gpt2-smoke"
    for f in ("config.yaml", "meta.json", "metrics.json"):
        assert (run_dir / f).exists()
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["model_id"] == "openai-community/gpt2" and "end_time" in meta


def test_dictionary_command_writes_report_and_dropped_list(tmp_path):
    run_cli(
        ["dictionary", "--config", "configs/synthetic.yaml", "--smoke", "--out-dir", str(tmp_path)]
    )
    run_dir = tmp_path / "dictionaries" / "gpt2-smoke"
    m = json.loads((run_dir / "metrics.json").read_text())
    for key in ("vocab_rows", "dimension", "dropped_per_reason", "norm_cutoff", "n_atoms",
                "tied_embeddings"):  # fmt: skip
        assert key in m
    rows = [
        json.loads(line) for line in (run_dir / "dropped_tokens.jsonl").read_text().splitlines()
    ]
    assert len(rows) == sum(m["dropped_per_reason"].values())
    assert {"token_id", "token", "reason"} <= set(rows[0])


def test_model_filter_selects_one_dictionary():
    cfg = load_config(REPO_ROOT / "configs/synthetic.yaml")
    chosen = experiments.select_dictionaries(cfg, "google/gemma-3-1b-it")
    assert [d["model_id"] for d in chosen] == ["google/gemma-3-1b-it"]
    with pytest.raises(ValueError):
        experiments.select_dictionaries(cfg, "nope/model")
    assert len(experiments.select_dictionaries(apply_smoke(cfg), None)) == 1


def test_duplicates_smoke_reads_synthetic_results(tmp_path):
    common = ["--config", "configs/synthetic.yaml", "--smoke", "--out-dir", str(tmp_path)]
    assert run_cli(["synthetic", *common]) == 0
    assert run_cli(["duplicates", *common]) == 0
    run_dir = tmp_path / "duplicates" / "gpt2-smoke"
    m = json.loads((run_dir / "metrics.json").read_text())
    assert set(m["atoms_with_neighbor_cosine_above"]) == {"0.99", "0.999"}
    assert "n_misses" in m["noiseless_misses_after_2m"]
    assert (run_dir / "misses.jsonl").exists() and (run_dir / "near_duplicates.jsonl").exists()


def test_duplicates_requires_synthetic_results(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_cli(["duplicates", "--config", "configs/synthetic.yaml", "--smoke",
                 "--out-dir", str(tmp_path)])  # fmt: skip
