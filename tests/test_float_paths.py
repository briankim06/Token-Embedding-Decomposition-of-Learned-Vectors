"""T11: the float64 CPU path and the float32 batched path agree."""

import numpy as np
import pytest
import torch

from lexdecomp.dictionary import CACHE_DIR, cache_key, load_dictionary
from lexdecomp.pursuit import decompose
from lexdecomp.pursuit_batched import decompose_batch
from lexdecomp.runs import REPO_ROOT, load_config

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def synthetic_atoms():
    a = np.random.default_rng(20).standard_normal((5000, 256))
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def gpt2_dictionary():
    cfg = load_config(REPO_ROOT / "configs/synthetic.yaml")
    d = cfg["dictionaries"][0]
    if not (CACHE_DIR / f"{cache_key(d['model_id'], d['revision'])}.npz").exists():
        pytest.skip("GPT-2 embedding cache not built (needs a Hub download)")
    return load_dictionary(d["model_id"], d["revision"], cfg["dictionary"])


def check_agreement(dictionary, d, method, device):
    X = np.random.default_rng(21).standard_normal((20, d))  # 20 fixed vectors
    out = decompose_batch(X, dictionary, method=method, k_max=10, device=device)
    assert out["fve"].shape == (20, 10) and out["token_ids"].shape == (20, 10)
    for b in range(20):
        ref = decompose(X[b], dictionary, method=method, k_max=10)
        assert out["token_ids"][b, 0] == ref.token_ids[0]
        assert abs(out["fve"][b, 9] - ref.fve[9]) < 1e-3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["mp", "omp"])
def test_t11_float_paths_agree_synthetic(method, device):
    check_agreement(synthetic_atoms(), 256, method, device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["mp", "omp"])
def test_t11_float_paths_agree_gpt2(method, device):
    check_agreement(gpt2_dictionary(), 768, method, device)


@pytest.mark.parametrize("method", ["mp", "omp"])
def test_batched_reconstruction_matches_fve(method):
    atoms = synthetic_atoms()
    X = np.random.default_rng(22).standard_normal((8, 256))
    out = decompose_batch(X, atoms, method=method, k_max=12, batch_size=3)
    for b in range(8):
        recon = out["weights"][b] @ atoms[out["token_ids"][b]]
        r = X[b] - recon
        assert out["fve"][b, -1] == pytest.approx(1 - r @ r / (X[b] @ X[b]), abs=1e-4)
        assert np.all(np.diff(out["fve"][b]) >= -1e-6)


def test_batched_omp_never_repeats_an_atom():
    out = decompose_batch(
        np.random.default_rng(23).standard_normal((4, 256)), synthetic_atoms(), "omp", k_max=30
    )
    for row in out["token_ids"]:
        assert len(set(row.tolist())) == 30
