"""Decompose a trained neologism vector's delta over the token dictionary (``decompose``).

The target is the training delta x_trained - x_init. It is decomposed with MP or OMP in
float64 (pursuit.py), and its FVE(k) curve is set against the null bands saved by
``lexdecomp nulls`` for the same dictionary.

A run that failed its training gate is excluded from RQ2 to RQ4 (design.md 3.6). It can
still be decomposed with ``--exploratory``; the output then goes to
``results/exploratory-decompose/`` and is labelled exploratory and failed-gate.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from lexdecomp import metrics as M
from lexdecomp import pursuit
from lexdecomp.dictionary import TokenDictionary, load_dictionary
from lexdecomp.runs import RESULTS_DIR, base_meta, load_config, now_iso, write_run_files

EXPLORATORY_LABEL = "exploratory; failed-gate run; outside RQ2 to RQ4"
TAUS = (0.5, 0.8, 0.9)
MAIN_NULL = "covariance_matched"
TOP_N = 10


def decompose_delta(delta: np.ndarray, td: TokenDictionary, method: str, k_max: int) -> dict:
    """FVE(k) for k = 1..k_max, k@tau, and the top-10 tokens of the delta.

    The top-10 are the first ten picks with the weights of the decomposition run with
    k_max = 10 (for OMP, the least-squares refit at step 10; design.md 7, decision 1).
    """
    full = pursuit.decompose(delta, td, method=method, k_max=k_max)
    top = pursuit.decompose(delta, td, method=method, k_max=TOP_N)
    fve = M.pad_fve(full.fve, k_max)
    tokens = td.tokens

    def decode(token_id: int) -> str:
        return str(tokens[token_id]) if tokens is not None else str(token_id)

    rows = M.top_tokens(top, decode, TOP_N)
    raw = td.raw_weights(top.token_ids, top.weights)
    for rank, (row, w_raw) in enumerate(zip(rows, raw, strict=True), start=1):
        row.update(rank=rank, raw_weight=float(w_raw), fve_after=float(top.fve[rank - 1]))
    return {
        "fve": fve.tolist(),
        "k_at_tau": M.k_at_taus(fve, TAUS, k_max),
        "top_tokens": rows,
        "top10_equal_first_10_of_full_run": top.token_ids == full.token_ids[:TOP_N],
        "token_ids": full.token_ids,
        "weights": full.weights,
    }


def compare_to_null(fve: list[float], bands: dict, method: str, ks: list[int]) -> dict:
    """FVE(k) next to each null's median and percentile band at the given k (1-based).

    ``bands`` is the "bands" entry of a nulls metrics.json: {null: {method: {"median",
    "p<lo>", "p<hi>"}}}. "above_band" means FVE(k) is above the band's upper percentile.
    """
    out: dict[str, Any] = {}
    for name, per_method in bands.items():
        band = per_method[method]
        lo, hi = sorted((k for k in band if k != "median"), key=lambda s: float(s[1:]))
        out[name] = {
            str(k): {
                "fve": fve[k - 1],
                "null_median": band["median"][k - 1],
                f"null_{lo}": band[lo][k - 1],
                f"null_{hi}": band[hi][k - 1],
                "above_band": bool(fve[k - 1] > band[hi][k - 1]),
                "below_band": bool(fve[k - 1] < band[lo][k - 1]),
            }
            for k in ks
        }
    return out


def _dictionary_entry(cfg: dict, model_id: str, revision: str) -> dict:
    for d in cfg["dictionaries"]:
        if d["model_id"] == model_id and d["revision"] == revision:
            return d
    raise ValueError(f"{model_id}@{revision} is not among the config's dictionaries")


def run_decompose(
    run_dir: Path,
    method: str,
    cfg: dict,
    root: Path = RESULTS_DIR,
    exploratory: bool = False,
    td: TokenDictionary | None = None,
) -> Path:
    """Decompose the delta of the neologism run in ``run_dir``; write metrics and arrays.

    ``cfg`` is the nulls config: it names the dictionary settings, k_max, and the k at
    which the null comparison is reported. ``td`` replaces the dictionary load in tests.
    """
    start = now_iso()
    run_dir = Path(run_dir)
    run_metrics = json.loads((run_dir / "metrics.json").read_text())
    run_cfg = load_config(run_dir / "config.yaml")
    passed = bool(run_metrics["training_gate_passed"])
    if not passed and not exploratory:
        raise ValueError(
            f"{run_dir.name} failed its training gate, so it is excluded from RQ2 to RQ4. "
            "Pass --exploratory to decompose it anyway; the result is labelled as such."
        )
    if td is None:
        d = _dictionary_entry(cfg, run_cfg["model_id"], run_cfg["revision"])
        td = load_dictionary(
            d["model_id"], d["revision"], cfg["dictionary"], d.get("exclude_tokens", ())
        )
    slug = run_cfg["model_id"].split("/")[-1] + ("-smoke" if cfg.get("is_smoke") else "")
    nulls_path = Path(root) / "nulls" / slug / "metrics.json"
    nulls = json.loads(nulls_path.read_text())
    if nulls["n_atoms"] != len(td.atoms):
        raise ValueError(f"{nulls_path} was built on a different dictionary")

    x_init = np.load(run_dir / "init_vector.npy").astype(np.float64)
    x_final = np.load(run_dir / "final_vector.npy").astype(np.float64)
    delta = x_final - x_init
    k_max = min(cfg["k_max"], nulls["k_max"])
    out = decompose_delta(delta, td, method, k_max)
    ks = sorted({*(k for k in cfg["null_percentile_k"] if k <= k_max), k_max})
    comparison = compare_to_null(out["fve"], nulls["bands"], method, ks)

    teacher = (run_cfg.get("teacher") or {}).get("model_id", run_cfg["model_id"])
    metrics = {
        "label": EXPLORATORY_LABEL if not passed else "training gate passed",
        "exploratory": not passed,
        "training_gate_passed": passed,
        "training_gate": run_metrics["training_gate"],
        "run": run_dir.name,
        "concept": run_metrics["concept"],
        "seed": run_metrics["seed"],
        "teacher_model_id": teacher,
        "target": "x_trained - x_init",
        "method": method,
        "k_max": k_max,
        "n_atoms": int(len(td.atoms)),
        "dictionary_config": td.config,
        "delta_norm": float(np.linalg.norm(delta)),
        "init_norm": float(np.linalg.norm(x_init)),
        "delta_norm_over_init_norm": float(np.linalg.norm(delta) / np.linalg.norm(x_init)),
        "cos_final_init": M.cosine(x_final, x_init),
        "fve": out["fve"],
        "k_at_tau": out["k_at_tau"],
        "top_tokens": out["top_tokens"],
        "top10_equal_first_10_of_full_run": out["top10_equal_first_10_of_full_run"],
        "null_source": str(nulls_path.relative_to(root)),
        "null_samples": nulls["samples_per_null"],
        "main_null": MAIN_NULL,
        "null_comparison": comparison,
    }
    experiment = "decompose" if passed else "exploratory-decompose"
    out_dir = Path(root) / experiment / f"{run_dir.name}-{method}"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = base_meta(run_metrics["seed"], run_cfg["model_id"], run_cfg["revision"])
    meta.update(start_time=start, end_time=now_iso(), device="cpu")
    write_run_files(out_dir, {**cfg, "run": str(run_dir), "method": method}, meta, metrics)
    np.save(out_dir / "token_ids.npy", np.array(out["token_ids"]))
    np.save(out_dir / "weights.npy", np.array(out["weights"]))
    np.save(out_dir / "delta.npy", delta)
    return out_dir
