"""Experiment runners for M2: dictionary report, synthetic recovery (RQ1), null bands.

Runners take a built ``TokenDictionary`` and a resolved config and return
``(metrics, raw)``: a JSON-ready dict and a dict of NumPy arrays to save as .npy.
``main_*`` functions are the CLI entry points that load dictionaries and write
``results/<experiment>/<model-slug>[-smoke]/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from lexdecomp import metrics as M
from lexdecomp import nulls
from lexdecomp.dictionary import (
    TokenDictionary,
    dictionary_metrics,
    dropped_token_rows,
    load_dictionary,
)
from lexdecomp.pursuit import decompose
from lexdecomp.pursuit_batched import decompose_batch
from lexdecomp.runs import (
    RESULTS_DIR,
    base_meta,
    default_device,
    now_iso,
    seed_everything,
    write_run_files,
)


def snr_key(snr: float) -> str:
    """JSON-safe SNR label: "inf", "10", "3"."""
    return "inf" if np.isinf(snr) else f"{float(snr):g}"


def _device(cfg: dict) -> str:
    dev = cfg.get("device", "auto")
    return default_device() if dev == "auto" else dev


def run_synthetic(td: TokenDictionary, cfg: dict[str, Any]) -> tuple[dict, dict]:
    """Recall of the true atoms within the first m and 2m picks, per (method, m, SNR).

    Each (m, SNR) cell draws its targets once from rng([seed, m, snr index]) and runs
    every method on the same targets with the batched float32 path. The gate cell is
    rerun in float64 with ``pursuit.decompose``.
    """
    device = _device(cfg)
    cells, raw, gate_targets = [], {}, None
    g = cfg.get("gate")
    for si, snr in enumerate(cfg["snr"]):
        snr = float(snr)
        for m in cfg["m_values"]:
            rng = np.random.default_rng([cfg["seed"], m, si])
            X, supports, _ = nulls.synthetic_batch(
                td.atoms, m, cfg["weight_range"], snr, cfg["trials_per_cell"], rng
            )
            k = min(2 * m, cfg["k_max"])
            if g and m == g["m"] and snr == float(g["snr"]):
                gate_targets = (X, supports)
            for method in cfg["methods"]:
                out = decompose_batch(X, td.atoms, method=method, k_max=k, device=device)
                picks = out["token_ids"]  # atom rows: td.atoms is passed as a bare array
                tag = f"{method}_m{m}_snr{snr_key(snr)}"
                raw[f"{tag}_picks"], raw[f"{tag}_supports"] = picks, supports
                cells.append(
                    {
                        "method": method,
                        "m": m,
                        "snr": snr_key(snr),
                        "n_trials": len(X),
                        "recall_at_m": float(nulls.recall(picks, supports, m).mean()),
                        "recall_at_2m": float(nulls.recall(picks, supports, 2 * m).mean()),
                        "exact_at_m": float((nulls.recall(picks, supports, m) == 1).mean()),
                    }
                )
    out = {"device": device, "n_atoms": int(len(td.atoms)), "cells": cells}
    if g:
        out["gate"] = _gate(td, g, gate_targets, cells)
    return out, raw


def _gate(td, g, targets, cells) -> dict:
    """PRD experiment gate: mean recall of the true atoms within the first n_picks picks on
    the gate cell, from the batched float32 run (n_picks = 2m, reused from the grid) and
    from a float64 rerun of the same targets. Passes only if both reach min_recall."""
    if targets is None:
        raise ValueError("gate cell (m, snr) is not part of the synthetic grid")
    if g["n_picks"] != 2 * g["m"]:
        raise ValueError("gate n_picks must equal 2m so the batched cell can be reused")
    key = (g["method"], g["m"], snr_key(float(g["snr"])))
    r32 = next(c for c in cells if (c["method"], c["m"], c["snr"]) == key)["recall_at_2m"]
    X, supports = targets
    picks64 = [decompose(x, td.atoms, method=g["method"], k_max=g["n_picks"]).token_ids for x in X]
    r64 = float(nulls.recall(picks64, supports, g["n_picks"]).mean())
    return {
        "method": g["method"],
        "m": g["m"],
        "snr": key[2],
        "n_picks": g["n_picks"],
        "min_recall": g["min_recall"],
        "n_trials": len(X),
        "recall_float32_batched": r32,
        "recall_float64": r64,
        "passed": bool(min(r32, r64) >= g["min_recall"]),
    }


def run_nulls(td: TokenDictionary, cfg: dict[str, Any]) -> tuple[dict, dict]:
    """FVE(k) curves for each null and method; saves the median and percentile band per k.

    Null samples come from rng([seed, null index]); rows for the covariance-matched and
    dense-mixture nulls are the centered, unnormalized token rows (atoms * norms).
    """
    device = _device(cfg)
    rows = td.atoms * td.norms[:, None]
    bands: dict[str, dict] = {}
    raw = {}
    for ni, name in enumerate(cfg["nulls"]):
        rng = np.random.default_rng([cfg["seed"], ni])
        X = nulls.sample_null(
            name, cfg["samples_per_null"], rows, rng, dense_size=cfg.get("dense_mixture_size", 500)
        )
        raw[f"{name}_targets"] = X
        bands[name] = {}
        for method in cfg["methods"]:
            out = decompose_batch(X, td.atoms, method=method, k_max=cfg["k_max"], device=device)
            curves = out["fve"].astype(np.float64)
            raw[f"{name}_{method}_fve"] = curves
            bands[name][method] = M.null_band(curves, tuple(cfg["percentile_band"]))
    return {
        "device": device,
        "n_atoms": int(len(td.atoms)),
        "samples_per_null": cfg["samples_per_null"],
        "k_max": cfg["k_max"],
        "bands": bands,
    }, raw


# CLI entry points ---------------------------------------------------------------------


def run_slug(model_id: str, smoke: bool) -> str:
    return model_id.split("/")[-1] + ("-smoke" if smoke else "")


def select_dictionaries(cfg: dict, model_id: str | None) -> list[dict]:
    dicts = cfg["dictionaries"]
    if model_id is None:
        return dicts
    chosen = [d for d in dicts if d["model_id"] == model_id]
    if not chosen:
        raise ValueError(f"{model_id!r} is not among the config's dictionaries")
    return chosen


def _load(d: dict, cfg: dict) -> TokenDictionary:
    return load_dictionary(
        d["model_id"], d["revision"], cfg["dictionary"], exclude_tokens=d.get("exclude_tokens", ())
    )


def _write(root, experiment, d, cfg, metrics, raw=None, extra=None) -> Path:
    run_dir = Path(root) / experiment / run_slug(d["model_id"], cfg.get("is_smoke", False))
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = base_meta(cfg.get("seed"), d["model_id"], d["revision"])
    meta["start_time"] = cfg["_start_time"]
    meta["end_time"] = now_iso()
    resolved = {k: v for k, v in cfg.items() if not k.startswith("_")}
    write_run_files(run_dir, {**resolved, "dictionaries": [d]}, meta, metrics)
    for name, arr in (raw or {}).items():
        np.save(run_dir / f"{name}.npy", arr)
    for name, text in (extra or {}).items():
        (run_dir / name).write_text(text)
    return run_dir


def main_experiment(experiment: str, cfg: dict, model_id: str | None, out_dir=None) -> int:
    """Run ``dictionary``, ``synthetic``, ``nulls`` or ``duplicates`` for each dictionary."""
    root = Path(out_dir) if out_dir else RESULTS_DIR
    for d in select_dictionaries(cfg, model_id):
        cfg = {**cfg, "_start_time": now_iso()}
        seed_everything(cfg.get("seed", 0))
        td = _load(d, cfg)
        if experiment == "dictionary":
            rows = dropped_token_rows(td, td.tokens)
            jsonl = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            run_dir = _write(
                root, "dictionaries", d, cfg, dictionary_metrics(td),
                extra={"dropped_tokens.jsonl": jsonl},
            )  # fmt: skip
        elif experiment == "synthetic":
            metrics, raw = run_synthetic(td, cfg)
            run_dir = _write(root, "synthetic", d, cfg, metrics, raw)
            gate = metrics.get("gate")
            if gate:
                print(f"[{d['model_id']}] experiment gate passed: {gate['passed']}")
        elif experiment == "nulls":
            metrics, raw = run_nulls(td, cfg)
            run_dir = _write(root, "nulls", d, cfg, metrics, raw)
        elif experiment == "duplicates":
            from lexdecomp import duplicates as dup

            syn = root / "synthetic" / run_slug(d["model_id"], cfg.get("is_smoke", False))
            if not (syn / "metrics.json").exists():
                raise FileNotFoundError(f"run `lexdecomp synthetic` first: {syn} is missing")
            if json.loads((syn / "metrics.json").read_text())["n_atoms"] != len(td.atoms):
                raise ValueError(f"{syn} was built on a different dictionary")
            metrics, misses, pairs = dup.run_duplicates(td, syn, cfg, _device(cfg))
            extra = {"misses.jsonl": dup.jsonl(misses), "near_duplicates.jsonl": dup.jsonl(pairs)}
            run_dir = _write(root, "duplicates", d, cfg, metrics, extra=extra)
        else:
            raise ValueError(experiment)
        print(f"wrote {run_dir}")
    return 0
