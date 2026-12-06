"""Near-duplicate atoms and noiseless recovery misses (diagnostic; changes no rule).

For unit atoms the cosine is the inner product, cos(i, j) = <d_i, d_j>.

- Nearest neighbor: for each atom i, max_{j != i} cos(i, j) (or |cos| with absolute=True),
  computed in float32 chunks of rows on CPU or MPS.
- Misses: in a noiseless synthetic trial, a true atom s is missed if it is not among the
  first n_picks picks. For each miss, report max_p cos(s, p) and max_p |cos(s, p)| over
  those picks, and the pick that attains the |cos| maximum.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

THRESHOLDS = (0.99, 0.999)


def max_neighbor_cosine(atoms, device="cpu", chunk=1024, absolute=False):
    """Per atom: (max_{j != i} cos or |cos|, argmax j). Float32, chunked over rows."""
    D = torch.as_tensor(np.asarray(atoms), dtype=torch.float32, device=device)
    best, arg = [], []
    for s in range(0, len(D), chunk):
        G = D[s : s + chunk] @ D.T
        if absolute:
            G = G.abs()
        rows = torch.arange(len(G), device=device)
        G[rows, rows + s] = -float("inf")  # exclude the atom itself
        v, i = G.max(dim=1)
        best.append(v.cpu())
        arg.append(i.cpu())
    return torch.cat(best).double().numpy(), torch.cat(arg).numpy()


def count_above(values, thresholds=THRESHOLDS) -> dict[str, int]:
    """Number of entries strictly above each threshold."""
    values = np.asarray(values)
    return {f"{t:g}": int((values > t).sum()) for t in thresholds}


def miss_report(atoms, picks, supports, n_picks) -> list[dict]:
    """One row per true atom missing from the first n_picks picks of its trial."""
    atoms = np.asarray(atoms, dtype=np.float64)
    out = []
    for t, (p, s) in enumerate(zip(picks, supports, strict=True)):
        first = [int(x) for x in list(p)[:n_picks]]
        for row in (int(x) for x in s):
            if row in first:
                continue
            cos = atoms[first] @ atoms[row]
            j = int(np.argmax(np.abs(cos)))
            out.append(
                {
                    "trial": t,
                    "missed_row": row,
                    "closest_picked_row": first[j],
                    "max_cosine_to_picked": float(cos.max()),
                    "max_abs_cosine_to_picked": float(np.abs(cos[j])),
                }
            )
    return out


def run_duplicates(td, synthetic_dir: Path, cfg: dict, device: str) -> tuple[dict, list, list]:
    """Misses after 2m picks in every noiseless cell, plus nearest-neighbor counts.

    Returns (metrics, miss rows, near-duplicate pair rows above the lowest threshold)."""
    tok = (lambda r: str(td.tokens[td.token_ids[r]])) if td.tokens is not None else str
    misses, cells = [], []
    for method in cfg["methods"]:
        for m in cfg["m_values"]:
            tag = f"{method}_m{m}_snrinf"
            picks = np.load(synthetic_dir / f"{tag}_picks.npy")
            supports = np.load(synthetic_dir / f"{tag}_supports.npy")
            rows = miss_report(td.atoms, picks, supports, n_picks=2 * m)
            for r in rows:
                r.update(
                    method=method,
                    m=m,
                    missed_token_id=int(td.token_ids[r["missed_row"]]),
                    missed_token=tok(r["missed_row"]),
                    closest_picked_token_id=int(td.token_ids[r["closest_picked_row"]]),
                    closest_picked_token=tok(r["closest_picked_row"]),
                )
            misses += rows
            cells.append({"method": method, "m": m, "n_trials": len(picks), "n_misses": len(rows)})
    best, arg = max_neighbor_cosine(td.atoms, device=device)
    best_abs, _ = max_neighbor_cosine(td.atoms, device=device, absolute=True)
    lo = min(THRESHOLDS)
    pairs = [
        {
            "row": int(i),
            "token_id": int(td.token_ids[i]),
            "token": tok(int(i)),
            "neighbor_token_id": int(td.token_ids[arg[i]]),
            "neighbor_token": tok(int(arg[i])),
            "cosine": float(best[i]),
        }
        for i in np.flatnonzero(best > lo)
    ]
    metrics = {
        "device": device,
        "n_atoms": int(len(td.atoms)),
        "noiseless_misses_after_2m": {
            "cells": cells,
            "n_misses": len(misses),
            "max_cosine_to_picked": [r["max_cosine_to_picked"] for r in misses],
            "max_abs_cosine_to_picked": [r["max_abs_cosine_to_picked"] for r in misses],
        },
        "atoms_with_neighbor_cosine_above": count_above(best),
        "atoms_with_neighbor_abs_cosine_above": count_above(best_abs),
    }
    return metrics, misses, pairs


def jsonl(rows) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
