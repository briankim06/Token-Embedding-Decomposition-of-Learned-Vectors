"""Metrics on decompositions: FVE curves, k@tau, null bands and percentiles,
top tokens, and stability across seeds.

FVE(k) = 1 - ||r_k||^2 / ||x||^2, where r_k is the residual after k picks.
Curves are 0-indexed lists whose entry k-1 holds FVE(k).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable, Sequence

import numpy as np

from lexdecomp.pursuit import Decomposition

_WHITESPACE = {" ": "␣", "\n": "↵", "\t": "⇥", "\r": "␍"}
_LEADING_SPACE_MARKERS = (" ", "Ġ", "▁")  # plain space, GPT-2 BPE, SentencePiece


def pad_fve(fve: Sequence[float], k_max: int) -> np.ndarray:
    """Length-k_max curve. A decomposition that stopped early (residual ~ 0) keeps
    its last FVE for the remaining k, and an empty curve (zero target) is all 0."""
    fve = np.asarray(fve, dtype=np.float64)[:k_max]
    if len(fve) == 0:
        return np.zeros(k_max)
    return np.concatenate([fve, np.full(k_max - len(fve), fve[-1])])


def k_at_tau(fve: Sequence[float], tau: float) -> int | None:
    """Smallest k (1-based) with FVE(k) >= tau, or None if never reached."""
    hits = np.flatnonzero(np.asarray(fve) >= tau)
    return int(hits[0]) + 1 if len(hits) else None


def k_at_taus(fve: Sequence[float], taus: Iterable[float], k_max: int) -> dict[str, int | str]:
    """k@tau for each tau, with "> k_max" when FVE never reaches tau."""
    out: dict[str, int | str] = {}
    for tau in taus:
        k = k_at_tau(fve, tau)
        out[str(tau)] = k if k is not None else f"> {k_max}"
    return out


def null_band(curves: np.ndarray, percentiles: tuple[float, float] = (5, 95)) -> dict:
    """Median and the [lo, hi] percentile band of null FVE curves (N, k_max), per k."""
    curves = np.asarray(curves, dtype=np.float64)
    lo, hi = percentiles
    return {
        "median": np.median(curves, axis=0).tolist(),
        f"p{lo:g}": np.percentile(curves, lo, axis=0).tolist(),
        f"p{hi:g}": np.percentile(curves, hi, axis=0).tolist(),
    }


def null_percentile(value: float, null_values: Sequence[float]) -> float:
    """Percentile of value in the null sample: 100 * (#{null < v} + 0.5 #{null == v}) / N."""
    null = np.asarray(null_values)
    return float(100 * (np.mean(null < value) + 0.5 * np.mean(null == value)))


def null_percentiles_at(fve: Sequence[float], null_curves: np.ndarray, ks: Iterable[int]) -> dict:
    """Null percentile of FVE(k) for each k (1-based) against null_curves (N, k_max)."""
    null_curves = np.asarray(null_curves)
    return {str(k): null_percentile(fve[k - 1], null_curves[:, k - 1]) for k in ks}


def visible_whitespace(s: str) -> str:
    """Replace space, newline, tab and carriage return with visible symbols."""
    return "".join(_WHITESPACE.get(c, c) for c in s)


def top_tokens(dec: Decomposition, decode: Callable[[int], str], n: int = 10) -> list[dict]:
    """First n picked tokens with their weights, decoded with visible whitespace."""
    return [
        {"token_id": t, "token": visible_whitespace(decode(t)), "weight": w}
        for t, w in zip(dec.token_ids[:n], dec.weights[:n], strict=True)
    ]


def fold_token(s: str) -> str:
    """Fold case and one leading whitespace marker, so " Like", "Ġlike", "like" coincide."""
    if s and s[0] in _LEADING_SPACE_MARKERS:
        s = s[1:]
    return s.lower()


def jaccard(a: Iterable, b: Iterable) -> float:
    """|A ∩ B| / |A ∪ B|; two empty sets count as identical (1.0)."""
    a, b = set(a), set(b)
    return 1.0 if not (a | b) else len(a & b) / len(a | b)


def mean_pairwise_jaccard(sets: Sequence[Iterable], fold: bool = False) -> float:
    """Mean Jaccard over all pairs of token sets (e.g. top-10 across seeds).

    With fold=True the items must be token strings and are folded first (fold_token)."""
    prepared = [{fold_token(t) for t in s} if fold else set(s) for s in sets]
    return float(np.mean([jaccard(a, b) for a, b in itertools.combinations(prepared, 2)]))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """<a, b> / (||a|| ||b||)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def mean_pairwise_cosine(vectors: Sequence[np.ndarray]) -> float:
    """Mean cosine similarity over all pairs of vectors (e.g. trained vectors across seeds)."""
    return float(np.mean([cosine(a, b) for a, b in itertools.combinations(vectors, 2)]))
