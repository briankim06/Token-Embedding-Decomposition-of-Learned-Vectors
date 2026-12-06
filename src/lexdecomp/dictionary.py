"""Token dictionaries: the model's input embeddings, prepared for pursuit.

Steps, in PRD order (each is a config flag saved with the dictionary):

1. E (V x d): the input embeddings in the form the model consumes. The embedding
   module is called on every id, so internal scaling (Gemma's sqrt(d)) is included.
2. Drop special, control, and unused tokens, and embedding rows with no token.
3. If ``center``: subtract mu, the mean of the remaining rows.
4. Drop rows whose norm after centering is below the ``drop_norm_percentile``-th
   percentile.
5. Normalize each row to unit norm for selection, keeping the original norms.
6. If ``word_start_only``: keep only tokens that begin with a whitespace marker.

The raw embedding matrix is cached on disk, keyed by a hash of model ID and
revision. Steps 2 to 6 are cheap and rerun from the cache for every config.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from lexdecomp.runs import REPO_ROOT

CACHE_DIR = REPO_ROOT / "cache" / "dictionaries"
CACHE_VERSION = 1
_UNUSED = re.compile(r"^<unused\d+>$")
_WORD_START = (" ", "Ġ", "▁")


@dataclass
class TokenDictionary:
    atoms: np.ndarray  # (n, d) float64, centered, unit-norm rows
    token_ids: np.ndarray  # (n,) vocabulary id of each row
    norms: np.ndarray  # (n,) row norms after centering, before normalization
    mean: np.ndarray  # (d,) mu that was subtracted (zeros if center is off)
    config: dict[str, Any]
    stats: dict[str, Any] = field(default_factory=dict)

    def raw_weights(self, token_ids, weights) -> np.ndarray:
        """Weights on the unnormalized (centered) rows: w_raw_i = w_i / ||e_i - mu||."""
        row = {int(t): r for r, t in enumerate(self.token_ids)}
        return np.array(
            [w / self.norms[row[int(t)]] for t, w in zip(token_ids, weights, strict=True)]
        )


def build_dictionary(
    E: np.ndarray,
    drop_ids,
    cfg: dict[str, Any],
    word_start: np.ndarray | None = None,
) -> TokenDictionary:
    """Apply steps 2 to 6 to the embedding matrix E (V x d). All math in float64."""
    E = np.asarray(E, dtype=np.float64)
    n_rows = len(E)
    keep = np.ones(n_rows, dtype=bool)
    keep[np.asarray(list(drop_ids), dtype=int)] = False
    ids = np.flatnonzero(keep)
    stats: dict[str, Any] = {"n_vocab_rows": n_rows, "n_dropped_special": int(n_rows - len(ids))}

    mean = E[ids].mean(axis=0) if cfg["center"] else np.zeros(E.shape[1])
    X = E[ids] - mean
    norms = np.linalg.norm(X, axis=1)

    cutoff = float(np.percentile(norms, cfg["drop_norm_percentile"]))
    ok = norms >= cutoff
    stats.update(norm_cutoff=cutoff, n_dropped_low_norm=int((~ok).sum()))
    ids, X, norms = ids[ok], X[ok], norms[ok]

    if cfg["word_start_only"]:
        if word_start is None:
            raise ValueError("word_start_only needs a word_start mask")
        ok = np.asarray(word_start, dtype=bool)[ids]
        stats["n_dropped_not_word_start"] = int((~ok).sum())
        ids, X, norms = ids[ok], X[ok], norms[ok]

    stats["n_atoms"] = len(ids)
    return TokenDictionary(
        atoms=X / norms[:, None],
        token_ids=ids,
        norms=norms,
        mean=mean,
        config=dict(cfg),
        stats=stats,
    )


# Model-side helpers -------------------------------------------------------------------


def special_token_ids(tokenizer, n_rows: int) -> tuple[np.ndarray, dict[str, int]]:
    """Ids to drop, with a count per reason (each id counted once, first reason wins):
    special (tokenizer.all_special_ids), added_special (added tokens flagged special),
    unused (tokens named <unusedN>), no_token (embedding rows past the tokenizer)."""
    n_tok = min(len(tokenizer), n_rows)
    reasons: dict[int, str] = {}
    for i in tokenizer.all_special_ids:
        reasons.setdefault(int(i), "special")
    for i, tok in tokenizer.added_tokens_decoder.items():
        if tok.special:
            reasons.setdefault(int(i), "added_special")
    for i, s in enumerate(tokenizer.convert_ids_to_tokens(list(range(n_tok)))):
        if s is not None and _UNUSED.match(s):
            reasons.setdefault(i, "unused")
    for i in range(n_tok, n_rows):
        reasons.setdefault(i, "no_token")
    reasons = {i: r for i, r in reasons.items() if i < n_rows}
    counts = {k: 0 for k in ("special", "added_special", "unused", "no_token")}
    for r in reasons.values():
        counts[r] += 1
    return np.array(sorted(reasons), dtype=int), counts


def word_start_mask(tokenizer, n_rows: int) -> np.ndarray:
    """True for tokens whose string starts with a space, Ġ (GPT-2), or ▁ (SentencePiece)."""
    n_tok = min(len(tokenizer), n_rows)
    toks = tokenizer.convert_ids_to_tokens(list(range(n_tok)))
    mask = np.zeros(n_rows, dtype=bool)
    mask[:n_tok] = [bool(s) and s[0] in _WORD_START for s in toks]
    return mask


def input_embedding_matrix(model, chunk_size: int = 8192) -> np.ndarray:
    """E[i] = model.get_input_embeddings()(i) for every row i, as float32 NumPy."""
    import torch

    emb = model.get_input_embeddings()
    n = emb.weight.shape[0]
    with torch.no_grad():
        parts = [
            emb(torch.arange(s, min(s + chunk_size, n), device=emb.weight.device))
            .float()
            .cpu()
            .numpy()
            for s in range(0, n, chunk_size)
        ]
    return np.concatenate(parts)


def cache_key(model_id: str, revision: str) -> str:
    """Hash of model ID, revision, and cache format version."""
    blob = json.dumps([model_id, revision, CACHE_VERSION]).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def load_embeddings(model_id: str, revision: str, cache_dir: Path = CACHE_DIR) -> dict:
    """Raw embedding matrix, drop ids, and word-start mask, from the cache or the model."""
    path = Path(cache_dir) / f"{cache_key(model_id, revision)}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        return {
            "E": z["E"],
            "drop_ids": z["drop_ids"],
            "word_start": z["word_start"],
            "drop_counts": json.loads(str(z["drop_counts"])),
        }
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float32)
    E = input_embedding_matrix(model)
    drop_ids, counts = special_token_ids(tok, len(E))
    out = {"E": E, "drop_ids": drop_ids, "word_start": word_start_mask(tok, len(E))}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out, drop_counts=json.dumps(counts))
    return {**out, "drop_counts": counts}


def load_dictionary(
    model_id: str, revision: str, cfg: dict[str, Any], cache_dir: Path = CACHE_DIR
) -> TokenDictionary:
    """Build the dictionary for a Hub model at a pinned revision (steps 1 to 6)."""
    raw = load_embeddings(model_id, revision, cache_dir)
    td = build_dictionary(raw["E"], raw["drop_ids"], cfg, word_start=raw["word_start"])
    td.stats["drop_counts"] = raw["drop_counts"]
    td.stats.update(model_id=model_id, revision=revision)
    return td
