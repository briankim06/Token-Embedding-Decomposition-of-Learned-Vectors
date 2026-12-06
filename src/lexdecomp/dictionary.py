"""Token dictionaries: the model's input embeddings, prepared for pursuit.

Steps, in PRD order (each is a config flag saved with the dictionary):

1. E (V x d): the input embeddings in the form the model consumes. The embedding
   module is called on every id, so internal scaling (Gemma's sqrt(d)) is included.
2. Drop byte-fallback pieces (<0x00>..<0xFF>), special, control, and unused tokens,
   embedding rows with no token, and any explicitly excluded token (the neologism
   placeholder). See docs/design.md for the rule list.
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
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from lexdecomp.runs import REPO_ROOT

CACHE_DIR = REPO_ROOT / "cache" / "dictionaries"
CACHE_VERSION = 3
_UNUSED = re.compile(r"^<unused\d+>$")
_BYTE_FALLBACK = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")  # SentencePiece byte pieces <0x00>..<0xFF>
DROP_REASONS = (
    "byte_fallback",
    "special",
    "added_special",
    "unused",
    "no_token",
    "excluded",
    "low_norm",
    "not_word_start",
)
_WORD_START = (" ", "Ġ", "▁")


@dataclass
class TokenDictionary:
    atoms: np.ndarray  # (n, d) float64, centered, unit-norm rows
    token_ids: np.ndarray  # (n,) vocabulary id of each row
    norms: np.ndarray  # (n,) row norms after centering, before normalization
    mean: np.ndarray  # (d,) mu that was subtracted (zeros if center is off)
    config: dict[str, Any]
    stats: dict[str, Any] = field(default_factory=dict)
    dropped: dict[int, str] = field(default_factory=dict)  # removed id -> reason
    tokens: np.ndarray | None = None  # raw token string per vocabulary id, if known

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
    exclude_ids=(),
) -> TokenDictionary:
    """Apply steps 2 to 6 to the embedding matrix E (V x d). All math in float64.

    drop_ids is a dict {id: reason} or a plain list of ids (reason "special").
    exclude_ids are removed with reason "excluded" before centering. Every removed
    id is recorded in ``dropped`` with the first reason that removed it.
    """
    E = np.asarray(E, dtype=np.float64)
    n_rows = len(E)
    if not isinstance(drop_ids, dict):
        drop_ids = {int(i): "special" for i in drop_ids}
    dropped = {int(i): r for i, r in drop_ids.items()}
    for i in exclude_ids:
        dropped.setdefault(int(i), "excluded")
    keep = np.ones(n_rows, dtype=bool)
    keep[np.fromiter(dropped, dtype=int, count=len(dropped))] = False
    ids = np.flatnonzero(keep)
    stats: dict[str, Any] = {"n_vocab_rows": n_rows, "n_dropped_special": int(n_rows - len(ids))}

    mean = E[ids].mean(axis=0) if cfg["center"] else np.zeros(E.shape[1])
    X = E[ids] - mean
    norms = np.linalg.norm(X, axis=1)

    cutoff = float(np.percentile(norms, cfg["drop_norm_percentile"]))
    ok = norms >= cutoff
    stats.update(norm_cutoff=cutoff, n_dropped_low_norm=int((~ok).sum()))
    dropped.update(dict.fromkeys(ids[~ok].tolist(), "low_norm"))
    ids, X, norms = ids[ok], X[ok], norms[ok]

    if cfg["word_start_only"]:
        if word_start is None:
            raise ValueError("word_start_only needs a word_start mask")
        ok = np.asarray(word_start, dtype=bool)[ids]
        stats["n_dropped_not_word_start"] = int((~ok).sum())
        dropped.update(dict.fromkeys(ids[~ok].tolist(), "not_word_start"))
        ids, X, norms = ids[ok], X[ok], norms[ok]

    stats["n_atoms"] = len(ids)
    stats["dropped_per_reason"] = dict(Counter(dropped.values()))
    return TokenDictionary(
        atoms=X / norms[:, None],
        token_ids=ids,
        norms=norms,
        mean=mean,
        config=dict(cfg),
        stats=stats,
        dropped=dict(sorted(dropped.items())),
    )


def dictionary_metrics(td: TokenDictionary) -> dict[str, Any]:
    """Summary saved as results/dictionaries/<model>/metrics.json."""
    st = td.stats
    return {
        "model_id": st.get("model_id"),
        "revision": st.get("revision"),
        "vocab_rows": st["n_vocab_rows"],
        "tokenizer_size": st.get("tokenizer_size"),
        "dimension": int(td.atoms.shape[1]),
        "tied_embeddings": st.get("tied_embeddings"),
        "dropped_per_reason": {r: st["dropped_per_reason"].get(r, 0) for r in DROP_REASONS},
        "norm_cutoff": st["norm_cutoff"],
        "n_atoms": int(len(td.token_ids)),
        "mean_norm": float(np.linalg.norm(td.mean)),
        "config": td.config,
    }


def dropped_token_rows(td: TokenDictionary, tokens: np.ndarray) -> list[dict[str, Any]]:
    """One row per removed id, sorted by id: token_id, raw token string, reason."""
    n_tok = len(tokens)
    return [
        {"token_id": i, "token": str(tokens[i]) if i < n_tok else None, "reason": r}
        for i, r in sorted(td.dropped.items())
    ]


def resolve_tokens(token_strings, tokens: np.ndarray) -> list[int]:
    """Ids of the given token strings; each must match exactly one vocabulary entry."""
    out = []
    for s in token_strings:
        hits = np.flatnonzero(tokens == s)
        if len(hits) != 1:
            raise ValueError(f"token {s!r} matches {len(hits)} ids, expected exactly 1")
        out.append(int(hits[0]))
    return out


# Model-side helpers -------------------------------------------------------------------


def special_token_ids(tokenizer, n_rows: int) -> dict[int, str]:
    """Ids to drop, mapped to a reason (each id once, first reason wins, in this order):
    byte_fallback (byte pieces <0x00>..<0xFF>), special (tokenizer.all_special_ids),
    added_special (added tokens flagged special), unused (tokens named <unusedN>),
    no_token (embedding rows past the tokenizer)."""
    n_tok = min(len(tokenizer), n_rows)
    toks = tokenizer.convert_ids_to_tokens(list(range(n_tok)))
    reasons: dict[int, str] = {
        i: "byte_fallback" for i, s in enumerate(toks) if s is not None and _BYTE_FALLBACK.match(s)
    }
    for i in tokenizer.all_special_ids:
        reasons.setdefault(int(i), "special")
    for i, tok in tokenizer.added_tokens_decoder.items():
        if tok.special:
            reasons.setdefault(int(i), "added_special")
    for i, s in enumerate(toks):
        if s is not None and _UNUSED.match(s):
            reasons.setdefault(i, "unused")
    for i in range(n_tok, n_rows):
        reasons.setdefault(i, "no_token")
    return {i: r for i, r in sorted(reasons.items()) if i < n_rows}


def tied_embeddings(model) -> bool:
    """True if the output (unembedding) matrix is the same tensor as the input embeddings."""
    out = model.get_output_embeddings()
    if out is None:
        return False
    return out.weight.data_ptr() == model.get_input_embeddings().weight.data_ptr()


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
    """Raw embedding matrix, drop reasons, word-start mask, token strings, tied flag,
    and tokenizer size, from the cache or the model."""
    path = Path(cache_dir) / f"{cache_key(model_id, revision)}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        return {
            "E": z["E"],
            "drop": dict(zip(z["drop_ids"].tolist(), z["drop_reasons"].tolist(), strict=True)),
            "word_start": z["word_start"],
            "tokens": z["tokens"],
            "tied": bool(z["tied"]),
            "tokenizer_size": int(z["tokenizer_size"]),
        }
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float32)
    E = input_embedding_matrix(model)
    drop = special_token_ids(tok, len(E))
    n_tok = min(len(tok), len(E))
    tokens = np.array([s or "" for s in tok.convert_ids_to_tokens(list(range(n_tok)))])
    out = {
        "E": E,
        "drop": drop,
        "word_start": word_start_mask(tok, len(E)),
        "tokens": tokens,
        "tied": tied_embeddings(model),
        "tokenizer_size": len(tok),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        E=E,
        drop_ids=np.array(list(drop), dtype=int),
        drop_reasons=np.array(list(drop.values())),
        word_start=out["word_start"],
        tokens=tokens,
        tied=out["tied"],
        tokenizer_size=out["tokenizer_size"],
    )
    return out


def load_dictionary(
    model_id: str,
    revision: str,
    cfg: dict[str, Any],
    exclude_tokens=(),
    cache_dir: Path = CACHE_DIR,
) -> TokenDictionary:
    """Build the dictionary for a Hub model at a pinned revision (steps 1 to 6).

    exclude_tokens are token strings (e.g. the neologism placeholder); each must map
    to exactly one id. Raw token strings are kept in ``td.tokens`` for reporting."""
    raw = load_embeddings(model_id, revision, cache_dir)
    exclude_ids = resolve_tokens(exclude_tokens, raw["tokens"])
    td = build_dictionary(
        raw["E"], raw["drop"], cfg, word_start=raw["word_start"], exclude_ids=exclude_ids
    )
    td.stats.update(
        model_id=model_id,
        revision=revision,
        tied_embeddings=raw["tied"],
        tokenizer_size=raw["tokenizer_size"],
        exclude_tokens=list(exclude_tokens),
    )
    td.tokens = raw["tokens"]
    return td
