"""Neologism data: LIMA questions, pair filter, teacher and training gates, time check.

Questions: the first user turn of each LIMA conversation. Training questions come from
``train.jsonl`` and held-out questions from ``test.jsonl``, each drawn with seed 0
without replacement. Chosen responses answer ``{question} {instruction}``; rejected
responses answer ``{question}`` alone. Both are greedy and capped in length.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from lexdecomp.verifiers import score


def read_lima_file(path: str | Path) -> list[str]:
    """First user turn of every conversation in a LIMA JSONL file."""
    with open(path) as f:
        return [json.loads(line)["conversations"][0] for line in f if line.strip()]


def lima_path(split: str, revision: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download("GAIR/lima", f"{split}.jsonl", repo_type="dataset", revision=revision)
    )


def sample_indices(n_items: int, n: int, seed: int) -> list[int]:
    """n distinct indices in [0, n_items), drawn with numpy default_rng(seed)."""
    if n > n_items:
        raise ValueError(f"cannot draw {n} of {n_items} items")
    return np.random.default_rng(seed).choice(n_items, size=n, replace=False).tolist()


def keep_pair(verifiers: list[str], chosen: str, rejected: str) -> bool:
    """Data filter: does the chosen response pass every verifier's rule?

    like_rate (review decision 2026-12-06): the chosen like-rate is strictly above the
    like-rate of its own rejected response.
    word_count (review decision 2026-12-06): the chosen word count is at most half the
    word count of its own rejected response.
    Rules for other verifiers are not decided.
    """
    for v in verifiers:
        if v == "like_rate":
            keep = score(v, chosen) > score(v, rejected)
        elif v == "word_count":
            keep = 2 * score(v, chosen) <= score(v, rejected)
        else:
            raise NotImplementedError(f"data-filter rule for {v!r} has not been decided")
        if not keep:
            return False
    return True


def teacher_gate(verifier: str, teacher, default) -> dict:
    """Does the instruction clearly move the verifier on held-out questions?

    word_count: teacher mean <= 1/2 default mean. one_sentence_share: teacher share
    >= 0.8. like_rate: teacher mean >= 3 x default mean and above it (so 0 vs 0 fails).
    """
    t, d = float(np.mean(teacher)), float(np.mean(default))
    if verifier == "word_count":
        passed, rule = t <= 0.5 * d, "teacher_mean <= 0.5 * default_mean"
    elif verifier == "one_sentence_share":
        passed, rule = t >= 0.8, "teacher_share >= 0.8"
    elif verifier == "like_rate":
        passed, rule = t >= 3 * d and t > d, "teacher_mean >= 3 * default_mean and > default"
    else:
        raise KeyError(verifier)
    return {"verifier": verifier, "teacher_mean": t, "default_mean": d, "rule": rule,
            "passed": bool(passed)}  # fmt: skip


def gap_closure(s_model: float, s_default: float, s_teacher: float) -> float | None:
    """(s_model - s_default) / (s_teacher - s_default); None if the gap is zero."""
    gap = s_teacher - s_default
    return None if gap == 0 else (s_model - s_default) / gap


def training_gate(s_model: float, s_default: float, s_teacher: float, min_closure=0.5) -> dict:
    c = gap_closure(s_model, s_default, s_teacher)
    return {"closure": c, "min_closure": min_closure,
            "passed": bool(c is not None and c >= min_closure)}  # fmt: skip


def project_time(
    sec_per_generation: float,
    sec_per_step: float,
    sec_per_pair_forward: float,
    n_train: int,
    n_heldout: int,
    n_lr: int,
    epochs: int,
    batch_size: int,
    limit_hours: float,
    sec_per_teacher_generation: float | None = None,
) -> dict:
    """Projected MVP M3 compute (review decision 2026-12-06: MVP M3 only).

    An upper bound under design.md Amendment 1: ``n_lr`` counts the base grid plus every
    extension rate, and ``epochs`` is the maximum, so early stopping can only lower it.
    Generations: default + teacher for every question, plus neologism on held-out.
    Teacher generations use ``sec_per_teacher_generation`` when it is given (design.md
    Amendment 2: a separate, slower teacher model); the rest use ``sec_per_generation``.
    Steps: every learning rate, every epoch. Pair forwards (no gradient): reference
    log-probs for every pair, plus the held-out loss after every epoch of every rate.
    """
    n_teacher = n_train + n_heldout
    n_gen = 2 * (n_train + n_heldout) + n_heldout
    n_steps = n_lr * epochs * math.ceil(n_train / batch_size)
    n_fwd = n_train + n_heldout + n_lr * epochs * n_heldout
    sec_teacher = (
        sec_per_generation if sec_per_teacher_generation is None else sec_per_teacher_generation
    )
    total = (
        n_teacher * sec_teacher
        + (n_gen - n_teacher) * sec_per_generation
        + n_steps * sec_per_step
        + n_fwd * sec_per_pair_forward
    )
    over = bool(total > limit_hours * 3600)
    return {"n_generations": n_gen, "n_teacher_generations": n_teacher, "n_steps": n_steps,
            "n_pair_forwards": n_fwd, "projected_seconds": total,
            "projected_hours": total / 3600, "limit_hours": limit_hours,
            "over_limit": over, "halve_training_set": over}  # fmt: skip
