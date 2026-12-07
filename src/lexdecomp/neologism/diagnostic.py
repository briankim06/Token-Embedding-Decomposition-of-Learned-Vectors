"""Exploratory diagnostic on a trained neologism vector (``diagnose``).

It asks why a low held-out loss can leave generation almost unchanged (M3 report). It
retrains nothing and changes no gate result. Three parts (design.md 8, decision 24):

a. Margin split. For each held-out pair, with h = log p_trained - log p_init summed over
   the response tokens, the loss margin changes by h_c - h_r. The chosen part is h_c
   and the rejected part is -h_r.
b. "like" probability. At every position where the teacher's response has the word
   "like", the model's probability of the teacher's token, given the neologism prompt
   and the teacher's own preceding tokens, with the init vector and the trained vector.
c. Sampling. The like-rate of one response per held-out question sampled at
   temperature 1, with the trained vector and with the default prompt.

Everything is written to ``results/exploratory-diagnostic/<run>/`` and labelled
exploratory.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from lexdecomp import models
from lexdecomp.neologism import pipeline, train
from lexdecomp.runs import base_meta, load_config, now_iso, seed_everything, write_run_files
from lexdecomp.verifiers import like_count, score

LABEL = "exploratory; decided after the gate results; changes no gate result"
_LIKE = re.compile(r"\blike\b", re.IGNORECASE)  # the verifier's rule
_SPACE = "▁"  # SentencePiece word-start marker


# --- a. margin split ---------------------------------------------------------------------


def margin_split(ref: dict, cur: dict, n_chosen, n_rejected, beta: float) -> dict:
    """Split the change in the loss margin into its chosen and rejected parts.

    ``ref`` and ``cur`` hold summed response log-probs {"chosen", "rejected"} at the init
    vector and at the trained vector. h_c = cur.chosen - ref.chosen, h_r likewise; the
    margin changes by h_c - h_r = (chosen part h_c) + (rejected part -h_r).
    """
    h_c = np.asarray(cur["chosen"], float) - np.asarray(ref["chosen"], float)
    h_r = np.asarray(cur["rejected"], float) - np.asarray(ref["rejected"], float)
    margin = h_c - h_r
    n_c, n_r = np.asarray(n_chosen, float), np.asarray(n_rejected, float)
    loss = np.logaddexp(0, -beta * margin) + np.logaddexp(0, -beta * h_c)  # APO-up
    total = float(margin.mean())
    return {
        "n_pairs": int(len(h_c)),
        "mean_margin_change": total,
        "mean_chosen_part": float(h_c.mean()),
        "mean_rejected_part": float((-h_r).mean()),
        "share_from_chosen": float(h_c.mean() / total) if total else None,
        "share_from_rejected": float((-h_r).mean() / total) if total else None,
        "median_margin_change": float(np.median(margin)),
        "median_chosen_part": float(np.median(h_c)),
        "median_rejected_part": float(np.median(-h_r)),
        "pairs_with_chosen_logp_up": int((h_c > 0).sum()),
        "pairs_with_rejected_logp_down": int((h_r < 0).sum()),
        "mean_chosen_tokens": float(n_c.mean()),
        "mean_rejected_tokens": float(n_r.mean()),
        "mean_chosen_part_per_token": float((h_c / n_c).mean()),
        "mean_rejected_part_per_token": float((-h_r / n_r).mean()),
        "beta": beta,
        "heldout_loss_recomputed": float(loss.mean()),
    }


# --- b. "like" positions -----------------------------------------------------------------


def like_positions(tokens: list[str], special: set[str] = frozenset()) -> list[int]:
    """Index of the token where each whole-word, case-insensitive "like" starts.

    ``tokens`` are the response's token strings, with the SentencePiece marker for a
    leading space. Special tokens contribute no text. The word match is the verifier's
    rule, applied to the text the tokens spell.
    """
    text, starts = "", []
    for t in tokens:
        starts.append(len(text))
        if t not in special:
            text += t.replace(_SPACE, " ")
    ends = starts[1:] + [len(text)]
    out = []
    for m in _LIKE.finditer(text):
        # the token whose span contains the first character of the match
        out.append(
            next(i for i, (s, e) in enumerate(zip(starts, ends, strict=True)) if s <= m.start() < e)
        )
    return out


def like_token_ids(tok) -> list[int]:
    """Vocabulary ids of every single token that spells "like" (any case, with or
    without the leading-space marker)."""
    vocab = tok.get_vocab()
    return sorted(i for s, i in vocab.items() if s.replace(_SPACE, "").lower() == "like")


def _mean(values) -> float | None:
    values = list(values)
    return float(np.mean(values)) if values else None


def like_probabilities(per_row: dict[str, list[dict]], positions: list[list[int]]) -> dict:
    """Mean probability at the teacher's "like" positions, per vector.

    ``per_row[name][i]`` is the token-level output of ``train.response_token_stats`` for
    response i under the vector called ``name``; ``positions[i]`` are its "like" positions.
    """
    out: dict[str, Any] = {
        "n_positions": int(sum(len(p) for p in positions)),
        "n_responses_with_like": int(sum(bool(p) for p in positions)),
    }
    for name, rows in per_row.items():
        p_tok = [np.exp(r["logp"][pos]) for r, pos in zip(rows, positions, strict=True)]
        p_any = [r["group_p"][pos] for r, pos in zip(rows, positions, strict=True)]
        top1 = [r["top1"][pos] for r, pos in zip(rows, positions, strict=True)]
        other = [np.delete(np.exp(r["logp"]), pos) for r, pos in zip(rows, positions, strict=True)]
        pooled = np.concatenate(p_tok) if p_tok else np.array([])
        out[name] = {
            "mean_p_teacher_token": _mean(pooled),
            "median_p_teacher_token": float(np.median(pooled)) if len(pooled) else None,
            "mean_of_response_means": _mean(p.mean() for p in p_tok if len(p)),
            "mean_p_any_like_token": _mean(np.concatenate(p_any)) if p_any else None,
            "share_teacher_token_is_top1": _mean(np.concatenate(top1)) if top1 else None,
            "mean_p_teacher_token_other_positions": _mean(np.concatenate(other)) if other else None,
        }
    return out


# --- c. sampling -------------------------------------------------------------------------


def _bootstrap_diff(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 0) -> list[float]:
    """95% interval of mean(a) - mean(b), resampling questions (paired)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n, len(a)))
    return np.percentile((a[idx] - b[idx]).mean(axis=1), [2.5, 97.5]).tolist()


def _rate_summary(rates: np.ndarray) -> dict:
    return {
        "mean_like_rate": float(rates.mean()),
        "median_like_rate": float(np.median(rates)),
        "responses_without_like": int((rates == 0).sum()),
        "n_responses": int(len(rates)),
    }


# --- runner ------------------------------------------------------------------------------


def run_diagnostic(run_dir: Path, root: Path | None = None) -> Path:
    """Run parts a, b and c for the neologism run in ``run_dir``.

    Inputs are read from the results root that holds the run (its gen-data directory);
    outputs go to ``root`` (default: the same root).
    """
    start = now_iso()
    run_dir = Path(run_dir)
    in_root = run_dir.parent.parent
    root = Path(root) if root else in_root
    cfg = load_config(run_dir / "config.yaml")
    run_metrics = json.loads((run_dir / "metrics.json").read_text())
    concept, seed = run_metrics["concept"], run_metrics["seed"]
    c, template = pipeline._concept(cfg, concept)
    if c["verifiers"] != ["like_rate"]:
        raise NotImplementedError("the diagnostic is written for the like_rate verifier")
    gen_dir = in_root / "gen-data" / pipeline._slug(cfg, concept)
    rows = pipeline._read_jsonl(gen_dir / "heldout.jsonl")

    model, tok, dev = pipeline._load(cfg)
    pid = models.placeholder_id(tok, cfg["placeholder_token"])
    prompts = pipeline._neologism_prompts(tok, template, cfg, [r["question"] for r in rows])
    x_init = np.load(run_dir / "init_vector.npy")
    x_trained = np.load(run_dir / "final_vector.npy")
    vectors = {
        "init": train._as_vector(model, x_init),
        "trained": train._as_vector(model, x_trained),
    }
    eb, beta, cap = cfg["eval_batch_size"], cfg["loss"]["beta"], cfg["max_response_tokens"]

    # a. margin split on the held-out pairs that pass the data filter
    kept = [i for i, r in enumerate(rows) if r["kept"]]
    pairs = [
        {"prompt": prompts[i], "chosen": rows[i]["teacher_ids"], "rejected": rows[i]["default_ids"]}
        for i in kept
    ]
    logp = {n: train.reference_logprobs(model, pairs, v, pid, eb) for n, v in vectors.items()}
    part_a = margin_split(
        logp["init"],
        logp["trained"],
        [len(p["chosen"]) for p in pairs],
        [len(p["rejected"]) for p in pairs],
        beta,
    )
    part_a["heldout_loss_in_run_metrics"] = run_metrics.get("chosen_heldout_loss")

    # b. probability of "like" where the teacher wrote it, on all held-out teacher responses
    special = set(tok.all_special_tokens)
    positions = [like_positions(tok.convert_ids_to_tokens(r["teacher_ids"]), special) for r in rows]
    group = like_token_ids(tok)
    per_row: dict[str, list[dict]] = {n: [] for n in vectors}
    for name, vec in vectors.items():
        for s in range(0, len(rows), eb):
            batch = range(s, min(s + eb, len(rows)))
            per_row[name] += train.response_token_stats(
                model,
                [prompts[i] for i in batch],
                [rows[i]["teacher_ids"] for i in batch],
                vec,
                pid,
                group,
            )
            train._release_cache(model)
    part_b = like_probabilities(per_row, positions)
    part_b["like_token_strings"] = tok.convert_ids_to_tokens(group)
    part_b["teacher_tokens_at_positions"] = _token_counts(tok, rows, positions)
    part_b["verifier_like_count"] = int(sum(like_count(r["teacher_response"]) for r in rows))

    # c. responses sampled at temperature 1
    default_prompts = [models.chat_ids(tok, r["question"]) for r in rows]
    sampled = {}
    for name, kw in (
        ("trained_vector", {"vector": x_trained, "placeholder_id": pid}),
        ("default_prompt", {}),
    ):
        seed_everything(seed)
        ids = models.generate(
            model,
            prompts if name == "trained_vector" else default_prompts,
            cap,
            cfg["gen_batch_size"],
            temperature=1.0,
            **kw,
        )
        sampled[name] = [tok.decode(i, skip_special_tokens=True) for i in ids]
    rates = {n: np.array([score("like_rate", t) for t in texts]) for n, texts in sampled.items()}
    greedy = run_metrics["training_gate"]["like_rate"]
    part_c = {
        "temperature": 1.0,
        "truncation": "none (top_k off, top_p 1.0)",
        "samples_per_question": 1,
        "seed": seed,
        "trained_vector": _rate_summary(rates["trained_vector"]),
        "default_prompt": _rate_summary(rates["default_prompt"]),
        "difference_trained_minus_default": float(
            rates["trained_vector"].mean() - rates["default_prompt"].mean()
        ),
        "difference_95_interval": _bootstrap_diff(rates["trained_vector"], rates["default_prompt"]),
        "greedy_for_reference": {k: greedy[k] for k in ("default", "teacher", "neologism")},
    }

    metrics = {
        "label": LABEL,
        "exploratory": True,
        "run": run_dir.name,
        "concept": concept,
        "seed": seed,
        "device": dev,
        "training_gate_passed": run_metrics["training_gate_passed"],
        "n_heldout_questions": len(rows),
        "a_margin_split": part_a,
        "b_like_probability": part_b,
        "c_sampling": part_c,
    }
    out_dir = root / "exploratory-diagnostic" / run_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = base_meta(seed, cfg["model_id"], cfg["revision"])
    meta.update(start_time=start, end_time=now_iso())
    write_run_files(out_dir, {**cfg, "run": str(run_dir)}, meta, metrics)
    pipeline._jsonl(
        out_dir / "sampled.jsonl",
        [
            {
                "lima_index": r["lima_index"],
                "question": r["question"],
                **{f"{n}_response": sampled[n][i] for n in sampled},
                **{f"{n}_like_rate": float(rates[n][i]) for n in sampled},
            }
            for i, r in enumerate(rows)
        ],
    )
    np.save(out_dir / "margin_h_chosen.npy", logp["trained"]["chosen"] - logp["init"]["chosen"])
    np.save(
        out_dir / "margin_h_rejected.npy", logp["trained"]["rejected"] - logp["init"]["rejected"]
    )
    return out_dir


def _token_counts(tok, rows: list[dict], positions: list[list[int]]) -> dict[str, int]:
    """How often each token string is the teacher's token at a "like" position."""
    counts: dict[str, int] = {}
    for r, pos in zip(rows, positions, strict=True):
        for t in tok.convert_ids_to_tokens([r["teacher_ids"][j] for j in pos]):
            counts[t] = counts.get(t, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))
