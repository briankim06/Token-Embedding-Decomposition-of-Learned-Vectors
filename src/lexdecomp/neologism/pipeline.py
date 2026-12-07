"""CLI runners for M3: ``timecheck``, ``gen-data`` and ``train``.

Run directories (``-smoke`` appended for smoke runs):

- ``results/timecheck/<concept>-<model>/``: time for 20 generations, 20 training steps,
  and reference forwards; projected MVP M3 hours; whether to halve the training set.
- ``results/gen-data/<concept>-<model>/``: default and teacher responses with verifier
  scores (``train.jsonl``, ``heldout.jsonl``), the data filter, and the teacher gate.
- ``results/neologism/<concept>-<model>-seed<s>/``: one vector per learning rate (the
  lowest held-out-loss epoch's), the held-out loss after every epoch, the chosen vector
  (``final_vector.npy``), its held-out generations, and the training gate. The grid is
  extended and training stops early as in design.md Amendment 1.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lexdecomp import models
from lexdecomp.neologism import data, train
from lexdecomp.runs import (
    REPO_ROOT,
    RESULTS_DIR,
    base_meta,
    default_device,
    load_config,
    now_iso,
    seed_everything,
    write_run_files,
)
from lexdecomp.verifiers import score

GEN_CACHE = REPO_ROOT / "cache" / "generations"


# --- setup -------------------------------------------------------------------------------


def _slug(cfg: dict, concept: str, seed: int | None = None) -> str:
    s = f"{concept}-{cfg['model_id'].split('/')[-1]}"
    if seed is not None:
        s += f"-seed{seed}"
    return s + ("-smoke" if cfg.get("is_smoke") else "")


def _concept(cfg: dict, concept: str) -> tuple[dict, str]:
    cc = load_config(REPO_ROOT / cfg["concepts_file"])
    if concept not in cc["concepts"]:
        raise ValueError(f"unknown concept {concept!r}")
    return cc["concepts"][concept], cc["prompt_template"]


def _load(cfg: dict):
    dev = default_device() if cfg.get("device", "auto") == "auto" else cfg["device"]
    model, tok = models.load_model(cfg["model_id"], cfg["revision"], dev, cfg["dtype"])
    return model, tok, dev


def _questions(cfg: dict) -> dict[str, list[tuple[int, str]]]:
    """{"train": [(index, question)], "heldout": [...]}, drawn with the data seed."""
    out = {}
    for split, file, n in (
        ("train", "train", cfg["n_train_questions"]),
        ("heldout", "test", cfg["n_heldout_questions"]),
    ):
        qs = data.read_lima_file(data.lima_path(file, cfg["lima_revision"]))
        out[split] = [(i, qs[i]) for i in data.sample_indices(len(qs), n, cfg["data_seed"])]
    return out


def _write(run_dir: Path, cfg: dict, metrics: dict, seed, start: str) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = base_meta(seed, cfg["model_id"], cfg["revision"])
    meta.update(start_time=start, end_time=now_iso())
    write_run_files(run_dir, cfg, meta, metrics)


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _generate_cached(model, cfg: dict, key: dict, prompts: list[list[int]]) -> list[list[int]]:
    """Greedy generations, cached on disk keyed by model revision, prompts and length cap."""
    key = {
        **key,
        "model_id": cfg["model_id"],
        "revision": cfg["revision"],
        "max_new_tokens": cfg["max_response_tokens"],
        "prompts": prompts,
    }
    h = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:20]
    path = GEN_CACHE / f"{h}.json"
    if path.exists():
        return json.loads(path.read_text())
    out = models.generate(model, prompts, cfg["max_response_tokens"], cfg["gen_batch_size"])
    GEN_CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def _neologism_prompts(tok, template: str, cfg: dict, questions: list[str]) -> list[list[int]]:
    pid = models.placeholder_id(tok, cfg["placeholder_token"])
    out = []
    for q in questions:
        ids = models.chat_ids(tok, models.directive_text(template, q, cfg["placeholder_token"]))
        if ids.count(pid) != 1:  # T8, checked on every prompt used
            raise ValueError("placeholder must appear exactly once per prompt")
        out.append(ids)
    return out


def _x_init(model, tok, init_token: str) -> torch.Tensor:
    ids = tok.encode(init_token, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"init token {init_token!r} is not one token: {ids}")
    with torch.no_grad():
        dev = next(model.parameters()).device
        return model.get_input_embeddings()(torch.tensor(ids, device=dev))[0].detach().cpu()


# --- timecheck ---------------------------------------------------------------------------


def run_timecheck(cfg: dict, concept: str, root: Path) -> Path:
    start = now_iso()
    seed_everything(cfg["data_seed"])
    c, template = _concept(cfg, concept)
    model, tok, dev = _load(cfg)
    n = cfg["timecheck"]["n"]
    qs = [q for _, q in _questions(cfg)["train"][:n]]
    teacher_prompts = [models.chat_ids(tok, models.teacher_text(q, c["instruction"])) for q in qs]
    default_prompts = [models.chat_ids(tok, q) for q in qs]
    cap, gb = cfg["max_response_tokens"], cfg["gen_batch_size"]
    t0 = time.perf_counter()
    chosen = models.generate(model, teacher_prompts, cap, gb)
    rejected = models.generate(model, default_prompts, cap, gb)
    sec_gen = (time.perf_counter() - t0) / (2 * n)
    pairs = [
        {"prompt": p, "chosen": a, "rejected": b}
        for p, a, b in zip(
            _neologism_prompts(tok, template, cfg, qs), chosen, rejected, strict=True
        )
    ]
    pid = models.placeholder_id(tok, cfg["placeholder_token"])
    x0 = _x_init(model, tok, c["init_token"])
    t0 = time.perf_counter()
    ref = train.reference_logprobs(model, pairs, x0, pid, cfg["eval_batch_size"])
    sec_fwd = (time.perf_counter() - t0) / n
    out = train.train_vector(
        model,
        pairs,
        ref,
        x0,
        pid,
        lr=cfg["lr_grid"][0],
        beta=cfg["loss"]["beta"],
        batch_size=cfg["batch_size"],
        epochs=10**6,
        seed=cfg["data_seed"],
        max_steps=cfg["timecheck"]["n_steps"],
        micro_batch=cfg["micro_batch"],
    )
    sec_step = float(np.mean(out["step_time"]))
    proj = data.project_time(
        sec_gen,
        sec_step,
        sec_fwd,
        cfg["n_train_questions"],
        cfg["n_heldout_questions"],
        len(cfg["lr_grid"]) + len(cfg.get("lr_grid_extension", [])),
        cfg["max_epochs"],
        cfg["batch_size"],
        cfg["timecheck"]["limit_hours"],
    )
    metrics = {
        "device": dev,
        "n_generations_timed": 2 * n,
        "n_steps_timed": len(out["step_time"]),
        "sec_per_generation": sec_gen,
        "sec_per_step": sec_step,
        "sec_per_pair_forward": sec_fwd,
        "projection": proj,
    }
    run_dir = root / "timecheck" / _slug(cfg, concept)
    _write(run_dir, cfg, metrics, cfg["data_seed"], start)
    print(
        f"projected MVP M3 hours {proj['projected_hours']:.2f}; "
        f"halve training set: {proj['halve_training_set']}"
    )
    return run_dir


# --- gen-data ----------------------------------------------------------------------------


def _apply_timecheck(cfg: dict, concept: str, root: Path) -> dict:
    """Halve n_train_questions if the time check says so (non-smoke runs need one)."""
    if cfg.get("is_smoke"):
        return {**cfg, "training_set_halved": False}
    path = root / "timecheck" / _slug(cfg, concept) / "metrics.json"
    if not path.exists():
        raise FileNotFoundError(f"run `lexdecomp timecheck` first: {path} is missing")
    halve = json.loads(path.read_text())["projection"]["halve_training_set"]
    n = cfg["n_train_questions"] // 2 if halve else cfg["n_train_questions"]
    return {**cfg, "n_train_questions": n, "training_set_halved": halve}


def run_gen_data(cfg: dict, concept: str, root: Path) -> Path:
    start = now_iso()
    cfg = _apply_timecheck(cfg, concept, root)
    seed_everything(cfg["data_seed"])
    c, _ = _concept(cfg, concept)
    model, tok, dev = _load(cfg)
    run_dir = root / "gen-data" / _slug(cfg, concept)
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, Any] = {
        "device": dev,
        "question_source": "GAIR/lima",
        "lima_revision": cfg["lima_revision"],
        "training_set_halved": cfg["training_set_halved"],
    }
    for split, items in _questions(cfg).items():
        qs = [q for _, q in items]
        default = _generate_cached(
            model, cfg, {"kind": "default"}, [models.chat_ids(tok, q) for q in qs]
        )
        teacher = models.generate(
            model,
            [models.chat_ids(tok, models.teacher_text(q, c["instruction"])) for q in qs],
            cfg["max_response_tokens"],
            cfg["gen_batch_size"],
        )
        rows = []
        for (i, q), d_ids, t_ids in zip(items, default, teacher, strict=True):
            d_txt = tok.decode(d_ids, skip_special_tokens=True)
            t_txt = tok.decode(t_ids, skip_special_tokens=True)
            rows.append(
                {
                    "lima_index": i,
                    "question": q,
                    "default_ids": d_ids,
                    "teacher_ids": t_ids,
                    "default_response": d_txt,
                    "teacher_response": t_txt,
                    "default_scores": {v: score(v, d_txt) for v in c["verifiers"]},
                    "teacher_scores": {v: score(v, t_txt) for v in c["verifiers"]},
                    "kept": data.keep_pair(c["verifiers"], t_txt, d_txt),
                }
            )
        _jsonl(run_dir / f"{split}.jsonl", rows)
        metrics[split] = {
            "n_questions": len(rows),
            "n_kept": sum(r["kept"] for r in rows),
            "share_kept": sum(r["kept"] for r in rows) / len(rows),
            "teacher_hit_cap": sum(
                len(r["teacher_ids"]) >= cfg["max_response_tokens"] for r in rows
            ),
            "default_hit_cap": sum(
                len(r["default_ids"]) >= cfg["max_response_tokens"] for r in rows
            ),
        }
        if split == "heldout":
            metrics["teacher_gate"] = {
                v: data.teacher_gate(
                    v,
                    [r["teacher_scores"][v] for r in rows],
                    [r["default_scores"][v] for r in rows],
                )
                for v in c["verifiers"]
            }
    metrics["teacher_gate_passed"] = all(g["passed"] for g in metrics["teacher_gate"].values())
    _write(run_dir, cfg, metrics, cfg["data_seed"], start)
    print(
        f"teacher gate passed: {metrics['teacher_gate_passed']}; "
        f"kept train pairs {metrics['train']['n_kept']}/{metrics['train']['n_questions']}"
    )
    return run_dir


# --- train -------------------------------------------------------------------------------


def _pairs(rows: list[dict], prompts: list[list[int]]) -> list[dict]:
    return [
        {"prompt": p, "chosen": r["teacher_ids"], "rejected": r["default_ids"]}
        for r, p in zip(rows, prompts, strict=True)
        if r["kept"]
    ]


def _seed0_lr(cfg: dict, concept: str, root: Path) -> float:
    path = root / "neologism" / _slug(cfg, concept, 0) / "metrics.json"
    if not path.exists():
        raise FileNotFoundError(f"seed 0 picks the learning rate; {path} is missing")
    return json.loads(path.read_text())["chosen_lr"]


def run_train(cfg: dict, concept: str, seed: int, root: Path) -> tuple[Path, int]:
    start = now_iso()
    gen_dir = root / "gen-data" / _slug(cfg, concept)
    gen = json.loads((gen_dir / "metrics.json").read_text())
    if not gen["teacher_gate_passed"]:
        print(f"{concept} failed the teacher gate ({gen_dir}); not training.")
        return gen_dir, 2
    c, template = _concept(cfg, concept)
    model, tok, dev = _load(cfg)
    pid = models.placeholder_id(tok, cfg["placeholder_token"])
    rows = {s: _read_jsonl(gen_dir / f"{s}.jsonl") for s in ("train", "heldout")}
    prompts = {
        s: _neologism_prompts(tok, template, cfg, [r["question"] for r in rows[s]]) for s in rows
    }
    pairs = {s: _pairs(rows[s], prompts[s]) for s in rows}
    if not pairs["train"] or not pairs["heldout"]:
        print(f"no kept pairs (train {len(pairs['train'])}, held-out {len(pairs['heldout'])})")
        return gen_dir, 2
    x0 = _x_init(model, tok, c["init_token"])
    eb, beta = cfg["eval_batch_size"], cfg["loss"]["beta"]
    ref = {s: train.reference_logprobs(model, pairs[s], x0, pid, eb) for s in pairs}
    run_dir = root / "neologism" / _slug(cfg, concept, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    np.save(run_dir / "init_vector.npy", x0.numpy())

    def heldout_loss(vector) -> float:
        return train.eval_loss(model, pairs["heldout"], ref["heldout"], vector, pid, beta, eb)

    def run_lr(lr: float) -> dict:
        """Train one rate with early stopping; keep the lowest held-out-loss epoch's vector."""
        seed_everything(seed)
        out = train.train_vector(
            model,
            pairs["train"],
            ref["train"],
            x0,
            pid,
            lr=lr,
            beta=beta,
            batch_size=cfg["batch_size"],
            epochs=cfg["max_epochs"],
            seed=seed,
            micro_batch=cfg["micro_batch"],
            log_every=10,
            epoch_eval=heldout_loss,
            patience=cfg["early_stop_patience_epochs"],
        )
        best = out["best_epoch"]
        held = out["epoch_eval"][best - 1] if best else None
        tag = f"lr{lr:g}"
        np.save(run_dir / f"{tag}_vector.npy", out["vector"])
        np.save(run_dir / f"{tag}_loss.npy", np.array(out["loss"]))
        np.save(run_dir / f"{tag}_norm.npy", np.array(out["norm"]))
        print(f"lr {lr:g}: held-out loss {held} at epoch {best} of {out['epochs_run']} run")
        return {
            "lr": lr,
            "heldout_loss": held,
            "heldout_loss_per_epoch": [h if np.isfinite(h) else None for h in out["epoch_eval"]],
            "best_epoch": best,
            "epochs_run": out["epochs_run"],
            "stop_reason": out["stop_reason"],
            "n_steps": len(out["loss"]),
            "train_loss_first": out["loss"][0],
            "train_loss_last": out["loss"][-1],
            "norm_last": out["norm"][-1],
            "norm_kept": float(np.linalg.norm(out["vector"])),
            "first_step_pref_arg_max_abs": max(abs(a) for a in out["first_step_pref_arg"]),
            "sec_per_step": float(np.mean(out["step_time"])),
        }

    # Amendment 1: seed 0 sweeps the grid and extends it while the best rate is the largest
    # tried. Other seeds reuse seed 0's rate.
    grid = cfg["lr_grid"] if seed == 0 else [_seed0_lr(cfg, concept, root)]
    extension = cfg.get("lr_grid_extension", []) if seed == 0 else []
    sweep, best = train.sweep_learning_rates(run_lr, grid, extension)
    vec = np.load(run_dir / f"lr{best['lr']:g}_vector.npy")
    np.save(run_dir / "final_vector.npy", vec)
    neo = models.generate(
        model,
        prompts["heldout"],
        cfg["max_response_tokens"],
        cfg["gen_batch_size"],
        vector=vec,
        placeholder_id=pid,
    )
    gen_rows, gates = [], {}
    for r, ids in zip(rows["heldout"], neo, strict=True):
        txt = tok.decode(ids, skip_special_tokens=True)
        gen_rows.append(
            {
                "lima_index": r["lima_index"],
                "question": r["question"],
                "response_ids": ids,
                "response": txt,
                "scores": {v: score(v, txt) for v in c["verifiers"]},
            }
        )
    _jsonl(run_dir / "neologism_heldout.jsonl", gen_rows)
    for v in c["verifiers"]:
        means = {
            k: float(np.mean(vals))
            for k, vals in (
                ("default", [r["default_scores"][v] for r in rows["heldout"]]),
                ("teacher", [r["teacher_scores"][v] for r in rows["heldout"]]),
                ("neologism", [g["scores"][v] for g in gen_rows]),
            )
        }
        gates[v] = {
            **means,
            **data.training_gate(
                means["neologism"],
                means["default"],
                means["teacher"],
                cfg["training_gate_min_closure"],
            ),
        }
    x0n = x0.numpy().astype(np.float64)
    v64, delta = vec.astype(np.float64), vec.astype(np.float64) - x0n
    metrics = {
        "device": dev,
        "concept": concept,
        "seed": seed,
        "n_train_pairs": len(pairs["train"]),
        "n_heldout_pairs": len(pairs["heldout"]),
        "lr_sweep": sweep,
        "lr_grid_base": list(grid),
        "lr_grid_added": [s["lr"] for s in sweep[len(grid) :]],
        "chosen_lr": best["lr"],
        "chosen_epoch": best["best_epoch"],
        "chosen_heldout_loss": best["heldout_loss"],
        "chosen_lr_is_largest_tried": best["lr"] == max(s["lr"] for s in sweep),
        "max_epochs": cfg["max_epochs"],
        "early_stop_patience_epochs": cfg["early_stop_patience_epochs"],
        "training_gate": gates,
        "training_gate_passed": all(g["passed"] for g in gates.values()),
        "cos_final_init": float(v64 @ x0n / (np.linalg.norm(v64) * np.linalg.norm(x0n))),
        "delta_norm_over_init_norm": float(np.linalg.norm(delta) / np.linalg.norm(x0n)),
        "init_norm": float(np.linalg.norm(x0n)),
        "final_norm": float(np.linalg.norm(v64)),
    }
    _write(run_dir, {**cfg, "seed": seed}, metrics, seed, start)
    print(
        f"chosen lr {best['lr']:g} (epoch {best['best_epoch']}); "
        f"training gate passed: {metrics['training_gate_passed']}"
    )
    return run_dir, 0


def main_neologism(command: str, cfg: dict, concept: str, seed: int, out_dir=None) -> int:
    root = Path(out_dir) if out_dir else RESULTS_DIR
    if command == "timecheck":
        print(f"wrote {run_timecheck(cfg, concept, root)}")
        return 0
    if command == "gen-data":
        print(f"wrote {run_gen_data(cfg, concept, root)}")
        return 0
    run_dir, code = run_train(cfg, concept, seed, root)
    print(f"wrote {run_dir}")
    return code
