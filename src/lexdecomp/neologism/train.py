"""Neologism training: APO-up preference loss on one spliced input-embedding vector.

For a pair (prompt x, chosen y_c, rejected y_r) and the trainable vector e in the
placeholder slot, with log p(y|x) summed over the response tokens only:

    h_c = log p_e(y_c|x) - log p_ref(y_c|x),   h_r = log p_e(y_r|x) - log p_ref(y_r|x)
    L   = -log sigma(beta (h_c - h_r)) - log sigma(beta h_c)

The reference is the frozen model with e = x_init, so p_ref is computed once and
cached. At the first step e = x_init, so both arguments are 0 (T9). Every model
weight stays frozen; only e receives gradients (T7).
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from lexdecomp.models import splice_embeds


def _as_vector(model, v) -> torch.Tensor:
    p = next(model.parameters())
    return torch.as_tensor(np.asarray(v) if not torch.is_tensor(v) else v).to(p.device, p.dtype)


def _release_cache(model) -> None:
    """Return cached MPS buffers to the system; a no-op on other devices.

    Batches differ in sequence length, and the MPS allocator keeps freed buffers in a
    pool that is not released on its own. Over about 800 training steps that pool grew
    to 39 GB on a 48 GB machine and the run stalled in swap (M3 report, 2026-12-06).
    Releasing the pool changes memory use only, not any computed value.
    """
    if next(model.parameters()).device.type == "mps":
        torch.mps.empty_cache()


def _response_logp(model, prompts, responses, vector, placeholder_id: int):
    """Log-softmax over the vocabulary at every position that predicts a response token.

    Sequences prompt + response are right-padded. The backbone runs on spliced input
    embeddings; the output head is applied only at the positions that predict a
    response token (position len(prompt) - 1 + j predicts response[j]).

    Returns (logp, rows, targets): logp is (total response tokens, vocab), rows gives the
    sequence each entry belongs to, and targets the response token at that position.
    Entries are ordered by sequence, then by position in the response.
    """
    dev = next(model.parameters()).device
    seqs = [list(p) + list(r) for p, r in zip(prompts, responses, strict=True)]
    width = max(len(s) for s in seqs)
    ids = torch.zeros((len(seqs), width), dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    rows, cols, targets = [], [], []
    for i, (s, p, r) in enumerate(zip(seqs, prompts, responses, strict=True)):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
        rows += [i] * len(r)
        cols += [len(p) - 1 + j for j in range(len(r))]
        targets += list(r)
    ids, mask = ids.to(dev), mask.to(dev)
    hidden = model.model(
        inputs_embeds=splice_embeds(model, ids, vector, placeholder_id), attention_mask=mask
    ).last_hidden_state
    rows_t = torch.tensor(rows, device=dev)
    h = hidden[rows_t, torch.tensor(cols, device=dev)]
    logits = model.lm_head(h)
    cap = getattr(model.config, "final_logit_softcapping", None)
    if cap:
        logits = torch.tanh(logits / cap) * cap
    return logits.log_softmax(-1), rows_t, torch.tensor(targets, device=dev)


def response_logprobs(model, prompts, responses, vector, placeholder_id: int) -> torch.Tensor:
    """Sum of log p(response token | prefix) over response positions, one value per row."""
    logp, rows_t, targets_t = _response_logp(model, prompts, responses, vector, placeholder_id)
    tok_logp = logp.gather(1, targets_t[:, None])[:, 0]
    out = torch.zeros(len(prompts), device=logp.device, dtype=tok_logp.dtype)
    return out.index_add(0, rows_t, tok_logp)


@torch.no_grad()
def response_token_stats(
    model, prompts, responses, vector, placeholder_id: int, group_ids=()
) -> list[dict]:
    """Per-token view of the same forward pass, one dict of NumPy arrays per row:

    - ``logp``: log p(response[j] | prefix) for every response token j
    - ``top1``: whether response[j] is the most probable token at its position
    - ``group_p``: total probability of the tokens in ``group_ids`` at each position
      (zeros if ``group_ids`` is empty)
    """
    logp, rows_t, targets_t = _response_logp(model, prompts, responses, vector, placeholder_id)
    tok = logp.gather(1, targets_t[:, None])[:, 0]
    top1 = logp.argmax(-1) == targets_t
    if len(group_ids):
        group = logp[:, torch.tensor(list(group_ids), device=logp.device)].exp().sum(-1)
    else:
        group = torch.zeros_like(tok)
    tok, top1, group, rows = (t.cpu().numpy() for t in (tok, top1, group, rows_t))
    return [
        {"logp": tok[rows == i], "top1": top1[rows == i], "group_p": group[rows == i]}
        for i in range(len(prompts))
    ]


def apo_up(logp_c, logp_r, ref_c, ref_r, beta: float):
    """Per-example APO-up loss, preference argument beta(h_c - h_r), anchor argument beta h_c."""
    ref_c, ref_r = ref_c.to(logp_c), ref_r.to(logp_c)
    h_c, h_r = logp_c - ref_c, logp_r - ref_r
    pref, anchor = beta * (h_c - h_r), beta * h_c
    return -F.logsigmoid(pref) - F.logsigmoid(anchor), pref, anchor


def _pair_logprobs(model, pairs, vector, placeholder_id):
    """log p(chosen) and log p(rejected) for a list of pairs, in one forward pass."""
    prompts = [p["prompt"] for p in pairs] * 2
    responses = [p["chosen"] for p in pairs] + [p["rejected"] for p in pairs]
    lp = response_logprobs(model, prompts, responses, vector, placeholder_id)
    return lp[: len(pairs)], lp[len(pairs) :]


@torch.no_grad()
def reference_logprobs(model, pairs, x_init, placeholder_id: int, batch_size: int) -> dict:
    """Cached reference log-probs {"chosen": (n,), "rejected": (n,)} with e = x_init."""
    x = _as_vector(model, x_init)
    c, r = [], []
    for s in range(0, len(pairs), batch_size):
        lc, lr = _pair_logprobs(model, pairs[s : s + batch_size], x, placeholder_id)
        c += lc.tolist()
        r += lr.tolist()
        _release_cache(model)
    return {"chosen": np.array(c), "rejected": np.array(r)}


def _batch_loss(model, pairs, idx, ref, vec, placeholder_id, beta):
    lc, lr = _pair_logprobs(model, [pairs[i] for i in idx], vec, placeholder_id)
    rc = torch.tensor(ref["chosen"][idx], dtype=lc.dtype)
    rr = torch.tensor(ref["rejected"][idx], dtype=lc.dtype)
    return apo_up(lc, lr, rc, rr, beta)


@torch.no_grad()
def eval_loss(model, pairs, ref, vector, placeholder_id: int, beta: float, batch_size: int):
    """Mean APO-up loss over pairs at a fixed vector."""
    vec = _as_vector(model, vector)
    total = 0.0
    for s in range(0, len(pairs), batch_size):
        idx = np.arange(s, min(s + batch_size, len(pairs)))
        loss, _, _ = _batch_loss(model, pairs, idx, ref, vec, placeholder_id, beta)
        total += loss.sum().item()
        _release_cache(model)
    return total / len(pairs)


def train_vector(
    model,
    pairs,
    ref,
    x_init,
    placeholder_id: int,
    lr: float,
    beta: float,
    batch_size: int,
    epochs: int,
    seed: int,
    max_steps: int | None = None,
    micro_batch: int | None = None,
    log_every: int = 0,
    epoch_eval=None,
    patience: int | None = None,
) -> dict:
    """Adam (no weight decay) on the placeholder vector; pairs shuffled per epoch with seed.

    Each step averages the loss over one batch; micro_batch splits a batch into chunks
    whose gradients are summed, which gives the same step. Returns the vector and
    per-step loss, vector norm, and wall time.

    ``epochs`` is the maximum. If ``epoch_eval`` is given (design.md Amendment 1) it is
    called with the vector after every epoch and returns the held-out loss. Training
    stops once that loss has not improved (strictly decreased) for ``patience`` epochs;
    a non-finite loss counts as not improved. The returned vector is then the one from
    the lowest-loss epoch (``best_epoch``, 1-based; None if no epoch had a finite loss,
    in which case the last vector is returned). Without ``epoch_eval`` every epoch runs
    and the last vector is returned.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    vec = torch.nn.Parameter(_as_vector(model, x_init).clone())
    opt = torch.optim.Adam([vec], lr=lr, weight_decay=0.0)
    micro = micro_batch or batch_size
    out = {"loss": [], "norm": [], "step_time": [], "first_step_pref_arg": None}
    out.update(epoch_eval=[], best_epoch=None, epochs_run=0, stop_reason="max_epochs")
    best_loss, best_vec = math.inf, None
    for epoch in range(1, epochs + 1):
        perm = rng.permutation(len(pairs))
        for s in range(0, len(perm), batch_size):
            if max_steps is not None and len(out["loss"]) >= max_steps:
                break
            t0 = time.perf_counter()
            batch = perm[s : s + batch_size]
            opt.zero_grad()
            step_loss, prefs = 0.0, []
            for m in range(0, len(batch), micro):
                idx = batch[m : m + micro]
                loss, pref, anchor = _batch_loss(model, pairs, idx, ref, vec, placeholder_id, beta)
                (loss.sum() / len(batch)).backward()
                step_loss += loss.sum().item() / len(batch)
                prefs += pref.tolist()
            opt.step()
            del loss, pref, anchor  # drop the last graph so its buffers can be released
            _release_cache(model)
            if out["first_step_pref_arg"] is None:
                out["first_step_pref_arg"] = prefs
            out["loss"].append(step_loss)
            out["norm"].append(vec.detach().norm().item())
            out["step_time"].append(time.perf_counter() - t0)
            if log_every and len(out["loss"]) % log_every == 0:
                print(f"step {len(out['loss'])} loss {step_loss:.4f} norm {out['norm'][-1]:.3f}")
        out["epochs_run"] = epoch
        if max_steps is not None and len(out["loss"]) >= max_steps:
            out["stop_reason"] = "max_steps"
            break
        if epoch_eval is None:
            continue
        held = float(epoch_eval(vec.detach()))
        out["epoch_eval"].append(held)
        if log_every:
            print(f"epoch {epoch} held-out loss {held:.4f}")
        if math.isfinite(held) and held < best_loss:
            best_loss, best_vec = held, vec.detach().cpu().numpy().copy()
            out["best_epoch"] = epoch
        elif patience is not None and epoch - (out["best_epoch"] or 0) >= patience:
            out["stop_reason"] = "no_improvement"
            break
    out["vector"] = best_vec if best_vec is not None else vec.detach().cpu().numpy().copy()
    return out


def sweep_learning_rates(run_lr, grid, extension) -> tuple[list[dict], dict]:
    """Learning-rate selection with grid extension (design.md Amendment 1).

    ``run_lr(lr)`` trains one rate and returns a dict with "lr" and "heldout_loss" (None
    if it never had a finite held-out loss). Every rate in ``grid`` runs. While the
    selected rate (lowest held-out loss) is the largest rate tried, the next rate from
    ``extension`` is added. Returns (all results in run order, the selected result).
    """

    def best(results):
        return min(
            results, key=lambda r: math.inf if r["heldout_loss"] is None else r["heldout_loss"]
        )

    results = [run_lr(lr) for lr in grid]
    pending = list(extension)
    while pending and best(results)["lr"] == max(r["lr"] for r in results):
        results.append(run_lr(pending.pop(0)))
    chosen = best(results)
    if chosen["heldout_loss"] is None:
        raise RuntimeError("no learning rate produced a finite held-out loss")
    return results, chosen
