"""T7 (frozen weights), T9 (loss inputs) and the APO-up loss, written before train.py."""

import math

import numpy as np
import pytest
import torch

from lexdecomp import models
from lexdecomp.neologism import train

PH = 6  # placeholder id in conftest.tiny_model


def _pairs(n=6, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        prompt = [2] + rng.integers(10, 300, rng.integers(3, 9)).tolist()
        prompt.insert(int(rng.integers(1, len(prompt))), PH)
        out.append(
            {
                "prompt": prompt,
                "chosen": rng.integers(10, 300, rng.integers(1, 7)).tolist(),
                "rejected": rng.integers(10, 300, rng.integers(1, 7)).tolist(),
            }
        )
    return out


def _x_init(model, token=50):
    return model.get_input_embeddings()(torch.tensor([token]))[0].detach().clone()


def _hand_logprob(model, prompt, response, vector):
    ids = torch.tensor([prompt + response])
    with torch.no_grad():
        logits = model(inputs_embeds=models.splice_embeds(model, ids, vector, PH)).logits[0]
    logp = torch.log_softmax(logits.double(), dim=-1)
    return sum(logp[len(prompt) - 1 + j, t].item() for j, t in enumerate(response))


# --- T9: loss inputs --------------------------------------------------------------------


def test_t9_response_logprobs_equal_hand_sum_over_response_positions(tiny_model):
    pairs = _pairs()
    x = _x_init(tiny_model)
    prompts = [p["prompt"] for p in pairs]
    responses = [p["chosen"] for p in pairs]
    got = train.response_logprobs(tiny_model, prompts, responses, x, PH)
    assert got.shape == (len(pairs),)
    for i, p in enumerate(pairs):
        assert got[i].item() == pytest.approx(
            _hand_logprob(tiny_model, p["prompt"], p["chosen"], x), abs=1e-4
        )


def test_t9_prompt_tokens_do_not_enter_the_sum(tiny_model):
    """Changing the response's own tokens changes the sum; the sum has one term per
    response token (a one-token response equals that single log-prob)."""
    x = _x_init(tiny_model)
    prompt = [2, 11, PH, 12]
    one = train.response_logprobs(tiny_model, [prompt], [[40]], x, PH)[0].item()
    assert one == pytest.approx(_hand_logprob(tiny_model, prompt, [40], x), abs=1e-5)
    assert one < 0


def test_t9_preference_argument_is_zero_for_every_example_at_first_step(tiny_model):
    pairs = _pairs(n=10)
    x = _x_init(tiny_model)
    ref = train.reference_logprobs(tiny_model, pairs, x, PH, batch_size=3)
    lc = train.response_logprobs(tiny_model, [p["prompt"] for p in pairs],
                                 [p["chosen"] for p in pairs], x, PH)  # fmt: skip
    lr_ = train.response_logprobs(tiny_model, [p["prompt"] for p in pairs],
                                  [p["rejected"] for p in pairs], x, PH)  # fmt: skip
    _, pref, _ = train.apo_up(
        lc, lr_, torch.tensor(ref["chosen"]), torch.tensor(ref["rejected"]), beta=0.1
    )
    assert pref.abs().max().item() < 1e-5
    out = train.train_vector(
        tiny_model, pairs, ref, x, PH, lr=1e-3, beta=0.1, batch_size=4, epochs=1, seed=0
    )
    assert len(out["first_step_pref_arg"]) == 4
    assert max(abs(a) for a in out["first_step_pref_arg"]) < 1e-5


# --- APO-up -----------------------------------------------------------------------------


def test_apo_up_formula():
    lc, lr_ = torch.tensor([-3.0, -10.0]), torch.tensor([-5.0, -2.0])
    rc, rr = torch.tensor([-4.0, -9.0]), torch.tensor([-4.0, -4.0])
    beta = 0.1
    loss, pref, anchor = train.apo_up(lc, lr_, rc, rr, beta)
    for i in range(2):
        hc = lc[i].item() - rc[i].item()
        hr = lr_[i].item() - rr[i].item()
        p, a = beta * (hc - hr), beta * hc
        expected = -math.log(1 / (1 + math.exp(-p))) - math.log(1 / (1 + math.exp(-a)))
        assert pref[i].item() == pytest.approx(p)
        assert anchor[i].item() == pytest.approx(a)
        assert loss[i].item() == pytest.approx(expected, rel=1e-6)


def test_apo_up_at_reference_is_two_log_two():
    z = torch.zeros(3)
    loss, _, _ = train.apo_up(z - 1, z - 2, z - 1, z - 2, beta=0.1)
    assert torch.allclose(loss, torch.full((3,), 2 * math.log(2)))


# --- T7: frozen weights -----------------------------------------------------------------


def test_t7_five_steps_leave_model_unchanged_and_move_vector(tiny_model):
    pairs = _pairs(n=12)
    x = _x_init(tiny_model)
    ref = train.reference_logprobs(tiny_model, pairs, x, PH, batch_size=4)
    before = models.param_checksum(tiny_model)
    out = train.train_vector(
        tiny_model, pairs, ref, x, PH, lr=1e-2, beta=0.1, batch_size=2, epochs=1, seed=0,
        max_steps=5,
    )  # fmt: skip
    assert models.param_checksum(tiny_model) == before
    assert all(not p.requires_grad for p in tiny_model.parameters())
    assert len(out["loss"]) == 5 and len(out["norm"]) == 5
    assert not np.allclose(out["vector"], x.numpy())
    assert out["vector"].shape == (32,)


def test_training_lowers_loss_and_is_seeded(tiny_model):
    pairs = _pairs(n=8)
    x = _x_init(tiny_model)
    ref = train.reference_logprobs(tiny_model, pairs, x, PH, batch_size=8)
    kw = dict(lr=3e-2, beta=0.1, batch_size=8, epochs=20, seed=0)
    a = train.train_vector(tiny_model, pairs, ref, x, PH, **kw)
    b = train.train_vector(tiny_model, pairs, ref, x, PH, **kw)
    assert np.array_equal(a["vector"], b["vector"])
    assert a["loss"][-1] < a["loss"][0]
    held = train.eval_loss(tiny_model, pairs, ref, a["vector"], PH, beta=0.1, batch_size=3)
    assert held < 2 * math.log(2)


def test_micro_batches_give_the_same_step(tiny_model):
    pairs = _pairs(n=8)
    x = _x_init(tiny_model)
    ref = train.reference_logprobs(tiny_model, pairs, x, PH, batch_size=8)
    kw = dict(lr=1e-2, beta=0.1, batch_size=8, epochs=1, seed=0)
    a = train.train_vector(tiny_model, pairs, ref, x, PH, **kw)
    b = train.train_vector(tiny_model, pairs, ref, x, PH, micro_batch=3, **kw)
    np.testing.assert_allclose(a["vector"], b["vector"], atol=1e-5)


# --- Amendment 1: early stopping and learning-rate grid extension ------------------------


def _scripted(losses):
    """An epoch_eval that returns the given held-out losses, one per epoch."""
    it = iter(losses)
    return lambda _vec: next(it)


def _train(tiny_model, **kw):
    pairs = _pairs(n=8)
    x = _x_init(tiny_model)
    ref = train.reference_logprobs(tiny_model, pairs, x, PH, batch_size=8)
    return train.train_vector(
        tiny_model, pairs, ref, x, PH, lr=1e-2, beta=0.1, batch_size=4, seed=0, **kw
    )


def test_early_stop_after_one_epoch_without_improvement_keeps_best_epoch(tiny_model):
    out = _train(tiny_model, epochs=8, epoch_eval=_scripted([1.0, 0.8, 0.9, 0.1]), patience=1)
    assert out["epoch_eval"] == [1.0, 0.8, 0.9]  # epoch 4 is never run
    assert out["best_epoch"] == 2 and out["epochs_run"] == 3
    assert out["stop_reason"] == "no_improvement"
    assert len(out["loss"]) == 3 * 2  # 8 pairs, batch 4: 2 steps per epoch
    two = _train(tiny_model, epochs=2)
    assert np.array_equal(out["vector"], two["vector"])  # the epoch-2 vector, not epoch 3
    three = _train(tiny_model, epochs=3)
    assert not np.array_equal(out["vector"], three["vector"])


def test_equal_loss_counts_as_not_improved(tiny_model):
    out = _train(tiny_model, epochs=8, epoch_eval=_scripted([1.0, 1.0, 0.5]), patience=1)
    assert out["best_epoch"] == 1 and out["epochs_run"] == 2


def test_training_stops_at_max_epochs_while_still_improving(tiny_model):
    out = _train(tiny_model, epochs=3, epoch_eval=_scripted([1.0, 0.9, 0.8, 0.7]), patience=1)
    assert out["epochs_run"] == 3 and out["best_epoch"] == 3
    assert out["stop_reason"] == "max_epochs"
    assert np.array_equal(out["vector"], _train(tiny_model, epochs=3)["vector"])


def test_non_finite_heldout_loss_counts_as_not_improved(tiny_model):
    out = _train(tiny_model, epochs=8, epoch_eval=_scripted([math.nan, 0.1]), patience=1)
    assert out["epochs_run"] == 1 and out["best_epoch"] is None
    assert out["stop_reason"] == "no_improvement"
    out = _train(tiny_model, epochs=8, epoch_eval=_scripted([1.0, math.inf, 0.1]), patience=1)
    assert out["best_epoch"] == 1 and out["epochs_run"] == 2


def test_without_epoch_eval_every_epoch_runs_and_the_last_vector_is_kept(tiny_model):
    out = _train(tiny_model, epochs=3)
    assert out["epochs_run"] == 3 and out["best_epoch"] is None and out["epoch_eval"] == []
    assert len(out["loss"]) == 6


def test_epoch_eval_sees_the_current_vector(tiny_model):
    seen = []
    out = _train(
        tiny_model,
        epochs=2,
        epoch_eval=lambda v: seen.append(v.detach().cpu().numpy().copy()) or 1.0 / len(seen),
        patience=1,
    )
    assert np.array_equal(seen[0], _train(tiny_model, epochs=1)["vector"])
    assert np.array_equal(seen[1], out["vector"])


def test_cached_memory_is_released_after_every_step_and_eval_batch(tiny_model, monkeypatch):
    """The MPS buffer pool grew until a real run stalled (M3 report, 2026-12-06), so
    the cache is released once per training step and once per no-gradient batch."""
    calls = []
    monkeypatch.setattr(train, "_release_cache", lambda model: calls.append(1))
    pairs = _pairs(n=8)
    x = _x_init(tiny_model)
    train.reference_logprobs(tiny_model, pairs, x, PH, batch_size=3)
    assert len(calls) == 3  # batches of 3, 3 and 2 pairs
    ref = train.reference_logprobs(tiny_model, pairs, x, PH, batch_size=8)
    calls.clear()
    out = train.train_vector(
        tiny_model, pairs, ref, x, PH, lr=1e-2, beta=0.1, batch_size=4, epochs=3, seed=0
    )
    assert len(calls) == len(out["loss"]) == 6
    calls.clear()
    train.eval_loss(tiny_model, pairs, ref, out["vector"], PH, beta=0.1, batch_size=4)
    assert len(calls) == 2


def _fake_runs(scores):
    """run_lr that looks up a score per rate and records the order of calls."""
    calls = []

    def run_lr(lr):
        calls.append(lr)
        return {"lr": lr, "heldout_loss": scores[lr]}

    return run_lr, calls


def test_grid_is_not_extended_when_the_best_rate_is_interior():
    run_lr, calls = _fake_runs({1e-3: 0.9, 3e-3: 0.4, 1e-2: 0.6})
    sweep, best = train.sweep_learning_rates(run_lr, [1e-3, 3e-3, 1e-2], [3e-2, 1e-1])
    assert calls == [1e-3, 3e-3, 1e-2] and best["lr"] == 3e-3 and len(sweep) == 3


def test_grid_adds_one_rate_at_a_time_while_the_best_is_the_largest():
    run_lr, calls = _fake_runs({1e-3: 0.9, 3e-3: 0.6, 1e-2: 0.4, 3e-2: 0.5, 1e-1: 0.0})
    _, best = train.sweep_learning_rates(run_lr, [1e-3, 3e-3, 1e-2], [3e-2, 1e-1])
    assert calls == [1e-3, 3e-3, 1e-2, 3e-2]  # 1e-2 is now interior: 1e-1 is never run
    assert best["lr"] == 1e-2


def test_grid_ends_after_the_last_extension_even_if_the_best_is_at_the_edge():
    run_lr, calls = _fake_runs({1e-3: 0.9, 3e-3: 0.6, 1e-2: 0.4, 3e-2: 0.3, 1e-1: 0.2})
    sweep, best = train.sweep_learning_rates(run_lr, [1e-3, 3e-3, 1e-2], [3e-2, 1e-1])
    assert calls == [1e-3, 3e-3, 1e-2, 3e-2, 1e-1] and best["lr"] == 1e-1 and len(sweep) == 5


def test_a_rate_without_a_finite_loss_is_never_selected():
    run_lr, calls = _fake_runs({1e-3: 0.9, 3e-3: 0.6, 1e-2: 0.4, 3e-2: None})
    _, best = train.sweep_learning_rates(run_lr, [1e-3, 3e-3, 1e-2], [3e-2, 1e-1])
    assert calls == [1e-3, 3e-3, 1e-2, 3e-2] and best["lr"] == 1e-2
    run_lr, _ = _fake_runs({1e-3: None})
    with pytest.raises(RuntimeError):
        train.sweep_learning_rates(run_lr, [1e-3], [])


def test_t9_response_logprobs_match_full_forward_on_real_gemma(gemma_model):
    model, tok = gemma_model
    pid = models.placeholder_id(tok, "<unused0>")
    prompt = models.chat_ids(
        tok, models.directive_text("{question} Give me a {neologism} answer.", "Hi?", "<unused0>")
    )
    response = tok.encode("Hello, like, there!", add_special_tokens=False) + [106]
    x = model.get_input_embeddings()(torch.tensor([3161]))[0]
    got = train.response_logprobs(model, [prompt, prompt[:5]], [response, [7, 8]], x, pid)
    ids = torch.tensor([prompt + response])
    with torch.no_grad():
        logits = model(inputs_embeds=models.splice_embeds(model, ids, x, pid)).logits[0]
    logp = torch.log_softmax(logits.double(), -1)
    hand = sum(logp[len(prompt) - 1 + j, t].item() for j, t in enumerate(response))
    assert got[0].item() == pytest.approx(hand, abs=1e-3)
