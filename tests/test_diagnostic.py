"""Pieces of the exploratory loss-versus-behavior diagnostic (design.md 8, decision 24)."""

import math

import numpy as np
import pytest
import torch

from lexdecomp import models
from lexdecomp.neologism import diagnostic, train

PH = 6  # placeholder id in conftest.tiny_model


# --- a. margin split ---------------------------------------------------------------------


def test_margin_split_adds_up_and_matches_the_apo_up_loss():
    ref = {"chosen": [-10.0, -20.0], "rejected": [-5.0, -6.0]}
    cur = {"chosen": [-4.0, -15.0], "rejected": [-9.0, -6.0]}
    out = diagnostic.margin_split(ref, cur, n_chosen=[3, 5], n_rejected=[4, 2], beta=0.1)
    # h_c = [6, 5], h_r = [-4, 0], margin = [10, 5]
    assert out["mean_chosen_part"] == pytest.approx(5.5)
    assert out["mean_rejected_part"] == pytest.approx(2.0)
    assert out["mean_margin_change"] == pytest.approx(7.5)
    assert out["mean_chosen_part"] + out["mean_rejected_part"] == pytest.approx(
        out["mean_margin_change"]
    )
    assert out["share_from_chosen"] + out["share_from_rejected"] == pytest.approx(1.0)
    assert out["share_from_chosen"] == pytest.approx(5.5 / 7.5)
    assert out["pairs_with_chosen_logp_up"] == 2 and out["pairs_with_rejected_logp_down"] == 1
    assert out["mean_chosen_part_per_token"] == pytest.approx((6 / 3 + 5 / 5) / 2)
    assert out["mean_rejected_part_per_token"] == pytest.approx((4 / 4 + 0 / 2) / 2)
    loss, _, _ = train.apo_up(
        torch.tensor(cur["chosen"]),
        torch.tensor(cur["rejected"]),
        torch.tensor(ref["chosen"]),
        torch.tensor(ref["rejected"]),
        beta=0.1,
    )
    assert out["heldout_loss_recomputed"] == pytest.approx(loss.mean().item(), rel=1e-5)


def test_margin_split_is_zero_at_the_init_vector():
    ref = {"chosen": [-10.0, -20.0], "rejected": [-5.0, -6.0]}
    out = diagnostic.margin_split(ref, ref, n_chosen=[3, 5], n_rejected=[4, 2], beta=0.1)
    assert out["mean_margin_change"] == out["mean_chosen_part"] == out["mean_rejected_part"] == 0
    assert out["share_from_chosen"] is None and out["share_from_rejected"] is None
    assert out["heldout_loss_recomputed"] == pytest.approx(2 * math.log(2))


# --- b. "like" positions -----------------------------------------------------------------


def test_like_positions_follow_the_verifier_word_rule():
    tokens = ["▁I", "▁like", "▁it", ",", "▁Like", "ly", "▁un", "like", "▁dis", "like", "d"]
    tokens += ["▁“", "like", "”", "▁LIKE", "!", "<end_of_turn>"]
    # " I like it, Likely unlike disliked “like” LIKE!": three whole-word matches
    assert diagnostic.like_positions(tokens, {"<end_of_turn>"}) == [1, 12, 14]


def test_like_positions_use_the_token_where_the_word_starts():
    assert diagnostic.like_positions(["▁A", "▁li", "ke", "."]) == [1]  # split across tokens
    assert diagnostic.like_positions(["▁dream", "-like", "▁state"]) == [1]  # hyphenated
    assert diagnostic.like_positions(["▁likes", "▁alike", "▁likely"]) == []
    assert diagnostic.like_positions([]) == []


def test_like_positions_agree_with_the_verifier_count_on_real_text(gemma_tokenizer):
    from lexdecomp.verifiers import like_count

    text = "I like it. It’s, like, “like” a simile — unlike likely likes. LIKE this; dream-like."
    ids = gemma_tokenizer.encode(text, add_special_tokens=False) + [106]
    tokens = gemma_tokenizer.convert_ids_to_tokens(ids)
    positions = diagnostic.like_positions(tokens, set(gemma_tokenizer.all_special_tokens))
    assert len(positions) == like_count(text) == 5
    assert all("like" in tokens[p].lower() for p in positions)


def test_like_token_ids_are_the_single_token_spellings():
    class Tok:
        def get_vocab(self):
            return {"▁like": 5, "like": 9, "▁Like": 11, "▁likely": 12, "LIKE": 13, "▁lik": 14}

    assert diagnostic.like_token_ids(Tok()) == [5, 9, 11, 13]


def test_like_probabilities_pool_over_positions():
    rows = {
        "init": [
            {
                "logp": np.log([0.5, 0.1, 0.2]),
                "group_p": np.array([0.5, 0.3, 0.2]),
                "top1": np.array([True, False, False]),
            },
            {
                "logp": np.log([0.4, 0.3]),
                "group_p": np.array([0.4, 0.6]),
                "top1": np.array([False, True]),
            },
            {"logp": np.log([0.9]), "group_p": np.array([0.0]), "top1": np.array([True])},
        ]
    }
    out = diagnostic.like_probabilities(rows, [[1, 2], [1], []])
    assert out["n_positions"] == 3 and out["n_responses_with_like"] == 2
    init = out["init"]
    assert init["mean_p_teacher_token"] == pytest.approx((0.1 + 0.2 + 0.3) / 3)
    assert init["median_p_teacher_token"] == pytest.approx(0.2)
    assert init["mean_of_response_means"] == pytest.approx((0.15 + 0.3) / 2)
    assert init["mean_p_any_like_token"] == pytest.approx((0.3 + 0.2 + 0.6) / 3)
    assert init["share_teacher_token_is_top1"] == pytest.approx(1 / 3)
    assert init["mean_p_teacher_token_other_positions"] == pytest.approx((0.5 + 0.4 + 0.9) / 3)


def test_like_probabilities_without_any_position():
    rows = {"init": [{"logp": np.log([0.5]), "group_p": np.array([0.1]), "top1": np.array([True])}]}
    out = diagnostic.like_probabilities(rows, [[]])
    assert out["n_positions"] == 0 and out["init"]["mean_p_teacher_token"] is None
    assert out["init"]["mean_p_any_like_token"] is None


def test_token_stats_agree_with_the_summed_logprobs(tiny_model):
    x = tiny_model.get_input_embeddings()(torch.tensor([50]))[0].detach().clone()
    prompts = [[2, 11, PH, 12], [2, PH, 40, 41, 42]]
    responses = [[40, 41, 42, 43], [7, 8]]
    stats = train.response_token_stats(tiny_model, prompts, responses, x, PH, group_ids=[41, 8, 9])
    summed = train.response_logprobs(tiny_model, prompts, responses, x, PH)
    for row, resp, total in zip(stats, responses, summed.tolist(), strict=True):
        assert len(row["logp"]) == len(row["top1"]) == len(row["group_p"]) == len(resp)
        assert row["logp"].sum() == pytest.approx(total, abs=1e-4)
        assert row["top1"].dtype == bool
        for j, t in enumerate(resp):
            if t in (41, 8, 9):  # the group includes the target, so its mass is at least p
                assert row["group_p"][j] >= math.exp(row["logp"][j]) - 1e-6
        assert ((row["group_p"] > 0) & (row["group_p"] < 1)).all()
    no_group = train.response_token_stats(tiny_model, prompts, responses, x, PH)
    assert not no_group[0]["group_p"].any()


# --- c. sampling -------------------------------------------------------------------------


def test_sampling_is_seeded_and_differs_from_greedy(tiny_model):
    prompts = [[2, 10, 11, 12], [2, 20, 21, 22, 23]]
    greedy = models.generate(tiny_model, prompts, max_new_tokens=12, batch_size=2)
    torch.manual_seed(0)
    a = models.generate(tiny_model, prompts, max_new_tokens=12, batch_size=2, temperature=1.0)
    torch.manual_seed(0)
    b = models.generate(tiny_model, prompts, max_new_tokens=12, batch_size=2, temperature=1.0)
    torch.manual_seed(1)
    c = models.generate(tiny_model, prompts, max_new_tokens=12, batch_size=2, temperature=1.0)
    assert a == b  # same seed, same samples
    assert a != c and a != greedy  # a random 300-token model: sampling leaves the greedy path
    assert models.generate(tiny_model, prompts, max_new_tokens=12, batch_size=2) == greedy
    for r in a:
        assert 1 <= len(r) <= 12


def test_bootstrap_interval_brackets_a_clear_difference():
    a, b = np.full(50, 2.0), np.zeros(50)
    lo, hi = diagnostic._bootstrap_diff(a, b)
    assert lo == hi == 2.0
