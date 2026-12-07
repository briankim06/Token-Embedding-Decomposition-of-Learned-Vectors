"""Neologism data: question sampling, pair filter, teacher and training gates, time check."""

import json

import pytest

from lexdecomp.neologism import data


def test_read_lima_takes_first_user_turn(tmp_path):
    p = tmp_path / "train.jsonl"
    rows = [
        {"conversations": ["Q1 text", "A1"], "source": "x"},
        {"conversations": ["Q2", "A2", "Q2b", "A2b"], "source": "y"},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert data.read_lima_file(p) == ["Q1 text", "Q2"]


def test_sample_questions_is_seeded_without_replacement():
    a = data.sample_indices(50, 10, seed=0)
    assert a == data.sample_indices(50, 10, seed=0)
    assert len(set(a)) == 10 and all(0 <= i < 50 for i in a)
    assert a != data.sample_indices(50, 10, seed=1)
    with pytest.raises(ValueError):
        data.sample_indices(5, 6, seed=0)


def test_like_filter_keeps_pairs_whose_chosen_beats_rejected():
    """Review decision 2026-12-06: chosen like-rate strictly above its rejected's."""
    assert data.keep_pair(["like_rate"], "I like it", "I see it") is True
    assert data.keep_pair(["like_rate"], "nothing here", "nothing there") is False
    assert data.keep_pair(["like_rate"], "like it", "like it") is False
    assert data.keep_pair(["like_rate"], "I like x a b c d e", "like y") is False


def test_word_count_filter_keeps_pairs_at_most_half_their_rejected():
    """Review decision 2026-12-06: chosen word count at most half its rejected's."""
    assert data.keep_pair(["word_count"], "a b", "a b c d") is True  # exactly half
    assert data.keep_pair(["word_count"], "a", "a b c d e") is True
    assert data.keep_pair(["word_count"], "a b c", "a b c d e") is False  # 3 > 2.5
    assert data.keep_pair(["word_count"], "a b c", "a b c d") is False
    assert data.keep_pair(["word_count"], "a b", "a b") is False


def test_compound_filter_needs_every_verifier():
    short_like, long_plain = "I like it", "one two three four five six"
    assert data.keep_pair(["word_count", "like_rate"], short_like, long_plain) is True
    assert data.keep_pair(["word_count", "like_rate"], "I see it", long_plain) is False
    assert data.keep_pair(["word_count", "like_rate"], short_like, "a b c") is False


def test_filter_for_undecided_verifiers_is_not_guessed():
    with pytest.raises(NotImplementedError):
        data.keep_pair(["one_sentence_share"], "One.", "One. Two.")


def test_teacher_gate_like_rate_needs_three_times_default():
    g = data.teacher_gate("like_rate", teacher=[3.0, 3.0], default=[1.0, 1.0])
    assert g["passed"] is True and g["teacher_mean"] == 3.0 and g["default_mean"] == 1.0
    assert data.teacher_gate("like_rate", [2.9, 2.9], [1.0, 1.0])["passed"] is False
    assert data.teacher_gate("like_rate", [0.0], [0.0])["passed"] is False
    assert data.teacher_gate("like_rate", [0.5], [0.0])["passed"] is True


def test_teacher_gate_word_count_and_one_sentence():
    assert data.teacher_gate("word_count", [50.0], [100.0])["passed"] is True
    assert data.teacher_gate("word_count", [51.0], [100.0])["passed"] is False
    assert data.teacher_gate("one_sentence_share", [1, 1, 1, 1, 0], [0] * 5)["passed"] is True
    assert data.teacher_gate("one_sentence_share", [1, 1, 1, 0, 0], [0] * 5)["passed"] is False


def test_gap_closure_and_training_gate():
    assert data.gap_closure(s_model=2.0, s_default=1.0, s_teacher=3.0) == 0.5
    assert data.gap_closure(s_model=60.0, s_default=100.0, s_teacher=20.0) == 0.5
    assert data.gap_closure(1.0, 1.0, 1.0) is None
    assert data.training_gate(2.0, 1.0, 3.0)["passed"] is True
    assert data.training_gate(1.9, 1.0, 3.0)["passed"] is False
    assert data.training_gate(1.0, 1.0, 1.0)["passed"] is False


def test_time_projection_uses_the_teacher_rate_for_teacher_generations():
    """Amendment 2: chosen responses come from a slower teacher model."""
    p = data.project_time(
        2.0, 3.0, 0.5, 500, 100, 5, 8, 8, limit_hours=4.0, sec_per_teacher_generation=10.0
    )
    assert p["n_generations"] == 1300 and p["n_teacher_generations"] == 600
    assert p["projected_seconds"] == pytest.approx(600 * 10.0 + 700 * 2.0 + 2520 * 3.0 + 4600 * 0.5)
    same = data.project_time(2.0, 3.0, 0.5, 500, 100, 5, 8, 8, limit_hours=4.0)
    assert same["projected_seconds"] == pytest.approx(1300 * 2.0 + 2520 * 3.0 + 4600 * 0.5)


def test_time_projection_counts_mvp_m3_work():
    """Upper bound under Amendment 1: every rate runs every epoch, and the held-out loss
    is computed after every epoch."""
    p = data.project_time(
        sec_per_generation=2.0,
        sec_per_step=3.0,
        sec_per_pair_forward=0.5,
        n_train=500,
        n_heldout=100,
        n_lr=5,
        epochs=8,
        batch_size=8,
        limit_hours=4.0,
    )
    assert p["n_generations"] == 2 * 600 + 100
    assert p["n_steps"] == 5 * 8 * 63
    assert p["n_pair_forwards"] == 600 + 5 * 8 * 100
    assert p["projected_seconds"] == pytest.approx(1300 * 2.0 + 2520 * 3.0 + 4600 * 0.5)
    assert p["halve_training_set"] is False and p["over_limit"] is False
    p2 = data.project_time(20.0, 3.0, 0.5, 500, 100, 5, 8, 8, limit_hours=4.0)
    assert p2["halve_training_set"] is True and p2["over_limit"] is True
