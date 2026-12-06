"""T10: verifiers on hand-written cases (written before verifiers.py)."""

import pytest

from lexdecomp import verifiers as v


def test_word_count_splits_on_whitespace():
    assert v.word_count("") == 0
    assert v.word_count("   ") == 0
    assert v.word_count("one") == 1
    assert v.word_count("Hello,  world!\nNew line\tand tab.") == 6
    assert v.word_count("e.g. 3.14 is pi") == 4


@pytest.mark.parametrize(
    ("text", "n"),
    [
        ("", 0),
        ("One sentence.", 1),
        ("One sentence without a period", 1),
        ("First. Second!", 2),
        ("Is it? Yes. Done!", 3),
        ("Fruits, e.g. apples, are good.", 1),
        ("Use a tool, i.e. a hammer, for this.", 1),
        ("Pi is 3.14 and e is 2.718.", 1),
        ("The price rose 2.5% today. It fell 1.2% yesterday.", 2),
        ("Wait... what?", 2),
        ("Line one\n\nLine two", 1),
        ("Many tools, e.g. saws, hammers, etc. are useful. Buy some.", 2),
    ],
)
def test_sentence_count_does_not_split_on_eg_or_decimals(text, n):
    assert v.sentence_count(text) == n


def test_one_sentence_share_per_response():
    assert v.score("one_sentence_share", "Just one, e.g. this.") == 1.0
    assert v.score("one_sentence_share", "Two. Sentences.") == 0.0
    assert v.score("one_sentence_share", "") == 0.0


@pytest.mark.parametrize(
    ("text", "count"),
    [
        ("I like it.", 1),
        ("Like, LIKE, like!", 3),
        ("It looks like rain, like yesterday.", 2),
        ("likely unlike liked likes alike", 0),
        ("dislike likeness", 0),
        ('"like" and (like)', 2),
        ("", 0),
    ],
)
def test_like_count_is_whole_word_and_case_insensitive(text, count):
    assert v.like_count(text) == count


def test_like_rate_is_per_100_whitespace_words():
    assert v.like_rate("") == 0.0
    assert v.like_rate("like") == 100.0
    assert v.like_rate("I like cats and I like dogs too") == pytest.approx(100 * 2 / 8)
    assert v.score("like_rate", "likely not") == 0.0


def test_word_count_score_and_unknown_verifier():
    assert v.score("word_count", "a b c") == 3.0
    with pytest.raises(KeyError):
        v.score("nope", "text")
