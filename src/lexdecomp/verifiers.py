"""Verifiers that score one response for a concept (T10).

- ``word_count``: number of whitespace-separated words.
- ``one_sentence_share``: 1.0 if the response has exactly one sentence, else 0.0.
  The share over a set of responses is the mean of this score.
- ``like_rate``: whole-word, case-insensitive occurrences of "like" per 100 words.

The sentence counter splits after ``.``, ``!`` or ``?`` (runs count once) followed by
whitespace or the end of the text. It does not split inside numbers (no whitespace
follows the dot in 3.14) or after common abbreviations such as "e.g." and "i.e.".
"""

from __future__ import annotations

import re
from collections.abc import Callable

_ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.", "cf.", "mr.", "mrs.", "ms.", "dr.", "st.")
_TERMINATOR = re.compile(r"[.!?]+(?=\s|$)")
_LIKE = re.compile(r"\blike\b", re.IGNORECASE)


def word_count(text: str) -> int:
    return len(text.split())


def sentence_count(text: str) -> int:
    """Number of non-empty sentences; see the module docstring for the split rule."""
    count, start = 0, 0
    for match in _TERMINATOR.finditer(text):
        words = text[: match.end()].split()
        if words and words[-1].lower() in _ABBREVIATIONS:
            continue
        if text[start : match.start()].strip():
            count += 1
        start = match.end()
    if text[start:].strip():
        count += 1
    return count


def like_count(text: str) -> int:
    return len(_LIKE.findall(text))


def like_rate(text: str) -> float:
    """Occurrences of the word "like" per 100 whitespace-separated words (0 if empty)."""
    n = word_count(text)
    return 100.0 * like_count(text) / n if n else 0.0


VERIFIERS: dict[str, Callable[[str], float]] = {
    "word_count": lambda t: float(word_count(t)),
    "one_sentence_share": lambda t: float(sentence_count(t) == 1),
    "like_rate": like_rate,
}


def score(name: str, text: str) -> float:
    return VERIFIERS[name](text)
