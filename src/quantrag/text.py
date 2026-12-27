from __future__ import annotations

import re

_WORD = re.compile(r"[a-z]+|\d+(?:\.\d+)?")
_STOP_WORDS = frozenset(
    "a an and are as at be by can for from how in is it its of on or that the this to was what when where "
    "which who why with do does you i we if then than into used use using paper".split()
)
_SUFFIXES = ("ization", "ations", "ation", "ized", "ing", "ies", "ed", "es", "s")
_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")


def _stem(word: str) -> str:
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    text = text.lower().replace("-", " ").replace("_", " ")
    return [_stem(word) for word in _WORD.findall(text) if word not in _STOP_WORDS]


def count_tokens(text: str) -> int:
    return len(_TOKEN_PATTERN.findall(text))
