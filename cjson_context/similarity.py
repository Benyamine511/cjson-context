"""Deterministic lexical similarity backend (no third-party dependency).

One tokeniser is shared by the similarity engine and the evaluator:

* identifiers are split on ``snake_case``, ``kebab-case``, ``camelCase`` /
  ``PascalCase`` (acronym aware: ``HTTPServerError`` -> http, server, error),
  punctuation and underscores, then case-folded;
* basic English stop words are dropped;
* a light, deterministic suffix stemmer folds simple inflections
  (``-ies/-ied`` -> ``y``, ``-ing``, ``-ed``, ``-es``, ``-s``, final ``-e``).

Scores are lexical *containment* ratios, never presented as vector cosine.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Any

STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "via",
        "was",
        "were",
        "with",
        "all",
        "any",
        "each",
        "per",
        "than",
        "then",
        "there",
        "these",
        "those",
        "which",
    ]
)
MIN_PREFIX = 4
STEP_MATCH_THRESHOLD = 0.5
_CAMEL_1 = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_NUMBER = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?)(\s*%|\s+percent\b)?", re.IGNORECASE)
_SUFFIXES = (("ies", "y"), ("ied", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", ""))


@lru_cache(maxsize=8192)
def stem(word: str) -> str:
    for suffix, repl in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix == "s" and word.endswith("ss"):
                break
            word = word[: -len(suffix)] + repl
            break
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    return word


@lru_cache(maxsize=8192)
def _content_tokens(text: str) -> tuple[str, ...]:
    spaced = _CAMEL_2.sub(r"\1 \2", _CAMEL_1.sub(r"\1 \2", text))
    return tuple(stem(w) for w in _WORD.findall(spaced.casefold()) if w not in STOP_WORDS)


def content_tokens(text: object) -> list[str]:
    """Ordered content tokens of ``text`` (shared by engine and evaluator)."""
    return list(_content_tokens(str(text)))


def tokens_match(a: str, b: str) -> bool:
    if a == b:
        return True
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    return len(short) >= MIN_PREFIX and long_.startswith(short)


def containment(query: list[str] | set[str], pool: set[str]) -> float:
    """Fraction of query tokens matched (exact or shared >=4-char prefix) in pool."""
    q = set(query)
    if not q:
        return 0.0
    return sum(1 for t in q if t in pool or any(tokens_match(t, p) for p in pool)) / len(q)


def numbers_in(text: str) -> list[float]:
    out: list[float] = []
    for num, percent in _NUMBER.findall(text):
        value = float(num)
        out.append(value)
        if percent:
            out.append(value / 100.0)
    return out


def value_mentioned(value: Any, text: str, pool: set[str]) -> bool:
    """True if a scalar field value is literally present in the reasoning text."""
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, (int, float)):
        return any(math.isclose(float(value), n, rel_tol=0.0, abs_tol=1e-9) for n in numbers_in(text))
    if isinstance(value, str):
        toks = content_tokens(value)
        return bool(toks) and containment(toks, pool) == 1.0
    return False


def field_grounding(
    data_fields: dict[str, Any],
    reasoning_steps: list[str],
    name_score: Any,
    field_threshold: float,
    threshold: float,
) -> tuple[bool, list[dict[str, Any]], float]:
    """Shared grounding cross-check.

    A field is *grounded* when its name scores >= ``field_threshold`` against
    the reasoning or its scalar value is literally mentioned. The hop passes
    when the grounded fraction is >= ``threshold``. No data or no reasoning:
    nothing to cross-check (vacuous pass, as in 5.2).
    """
    if not data_fields or not reasoning_steps:
        return True, [], 1.0
    text = " ".join(reasoning_steps)
    pool = set(content_tokens(text))
    ungrounded: list[dict[str, Any]] = []
    grounded = 0
    for name, value in data_fields.items():
        score = float(name_score(name, reasoning_steps, pool))
        if score >= field_threshold or value_mentioned(value, text, pool):
            grounded += 1
        else:
            ungrounded.append({"field": name, "similarity": round(score, 3)})
    coverage = grounded / len(data_fields)
    passed = coverage >= threshold
    return passed, ([] if passed else ungrounded), coverage


class LexicalSimilarity:
    """Deterministic backend; same interface as :class:`EmbeddingEngine`."""

    backend = "lexical"

    def best_similarity(self, query: str, candidates: list[str]) -> float:
        q = content_tokens(query)
        if not q or not candidates:
            return 0.0
        return max(containment(q, set(content_tokens(c))) for c in candidates)

    def coverage_score(self, expected: list[str], actual: list[str]) -> tuple[float, list[dict[str, Any]]]:
        if not expected:
            return 1.0, []
        if not actual:
            return 0.0, [{"expected": e, "best_sim": 0.0, "matched": False} for e in expected]
        matches: list[dict[str, Any]] = []
        sims: list[float] = []
        for exp in expected:
            best = self.best_similarity(exp, actual)
            sims.append(best)
            matches.append({"expected": exp, "best_sim": round(best, 3), "matched": best >= STEP_MATCH_THRESHOLD})
        return sum(sims) / len(sims), matches

    def cross_check(
        self, data_fields: dict[str, Any], reasoning_steps: list[str], threshold: float = 0.25
    ) -> tuple[bool, list[dict[str, Any]], float]:
        def name_score(name: str, _steps: list[str], pool: set[str]) -> float:
            return containment(content_tokens(name), pool)

        # any matched name token grounds the field (field_threshold just above 0)
        return field_grounding(data_fields, reasoning_steps, name_score, 1e-9, threshold)
