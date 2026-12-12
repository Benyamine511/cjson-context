"""Tokenizer-aware measurement and serialization selection for CJSON.

This module is optional: install ``cjson-context[tokenizer]`` to enable tiktoken.
It never estimates tokens from bytes or characters. Counts are exact for the
selected tokenizer and exact input string.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

SUPPORTED_ENCODINGS = ("cl100k_base", "o200k_base")


class TokenizerUnavailableError(RuntimeError):
    """Raised when exact token measurement is requested without tiktoken."""


@dataclass(frozen=True)
class TokenMeasurement:
    encoding: str
    tokens: int
    utf8_bytes: int


@dataclass(frozen=True)
class SerializationCandidate:
    name: str
    text: str
    measurements: tuple[TokenMeasurement, ...]

    def tokens_for(self, encoding: str) -> int:
        for item in self.measurements:
            if item.encoding == encoding:
                return item.tokens
        raise KeyError(f"No measurement for encoding {encoding!r}")


@dataclass(frozen=True)
class OptimizationResult:
    selected: SerializationCandidate
    candidates: tuple[SerializationCandidate, ...]
    objective: str


class TokenCostOptimizer:
    """Measure exact tokenizer cost and choose the cheapest equivalent JSON form.

    The optimizer compares lossless serializations only. It does not silently
    drop fields, truncate reasoning, or alter protocol semantics. The current
    wire protocol is positional already; this optimizer chooses among JSON
    escaping/key-order variants for that exact wire object.
    """

    def __init__(self, encodings: Iterable[str] = SUPPORTED_ENCODINGS):
        names = tuple(dict.fromkeys(encodings))
        if not names:
            raise ValueError("At least one tokenizer encoding is required")
        unknown = set(names) - set(SUPPORTED_ENCODINGS)
        if unknown:
            raise ValueError(f"Unsupported encoding(s): {sorted(unknown)}")
        try:
            import tiktoken
        except ImportError as exc:
            raise TokenizerUnavailableError(
                "Exact token counts require tiktoken. Install with: pip install 'cjson-context[tokenizer]'"
            ) from exc
        self._encodings = {name: tiktoken.get_encoding(name) for name in names}

    @property
    def encoding_names(self) -> tuple[str, ...]:
        return tuple(self._encodings)

    def measure(self, text: str) -> tuple[TokenMeasurement, ...]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        raw_size = len(text.encode("utf-8"))
        return tuple(
            TokenMeasurement(name, len(encoding.encode(text, disallowed_special=())), raw_size)
            for name, encoding in self._encodings.items()
        )

    def candidates(self, value: Any) -> tuple[SerializationCandidate, ...]:
        # A CJSONFrame has two decoder-supported, semantically equivalent wire
        # envelopes: positional array and short-key object. Plain JSON values
        # are measured as-is. Only lossless JSON representations are compared.
        representations: tuple[tuple[str, Any], ...]
        to_compact = getattr(value, "to_compact", None)
        if callable(to_compact):
            compact = to_compact()
            if not isinstance(compact, list) or len(compact) not in (3, 4, 5):
                raise ValueError("CJSONFrame.to_compact() must return [data, reasoning, signals(, session_tag(, mac))]")
            short: dict[str, Any] = dict(zip(("d", "r", "c", "s", "m"), compact))
            representations = (("positional", compact), ("short_object", short))
        else:
            representations = (("json_value", value),)

        specs: tuple[tuple[str, dict[str, Any]], ...] = (
            ("unicode", {"separators": (",", ":"), "ensure_ascii": False}),
            ("ascii", {"separators": (",", ":"), "ensure_ascii": True}),
            ("sorted_unicode", {"separators": (",", ":"), "ensure_ascii": False, "sort_keys": True}),
            ("sorted_ascii", {"separators": (",", ":"), "ensure_ascii": True, "sort_keys": True}),
        )
        seen: set[str] = set()
        out = []
        for representation_name, payload in representations:
            for serialization_name, kwargs in specs:
                text = json.dumps(payload, allow_nan=False, **kwargs)
                if text in seen:
                    continue
                seen.add(text)
                name = f"{representation_name}_{serialization_name}"
                out.append(SerializationCandidate(name, text, self.measure(text)))
        return tuple(out)

    def optimize(self, value: Any, encoding: str) -> OptimizationResult:
        if encoding not in self._encodings:
            raise ValueError(f"Encoding {encoding!r} was not initialized")
        candidates = self.candidates(value)
        selected = min(candidates, key=lambda c: (c.tokens_for(encoding), len(c.text.encode("utf-8")), c.name))
        return OptimizationResult(selected, candidates, f"minimum exact tokens for {encoding}")

    def optimize_frame(self, frame: Any, encoding: str) -> OptimizationResult:
        """Optimize the JSON serialization of a CJSONFrame without changing its wire schema."""
        if not hasattr(frame, "to_compact"):
            raise TypeError("frame must expose to_compact()")
        return self.optimize(frame, encoding)

    def compare_texts(self, baseline: str, candidate: str) -> dict[str, dict[str, float | int]]:
        base = {m.encoding: m for m in self.measure(baseline)}
        cand = {m.encoding: m for m in self.measure(candidate)}
        result = {}
        for name in self._encodings:
            b, c = base[name].tokens, cand[name].tokens
            result[name] = {
                "baseline_tokens": b,
                "candidate_tokens": c,
                "tokens_saved": b - c,
                "savings_pct": round((1 - c / max(b, 1)) * 100, 2),
                "baseline_bytes": base[name].utf8_bytes,
                "candidate_bytes": cand[name].utf8_bytes,
            }
        return result
