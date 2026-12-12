"""Tests for tokenizer-aware exact measurement and lossless candidate selection."""

import sys
import types

import pytest

from cjson_context.token_optimizer import (
    SUPPORTED_ENCODINGS,
    TokenCostOptimizer,
    TokenizerUnavailableError,
)


class FakeEncoding:
    def encode(self, text, disallowed_special=()):
        # Deterministic test tokenizer: count UTF-8 bytes as tokens.
        return list(text.encode("utf-8"))


def fake_tiktoken():
    return types.SimpleNamespace(get_encoding=lambda name: FakeEncoding())


def test_optimizer_selects_a_lossless_candidate(monkeypatch):
    monkeypatch.setitem(sys.modules, "tiktoken", fake_tiktoken())
    optimizer = TokenCostOptimizer(("cl100k_base",))
    value = {"z": "é", "a": [1, True, None]}
    candidates = optimizer.candidates(value)
    result = optimizer.optimize(value, "cl100k_base")
    assert result.selected in candidates
    import json

    assert json.loads(result.selected.text) == value
    assert result.selected.tokens_for("cl100k_base") == min(c.tokens_for("cl100k_base") for c in candidates)


def test_measurement_reports_bytes_and_exact_token_count(monkeypatch):
    monkeypatch.setitem(sys.modules, "tiktoken", fake_tiktoken())
    optimizer = TokenCostOptimizer(("o200k_base",))
    measured = optimizer.measure("é")
    assert measured[0].utf8_bytes == 2
    assert measured[0].tokens == 2


def test_unknown_encoding_rejected(monkeypatch):
    monkeypatch.setitem(sys.modules, "tiktoken", fake_tiktoken())
    with pytest.raises(ValueError):
        TokenCostOptimizer(("not-a-real-encoding",))


def test_missing_tiktoken_has_actionable_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    with pytest.raises(TokenizerUnavailableError, match="pip install"):
        TokenCostOptimizer(SUPPORTED_ENCODINGS)


def test_optimize_frame_requires_compact_protocol_object(monkeypatch):
    monkeypatch.setitem(sys.modules, "tiktoken", fake_tiktoken())
    optimizer = TokenCostOptimizer(("cl100k_base",))

    class Frame:
        def to_compact(self):
            return ["P", 2, [{"v": 1}, ["old"]]]

    result = optimizer.optimize_frame(Frame(), "cl100k_base")
    assert result.selected.text.startswith("[")
    with pytest.raises(TypeError):
        optimizer.optimize_frame(object(), "cl100k_base")


def test_short_object_envelope_decodes_identically():
    import json

    from cjson_context import CJSONFrame, CompactFrameDecoder, DataFrame, FrameType, ReasoningFrame
    from cjson_context.auth import session_tag

    frame = CJSONFrame(
        DataFrame(FrameType.I_FRAME, 1, "sess", {"answer": 42}),
        ReasoningFrame(
            seq=1, session_id="sess", new_steps=["computed"], confidence=0.8, sources_added=["db"], is_snapshot=True
        ),
        ["STABLE"],
        session_tag=session_tag("sess"),
    )
    positional = frame.to_compact()
    short_object = {"d": positional[0], "r": positional[1], "c": positional[2], "s": positional[3]}
    left = CompactFrameDecoder("sess").apply(positional)
    right = CompactFrameDecoder("sess").apply_json(json.dumps(short_object))
    assert left == right
    assert right["state"] == {"answer": 42}
    assert right["steps"] == ["computed"]
