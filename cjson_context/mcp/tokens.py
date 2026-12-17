"""Token counting, canonical JSON, and head/tail truncation helpers for MCP governance.

Uses tiktoken for exact BPE counts when installed (cjson-context[tokenizer]),
and falls back deterministically to the UTF-8 byte upper bound (1 token per byte,
matching cjson_context.projection.estimate_tokens) when tiktoken is absent.
"""

from __future__ import annotations

import json
import threading
from typing import Any, Literal

DEFAULT_ENCODING = "o200k_base"
TruncationMode = Literal["head", "tail"]

_ENCODINGS: dict[str, Any] = {}
_ENC_LOCK = threading.Lock()


def _get_tiktoken_encoding(name: str = DEFAULT_ENCODING) -> Any | None:
    """Return a cached tiktoken.Encoding, or None if tiktoken is unavailable."""
    with _ENC_LOCK:
        if name in _ENCODINGS:
            return _ENCODINGS[name]
        try:
            import tiktoken

            enc: Any = tiktoken.get_encoding(name)
        except (ImportError, KeyError, ValueError, OSError):
            enc = None
        _ENCODINGS[name] = enc
        return enc


def count_tokens(text: str, encoding: str = DEFAULT_ENCODING) -> int:
    """Count tokens using tiktoken if available, else UTF-8 byte upper bound."""
    if not text:
        return 0
    enc = _get_tiktoken_encoding(encoding)
    if enc is not None:
        return len(enc.encode(text))
    return len(text.encode("utf-8"))


def canonical_json(obj: Any) -> str:
    """Serialize obj to deterministic compact JSON."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True, default=str)


def count_json_tokens(obj: Any, encoding: str = DEFAULT_ENCODING) -> int:
    """Count tokens in the canonical JSON representation of obj."""
    return count_tokens(canonical_json(obj), encoding=encoding)


def count_mcp_model_tokens(model: Any, encoding: str = DEFAULT_ENCODING) -> int:
    """Measure exact wire tokens of an MCP Pydantic result model."""
    dumped = model.model_dump(mode="json", by_alias=True, exclude_none=True)
    return count_json_tokens(dumped, encoding=encoding)


def _truncate_utf8_bytes(data: bytes, max_bytes: int, mode: TruncationMode) -> str:
    if max_bytes <= 0:
        return ""
    sliced = data[:max_bytes] if mode == "head" else data[-max_bytes:]
    return sliced.decode("utf-8", errors="ignore")


def truncate_text_to_tokens(
    text: str,
    max_tokens: int,
    encoding: str = DEFAULT_ENCODING,
    *,
    mode: TruncationMode = "head",
    suffix_template: str | None = None,
) -> tuple[str, bool]:
    """Truncate text cleanly so the result fits strictly within max_tokens.

    Args:
        text: Input text.
        max_tokens: Strict token budget for the returned string.
        encoding: Tiktoken encoding name (used when tiktoken is installed).
        mode: "head" keeps the beginning of text (default); "tail" keeps
            the end (useful for server logs and stack traces).
        suffix_template: Optional marker template with {kept} and {total}.

    Returns:
        (result_text, was_truncated).
    """
    if mode not in ("head", "tail"):
        raise ValueError(f"truncation mode must be 'head' or 'tail', got {mode!r}")
    if max_tokens <= 0:
        return "", bool(text)
    if not text:
        return "", False

    template = suffix_template
    if template is None:
        if mode == "tail":
            template = "[TRUNCATED: kept last {kept}/{total} tokens under role budget]\n"
        else:
            template = "\n[TRUNCATED: kept {kept}/{total} tokens under role budget]"

    enc = _get_tiktoken_encoding(encoding)
    if enc is not None:
        toks: list[int] = enc.encode(text)
        total = len(toks)
        if total <= max_tokens:
            return text, False

        probe_marker = template.format(kept=max_tokens, total=total)
        marker_len = len(enc.encode(probe_marker))
        keep = max(0, max_tokens - marker_len)
        if keep == 0:
            raw_slice = toks[:max_tokens] if mode == "head" else toks[-max_tokens:]
            return str(enc.decode(raw_slice)), True

        while keep > 0:
            kept_slice = toks[:keep] if mode == "head" else toks[-keep:]
            kept_text = str(enc.decode(kept_slice))
            marker = template.format(kept=keep, total=total)
            result = (kept_text + marker) if mode == "head" else (marker + kept_text)
            if len(enc.encode(result)) <= max_tokens:
                return result, True
            keep = max(0, keep - 4)

        raw_slice = toks[:max_tokens] if mode == "head" else toks[-max_tokens:]
        return str(enc.decode(raw_slice)), True

    # Fallback without tiktoken: deterministic UTF-8 byte upper bound
    raw_bytes = text.encode("utf-8")
    total_bytes = len(raw_bytes)
    if total_bytes <= max_tokens:
        return text, False

    probe_marker = template.format(kept=max_tokens, total=total_bytes)
    marker_bytes = len(probe_marker.encode("utf-8"))
    keep_bytes = max(0, max_tokens - marker_bytes)
    if keep_bytes == 0:
        return _truncate_utf8_bytes(raw_bytes, max_tokens, mode), True

    while keep_bytes > 0:
        kept_text = _truncate_utf8_bytes(raw_bytes, keep_bytes, mode)
        kept_len = len(kept_text.encode("utf-8"))
        marker = template.format(kept=kept_len, total=total_bytes)
        result = (kept_text + marker) if mode == "head" else (marker + kept_text)
        if len(result.encode("utf-8")) <= max_tokens:
            return result, True
        keep_bytes = max(0, keep_bytes - 4)

    return _truncate_utf8_bytes(raw_bytes, max_tokens, mode), True
