"""JSON path encoding, list/dotted-key translation, and deterministic field redaction."""

from __future__ import annotations

import re
from typing import Any

LIST_MARKER = "__cjson_list__"
ROOT_KEY = "__root__"

_INDEX_RE = re.compile(r"i\d{5}")

# Tokenize path expressions like:
#   commits[*].sha
#   files["README.md"].status
#   files['.gitignore'].patch
#   **.iban
#   [*].commit.author.name
_TOKEN_RE = re.compile(
    r"""
    \*\*                      # recursive wildcard **
    |\[\*\]                  # list wildcard [*]
    |\["([^"]+)"\]            # double-quoted key ["README.md"]
    |\['([^']+)'\]            # single-quoted key ['.gitignore']
    |\.                        # dot separator
    |([^.\[\]]+)              # bare key or *
    """,
    re.VERBOSE,
)


def escape_key(key: str) -> str:
    """Escape dots and tildes so any JSON key is safe for cjson-context dot paths."""
    return key.replace("~", "~7E").replace(".", "~2E")


def unescape_key(key: str) -> str:
    """Reverse escape_key."""
    return key.replace("~2E", ".").replace("~7E", "~")


def encode_for_cjson(value: Any, *, wrap_root: bool = True) -> Any:
    """Convert arbitrary JSON (lists, dotted keys, root lists) into cjson-context compatible dicts."""
    if isinstance(value, dict):
        return {escape_key(str(k)): encode_for_cjson(v, wrap_root=False) for k, v in value.items()}
    if isinstance(value, list):
        encoded: dict[str, Any] = {LIST_MARKER: True}
        for i, item in enumerate(value):
            encoded[f"i{i:05d}"] = encode_for_cjson(item, wrap_root=False)
        if wrap_root:
            return {ROOT_KEY: encoded}
        return encoded
    if wrap_root:
        return {ROOT_KEY: value}
    return value


def decode_from_cjson(value: Any, *, unwrap_root: bool = True) -> Any:
    """Reconstruct native JSON (lists and dotted keys) from a cjson-context projected dict."""
    if unwrap_root and isinstance(value, dict) and set(value.keys()) == {ROOT_KEY}:
        return decode_from_cjson(value[ROOT_KEY], unwrap_root=False)
    if isinstance(value, dict):
        keys = [k for k in value if k != LIST_MARKER]
        is_list = LIST_MARKER in value or (len(keys) > 0 and all(_INDEX_RE.fullmatch(k) for k in keys))
        if is_list:
            ordered = sorted(keys, key=lambda k: int(k[1:]) if _INDEX_RE.fullmatch(k) else 10**9)
            return [decode_from_cjson(value[k], unwrap_root=False) for k in ordered]
        return {unescape_key(k): decode_from_cjson(v, unwrap_root=False) for k, v in value.items()}
    if isinstance(value, list):
        return [decode_from_cjson(item, unwrap_root=False) for item in value]
    return value


def parse_path(expr: str) -> list[str]:
    """Parse a path expression into normalized segments: '**', '*', or literal key."""
    segments: list[str] = []
    pos = 0
    s = expr.strip()
    while pos < len(s):
        m = _TOKEN_RE.match(s, pos)
        if not m:
            raise ValueError(f"Invalid path expression {expr!r} at pos {pos}")
        pos = m.end()
        tok = m.group(0)
        if tok == ".":
            continue
        if tok == "[*]":
            segments.append("*")
        elif m.group(1) is not None:
            segments.append(m.group(1))
        elif m.group(2) is not None:
            segments.append(m.group(2))
        else:
            segments.append(tok)
    return segments


def translate_path_to_cjson(expr: str, *, root_wrapped: bool = False) -> str:
    """Translate a policy path expression into a cjson-context dot path."""
    segs = parse_path(expr)
    out: list[str] = [ROOT_KEY] if root_wrapped else []
    for seg in segs:
        if seg in ("*", "**"):
            out.append("*")
        else:
            out.append(escape_key(seg))
    return ".".join(out)


def _strip_segments(node: Any, segs: list[str]) -> Any:
    if not segs:
        return node
    head, rest = segs[0], segs[1:]

    if head == "**":
        if rest:
            node = _strip_segments(node, rest)
        if isinstance(node, dict):
            return {k: _strip_segments(v, segs) for k, v in node.items()}
        if isinstance(node, list):
            return [_strip_segments(item, segs) for item in node]
        return node

    if isinstance(node, list):
        if head == "*":
            if not rest:
                return []
            return [_strip_segments(item, rest) for item in node]
        return node

    if isinstance(node, dict):
        if head == "*":
            if not rest:
                return {}
            return {k: _strip_segments(v, rest) for k, v in node.items()}
        if head in node:
            if not rest:
                return {k: v for k, v in node.items() if k != head}
            new_dict = dict(node)
            new_dict[head] = _strip_segments(node[head], rest)
            return new_dict
        return node

    return node


def strip_denied_fields(data: Any, denied_paths: tuple[str, ...] | list[str]) -> Any:
    """Deterministically remove all denied paths from a native JSON structure."""
    current = data
    for expr in denied_paths:
        segs = parse_path(expr)
        current = _strip_segments(current, segs)
    return current


def contains_forbidden_key(data: Any, forbidden_keys: set[str]) -> list[str]:
    """Audit helper: find any occurrence of forbidden key names anywhere in nested JSON."""
    found: list[str] = []

    def walk(node: Any, prefix: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                path = f"{prefix}.{k}" if prefix else k
                if k in forbidden_keys:
                    found.append(path)
                walk(v, path)
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                walk(item, f"{prefix}[{idx}]")

    walk(data, "")
    return found
