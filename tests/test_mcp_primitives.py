"""Unit tests for pure-Python cjson_context.mcp primitives and missing-extra behavior."""

from __future__ import annotations

import importlib
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

import cjson_context
from cjson_context.mcp.audit import AuditLog
from cjson_context.mcp.paths import (
    contains_forbidden_key,
    decode_from_cjson,
    encode_for_cjson,
    escape_key,
    parse_path,
    strip_denied_fields,
    translate_path_to_cjson,
    unescape_key,
)
from cjson_context.mcp.policy import (
    BinaryPolicy,
    GovernancePolicy,
    PolicyDeniedError,
    RolePolicy,
    ToolFieldPolicy,
)
from cjson_context.mcp.tokens import (
    canonical_json,
    count_tokens,
    truncate_text_to_tokens,
)


def test_core_import_has_no_mcp_dependency() -> None:
    assert cjson_context.__version__ == "0.2.0"
    assert hasattr(cjson_context, "ContextProjector")
    assert hasattr(cjson_context, "CJSONPipeline")


def test_missing_mcp_extra_raises_clear_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """When mcp is not installed, importing cjson_context.mcp fails with an actionable message."""
    saved: dict[str, object] = {}
    for mod_name in list(sys.modules):
        if mod_name == "mcp" or mod_name.startswith(("mcp.", "cjson_context.mcp.")) or mod_name == "cjson_context.mcp":
            saved[mod_name] = sys.modules.pop(mod_name)

    monkeypatch.setitem(sys.modules, "mcp", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "mcp.types", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "mcp.server", None)  # type: ignore[arg-type]

    try:
        with pytest.raises(ImportError) as exc_info:
            mod = importlib.import_module("cjson_context.mcp")
            _ = mod.GovernedMCPProxy
        assert 'pip install "cjson-context[mcp]"' in str(exc_info.value)
    finally:
        for mod_name in list(sys.modules):
            if mod_name == "cjson_context.mcp" or mod_name.startswith("cjson_context.mcp."):
                sys.modules.pop(mod_name, None)
        sys.modules.update(saved)  # type: ignore[arg-type]


def test_key_escaping_and_roundtrip_lists_and_dotted_keys() -> None:
    raw = {
        "files": {
            "README.md": {"status": "modified", "changes": 12},
            ".gitignore": {"status": "unchanged", "tilde~key": "v"},
        },
        "commits": [
            {"sha": "aaa111", "author": {"name": "Alice", "email": "alice@example.com"}},
            {"sha": "bbb222", "author": {"name": "Bob", "email": "bob@example.com"}},
        ],
    }
    assert unescape_key(escape_key("a.b~c")) == "a.b~c"
    encoded = encode_for_cjson(raw, wrap_root=False)
    assert "README~2Emd" in encoded["files"]
    assert "~2Egitignore" in encoded["files"]
    decoded = decode_from_cjson(encoded, unwrap_root=False)
    assert decoded == raw


def test_root_list_roundtrip() -> None:
    raw_list = [{"id": 1, "name": "one"}, {"id": 2, "name": "two"}]
    encoded = encode_for_cjson(raw_list, wrap_root=True)
    decoded = decode_from_cjson(encoded, unwrap_root=True)
    assert decoded == raw_list


def test_parse_path_translate_and_strip_denied_fields() -> None:
    assert parse_path('files["README.md"].status') == ["files", "README.md", "status"]
    assert parse_path("commits[*].sha") == ["commits", "*", "sha"]
    assert translate_path_to_cjson('files["README.md"].status') == "files.README~2Emd.status"
    assert translate_path_to_cjson("[*].id", root_wrapped=True) == "__root__.*.id"

    with pytest.raises(ValueError, match="Invalid path expression"):
        parse_path("files[unclosed")

    payload = {
        "customer": {"id": 1, "email": "secret@example.com", "iban": "FR761234"},
        "rows": [
            {"id": 1, "iban": "FR760001", "notes": "private"},
            {"id": 2, "iban": "FR760002", "notes": "also private"},
        ],
        "files": {".env": {"secret": "top"}, "README.md": {"ok": True}},
    }
    cleaned = strip_denied_fields(payload, ("**.iban", "**.email", "rows[*].notes", 'files[".env"]'))
    assert contains_forbidden_key(cleaned, {"iban", "email", "notes", ".env"}) == []
    assert cleaned["customer"] == {"id": 1}
    assert cleaned["rows"] == [{"id": 1}, {"id": 2}]
    assert cleaned["files"] == {"README.md": {"ok": True}}


def test_policy_fail_closed_and_deny_precedence() -> None:
    rp = RolePolicy(
        role="support",
        allowed_tools=("sql.*", "github.get_*"),
        denied_tools=("sql.write_*", "github.delete_*"),
        allowed_resource_uris=("docs://*",),
        denied_resource_uris=("docs://internal/*", "secret://*"),
        binary=BinaryPolicy(allow_binary=True, allowed_mime_types=("image/*",), mode="reference"),
    )
    gp = GovernancePolicy(roles={"support": rp})

    assert gp.can_call_tool("support", "sql.query_customers")[0] is True
    assert gp.can_call_tool("support", "sql.write_execute")[0] is False
    assert gp.can_call_tool("support", "billing.refund")[0] is False
    assert gp.can_call_tool("ghost", "sql.query_customers")[0] is False

    assert gp.can_read_resource("support", "docs://public/faq")[0] is True
    assert gp.can_read_resource("support", "docs://internal/keys")[0] is False
    assert gp.can_read_resource("support", "secret://db/creds")[0] is False
    assert gp.can_read_resource("ghost", "docs://public/faq")[0] is False

    with pytest.raises(PolicyDeniedError):
        gp.get_role("ghost")

    assert rp.binary.evaluate("image/png")[:2] == (True, "reference")
    assert rp.binary.evaluate("audio/wav")[0] is False
    assert ToolFieldPolicy().truncation_mode == "head"


def test_audit_log_hmac_chain_tamper_detection_and_threads() -> None:
    with pytest.raises(ValueError, match="at least 16 bytes"):
        AuditLog(hmac_key=b"too-short")

    log = AuditLog(hmac_key=b"0123456789abcdef0123456789abcdef")

    def worker(idx: int) -> None:
        log.record(
            role="analyst",
            operation="tools/call",
            target=f"sql.query_{idx}",
            decision="allow",
            reason="ok",
            raw_tokens=500,
            filtered_tokens=100,
            latency_ms=1.25,
        )

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(worker, range(40)))

    ok, msg = log.verify_chain()
    assert ok, msg
    assert len(log.entries) == 40

    # Tamper with an entry and verify detection
    tampered = replace(log._entries[10], decision="deny")
    log._entries[10] = tampered
    ok_after, reason = log.verify_chain()
    assert not ok_after
    assert "invalid HMAC" in reason


def test_truncate_head_and_tail_modes() -> None:
    lines = [f"2026-12-18T00:00:{i:02d}Z INFO worker step={i} payload=abcdef0123456789" for i in range(60)]
    lines.append("2026-12-18T00:01:00Z ERROR RuntimeError: database connection pool exhausted")
    log_text = "\n".join(lines)

    head_out, head_trunc = truncate_text_to_tokens(log_text, 120, mode="head")
    assert head_trunc is True
    assert count_tokens(head_out) <= 120
    assert "step=0" in head_out
    assert "[TRUNCATED:" in head_out

    tail_out, tail_trunc = truncate_text_to_tokens(log_text, 120, mode="tail")
    assert tail_trunc is True
    assert count_tokens(tail_out) <= 120
    assert "database connection pool exhausted" in tail_out
    assert "[TRUNCATED: kept last" in tail_out

    with pytest.raises(ValueError, match="head"):
        truncate_text_to_tokens(log_text, 120, mode="middle")  # type: ignore[arg-type]


def test_tokens_fallback_without_tiktoken(monkeypatch: pytest.MonkeyPatch) -> None:
    from cjson_context.mcp import tokens as tok_mod

    monkeypatch.setattr(tok_mod, "_get_tiktoken_encoding", lambda name="o200k_base": None)
    sample = "hello world " * 80
    assert tok_mod.count_tokens(sample) == len(sample.encode("utf-8"))

    head, was_trunc = tok_mod.truncate_text_to_tokens(sample, 100, mode="head")
    assert was_trunc is True
    assert len(head.encode("utf-8")) <= 100

    tail, was_trunc_t = tok_mod.truncate_text_to_tokens(sample + "END_MARKER", 100, mode="tail")
    assert was_trunc_t is True
    assert len(tail.encode("utf-8")) <= 100
    assert "END_MARKER" in tail
    assert canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'
