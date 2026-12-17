"""Governed MCP proxy and universal response normalizer (optional cjson-context[mcp] extra)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .audit import AuditEntry, AuditLog
from .paths import (
    contains_forbidden_key,
    decode_from_cjson,
    encode_for_cjson,
    escape_key,
    parse_path,
    strip_denied_fields,
    translate_path_to_cjson,
    unescape_key,
)
from .policy import (
    BinaryPolicy,
    GovernancePolicy,
    PolicyDeniedError,
    RolePolicy,
    ToolFieldPolicy,
)
from .tokens import (
    DEFAULT_ENCODING,
    TruncationMode,
    canonical_json,
    count_json_tokens,
    count_mcp_model_tokens,
    count_tokens,
    truncate_text_to_tokens,
)

if TYPE_CHECKING:
    from .normalizer import (
        CALL_TOOL_ENVELOPE_RESERVE,
        LIST_TOOLS_ENVELOPE_RESERVE,
        BlobRecord,
        BlobStore,
        UniversalMCPNormalizer,
    )
    from .proxy import GovernedMCPProxy

_MCP_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CALL_TOOL_ENVELOPE_RESERVE": (".normalizer", "CALL_TOOL_ENVELOPE_RESERVE"),
    "LIST_TOOLS_ENVELOPE_RESERVE": (".normalizer", "LIST_TOOLS_ENVELOPE_RESERVE"),
    "BlobRecord": (".normalizer", "BlobRecord"),
    "BlobStore": (".normalizer", "BlobStore"),
    "UniversalMCPNormalizer": (".normalizer", "UniversalMCPNormalizer"),
    "GovernedMCPProxy": (".proxy", "GovernedMCPProxy"),
}


def __getattr__(name: str) -> Any:
    target = _MCP_LAZY_EXPORTS.get(name)
    if target is not None:
        from importlib import import_module

        mod_name, attr_name = target
        mod = import_module(mod_name, __name__)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CALL_TOOL_ENVELOPE_RESERVE",
    "DEFAULT_ENCODING",
    "LIST_TOOLS_ENVELOPE_RESERVE",
    "AuditEntry",
    "AuditLog",
    "BinaryPolicy",
    "BlobRecord",
    "BlobStore",
    "GovernancePolicy",
    "GovernedMCPProxy",
    "PolicyDeniedError",
    "RolePolicy",
    "ToolFieldPolicy",
    "TruncationMode",
    "UniversalMCPNormalizer",
    "canonical_json",
    "contains_forbidden_key",
    "count_json_tokens",
    "count_mcp_model_tokens",
    "count_tokens",
    "decode_from_cjson",
    "encode_for_cjson",
    "escape_key",
    "parse_path",
    "strip_denied_fields",
    "translate_path_to_cjson",
    "truncate_text_to_tokens",
    "unescape_key",
]
