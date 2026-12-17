"""Role-based access control and projection policies for the governed MCP proxy."""

from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from typing import Literal

from .tokens import TruncationMode


@dataclass(frozen=True)
class BinaryPolicy:
    """Controls how binary MCP payloads (images, audio, resource blobs) are handled for a role."""

    allow_binary: bool = False
    allowed_mime_types: tuple[str, ...] = ()
    mode: Literal["reference", "inline", "deny"] = "reference"

    def evaluate(self, mime_type: str) -> tuple[bool, str, str]:
        """Return (allowed, effective_mode, reason) for mime_type."""
        if not self.allow_binary or self.mode == "deny":
            return False, "deny", "binary content denied by role policy"
        if self.allowed_mime_types and not any(fnmatchcase(mime_type, pat) for pat in self.allowed_mime_types):
            return False, "deny", f"mime type {mime_type!r} not in allowed_mime_types"
        return True, self.mode, "allowed"


@dataclass(frozen=True)
class ToolFieldPolicy:
    """Per-tool projection, redaction, and free-text budgeting rules."""

    allowed_fields: tuple[str, ...] = ()
    optional_fields: tuple[str, ...] = ()
    denied_fields: tuple[str, ...] = ()
    allow_free_text: bool = True
    max_text_tokens: int | None = None
    max_list_items: int | None = None
    truncation_mode: TruncationMode = "head"


@dataclass(frozen=True)
class RolePolicy:
    """Complete governance policy for a single agent role."""

    role: str
    allowed_tools: tuple[str, ...] = ()
    denied_tools: tuple[str, ...] = ()
    tool_priority: tuple[str, ...] = ()
    field_policies: dict[str, ToolFieldPolicy] = field(default_factory=dict)
    default_denied_fields: tuple[str, ...] = ()
    binary: BinaryPolicy = field(default_factory=BinaryPolicy)
    allowed_resource_uris: tuple[str, ...] = ()
    denied_resource_uris: tuple[str, ...] = ()
    max_tokens: int = 4096
    tools_list_max_tokens: int | None = None
    passthrough_threshold_tokens: int = 48

    def can_call_tool(self, tool_name: str) -> tuple[bool, str]:
        """Check whether this role may call tool_name (deny takes precedence, fail-closed)."""
        for pat in self.denied_tools:
            if fnmatchcase(tool_name, pat):
                return False, f"tool {tool_name!r} matched denied_tools pattern {pat!r}"
        for pat in self.allowed_tools:
            if fnmatchcase(tool_name, pat):
                return True, f"tool {tool_name!r} matched allowed_tools pattern {pat!r}"
        return False, f"tool {tool_name!r} not in allowed_tools (fail-closed)"

    def can_read_resource(self, uri: str) -> tuple[bool, str]:
        """Check whether this role may read resource uri (deny takes precedence, fail-closed)."""
        for pat in self.denied_resource_uris:
            if fnmatchcase(uri, pat):
                return False, f"resource {uri!r} matched denied_resource_uris pattern {pat!r}"
        for pat in self.allowed_resource_uris:
            if fnmatchcase(uri, pat):
                return True, f"resource {uri!r} matched allowed_resource_uris pattern {pat!r}"
        return False, f"resource {uri!r} not in allowed_resource_uris (fail-closed)"

    def get_field_policy(self, tool_name: str) -> ToolFieldPolicy:
        """Return the most specific ToolFieldPolicy matching tool_name."""
        if tool_name in self.field_policies:
            return self.field_policies[tool_name]
        for pat, fp in self.field_policies.items():
            if fnmatchcase(tool_name, pat):
                return fp
        return ToolFieldPolicy()


class PolicyDeniedError(PermissionError):
    """Raised when an operation is blocked by GovernancePolicy."""


@dataclass
class GovernancePolicy:
    """Top-level registry of role policies. Unknown roles are denied fail-closed."""

    roles: dict[str, RolePolicy]
    fail_closed: bool = True

    def get_role(self, role: str) -> RolePolicy:
        if role not in self.roles:
            raise PolicyDeniedError(f"unknown role {role!r} (fail-closed)")
        return self.roles[role]

    def can_call_tool(self, role: str, tool_name: str) -> tuple[bool, str]:
        if role not in self.roles:
            return False, f"unknown role {role!r} (fail-closed)"
        return self.roles[role].can_call_tool(tool_name)

    def can_read_resource(self, role: str, uri: str) -> tuple[bool, str]:
        if role not in self.roles:
            return False, f"unknown role {role!r} (fail-closed)"
        return self.roles[role].can_read_resource(uri)
