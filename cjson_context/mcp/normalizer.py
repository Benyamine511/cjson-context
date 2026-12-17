"""Universal MCP response normalizer backed by cjson-context projection and role policies."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
import threading
from dataclasses import dataclass, field
from typing import Any

try:
    from mcp import types
except ImportError as exc:
    raise ImportError(
        'The MCP governed proxy requires the optional "mcp" extra. Install it with: pip install "cjson-context[mcp]"'
    ) from exc

from cjson_context import ContextProjector, ContextSpec, DeltaEncoder, StateStore

from .paths import (
    ROOT_KEY,
    decode_from_cjson,
    encode_for_cjson,
    escape_key,
    strip_denied_fields,
    translate_path_to_cjson,
)
from .policy import RolePolicy, ToolFieldPolicy
from .tokens import (
    DEFAULT_ENCODING,
    TruncationMode,
    canonical_json,
    count_json_tokens,
    count_mcp_model_tokens,
    count_tokens,
    truncate_text_to_tokens,
)

# Wire metadata overhead reserved for MCP CallToolResult / ListToolsResult JSON envelopes
CALL_TOOL_ENVELOPE_RESERVE = 24
LIST_TOOLS_ENVELOPE_RESERVE = 36

_MCP_SERVER_META_PROBE = (
    '{"_meta":{"io.modelcontextprotocol/serverInfo":{"name":"cjson-mcp-proxy:default-role","version":"0.0.0"}}}'
)


def _envelope_reserve(base_tokens: int, encoding: str) -> int:
    """Compute wire envelope reserve in the active tokenizer's unit (BPE tokens or UTF-8 bytes)."""
    return max(base_tokens, count_tokens(_MCP_SERVER_META_PROBE, encoding) + 16)


@dataclass(frozen=True)
class BlobRecord:
    """Metadata for a binary payload stored out-of-band."""

    sha256: str
    mime_type: str
    size_bytes: int
    kind: str


class BlobStore:
    """Thread-safe out-of-band storage for binary blobs referenced by SHA-256."""

    def __init__(self) -> None:
        self._blobs: dict[str, tuple[BlobRecord, bytes]] = {}
        self._lock = threading.Lock()

    def put(self, raw_bytes: bytes, mime_type: str, kind: str) -> BlobRecord:
        digest = hashlib.sha256(raw_bytes).hexdigest()
        rec = BlobRecord(sha256=digest, mime_type=mime_type, size_bytes=len(raw_bytes), kind=kind)
        with self._lock:
            self._blobs[digest] = (rec, raw_bytes)
        return rec

    def get(self, sha256: str) -> tuple[BlobRecord, bytes] | None:
        with self._lock:
            return self._blobs.get(sha256)


def _decode_b64_safe(data: str) -> bytes:
    try:
        return base64.b64decode(data, validate=False)
    except (binascii.Error, ValueError):
        return data.encode("utf-8", errors="replace")


def _detect_text_kind(text: str) -> str:
    stripped = text.lstrip()
    if stripped.startswith(("{", "[")):
        return "malformed_json"
    if re.search(r"<(html|head|body|div|p|table|script|style)\b", stripped[:500], re.IGNORECASE):
        return "html"
    if re.search(
        r"(Traceback \(most recent call last\)|\bERROR\b|\bWARN\b|\bINFO\b.*\d{4}-\d{2}-\d{2})",
        text[:1000],
    ):
        return "logs"
    if re.search(r"^#{1,6}\s+", stripped, re.MULTILINE):
        return "markdown"
    return "text"


def _clean_html_to_text(html: str) -> str:
    cleaned = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", html, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _cap_lists(node: Any, max_items: int) -> Any:
    if isinstance(node, list):
        return [_cap_lists(x, max_items) for x in node[:max_items]]
    if isinstance(node, dict):
        return {k: _cap_lists(v, max_items) for k, v in node.items()}
    return node


def _shrink_dict_to_budget(data: dict[str, Any], max_tokens: int, encoding: str) -> dict[str, Any]:
    out = dict(data)
    for k, v in list(out.items()):
        if count_json_tokens(out, encoding) <= max_tokens:
            return out
        if isinstance(v, list) and len(v) > 1:
            lo, hi = 0, len(v)
            best_len = 0
            while lo <= hi:
                mid = (lo + hi) // 2
                out[k] = v[:mid]
                if count_json_tokens(out, encoding) <= max_tokens:
                    best_len = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            out[k] = v[:best_len]
    if count_json_tokens(out, encoding) > max_tokens:
        for k, v in list(out.items()):
            if isinstance(v, str) and count_tokens(v, encoding) > 64:
                out[k], _ = truncate_text_to_tokens(v, max(32, max_tokens // 4), encoding=encoding)
            if count_json_tokens(out, encoding) <= max_tokens:
                return out
    return out


def _enforce_json_token_budget(
    data: Any,
    max_tokens: int,
    encoding: str = DEFAULT_ENCODING,
    max_list_items: int | None = None,
) -> Any:
    """Guarantee that a projected JSON value fits strictly within max_tokens."""
    if max_list_items is not None:
        data = _cap_lists(data, max_list_items)
    if count_json_tokens(data, encoding) <= max_tokens:
        return data

    if isinstance(data, list) and data:
        lo, hi = 0, len(data)
        best: list[Any] = []
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = data[:mid]
            if count_json_tokens(candidate, encoding) <= max_tokens:
                best = candidate
                lo = mid + 1
            else:
                hi = mid - 1
        if best:
            return best

    if isinstance(data, dict):
        shrunk = _shrink_dict_to_budget(data, max_tokens, encoding)
        if count_json_tokens(shrunk, encoding) <= max_tokens:
            return shrunk

    raw_s = canonical_json(data)
    trunc, _ = truncate_text_to_tokens(raw_s, max(16, max_tokens - 16), encoding=encoding)
    return {"_truncated": True, "preview": trunc}


@dataclass
class RoleSessionState:
    """Per-role cjson-context state store and projector."""

    store: StateStore = field(default_factory=lambda: StateStore("default"))
    projector: ContextProjector = field(default_factory=ContextProjector)
    seq: int = 0
    last_states: dict[str, dict[str, Any]] = field(default_factory=dict)
    delta_count: int = 0


class UniversalMCPNormalizer:
    """Normalizes any MCP response through cjson-context projection and role governance policies."""

    def __init__(self, encoding: str = DEFAULT_ENCODING) -> None:
        self.encoding = encoding
        self.blob_store = BlobStore()
        self._sessions: dict[str, RoleSessionState] = {}

    def _session(self, role: str) -> RoleSessionState:
        if role not in self._sessions:
            self._sessions[role] = RoleSessionState(store=StateStore(f"mcp-role-{role}"))
        return self._sessions[role]

    def _project_json_with_cjson(
        self,
        *,
        role: str,
        tool_name: str,
        data: Any,
        role_policy: RolePolicy,
        field_policy: ToolFieldPolicy,
        budget_tokens: int,
    ) -> tuple[Any, bool]:
        """Project structured JSON via cjson-context. Returns (projected_data, used_passthrough)."""
        combined_denied = tuple(role_policy.default_denied_fields) + tuple(field_policy.denied_fields)

        raw_toks = count_json_tokens(data, self.encoding)
        if (
            raw_toks <= role_policy.passthrough_threshold_tokens
            and not field_policy.allowed_fields
            and not field_policy.optional_fields
        ):
            cleaned = strip_denied_fields(data, combined_denied) if combined_denied else data
            return cleaned, True

        pre_cleaned = strip_denied_fields(data, combined_denied) if combined_denied else data
        root_wrapped = not isinstance(pre_cleaned, dict)
        encoded = encode_for_cjson(pre_cleaned, wrap_root=root_wrapped)

        sess = self._session(role)
        state_key = escape_key(tool_name)
        prev_full = sess.store.get_state() if sess.store.initialized else {}
        new_full = {**prev_full, state_key: encoded}
        delta = DeltaEncoder.encode(prev_full, new_full)
        sess.seq += 1
        if sess.seq > 1 and delta:
            sess.delta_count += 1
        sess.last_states[state_key] = encoded
        sess.store.commit_patch(delta, seq=sess.seq, as_i_frame=(sess.seq == 1))

        if field_policy.allowed_fields or field_policy.optional_fields:
            req_paths = tuple(
                translate_path_to_cjson(p, root_wrapped=root_wrapped) for p in field_policy.allowed_fields
            )
            opt_paths = tuple(
                translate_path_to_cjson(p, root_wrapped=root_wrapped) for p in field_policy.optional_fields
            )
        else:
            req_paths = (ROOT_KEY,) if root_wrapped else tuple(encoded.keys())
            opt_paths = ()

        spec = ContextSpec(
            role=role,
            required_paths=req_paths,
            optional_paths=opt_paths,
            max_tokens=budget_tokens,
            strict_required=False,
            tokenizer_encoding=self.encoding,
        )
        try:
            projected_ctx = sess.projector.project(encoded, spec, seq=sess.seq)
        except ValueError:
            fallback_spec = ContextSpec(
                role=role,
                required_paths=req_paths,
                optional_paths=(),
                max_tokens=None,
                strict_required=False,
                tokenizer_encoding=self.encoding,
            )
            projected_ctx = sess.projector.project(encoded, fallback_spec, seq=sess.seq)
        decoded = decode_from_cjson(projected_ctx.data, unwrap_root=root_wrapped)

        if combined_denied:
            decoded = strip_denied_fields(decoded, combined_denied)

        decoded = _enforce_json_token_budget(
            decoded,
            max_tokens=budget_tokens,
            encoding=self.encoding,
            max_list_items=field_policy.max_list_items,
        )
        return decoded, False

    def _normalize_binary(
        self,
        *,
        kind: str,
        mime_type: str,
        b64_data: str,
        role_policy: RolePolicy,
    ) -> types.TextContent | types.ImageContent | types.AudioContent:
        allowed, mode, reason = role_policy.binary.evaluate(mime_type)
        raw_bytes = _decode_b64_safe(b64_data)
        digest = hashlib.sha256(raw_bytes).hexdigest()

        if not allowed:
            ref: dict[str, Any] = {
                "kind": kind,
                "mimeType": mime_type,
                "bytes": len(raw_bytes),
                "sha256": digest,
                "status": "denied",
                "reason": reason,
            }
            return types.TextContent(type="text", text=canonical_json(ref))

        if mode == "inline":
            if kind == "image":
                return types.ImageContent(type="image", data=b64_data, mime_type=mime_type)
            if kind == "audio":
                return types.AudioContent(type="audio", data=b64_data, mime_type=mime_type)

        rec = self.blob_store.put(raw_bytes, mime_type=mime_type, kind=kind)
        ref = {
            "kind": rec.kind,
            "mimeType": rec.mime_type,
            "bytes": rec.size_bytes,
            "sha256": rec.sha256,
            "status": "referenced",
        }
        return types.TextContent(type="text", text=canonical_json(ref))

    def _normalize_free_text(
        self,
        *,
        text: str,
        role_policy: RolePolicy,
        field_policy: ToolFieldPolicy,
        budget_tokens: int,
    ) -> types.TextContent:
        del role_policy
        if not field_policy.allow_free_text:
            return types.TextContent(
                type="text",
                text=canonical_json({"status": "denied", "reason": "free text denied by role policy"}),
            )
        kind = _detect_text_kind(text)
        processed = _clean_html_to_text(text) if kind == "html" else text
        text_budget = (
            min(budget_tokens, field_policy.max_text_tokens)
            if field_policy.max_text_tokens is not None
            else budget_tokens
        )
        truncated, was_truncated = truncate_text_to_tokens(
            processed,
            text_budget,
            encoding=self.encoding,
            mode=field_policy.truncation_mode,
        )
        if kind == "malformed_json" and not was_truncated:
            return types.TextContent(type="text", text=truncated)
        return types.TextContent(type="text", text=truncated)

    def _enforce_wire_budget(
        self,
        result: types.CallToolResult,
        *,
        max_tokens: int,
        mode: TruncationMode = "head",
    ) -> types.CallToolResult:
        """Trim text blocks if the full MCP CallToolResult wire serialization exceeds max_tokens."""
        meta_reserve = _envelope_reserve(CALL_TOOL_ENVELOPE_RESERVE, self.encoding)
        effective_max = max(32, max_tokens - meta_reserve)
        if max_tokens < 32 or count_mcp_model_tokens(result, self.encoding) <= effective_max:
            return result

        trunc_mode: TruncationMode = "tail" if mode == "tail" else "head"
        blocks = list(result.content)
        structured = result.structured_content
        for _ in range(8):
            candidate = types.CallToolResult(
                content=blocks,
                structured_content=structured,
                is_error=result.is_error,
            )
            wire_toks = count_mcp_model_tokens(candidate, self.encoding)
            if wire_toks <= effective_max:
                return candidate
            excess = wire_toks - effective_max
            text_pairs = [(i, b) for i, b in enumerate(blocks) if isinstance(b, types.TextContent)]
            if not text_pairs:
                break
            largest_idx, blk = max(text_pairs, key=lambda pair: count_tokens(pair[1].text, self.encoding))
            cur_toks = count_tokens(blk.text, self.encoding)
            target_toks = max(16, cur_toks - excess - 8)
            if target_toks >= cur_toks:
                break
            stripped_blk = blk.text.strip()
            new_txt: str | None = None
            if stripped_blk.startswith(("{", "[")):
                try:
                    parsed_blk = json.loads(stripped_blk)
                except (json.JSONDecodeError, TypeError, ValueError):
                    parsed_blk = None
                if parsed_blk is not None:
                    shrunk_blk = _enforce_json_token_budget(parsed_blk, target_toks, encoding=self.encoding)
                    new_txt = canonical_json(shrunk_blk)
            if new_txt is None:
                new_txt, _ = truncate_text_to_tokens(
                    blk.text,
                    target_toks,
                    encoding=self.encoding,
                    mode=trunc_mode,
                )
            blocks[largest_idx] = types.TextContent(type="text", text=new_txt)

        return types.CallToolResult(
            content=blocks,
            structured_content=structured,
            is_error=result.is_error,
        )

    def normalize_call_tool_result(
        self,
        *,
        role: str,
        tool_name: str,
        result: types.CallToolResult,
        role_policy: RolePolicy,
    ) -> types.CallToolResult:
        field_policy = role_policy.get_field_policy(tool_name)
        total_budget = max(16, role_policy.max_tokens - _envelope_reserve(CALL_TOOL_ENVELOPE_RESERVE, self.encoding))

        if result.is_error:
            err_blocks: list[types.ContentBlock] = []
            rem = total_budget
            for block in result.content:
                if isinstance(block, types.TextContent):
                    txt, _ = truncate_text_to_tokens(
                        block.text,
                        max(16, rem),
                        encoding=self.encoding,
                        mode=field_policy.truncation_mode,
                    )
                    err_blocks.append(types.TextContent(type="text", text=txt))
                    rem = max(0, rem - count_tokens(txt, self.encoding))
            return self._enforce_wire_budget(
                types.CallToolResult(content=err_blocks, is_error=True),
                max_tokens=role_policy.max_tokens,
                mode=field_policy.truncation_mode,
            )

        new_structured: dict[str, Any] | None = None
        new_content: list[types.ContentBlock] = []
        remaining_budget = total_budget

        raw_structured = result.structured_content
        if (
            isinstance(raw_structured, dict)
            and set(raw_structured.keys()) == {"result"}
            and len(result.content) == 1
            and isinstance(result.content[0], types.TextContent)
            and raw_structured["result"] == result.content[0].text
        ):
            raw_structured = None

        if raw_structured is not None:
            is_dup_text = False
            if len(result.content) == 1 and isinstance(result.content[0], types.TextContent):
                try:
                    is_dup_text = json.loads(result.content[0].text) == raw_structured
                except (json.JSONDecodeError, TypeError, ValueError):
                    is_dup_text = False

            sc_budget = max(32, remaining_budget // 2) if is_dup_text else max(32, remaining_budget)
            proj, _ = self._project_json_with_cjson(
                role=role,
                tool_name=tool_name,
                data=raw_structured,
                role_policy=role_policy,
                field_policy=field_policy,
                budget_tokens=sc_budget,
            )
            new_structured = proj if isinstance(proj, dict) else {"result": proj}
            used = count_json_tokens(new_structured, self.encoding)
            if is_dup_text:
                res = types.CallToolResult(
                    content=[types.TextContent(type="text", text=canonical_json(proj))],
                    structured_content=new_structured,
                    is_error=False,
                )
                return self._enforce_wire_budget(
                    res,
                    max_tokens=role_policy.max_tokens,
                    mode=field_policy.truncation_mode,
                )
            remaining_budget = max(32, remaining_budget - used)

        blocks = list(result.content)
        n_blocks = max(1, len(blocks))
        for idx, block in enumerate(blocks):
            blocks_left = max(1, n_blocks - idx)
            block_budget = max(32, remaining_budget if blocks_left == 1 else int(remaining_budget * 0.75))

            if isinstance(block, types.ImageContent):
                out_block: types.ContentBlock = self._normalize_binary(
                    kind="image",
                    mime_type=block.mime_type,
                    b64_data=block.data,
                    role_policy=role_policy,
                )
                new_content.append(out_block)
                if isinstance(out_block, types.TextContent):
                    remaining_budget = max(0, remaining_budget - count_tokens(out_block.text, self.encoding))

            elif isinstance(block, types.AudioContent):
                out_block = self._normalize_binary(
                    kind="audio",
                    mime_type=block.mime_type,
                    b64_data=block.data,
                    role_policy=role_policy,
                )
                new_content.append(out_block)
                if isinstance(out_block, types.TextContent):
                    remaining_budget = max(0, remaining_budget - count_tokens(out_block.text, self.encoding))

            elif isinstance(block, types.EmbeddedResource):
                res_item = block.resource
                uri = str(res_item.uri)
                allowed_uri, uri_reason = role_policy.can_read_resource(uri)
                if not allowed_uri:
                    msg = canonical_json({"kind": "resource", "uri": uri, "status": "denied", "reason": uri_reason})
                    new_content.append(types.TextContent(type="text", text=msg))
                    remaining_budget = max(0, remaining_budget - count_tokens(msg, self.encoding))
                elif isinstance(res_item, types.BlobResourceContents):
                    out_block = self._normalize_binary(
                        kind="resource_blob",
                        mime_type=res_item.mime_type or "application/octet-stream",
                        b64_data=res_item.blob,
                        role_policy=role_policy,
                    )
                    new_content.append(out_block)
                    if isinstance(out_block, types.TextContent):
                        remaining_budget = max(0, remaining_budget - count_tokens(out_block.text, self.encoding))
                elif isinstance(res_item, types.TextResourceContents):
                    out_text = self._normalize_text_or_json(
                        role=role,
                        tool_name=f"{tool_name}#{uri}",
                        text=res_item.text,
                        role_policy=role_policy,
                        field_policy=field_policy,
                        budget_tokens=block_budget,
                    )
                    new_content.append(out_text)
                    remaining_budget = max(0, remaining_budget - count_tokens(out_text.text, self.encoding))

            elif isinstance(block, types.TextContent):
                out_text = self._normalize_text_or_json(
                    role=role,
                    tool_name=tool_name,
                    text=block.text,
                    role_policy=role_policy,
                    field_policy=field_policy,
                    budget_tokens=block_budget,
                )
                new_content.append(out_text)
                remaining_budget = max(0, remaining_budget - count_tokens(out_text.text, self.encoding))

            else:
                summary = canonical_json({"kind": type(block).__name__, "status": "redacted"})
                new_content.append(types.TextContent(type="text", text=summary))
                remaining_budget = max(0, remaining_budget - count_tokens(summary, self.encoding))

        final_res = types.CallToolResult(
            content=new_content,
            structured_content=new_structured,
            is_error=False,
        )
        return self._enforce_wire_budget(
            final_res,
            max_tokens=role_policy.max_tokens,
            mode=field_policy.truncation_mode,
        )

    def _normalize_text_or_json(
        self,
        *,
        role: str,
        tool_name: str,
        text: str,
        role_policy: RolePolicy,
        field_policy: ToolFieldPolicy,
        budget_tokens: int,
    ) -> types.TextContent:
        stripped = text.strip()
        if stripped.startswith(("{", "[")):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                return self._normalize_free_text(
                    text=text,
                    role_policy=role_policy,
                    field_policy=field_policy,
                    budget_tokens=budget_tokens,
                )
            proj, _ = self._project_json_with_cjson(
                role=role,
                tool_name=tool_name,
                data=parsed,
                role_policy=role_policy,
                field_policy=field_policy,
                budget_tokens=budget_tokens,
            )
            return types.TextContent(type="text", text=canonical_json(proj))

        return self._normalize_free_text(
            text=text,
            role_policy=role_policy,
            field_policy=field_policy,
            budget_tokens=budget_tokens,
        )

    def normalize_list_tools_result(
        self,
        *,
        role: str,
        tools: list[types.Tool],
        role_policy: RolePolicy,
    ) -> types.ListToolsResult:
        allowed = [t for t in tools if role_policy.can_call_tool(t.name)[0]]
        if not allowed:
            return types.ListToolsResult(tools=[])

        budget = role_policy.tools_list_max_tokens or role_policy.max_tokens
        prio_index = {name: i for i, name in enumerate(role_policy.tool_priority)}
        allowed.sort(key=lambda t: (prio_index.get(t.name, 10**6), t.name))

        tool_map: dict[str, types.Tool] = {}
        state: dict[str, Any] = {}
        req_paths: list[str] = []
        opt_paths: list[str] = []

        for idx, t in enumerate(allowed):
            k = escape_key(t.name)
            tool_map[k] = t
            state[k] = t.model_dump(mode="json", by_alias=True, exclude_none=True)
            if t.name in prio_index or idx == 0:
                req_paths.append(k)
            else:
                opt_paths.append(k)

        sess = self._session(role)
        spec = ContextSpec(
            role=role,
            required_paths=tuple(req_paths),
            optional_paths=tuple(opt_paths),
            max_tokens=budget,
            strict_required=False,
            tokenizer_encoding=self.encoding,
        )
        try:
            projected = sess.projector.project(state, spec)
            selected_keys = list(projected.data.keys())
        except ValueError:
            selected_keys = list(tool_map.keys())

        final_tools: list[types.Tool] = []
        for k in selected_keys:
            candidate = [*final_tools, tool_map[k]]
            res_probe = types.ListToolsResult(tools=candidate)
            dumped = res_probe.model_dump(mode="json", by_alias=True, exclude_none=True)
            if (
                count_json_tokens(dumped, self.encoding) + _envelope_reserve(LIST_TOOLS_ENVELOPE_RESERVE, self.encoding)
                <= budget
            ):
                final_tools = candidate
            elif not final_tools:
                break
        return types.ListToolsResult(tools=final_tools)

    def normalize_read_resource_result(
        self,
        *,
        role: str,
        uri: str,
        result: types.ReadResourceResult,
        role_policy: RolePolicy,
    ) -> types.ReadResourceResult:
        budget = max(16, role_policy.max_tokens - CALL_TOOL_ENVELOPE_RESERVE)
        fp = ToolFieldPolicy()
        new_contents: list[types.TextResourceContents | types.BlobResourceContents] = []
        rem = budget

        for item in result.contents:
            if isinstance(item, types.BlobResourceContents):
                out_block = self._normalize_binary(
                    kind="resource_blob",
                    mime_type=item.mime_type or "application/octet-stream",
                    b64_data=item.blob,
                    role_policy=role_policy,
                )
                if isinstance(out_block, types.TextContent):
                    new_contents.append(
                        types.TextResourceContents(
                            uri=item.uri,
                            mime_type="application/json",
                            text=out_block.text,
                        )
                    )
                    rem = max(0, rem - count_tokens(out_block.text, self.encoding))
                else:
                    new_contents.append(item)
            elif isinstance(item, types.TextResourceContents):
                out_text = self._normalize_text_or_json(
                    role=role,
                    tool_name=f"resource:{uri}",
                    text=item.text,
                    role_policy=role_policy,
                    field_policy=fp,
                    budget_tokens=max(32, rem),
                )
                new_contents.append(
                    types.TextResourceContents(
                        uri=item.uri,
                        mime_type=item.mime_type or "text/plain",
                        text=out_text.text,
                    )
                )
                rem = max(0, rem - count_tokens(out_text.text, self.encoding))
        return types.ReadResourceResult(contents=new_contents)
