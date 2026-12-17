"""Transparent multi-upstream governed MCP proxy."""

from __future__ import annotations

import logging
import time
from typing import Any

try:
    from mcp import Client, types
    from mcp.server import Server
    from mcp.server.mcpserver import MCPServer
except ImportError as exc:
    raise ImportError(
        'The MCP governed proxy requires the optional "mcp" extra. Install it with: pip install "cjson-context[mcp]"'
    ) from exc

from .audit import AuditLog
from .normalizer import UniversalMCPNormalizer
from .policy import GovernancePolicy, PolicyDeniedError
from .tokens import DEFAULT_ENCODING, canonical_json, count_mcp_model_tokens

_LOGGER = logging.getLogger(__name__)


class GovernedMCPProxy:
    """Transparent multi-upstream MCP proxy enforcing RBAC, cjson-context projection, binary safety, and HMAC audit."""

    def __init__(
        self,
        policy: GovernancePolicy,
        *,
        audit_log: AuditLog | None = None,
        encoding: str = DEFAULT_ENCODING,
    ) -> None:
        self.policy = policy
        self.audit = audit_log if audit_log is not None else AuditLog()
        self.normalizer = UniversalMCPNormalizer(encoding=encoding)
        self.encoding = encoding
        self._upstreams: dict[str, MCPServer | Server] = {}
        self._tool_route: dict[str, tuple[str, str]] = {}
        self._resource_route: dict[str, str] = {}

    def register_upstream(self, namespace: str, server: MCPServer | Server) -> None:
        """Register an upstream MCP server under namespace (empty string for no prefix)."""
        self._upstreams[namespace] = server

    def _exposed_tool_name(self, namespace: str, upstream_name: str) -> str:
        return f"{namespace}.{upstream_name}" if namespace else upstream_name

    async def _discover_tools(self) -> list[types.Tool]:
        all_tools: list[types.Tool] = []
        self._tool_route.clear()
        for ns, srv in self._upstreams.items():
            async with Client(srv) as client:
                res = await client.list_tools()
                for t in res.tools:
                    exposed = self._exposed_tool_name(ns, t.name)
                    self._tool_route[exposed] = (ns, t.name)
                    all_tools.append(
                        types.Tool(
                            name=exposed,
                            title=t.title,
                            description=t.description,
                            input_schema=t.input_schema,
                            output_schema=None,
                            annotations=t.annotations,
                        )
                    )
        return all_tools

    async def _discover_resources(self) -> list[types.Resource]:
        all_resources: list[types.Resource] = []
        self._resource_route.clear()
        for ns, srv in self._upstreams.items():
            try:
                async with Client(srv) as client:
                    res = await client.list_resources()
                    for r in res.resources:
                        self._resource_route[str(r.uri)] = ns
                        all_resources.append(r)
            except Exception as exc:  # noqa: BLE001 - upstream may not implement resources
                _LOGGER.debug("Skipping resources/list for upstream %r: %s", ns, exc)
        return all_resources

    async def _resolve_tool_route(self, exposed_name: str) -> tuple[str, str] | None:
        if exposed_name in self._tool_route:
            return self._tool_route[exposed_name]
        if "." in exposed_name:
            ns, raw = exposed_name.split(".", 1)
            if ns in self._upstreams:
                return (ns, raw)
        if "" in self._upstreams:
            return ("", exposed_name)
        await self._discover_tools()
        return self._tool_route.get(exposed_name)

    async def _resolve_resource_ns(self, uri: str) -> str | None:
        if uri in self._resource_route:
            return self._resource_route[uri]
        await self._discover_resources()
        return self._resource_route.get(uri)

    def as_mcp_server(self, role: str, name: str | None = None) -> Server:
        """Expose a standard MCP Server bound to role."""
        proxy = self

        async def on_list_tools(ctx: Any, params: Any) -> types.ListToolsResult:
            del ctx, params
            t0 = time.perf_counter()
            try:
                rp = proxy.policy.get_role(role)
            except PolicyDeniedError as exc:
                proxy.audit.record(
                    role=role,
                    operation="tools/list",
                    target="*",
                    decision="deny",
                    reason=str(exc),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                return types.ListToolsResult(tools=[])

            raw_tools = await proxy._discover_tools()
            raw_res = types.ListToolsResult(tools=raw_tools)
            raw_toks = count_mcp_model_tokens(raw_res, proxy.encoding)

            filtered_res = proxy.normalizer.normalize_list_tools_result(
                role=role,
                tools=raw_tools,
                role_policy=rp,
            )
            filt_toks = count_mcp_model_tokens(filtered_res, proxy.encoding)
            proxy.audit.record(
                role=role,
                operation="tools/list",
                target="*",
                decision="allow",
                reason=f"exposed {len(filtered_res.tools)}/{len(raw_tools)} tools",
                raw_tokens=raw_toks,
                filtered_tokens=filt_toks,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return filtered_res

        async def on_call_tool(ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
            del ctx
            t0 = time.perf_counter()
            tool_name = params.name
            args = dict(params.arguments or {})

            allowed, reason = proxy.policy.can_call_tool(role, tool_name)
            if not allowed:
                err_res = types.CallToolResult(
                    content=[
                        types.TextContent(
                            type="text",
                            text=canonical_json({"error": "access_denied", "tool": tool_name, "reason": reason}),
                        )
                    ],
                    is_error=True,
                )
                proxy.audit.record(
                    role=role,
                    operation="tools/call",
                    target=tool_name,
                    decision="deny",
                    reason=reason,
                    raw_tokens=0,
                    filtered_tokens=count_mcp_model_tokens(err_res, proxy.encoding),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                return err_res

            rp = proxy.policy.get_role(role)
            route = await proxy._resolve_tool_route(tool_name)
            if route is None:
                err_res = types.CallToolResult(
                    content=[
                        types.TextContent(
                            type="text",
                            text=canonical_json({"error": "tool_not_found", "tool": tool_name}),
                        )
                    ],
                    is_error=True,
                )
                proxy.audit.record(
                    role=role,
                    operation="tools/call",
                    target=tool_name,
                    decision="deny",
                    reason="upstream tool not found",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                return err_res

            ns, upstream_tool = route
            srv = proxy._upstreams[ns]
            async with Client(srv) as client:
                raw_res = await client.call_tool(upstream_tool, args)

            raw_toks = count_mcp_model_tokens(raw_res, proxy.encoding)
            filt_res = proxy.normalizer.normalize_call_tool_result(
                role=role,
                tool_name=tool_name,
                result=raw_res,
                role_policy=rp,
            )
            filt_toks = count_mcp_model_tokens(filt_res, proxy.encoding)
            proxy.audit.record(
                role=role,
                operation="tools/call",
                target=tool_name,
                decision="allow",
                reason=reason,
                raw_tokens=raw_toks,
                filtered_tokens=filt_toks,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return filt_res

        async def on_list_resources(ctx: Any, params: Any) -> types.ListResourcesResult:
            del ctx, params
            t0 = time.perf_counter()
            try:
                rp = proxy.policy.get_role(role)
            except PolicyDeniedError as exc:
                proxy.audit.record(
                    role=role,
                    operation="resources/list",
                    target="*",
                    decision="deny",
                    reason=str(exc),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                return types.ListResourcesResult(resources=[])

            raw_resources = await proxy._discover_resources()
            raw_res = types.ListResourcesResult(resources=raw_resources)
            raw_toks = count_mcp_model_tokens(raw_res, proxy.encoding)

            allowed_res = [r for r in raw_resources if rp.can_read_resource(str(r.uri))[0]]
            filt_res = types.ListResourcesResult(resources=allowed_res)
            filt_toks = count_mcp_model_tokens(filt_res, proxy.encoding)
            proxy.audit.record(
                role=role,
                operation="resources/list",
                target="*",
                decision="allow",
                reason=f"exposed {len(allowed_res)}/{len(raw_resources)} resources",
                raw_tokens=raw_toks,
                filtered_tokens=filt_toks,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return filt_res

        async def on_read_resource(ctx: Any, params: types.ReadResourceRequestParams) -> types.ReadResourceResult:
            del ctx
            t0 = time.perf_counter()
            uri = str(params.uri)

            allowed, reason = proxy.policy.can_read_resource(role, uri)
            if not allowed:
                denied_body = canonical_json({"error": "access_denied", "uri": uri, "reason": reason})
                denied_res = types.ReadResourceResult(
                    contents=[
                        types.TextResourceContents(uri=params.uri, mime_type="application/json", text=denied_body)
                    ]
                )
                proxy.audit.record(
                    role=role,
                    operation="resources/read",
                    target=uri,
                    decision="deny",
                    reason=reason,
                    raw_tokens=0,
                    filtered_tokens=count_mcp_model_tokens(denied_res, proxy.encoding),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                return denied_res

            rp = proxy.policy.get_role(role)
            ns = await proxy._resolve_resource_ns(uri)
            if ns is None:
                not_found = canonical_json({"error": "resource_not_found", "uri": uri})
                nf_res = types.ReadResourceResult(
                    contents=[types.TextResourceContents(uri=params.uri, mime_type="application/json", text=not_found)]
                )
                proxy.audit.record(
                    role=role,
                    operation="resources/read",
                    target=uri,
                    decision="deny",
                    reason="upstream resource not found",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                return nf_res

            srv = proxy._upstreams[ns]
            async with Client(srv) as client:
                raw_res = await client.read_resource(uri)

            raw_toks = count_mcp_model_tokens(raw_res, proxy.encoding)
            filt_res = proxy.normalizer.normalize_read_resource_result(
                role=role,
                uri=uri,
                result=raw_res,
                role_policy=rp,
            )
            filt_toks = count_mcp_model_tokens(filt_res, proxy.encoding)
            proxy.audit.record(
                role=role,
                operation="resources/read",
                target=uri,
                decision="allow",
                reason=reason,
                raw_tokens=raw_toks,
                filtered_tokens=filt_toks,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return filt_res

        return Server(
            name or f"cjson-mcp-proxy:{role}",
            on_list_tools=on_list_tools,
            on_call_tool=on_call_tool,
            on_list_resources=on_list_resources,
            on_read_resource=on_read_resource,
        )
