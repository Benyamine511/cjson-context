"""Reproducible benchmark for cjson_context.mcp (0.2.0) across 7 MCP server families.

Run with:
    python benchmarks/benchmark_mcp_proxy.py
"""

from __future__ import annotations

import asyncio
import base64
import json
import statistics
import time
from typing import Any

from mcp import Client, types
from mcp.server.mcpserver import MCPServer

from cjson_context.mcp import (
    AuditLog,
    BinaryPolicy,
    GovernancePolicy,
    GovernedMCPProxy,
    RolePolicy,
    ToolFieldPolicy,
    contains_forbidden_key,
    count_mcp_model_tokens,
)


def build_benchmark_fleet() -> dict[str, MCPServer]:
    github = MCPServer("github-bench")

    @github.tool()
    def get_pr_files() -> str:
        files = [
            {
                "filename": f"src/module_{i}.py",
                "status": "modified",
                "additions": 15 + i,
                "deletions": 4,
                "patch": "@@ -1,5 +1,12 @@\n" + ("+validated_step = compute_delta(state)\n" * 60),
                "blob_url": f"https://example.invalid/blob/{i}",
                "raw_url": f"https://example.invalid/raw/{i}",
            }
            for i in range(60)
        ]
        return json.dumps({"pr": 26, "files": files, "secret_token": "ghp_REDACTED"})

    @github.tool()
    def get_file_map() -> str:
        return json.dumps(
            {
                "README.md": {"status": "modified", "size": 4800, "sha": "a1b2c3", "patch": "+doc\n" * 200},
                ".gitignore": {"status": "unchanged", "size": 180, "sha": "d4e5f6", "patch": ""},
                **{f"pkg/file_{i}.py": {"status": "modified", "size": 2400, "patch": "+x=1\n" * 40} for i in range(40)},
            }
        )

    sql = MCPServer("sql-bench")

    @sql.tool()
    def query_customers() -> str:
        rows = [
            {
                "id": i,
                "plan": "enterprise" if i % 3 == 0 else "pro",
                "status": "active",
                "email": f"customer{i}@example.com",
                "iban": f"FR7630006000011234567890{i:03d}",
                "salary": 110000 + i * 500,
                "notes": "internal CRM note with sensitive context",
            }
            for i in range(80)
        ]
        return json.dumps({"count": len(rows), "rows": rows})

    web = MCPServer("web-bench")

    @web.tool()
    def fetch_article_html() -> str:
        body = "<p>Operational architecture guidance for multi-agent context governance.</p>" * 220
        return f"<html><head><script>track()</script><style>.x{{display:none}}</style></head><body>{body}</body></html>"

    @web.tool()
    def tail_server_logs() -> str:
        lines = [f"2026-12-18T00:00:{i % 60:02d}Z INFO worker={i % 8} request_id=req_{i} ok=true" for i in range(300)]
        lines.append("Traceback (most recent call last):")
        lines.append('  File "/srv/app/router.py", line 142, in dispatch')
        lines.append("RuntimeError: upstream connection pool exhausted")
        return "\n".join(lines)

    media = MCPServer("media-bench")

    @media.tool()
    def get_dashboard_screenshot() -> types.CallToolResult:
        fake_png = b"\x89PNG\r\n\x1a\n" + (b"\x10\x20\x30\x40" * 4096)
        return types.CallToolResult(
            content=[
                types.ImageContent(
                    type="image",
                    data=base64.b64encode(fake_png).decode("ascii"),
                    mime_type="image/png",
                )
            ]
        )

    mixed = MCPServer("mixed-bench")

    @mixed.tool()
    def inspect_incident() -> types.CallToolResult:
        sc = {"incident_id": "INC-42", "severity": "high", "iban": "FR760000", "internal_token": "tok_secret"}
        fake_png = b"\x89PNG\r\n\x1a\n" + (b"\xaa\xbb" * 1024)
        return types.CallToolResult(
            content=[
                types.TextContent(type="text", text=json.dumps(sc)),
                types.ImageContent(
                    type="image",
                    data=base64.b64encode(fake_png).decode("ascii"),
                    mime_type="image/png",
                ),
                types.EmbeddedResource(
                    type="resource",
                    resource=types.TextResourceContents(
                        uri="secret://db/credentials",  # type: ignore[arg-type]
                        mime_type="text/plain",
                        text="DB_PASSWORD=top_secret",
                    ),
                ),
            ],
            structured_content=sc,
        )

    edge = MCPServer("edge-bench")

    @edge.tool()
    def health_ping() -> str:
        return '{"ok":true}'

    catalog = MCPServer("catalog-bench")
    for idx in range(50):

        def _make(i: int) -> Any:
            def _fn(query: str = "") -> str:
                return json.dumps({"id": i, "query": query})

            _fn.__name__ = f"tool_{i:02d}"
            _fn.__doc__ = f"Workspace tool {i:02d} for querying and managing structured operational records."
            return _fn

        catalog.tool()(_make(idx))

    return {
        "github": github,
        "sql": sql,
        "web": web,
        "media": media,
        "mixed": mixed,
        "edge": edge,
        "catalog": catalog,
    }


def build_benchmark_policy() -> GovernancePolicy:
    return GovernancePolicy(
        roles={
            "reviewer": RolePolicy(
                role="reviewer",
                allowed_tools=("github.*", "web.tail_server_logs"),
                default_denied_fields=("**.secret_token", "**.blob_url", "**.raw_url"),
                field_policies={
                    "github.get_pr_files": ToolFieldPolicy(
                        allowed_fields=("pr", "files[*].filename", "files[*].status", "files[*].additions"),
                    ),
                    "github.get_file_map": ToolFieldPolicy(
                        allowed_fields=('["README.md"].status', '[".gitignore"].status'),
                    ),
                    "web.tail_server_logs": ToolFieldPolicy(
                        max_text_tokens=300,
                        truncation_mode="tail",
                    ),
                },
                max_tokens=1500,
                tools_list_max_tokens=600,
            ),
            "support": RolePolicy(
                role="support",
                allowed_tools=(
                    "sql.query_customers",
                    "web.fetch_article_html",
                    "media.get_dashboard_screenshot",
                    "mixed.inspect_incident",
                    "edge.health_ping",
                    "catalog.tool_0*",
                ),
                tool_priority=("edge.health_ping", "sql.query_customers", "web.fetch_article_html"),
                default_denied_fields=("**.email", "**.iban", "**.salary", "**.notes", "**.internal_token"),
                field_policies={
                    "sql.query_customers": ToolFieldPolicy(
                        allowed_fields=("count", "rows[*].id", "rows[*].plan", "rows[*].status"),
                        max_list_items=25,
                    ),
                    "web.fetch_article_html": ToolFieldPolicy(max_text_tokens=300),
                },
                binary=BinaryPolicy(allow_binary=True, allowed_mime_types=("image/*",), mode="reference"),
                allowed_resource_uris=("docs://*",),
                denied_resource_uris=("secret://*",),
                max_tokens=1000,
                tools_list_max_tokens=600,
            ),
        }
    )


async def run_benchmark(iterations: int = 5) -> dict[str, Any]:
    fleet = build_benchmark_fleet()
    policy = build_benchmark_policy()
    audit = AuditLog(hmac_key=b"benchmark-hmac-key-32-bytes-long")
    proxy = GovernedMCPProxy(policy, audit_log=audit)
    for ns, srv in fleet.items():
        proxy.register_upstream(ns, srv)

    scenarios = [
        (
            "1. Complex JSON (lists)",
            "reviewer",
            "github",
            "get_pr_files",
            {"secret_token", "blob_url", "raw_url", "patch"},
        ),
        ("1. Complex JSON (dotted keys)", "reviewer", "github", "get_file_map", {"patch"}),
        ("2. Tabular SQL / CRM", "support", "sql", "query_customers", {"email", "iban", "salary", "notes"}),
        ("3. Free text (HTML)", "support", "web", "fetch_article_html", set()),
        ("3. Free text (logs, tail)", "reviewer", "web", "tail_server_logs", set()),
        ("4. Binary (PNG -> SHA-256)", "support", "media", "get_dashboard_screenshot", set()),
        ("5. Mixed + EmbeddedResource", "support", "mixed", "inspect_incident", {"iban", "internal_token"}),
        ("6. Micro-return passthrough", "support", "edge", "health_ping", set()),
    ]

    rows: list[dict[str, Any]] = []
    total_raw = 0
    total_proxy = 0

    for family, role, ns, tool, forbidden in scenarios:
        # Measure raw upstream
        async with Client(fleet[ns]) as raw_client:
            raw_res = await raw_client.call_tool(tool, {})
        raw_toks = count_mcp_model_tokens(raw_res)

        # Measure governed proxy
        proxied_srv = proxy.as_mcp_server(role)
        times_ms: list[float] = []
        filt_res: types.CallToolResult | None = None
        for _ in range(iterations):
            t0 = time.perf_counter()
            async with Client(proxied_srv) as p_client:
                filt_res = await p_client.call_tool(f"{ns}.{tool}", {})
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        assert filt_res is not None
        proxy_toks = count_mcp_model_tokens(filt_res)
        leaks = 0
        if forbidden and filt_res.content and isinstance(filt_res.content[0], types.TextContent):
            try:
                parsed = json.loads(filt_res.content[0].text)
                leaks = len(contains_forbidden_key(parsed, forbidden))
            except json.JSONDecodeError:
                leaks = 0

        reduction = (1.0 - proxy_toks / raw_toks) * 100.0 if raw_toks > 0 else 0.0
        total_raw += raw_toks
        total_proxy += proxy_toks
        rows.append(
            {
                "family": family,
                "role": role,
                "tool": f"{ns}.{tool}",
                "raw_tokens": raw_toks,
                "proxy_tokens": proxy_toks,
                "reduction_pct": round(reduction, 1),
                "median_ms": round(statistics.median(times_ms), 2),
                "leaks": leaks,
            }
        )

    # Family 7: tools/list catalog
    all_raw_tools: list[types.Tool] = []
    for ns, srv in fleet.items():
        async with Client(srv) as c:
            res = await c.list_tools()
            all_raw_tools.extend(res.tools)
    raw_cat_toks = count_mcp_model_tokens(types.ListToolsResult(tools=all_raw_tools))

    support_srv = proxy.as_mcp_server("support")
    t_cat: list[float] = []
    filt_cat: types.ListToolsResult | None = None
    for _ in range(iterations):
        t0 = time.perf_counter()
        async with Client(support_srv) as c:
            filt_cat = await c.list_tools()
        t_cat.append((time.perf_counter() - t0) * 1000.0)
    assert filt_cat is not None
    proxy_cat_toks = count_mcp_model_tokens(filt_cat)
    cat_reduction = round((1.0 - proxy_cat_toks / raw_cat_toks) * 100.0, 1)

    ok_chain, chain_msg = audit.verify_chain()
    return {
        "rows": rows,
        "total_raw_tokens": total_raw,
        "total_proxy_tokens": total_proxy,
        "total_reduction_pct": round((1.0 - total_proxy / total_raw) * 100.0, 1),
        "catalog": {
            "total_upstream_tools": len(all_raw_tools),
            "exposed_tools_support": len(filt_cat.tools),
            "raw_tokens": raw_cat_toks,
            "proxy_tokens": proxy_cat_toks,
            "reduction_pct": cat_reduction,
            "median_ms": round(statistics.median(t_cat), 2),
        },
        "audit_verified": ok_chain,
        "audit_msg": chain_msg,
    }


def main() -> None:
    report = asyncio.run(run_benchmark())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
