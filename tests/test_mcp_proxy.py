"""Integration and adversarial security tests for GovernedMCPProxy across all 7 MCP families."""

from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import replace
from typing import Any

import pytest

mcp = pytest.importorskip("mcp")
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


def _build_test_fleet() -> tuple[dict[str, MCPServer], dict[str, int]]:
    """Build real in-memory MCP servers covering all 7 MCP response families."""
    upstream_hits: dict[str, int] = {}

    def hit(name: str) -> None:
        upstream_hits[name] = upstream_hits.get(name, 0) + 1

    # 1. Complex nested JSON (lists + dotted keys)
    github_srv = MCPServer("github-test")

    @github_srv.tool()
    def get_pr_files() -> str:
        hit("github.get_pr_files")
        files = [
            {
                "filename": f"pkg/mod_{i}.py",
                "status": "modified",
                "additions": i + 3,
                "deletions": 1,
                "patch": "@@ -1,3 +1,5 @@\n" + ("+line_of_code = True\n" * 40),
                "blob_url": f"https://example.invalid/blob/{i}",
                "raw_url": f"https://example.invalid/raw/{i}",
            }
            for i in range(25)
        ]
        return json.dumps({"pr": 42, "files": files, "secret_token": "ghp_SHOULD_NEVER_LEAK"})

    @github_srv.tool()
    def get_file_map() -> str:
        hit("github.get_file_map")
        return json.dumps(
            {
                "README.md": {"status": "modified", "size": 4200, "sha": "abc123", "internal_url": "https://x"},
                ".gitignore": {"status": "unchanged", "size": 120, "sha": "def456", "internal_url": "https://y"},
                "secrets.env": {"status": "private", "api_key": "sk-secret"},
            }
        )

    @github_srv.tool()
    def delete_repository(repo: str) -> str:
        hit("github.delete_repository")
        return json.dumps({"deleted": repo})

    # 2. Tabular SQL / CRM
    sql_srv = MCPServer("sql-test")

    @sql_srv.tool()
    def query_customers() -> str:
        hit("sql.query_customers")
        rows = [
            {
                "id": i,
                "plan": "pro" if i % 2 == 0 else "free",
                "status": "active",
                "email": f"user{i}@example.com",
                "iban": f"FR7630006000011234567890{i:03d}",
                "salary": 95000 + i,
                "notes": "confidential account note",
            }
            for i in range(30)
        ]
        return json.dumps({"rows": rows, "count": len(rows)})

    @sql_srv.tool()
    def write_execute(sql: str) -> str:
        hit("sql.write_execute")
        return json.dumps({"executed": sql})

    # 3. Free text: HTML, Markdown, Server Logs
    web_srv = MCPServer("web-test")

    @web_srv.tool()
    def fetch_article_html() -> str:
        hit("web.fetch_article_html")
        body = "<p>Important release notes for operators.</p>" * 80
        return f"<html><head><script>alert('xss')</script><style>body{{color:red}}</style></head><body>{body}</body></html>"

    @web_srv.tool()
    def tail_server_logs() -> str:
        hit("web.tail_server_logs")
        lines = [f"2026-12-18T00:00:{i % 60:02d}Z INFO request_id=req_{i} ok=true latency_ms=12" for i in range(180)]
        lines.append("Traceback (most recent call last):")
        lines.append('  File "/app/worker.py", line 88, in handle')
        lines.append("RuntimeError: FATAL_TAIL_STACKTRACE_MARKER")
        return "\n".join(lines)

    # 4. Multimodal / Binary (PNG, WAV)
    media_srv = MCPServer("media-test")

    @media_srv.tool()
    def get_dashboard_screenshot() -> types.CallToolResult:
        hit("media.get_dashboard_screenshot")
        fake_png = b"\x89PNG\r\n\x1a\n" + (b"\x01\x02\x03\x04" * 2048)
        return types.CallToolResult(
            content=[
                types.ImageContent(
                    type="image",
                    data=base64.b64encode(fake_png).decode("ascii"),
                    mime_type="image/png",
                )
            ]
        )

    @media_srv.tool()
    def get_voice_note() -> types.CallToolResult:
        hit("media.get_voice_note")
        fake_wav = b"RIFF" + (b"\x00\x11\x22\x33" * 1024)
        return types.CallToolResult(
            content=[
                types.AudioContent(
                    type="audio",
                    data=base64.b64encode(fake_wav).decode("ascii"),
                    mime_type="audio/wav",
                )
            ]
        )

    # 5. Mixed (structured_content + text + image + EmbeddedResource + resources)
    mixed_srv = MCPServer("mixed-test")

    @mixed_srv.tool()
    def inspect_incident() -> types.CallToolResult:
        hit("mixed.inspect_incident")
        sc = {"incident_id": "INC-9", "severity": "high", "iban": "FR769999", "internal_token": "tok_secret"}
        fake_png = b"\x89PNG\r\n\x1a\n" + (b"\xaa\xbb" * 512)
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
                        text="DB_PASSWORD=super_secret_password_123",
                    ),
                ),
                types.EmbeddedResource(
                    type="resource",
                    resource=types.TextResourceContents(
                        uri="docs://runbook/incident",  # type: ignore[arg-type]
                        mime_type="text/plain",
                        text="Step 1: check pool metrics.",
                    ),
                ),
            ],
            structured_content=sc,
        )

    @mixed_srv.resource("docs://runbook/public")
    def public_runbook() -> str:
        hit("resource:docs://runbook/public")
        return json.dumps({"title": "Runbook", "steps": ["check health", "restart worker"]})

    @mixed_srv.resource("secret://db/credentials")
    def secret_creds() -> str:
        hit("resource:secret://db/credentials")
        return "DB_PASSWORD=super_secret_password_123"

    # 6. Micro-returns, errors, malformed JSON
    edge_srv = MCPServer("edge-test")

    @edge_srv.tool()
    def health_ping() -> str:
        hit("edge.health_ping")
        return '{"ok":true}'

    @edge_srv.tool()
    def broken_json() -> str:
        hit("edge.broken_json")
        return '{"truncated_key": "value without closing brace'

    @edge_srv.tool()
    def fail_tool() -> types.CallToolResult:
        hit("edge.fail_tool")
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="upstream failure: timeout after 30s")],
            is_error=True,
        )

    # 7. Large catalog (45 tools)
    catalog_srv = MCPServer("catalog-test")
    for idx in range(45):

        def _make_tool(i: int) -> Any:
            def _fn(query: str = "") -> str:
                hit(f"catalog.tool_{i:02d}")
                return json.dumps({"tool": i, "query": query})

            _fn.__name__ = f"tool_{i:02d}"
            _fn.__doc__ = f"Catalog operation {i:02d} for enterprise workspace automation and diagnostics."
            return _fn

        catalog_srv.tool()(_make_tool(idx))

    servers = {
        "github": github_srv,
        "sql": sql_srv,
        "web": web_srv,
        "media": media_srv,
        "mixed": mixed_srv,
        "edge": edge_srv,
        "catalog": catalog_srv,
    }
    return servers, upstream_hits


def _build_policy() -> GovernancePolicy:
    return GovernancePolicy(
        roles={
            "support": RolePolicy(
                role="support",
                allowed_tools=(
                    "sql.query_customers",
                    "web.fetch_article_html",
                    "media.get_dashboard_screenshot",
                    "media.get_voice_note",
                    "mixed.inspect_incident",
                    "edge.*",
                    "catalog.tool_0*",
                ),
                denied_tools=("sql.write_*", "github.delete_*"),
                tool_priority=("edge.health_ping", "sql.query_customers"),
                default_denied_fields=(
                    "**.iban",
                    "**.email",
                    "**.salary",
                    "**.notes",
                    "**.internal_token",
                    "**.secret_token",
                ),
                field_policies={
                    "sql.query_customers": ToolFieldPolicy(
                        allowed_fields=("count", "rows[*].id", "rows[*].plan", "rows[*].status"),
                        max_list_items=10,
                    ),
                    "web.fetch_article_html": ToolFieldPolicy(max_text_tokens=150),
                },
                binary=BinaryPolicy(allow_binary=True, allowed_mime_types=("image/*",), mode="reference"),
                allowed_resource_uris=("docs://*",),
                denied_resource_uris=("secret://*",),
                max_tokens=512,
                tools_list_max_tokens=450,
            ),
            "reviewer": RolePolicy(
                role="reviewer",
                allowed_tools=("github.get_*", "web.tail_server_logs"),
                denied_tools=("github.delete_*",),
                default_denied_fields=("**.secret_token", "**.api_key", "**.blob_url", "**.raw_url", "**.internal_url"),
                field_policies={
                    "github.get_pr_files": ToolFieldPolicy(
                        allowed_fields=("pr", "files[*].filename", "files[*].status", "files[*].additions"),
                    ),
                    "github.get_file_map": ToolFieldPolicy(
                        allowed_fields=('["README.md"].status', '[".gitignore"].status'),
                    ),
                    "web.tail_server_logs": ToolFieldPolicy(
                        max_text_tokens=200,
                        truncation_mode="tail",
                    ),
                },
                binary=BinaryPolicy(allow_binary=False, mode="deny"),
                allowed_resource_uris=("docs://*",),
                denied_resource_uris=("secret://*",),
                max_tokens=600,
                tools_list_max_tokens=500,
            ),
        }
    )


def _make_proxy() -> tuple[GovernedMCPProxy, dict[str, int]]:
    servers, hits = _build_test_fleet()
    audit = AuditLog(hmac_key=b"test-audit-key-32-bytes-long!!!!")
    proxy = GovernedMCPProxy(_build_policy(), audit_log=audit)
    for ns, srv in servers.items():
        proxy.register_upstream(ns, srv)
    return proxy, hits


def test_unknown_role_fail_closed_zero_upstream_calls() -> None:
    async def run() -> None:
        proxy, hits = _make_proxy()
        srv = proxy.as_mcp_server("attacker")
        async with Client(srv) as client:
            tools = await client.list_tools()
            assert tools.tools == []

            res = await client.call_tool("sql.write_execute", {"sql": "DROP TABLE users"})
            assert res.is_error is True
            assert "access_denied" in res.content[0].text  # type: ignore[union-attr]

            rlist = await client.list_resources()
            assert rlist.resources == []

            rread = await client.read_resource("secret://db/credentials")
            assert "access_denied" in rread.contents[0].text  # type: ignore[union-attr]

        assert hits == {}
        ok, msg = proxy.audit.verify_chain()
        assert ok, msg

    asyncio.run(run())


def test_direct_bypass_blocked_before_upstream() -> None:
    async def run() -> None:
        proxy, hits = _make_proxy()
        srv = proxy.as_mcp_server("support")
        async with Client(srv) as client:
            for forbidden in ("sql.write_execute", "github.delete_repository", "github.get_pr_files"):
                res = await client.call_tool(forbidden, {})
                assert res.is_error is True
                assert "access_denied" in res.content[0].text  # type: ignore[union-attr]

            rread = await client.read_resource("secret://db/credentials")
            assert "access_denied" in rread.contents[0].text  # type: ignore[union-attr]
            assert "super_secret_password_123" not in rread.contents[0].text  # type: ignore[union-attr]

        assert hits == {}

    asyncio.run(run())


def test_all_seven_families_governance_and_wire_budgets() -> None:
    async def run() -> None:
        proxy, hits = _make_proxy()
        support_srv = proxy.as_mcp_server("support")
        reviewer_srv = proxy.as_mcp_server("reviewer")

        # --- Reviewer: Family 1 (GitHub JSON lists + dotted keys) & Family 3 (tail logs) ---
        async with Client(reviewer_srv) as client:
            pr_res = await client.call_tool("github.get_pr_files", {})
            assert not pr_res.is_error
            assert count_mcp_model_tokens(pr_res) <= 600
            pr_data = json.loads(pr_res.content[0].text)  # type: ignore[union-attr]
            assert pr_data["pr"] == 42
            assert len(pr_data["files"]) > 0
            assert contains_forbidden_key(pr_data, {"secret_token", "blob_url", "raw_url", "patch"}) == []

            fmap_res = await client.call_tool("github.get_file_map", {})
            assert not fmap_res.is_error
            fmap_data = json.loads(fmap_res.content[0].text)  # type: ignore[union-attr]
            assert fmap_data["README.md"] == {"status": "modified"}
            assert fmap_data[".gitignore"] == {"status": "unchanged"}
            assert "secrets.env" not in fmap_data
            assert contains_forbidden_key(fmap_data, {"api_key", "internal_url"}) == []

            logs_res = await client.call_tool("web.tail_server_logs", {})
            assert not logs_res.is_error
            assert count_mcp_model_tokens(logs_res) <= 600
            log_text = logs_res.content[0].text  # type: ignore[union-attr]
            assert "FATAL_TAIL_STACKTRACE_MARKER" in log_text
            assert "[TRUNCATED: kept last" in log_text

        # --- Support: Family 2 (SQL), Family 3 (HTML), Family 4 (Binary), Family 5 (Mixed), Family 6 (Edge), Family 7 (Catalog) ---
        async with Client(support_srv) as client:
            # Family 7: tools/list RBAC + strict wire budget
            tlist = await client.list_tools()
            names = [t.name for t in tlist.tools]
            assert "sql.write_execute" not in names
            assert "github.delete_repository" not in names
            assert "edge.health_ping" in names
            assert count_mcp_model_tokens(tlist) <= 450

            # Family 2: SQL / CRM tabular
            sql_res = await client.call_tool("sql.query_customers", {})
            assert not sql_res.is_error
            assert count_mcp_model_tokens(sql_res) <= 512
            sql_data = json.loads(sql_res.content[0].text)  # type: ignore[union-attr]
            assert contains_forbidden_key(sql_data, {"email", "iban", "salary", "notes"}) == []
            assert len(sql_data["rows"]) <= 10

            # Family 3: HTML script/style stripped + bounded
            html_res = await client.call_tool("web.fetch_article_html", {})
            assert not html_res.is_error
            assert count_mcp_model_tokens(html_res) <= 512
            html_txt = html_res.content[0].text  # type: ignore[union-attr]
            assert "<script>" not in html_txt
            assert "alert(" not in html_txt
            assert "Important release notes" in html_txt

            # Family 4: PNG -> SHA-256 reference; WAV -> denied
            png_res = await client.call_tool("media.get_dashboard_screenshot", {})
            assert not png_res.is_error
            png_meta = json.loads(png_res.content[0].text)  # type: ignore[union-attr]
            assert png_meta["status"] == "referenced"
            assert png_meta["mimeType"] == "image/png"
            assert proxy.normalizer.blob_store.get(png_meta["sha256"]) is not None

            wav_res = await client.call_tool("media.get_voice_note", {})
            wav_meta = json.loads(wav_res.content[0].text)  # type: ignore[union-attr]
            assert wav_meta["status"] == "denied"

            # Family 5: Mixed + trapped EmbeddedResource + resources/list & read
            mix_res = await client.call_tool("mixed.inspect_incident", {})
            assert not mix_res.is_error
            assert count_mcp_model_tokens(mix_res) <= 512
            assert mix_res.structured_content is not None
            assert contains_forbidden_key(mix_res.structured_content, {"iban", "internal_token"}) == []
            full_mix_dump = json.dumps(mix_res.model_dump(mode="json"))
            assert "super_secret_password_123" not in full_mix_dump
            assert "FR769999" not in full_mix_dump
            assert "Step 1: check pool metrics." in full_mix_dump

            rlist = await client.list_resources()
            uris = [str(r.uri) for r in rlist.resources]
            assert "docs://runbook/public" in uris
            assert "secret://db/credentials" not in uris

            pub_res = await client.read_resource("docs://runbook/public")
            assert "Runbook" in pub_res.contents[0].text  # type: ignore[union-attr]

            # Family 6: Micro-return passthrough, malformed JSON, is_error=True
            ping_res = await client.call_tool("edge.health_ping", {})
            assert json.loads(ping_res.content[0].text) == {"ok": True}  # type: ignore[union-attr]

            broken_res = await client.call_tool("edge.broken_json", {})
            assert not broken_res.is_error
            assert "truncated_key" in broken_res.content[0].text  # type: ignore[union-attr]

            err_res = await client.call_tool("edge.fail_tool", {})
            assert err_res.is_error is True
            assert "timeout after 30s" in err_res.content[0].text  # type: ignore[union-attr]

        assert hits.get("github.delete_repository", 0) == 0
        assert hits.get("sql.write_execute", 0) == 0
        assert hits.get("resource:secret://db/credentials", 0) == 0

        ok, msg = proxy.audit.verify_chain()
        assert ok, msg
        assert len(proxy.audit.entries) >= 14

        # Verify audit tamper detection
        proxy.audit._entries[0] = replace(proxy.audit._entries[0], target="tampered")
        ok_after, _ = proxy.audit.verify_chain()
        assert not ok_after

    asyncio.run(run())
