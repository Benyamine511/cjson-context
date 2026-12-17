# cjson-context — stateful context engineering for multi-agent pipelines

[![CI](https://github.com/Benyamine511/cjson-context/actions/workflows/ci.yml/badge.svg)](https://github.com/Benyamine511/cjson-context/actions/workflows/ci.yml)

**Give each agent in a multi-agent pipeline only the part of the shared state it needs, within a token budget, and sync that state between agents as deltas instead of resending it whole.**

In a multi-agent pipeline, the shared context tends to grow at every hop, and every agent ends up reading everything: data it does not need, data it should not see, and tokens you pay for. `cjson-context` keeps one versioned JSON state that agents update with small changes, and builds a per-role view of it.

```bash
pip install cjson-context
```

```python
from cjson_context import CJSONPipeline, ContextSpec, PipelineContract, PipelineHop

contract = PipelineContract("support")
contract.add_hop(1, "Intake")
pipeline = CJSONPipeline("ticket-7", contract)
pipeline.process_hop(
    PipelineHop(
        1,
        "Intake",
        {
            "customer": {"name": "Ali", "email": "ali@example.com", "card": "**** 4242"},
            "ticket": {"issue": "Refund not received", "priority": "high"},
        },
        [],
        0.9,
    )
)

# The billing agent only needs the issue and the priority.
spec = ContextSpec("billing", required_paths=("ticket.issue", "ticket.priority"), max_tokens=150)
print(pipeline.project_context(spec).to_prompt_block())
# [context role=billing seq=1]
# {"data":{"ticket":{"issue":"Refund not received","priority":"high"}}}
# [/context]
```

The customer fields are not in the billing agent's context.

- **Per-agent projection**: `ContextSpec` lists the dotted paths a role may read; anything else stays out.
- **Strict token budget**: optional paths are dropped by priority; if the required part alone does not fit, `ValueError` is raised instead of silently exceeding `max_tokens`.
- **Delta sync**: agents contribute changes to a shared JSON state; only a recursive patch (or a snapshot when smaller) is sent, with sequence checks and gap rejection.
- **Isolated sessions**: frames from another session are rejected; optional HMAC-SHA256 rejects tampered or unsigned frames.
- **Zero mandatory dependencies**, Python 3.10+, Apache-2.0.

Limits: projection limits what a role *receives*; it is not access control on the store itself. Without `tiktoken` (`cjson-context[tokenizer]`), token counts use a safe upper bound higher than the real count. HMAC gives integrity, not confidentiality. [Protocol status and limitations](https://github.com/Benyamine511/cjson-context/blob/main/README.md#protocol-status-and-limitations).

Version **0.2.0**, Apache-2.0. Import name: `cjson_context`.

CJSON is a stateful transport for multi-agent LLM pipelines:

1. **Data channel** — agents contribute changes to a shared JSON state; CJSON
   sends a recursive `tree_v1` patch (P-frame) or a snapshot (I-frame).
2. **Reasoning channel** — only new reasoning steps, new sources and confidence
   changes above a threshold (0.05) are sent.
3. **Evaluation & co-adaptation** — data contracts, reasoning coverage,
   self-evaluation and a data↔reasoning grounding cross-check; failures travel
   as compact diagnostics, successes are implicit.
4. **Stateful sessions** — sequence checking, gap rejection, periodic or
   size-triggered checkpoints, `request_resync()` recovery.

## Installation

```bash
pip install cjson-context                      # zero dependencies
pip install "cjson-context[tokenizer]"         # exact token counts (tiktoken)
pip install "cjson-context[mcp]"               # governed MCP proxy (mcp>=2.0)
pip install "cjson-context[embeddings]"        # semantic evaluator (sentence-transformers, numpy)
pip install -e ".[dev]"                      # tests, mypy, ruff, build
```

> **No name collision:** the import name is `cjson_context`, distinct from the top-level
> `cjson` module of the unrelated legacy PyPI project `python-cjson`.

## Quick start

```python
from cjson_context import CJSONPipeline, CompactFrameDecoder, PipelineContract, PipelineHop

contract = PipelineContract(name="demo")
contract.add_hop(1, "Agent1")
contract.get_hop(1)[0].add_field("score", expected_range=(0.0, 1.0))
contract.get_hop(1)[1].add_step("compute score")
contract.get_hop(1)[1].add_source("data_store")

key = b"a-32-byte-secret-from-your-kms!!"  # optional, >= 16 bytes
pipeline = CJSONPipeline(session_id="s1", contract=contract, hmac_key=key)
result = pipeline.process_hop(
    PipelineHop(
        hop=1,
        agent_name="Agent1",
        data_output={"score": 0.85},
        reasoning_steps=["computed score from data store"],
        confidence=0.9,
        sources=["data_store"],
    )
)
print(result.eval_result.co_adapt_signals)  # ['STABLE']
print(result.frame.to_compact_json())

# One-time handshake, then authenticated compact frames.
receiver = CompactFrameDecoder.from_handshake(pipeline.session_handshake(), hmac_key=key)
receiver.apply_json(result.frame.to_compact_json())
```

Each `data_output` is an incremental contribution (non-empty objects merge
recursively; any other value, including `{}`, replaces). Use `full_state=True`
for a complete replacement and `delete_paths=[["customer", "obsolete"]]` for
removals.

## Context projection (Context Engineering)

CJSON keeps the complete, versioned state on both sides; the prompt of each
agent should not contain all of it. `project_context` extracts what one role needs:

```python
from cjson_context import CJSONPipeline, ContextSpec, PipelineContract, PipelineHop

contract = PipelineContract("demo")
contract.add_hop(1, "Intake")
pipeline = CJSONPipeline("s1", contract)
pipeline.process_hop(
    PipelineHop(1, "Intake", {"client": {"name": "Ali", "age": 30}, "metrics": {"score": 0.93}}, [], 0.9)
)

spec = ContextSpec(
    "billing",
    required_paths=("client.name", "metrics.score"),
    optional_paths=("client.age",),
    include_last_delta=True,
    max_tokens=120,
)
ctx = pipeline.project_context(spec)  # also StateStore / SharedCJSONPipeline.project_context
print(ctx.to_prompt_block(), ctx.token_count, ctx.truncated)
```

- **Paths**: dotted keys (`client.address.city`); `*` as a whole segment matches every
  child of an object (`workers.*`, `workers.*.status`). Arrays are atomic leaves.
  Empty or malformed paths raise `ValueError`; nothing is evaluated. Keys that
  contain `.` or are exactly `*` cannot be addressed.
- **Required vs optional**: a missing required path is reported in
  `missing_required` (or raises `KeyError` with `strict_required=True`).
  `optional_paths` are ordered by decreasing priority.
- **Strict budget** (`max_tokens`): required paths first, then the last delta (under
  the key `_delta`, readable form `{"set": {"a.b": v}, "delete": [...]}`), then optional
  paths in priority order; the first one that does not fit and all lower ones are
  dropped (`dropped_paths`, `truncated=True`). If the required part alone does not fit,
  `ValueError` is raised: the budget is never silently exceeded. `token_count` is
  measured on exactly `to_prompt_block()`.
- **Token counter**: exact `tiktoken` (`token_counter_mode == "tiktoken"`) when the
  `[tokenizer]` extra and the encoding are available; otherwise a deterministic
  upper bound of one token per UTF-8 byte (`"heuristic"`, 3–4× too high on JSON
  in our benchmark and example: safe, but it wastes budget). The mode is reported in the result.
- **Isolation**: the result is a copy; mutating it never touches the store.
  The store lock is only held while the selected paths are copied.
- **Role profiles**: `ContextProjector.register(spec)` then `project(state, "role")`.
- `ProjectedContext.to_json()` / `to_prompt_block()` render the result;
  `examples/context_projection.py` shows three roles under budgets.

Measured (`benchmarks/benchmark_projection.py`, Python 3.12.14, tiktoken 0.14.0,
exact `cl100k_base` tokens, the real `pipeline.project_context(spec)` with the keys the
next agent declared plus the last delta; every projection checked key by key
against an independent ground truth: **0 mismatch, 0 missing on 3,000 hops**):

| Architecture (500 hops) | full_state_json tokens | full_state data only | `project_context` | gain vs json | gain vs data only | p50 / p95 latency |
|---|---:|---:|---:|---:|---:|---:|
| A linear | 10,912,973 | 8,932,174 | 126,141 | 86.5× | 70.8× | 0.145 / 0.159 ms |
| B supervisor | 2,384,944 | 461,888 | 129,688 | 18.4× | 3.56× | 0.096 / 0.293 ms |
| C parallel (8 workers) | 7,481,342 | 5,372,847 | 92,811 | 80.6× | 57.9× | 0.099 / 0.108 ms |
| D generator↔critic | 2,309,231 | 384,073 | 185,293 | 12.5× | 2.07× | 0.140 / 0.219 ms |
| E router / DAG | 2,003,336 | 86,201 | 69,837 | 28.7× | 1.23× | 0.078 / 0.116 ms |
| F hierarchical | 2,728,151 | 515,592 | 82,736 | 33.0× | 6.23× | 0.076 / 0.148 ms |

At 100 hops the gain vs `full_state_json` is 17.9× / 7.3× / 22.4× / 3.5× / 7.4× / 11.8×
(A…F). The gain vs the state-only reference is small when the state itself is
small (E 1.2×, D 1.1× at 100 hops): projection mainly pays on long pipelines or
large shared states. Latency does not depend on the state size: a fixed
selection on states of 100 / 1,000 / 5,000 / 20,000 keys (0.01 – 2.4 MB of JSON)
costs **0.087 / 0.087 / 0.088 / 0.088 ms p50** with `tiktoken` (p95 0.100 – 0.104 ms) and
0.034 ms p50 with the heuristic counter. Some single calls are slower than the
median (max 0.2 – 7.1 ms per architecture: garbage collector, thread scheduling);
on the architectures with larger contexts (A, D) the p50 is above 0.1 ms because
counting ~250 – 370 tokens exactly dominates.


## Governed MCP proxy (`cjson-context[mcp]`)

When an agent connects to multiple MCP servers (GitHub, SQL/CRM, web fetchers,
media tools), raw tool catalogs and tool responses can quickly consume tens of
thousands of tokens and expose fields or resources a role should never see.

The optional `cjson_context.mcp` subpackage wraps one or more upstream MCP
servers behind a standard MCP server bound to a role:

```bash
pip install "cjson-context[mcp,tokenizer]"
```

```python
import asyncio
from mcp import Client
from mcp.server.mcpserver import MCPServer
from cjson_context.mcp import (
    BinaryPolicy,
    GovernancePolicy,
    GovernedMCPProxy,
    RolePolicy,
    ToolFieldPolicy,
)

upstream = MCPServer("crm")


@upstream.tool()
def query_customer() -> str:
    return '{"id": 7, "plan": "pro", "email": "alice@example.com", "iban": "FR760001"}'


policy = GovernancePolicy(
    roles={
        "support": RolePolicy(
            role="support",
            allowed_tools=("crm.query_customer",),
            default_denied_fields=("**.email", "**.iban"),
            field_policies={
                "crm.query_customer": ToolFieldPolicy(allowed_fields=("id", "plan")),
            },
            binary=BinaryPolicy(allow_binary=False, mode="deny"),
            max_tokens=512,
        )
    }
)

proxy = GovernedMCPProxy(policy)
proxy.register_upstream("crm", upstream)


async def main() -> None:
    async with Client(proxy.as_mcp_server("support")) as client:
        res = await client.call_tool("crm.query_customer", {})
        print(res.content[0].text)  # {"id":7,"plan":"pro"}


asyncio.run(main())
```

Key guarantees:

- **Fail-closed RBAC**: unknown roles, disallowed tools, disallowed resources,
  and trapped `EmbeddedResource` URIs are blocked *before* any upstream server
  is called.
- **Universal normalization**: handles nested JSON lists (`rows[*].id`), dotted
  keys (`["README.md"].status`), HTML (scripts/styles stripped), Markdown,
  logs (`truncation_mode="tail"` preserves trailing stack traces), binary
  media (replaced by SHA-256 references in `BlobStore` instead of base64),
  `structured_content`, micro-returns, and `is_error=True` responses.
- **Wire-level token budgets**: enforces `max_tokens` on `CallToolResult` and
  `tools_list_max_tokens` on `ListToolsResult` including MCP JSON envelope
  overhead.
- **HMAC-SHA256 chained audit**: every allow/deny decision, token count, and
  latency is chained in `AuditLog` without storing payload values or secrets.

### Measured results (`benchmarks/benchmark_mcp_proxy.py`, `o200k_base`)

| MCP family | Tool / operation | Raw tokens | Governed tokens | Reduction | Median latency | Leaks |
|---|---|---:|---:|---:|---:|---:|
| Complex JSON (lists) | `github.get_pr_files` | 81,213 | 1,198 | −98.5% | 31.2 ms | 0 |
| Complex JSON (dotted keys) | `github.get_file_map` | 20,031 | 69 | −99.7% | 14.8 ms | 0 |
| Tabular SQL / CRM | `sql.query_customers` | 9,989 | 407 | −95.9% | 18.1 ms | 0 |
| Free text (HTML) | `web.fetch_article_html` | 5,825 | 348 | −94.0% | 13.4 ms | 0 |
| Free text (logs, `tail`) | `web.tail_server_logs` | 15,115 | 353 | −97.7% | 13.3 ms | 0 |
| Binary (PNG → SHA-256) | `media.get_dashboard_screenshot` | 13,709 | 110 | −99.2% | 12.7 ms | 0 |
| Mixed + `EmbeddedResource` | `mixed.inspect_incident` | 2,199 | 187 | −91.5% | 12.1 ms | 0 |
| Micro-return passthrough | `edge.health_ping` | 59 | 53 | −10.2% | 11.4 ms | 0 |
| **Total (tool calls)** | **8 tools across 7 families** | **148,140** | **2,725** | **−98.2%** | — | **0** |
| Tool catalog (`tools/list`) | 58 upstream → 10 `support` tools | 4,582 | 485 | −89.4% | 9.9 ms | 0 |

**Honest limitations of `cjson_context.mcp`**:
- Field redaction operates on structured JSON keys, not free-text PII detection
  (an email or IBAN inside unstructured prose or logs is not redacted by key
  policies alone).
- Streaming / SSE responses and tool *input* argument filtering are not yet
  implemented.
- The proxy trusts the `role` passed to `as_mcp_server(role)`; in production,
  bind `role` from a verified identity layer (e.g. JWT / OAuth).

## Thread-safe shared fan-in

`SharedCJSONPipeline` serializes integration from many threads, assigns
contiguous transport sequences and keeps `hop` as the contract key. It accepts
the same `hmac_key`, `max_history`, `max_reasoning_history` and
`measure_baseline` options. Agent computation should stay outside the commit
lock; distributed fan-in still needs an external sequencer.

## Benchmarks (honest, multi-reference)

`python benchmarks/benchmark_transport.py --require-tokenizer` compares CJSON
(with and without HMAC) with `full_state_json`, `hop_delta_json`,
`rfc7386_merge_patch`, per-message gzip and a stateful zlib stream, end to end
(encode + decode + reconstruction), on four regimes. Highlights (bytes, whole
run including the CJSON handshake):

| Regime | CJSON | full_state_json | hop_delta_json | RFC 7386 | hop_delta_gzip | full_state_zlib_stream |
|---|---:|---:|---:|---:|---:|---:|
| realistic 12-hop | 2,770 | 13,494 | 2,819 | 9,373 | 2,159 | 1,548 |
| sparse 30 hops, 1,000 keys, 1 change | 38,965 | 1,087,209 | 39,427 | 51,158 | 10,995 | 221,871 |
| dense 30 hops, 200 keys, 200 changes | 126,634 | 236,577 | 115,554 | 128,097 | 28,543 | 28,021 |
| large 30 hops, 5,000 keys, 10 changes | 200,605 | 5,770,652 | 200,545 | 212,682 | 39,995 | 1,064,042 |

**Where CJSON wins:** against full-state retransmission (1.9–29× fewer bytes,
1.6–29× fewer tokens) and against RFC 7386 (smaller in all four regimes,
explicit deletions instead of `null` tombstones, ~80× faster on the 5,000-key
state: 0.16 vs 13.2 ms p50), while adding what a bare delta lacks —
sequencing and gap detection, I/P checkpoints for recovery or late joiners,
session binding/HMAC and a deduplicated reasoning channel.
**Where it does not:** a hand-written per-hop contribution (`hop_delta_json`)
is within 2 % of CJSON's size on three regimes and 9.6 % *smaller* on the dense
one (CJSON's nested patch nodes cost bytes), is cheaper in tokens (735 vs 868
`cl100k` on 12 hops) and faster to produce; binary compression (gzip/zlib) is far
smaller in bytes when the transport is not an LLM context, and CJSON keeps
more memory (sender + receiver state and history). Full tables:
`BENCHMARK_12_HOP.md` and `benchmarks/benchmark_results.json`.

## Evaluation

Without `sentence-transformers` the evaluator uses the deterministic lexical
backend (`backend == "lexical"`); with it, cosine similarity. Any model
initialisation error falls back to lexical (`backend_error` holds the
exception type). The cross-check threshold (default 0.25 = at least one field
in four grounded) and its measured sensitivity are documented in
`VALIDATION_REPORT.md`; the semantic mode was not measured here (model not
installed).

## Protocol status and limitations

CJSON is a codec/reference implementation. HMAC provides integrity and
authenticity of frames for holders of the shared key; it does not provide
confidentiality (use TLS), key exchange/rotation, or replay protection across
re-created sessions that reuse the same session id and key (use a fresh
session id per session). Receivers reject gaps; the sender must recover with an
I-frame. Contracts must not be mutated during submission.

The internal 5.4 line added per-agent context projection (Context Engineering, see
the "Context projection" section above) and a better default checkpoint interval; the wire format is unchanged
from 5.3.0. Version 5.3.0 was the robustness, security and scalability release.
All figures in this README were measured on the same machine (Python 3.12.14, `tiktoken` 0.14.0) with
the scripts in this repository; see `VALIDATION_REPORT.md` for the full
before/after table.

## Development history: what changed in the internal 5.4 line

- **Context projection (new, first class)**: `ContextSpec`, `ProjectedContext` and
  `ContextProjector` (`cjson_context/projection.py`), exposed as `project_context(spec)` on
  `StateStore`, `CJSONPipeline` and `SharedCJSONPipeline`. An agent gets only the keys
  it declared, optionally the last change, under a strict token budget.
- **`i_frame_interval` default 50 → 250**, and `None` / `0` now mean "initial
  I-frame + resync on demand only". Measured on the 6 architecture workloads at
  500 hops (`benchmarks/benchmark_iframe_interval.py`): total wire bytes with 50 are
  **1.52× – 3.26×** those with 250 (A 3.26, B 1.67, C 3.01, D 1.52, E 1.66,
  F 1.84); disabling periodic I-frames saves a further 6 % – 28 % (250 / none =
  1.07 – 1.39) at the cost of relying on `request_resync()` for recovery.
- `StateStore.last_delta`: readable copy of the last applied change.
- No new dependency (`dependencies = []`); `tiktoken` is used for exact budgets when present.
- The wire format is unchanged from 5.3.0 (protocol version string stays 5.3.0).

## Development history: what changed in the internal 5.3 line

- **Session isolation**: every frame carries an 8-character session tag
  (SHA-256 prefix of the session id); a frame from another session is rejected.
- **Optional HMAC-SHA256** (`hmac_key=...`, ≥ 16 bytes): covers session id,
  frame kind, sequence, payload, reasoning channel and signals; verified in
  constant time (`hmac.compare_digest`); tampered, unsigned or cross-session
  frames are rejected fail-closed with `ValueError`.
- **DoS hardening**: nesting is checked linearly *before* parsing
  (`MAX_WIRE_DEPTH = 512`) and `RecursionError` is converted to `ValueError`
  (a 100,000-level payload now raises `ValueError`, 5.2.3 raised `RecursionError`).
- **Private diagnostics**: `DataContract(redact_values=True)` by default —
  validation messages give field, rule and value type, never the raw value.
- **Bounded memory**: `max_history=1000` results (exact aggregates in
  `summary()`), `max_reasoning_history=500` steps/sources windows mirrored by
  the receiver, LRU embedding cache (4,096). 2,000 hops: **36.5 MB → 2.2 MB**
  retained; I-frame after 2,000 hops **41,827 → 11,040 bytes**.
- **O(|Δ|) hops**: patches are derived from the contribution
  (`DeltaEncoder.encode_contribution`, property-tested against the canonical
  encoder on 10,000 random cases) and committed in place with rollback. One-key
  update: **0.32 / 2.78 / 13.77 ms → 0.024 / 0.024 / 0.026 ms** (p50) on
  100 / 1,000 / 5,000-key states. The JSON baseline is now opt-in
  (`measure_baseline=True`).
- **Frame choice counts both channels**: an I-frame is chosen only when it is
  smaller *including* its reasoning checkpoint (5.2.3 compared data only and,
  on tiny states, sent an I-frame with the whole reasoning history every hop).
- **Evaluator fixed**: one tokenizer for engine and evaluator (snake/camel/
  kebab case, acronyms, stop words, light stemming); grounding cross-check
  (field name tokens or literal value mentioned). 12-hop example:
  cross-check **0/12 → 12/12**, `STABLE` **0 → 10** hops; the two remaining
  signals are real contract violations (hop 3 `train_size` out of range, hop 6
  missing source). Off-topic reasoning still fails (0/12 pass).
- **Thread-safe decoder**, `-0.0`/`0.0` treated as distinct JSON values, dead
  code and misleading `*_tokens` aliases removed.
- **Packaging**: `pyproject.toml`, zero mandatory dependency (`numpy` and
  `tiktoken` are extras), `py.typed`, `ruff` and `mypy --strict` clean.

Breaking changes are listed in `CHANGELOG.md` (wire schema 3, handshake
fields, removed aliases, `json_baseline_bytes` is `None` unless measured).
