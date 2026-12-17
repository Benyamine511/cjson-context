# Changelog

## 0.2.0 — 2026-12-18

Added
- Optional governed MCP proxy subpackage `cjson_context.mcp` (installed via
  `pip install "cjson-context[mcp]"`, keeping the core `cjson-context` package
  at zero mandatory runtime dependencies).
- `GovernancePolicy`, `RolePolicy`, `ToolFieldPolicy`, `BinaryPolicy`, and
  `PolicyDeniedError` with fail-closed RBAC for `tools/list`, `tools/call`,
  `resources/list`, `resources/read`, and `EmbeddedResource` blocks.
- `UniversalMCPNormalizer` and `GovernedMCPProxy` supporting nested JSON lists
  (`[*]`), dotted keys (`["README.md"]`), HTML stripping, `head` and `tail`
  free-text truncation (`truncation_mode="tail"` for logs/stack traces),
  out-of-band SHA-256 binary referencing (`BlobStore`), wire-level
  `max_tokens` envelope budgeting, and graceful fallback when `tiktoken` is
  not installed.
- Thread-safe, append-only HMAC-SHA256 chained `AuditLog` (`verify_chain()`)
  that records decisions, token counts, and latencies without storing payload
  values or secrets.
- Clear `ImportError` pointing to `pip install "cjson-context[mcp]"` when
  `cjson_context.mcp` is imported without the optional `mcp` dependency.
- Reproducible 7-family MCP benchmark (`benchmarks/benchmark_mcp_proxy.py`)
  and unit, integration, and adversarial security test suites
  (`tests/test_mcp_primitives.py`, `tests/test_mcp_proxy.py`).

## 0.1.0 — 2026-12-12

First public release of **cjson-context** (import name `cjson_context`, Apache-2.0). It
continues the internal CJSON 5.x line (preserved below as history); the version number
restarts at 0.1.0 for the new distribution, the wire protocol string stays `5.3.0`
(schema 3), and the Python package was renamed from `cjson` to `cjson_context`.

Highlights
- Shared state with I/P frames and a type-strict recursive diff (`tree_v1`), strict
  sequencing, gap rejection and `request_resync()` recovery.
- Session isolation (session tag on every frame) and optional HMAC-SHA256 authentication
  (`hmac_key`, >= 16 bytes, constant-time verification, fail-closed).
- Per-agent context projection with a strict token budget: `ContextSpec`,
  `ProjectedContext`, `ContextProjector` and `project_context(spec)` on `StateStore`,
  `CJSONPipeline` and `SharedCJSONPipeline`.
- Thread-safe `SharedCJSONPipeline`; bounded memory; O(|delta|) hop cost.
- Zero hard dependencies (`tiktoken` and `numpy`/`sentence-transformers` are optional extras).
- `i_frame_interval` defaults to 250; `None` / `0` disable periodic I-frames.

Packaging
- Distribution `cjson-context`, module `cjson_context` (no clash with `python-cjson`),
  `py.typed`, wheel without tests, Apache-2.0 licence (earlier internal 5.x drafts were MIT).

## Pre-0.1.0 history (internal CJSON 5.x line)

### 5.4.0

Added
- Context projection (Context Engineering): new module `cjson_context/projection.py` with
  `ContextSpec` (frozen), `ProjectedContext` (frozen, isolated copy, `to_json`,
  `to_prompt_block`) and `ContextProjector` (role registry, `project`).
  Dotted paths with single-segment `*` wildcards, required / prioritised optional
  paths, optional readable last delta (`_delta`), strict `max_tokens` budget
  (fail closed with `ValueError` when the required part does not fit), exact
  `tiktoken` counting or a deterministic one-token-per-byte upper bound
  (`token_counter_mode`), O(|selection|) cost.
- `project_context(spec)` on `StateStore`, `CJSONPipeline` and `SharedCJSONPipeline`
  (thread-safe, still readable after `close()`); `StateStore.last_delta`.
- `examples/context_projection.py`, `benchmarks/benchmark_projection.py`,
  `benchmarks/benchmark_iframe_interval.py`.

Changed
- `i_frame_interval` defaults to **250** (was 50) in `CJSONPipeline`,
  `SharedCJSONPipeline` and `DeltaEncoder.is_i_frame_needed`. `None` or `0` disable
  periodic I-frames (initial I-frame and `request_resync()` only);
  `CJSONPipeline.i_frame_interval` is then `None`. Negative values, `bool` and
  non-integers still raise `ValueError`. Code that relied on the old default now
  gets fewer periodic checkpoints: pass `i_frame_interval=50` to keep the 5.3 behaviour.
- The wire protocol is unchanged (version string stays 5.3.0, schema 3).

### 5.3.0

Security and protocol
- Frames carry a session tag; frames from another session are rejected.
- Optional HMAC-SHA256 frame authentication (`hmac_key=` on `CJSONPipeline`,
  `SharedCJSONPipeline`, `CompactFrameDecoder`, `from_handshake`); constant-time
  verification; the key is wrapped in `HmacKey` and never shown by `repr`.
- Wire depth guard before parsing (512) and `RecursionError` → `ValueError`.
- `DataContract.redact_values=True` (default): diagnostics never echo raw values.
- `CompactFrameDecoder` is thread-safe; `-0.0` vs `0.0` is a real change.

Scalability
- `max_history` (1000) bounded results with exact `summary()` aggregates.
- `max_reasoning_history` (500) bounded steps/sources windows on both sides.
- `DeltaEncoder.encode_contribution` and `DeltaDecoder.apply_in_place`
  (O(|Δ|), atomic with rollback); `StateStore.commit_patch`.
- I-frame selection accounts for the reasoning checkpoint.
- `measure_baseline=False` by default; `apply(..., include_state=False)` and
  `apply_delta(..., return_state=False)` avoid O(|state|) copies.
- `EmbeddingEngine`: per-model thread-safe singleton, LRU cache (4096), any init
  error → lexical fallback (`backend_error`), lazy `numpy`.

Evaluation
- Shared tokenizer `cjson_context.similarity.content_tokens` (snake/camel/kebab case,
  acronyms, stop words, light stemming) used by engine and evaluator.
- New `LexicalSimilarity` backend; grounding cross-check (default threshold 0.25).

Breaking changes
- Wire schema 3 (`version 5.3.0`): 4/5-element frames; 5.2 peers rejected at
  negotiation. Handshake gains `auth` and `reasoning_window`.
- Removed `PipelineResult.json_baseline_tokens`, `PipelineResult.cjson_tokens`,
  `CJSONFrame.token_count`, `StateStore.update_reasoning`,
  `StateStore.get_reasoning_state`, `request_context(replay_from=)`.
- `PipelineResult.json_baseline_bytes` and savings percentages are `None`
  unless `measure_baseline=True`; `summary()["total_json_bytes"]` likewise.
- `CompactFrameDecoder.steps` / `.sources` are properties over bounded windows.
- Lexical backend name `lexical-jaccard` → `lexical`; scores are containment
  ratios; cross-check semantics are "fraction of grounded fields".
- Extras: `[tokenizer]` (alias `[benchmark]` kept), `[embeddings]` now pulls
  `numpy`; `numpy` is no longer a mandatory dependency. `setup.py` → `pyproject.toml`.
