# cjson-context validation report

> Historical report from the internal CJSON 5.4.0 line that became cjson-context 0.1.0
> (package renamed `cjson` -> `cjson_context`; code unchanged otherwise). Raw logs
> of that line (`measurements/`) are not shipped; the benchmarks in `benchmarks/` are
> reproducible. Current 0.1.0 results are in the CI runs.

All figures were measured on one machine (Linux x86-64). The development venv
uses Python 3.12.14; clean-install checks used Python 3.13.5 and 3.10.22. Raw
outputs are in `measurements/` and `benchmarks/`. 5.4.0 changes no wire
format: the 5.3.0 sections below (security guarantees, before/after, transport
benchmark) remain valid and are kept at the end.

## Automated checks, 5.4.0 (development venv, Python 3.12.14)

| Check | Result |
|---|---|
| `pytest -q` | **223 passed** (37 core, 14 evaluator, 15 i-frame interval, 2 industrial, 95 projection, 15 scalability, 31 security, 8 shared pipeline, 6 token optimizer); 5.3.0 had 113 |
| `ruff check .` | 0 errors |
| `ruff format --check .` | 38 files already formatted |
| `mypy --strict cjson_context` (`warn_unreachable`) | 0 errors in 17 files |
| `python -m build` | sdist + wheel built; the wheel holds `cjson_context/*` (with `projection.py` and `py.typed`) and the licence only: **0** entries under `tests/` |
| hard dependencies | none (`dependencies = []`; a test checks it) |

TDD evidence: `measurements/tdd_5.4.0_red.txt` (the 95 projection tests fail at
collection against the 5.3.0 code: `ImportError: cannot import name 'ContextProjector'`)
and `measurements/tdd_5.4.0_red_iframe.txt` (10 of the 15 interval tests fail
against 5.3.0); the implementation then made all of them pass.

## Clean-install checks (wheel only, tests run from a copy without `cjson_context/`)

| Environment | Result |
|---|---|
| Python 3.13.5, wheel, no extras (`numpy` and `tiktoken` absent) | **220 passed, 3 skipped** (LRU test needs `numpy`; two tests need `tiktoken`); projection runs with `token_counter_mode == "heuristic"` |
| Python 3.13.5, wheel `[tokenizer]` (`tiktoken` 0.14.0) | **222 passed, 1 skipped** (LRU test needs `numpy`) |
| Python 3.10.22 (minimum supported), wheel, no extras | **220 passed, 3 skipped** |

A first bare-venv run caught a real defect of the example (budgets tuned for
`tiktoken` made the heuristic counter, 3–4× higher, raise the intended fail-closed
`ValueError`); the example now scales its budgets by counter mode and the test
that runs it passes in every environment above.

## Context projection: guarantees and what the tests cover (`tests/test_projection.py`)

- exact selection of nested paths, whole subtrees, `workers.*` and `workers.*.status`
  wildcards, overlapping paths in any order, falsy values (`None`, `0`, `""`, `{}`, `False`);
  missing paths (`strict_required=False` → `missing_required`, `True` → `KeyError`);
- isolation: mutating the result, the state afterwards, or the delta never leaks
  either way; hostile paths (`__class__`, `__import__('os')`) are plain absent keys;
- the whole-state is never iterated (guard dict raises on `keys/items/values/iter`);
- budget: never exceeded for every budget from the full size down to the minimum,
  dropped paths are always a suffix of the priority list, a smaller lower-priority
  path never replaces a dropped higher-priority one, exact budget accepted,
  one token less raises `ValueError`, last delta ranked between required and optional;
  5 seeded fuzz cases; special-token text (`<|endoftext|>`) is safe;
- counter: `tiktoken` count equals the count of `to_prompt_block()`; the heuristic is
  never below the real count on 300 random strings + JSON; unknown encoding and
  missing `tiktoken` fall back to the heuristic;
- thread safety: 4 reader threads projecting while 4 writers submit 160 hops through
  `SharedCJSONPipeline` (no torn read, budget respected); 200 concurrent projections on a store;
- `StateStore.last_delta` is a copy, keeps its previous value when an apply fails,
  is cleared by `reset()`.

## Benchmarks added in 5.4.0 (Python 3.12.14, tiktoken 0.14.0, exact `cl100k_base`)

`benchmarks/benchmark_projection.py` → `benchmarks/benchmark_projection_5.4.0.json`
(table in `README.md`): **0 mismatch and 0 missing required path on 3,000 hops**
(6 architectures × 500 hops, every projection compared with an independent ground
truth); tokens read by the next agent **12.5× – 86.5×** fewer than `full_state_json`
and **1.23× – 70.8×** fewer than the state alone at 500 hops (3.5× – 22.4× and
1.1× – 15.9× at 100 hops).

Latency of `project_context` on a fixed selection (4 required, 3 optional paths,
last delta, `max_tokens=2000`; 2,000 calls per size):

| State size | JSON size | `tiktoken` p50 / p95 | heuristic p50 / p95 | tokens (exact / heuristic) |
|---:|---:|---:|---:|---:|
| 100 keys | 11.5 KB | 0.087 / 0.102 ms | 0.034 / 0.045 ms | 196 / 586 |
| 1,000 keys | 117 KB | 0.087 / 0.101 ms | 0.034 / 0.045 ms | 196 / 590 |
| **5,000 keys** | 594 KB | **0.088 / 0.102 ms** | 0.034 / 0.044 ms | 199 / 593 |
| 20,000 keys | 2.4 MB | 0.088 / 0.104 ms | 0.034 / 0.045 ms | 200 / 599 |

The cost does not depend on the state size. Per-architecture p50 is 0.076 – 0.145 ms
(A and D, with the largest contexts, exceed 0.1 ms; single outliers up to 7.1 ms).
An earlier version of `finalize_context` counted tokens once per optional path and
measured 0.27 ms p50 on 5,000 keys; counting the full candidate once (and
searching for the fitting prefix only on overflow) brought it to 0.088 ms.

`benchmarks/benchmark_iframe_interval.py` (total wire bytes, 500 hops): interval 50 /
250 = 3.26× (A), 1.67× (B), 3.01× (C), 1.52× (D), 1.66× (E), 1.84× (F); 250 / disabled
= 1.39×, 1.09×, 1.34×, 1.07×, 1.09×, 1.12×.

## Limits

- The heuristic counter is an upper bound (one token per byte), 3–4× too high on
  JSON: safe for a strict budget, wasteful. Use the `[tokenizer]` extra for exact counts
  (`cl100k_base` by default; other encodings need `tiktoken` to know them, otherwise
  the heuristic is used and reported).
- Exact counting is the dominant cost (measured 0.048 ms for a 180-token block).
- Keys containing `.` or equal to `*` cannot be addressed; arrays are atomic.
- On a receiver, `last_delta` after an I-frame is `{"snapshot": true}` (the difference
  is not computed); on the sender it is the real patch.
- `SharedCJSONPipeline.project_context` takes the commit lock, so projections and
  submissions are serialized.
- The semantic evaluator backend (`sentence-transformers`) was not measured.

---

# Carried over from 5.3.0 (unchanged by 5.4.0)

## Automated checks, 5.3.0 (development venv, Python 3.12.14)

| Check | Result |
|---|---|
| `pytest -q` | **113 passed** (37 core, 31 security, 15 scalability, 14 evaluator, 8 shared pipeline, 6 token optimizer, 2 industrial) |
| `ruff check .` | 0 errors (5.2.3 with the same configuration: 60) |
| `ruff format --check .` | 32 files already formatted (5.2.3: 20 files to reformat) |
| `mypy --strict cjson_context` (+ `warn_unreachable`) | 0 errors in 16 files (5.2.3: 193 errors, 197 with `warn_unreachable`) |
| `python -m build` | sdist + wheel built; the wheel holds only `cjson_context/*` (with `py.typed`) and `dist-info/licenses/LICENSE`, with no tests, benchmarks or examples |

`tests/test_industrial.py` contains a 10,000-pair randomized round-trip of nested
JSON states (type collisions such as `True`/`1`/`1.0`, `-0.0`, `null`, deletions,
lists) through encoder, compact wire and decoder, plus 16 concurrent HMAC
sessions in separate threads; both pass.

## Clean install checks (Python 3.13, wheel only, tests run from a copy without `cjson_context/`)

| Environment | Result |
|---|---|
| wheel, no extras (`numpy` and `tiktoken` absent) | 112 passed, 1 skipped (the LRU test needs `numpy`); example runs; `--require-tokenizer` fails with an install hint, as designed |
| wheel `[tokenizer]` (`tiktoken` 0.14.0, no `numpy`) | 112 passed, 1 skipped; benchmark bytes and tokens identical to the development run (e.g. realistic 12-hop: 2,770 B, 868 / 882 tokens) |

## Security guarantees (each covered by `tests/test_security.py`)

- A frame from another session is rejected (session tag) with or without HMAC.
- With `hmac_key`, any modified, truncated, MAC-less or wrongly keyed frame is
  rejected (`compare_digest`); a keyed receiver rejects an `auth: "none"` handshake.
- Without a key, frames are **not** authenticated: a tampered frame with a valid
  tag is accepted. HMAC is opt-in.
- Nesting above 512 levels in the wire and deep payloads raise `ValueError`,
  never `RecursionError` (100,000 levels tested).
- Contract diagnostics do not include raw values (`redact_values=True`).
- The key never appears in `repr` / `__dict__` output.
- Replay, gaps, duplicate keys and over-limit frames are still rejected.
- Limitations: no key exchange, encryption, rotation or replay protection
  across sessions; no transport-level acknowledgement.

## Before / after (same machine, same script `measurements/measure_before_after.py`)

| Metric | 5.2.3 | 5.3.0 |
|---|---:|---:|
| `tracemalloc` current after 2,000 hops | 36,527,542 B | 2,170,888 B |
| `tracemalloc` peak, 2,000 hops | 36,685,397 B | 2,201,026 B |
| results retained / reasoning steps retained | 2,000 / 2,000 | 1,000 / 500 |
| I-frame size after 2,000 hops | 41,827 B | 11,040 B |
| encode+decode p50 per hop, 100 / 1,000 / 5,000 keys | 0.3172 / 2.7806 / 13.7666 ms | 0.0237 / 0.0238 / 0.0255 ms |
| p95, same | 0.3748 / 3.6052 / 15.5108 ms | 0.0326 / 0.0341 / 0.0373 ms |
| frame from another session | accepted | rejected |
| 100,000-level nesting | `RecursionError` | `ValueError` |
| 12-hop example, default `Evaluator()` | cross-check 0/12, all evals passed 0/12 | cross-check 12/12, all evals passed 11/12 |

Remaining failure in the 12-hop example (expected): hop 3 `ADAPT_TOOL`
(`train_size` 672 outside the contract range [700, 800]); hop 6 `ADAPT_BOTH`
(`macro_signals` missing) are genuine contract violations in the example data.

## Evaluator sensitivity (`measurements/eval_sensitivity.py`)

Grounding threshold → hops passing the cross-check: 0.25 → 12, 0.333 → 11,
0.5 → 9, 0.667 → 8, 1.0 → 1. Negative controls: reasoning shifted by 6 hops →
1/12; off-topic reasoning → 0/12. The semantic (`sentence-transformers`) backend
was not measured.

## Transport benchmark

See `BENCHMARK_12_HOP.md` (4 regimes × 8 methods: bytes, exact tokens,
p50/p95 latency, peak memory) and `TOKENIZER_BENCHMARK.md`.

## Remaining production work

Authenticated key distribution, encryption, authorization, acknowledgement and
retransmission, and integration tests on the real transport and LLM tokenizer.
`CJSONPipeline` is not meant for concurrent calls; use `SharedCJSONPipeline`
for in-process fan-in, and an external broker for multi-process fan-in.
