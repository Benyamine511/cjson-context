# CJSON 5.3.0 — multi-reference benchmark report (12-hop and synthetic regimes)

Produced by `python benchmarks/benchmark_transport.py --require-tokenizer`
(5 repeats for latency) on one machine: Python 3.12.14, `tiktoken` 0.14.0,
Linux x86-64. The same script was also run against the untouched 5.2.3 tree
(`--root <5.2.3>`); its CJSON row is shown as "cjson 5.2.3". Raw data:
`benchmarks/benchmark_results.json`.

## Method

Every method is simulated end to end from the same per-hop contributions:
sender encode → wire → receiver decode → state reconstruction, with an
assertion that the receiver's state equals the sender's.

| Method | What travels each hop |
|---|---|
| `cjson` / `cjson_hmac` | CJSON compact frame (+ one-time handshake), without / with HMAC-SHA256 |
| `full_state_json` | complete cumulative state + accumulated steps/sources + confidence (the 5.2.x reference) |
| `hop_delta_json` | the hop's contribution only: data, delete paths, steps, confidence, sources |
| `rfc7386_merge_patch` | RFC 7386 JSON Merge Patch of the message document between consecutive hops |
| `full_state_gzip`, `hop_delta_gzip` | the JSON message gzip-compressed per message (level 9) |
| `full_state_zlib_stream` | the full-state JSON through one stateful deflate stream (`Z_SYNC_FLUSH` per message) |

- Bytes: all messages of the run (+ CJSON handshake once).
- Tokens: exact `cl100k_base` / `o200k_base` counts of every text message;
  not applicable to compressed binary messages (they cannot enter an LLM context).
- Latency: per hop, encode + decode, p50/p95 over 5 repeats. CJSON latency runs
  use a pass-through evaluator so that only transport cost is compared; the
  realistic regime's byte/token/evaluation figures use the default `Evaluator()`.
- Peak memory: `tracemalloc` peak of one complete run (sender + receiver).

Regimes: `realistic_12hop` (the README anomaly-detection example),
`sparse_30hop_1000keys_1change`, `dense_30hop_200keys_200changes` (every key
changes every hop) and `large_30hop_5000keys_10changes`. Each synthetic hop also
carries one reasoning step and one source.

## Results

### realistic_12hop (12 hops)

| method | bytes | tokens cl100k | tokens o200k | p50 ms/hop | p95 ms/hop | peak memory KiB |
|---|---:|---:|---:|---:|---:|---:|
| cjson 5.2.3 (same script) | 5,746 | 1,711 | 1,758 | 0.2397 | 0.3571 | 54 |
| cjson 5.3.0 | 2,770 | 868 | 882 | 0.1013 | 0.1241 | 53 |
| cjson_hmac 5.3.0 | 3,329 | 1,251 | 1,242 | 0.1234 | 0.1496 | 54 |
| full_state_json | 13,494 | 3,482 | 3,550 | 0.0222 | 0.031 | 292 |
| hop_delta_json | 2,819 | 735 | 767 | 0.0135 | 0.0173 | 278 |
| rfc7386_merge_patch | 9,373 | 2,185 | 2,227 | 0.0657 | 0.0953 | 288 |
| full_state_gzip | 7,225 | n/a | n/a | 0.0711 | 0.1093 | 576 |
| hop_delta_gzip | 2,159 | n/a | n/a | 0.0338 | 0.0425 | 569 |
| full_state_zlib_stream | 1,548 | n/a | n/a | 0.0429 | 0.0591 | 347 |

Evaluation (default `Evaluator()`): 5.2.3 {"evaluator": "default Evaluator()", "cross_check_passed": 0, "reasoning_eval_passed": 6, "all_evals_passed": 0, "signals": {"ADAPT_BOTH": 12, "ADAPT_AGENT": 6, "ADAPT_TOOL": 1}}; 5.3.0 {"evaluator": "default Evaluator()", "cross_check_passed": 12, "reasoning_eval_passed": 12, "all_evals_passed": 11, "signals": {"STABLE": 10, "ADAPT_TOOL": 1, "ADAPT_BOTH": 1}}

### sparse_30hop_1000keys_1change (30 hops)

| method | bytes | tokens cl100k | tokens o200k | p50 ms/hop | p95 ms/hop | peak memory KiB |
|---|---:|---:|---:|---:|---:|---:|
| cjson 5.2.3 (same script) | 38,598 | 14,250 | 15,281 | 16.1598 | 21.4509 | 1,766 |
| cjson 5.3.0 | 38,965 | 14,440 | 15,471 | 0.0735 | 0.1278 | 1,294 |
| cjson_hmac 5.3.0 | 40,352 | 15,406 | 16,399 | 0.0947 | 0.1608 | 1,303 |
| full_state_json | 1,087,209 | 395,400 | 425,430 | 0.571 | 0.6024 | 1,235 |
| hop_delta_json | 39,427 | 14,216 | 15,275 | 0.0095 | 0.0336 | 1,054 |
| rfc7386_merge_patch | 51,158 | 17,737 | 18,771 | 2.6023 | 2.9484 | 1,505 |
| full_state_gzip | 224,963 | n/a | n/a | 2.2663 | 2.318 | 1,242 |
| hop_delta_gzip | 10,995 | n/a | n/a | 0.026 | 0.0691 | 1,285 |
| full_state_zlib_stream | 221,871 | n/a | n/a | 5.6238 | 6.2578 | 1,274 |

### dense_30hop_200keys_200changes (30 hops)

| method | bytes | tokens cl100k | tokens o200k | p50 ms/hop | p95 ms/hop | peak memory KiB |
|---|---:|---:|---:|---:|---:|---:|
| cjson 5.2.3 (same script) | 126,267 | 55,789 | 61,791 | 4.8022 | 5.6245 | 2,006 |
| cjson 5.3.0 | 126,634 | 55,979 | 61,981 | 1.6087 | 1.7493 | 1,911 |
| cjson_hmac 5.3.0 | 128,021 | 56,916 | 62,872 | 1.8172 | 1.9215 | 1,950 |
| full_state_json | 236,577 | 88,765 | 94,795 | 0.2137 | 0.3596 | 468 |
| hop_delta_json | 115,554 | 49,984 | 50,243 | 0.2494 | 0.3693 | 491 |
| rfc7386_merge_patch | 128,097 | 53,505 | 53,739 | 0.9422 | 1.6953 | 541 |
| full_state_gzip | 48,045 | n/a | n/a | 0.3655 | 0.4547 | 694 |
| hop_delta_gzip | 28,543 | n/a | n/a | 0.3585 | 0.4356 | 733 |
| full_state_zlib_stream | 28,021 | n/a | n/a | 0.4654 | 1.6384 | 501 |

### large_30hop_5000keys_10changes (30 hops)

| method | bytes | tokens cl100k | tokens o200k | p50 ms/hop | p95 ms/hop | peak memory KiB |
|---|---:|---:|---:|---:|---:|---:|
| cjson 5.2.3 (same script) | 200,238 | 80,819 | 86,111 | 81.136 | 86.1561 | 8,230 |
| cjson 5.3.0 | 200,605 | 81,009 | 86,301 | 0.1594 | 0.2747 | 6,551 |
| cjson_hmac 5.3.0 | 201,992 | 81,948 | 87,192 | 0.1892 | 0.3044 | 6,546 |
| full_state_json | 5,770,652 | 2,316,095 | 2,466,125 | 3.0505 | 5.3488 | 5,122 |
| hop_delta_json | 200,545 | 80,524 | 85,583 | 0.0243 | 0.1712 | 4,228 |
| rfc7386_merge_patch | 212,682 | 84,045 | 89,079 | 13.2283 | 16.0235 | 6,381 |
| full_state_gzip | 1,068,460 | n/a | n/a | 15.4322 | 17.2333 | 5,158 |
| hop_delta_gzip | 39,995 | n/a | n/a | 0.0463 | 0.2265 | 4,262 |
| full_state_zlib_stream | 1,064,042 | n/a | n/a | 17.8901 | 19.8406 | 5,190 |

## Interpretation

**Where CJSON wins**

- Versus retransmitting the full state (`full_state_json`): 4.9× fewer bytes on
  the realistic run, 28–29× on the sparse and large states, 1.9× on the dense
  one; tokens follow (4.0×, 27–29×, 1.6×).
- Versus RFC 7386: smaller in every regime, explicit deletions (no `null`
  tombstone, so `null` stays an ordinary value), and much faster on large
  states because 5.3 derives the patch from the contribution instead of
  diffing whole documents (0.16 vs 13.2 ms p50 at 5,000 keys).
- What the size tables do not show, and why a session protocol exists:
  sequence numbers with gap/replay rejection, I/P checkpoints for recovery and
  late joiners, session binding and optional HMAC integrity, a deduplicated
  reasoning channel and in-band evaluation diagnostics.

**Where CJSON is comparable or worse**

- A hand-written per-hop contribution (`hop_delta_json`) is within 2 % of
  CJSON's bytes on three regimes and 9.6 % smaller on the dense regime (CJSON
  wraps every nested change in a patch node), is 13–15 % cheaper in tokens on
  the realistic run (735 vs 868 `cl100k`, 767 vs 882 `o200k`) and is faster. It offers none of the
  session guarantees above and assumes a reliable, ordered transport.
- Binary compression is much smaller in bytes when the payload never enters an
  LLM context: `full_state_zlib_stream` 1,548 B on the realistic run,
  `hop_delta_gzip` / zlib stream ≈ 28 KB on the dense run.
- On the dense regime CJSON's encode+decode (1.61 ms p50) is slower than the
  references (0.21–0.94 ms) and CJSON keeps more memory everywhere (two state
  copies, bounded history and reasoning windows).
- 5.3 frames are 11 bytes larger than 5.2.3 frames (session tag); HMAC adds
  46 bytes (≈ 30–32 tokens) per frame.

**5.2.3 → 5.3.0 on the same script**: realistic run 5,746 → 2,770 bytes and
1,711 → 868 `cl100k` tokens (the 5.2.3 frames were inflated by failure
diagnostics from the broken evaluator); p50 latency at 5,000 keys
81.1 → 0.16 ms; cross-check 0/12 → 12/12.

## Previous claim, corrected

5.2.3 reported "68.2 % fewer bytes" against `full_state_json` only. That figure
was reproducible but compared against the most expensive reference, and more
than half of the CJSON bytes (56.8 %, measured in the initial audit) were failure diagnostics caused by the evaluator
bug. The comparison above includes the minimal and compressed references.
