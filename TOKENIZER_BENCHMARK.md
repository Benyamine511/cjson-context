# Exact tokenizer benchmark and optimizer (CJSON 5.3.0)

## Install and run

```bash
python -m pip install -e ".[tokenizer,dev]"
python benchmarks/benchmark_transport.py --require-tokenizer
```

`--require-tokenizer` exits with an error if `tiktoken` is absent, so a run can
never be mistaken for a token benchmark. Tokens are counted exactly with
`tiktoken` (`cl100k_base`, `o200k_base`); they are never estimated from bytes.

## Measured totals (tiktoken 0.14.0, Python 3.12.14)

Whole run, including the one-time CJSON handshake:

| Regime | CJSON 5.3.0 cl100k / o200k | CJSON + HMAC | full_state_json | hop_delta_json | RFC 7386 |
|---|---:|---:|---:|---:|---:|
| realistic 12-hop | 868 / 882 | 1,251 / 1,242 | 3,482 / 3,550 | 735 / 767 | 2,185 / 2,227 |
| sparse 30 hops, 1,000 keys | 14,440 / 15,471 | 15,406 / 16,399 | 395,400 / 425,430 | 14,216 / 15,275 | 17,737 / 18,771 |
| dense 30 hops, 200 keys | 55,979 / 61,981 | 56,916 / 62,872 | 88,765 / 94,795 | 49,984 / 50,243 | 53,505 / 53,739 |
| large 30 hops, 5,000 keys | 81,009 / 86,301 | 81,948 / 87,192 | 2,316,095 / 2,466,125 | 80,524 / 85,583 | 84,045 / 89,079 |

For comparison, the same script on 5.2.3 gives 1,711 / 1,758 tokens on the
realistic run (its frames carried failure diagnostics from the broken evaluator).

Observations:

- CJSON never beats the minimal per-hop contribution in tokens: it is
  0.6–18 % more expensive with `cl100k_base` and 0.8–23 % with `o200k_base`
  (largest gaps: realistic and dense regimes), but 1.6–29× cheaper than
  retransmitting the full state.
- The HMAC tag is a 43-character base64url string that tokenizes poorly:
  about 30–32 extra tokens per frame. Authenticate only when frames cross a
  trust boundary.

## TokenCostOptimizer

`TokenCostOptimizer` still compares lossless serializations (positional array
vs short-key object envelope × compact/ASCII/sorted variants). On the 5.3.0
realistic run it selected `positional_unicode` for 11 frames and
`positional_sorted_unicode` for one, with **zero token saving** versus the
canonical serialization (883 → 883 `cl100k`, 897 → 897 `o200k`, session id
`benchmark-12hop`; `measurements/optimizer_12hop.py`). The MAC is computed over
sorted-key canonical JSON, so every candidate stays verifiable.

## Limitation

No schema dictionaries, tokenizer-specific opcodes or binary wire format are
implemented. No token-savings percentage is guaranteed; record Python, tiktoken
and tokenizer versions when sharing results.
