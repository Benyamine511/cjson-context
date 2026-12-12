# CJSON 5.3 compact wire specification

## 1. Session setup

A session negotiates protocol identity once. The reference handshake is:

```json
{"protocol":{"protocol":"CJSON","version":"5.3.0","delta_format":"tree_v1","schema_version":3},"session_id":"s1","auth":"none","reasoning_window":500}
```

- `auth` is `"none"` or `"hmac-sha256"`. A receiver configured with a key
  rejects an `"none"` handshake and vice versa (no silent downgrade).
- `reasoning_window` is the size of the bounded steps/sources windows
  (section 5.1); the receiver adopts it.
- Peers reject a mismatched protocol name, major version, delta format or
  schema version. 5.2 peers (schema 2) are therefore rejected at negotiation.
- The handshake itself is not authenticated by CJSON; exchange it over an
  authenticated channel (TLS, signed configuration...). The HMAC key is
  provisioned out of band and is never transmitted.

## 2. Compact frame

A 5.3 frame is a four- or five-element JSON array:

```json
[["P",2,[{"score":0.9}]],[7,["computed score"],-0.1,["db"]],[0],"efPvj90B"]
[["P",2,[{"score":0.9}]],[7,["computed score"],-0.1,["db"]],[0],"efPvj90B","<43-char base64url HMAC>"]
```

- Element 0 — data frame `[kind, sequence, payload, optional_data_diagnostic]`.
  `kind` is `I` (complete snapshot) or `P` (incremental `tree_v1` patch);
  `sequence` is a positive integer, contiguous for P-frames.
- Element 1 — reasoning payload `[presence_mask, ...values]`:
  - bit 0 (`1`): new reasoning steps (array of strings);
  - bit 1 (`2`): confidence (absolute on the first frame and on checkpoints,
    otherwise a delta from the last transmitted anchor);
  - bit 2 (`4`): sources added (array of strings);
  - bit 3 (`8`): contract-required sources missing (array of strings);
  - bit 4 (`16`): diagnostics object with short keys `g` (reasoning
    ground truth), `s` (self-evaluation), `x` (cross-check);
  - bit 5 (`32`): full reasoning checkpoint. When set, bits 0, 1 and 2 are
    required and carry the complete reasoning window, absolute confidence and
    the complete sources window, **in window insertion order**. I-frames MUST
    set this bit; P-frames MUST NOT.
  Values appear in ascending bit order; unset fields are omitted.
- Element 2 — co-adaptation signal codes, sorted and unique:
  `0=STABLE`, `1=ADAPT_AGENT`, `2=ADAPT_TOOL`, `3=ADAPT_BOTH`.
- Element 3 — **session tag**: base64url (no padding) of the first 6 bytes of
  `SHA-256("CJSON/5.3/session\0" || utf8(session_id))`. A receiver MUST
  reject a frame whose tag differs from its bound session's tag (§1 isolation).
  The 48-bit tag prevents accidental cross-session application; it is not a
  security mechanism against an active attacker (use the MAC).
- Element 4 — **MAC** (present if and only if the session is authenticated).

The optional fourth element of the data frame carries failed data-contract
diagnostics only. Since 5.3 these diagnostics do not contain raw field values by
default (`DataContract.redact_values=True`): they state the field, the violated
rule and the value's JSON type, e.g. `"salary: <redacted int> outside expected
range [0, 10]"`.

## 2.1 Equivalent top-level envelopes

- Positional array (canonical default): `[data, reasoning, signals, tag(, mac)]`.
- Short-key object: `{"d": data, "r": reasoning, "c": signals, "s": tag(, "m": mac)}`.

The receiver rejects short-object envelopes with missing or extra keys.

## 2.2 Authentication (optional, HMAC-SHA256)

```
mac = base64url_nopad( HMAC-SHA256( key,
        "CJSON/5.3/frame\0" || uint32_be(len(sid)) || utf8(sid) ||
        utf8( JSON(core, sort_keys, separators=(",", ":"), ensure_ascii=False) ) ) )
core = [data, reasoning, signals]
```

- The MAC covers the full session id (not only the tag), the frame kind, the
  sequence, the payload, the whole reasoning channel and the signals. Keys are
  sorted, so the MAC is independent of the serialization variant chosen by
  `TokenCostOptimizer`.
- Keys must be at least 16 bytes (32 random bytes recommended). Verification
  uses `hmac.compare_digest` (constant time) and happens before any semantic
  processing; failures raise `ValueError` and leave the receiver unchanged.
- Within a session, replays are rejected by sequence rules (§4). A frame
  replayed into another session fails the tag check and the MAC (the MAC
  binds the full session id). Reusing a session id with the same key across
  independent sessions is not protected: use a fresh session id per session.
- The MAC adds 46 bytes per frame (≈ 30–32 tokens per frame with
  `cl100k_base`/`o200k_base`, measured: 12-hop run 868 → 1,251 `cl100k`).

## 3. Recursive tree delta (`tree_v1`)

A patch node uses one to three positional components:

```json
[<sets_object>]
[<sets_object>, <deleted_keys_array>]
[<sets_object>, <deleted_keys_array>, <nested_patch_object>]
```

Trailing empty components are omitted. The no-op patch is `[]`.

- `sets_object`: keys to add or replace with complete JSON values.
- `deleted_keys_array`: keys to remove from the current object.
- `nested_patch_object`: keys whose existing object values are recursively patched using another patch node.
- A key may occur in only one of the three operation locations at a given node.
- Arrays and scalar values are atomic; arrays are replaced, never patched by index.
- Empty objects, `null`, booleans, finite numbers and strings are ordinary user values.
- Object keys are sorted by the encoder for deterministic output.
- A nested patch may only target an existing object. Empty trailing components are non-canonical and rejected. A malformed patch fails atomically.

Example: from `{"profile":{"name":"Ada","age":35},"active":true}` to `{"profile":{"name":"Ada Lovelace"},"active":true}`:

```json
[{},[],{"profile":[{"name":"Ada Lovelace"},["age"]]}]
```

The user key `$delete` has no control meaning. There is no tombstone sentinel in the data namespace.

## 4. State and recovery rules

- The first data frame MUST be an I-frame.
- P-frames MUST be contiguous; duplicates, replays and gaps are rejected
  without state mutation (P-frames are applied in place with an undo log).
- A later I-frame with a greater sequence may resynchronize the receiver.
- The sender should issue a recovery I-frame after a detected gap;
  `request_resync()` forces the next hop to be a checkpoint.
- The sender chooses an I-frame earlier than the configured interval whenever
  the P-frame (patch + reasoning delta) is no smaller than the I-frame
  (snapshot + reasoning checkpoint). 5.2 compared data sizes only.

## 5. Reasoning confidence semantics

The first reasoning frame and every I-frame checkpoint transmit absolute confidence and the complete accumulated reasoning context. A checkpoint resets the receiver's reconstructed reasoning state. P-frame reasoning updates transmit a delta relative to the last transmitted confidence only when the absolute difference reaches the configured threshold (default 0.05). Smaller changes are suppressed; the receiver's reconstructed confidence therefore differs from the current local confidence by less than the threshold. The sender retains the last transmitted anchor so suppressed changes cannot accumulate without bound.

## 5.1 Bounded reasoning windows

Sender and receiver keep the last `reasoning_window` (default 500) distinct
steps and sources in insertion-ordered FIFO windows. The sender transmits a
step only if it is not in its window; both sides insert the same items in the
same order (sources in sorted order within a frame), so the windows stay
identical without transmitting evictions. A step evicted and seen again is
re-sent once. Checkpoints carry the window, so their size is bounded.

## 6. JSON value and safety domain

The state supports JSON values only: null, booleans, strings, finite numbers,
arrays and objects with string keys. `0.0` and `-0.0` are distinct values (a
sign change produces a patch). Limits: value depth 128, patch depth 128,
100,000 keys per object, 100,000 array items. The strict JSON entry point
(`apply_json`) rejects payloads over its byte ceiling (8 MiB default),
nesting deeper than 512 levels (checked linearly before parsing), duplicate
keys and `NaN`/`Infinity`; a `RecursionError` can no longer escape (it is
converted to `ValueError`).

## 7. Compatibility

5.3 uses `tree_v1` with schema version 3. It is not wire-compatible with 5.2
(schema 2: no session tag, no MAC); negotiation fails closed between the two.
The inner `tree_v1` patch format and the reasoning mask are unchanged.
