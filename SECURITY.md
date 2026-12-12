# Security policy

cjson-context carries shared state between agents and offers session isolation and optional
HMAC-SHA256 frame authentication: a flaw that bypasses a documented guarantee is treated as a priority.

## Reporting a vulnerability

**Do not open a public issue.** Write to
**[mazouni.benyamine0@gmail.com](mailto:mazouni.benyamine0@gmail.com)** with the subject
"cjson-context security", including:

- the version (`python -c "import cjson_context; print(cjson_context.__version__)"`);
- a minimal script that reproduces the problem;
- what you observed, what you expected, and the impact as you see it.

Do not send keys, real personal data or production data. Reports concern the repository
https://github.com/Benyamine511/cjson-context.

## Supported versions

Fixes are made on the latest published version (currently the 0.1 series). A release that
fixes a vulnerability says so in the [CHANGELOG](CHANGELOG.md).

## What is a vulnerability

Any bypass of a guarantee described in the documentation, for example:

- a frame from another session, or a tampered / unsigned frame when an `hmac_key` is set,
  that is accepted by a receiver;
- a payload that exhausts memory or stack instead of failing closed with `ValueError`;
- a raw value that leaks into a diagnostic while `redact_values=True`;
- a projection that exceeds its `max_tokens` budget or exposes a path outside the spec.

## What is not

HMAC protects integrity and authenticity of frames, not confidentiality: frames are not
encrypted. Replay protection is the strict sequence number within a session. Key
management is up to the caller.
