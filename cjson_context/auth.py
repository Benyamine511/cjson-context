"""Session binding and optional HMAC-SHA256 frame authentication (CJSON 5.3).

Every compact frame carries a short *session tag* derived from the negotiated
session identifier. A receiver bound to another session rejects the frame.
The tag is a 48-bit SHA-256 prefix: it prevents accidental cross-session
application, not deliberate forgery. Authenticity against an active attacker
requires ``hmac_key``: the MAC covers a domain separator, the full session
identifier and the canonical JSON of ``[data, reasoning, signals]`` (frame
kind, sequence, payload, reasoning channel and co-adaptation codes). It is
verified in constant time with :func:`hmac.compare_digest`.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from typing import Any

MIN_KEY_BYTES = 16
SESSION_TAG_BYTES = 6
_DOMAIN = b"CJSON/5.3/frame\x00"


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def session_tag(session_id: str) -> str:
    """Return the short deterministic tag (8 base64url chars) for a session."""
    digest = hashlib.sha256(b"CJSON/5.3/session\x00" + session_id.encode("utf-8")).digest()
    return _b64(digest[:SESSION_TAG_BYTES])


class HmacKey:
    """Opaque holder so the secret never appears in ``repr``/``vars`` dumps."""

    __slots__ = ("_raw",)

    def __init__(self, raw: bytes) -> None:
        self._raw = raw

    def __repr__(self) -> str:
        return "HmacKey(<redacted>)"

    def mac(self, message: bytes) -> bytes:
        return hmac.new(self._raw, message, hashlib.sha256).digest()


def validate_key(key: object) -> HmacKey | None:
    """Validate an optional HMAC key (bytes, >= 16 bytes) and wrap it."""
    if key is None:
        return None
    if isinstance(key, HmacKey):
        return key
    if not isinstance(key, (bytes, bytearray)):
        raise TypeError("hmac_key must be bytes or None")
    if len(key) < MIN_KEY_BYTES:
        raise ValueError(f"hmac_key must contain at least {MIN_KEY_BYTES} bytes")
    return HmacKey(bytes(key))


def canonical_bytes(session_id: str, core: Any) -> bytes:
    """Canonical byte string covered by the MAC (independent of key order)."""
    try:
        body = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except RecursionError:
        raise ValueError("Frame nesting too deep to authenticate") from None
    sid = session_id.encode("utf-8")
    return _DOMAIN + len(sid).to_bytes(4, "big") + sid + body.encode("utf-8")


def compute_mac(key: HmacKey, session_id: str, core: Any) -> str:
    """HMAC-SHA256 over :func:`canonical_bytes`, base64url without padding."""
    return _b64(key.mac(canonical_bytes(session_id, core)))


def verify_mac(key: HmacKey, session_id: str, core: Any, mac: object) -> None:
    """Raise ``ValueError`` unless ``mac`` authenticates ``core`` for the session."""
    if not isinstance(mac, str):
        raise ValueError("Frame MAC must be a string")  # noqa: TRY004 - wire input: ValueError contract
    expected = compute_mac(key, session_id, core)
    if not hmac.compare_digest(expected.encode("ascii"), mac.encode("utf-8", "replace")):
        raise ValueError("Frame MAC verification failed")
