"""Append-only HMAC-SHA256 chained audit log for governed MCP operations."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from .tokens import canonical_json

GENESIS_HASH = "0" * 64


@dataclass(frozen=True)
class AuditEntry:
    """Single immutable audit record linked to the previous entry by HMAC-SHA256."""

    seq: int
    timestamp_utc: str
    role: str
    operation: str
    target: str
    decision: str
    reason: str
    raw_tokens: int
    filtered_tokens: int
    latency_ms: float
    prev_hash: str
    entry_hmac: str

    def payload_dict(self) -> dict[str, Any]:
        """Return the signed fields of this entry (excluding entry_hmac)."""
        d = asdict(self)
        d.pop("entry_hmac", None)
        return d


class AuditLog:
    """Thread-safe, append-only HMAC-SHA256 chained audit log.

    Never stores secret values, arguments, or response payloads -- only metadata,
    decisions, token counts, and latencies.
    """

    def __init__(self, hmac_key: bytes | None = None) -> None:
        if hmac_key is not None and len(hmac_key) < 16:
            raise ValueError("hmac_key must be at least 16 bytes")
        self._key: bytes = hmac_key if hmac_key is not None else secrets.token_bytes(32)
        self._entries: list[AuditEntry] = []
        self._lock = threading.Lock()

    @property
    def entries(self) -> tuple[AuditEntry, ...]:
        with self._lock:
            return tuple(self._entries)

    def _sign(self, payload: dict[str, Any]) -> str:
        msg = canonical_json(payload).encode("utf-8")
        return hmac.new(self._key, msg, hashlib.sha256).hexdigest()

    def record(
        self,
        *,
        role: str,
        operation: str,
        target: str,
        decision: str,
        reason: str,
        raw_tokens: int = 0,
        filtered_tokens: int = 0,
        latency_ms: float = 0.0,
    ) -> AuditEntry:
        """Append a signed entry to the chain and return it."""
        with self._lock:
            seq = len(self._entries) + 1
            prev_hash = self._entries[-1].entry_hmac if self._entries else GENESIS_HASH
            ts = datetime.now(timezone.utc).isoformat()
            raw_toks = int(raw_tokens)
            filt_toks = int(filtered_tokens)
            lat = round(float(latency_ms), 3)
            payload: dict[str, Any] = {
                "seq": seq,
                "timestamp_utc": ts,
                "role": role,
                "operation": operation,
                "target": target,
                "decision": decision,
                "reason": reason,
                "raw_tokens": raw_toks,
                "filtered_tokens": filt_toks,
                "latency_ms": lat,
                "prev_hash": prev_hash,
            }
            sig = self._sign(payload)
            entry = AuditEntry(
                seq=seq,
                timestamp_utc=ts,
                role=role,
                operation=operation,
                target=target,
                decision=decision,
                reason=reason,
                raw_tokens=raw_toks,
                filtered_tokens=filt_toks,
                latency_ms=lat,
                prev_hash=prev_hash,
                entry_hmac=sig,
            )
            self._entries.append(entry)
            return entry

    def verify_chain(self) -> tuple[bool, str]:
        """Verify sequence continuity, hash links, and constant-time HMACs for all entries."""
        with self._lock:
            snapshot = list(self._entries)
        expected_prev = GENESIS_HASH
        for idx, entry in enumerate(snapshot, start=1):
            if entry.seq != idx:
                return False, f"sequence mismatch at index {idx}: got seq={entry.seq}"
            if entry.prev_hash != expected_prev:
                return False, f"broken hash chain at seq={entry.seq}"
            expected_sig = self._sign(entry.payload_dict())
            if not hmac.compare_digest(entry.entry_hmac, expected_sig):
                return False, f"invalid HMAC at seq={entry.seq}"
            expected_prev = entry.entry_hmac
        return True, f"ok ({len(snapshot)} entries verified)"
