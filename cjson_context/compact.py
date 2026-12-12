"""Decoder for CJSON 5.3 compact dual-channel frames."""

from __future__ import annotations

import json
import math
import re
import threading
from typing import Any

from ._window import DEFAULT_REASONING_WINDOW, BoundedOrderedSet, check_window
from .auth import HmacKey, session_tag, validate_key, verify_mac
from .protocol import ProtocolOffer, negotiate
from .state_store import StateStore

MAX_FRAME_BYTES = 8 * 1024 * 1024
# Maximum JSON nesting accepted on the wire. Data values are additionally
# limited to delta.MAX_VALUE_DEPTH; this guard runs *before* json.loads so
# hostile input never reaches the recursive parser.
MAX_WIRE_DEPTH = 512
AUTH_NONE = "none"
AUTH_HMAC = "hmac-sha256"

_SIGNAL_NAMES = {0: "STABLE", 1: "ADAPT_AGENT", 2: "ADAPT_TOOL", 3: "ADAPT_BOTH"}
_STRING_RE = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"', re.DOTALL)
_BRACKETS = str.maketrans({"[": "(", "{": "(", "]": ")", "}": ")"})


def _nesting_exceeds(text: str, limit: int) -> bool:
    """Linear scan: True if bracket nesting (outside strings) exceeds ``limit``."""
    skeleton = _STRING_RE.sub("", text).translate(_BRACKETS)
    if skeleton.count("(") <= limit:
        return False
    depth = 0
    for ch in skeleton:
        if ch == "(":
            depth += 1
            if depth > limit:
                return True
        elif ch == ")":
            depth -= 1
    return False


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON object key: {key!r}")
        out[key] = value
    return out


def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-standard JSON numeric constant: {value}")


def _unique_strings(value: Any, what: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(x, str) for x in value) or len(set(value)) != len(value):
        raise ValueError(f"{what} must be unique strings")
    return value


class CompactFrameDecoder:
    """Reconstruct data and reasoning state from compact frames (thread-safe).

    Each frame must carry the session tag of the bound session; with
    ``hmac_key`` it must also carry a valid HMAC-SHA256. Confidence values
    after the first are deltas from the previously reconstructed confidence.
    """

    def __init__(
        self,
        session_id: str,
        hmac_key: bytes | HmacKey | None = None,
        max_reasoning_history: int = DEFAULT_REASONING_WINDOW,
    ) -> None:
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("session_id must be a non-empty string")
        self._key = validate_key(hmac_key)
        self._lock = threading.RLock()
        self.data_store = StateStore(session_id)
        self.session_id = session_id
        self._tag = session_tag(session_id)
        window = check_window(max_reasoning_history)
        self._steps = BoundedOrderedSet(window)
        self._sources = BoundedOrderedSet(window)
        self.confidence: float | None = None
        self.last_sources_missing: list[str] = []
        self.last_diagnostics: dict[str, Any] = {}
        self.last_signals: list[str] = []

    def __repr__(self) -> str:
        return f"CompactFrameDecoder(session_id={self.session_id!r}, authenticated={self._key is not None})"

    @property
    def authenticated(self) -> bool:
        return self._key is not None

    @property
    def steps(self) -> list[str]:
        """Reasoning steps in the bounded window (same window as the sender)."""
        return self._steps.as_list()

    @property
    def sources(self) -> set[str]:
        return set(self._sources)

    @property
    def state(self) -> dict[str, Any]:
        return self.data_store.get_state()

    @property
    def seq(self) -> int:
        return self.data_store.seq

    @classmethod
    def from_handshake(
        cls,
        handshake: object,
        local_offer: ProtocolOffer | None = None,
        hmac_key: bytes | HmacKey | None = None,
    ) -> CompactFrameDecoder:
        if not isinstance(handshake, dict) or set(handshake) != {"protocol", "session_id", "auth", "reasoning_window"}:
            raise ValueError("Malformed CJSON session handshake")
        remote = ProtocolOffer.from_dict(handshake["protocol"])
        negotiate(local_offer or ProtocolOffer(), remote)
        session_id = handshake["session_id"]
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("Invalid session identifier")
        expected_auth = AUTH_HMAC if hmac_key is not None else AUTH_NONE
        if handshake["auth"] != expected_auth:
            raise ValueError("Authentication mode mismatch between peers")
        window = handshake["reasoning_window"]
        check_window(window, "reasoning_window")
        return cls(session_id, hmac_key=hmac_key, max_reasoning_history=window)

    def apply_json(
        self, payload: str | bytes, max_bytes: int = MAX_FRAME_BYTES, include_state: bool = True
    ) -> dict[str, Any]:
        """Strictly parse and apply one UTF-8 JSON frame.

        Rejects duplicate keys, NaN/Infinity, oversize payloads and excessive
        nesting (checked linearly before parsing) with ``ValueError``.
        """
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
            raise ValueError("max_bytes must be a positive integer")
        if isinstance(payload, str):
            raw = payload.encode("utf-8")
        elif isinstance(payload, bytes):
            raw = payload
        else:
            raise TypeError("payload must be str or bytes")
        if len(raw) > max_bytes:
            raise ValueError("CJSON frame exceeds configured byte limit")
        text = raw.decode("utf-8")
        if _nesting_exceeds(text, MAX_WIRE_DEPTH):
            raise ValueError(f"CJSON frame nesting exceeds {MAX_WIRE_DEPTH} levels")
        try:
            frame = json.loads(text, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant)
        except RecursionError:
            raise ValueError("CJSON frame nesting too deep") from None
        return self.apply(frame, include_state=include_state)

    def _split(self, frame: object) -> tuple[Any, Any, Any, Any, Any]:
        mac: Any = None
        if isinstance(frame, dict):
            keys = set(frame)
            if keys not in ({"d", "r", "c", "s"}, {"d", "r", "c", "s", "m"}):
                raise ValueError("Short-object CJSON frame must contain exactly d, r, c, s and optional m")
            data, reasoning, signals, tag = frame["d"], frame["r"], frame["c"], frame["s"]
            has_mac = "m" in frame
            mac = frame.get("m")
        elif isinstance(frame, list) and len(frame) in (4, 5):
            data, reasoning, signals, tag = frame[:4]
            has_mac = len(frame) == 5
            mac = frame[4] if has_mac else None
        else:
            raise ValueError("Compact CJSON 5.3 frame must be [data, reasoning, signals, session_tag(, mac)]")
        if tag != self._tag:
            raise ValueError("Frame belongs to another session (session tag mismatch)")
        if self._key is None and has_mac:
            raise ValueError("Frame carries a MAC but this receiver has no hmac_key (configuration mismatch)")
        if self._key is not None:
            if not has_mac:
                raise ValueError("Missing frame MAC on an authenticated session")
            verify_mac(self._key, self.session_id, [data, reasoning, signals], mac)
        return data, reasoning, signals, tag, mac

    def apply(self, frame: object, include_state: bool = True) -> dict[str, Any]:
        """Verify and apply one frame. ``include_state=False`` skips the O(|state|)
        deep copy of the reconstructed state in the returned summary."""
        try:
            with self._lock:
                return self._apply_locked(frame, include_state)
        except RecursionError:
            raise ValueError("CJSON frame nesting too deep") from None

    def _apply_locked(self, frame: object, include_state: bool) -> dict[str, Any]:
        data, reasoning, signals, _tag, _mac = self._split(frame)
        if not isinstance(data, list) or len(data) not in (3, 4) or data[0] not in ("I", "P"):
            raise ValueError("Malformed compact data frame")
        kind, seq, payload = data[:3]
        data_diagnostic = data[3] if len(data) == 4 else {}
        if len(data) == 4 and (not isinstance(data_diagnostic, dict) or data_diagnostic.get("pass", True)):
            raise ValueError("Invalid compact data diagnostic")
        if isinstance(seq, bool) or not isinstance(seq, int) or seq < 1:
            raise ValueError("Invalid compact frame sequence")
        if not isinstance(reasoning, list) or not reasoning:
            raise ValueError("Malformed compact reasoning payload")
        mask = reasoning[0]
        if isinstance(mask, bool) or not isinstance(mask, int) or mask < 0 or mask & ~63:
            raise ValueError("Invalid reasoning presence mask")
        is_snapshot = bool(mask & 32)
        if (kind == "I") != is_snapshot:
            raise ValueError("I-frames require a reasoning checkpoint; P-frames must carry a reasoning delta")
        if is_snapshot and (mask & 7) != 7:
            raise ValueError("Reasoning checkpoint requires complete steps, confidence and sources")
        expected_len = 1 + sum(bool(mask & bit) for bit in (1, 2, 4, 8, 16))
        if len(reasoning) != expected_len:
            raise ValueError("Reasoning mask does not match payload length")
        if not isinstance(signals, list) or any(type(x) is not int or x not in _SIGNAL_NAMES for x in signals):
            raise ValueError("Invalid co-adaptation signal codes")
        if len(set(signals)) != len(signals) or signals != sorted(signals):
            raise ValueError("Co-adaptation signals must be sorted and unique")

        # Parse and validate the reasoning payload before mutating data state.
        idx = 1
        new_steps: list[str] = []
        confidence_value: float | int | None = None
        sources_added: list[str] = []
        sources_missing: list[str] = []
        diagnostics: dict[str, Any] = {}
        if mask & 1:
            new_steps = _unique_strings(reasoning[idx], "Reasoning steps")
            idx += 1
        if mask & 2:
            confidence_value = reasoning[idx]
            idx += 1
            if (
                isinstance(confidence_value, bool)
                or not isinstance(confidence_value, (int, float))
                or not math.isfinite(confidence_value)
            ):
                raise ValueError("Confidence must be finite numeric")
        if mask & 4:
            sources_added = _unique_strings(reasoning[idx], "Added sources")
            idx += 1
        if mask & 8:
            sources_missing = _unique_strings(reasoning[idx], "Missing sources")
            idx += 1
        if mask & 16:
            diagnostics = reasoning[idx]
            idx += 1
            if not isinstance(diagnostics, dict) or any(k not in {"g", "s", "x"} for k in diagnostics):
                raise ValueError("Invalid compact diagnostics")

        if (self.confidence is None or is_snapshot) and confidence_value is None:
            raise ValueError("Initial/checkpoint reasoning frame must contain absolute confidence")
        next_confidence: float | None
        if confidence_value is not None:
            if self.confidence is None or is_snapshot:
                next_confidence = float(confidence_value)
            else:
                next_confidence = self.confidence + float(confidence_value)
            if not 0.0 <= next_confidence <= 1.0:
                raise ValueError("Reconstructed confidence outside [0, 1]")
        else:
            next_confidence = self.confidence

        # StateStore validates sequence and applies data atomically.
        self.data_store.apply_delta(
            payload, seq, is_i_frame=(kind == "I"), session_id=self.session_id, return_state=False
        )
        if is_snapshot:
            self._steps.clear()
            self._sources.clear()
        self._steps.extend(new_steps)
        self._sources.extend(sources_added)
        self.confidence = next_confidence
        self.last_sources_missing = list(sources_missing)
        self.last_diagnostics = dict(diagnostics)
        if data_diagnostic:
            self.last_diagnostics["d"] = data_diagnostic
        self.last_signals = sorted(_SIGNAL_NAMES[x] for x in signals)
        return {
            "state": self.state if include_state else None,
            "steps": self.steps,
            "confidence": self.confidence,
            "sources": sorted(self.sources),
            "sources_missing": list(self.last_sources_missing),
            "diagnostics": dict(self.last_diagnostics),
            "co_adapt": list(self.last_signals),
            "seq": self.seq,
        }
