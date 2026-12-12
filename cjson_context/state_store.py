"""Atomic, sequence-checked receiver state for CJSON sessions."""

from __future__ import annotations

import copy
import threading
from typing import Any

from .delta import DeltaDecoder, _validate_state
from .projection import ContextSpec, ProjectedContext, finalize_context, gather_context, readable_delta
from .protocol import ProtocolOffer, negotiate


class StateStore:
    def __init__(self, session_id: str) -> None:
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("session_id must be a non-empty string")
        self.session_id = session_id
        self._state: dict[str, Any] = {}
        self._initialized = False
        self._seq = 0
        self._last_i_frame_seq = 0
        self._last_delta: dict[str, Any] | None = None
        self._lock = threading.RLock()

    @property
    def seq(self) -> int:
        with self._lock:
            return self._seq

    @property
    def initialized(self) -> bool:
        with self._lock:
            return self._initialized

    @property
    def last_delta(self) -> dict[str, Any] | None:
        """Readable copy of the last applied change, or None.

        {"set": {"a.b": value}, "delete": ["c"]} for a P-frame (or a sender
        commit) and {"snapshot": True} when a receiver last applied an
        I-frame snapshot (the differences are not computed in that case).
        """
        with self._lock:
            return None if self._last_delta is None else copy.deepcopy(self._last_delta)

    def project_context(self, spec: ContextSpec) -> ProjectedContext:
        """Per-agent context projection under the store lock (see cjson_context.projection).

        Only the selected paths are copied while the lock is held; token
        counting and budget enforcement run after it is released.
        """
        if not isinstance(spec, ContextSpec):
            raise TypeError("spec must be a ContextSpec")
        with self._lock:
            gathered = gather_context(self._state, spec)
            seq = self._seq
            delta = None if not spec.include_last_delta or self._last_delta is None else copy.deepcopy(self._last_delta)
        return finalize_context(spec, seq, gathered, delta)

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._state)

    def apply_delta(
        self,
        delta: Any,
        seq: int,
        is_i_frame: bool = False,
        session_id: str | None = None,
        return_state: bool = True,
    ) -> dict[str, Any] | None:
        """Apply an I-frame snapshot or a P-frame patch atomically.

        P-frames are applied in place in O(|patch|) with rollback on error.
        ``return_state=False`` skips the O(|state|) deep copy of the result.
        """
        with self._lock:
            if session_id is not None and session_id != self.session_id:
                raise ValueError("Session ID mismatch")
            if isinstance(seq, bool) or not isinstance(seq, int) or seq < 1:
                raise ValueError("Frame sequence must be a positive integer")
            if is_i_frame:
                if self._initialized and seq <= self._seq:
                    raise ValueError("Stale or replayed I-frame")
                if not isinstance(delta, dict):
                    raise ValueError("I-frame snapshot must be an object")
                candidate = copy.deepcopy(delta)
                _validate_state(candidate)
                self._state = candidate
                self._seq = seq
                self._last_i_frame_seq = seq
                self._initialized = True
                self._last_delta = {"snapshot": True}
            else:
                if not self._initialized:
                    raise ValueError("P-frame received before initial I-frame")
                if seq != self._seq + 1:
                    raise ValueError(
                        f"Out-of-order P-frame: expected {self._seq + 1}, received {seq}; resync with I-frame"
                    )
                DeltaDecoder.apply_in_place(self._state, delta)
                self._seq = seq
                self._last_delta = readable_delta(delta)
            return copy.deepcopy(self._state) if return_state else None

    def commit_patch(self, patch: Any, seq: int, as_i_frame: bool) -> None:
        """Sender-side commit of a locally computed patch in O(|patch|).

        ``as_i_frame`` only changes sequence bookkeeping: the resulting state
        is the same, the caller decides whether to emit it as a snapshot.
        """
        with self._lock:
            if isinstance(seq, bool) or not isinstance(seq, int) or seq < 1:
                raise ValueError("Frame sequence must be a positive integer")
            if as_i_frame:
                if self._initialized and seq <= self._seq:
                    raise ValueError("Stale or replayed I-frame")
            elif not self._initialized or seq != self._seq + 1:
                raise ValueError("P-frame commit requires an initialized, contiguous sequence")
            DeltaDecoder.apply_in_place(self._state, patch)
            self._seq = seq
            self._initialized = True
            self._last_delta = readable_delta(patch)
            if as_i_frame:
                self._last_i_frame_seq = seq

    def view(self) -> dict[str, Any]:
        """Internal read-only view of the live state (no copy). Do not mutate."""
        return self._state

    def apply_frame(self, frame: Any) -> dict[str, Any]:
        """Apply a DataFrame instance or its serialized dictionary representation.

        The session identifier is mandatory here, so cross-session frame
        injection is rejected.
        """
        if isinstance(frame, dict):
            required = {"$frame", "$seq", "$id", "$delta"}
            if not required.issubset(frame) or frame.get("$frame") not in ("I", "P"):
                raise ValueError("Malformed CJSON data frame")
            frame_type, seq, session_id, delta = frame["$frame"], frame["$seq"], frame["$id"], frame["$delta"]
        else:
            try:
                frame_type = frame.frame_type.value
                seq, session_id, delta = frame.seq, frame.session_id, frame.delta
            except AttributeError:
                raise ValueError("Expected DataFrame or serialized data-frame object") from None
        if frame_type not in ("I", "P"):
            raise ValueError("Unsupported frame type")
        if not isinstance(session_id, str):
            raise ValueError("Session ID mismatch")  # noqa: TRY004 - wire input: ValueError contract
        result = self.apply_delta(delta, seq, is_i_frame=(frame_type == "I"), session_id=session_id)
        assert result is not None
        return result

    def apply_cjson_frame(self, payload: Any) -> dict[str, Any]:
        """Apply the verbose diagnostic envelope (not the compact wire form).

        For actual compact dual-channel transport, use CompactFrameDecoder with
        the negotiated session handshake.
        """
        if not isinstance(payload, dict) or not {"$protocol", "data", "reasoning", "co_adapt"}.issubset(payload):
            raise ValueError("Malformed CJSON frame envelope")
        negotiate(ProtocolOffer(), ProtocolOffer.from_dict(payload["$protocol"]))
        return self.apply_frame(payload["data"])

    def request_context(self, field_list: list[str] | None = None, full_context: bool = False) -> dict[str, Any]:
        with self._lock:
            if field_list and not full_context:
                return {k: copy.deepcopy(self._state[k]) for k in field_list if k in self._state}
            return copy.deepcopy(self._state)

    def reset(self) -> None:
        with self._lock:
            self._state = {}
            self._initialized = False
            self._seq = 0
            self._last_i_frame_seq = 0
            self._last_delta = None
