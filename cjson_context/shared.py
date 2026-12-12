"""Thread-safe, ordered fan-in for a shared CJSON pipeline.

Agent computation should happen before submission. This class serializes only
pipeline integration, assigns contiguous transport sequences in commit order,
and keeps the caller's logical hop as the contract lookup key.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import replace
from numbers import Real
from types import TracebackType
from typing import Any, Literal, Protocol

from ._window import DEFAULT_REASONING_WINDOW
from .auth import HmacKey
from .contracts import PipelineContract
from .pipeline import DEFAULT_MAX_HISTORY, CJSONPipeline, EvaluatorLike, PipelineHop, PipelineResult
from .projection import ContextSpec, ProjectedContext


class _Acquirable(Protocol):
    def acquire(self, blocking: bool = ..., timeout: float = ...) -> bool: ...


class SharedCJSONPipeline:
    """Serialize concurrent contributions to one CJSON session.

    ``submit()`` is thread-safe and returns the same ``PipelineResult`` as the
    underlying pipeline. ``result.hop`` is the assigned transport sequence and
    ``result.contract_hop`` is the logical contract key supplied by the caller.

    ``max_in_flight`` bounds callers waiting for or performing integration.
    Expensive agent work should remain outside this class. A single process and
    thread provide ordering here; multi-process/distributed fan-in still needs
    an external broker or central sequencer.
    """

    def __init__(
        self,
        session_id: str,
        contract: PipelineContract,
        evaluator: EvaluatorLike | None = None,
        i_frame_interval: int | None = 250,
        max_in_flight: int = 128,
        hmac_key: bytes | HmacKey | None = None,
        *,
        max_history: int = DEFAULT_MAX_HISTORY,
        max_reasoning_history: int = DEFAULT_REASONING_WINDOW,
        measure_baseline: bool = False,
    ) -> None:
        if isinstance(max_in_flight, bool) or not isinstance(max_in_flight, int) or max_in_flight < 1:
            raise ValueError("max_in_flight must be a positive integer")
        self._pipeline = CJSONPipeline(
            session_id,
            contract,
            evaluator,
            i_frame_interval,
            hmac_key=hmac_key,
            max_history=max_history,
            max_reasoning_history=max_reasoning_history,
            measure_baseline=measure_baseline,
        )
        self._max_in_flight = max_in_flight
        self._slots = threading.BoundedSemaphore(max_in_flight)
        self._commit_lock = threading.RLock()
        self._sequence = 0
        self._closed = False
        self._failure: BaseException | None = None

    @staticmethod
    def _deadline(timeout: object) -> float | None:
        if timeout is None:
            return None
        if isinstance(timeout, bool) or not isinstance(timeout, Real):
            raise ValueError("timeout must be a finite non-negative number or None")  # noqa: TRY004 - API contract
        timeout = float(timeout)
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout must be a finite non-negative number or None")
        return time.monotonic() + float(timeout)

    @staticmethod
    def _acquire(resource: _Acquirable, deadline: float | None, message: str) -> None:
        if deadline is None:
            acquired = resource.acquire()
        else:
            remaining = max(0.0, deadline - time.monotonic())
            acquired = resource.acquire(timeout=remaining)
        if not acquired:
            raise TimeoutError(message)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("SharedCJSONPipeline is closed")

    def _ensure_operational(self) -> None:
        self._ensure_open()
        if self._failure is not None:
            raise RuntimeError(
                "SharedCJSONPipeline requires reset after a partially committed internal error"
            ) from self._failure

    @property
    def session_id(self) -> str:
        return self._pipeline.session_id

    @property
    def max_in_flight(self) -> int:
        return self._max_in_flight

    @property
    def closed(self) -> bool:
        with self._commit_lock:
            return self._closed

    @property
    def failed(self) -> bool:
        with self._commit_lock:
            return self._failure is not None

    @property
    def sequence(self) -> int:
        with self._commit_lock:
            return self._sequence

    @property
    def next_sequence(self) -> int:
        with self._commit_lock:
            return self._sequence + 1

    @property
    def results(self) -> tuple[PipelineResult, ...]:
        with self._commit_lock:
            return tuple(self._pipeline.results)

    def submit(self, hop_input: PipelineHop, timeout: float | None = None) -> PipelineResult:
        """Integrate one contribution, waiting at most ``timeout`` seconds.

        The input object is not mutated. Validation errors do not consume a
        sequence. If an unexpected error occurs after internal state mutation,
        the instance fails closed and must be reset before further submissions.
        """
        if not isinstance(hop_input, PipelineHop):
            raise TypeError("hop_input must be a PipelineHop")
        logical_hop = hop_input.hop
        contract_hop = hop_input.contract_hop if hop_input.contract_hop is not None else logical_hop
        for name, value in (("hop", logical_hop), ("contract_hop", contract_hop)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        deadline = self._deadline(timeout)
        if self._closed:
            raise RuntimeError("SharedCJSONPipeline is closed")

        self._acquire(self._slots, deadline, "Timed out waiting for a shared-pipeline slot")
        try:
            self._acquire(self._commit_lock, deadline, "Timed out waiting for shared-pipeline integration")
            try:
                self._ensure_operational()
                sequence = self._sequence + 1
                sequenced = replace(hop_input, hop=sequence, contract_hop=contract_hop)
                try:
                    result = self._pipeline.process_hop(sequenced)
                except BaseException as exc:
                    # Normal validation failures leave the sequence untouched. An
                    # exception after a state mutation is fail-closed: continuing
                    # could silently skip a frame needed by remote receivers.
                    if self._pipeline.state_store.seq != self._sequence:
                        self._failure = exc
                    raise
                self._sequence = sequence
                return result
            finally:
                self._commit_lock.release()
        finally:
            self._slots.release()

    def request_resync(self) -> None:
        """Request a data+reasoning checkpoint before the next submission."""
        with self._commit_lock:
            self._ensure_operational()
            self._pipeline.request_resync()

    def reset(self) -> None:
        """Reset the session and clear a fail-closed error state."""
        with self._commit_lock:
            self._ensure_open()
            self._pipeline.reset()
            self._sequence = 0
            self._failure = None

    def close(self) -> None:
        """Reject future submissions; existing snapshots remain readable."""
        with self._commit_lock:
            self._closed = True

    def session_handshake(self) -> dict[str, Any]:
        return self._pipeline.session_handshake()

    def get_state(self) -> dict[str, Any]:
        with self._commit_lock:
            return self._pipeline.get_state()

    def request_context(self, field_list: list[str] | None = None, full_context: bool = False) -> dict[str, Any]:
        with self._commit_lock:
            return self._pipeline.request_context(field_list, full_context)

    def project_context(self, spec: ContextSpec) -> ProjectedContext:
        """Thread-safe per-agent context projection (readable after close())."""
        with self._commit_lock:
            return self._pipeline.project_context(spec)

    def summary(self) -> dict[str, Any]:
        with self._commit_lock:
            return self._pipeline.summary()

    def __enter__(self) -> SharedCJSONPipeline:  # noqa: PYI034 - typing.Self needs Python 3.11
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        self.close()
        return False
