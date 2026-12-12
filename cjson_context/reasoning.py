"""Reasoning channel for the CJSON dual-channel architecture (bounded memory)."""

from __future__ import annotations

from typing import Any

from ._window import DEFAULT_REASONING_WINDOW, BoundedOrderedSet, json_size
from .types import ReasoningFrame

CONFIDENCE_THRESHOLD = 0.05


class ReasoningChannel:
    """Sender side of the reasoning channel.

    Steps and sources are kept in bounded FIFO windows of
    ``max_reasoning_history`` entries (default 500): memory and I-frame
    checkpoints no longer grow with the number of hops. A step evicted from
    the window and seen again is re-transmitted once (receivers apply the
    same window, so both sides stay identical).
    """

    def __init__(self, session_id: str, max_reasoning_history: int = DEFAULT_REASONING_WINDOW) -> None:
        self.session_id = session_id
        self._steps = BoundedOrderedSet(max_reasoning_history)
        self._sources = BoundedOrderedSet(max_reasoning_history)
        self._prev_confidence: float | None = None

    @property
    def max_reasoning_history(self) -> int:
        return self._steps.maxlen

    @property
    def steps(self) -> tuple[str, ...]:
        return tuple(self._steps)

    @property
    def sources(self) -> tuple[str, ...]:
        return tuple(self._sources)

    @property
    def confidence_anchor(self) -> float | None:
        return self._prev_confidence

    def estimate_frame_bytes(self, steps: list[str], sources: list[str]) -> tuple[int, int]:
        """Approximate reasoning bytes as (P-frame delta, I-frame checkpoint).

        O(|steps| + |sources|) using window byte counters maintained in O(1).
        Only used to choose between P- and I-frames.
        """
        new = [s for s in dict.fromkeys(steps) if s not in self._steps]
        new_src = [s for s in dict.fromkeys(sources) if s not in self._sources]
        delta = sum(json_size(s) + 1 for s in new) + sum(json_size(s) + 1 for s in new_src) + 12
        checkpoint = self._steps.nbytes + self._sources.nbytes + delta + 12
        return delta, checkpoint

    def process(
        self,
        seq: int,
        steps: list[str],
        confidence: float,
        sources: list[str],
        eval_gt: dict[str, Any] | None = None,
        eval_self: dict[str, Any] | None = None,
        cross_check: dict[str, Any] | None = None,
        sources_missing: list[str] | None = None,
        force_snapshot: bool = False,
    ) -> ReasoningFrame:
        new_steps: list[str] = []
        for step in steps:
            if step not in self._steps and step not in new_steps:
                new_steps.append(step)
        self._steps.extend(new_steps)
        new_sources = sorted({s for s in sources if s not in self._sources})
        self._sources.extend(new_sources)
        confidence_value: float | None
        confidence_delta: float | None
        if force_snapshot:
            # I-frames checkpoint both channels (window order is preserved so
            # a receiver rebuilds an identical window).
            sent_steps = self._steps.as_list()
            sent_sources = self._sources.as_list()
            confidence_value, confidence_delta = confidence, None
            self._prev_confidence = confidence
        else:
            if self._prev_confidence is not None:
                delta = confidence - self._prev_confidence
                transmit = abs(delta) >= CONFIDENCE_THRESHOLD
                confidence_delta = delta if transmit else None
            else:
                transmit, confidence_delta = True, None
            # Keep the last transmitted anchor: omitted drift stays < threshold.
            if transmit:
                self._prev_confidence = confidence
            confidence_value = confidence if (transmit and confidence_delta is None) else None
            sent_steps = new_steps
            sent_sources = new_sources
        return ReasoningFrame(
            seq=seq,
            session_id=self.session_id,
            new_steps=sent_steps if (sent_steps or force_snapshot) else None,
            confidence=confidence_value,
            confidence_delta=confidence_delta,
            sources_added=sent_sources if (sent_sources or force_snapshot) else None,
            sources_missing=sources_missing or None,
            eval_gt=eval_gt,
            eval_self=eval_self,
            cross_check=cross_check,
            is_snapshot=force_snapshot,
        )

    def reset(self) -> None:
        self._steps.clear()
        self._sources.clear()
        self._prev_confidence = None
