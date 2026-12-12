"""Core type definitions for the CJSON framework."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class FrameType(Enum):
    I_FRAME = "I"
    P_FRAME = "P"


class EvalStatus(Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


class CoAdaptSignal(Enum):
    STABLE = "STABLE"
    ADAPT_AGENT = "ADAPT_AGENT"
    ADAPT_TOOL = "ADAPT_TOOL"
    ADAPT_BOTH = "ADAPT_BOTH"


SIGNAL_CODES: dict[str, int] = {"STABLE": 0, "ADAPT_AGENT": 1, "ADAPT_TOOL": 2, "ADAPT_BOTH": 3}
_TYPE_MAP: dict[str, type] = {"str": str, "int": int, "float": float, "bool": bool, "list": list, "dict": dict}


def _dumps(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


@dataclass
class ToleranceSpec:
    field_name: str
    expected_type: str | None = None
    expected_range: tuple[float, float] | None = None
    expected_values: list[Any] | None = None
    required_in_reasoning: bool = False
    description: str | None = None

    def validate(self, value: Any) -> bool:
        if self.expected_range:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return False
            lo, hi = self.expected_range
            if not (lo <= value <= hi):
                return False
        if self.expected_values and value not in self.expected_values:
            return False
        if self.expected_type:
            exp = _TYPE_MAP.get(self.expected_type)
            if exp is not None:
                if self.expected_type in ("bool", "int"):
                    return type(value) is exp
                if self.expected_type == "float":
                    return not isinstance(value, bool) and isinstance(value, (int, float))
                return isinstance(value, exp)
        return True


@dataclass
class CrossCheckResult:
    passed: bool
    failures: list[dict[str, Any]] = field(default_factory=list)
    coverage_score: float = 1.0


@dataclass
class ReasoningEval:
    coverage: float
    passed: bool
    missing_steps: list[str] = field(default_factory=list)
    matched_steps: list[str] = field(default_factory=list)


@dataclass
class DataFrame:
    frame_type: FrameType
    seq: int
    session_id: str
    delta: Any
    eval_gt: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "$frame": self.frame_type.value,
            "$seq": self.seq,
            "$id": self.session_id,
            "$delta": self.delta,
        }
        if self.eval_gt and not self.eval_gt.get("pass", True):
            d["$eval_gt"] = self.eval_gt
        return d

    def to_compact(self) -> list[Any]:
        frame: list[Any] = [self.frame_type.value, self.seq, self.delta]
        if self.eval_gt and not self.eval_gt.get("pass", True):
            frame.append(self.eval_gt)
        return frame


@dataclass
class ReasoningFrame:
    seq: int
    session_id: str
    new_steps: list[str] | None = None
    confidence: float | None = None
    confidence_delta: float | None = None
    sources_added: list[str] | None = None
    sources_missing: list[str] | None = None
    eval_gt: dict[str, Any] | None = None
    eval_self: dict[str, Any] | None = None
    cross_check: dict[str, Any] | None = None
    is_snapshot: bool = False

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"$s": self.seq, "$id": self.session_id}
        if self.new_steps:
            d["ns"] = self.new_steps
        if self.confidence_delta is not None:
            d["c"] = round(self.confidence_delta, 3)
        elif self.confidence is not None:
            d["c"] = round(self.confidence, 3)
        if self.sources_added:
            d["src+"] = self.sources_added
        if self.sources_missing:
            d["miss+"] = self.sources_missing
        if self.eval_gt and not self.eval_gt.get("pass", True):
            d["$gt"] = self.eval_gt
        if self.eval_self and self.eval_self.get("status") != "PASS":
            d["$se"] = self.eval_self
        if self.cross_check and not self.cross_check.get("passed", True):
            d["$xc"] = self.cross_check
        if self.is_snapshot:
            d["$snapshot"] = True
        return d

    def to_compact(self) -> list[Any]:
        # Bit mask: 1=steps, 2=confidence, 4=sources added, 8=missing sources,
        # 16=diagnostics, 32=full reasoning checkpoint.
        mask = 32 if self.is_snapshot else 0
        values: list[Any] = []
        if self.new_steps or self.is_snapshot:
            mask |= 1
            values.append(self.new_steps or [])
        confidence_value = self.confidence_delta if self.confidence_delta is not None else self.confidence
        if confidence_value is not None:
            mask |= 2
            values.append(confidence_value)
        if self.sources_added or self.is_snapshot:
            mask |= 4
            values.append(self.sources_added or [])
        if self.sources_missing:
            mask |= 8
            values.append(self.sources_missing)
        diagnostics: dict[str, Any] = {}
        if self.eval_gt and not self.eval_gt.get("pass", True):
            diagnostics["g"] = self.eval_gt
        if self.eval_self and self.eval_self.get("status") != "PASS":
            diagnostics["s"] = self.eval_self
        if self.cross_check and not self.cross_check.get("passed", True):
            diagnostics["x"] = self.cross_check
        if diagnostics:
            mask |= 16
            values.append(diagnostics)
        return [mask, *values]


@dataclass
class CJSONFrame:
    """One dual-channel frame.

    Compact 5.3 wire form: ``[data, reasoning, signals, session_tag]`` or, when
    the session is authenticated, ``[data, reasoning, signals, session_tag, mac]``.
    """

    data: DataFrame
    reasoning: ReasoningFrame
    co_adapt_signals: list[str] = field(default_factory=list)
    session_tag: str | None = None
    mac: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"data": self.data.to_dict(), "reasoning": self.reasoning.to_dict(), "co_adapt": self.co_adapt_signals}

    def core(self) -> list[Any]:
        """``[data, reasoning, signals]``: the part covered by the MAC."""
        signals = sorted(SIGNAL_CODES[s] for s in self.co_adapt_signals if s in SIGNAL_CODES)
        return [self.data.to_compact(), self.reasoning.to_compact(), signals]

    def to_compact(self) -> list[Any]:
        out = self.core()
        if self.session_tag is not None:
            out.append(self.session_tag)
            if self.mac is not None:
                out.append(self.mac)
        return out

    def to_json(self) -> str:
        return _dumps(self.to_dict())

    def to_compact_json(self) -> str:
        return _dumps(self.to_compact())

    def wire_size_bytes(self) -> int:
        return len(self.to_compact_json().encode("utf-8"))
