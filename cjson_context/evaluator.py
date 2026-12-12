"""Evaluation engine: 4-level evaluation + co-adaptation signals."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from .contracts import DataContract, ReasoningContract
from .embedding import EmbeddingEngine
from .similarity import content_tokens
from .types import CoAdaptSignal, EvalStatus

__all__ = ["EvalLevel", "EvalResult", "Evaluator", "SimilarityBackend", "content_tokens"]


class SimilarityBackend(Protocol):
    def coverage_score(self, expected: list[str], actual: list[str]) -> tuple[float, list[dict[str, Any]]]: ...

    def cross_check(
        self, data_fields: dict[str, Any], reasoning_steps: list[str], threshold: float = ...
    ) -> tuple[bool, list[dict[str, Any]], float]: ...


class EvalLevel(Enum):
    DATA_GT = "data_eval_gt"
    REASONING_GT = "reasoning_eval_gt"
    SELF = "eval_self"
    CROSS_CHECK = "cross_check"


@dataclass
class EvalResult:
    data_eval_gt: dict[str, Any]
    reasoning_eval_gt: dict[str, Any]
    eval_self: dict[str, Any]
    cross_check: dict[str, Any]
    co_adapt_signals: list[str] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return bool(
            self.data_eval_gt.get("pass", True)
            and self.reasoning_eval_gt.get("pass", True)
            and self.eval_self.get("status") == "PASS"
            and self.cross_check.get("passed", True)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "data_eval_gt": self.data_eval_gt,
            "reasoning_eval_gt": self.reasoning_eval_gt,
            "eval_self": self.eval_self,
            "cross_check": self.cross_check,
            "co_adapt_signals": self.co_adapt_signals,
        }


class Evaluator:
    """Four evaluation levels.

    ``cross_check_threshold`` (default 0.25) is the minimum fraction of data
    fields that must be *grounded* in the reasoning (field name tokens or the
    literal value mentioned). See VALIDATION_REPORT.md for the measured
    sensitivity of this threshold.
    """

    def __init__(
        self,
        embedding_engine: SimilarityBackend | None = None,
        self_eval_threshold: float = 0.6,
        cross_check_threshold: float = 0.25,
        coverage_threshold: float = 0.3,
    ) -> None:
        self._embedding = embedding_engine
        self.self_eval_threshold = self_eval_threshold
        self.cross_check_threshold = cross_check_threshold
        self.coverage_threshold = coverage_threshold

    @property
    def embedding(self) -> SimilarityBackend:
        if self._embedding is None:
            self._embedding = EmbeddingEngine()
        return self._embedding

    def evaluate_data(self, data: dict[str, Any], contract: DataContract) -> dict[str, Any]:
        return contract.validate(data)

    def evaluate_reasoning(
        self,
        reasoning_steps: list[str],
        contract: ReasoningContract,
        data_contract: DataContract | None = None,
    ) -> dict[str, Any]:
        if contract.expected_steps:
            avg, matches = self.embedding.coverage_score(contract.expected_steps, reasoning_steps)
        else:
            avg, matches = 1.0, []
        missing = [m["expected"] for m in matches if not m["matched"]]
        required_fields = data_contract.fields_required_in_reasoning() if data_contract else []
        reasoning_tokens = content_tokens(" ".join(reasoning_steps))
        missing_fields = []
        for field_name in required_fields:
            phrase = content_tokens(field_name)
            n = len(phrase)
            if phrase and not any(reasoning_tokens[i : i + n] == phrase for i in range(len(reasoning_tokens) - n + 1)):
                missing_fields.append(field_name)
        result: dict[str, Any] = {
            "pass": avg >= contract.coverage_threshold and not missing_fields,
            "coverage": round(avg, 3),
            "missing_steps": missing,
            "matches": matches,
        }
        if missing_fields:
            result["missing_required_fields"] = missing_fields
        return result

    def evaluate_self(self, confidence: float) -> dict[str, Any]:
        if confidence < 0.4:
            status = EvalStatus.FAIL.value
        elif confidence < self.self_eval_threshold:
            status = EvalStatus.WARN.value
        else:
            status = EvalStatus.PASS.value
        return {"status": status, "confidence": round(confidence, 3)}

    def cross_check(self, data: dict[str, Any], reasoning_steps: list[str]) -> dict[str, Any]:
        passed, failures, avg = self.embedding.cross_check(data, reasoning_steps, self.cross_check_threshold)
        return {"passed": passed, "failures": failures, "coverage": round(avg, 3)}

    def generate_co_adapt_signals(
        self,
        data_eval: dict[str, Any],
        reasoning_eval: dict[str, Any],
        self_eval: dict[str, Any],
        cross_check: dict[str, Any],
        sources_missing: list[str] | None = None,
    ) -> list[str]:
        signals: set[str] = set()
        if not data_eval.get("pass", True):
            signals.add(CoAdaptSignal.ADAPT_TOOL.value)
        if not reasoning_eval.get("pass", True):
            signals.add(CoAdaptSignal.ADAPT_AGENT.value)
        if self_eval.get("status") != "PASS":
            signals.add(CoAdaptSignal.ADAPT_AGENT.value)
        if not cross_check.get("passed", True):
            signals.add(CoAdaptSignal.ADAPT_BOTH.value)
        if sources_missing:
            signals.add(CoAdaptSignal.ADAPT_BOTH.value)
        if not signals:
            signals.add(CoAdaptSignal.STABLE.value)
        return sorted(signals)

    def evaluate(
        self,
        data: dict[str, Any],
        reasoning_steps: list[str],
        confidence: float,
        sources: list[str],
        data_contract: DataContract,
        reasoning_contract: ReasoningContract,
        expected_sources: list[str] | None = None,
    ) -> EvalResult:
        de = self.evaluate_data(data, data_contract)
        rv = self.evaluate_reasoning(reasoning_steps, reasoning_contract, data_contract)
        se = self.evaluate_self(confidence)
        xc = self.cross_check(data, reasoning_steps)
        exp_src = expected_sources if expected_sources is not None else reasoning_contract.expected_sources
        sm = [s for s in exp_src if s not in sources]
        return EvalResult(de, rv, se, xc, self.generate_co_adapt_signals(de, rv, se, xc, sm))
