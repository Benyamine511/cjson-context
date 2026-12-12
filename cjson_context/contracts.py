"""Contract definitions for CJSON pipeline agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .types import ToleranceSpec


@dataclass
class DataContract:
    """Expected fields for one hop.

    ``redact_values`` (default ``True``) keeps raw field values out of
    validation diagnostics, which are transmitted on the wire and logged:
    messages state the field, the violated rule and the value's JSON type only.
    """

    agent_name: str
    hop: int
    expected_fields: dict[str, ToleranceSpec] = field(default_factory=dict)
    redact_values: bool = True

    def add_field(
        self,
        name: str,
        expected_type: str | None = None,
        expected_range: tuple[float, float] | None = None,
        expected_values: list[Any] | None = None,
        required_in_reasoning: bool = False,
        description: str | None = None,
    ) -> DataContract:
        self.expected_fields[name] = ToleranceSpec(
            name, expected_type, expected_range, expected_values, required_in_reasoning, description
        )
        return self

    def _shown(self, value: Any) -> str:
        if self.redact_values:
            return f"<redacted {type(value).__name__}>"
        return repr(value)

    def validate(self, data: dict[str, Any]) -> dict[str, Any]:
        checks: list[str] = []
        passed = True
        for fn, spec in self.expected_fields.items():
            if fn not in data:
                passed = False
                checks.append(f"{fn}: MISSING")
                continue
            if not spec.validate(data[fn]):
                passed = False
                shown = self._shown(data[fn])
                if spec.expected_range:
                    checks.append(f"{fn}: {shown} outside expected range {list(spec.expected_range)}")
                elif spec.expected_values:
                    checks.append(f"{fn}: {shown} not in allowed values")
                else:
                    checks.append(f"{fn}: type mismatch (expected {spec.expected_type}, got {type(data[fn]).__name__})")
        return {"pass": passed, "checks": checks}

    def fields_required_in_reasoning(self) -> list[str]:
        return [n for n, s in self.expected_fields.items() if s.required_in_reasoning]


@dataclass
class ReasoningContract:
    agent_name: str
    hop: int
    expected_steps: list[str] = field(default_factory=list)
    expected_sources: list[str] = field(default_factory=list)
    coverage_threshold: float = 0.3

    def add_step(self, step_description: str) -> ReasoningContract:
        self.expected_steps.append(step_description)
        return self

    def add_source(self, source_id: str) -> ReasoningContract:
        self.expected_sources.append(source_id)
        return self


@dataclass
class PipelineContract:
    name: str
    contracts: dict[int, tuple[DataContract, ReasoningContract]] = field(default_factory=dict)

    def add_hop(
        self,
        hop: int,
        agent_name: str,
        data_contract: DataContract | None = None,
        reasoning_contract: ReasoningContract | None = None,
    ) -> PipelineContract:
        if data_contract is None:
            data_contract = DataContract(agent_name, hop)
        if reasoning_contract is None:
            reasoning_contract = ReasoningContract(agent_name, hop)
        self.contracts[hop] = (data_contract, reasoning_contract)
        return self

    def get_hop(self, hop: int) -> tuple[DataContract, ReasoningContract]:
        if hop not in self.contracts:
            raise KeyError(f"No contract for hop {hop}")
        return self.contracts[hop]

    @property
    def total_hops(self) -> int:
        return len(self.contracts)

    def hops(self) -> list[int]:
        return sorted(self.contracts.keys())
