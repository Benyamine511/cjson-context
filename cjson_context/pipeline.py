"""CJSON pipeline orchestrator: dual-channel data + reasoning (sender side)."""

from __future__ import annotations

import copy
import json
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Protocol

from ._window import DEFAULT_REASONING_WINDOW
from .auth import HmacKey, compute_mac, session_tag, validate_key
from .contracts import DataContract, PipelineContract, ReasoningContract
from .delta import DeltaEncoder, _delete_plain, _validate_json_value
from .evaluator import EvalResult, Evaluator
from .projection import ContextSpec, ProjectedContext
from .protocol import ProtocolOffer
from .reasoning import ReasoningChannel
from .state_store import StateStore
from .types import CJSONFrame, DataFrame, FrameType

DEFAULT_MAX_HISTORY = 1000
_SIGNALS = ("STABLE", "ADAPT_AGENT", "ADAPT_TOOL", "ADAPT_BOTH")


def _size(value: Any) -> int:
    return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


class EvaluatorLike(Protocol):
    def evaluate(
        self,
        data: dict[str, Any],
        reasoning_steps: list[str],
        confidence: float,
        sources: list[str],
        data_contract: DataContract,
        reasoning_contract: ReasoningContract,
    ) -> EvalResult: ...


@dataclass
class PipelineHop:
    hop: int
    agent_name: str
    data_output: dict[str, Any]
    reasoning_steps: list[str]
    confidence: float
    sources: list[str] = field(default_factory=list)
    delete_paths: list[list[str]] = field(default_factory=list)
    full_state: bool = False
    # Optional contract lookup key when ``hop`` is used as a transport sequence.
    contract_hop: int | None = None


@dataclass
class PipelineResult:
    hop: int
    agent_name: str
    frame: CJSONFrame
    eval_result: EvalResult
    json_baseline_bytes: int | None
    cjson_bytes: int
    data_savings_pct: float | None
    reasoning_savings_pct: float | None
    total_savings_pct: float | None
    processing_time_ms: float
    contract_hop: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "hop": self.hop,
            "contract_hop": self.contract_hop,
            "agent_name": self.agent_name,
            "frame": self.frame.to_dict(),
            "eval": self.eval_result.to_dict(),
            "json_bytes": self.json_baseline_bytes,
            "cjson_bytes": self.cjson_bytes,
            "byte_savings_pct": None if self.total_savings_pct is None else round(self.total_savings_pct, 1),
            "processing_ms": round(self.processing_time_ms, 2),
        }


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _interval(value: object) -> int | None:
    """None or 0 disable periodic I-frames (initial I-frame + resync on demand only)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("i_frame_interval must be a positive integer, 0 or None")
    return value or None


class CJSONPipeline:
    """Sender side of one CJSON session.

    Scalability (5.3): a hop costs O(|contribution|) — the patch is derived
    from the contribution and committed in place; the full state is only
    serialized for I-frames or when ``measure_baseline=True``. ``results``
    keeps the last ``max_history`` hops; ``summary()`` aggregates all hops.
    """

    def __init__(
        self,
        session_id: str,
        contract: PipelineContract,
        evaluator: EvaluatorLike | None = None,
        i_frame_interval: int | None = 250,
        hmac_key: bytes | HmacKey | None = None,
        *,
        max_history: int = DEFAULT_MAX_HISTORY,
        max_reasoning_history: int = DEFAULT_REASONING_WINDOW,
        measure_baseline: bool = False,
    ) -> None:
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("session_id must be a non-empty string")
        self.i_frame_interval: int | None = _interval(i_frame_interval)
        self.max_history = _positive_int(max_history, "max_history")
        if type(measure_baseline) is not bool:
            raise ValueError("measure_baseline must be a boolean")
        self._hmac_key = validate_key(hmac_key)
        self._session_tag = session_tag(session_id)
        self.session_id = session_id
        self.contract = contract
        self.evaluator: EvaluatorLike = evaluator or Evaluator()
        self.measure_baseline = measure_baseline
        self.state_store = StateStore(session_id)
        self.reasoning_channel = ReasoningChannel(session_id, max_reasoning_history)
        self._last_i_frame_seq = 0
        self._force_i_frame_next = False
        self._results: deque[PipelineResult] = deque(maxlen=self.max_history)
        self._reset_aggregates()

    def _reset_aggregates(self) -> None:
        self._hop_count = 0
        self._frame_bytes = 0
        self._json_bytes = 0
        self._all_passed = 0
        self._stable = 0
        self._signal_counts = dict.fromkeys(_SIGNALS, 0)
        # Only populated when measure_baseline=True (benchmarking).
        self._json_cumulative_steps: list[str] = []
        self._json_cumulative_sources: set[str] = set()

    @property
    def results(self) -> list[PipelineResult]:
        return list(self._results)

    @property
    def authenticated(self) -> bool:
        return self._hmac_key is not None

    def _validate_hop(self, hop_input: PipelineHop) -> tuple[int, int]:
        hop = hop_input.hop
        if isinstance(hop, bool) or not isinstance(hop, int) or hop < 1:
            raise ValueError("hop must be a positive integer sequence")
        contract_hop = hop_input.contract_hop if hop_input.contract_hop is not None else hop
        if isinstance(contract_hop, bool) or not isinstance(contract_hop, int) or contract_hop < 1:
            raise ValueError("contract_hop must be a positive integer")
        if not isinstance(hop_input.agent_name, str) or not hop_input.agent_name:
            raise ValueError("agent_name must be a non-empty string")
        if not isinstance(hop_input.data_output, dict):
            raise ValueError("data_output must be an object")  # noqa: TRY004 - ValueError contract
        if type(hop_input.full_state) is not bool:
            raise ValueError("full_state must be a boolean")
        if not isinstance(hop_input.delete_paths, list):
            raise ValueError("delete_paths must be a list of key paths")  # noqa: TRY004
        for path in hop_input.delete_paths:
            if not isinstance(path, (list, tuple)) or not path or any(not isinstance(k, str) for k in path):
                raise ValueError("delete_paths entries must be non-empty string paths")
        steps = hop_input.reasoning_steps
        if not isinstance(steps, list) or any(not isinstance(x, str) for x in steps):
            raise ValueError("reasoning_steps must be a list of strings")
        sources = hop_input.sources
        if (
            not isinstance(sources, list)
            or any(not isinstance(x, str) for x in sources)
            or len(set(sources)) != len(sources)
        ):
            raise ValueError("sources must be a list of unique strings")
        c = hop_input.confidence
        if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c) or not 0 <= c <= 1:
            raise ValueError("confidence must be finite and within [0, 1]")
        _validate_json_value(hop_input.data_output)
        return hop, contract_hop

    def _build_patch(self, hop_input: PipelineHop) -> list[Any]:
        view = self.state_store.view()
        if hop_input.full_state:
            target = copy.deepcopy(hop_input.data_output)
            for path in hop_input.delete_paths:
                _delete_plain(target, path)
            return DeltaEncoder.encode(view, target)
        return DeltaEncoder.encode_contribution(view, hop_input.data_output, hop_input.delete_paths)

    def process_hop(self, hop_input: PipelineHop) -> PipelineResult:
        t0 = time.perf_counter()
        hop, contract_hop = self._validate_hop(hop_input)
        data, steps = hop_input.data_output, hop_input.reasoning_steps
        confidence, sources = float(hop_input.confidence), hop_input.sources
        dc, rc = self.contract.get_hop(contract_hop)

        eval_result = self.evaluator.evaluate(data, steps, confidence, sources, dc, rc)
        src_missing = list(dict.fromkeys(s for s in rc.expected_sources if s not in sources))

        store = self.state_store
        with store._lock:
            patch = self._build_patch(hop_input)
            force_i = (
                store.seq == 0
                or self._force_i_frame_next
                or hop != store.seq + 1
                or (
                    self.i_frame_interval is not None
                    and DeltaEncoder.is_i_frame_needed(hop, self._last_i_frame_seq, self.i_frame_interval)
                )
            )
            p_size = 0 if force_i else _size(["P", hop, patch])
            store.commit_patch(patch, hop, as_i_frame=force_i)
            if not force_i:
                # Never send a P-frame larger than the equivalent I-frame. Both
                # channels count: an I-frame also re-sends the reasoning window.
                # A JSON object with n members is at least 5n+1 bytes, so the
                # O(|state|) exact snapshot size is only computed when needed.
                r_delta, r_checkpoint = self.reasoning_channel.estimate_frame_bytes(steps, sources)
                p_total = p_size + r_delta
                n = len(store.view())
                if p_total >= 5 * n + 1 + r_checkpoint:
                    force_i = p_total >= _size(["I", hop, store.view()]) + r_checkpoint
            if force_i:
                data_delta: Any = store.get_state()
                ft = FrameType.I_FRAME
                self._last_i_frame_seq = hop
                store._last_i_frame_seq = hop
                self._force_i_frame_next = False
            else:
                data_delta = patch
                ft = FrameType.P_FRAME
            snapshot_for_baseline = store.view() if self.measure_baseline else None
            json_state_bytes = _size(snapshot_for_baseline) if snapshot_for_baseline is not None else None
            baseline_state = copy.deepcopy(snapshot_for_baseline) if snapshot_for_baseline is not None else None

        d_eval = eval_result.data_eval_gt if not eval_result.data_eval_gt.get("pass", True) else None
        data_frame = DataFrame(ft, hop, self.session_id, data_delta, d_eval)
        r_eval = eval_result.reasoning_eval_gt if not eval_result.reasoning_eval_gt.get("pass", True) else None
        se_eval = eval_result.eval_self if eval_result.eval_self.get("status") != "PASS" else None
        xc_eval = eval_result.cross_check if not eval_result.cross_check.get("passed", True) else None
        reasoning_frame = self.reasoning_channel.process(
            hop, steps, confidence, sources, r_eval, se_eval, xc_eval, src_missing or None, force_snapshot=force_i
        )
        frame = CJSONFrame(data_frame, reasoning_frame, eval_result.co_adapt_signals, session_tag=self._session_tag)
        if self._hmac_key is not None:
            frame.mac = compute_mac(self._hmac_key, self.session_id, frame.core())
        ct = frame.wire_size_bytes()

        jt: int | None = None
        ds = rs = ts = None
        if self.measure_baseline and json_state_bytes is not None:
            for step in steps:
                if step not in self._json_cumulative_steps:
                    self._json_cumulative_steps.append(step)
            self._json_cumulative_sources.update(sources)
            ev = eval_result
            diagnostics: dict[str, Any] = {}
            if not ev.data_eval_gt.get("pass", True):
                diagnostics["data_validation"] = ev.data_eval_gt
            if not ev.reasoning_eval_gt.get("pass", True):
                diagnostics["reasoning_validation"] = ev.reasoning_eval_gt
            if ev.eval_self.get("status") != "PASS":
                diagnostics["self_evaluation"] = ev.eval_self
            if not ev.cross_check.get("passed", True):
                diagnostics["cross_check"] = ev.cross_check
            reasoning_payload = {
                "steps": list(self._json_cumulative_steps),
                "confidence": self.reasoning_channel.confidence_anchor,
                "sources": sorted(self._json_cumulative_sources),
                "sources_missing": list(reasoning_frame.sources_missing or []),
            }
            # Reference "full_state_json": the complete current data +
            # accumulated reasoning context + this hop's diagnostics.
            baseline_payload = {
                "sequence": hop,
                "state": baseline_state,
                "reasoning": reasoning_payload,
                "co_adaptation": list(ev.co_adapt_signals),
                "diagnostics": diagnostics,
            }
            jt = _size(baseline_payload)
            ds = (1 - _size(data_frame.to_compact()) / max(json_state_bytes, 1)) * 100
            rs = (1 - _size(reasoning_frame.to_compact()) / max(_size(reasoning_payload), 1)) * 100
            ts = (1 - ct / max(jt, 1)) * 100
            self._json_bytes += jt

        elapsed = (time.perf_counter() - t0) * 1000
        result = PipelineResult(
            hop, hop_input.agent_name, frame, eval_result, jt, ct, ds, rs, ts, elapsed, contract_hop=contract_hop
        )
        self._results.append(result)
        self._hop_count += 1
        self._frame_bytes += ct
        self._all_passed += int(eval_result.all_passed)
        self._stable += int("STABLE" in eval_result.co_adapt_signals)
        for s in eval_result.co_adapt_signals:
            if s in self._signal_counts:
                self._signal_counts[s] += 1
        return result

    def request_resync(self) -> None:
        """Force the next outgoing hop to be a data+reasoning I-frame checkpoint."""
        self._force_i_frame_next = True

    def session_handshake(self) -> dict[str, Any]:
        """One-time session negotiation payload; not repeated in each frame."""
        return {
            "protocol": ProtocolOffer().to_dict(),
            "session_id": self.session_id,
            "auth": "hmac-sha256" if self._hmac_key is not None else "none",
            "reasoning_window": self.reasoning_channel.max_reasoning_history,
        }

    def get_state(self) -> dict[str, Any]:
        return self.state_store.get_state()

    def request_context(self, field_list: list[str] | None = None, full_context: bool = False) -> dict[str, Any]:
        return self.state_store.request_context(field_list=field_list, full_context=full_context)

    def project_context(self, spec: ContextSpec) -> ProjectedContext:
        """Project the current state for one agent role under its token budget."""
        return self.state_store.project_context(spec)

    def summary(self) -> dict[str, Any]:
        """Exact aggregates over *all* processed hops (not only the retained window)."""
        handshake_bytes = _size(self.session_handshake())
        total = self._frame_bytes + handshake_bytes if self._hop_count else 0
        out: dict[str, Any] = {
            "hops": self._hop_count,
            "retained_results": len(self._results),
            "frame_cjson_bytes": self._frame_bytes,
            "handshake_bytes": handshake_bytes if self._hop_count else 0,
            "total_cjson_bytes": total,
            "baseline_measured": self.measure_baseline,
            "total_json_bytes": self._json_bytes if self.measure_baseline else None,
            "byte_savings_pct": (
                round((1 - total / max(self._json_bytes, 1)) * 100, 1)
                if self.measure_baseline and self._hop_count
                else None
            ),
            "all_evals_passed": self._all_passed,
            "stable_hops": self._stable,
            "co_adapt_signals": dict(self._signal_counts),
        }
        return out

    def reset(self) -> None:
        self.state_store.reset()
        self.reasoning_channel.reset()
        self._last_i_frame_seq = 0
        self._force_i_frame_next = False
        self._results.clear()
        self._reset_aggregates()
