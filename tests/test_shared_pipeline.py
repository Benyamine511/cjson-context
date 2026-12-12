import math
import random
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from cjson_context import (
    CompactFrameDecoder,
    EvalResult,
    PipelineContract,
    PipelineHop,
    SharedCJSONPipeline,
)


def passed_result():
    return EvalResult(
        {"pass": True, "checks": []},
        {"pass": True, "coverage": 1.0, "missing_steps": [], "matches": []},
        {"status": "PASS", "confidence": 0.9},
        {"passed": True, "failures": [], "coverage": 1.0},
        ["STABLE"],
    )


class NeutralEvaluator:
    def evaluate(self, *args):
        return passed_result()


def contract_for(keys):
    contract = PipelineContract("shared-test")
    for key in keys:
        contract.add_hop(key, f"Agent-{key}")
    return contract


def contribution(logical_hop, data, confidence=0.9):
    return PipelineHop(logical_hop, f"Agent-{logical_hop}", data, [], confidence)


def test_concurrent_fan_in_64_has_no_lost_contributions():
    count = 64
    shared = SharedCJSONPipeline(
        "shared-64",
        contract_for(range(1, count + 1)),
        evaluator=NeutralEvaluator(),
        max_in_flight=64,
    )
    start = threading.Barrier(count)
    inputs = [contribution(i, {"branches": {f"b{i}": {"value": i}}}) for i in range(1, count + 1)]

    def invoke(item):
        start.wait(timeout=5)
        return shared.submit(item, timeout=10)

    with ThreadPoolExecutor(max_workers=count) as pool:
        results = list(pool.map(invoke, inputs))

    assert sorted(r.hop for r in results) == list(range(1, count + 1))
    assert all(item.contract_hop is None for item in inputs)  # inputs are immutable here
    assert all(r.contract_hop == item.hop for r, item in zip(results, inputs))
    assert len(shared.get_state()["branches"]) == count

    receiver = CompactFrameDecoder.from_handshake(shared.session_handshake())
    for result in sorted(results, key=lambda r: r.hop):
        receiver.apply_json(result.frame.to_compact_json())
    assert receiver.state == shared.get_state()
    assert receiver.seq == count


def test_1000_submissions_reuse_one_contract_and_remain_contiguous():
    count = 1000
    shared = SharedCJSONPipeline(
        "shared-1000",
        contract_for([7]),
        evaluator=NeutralEvaluator(),
        max_in_flight=96,
        i_frame_interval=50,
    )

    def invoke(i):
        return shared.submit(contribution(7, {"items": {str(i): i}}), timeout=30)

    with ThreadPoolExecutor(max_workers=32) as pool:
        results = list(pool.map(invoke, range(count)))

    assert sorted(r.hop for r in results) == list(range(1, count + 1))
    assert all(r.contract_hop == 7 for r in results)
    assert len(shared.get_state()["items"]) == count

    receiver = CompactFrameDecoder("shared-1000")
    for result in sorted(results, key=lambda r: r.hop):
        receiver.apply(result.frame.to_compact())
    assert receiver.state == shared.get_state()
    assert receiver.seq == count


def test_out_of_order_completion_and_conflicts_use_commit_order():
    count = 48
    shared = SharedCJSONPipeline(
        "shared-conflicts",
        contract_for([1]),
        evaluator=NeutralEvaluator(),
        max_in_flight=count,
    )
    rng = random.Random(52)

    def invoke(i):
        # Different delays make submission order differ from input order.
        threading.Event().wait(rng.random() * 0.01)
        return i, shared.submit(contribution(1, {"winner": i}))

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(invoke, range(count)))

    last_i, _last_result = max(results, key=lambda item: item[1].hop)
    assert shared.get_state()["winner"] == last_i
    assert len({r.hop for _, r in results}) == count

    receiver = CompactFrameDecoder("shared-conflicts")
    for _, result in sorted(results, key=lambda item: item[1].hop):
        receiver.apply(result.frame.to_compact())
    assert receiver.state == {"winner": last_i}


def test_validation_error_does_not_consume_a_sequence():
    shared = SharedCJSONPipeline(
        "shared-validation",
        contract_for([1, 2]),
        evaluator=NeutralEvaluator(),
    )
    first = shared.submit(contribution(1, {"a": 1}))
    with pytest.raises(ValueError, match="confidence"):
        shared.submit(contribution(2, {"b": 2}, confidence=2.0))
    assert not shared.failed
    assert shared.next_sequence == 2
    second = shared.submit(contribution(2, {"b": 2}))
    assert (first.hop, second.hop) == (1, 2)

    receiver = CompactFrameDecoder("shared-validation")
    receiver.apply(first.frame.to_compact())
    receiver.apply(second.frame.to_compact())
    assert receiver.state == {"a": 1, "b": 2}


def test_backpressure_timeout_and_recovery():
    entered = threading.Event()
    release = threading.Event()

    class BlockingEvaluator:
        def evaluate(self, data, *args):
            if data.get("block"):
                entered.set()
                if not release.wait(5):
                    raise RuntimeError("test evaluator was not released")
            return passed_result()

    shared = SharedCJSONPipeline(
        "shared-timeout",
        contract_for([1, 2]),
        evaluator=BlockingEvaluator(),
        max_in_flight=1,
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(shared.submit, contribution(1, {"block": True}))
        assert entered.wait(2)
        with pytest.raises(TimeoutError, match="slot"):
            shared.submit(contribution(2, {"b": 2}), timeout=0.02)
        release.set()
        first = pending.result(timeout=2)
        assert first.hop == 1 and shared.sequence == 1

    second = shared.submit(contribution(2, {"b": 2}), timeout=1)
    assert (first.hop, second.hop) == (1, 2)
    assert shared.get_state() == {"block": True, "b": 2}


def test_resync_reset_and_close_are_synchronized():
    shared = SharedCJSONPipeline(
        "shared-lifecycle",
        contract_for([1]),
        evaluator=NeutralEvaluator(),
    )
    first = shared.submit(contribution(1, {"a": 1}))
    shared.request_resync()
    second = shared.submit(contribution(1, {"b": 2}))
    assert first.hop == 1 and second.hop == 2
    assert second.frame.data.frame_type.value == "I"
    assert second.frame.reasoning.is_snapshot

    shared.reset()
    assert shared.sequence == 0 and shared.get_state() == {}
    after_reset = shared.submit(contribution(1, {"fresh": True}))
    assert after_reset.hop == 1 and after_reset.frame.data.frame_type.value == "I"

    shared.close()
    assert shared.closed
    with pytest.raises(RuntimeError, match="closed"):
        shared.submit(contribution(1, {"late": True}))
    assert shared.get_state() == {"fresh": True}


def test_unexpected_partial_commit_fails_closed_until_reset():
    class SwitchableEvaluator:
        broken = True

        def evaluate(self, *args):
            if self.broken:
                return EvalResult(
                    {"pass": False, "unserializable": object()},
                    {"pass": True},
                    {"status": "PASS"},
                    {"passed": True},
                    ["ADAPT_TOOL"],
                )
            return passed_result()

    evaluator = SwitchableEvaluator()
    shared = SharedCJSONPipeline(
        "shared-failure",
        contract_for([1]),
        evaluator=evaluator,
    )
    with pytest.raises(TypeError):
        shared.submit(contribution(1, {"partial": True}))
    assert shared.failed
    with pytest.raises(RuntimeError, match="requires reset"):
        shared.submit(contribution(1, {"next": True}))

    evaluator.broken = False
    shared.reset()
    result = shared.submit(contribution(1, {"fresh": True}))
    assert result.hop == 1 and shared.get_state() == {"fresh": True}


def test_shared_configuration_and_timeout_validation():
    with pytest.raises(ValueError, match="max_in_flight"):
        SharedCJSONPipeline("bad", contract_for([1]), max_in_flight=0)
    shared = SharedCJSONPipeline("bad-input", contract_for([1]), evaluator=NeutralEvaluator())
    with pytest.raises(TypeError, match="PipelineHop"):
        shared.submit(object())
    for timeout in (-1, math.nan, math.inf, True):
        with pytest.raises(ValueError, match="timeout"):
            shared.submit(contribution(1, {}), timeout=timeout)
    with pytest.raises(ValueError, match="hop"):
        shared.submit(contribution(0, {}))
