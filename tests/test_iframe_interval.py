"""i_frame_interval defaults and modes (CJSON 5.4)."""

import pytest

from cjson_context import CJSONPipeline, EvalResult, PipelineContract, PipelineHop, SharedCJSONPipeline, StateStore
from cjson_context.types import FrameType


class Neutral:
    def evaluate(self, *a):
        return EvalResult(
            {"pass": True, "checks": []},
            {"pass": True, "coverage": 1.0, "missing_steps": [], "matches": []},
            {"status": "PASS", "confidence": 0.9},
            {"passed": True, "failures": [], "coverage": 1.0},
            ["STABLE"],
        )


def contract(n):
    c = PipelineContract("i")
    for h in range(1, n + 1):
        c.add_hop(h, f"A{h}")
    return c


def big_state_hop(h):
    # Large static state + tiny contribution: a P-frame is always smaller than an I-frame.
    return PipelineHop(
        h, "A", {"static": {f"k{i}": "v" * 20 for i in range(40)}} if h == 1 else {"c": {"n": h}}, [], 0.9
    )


def kinds(p, n):
    out = []
    for h in range(1, n + 1):
        out.append(p.process_hop(big_state_hop(h)).frame.data.frame_type)
    return out


def test_default_is_250():
    assert CJSONPipeline("s", contract(1)).i_frame_interval == 250
    assert SharedCJSONPipeline("s", contract(1))._pipeline.i_frame_interval == 250


def test_default_periodic_iframes_at_250():
    n = 520
    ks = kinds(CJSONPipeline("s", contract(n), evaluator=Neutral()), n)
    i_hops = [i + 1 for i, k in enumerate(ks) if k == FrameType.I_FRAME]
    assert i_hops == [1, 251, 501]


def test_no_iframe_at_50_by_default():
    ks = kinds(CJSONPipeline("s", contract(120), evaluator=Neutral()), 120)
    assert [i + 1 for i, k in enumerate(ks) if k == FrameType.I_FRAME] == [1]


@pytest.mark.parametrize("value", [None, 0])
def test_disabled_periodic_iframes(value):
    n = 600
    p = CJSONPipeline("s", contract(n), evaluator=Neutral(), i_frame_interval=value)
    ks = kinds(p, n)
    assert [i + 1 for i, k in enumerate(ks) if k == FrameType.I_FRAME] == [1]
    assert p.i_frame_interval is None


@pytest.mark.parametrize("value", [None, 0])
def test_shared_pipeline_accepts_disabled(value):
    sp = SharedCJSONPipeline("s", contract(5), evaluator=Neutral(), i_frame_interval=value)
    for h in range(1, 6):
        sp.submit(big_state_hop(h))
    assert sp.sequence == 5


@pytest.mark.parametrize("bad", [-1, True, False, 1.5, "50"])
def test_invalid_values(bad):
    with pytest.raises(ValueError):
        CJSONPipeline("s", contract(1), i_frame_interval=bad)


def test_resync_on_demand_without_periodic():
    p = CJSONPipeline("s", contract(8), evaluator=Neutral(), i_frame_interval=None)
    rx = StateStore("s")
    kinds_seen = []
    for h in range(1, 9):
        if h == 5:
            p.request_resync()  # the receiver lost hops 3 and 4
        frame = p.process_hop(big_state_hop(h)).frame.data
        kinds_seen.append(frame.frame_type)
        if h not in (3, 4):
            rx.apply_frame(frame)
    assert [i + 1 for i, k in enumerate(kinds_seen) if k == FrameType.I_FRAME] == [1, 5]
    assert rx.get_state() == p.get_state()
    assert rx.seq == 8


def test_gap_without_resync_is_rejected_then_resync_heals():
    p = CJSONPipeline("s", contract(6), evaluator=Neutral(), i_frame_interval=0)
    rx = StateStore("s")
    frames = [p.process_hop(big_state_hop(h)).frame.data for h in range(1, 4)]
    rx.apply_frame(frames[0])
    with pytest.raises(ValueError, match="Out-of-order"):
        rx.apply_frame(frames[2])
    p.request_resync()
    heal = p.process_hop(big_state_hop(4)).frame.data
    assert heal.frame_type == FrameType.I_FRAME
    rx.apply_frame(heal)
    assert rx.get_state() == p.get_state()


def test_is_i_frame_needed_default():
    from cjson_context.delta import DeltaEncoder

    assert DeltaEncoder.is_i_frame_needed(249, 0) is False
    assert DeltaEncoder.is_i_frame_needed(250, 0) is True
