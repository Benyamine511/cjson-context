import copy
import json
import random

import pytest

from cjson_context import (
    CJSONPipeline,
    CompactFrameDecoder,
    DataContract,
    DeltaDecoder,
    DeltaEncoder,
    DeltaError,
    Evaluator,
    PipelineContract,
    PipelineHop,
    ProtocolOffer,
    ReasoningContract,
    StateStore,
    negotiate,
)


class TestCompactTreeDelta:
    def test_add_update_delete_roundtrip(self):
        old = {"a": 1, "nested": {"x": 1, "gone": True}, "arr": [1, 2]}
        new = {"a": 2, "nested": {"x": 1, "empty": {}}, "arr": [1, 3], "b": None}
        patch = DeltaEncoder.encode(old, new)
        assert patch == [{"a": 2, "b": None, "arr": [1, 3]}, [], {"nested": [{"empty": {}}, ["gone"]]}]
        assert DeltaDecoder.apply(old, patch) == new

    def test_empty_and_noop(self):
        assert DeltaEncoder.encode({}, {}) == []
        assert DeltaDecoder.apply({}, []) == {}
        assert DeltaDecoder.apply({"x": {}}, []) == {"x": {}}

    def test_delete_marker_is_plain_user_data(self):
        old = {"a": {"$delete": True}, "b": 1}
        new = {"a": {"$delete": False}}
        assert DeltaDecoder.apply(old, DeltaEncoder.encode(old, new)) == new

    def test_nested_empty_object_replacement(self):
        old = {"x": {"a": 1}}
        new = {"x": {}}
        assert DeltaEncoder.encode(old, new) == [{}, [], {"x": [{}, ["a"]]}]
        assert DeltaDecoder.apply(old, DeltaEncoder.encode(old, new)) == new

    def test_arrays_are_atomic(self):
        old = {"a": [1, 2, 3]}
        new = {"a": [1, 2, 4]}
        patch = DeltaEncoder.encode(old, new)
        assert patch[0] == {"a": [1, 2, 4]}
        assert DeltaDecoder.apply(old, patch) == new

    def test_invalid_inputs_rejected(self):
        c = PipelineContract("invalid")
        c.add_hop(1, "A")
        p = CJSONPipeline("s", c)
        with pytest.raises(ValueError):
            p.process_hop(PipelineHop(1, "A", {}, [], 0.9, ["dup", "dup"]))
        with pytest.raises(ValueError):
            p.process_hop(PipelineHop(1, "A", {}, [], 0.9, full_state=1))

    def test_invalid_patch_is_atomic(self):
        old = {"a": 1}
        with pytest.raises(DeltaError):
            DeltaDecoder.apply(old, [{"b": 2}, ["b"], []])
        assert old == {"a": 1}

    def test_invalid_nested_parent(self):
        with pytest.raises(DeltaError):
            DeltaDecoder.apply({"x": 1}, [{}, [], {"x": [{"a": 2}]}])

    def test_conflicting_operations_rejected(self):
        with pytest.raises(DeltaError):
            DeltaDecoder.apply({"a": 1}, [{"a": 2}, ["a"], {}])
        with pytest.raises(DeltaError):
            DeltaDecoder.apply({"a": {}}, [{"a": {}}, [], {"a": [{"x": 1}]}])

    def test_non_finite_numbers_rejected(self):
        with pytest.raises(DeltaError):
            DeltaEncoder.encode({}, {"x": float("nan")})

    def test_randomized_roundtrip(self):
        rng = random.Random(42)

        def gen(depth=0):
            out = {}
            for i in range(rng.randint(0, 5)):
                k = f"k{i}"
                if depth < 3 and rng.random() < 0.35:
                    out[k] = gen(depth + 1)
                elif rng.random() < 0.5:
                    out[k] = rng.randint(-10, 10)
                else:
                    out[k] = [rng.randint(0, 5) for _ in range(rng.randint(0, 4))]
            return out

        for _ in range(500):
            a, b = gen(), gen()
            assert DeltaDecoder.apply(a, DeltaEncoder.encode(a, b)) == b

    @pytest.mark.parametrize(
        "old,new",
        [
            ({"v": True}, {"v": 1}),
            ({"v": False}, {"v": 0}),
            ({"v": 1}, {"v": True}),
            ({"v": 0}, {"v": False}),
            ({"nested": {"v": True}}, {"nested": {"v": 1}}),
            ({"v": [True, {"x": 1}]}, {"v": [1, {"x": 1.0}]}),
            ({"v": 1}, {"v": 1.0}),
            ({"v": 1.0}, {"v": 1}),
        ],
    )
    def test_json_type_changes_roundtrip_exactly(self, old, new):
        patch = DeltaEncoder.encode(old, new)
        assert patch != []
        rebuilt = DeltaDecoder.apply(old, patch)
        assert json.dumps(rebuilt, sort_keys=True) == json.dumps(new, sort_keys=True)

    def test_identical_nested_values_remain_noop(self):
        old = {"a": [1, True, {"x": None}], "b": {"c": 1.0}}
        assert DeltaEncoder.encode(old, copy.deepcopy(old)) == []


class TestStateStore:
    def test_initial_and_contiguous_frames(self):
        s = StateStore("t")
        s.apply_delta({"a": 1}, 1, True)
        s.apply_delta(DeltaEncoder.encode(s.get_state(), {"a": 1, "b": 2}), 2)
        assert s.get_state() == {"a": 1, "b": 2}

    def test_gap_rejected_without_mutation(self):
        s = StateStore("t")
        s.apply_delta({"a": 1}, 1, True)
        before = s.get_state()
        with pytest.raises(ValueError):
            s.apply_delta(DeltaEncoder.encode(before, {"a": 2}), 3)
        assert s.get_state() == before and s.seq == 1

    def test_i_frame_resynchronizes(self):
        s = StateStore("t")
        s.apply_delta({"a": 1}, 1, True)
        s.apply_delta({"a": 5}, 8, True)
        assert s.get_state() == {"a": 5} and s.seq == 8


class TestCrossChannelContracts:
    def test_required_data_field_must_be_mentioned_in_reasoning(self):
        dc = DataContract("A", 1)
        dc.add_field("risk_score", expected_range=(0, 1), required_in_reasoning=True)
        rc = ReasoningContract("A", 1)
        rc.add_step("compute risk")
        evaluator = Evaluator()
        missing = evaluator.evaluate_reasoning(["computed the customer result"], rc, dc)
        assert not missing["pass"]
        assert missing["missing_required_fields"] == ["risk_score"]
        present = evaluator.evaluate_reasoning(["compute risk score for customer"], rc, dc)
        assert present["pass"]

    def test_contract_threshold_is_used(self):
        rc = ReasoningContract("A", 1, expected_steps=["alpha beta"], coverage_threshold=0.9)
        evaluator = Evaluator(coverage_threshold=0.1)
        result = evaluator.evaluate_reasoning(["alpha"], rc)
        assert not result["pass"]


class TestProtocol:
    def test_negotiation(self):
        assert negotiate(ProtocolOffer(), ProtocolOffer()).delta_format == "tree_v1"

    def test_incompatible_format(self):
        with pytest.raises(ValueError):
            negotiate(ProtocolOffer(), ProtocolOffer(delta_format="ops_v1"))


class TestPipelineAndCompactReceiver:
    def _contract(self):
        c = PipelineContract("demo")
        for h in range(1, 5):
            c.add_hop(h, f"A{h}")
        return c

    def test_pipeline_accumulates_incremental_agent_outputs(self):
        p = CJSONPipeline("s", self._contract())
        p.process_hop(PipelineHop(1, "A1", {"customer": {"id": 1, "name": "Ada"}}, ["load customer"], 0.90, ["db"]))
        p.process_hop(
            PipelineHop(2, "A2", {"customer": {"name": "Ada Lovelace"}, "risk": 0.2}, ["score risk"], 0.88, ["model"])
        )
        assert p.get_state() == {"customer": {"id": 1, "name": "Ada Lovelace"}, "risk": 0.2}

    def test_explicit_delete_path_and_empty_object_replace(self):
        c = PipelineContract("replace")
        c.add_hop(1, "A")
        c.add_hop(2, "B")
        p = CJSONPipeline("s", c)
        p.process_hop(PipelineHop(1, "A", {"obj": {"a": 1}, "gone": True}, [], 0.9))
        p.process_hop(PipelineHop(2, "B", {"obj": {}}, [], 0.9, delete_paths=[["gone"]]))
        assert p.get_state() == {"obj": {}}

    def test_compact_receiver_reconstructs_dual_channel(self):
        p = CJSONPipeline("s", self._contract(), i_frame_interval=50)
        receiver = CompactFrameDecoder("s")
        hops = [
            PipelineHop(1, "A1", {"x": 1, "profile": {"name": "Ada"}}, ["load profile"], 0.90, ["db"]),
            PipelineHop(2, "A2", {"x": 2, "profile": {"age": 36}}, ["calculate score"], 0.88, ["model"]),
            PipelineHop(3, "A3", {"flag": True}, ["validate result"], 0.86, ["rules"]),
            PipelineHop(4, "A4", {"x": 2}, ["publish result"], 0.80, ["api"]),
        ]
        for hop in hops:
            result = p.process_hop(hop)
            rebuilt = receiver.apply(result.frame.to_compact())
            assert rebuilt["state"] == p.get_state()
            assert rebuilt["steps"] == list(p.reasoning_channel.steps)
            assert rebuilt["sources"] == sorted(p.reasoning_channel.sources)
            assert rebuilt["confidence"] == pytest.approx(p.reasoning_channel.confidence_anchor, abs=1e-12)
            assert abs(rebuilt["confidence"] - hop.confidence) < 0.050001

    def test_non_contiguous_sender_hop_forces_checkpoint(self):
        p = CJSONPipeline("s", self._contract(), i_frame_interval=100)
        receiver = CompactFrameDecoder("s")
        first = p.process_hop(PipelineHop(1, "A1", {"a": 1}, ["one"], 0.9))
        receiver.apply(first.frame.to_compact())
        third = p.process_hop(PipelineHop(3, "A3", {"c": 3}, ["three"], 0.8))
        assert third.frame.data.frame_type.value == "I"
        rebuilt = receiver.apply(third.frame.to_compact())
        assert rebuilt["state"] == p.get_state()
        assert rebuilt["steps"] == ["one", "three"]

    def test_confidence_suppression_does_not_accumulate_drift(self):
        c = PipelineContract("confidence")
        for h in range(1, 8):
            c.add_hop(h, f"A{h}")
        p = CJSONPipeline("s", c, i_frame_interval=100)
        receiver = CompactFrameDecoder("s")
        values = [0.50, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56]
        for i, value in enumerate(values, 1):
            result = p.process_hop(PipelineHop(i, f"A{i}", {f"v{i}": i}, [], value))
            rebuilt = receiver.apply(result.frame.to_compact())
            assert abs(rebuilt["confidence"] - value) < 0.050001

    def test_resync_checkpoint_recovers_both_channels_after_loss(self):
        p = CJSONPipeline("s", self._contract(), i_frame_interval=100)
        receiver = CompactFrameDecoder("s")
        h1 = p.process_hop(PipelineHop(1, "A1", {"a": 1}, ["step one"], 0.9, ["src1"]))
        receiver.apply(h1.frame.to_compact())
        # Simulate loss of the next two P-frames.
        p.process_hop(PipelineHop(2, "A2", {"b": 2}, ["step two"], 0.88, ["src2"]))
        p.process_hop(PipelineHop(3, "A3", {"c": 3}, ["step three"], 0.86, ["src3"]))
        p.request_resync()
        recovery = p.process_hop(PipelineHop(4, "A4", {"d": 4}, ["step four"], 0.8, ["src4"]))
        assert recovery.frame.data.frame_type.value == "I"
        assert recovery.frame.reasoning.is_snapshot
        rebuilt = receiver.apply(recovery.frame.to_compact())
        assert rebuilt["state"] == p.get_state()
        assert rebuilt["steps"] == list(p.reasoning_channel.steps)
        assert rebuilt["sources"] == sorted(p.reasoning_channel.sources)
        assert rebuilt["confidence"] == pytest.approx(0.8)

    def test_adaptive_snapshot_when_delta_is_larger(self):
        c = PipelineContract("small")
        c.add_hop(1, "A")
        c.add_hop(2, "B")
        p = CJSONPipeline("s", c, i_frame_interval=100)
        p.process_hop(PipelineHop(1, "A", {"x": 1}, [], 0.9))
        r = p.process_hop(PipelineHop(2, "B", {"huge_new_field": "x" * 1000}, [], 0.9))
        assert r.frame.data.frame_type.value in ("I", "P")

    def test_handshake_negotiation_and_strict_json_decode(self):
        c = PipelineContract("small")
        c.add_hop(1, "A")
        p = CJSONPipeline("s", c)
        decoder = CompactFrameDecoder.from_handshake(p.session_handshake())
        result = p.process_hop(PipelineHop(1, "A", {"x": 1}, ["start"], 0.9))
        rebuilt = decoder.apply_json(result.frame.to_compact_json())
        assert rebuilt["state"] == {"x": 1}
        with pytest.raises(ValueError):
            decoder.apply_json('{"a":1,"a":2}')
        with pytest.raises(ValueError):
            decoder.apply_json("[]", max_bytes=1)

    def test_wire_payload_is_compact_array(self):
        c = PipelineContract("small")
        c.add_hop(1, "A")
        p = CJSONPipeline("s", c)
        r = p.process_hop(PipelineHop(1, "A", {"x": 1}, ["start"], 0.9, ["src"]))
        compact = r.frame.to_compact_json()
        assert compact.startswith('[["I"')
        assert len(compact.encode("utf-8")) == r.cjson_bytes

    def test_pipeline_reports_bytes_not_tokens(self):
        c = PipelineContract("small")
        c.add_hop(1, "A")
        p = CJSONPipeline("s", c, measure_baseline=True)
        r = p.process_hop(PipelineHop(1, "A", {"x": 1}, [], 0.9))
        assert r.cjson_bytes > 0 and r.json_baseline_bytes > 0
        assert "total_json_bytes" in p.summary()
