"""Iteration 1 (5.3.0): session isolation, HMAC authenticity, DoS and privacy."""

from __future__ import annotations

import hmac
import json
import threading

import pytest

from cjson_context import (
    CJSONPipeline,
    CompactFrameDecoder,
    DataContract,
    DeltaDecoder,
    DeltaEncoder,
    PipelineContract,
    PipelineHop,
    SharedCJSONPipeline,
    StateStore,
)

KEY = b"0123456789abcdef0123456789abcdef"


def _contract(n: int = 4) -> PipelineContract:
    c = PipelineContract("sec")
    for h in range(1, n + 1):
        c.add_hop(h, f"A{h}")
    return c


def _first_frame(session: str = "sessA", key: bytes | None = None) -> str:
    p = CJSONPipeline(session, _contract(), hmac_key=key)
    r = p.process_hop(PipelineHop(1, "A1", {"x": 1}, ["set x"], 0.9, ["db"]))
    return r.frame.to_compact_json()


class TestSessionIsolation:
    def test_frame_from_other_session_is_rejected(self):
        wire = _first_frame("sessA")
        with pytest.raises(ValueError, match="session"):
            CompactFrameDecoder("sessB").apply_json(wire)

    def test_same_session_is_accepted(self):
        rebuilt = CompactFrameDecoder("sessA").apply_json(_first_frame("sessA"))
        assert rebuilt["state"] == {"x": 1}

    def test_frame_without_session_tag_is_rejected(self):
        frame = json.loads(_first_frame("sessA"))
        with pytest.raises(ValueError):
            CompactFrameDecoder("sessA").apply(frame[:3])

    def test_short_object_envelope_carries_session_tag(self):
        frame = json.loads(_first_frame("sessA"))
        obj = {"d": frame[0], "r": frame[1], "c": frame[2], "s": frame[3]}
        assert CompactFrameDecoder("sessA").apply(obj)["state"] == {"x": 1}
        with pytest.raises(ValueError):
            CompactFrameDecoder("sessB").apply(obj)


class TestHmacAuthenticity:
    def test_authenticated_roundtrip(self):
        rx = CompactFrameDecoder("sessA", hmac_key=KEY)
        assert rx.apply_json(_first_frame("sessA", KEY))["state"] == {"x": 1}

    @pytest.mark.parametrize(
        "mutate",
        [
            lambda f: f[0][2].__setitem__("x", 999999),  # payload
            lambda f: f[0].__setitem__(1, 2),  # sequence
            lambda f: f[1].__setitem__(2, 0.5),  # confidence (reasoning channel)
            lambda f: f[2].__setitem__(0, 3),  # co-adaptation signal
        ],
    )
    def test_tampered_frame_is_rejected(self, mutate):
        frame = json.loads(_first_frame("sessA", KEY))
        mutate(frame)
        rx = CompactFrameDecoder("sessA", hmac_key=KEY)
        with pytest.raises(ValueError):
            rx.apply(frame)
        assert rx.seq == 0 and rx.state == {}

    def test_cross_session_replay_rejected_even_if_tag_rewritten(self):
        frame_a = json.loads(_first_frame("sessA", KEY))
        frame_b = json.loads(_first_frame("sessB", KEY))
        frame_a[3] = frame_b[3]  # attacker rewrites the session tag
        with pytest.raises(ValueError):
            CompactFrameDecoder("sessB", hmac_key=KEY).apply(frame_a)

    def test_missing_mac_rejected_when_key_configured(self):
        with pytest.raises(ValueError, match="MAC"):
            CompactFrameDecoder("sessA", hmac_key=KEY).apply_json(_first_frame("sessA"))

    def test_mac_frame_rejected_by_unkeyed_receiver(self):
        with pytest.raises(ValueError, match="MAC"):
            CompactFrameDecoder("sessA").apply_json(_first_frame("sessA", KEY))

    def test_wrong_key_rejected(self):
        with pytest.raises(ValueError):
            CompactFrameDecoder("sessA", hmac_key=b"x" * 32).apply_json(_first_frame("sessA", KEY))

    def test_mac_independent_of_key_order_serialization(self):
        p = CJSONPipeline("sessA", _contract(), hmac_key=KEY)
        r = p.process_hop(PipelineHop(1, "A1", {"b": 1, "a": {"z": 1, "y": 2}}, ["s"], 0.9))
        reordered = json.dumps(json.loads(r.frame.to_compact_json()), sort_keys=True)
        assert CompactFrameDecoder("sessA", hmac_key=KEY).apply_json(reordered)["seq"] == 1

    def test_constant_time_compare_is_used(self, monkeypatch):
        calls = []
        real = hmac.compare_digest

        def spy(a, b):
            calls.append(1)
            return real(a, b)

        monkeypatch.setattr(hmac, "compare_digest", spy)
        CompactFrameDecoder("sessA", hmac_key=KEY).apply_json(_first_frame("sessA", KEY))
        assert calls

    @pytest.mark.parametrize("bad", [b"short", "a-string-key-of-32-characters!!!", 123])
    def test_invalid_keys_rejected(self, bad):
        with pytest.raises((TypeError, ValueError)):
            CJSONPipeline("s", _contract(), hmac_key=bad)
        with pytest.raises((TypeError, ValueError)):
            CompactFrameDecoder("s", hmac_key=bad)

    def test_key_not_in_repr(self):
        p = CJSONPipeline("sessA", _contract(), hmac_key=KEY)
        r = p.process_hop(PipelineHop(1, "A1", {"x": 1}, [], 0.9))
        assert KEY.decode() not in repr(r) and KEY.decode() not in repr(p.__dict__)

    def test_handshake_and_shared_pipeline_support_hmac(self):
        sp = SharedCJSONPipeline("sessS", _contract(), hmac_key=KEY)
        rx = CompactFrameDecoder.from_handshake(sp.session_handshake(), hmac_key=KEY)
        r = sp.submit(PipelineHop(1, "A1", {"k": 1}, ["set k"], 0.9))
        assert rx.apply_json(r.frame.to_compact_json())["state"] == {"k": 1}

    def test_handshake_auth_mismatch_rejected(self):
        plain = CJSONPipeline("sessH", _contract()).session_handshake()
        keyed = CJSONPipeline("sessH", _contract(), hmac_key=KEY).session_handshake()
        with pytest.raises(ValueError):
            CompactFrameDecoder.from_handshake(plain, hmac_key=KEY)
        with pytest.raises(ValueError):
            CompactFrameDecoder.from_handshake(keyed)

    def test_same_session_replay_rejected(self):
        wire = _first_frame("sessR", KEY)
        rx = CompactFrameDecoder("sessR", hmac_key=KEY)
        rx.apply_json(wire)
        with pytest.raises(ValueError):
            rx.apply_json(wire)
        assert rx.seq == 1


class TestRecursionDoS:
    @pytest.mark.parametrize("payload", ["[" * 100_000 + "]" * 100_000, '{"a":' * 100_000 + "1" + "}" * 100_000])
    def test_deep_json_raises_value_error(self, payload):
        with pytest.raises(ValueError):
            CompactFrameDecoder("s").apply_json(payload)

    def test_deep_python_object_raises_value_error(self):
        deep: list = []
        cur = deep
        for _ in range(100_000):
            nxt: list = []
            cur.append(nxt)
            cur = nxt
        with pytest.raises(ValueError):
            CompactFrameDecoder("s").apply([["I", 1, {"a": deep}], [39, [], 0.5, []], [0], "x"])


class TestDiagnosticPrivacy:
    def test_values_redacted_by_default(self):
        dc = DataContract("A", 1)
        dc.add_field("salary", expected_range=(0, 10))
        dc.add_field("token", expected_values=["a", "b"])
        out = dc.validate({"salary": 987654321, "token": "sk-SECRET-VALUE"})
        text = json.dumps(out)
        assert not out["pass"]
        assert "987654321" not in text and "sk-SECRET-VALUE" not in text
        assert "salary" in text and "token" in text

    def test_values_shown_when_explicitly_opted_in(self):
        dc = DataContract("A", 1, redact_values=False)
        dc.add_field("salary", expected_range=(0, 10))
        assert "987654321" in json.dumps(dc.validate({"salary": 987654321}))

    def test_pipeline_frame_never_contains_raw_value(self):
        c = _contract(1)
        c.get_hop(1)[0].add_field("ssn", expected_values=["redacted"])
        p = CJSONPipeline("s", c)
        r = p.process_hop(PipelineHop(1, "A1", {"other": 1, "ssn": "123-45-6789"}, ["x"], 0.9))
        # the payload legitimately carries the value; diagnostics must not duplicate it
        diag = json.dumps(r.frame.to_compact()[0][3])
        assert "123-45-6789" not in diag


class TestThreadSafetyAndCleanup:
    def test_decoder_concurrent_apply_is_linearizable(self):
        p = CJSONPipeline("s", _contract(60), i_frame_interval=1000)
        frames = [
            p.process_hop(PipelineHop(i, f"A{i}", {f"k{i}": i}, [f"step {i}"], 0.9, [f"s{i}"])).frame.to_compact()
            for i in range(1, 61)
        ]
        rx = CompactFrameDecoder("s")
        barrier = threading.Barrier(8)

        def worker():
            barrier.wait()
            for f in frames:
                while rx.seq < f[0][1]:
                    try:
                        rx.apply(f)
                    except ValueError:
                        if rx.seq >= f[0][1]:
                            break

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert rx.state == p.get_state()
        assert rx.steps == [f"step {i}" for i in range(1, 61)]

    def test_negative_zero_is_a_real_change(self):
        patch = DeltaEncoder.encode({"x": 0.0}, {"x": -0.0})
        assert patch != []
        rebuilt = DeltaDecoder.apply({"x": 0.0}, json.loads(json.dumps(patch)))
        assert json.dumps(rebuilt) == '{"x": -0.0}'

    def test_dead_code_removed(self):
        assert not hasattr(StateStore, "update_reasoning")
        assert not hasattr(StateStore("s"), "_reasoning_state")
        assert "replay_from" not in StateStore.request_context.__code__.co_varnames
        from cjson_context import CJSONFrame, PipelineResult

        assert not hasattr(PipelineResult, "json_baseline_tokens")
        assert not hasattr(PipelineResult, "cjson_tokens")
        assert not hasattr(CJSONFrame, "token_count")
