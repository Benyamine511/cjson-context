"""Iteration 4 (5.3.0): fuzzing and concurrency stress over the real wire."""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor

from cjson_context import CJSONPipeline, CompactFrameDecoder, DeltaDecoder, DeltaEncoder, PipelineContract, PipelineHop
from cjson_context.evaluator import EvalResult

KEY = b"stress-key-0123456789abcdef!!!!!"


def _strict(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_strict(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return json.dumps(a) == json.dumps(b)
    return a == b


def test_fuzz_10000_pairs_roundtrip_through_json_wire():
    rng = random.Random(1234)

    def leaf():
        return rng.choice([True, False, 0, 1, 1.0, 0.0, -0.0, -1, 2.5, None, "a", "1", "$delete", [], [1], [True], {}])

    def gen(d=0):
        out = {}
        for _ in range(rng.randint(0, 5)):
            k = rng.choice(["a", "b", "$delete", "c", "d", "0", "é"])
            out[k] = gen(d + 1) if d < 3 and rng.random() < 0.35 else leaf()
        return out

    failures = 0
    for _ in range(10_000):
        a, b = gen(), gen()
        wire = json.loads(json.dumps(DeltaEncoder.encode(a, b)))
        if not _strict(DeltaDecoder.apply(a, wire), b):
            failures += 1
    assert failures == 0


class _Neutral:
    def evaluate(self, *a, **k):
        return EvalResult({"pass": True}, {"pass": True}, {"status": "PASS"}, {"passed": True}, ["STABLE"])


def test_concurrent_authenticated_sessions_are_isolated():
    """16 sessions encoded and decoded concurrently; every receiver converges."""
    c = PipelineContract("c")
    for i in range(1, 101):
        c.add_hop(i, "a")

    def session(n: int) -> bool:
        sid = f"session-{n}"
        p = CJSONPipeline(sid, c, evaluator=_Neutral(), hmac_key=KEY, i_frame_interval=17)
        rx = CompactFrameDecoder(sid, hmac_key=KEY)
        other = CompactFrameDecoder(f"session-{n + 1}", hmac_key=KEY)
        rejected = 0
        for h in range(1, 101):
            wire = p.process_hop(PipelineHop(h, "a", {f"k{h % 13}": {"n": n, "h": h}}, [f"s{h}"], 0.9)).frame
            text = wire.to_compact_json()
            rx.apply_json(text, include_state=False)
            try:
                other.apply_json(text)
            except ValueError:
                rejected += 1
        return rx.state == p.get_state() and rejected == 100

    with ThreadPoolExecutor(max_workers=16) as pool:
        assert all(pool.map(session, range(16)))
