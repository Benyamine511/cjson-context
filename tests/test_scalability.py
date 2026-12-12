"""Iteration 2 (5.3.0): bounded memory and O(|delta|) hop cost."""

from __future__ import annotations

import copy
import json
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from cjson_context import (
    CJSONPipeline,
    CompactFrameDecoder,
    DeltaDecoder,
    DeltaEncoder,
    DeltaError,
    EmbeddingEngine,
    PipelineContract,
    PipelineHop,
    StateStore,
)
from cjson_context.evaluator import EvalResult

ROOT = Path(__file__).resolve().parents[1]


class Neutral:
    def evaluate(self, *a, **k):
        return EvalResult({"pass": True}, {"pass": True}, {"status": "PASS"}, {"passed": True}, ["STABLE"])


def _contract(n: int) -> PipelineContract:
    c = PipelineContract("scale")
    for h in range(1, n + 1):
        c.add_hop(h, "a")
    return c


class TestBoundedMemory:
    def test_history_is_bounded_but_summary_is_exact(self):
        p = CJSONPipeline("s", _contract(1500), evaluator=Neutral(), max_history=100, measure_baseline=True)
        total = 0
        for h in range(1, 1501):
            total += p.process_hop(PipelineHop(h, "a", {"k": h}, [], 0.9)).cjson_bytes
        assert len(p.results) == 100
        assert p.results[-1].hop == 1500
        s = p.summary()
        assert s["hops"] == 1500 and s["frame_cjson_bytes"] == total

    def test_default_history_limit(self):
        assert CJSONPipeline("s", _contract(1), evaluator=Neutral()).max_history == 1000

    def test_reasoning_window_bounds_iframes_and_stays_in_sync(self):
        p = CJSONPipeline("s", _contract(2001), evaluator=Neutral(), i_frame_interval=10**6)
        rx = CompactFrameDecoder("s")
        for h in range(1, 2001):
            r = p.process_hop(PipelineHop(h, "a", {"k": h}, [f"step {h}"], 0.9, [f"src{h}"]))
            rx.apply(r.frame.to_compact())
        assert len(p.reasoning_channel.steps) == 500
        assert len(rx.steps) == 500 and rx.steps == list(p.reasoning_channel.steps)
        assert rx.sources and set(rx.sources) == set(p.reasoning_channel.sources)
        p.request_resync()
        r = p.process_hop(PipelineHop(2001, "a", {"k": 1}, ["x"], 0.9))
        assert r.cjson_bytes < 20_000
        fresh = CompactFrameDecoder("s")
        fresh.apply(r.frame.to_compact())
        assert fresh.steps == list(p.reasoning_channel.steps)

    def test_reasoning_window_configurable(self):
        p = CJSONPipeline("s", _contract(50), evaluator=Neutral(), max_reasoning_history=10)
        for h in range(1, 51):
            p.process_hop(PipelineHop(h, "a", {}, [f"s{h}"], 0.9))
        assert len(p.reasoning_channel.steps) == 10


class TestEmbeddingEngine:
    def setup_method(self):
        EmbeddingEngine.reset_instance()

    def teardown_method(self):
        EmbeddingEngine.reset_instance()

    def test_thread_safe_singleton(self):
        seen = []
        barrier = threading.Barrier(32)

        def make():
            barrier.wait()
            seen.append(EmbeddingEngine())

        ts = [threading.Thread(target=make) for _ in range(32)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        assert len({id(x) for x in seen}) == 1

    def test_init_is_idempotent_and_cache_is_bounded_lru(self, monkeypatch):
        pytest.importorskip("numpy")

        class FakeModel:
            def encode(self, texts, **kw):
                import numpy as np

                if isinstance(texts, str):
                    return np.ones(3) / 3**0.5
                return np.ones((len(texts), 3)) / 3**0.5

        e = EmbeddingEngine(cache_size=8)
        e._model, e._backend = FakeModel(), "sentence-transformers"
        for i in range(20):
            e.embed(f"t{i}")
        assert e.cache_len() == 8
        e2 = EmbeddingEngine()
        assert e2 is e and e2.cache_len() == 8  # __init__ must not reset state

    def test_any_model_init_error_falls_back_to_lexical(self, monkeypatch):
        import types

        mod = types.ModuleType("sentence_transformers")

        class Boom:
            def __init__(self, *a, **k):
                raise OSError("no network to download model")

        mod.SentenceTransformer = Boom
        monkeypatch.setitem(sys.modules, "sentence_transformers", mod)
        e = EmbeddingEngine()
        assert e.backend == "lexical"
        assert e.backend_error == "OSError"
        assert e.best_similarity("raw count", ["loaded raw data"]) > 0

    def test_import_without_numpy(self):
        code = "import sys; sys.modules['numpy']=None; import cjson_context; print(cjson_context.__version__)"
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=False)
        assert out.returncode == 0, out.stderr


class TestCpuScalability:
    def test_baseline_measurement_is_opt_in(self):
        p = CJSONPipeline("s", _contract(2), evaluator=Neutral())
        r = p.process_hop(PipelineHop(1, "a", {"x": 1}, [], 0.9))
        assert r.json_baseline_bytes is None and p.summary()["baseline_measured"] is False
        p2 = CJSONPipeline("s", _contract(2), evaluator=Neutral(), measure_baseline=True)
        assert p2.process_hop(PipelineHop(1, "a", {"x": 1}, [], 0.9)).json_baseline_bytes > 0

    def test_hop_cost_does_not_scale_with_state_size(self):
        def per_hop(nkeys: int) -> float:
            p = CJSONPipeline("s", _contract(60), evaluator=Neutral(), i_frame_interval=10**6)
            p.process_hop(PipelineHop(1, "a", {f"k{i}": i for i in range(nkeys)}, [], 0.9))
            t = time.perf_counter()
            for h in range(2, 52):
                p.process_hop(PipelineHop(h, "a", {"k0": h}, [], 0.9))
            return (time.perf_counter() - t) / 50

        small = min(per_hop(100) for _ in range(3))
        large = min(per_hop(20_000) for _ in range(3))
        # 5.2.3 scaled linearly (~40x from 100 to 5,000 keys).
        assert large < small * 4

    def test_contribution_encoder_matches_canonical_encoder(self):
        rng = random.Random(7)

        def leaf():
            return rng.choice([True, False, 0, 1, 1.0, 0.0, -0.0, None, "a", [], [1], {}])

        def gen(d=0):
            return {
                rng.choice("abcdef"): (gen(d + 1) if d < 3 and rng.random() < 0.4 else leaf())
                for _ in range(rng.randint(0, 5))
            }

        def merge(dst, src):
            for k, v in src.items():
                if isinstance(v, dict) and isinstance(dst.get(k), dict) and v:
                    merge(dst[k], v)
                else:
                    dst[k] = copy.deepcopy(v)

        for _ in range(10_000):
            old, contrib = gen(), gen()
            paths = [[rng.choice("abcdef") for _ in range(rng.randint(1, 3))] for _ in range(rng.randint(0, 2))]
            new = copy.deepcopy(old)
            merge(new, contrib)
            for path in paths:
                parent = new
                for key in path[:-1]:
                    parent = parent.get(key) if isinstance(parent, dict) else None
                if isinstance(parent, dict):
                    parent.pop(path[-1], None)
            expected = DeltaEncoder.encode(old, new)
            got = DeltaEncoder.encode_contribution(old, contrib, paths)
            assert got == expected, (old, contrib, paths)
            assert DeltaDecoder.apply(old, json.loads(json.dumps(got))) == new

    def test_in_place_commit_is_atomic(self):
        s = StateStore("t")
        s.apply_delta({"a": 1, "n": {"x": 1}, "s": 5}, 1, True)
        before = s.get_state()
        with pytest.raises(DeltaError):
            s.apply_delta([{"a": 2, "b": 3}, ["n"], {"s": [{"y": 1}]}], 2)
        assert s.get_state() == before and s.seq == 1

    def test_store_state_not_aliased_to_frame_payload(self):
        p = CJSONPipeline("s", _contract(3), evaluator=Neutral(), i_frame_interval=100)
        p.process_hop(PipelineHop(1, "a", {"x": {"y": 1}}, [], 0.9))
        r = p.process_hop(PipelineHop(2, "a", {"z": {"w": 1}}, [], 0.9))
        r.frame.data.delta[0]["z"]["w"] = 999  # caller mutates the emitted frame
        assert p.get_state()["z"] == {"w": 1}


class TestFrameSelectionAccountsForReasoning:
    def test_tiny_state_with_reasoning_history_uses_p_frames(self):
        # 5.2.3 compared data sizes only: with a 1-key state the snapshot was
        # always a few bytes smaller, so *every* hop became an I-frame that
        # re-sent the whole reasoning history.
        p = CJSONPipeline("s", _contract(200), evaluator=Neutral(), i_frame_interval=10**6)
        kinds = [
            p.process_hop(PipelineHop(h, "a", {"k": h}, [f"step {h}"], 0.9, [f"src{h}"])).frame.data.frame_type.value
            for h in range(1, 201)
        ]
        assert kinds[0] == "I" and kinds.count("I") == 1

    def test_large_data_change_still_switches_to_snapshot(self):
        p = CJSONPipeline("s", _contract(3), evaluator=Neutral(), i_frame_interval=100)
        p.process_hop(PipelineHop(1, "a", {f"k{i}": i for i in range(50)}, [], 0.9))
        # replacing 50 keys by 1: the patch lists 50 deletions, the snapshot is tiny
        r = p.process_hop(PipelineHop(2, "a", {"only": 1}, [], 0.9, full_state=True))
        assert r.frame.data.frame_type.value == "I"
