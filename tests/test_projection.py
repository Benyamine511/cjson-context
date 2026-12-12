"""TDD suite for per-agent context projection (CJSON 5.4)."""

import copy
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import ClassVar

import pytest

import cjson_context
from cjson_context import (
    CJSONPipeline,
    ContextProjector,
    ContextSpec,
    PipelineContract,
    PipelineHop,
    ProjectedContext,
    SharedCJSONPipeline,
    StateStore,
)
from cjson_context import projection as proj

STATE = {
    "client": {"name": "Ali", "age": 30, "address": {"city": "Paris", "zip": "75001"}},
    "metrics": {"score": 0.93, "latency_ms": 12},
    "workers": {
        "w1": {"status": "ok", "log": "a" * 40},
        "w2": {"status": "failed", "log": "b" * 40},
        "w3": {"log": "no status here"},
    },
    "notes": "x" * 200,
}


@pytest.fixture(autouse=True)
def _fresh_counter_cache():
    proj._reset_token_counter_cache()
    yield
    proj._reset_token_counter_cache()


@pytest.fixture
def no_tiktoken(monkeypatch):
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    proj._reset_token_counter_cache()


def project(spec, state=STATE, **kw):
    return ContextProjector().project(state, spec, **kw)


class TestSpecValidation:
    def test_frozen(self):
        spec = ContextSpec("r", ("client.name",))
        with pytest.raises(AttributeError):
            spec.role = "x"  # type: ignore[misc]

    def test_defaults(self):
        spec = ContextSpec("r", ("a",))
        assert spec.optional_paths == ()
        assert spec.include_last_delta is False
        assert spec.max_tokens is None
        assert spec.strict_required is False
        assert spec.tokenizer_encoding == "cl100k_base"

    @pytest.mark.parametrize("bad", ["", ".", "a.", ".a", "a..b", "a.b.", " ", "a. .b", "a*", "*a", "a.**", "a.b*"])
    def test_malformed_paths_rejected(self, bad):
        with pytest.raises(ValueError):
            ContextSpec("r", (bad,))
        with pytest.raises(ValueError):
            ContextSpec("r", ("ok",), optional_paths=(bad,))

    def test_non_string_path_rejected(self):
        with pytest.raises(ValueError):
            ContextSpec("r", (1,))  # type: ignore[arg-type]

    @pytest.mark.parametrize("role", ["", None, 3, "bad\nrole"])
    def test_bad_role(self, role):
        with pytest.raises(ValueError):
            ContextSpec(role, ("a",))  # type: ignore[arg-type]

    @pytest.mark.parametrize("budget", [0, -1, True, 1.5, "10"])
    def test_bad_budget(self, budget):
        with pytest.raises(ValueError):
            ContextSpec("r", ("a",), max_tokens=budget)  # type: ignore[arg-type]

    def test_lists_are_coerced_to_tuples(self):
        spec = ContextSpec("r", ["a", "b"], optional_paths=["c"])  # type: ignore[arg-type]
        assert spec.required_paths == ("a", "b")
        assert spec.optional_paths == ("c",)

    def test_too_deep_path(self):
        with pytest.raises(ValueError):
            ContextSpec("r", (".".join("k" * 1 for _ in range(200)),))


class TestSelection:
    def test_exact_nested_paths(self):
        ctx = project(ContextSpec("r", ("client.name", "metrics.score", "client.address.city")))
        assert ctx.data == {
            "client": {"name": "Ali", "address": {"city": "Paris"}},
            "metrics": {"score": 0.93},
        }
        assert set(ctx.included_paths) == {"client.name", "metrics.score", "client.address.city"}
        assert ctx.missing_required == ()
        assert "age" not in ctx.data["client"]

    def test_whole_subtree(self):
        ctx = project(ContextSpec("r", ("client.address",)))
        assert ctx.data == {"client": {"address": {"city": "Paris", "zip": "75001"}}}

    def test_wildcard_children(self):
        ctx = project(ContextSpec("r", ("workers.*",)))
        assert ctx.data == {"workers": {k: STATE["workers"][k] for k in ("w1", "w2", "w3")}}
        assert set(ctx.included_paths) == {"workers.w1", "workers.w2", "workers.w3"}

    def test_wildcard_with_suffix_skips_absent(self):
        ctx = project(ContextSpec("r", ("workers.*.status",)))
        assert ctx.data == {"workers": {"w1": {"status": "ok"}, "w2": {"status": "failed"}}}
        assert ctx.missing_required == ()

    def test_wildcard_without_any_match_is_missing(self):
        ctx = project(ContextSpec("r", ("workers.*.nothing",)))
        assert ctx.data == {}
        assert ctx.missing_required == ("workers.*.nothing",)

    def test_missing_not_strict(self):
        ctx = project(ContextSpec("r", ("client.name", "client.email", "ghost.deep.path", "notes.sub")))
        assert ctx.data == {"client": {"name": "Ali"}}
        assert ctx.missing_required == ("client.email", "ghost.deep.path", "notes.sub")

    def test_missing_strict_raises_keyerror(self):
        with pytest.raises(KeyError, match="client.email"):
            project(ContextSpec("r", ("client.name", "client.email"), strict_required=True))

    def test_missing_optional_is_silent(self):
        ctx = project(ContextSpec("r", ("client.name",), optional_paths=("ghost",)))
        assert ctx.missing_required == ()
        assert ctx.dropped_paths == ()
        assert ctx.data == {"client": {"name": "Ali"}}

    def test_overlapping_paths_are_superset_in_any_order(self):
        for req in (("client", "client.name"), ("client.name", "client")):
            ctx = project(ContextSpec("r", req))
            assert ctx.data == {"client": STATE["client"]}

    def test_none_and_falsy_values_are_present(self):
        state = {"a": None, "b": 0, "c": "", "d": {}, "e": False}
        ctx = project(ContextSpec("r", ("a", "b", "c", "d", "e")), state=state)
        assert ctx.data == state
        assert ctx.missing_required == ()

    def test_path_through_non_object_is_missing(self):
        ctx = project(ContextSpec("r", ("metrics.score.deeper",)))
        assert ctx.missing_required == ("metrics.score.deeper",)

    def test_lists_are_atomic_leaves(self):
        state = {"items": [1, 2, {"k": "v"}], "o": {"p": 1}}
        ctx = project(ContextSpec("r", ("items",)), state=state)
        assert ctx.data == {"items": [1, 2, {"k": "v"}]}
        assert project(ContextSpec("r", ("items.0",)), state=state).missing_required == ("items.0",)

    def test_deterministic_regardless_of_insertion_order(self):
        a = {"w": {"b": {"s": 1}, "a": {"s": 2}}}
        b = {"w": {"a": {"s": 2}, "b": {"s": 1}}}
        spec = ContextSpec("r", ("w.*.s",))
        assert project(spec, state=a).to_prompt_block() == project(spec, state=b).to_prompt_block()
        assert project(spec, state=a).included_paths == project(spec, state=b).included_paths


class TestIsolation:
    def test_result_is_a_copy(self):
        state = copy.deepcopy(STATE)
        ctx = project(ContextSpec("r", ("client", "workers.*")), state=state)
        ctx.data["client"]["name"] = "HACKED"
        ctx.data["workers"]["w1"]["status"] = "HACKED"
        assert state == STATE

    def test_later_state_mutation_does_not_leak_into_result(self):
        state = copy.deepcopy(STATE)
        ctx = project(ContextSpec("r", ("client",)), state=state)
        state["client"]["name"] = "Bob"
        assert ctx.data["client"]["name"] == "Ali"

    def test_projection_does_not_mutate_state(self):
        state = copy.deepcopy(STATE)
        project(
            ContextSpec("r", ("client", "ghost"), optional_paths=("notes",), max_tokens=500, include_last_delta=True),
            state=state,
            last_delta={"set": {"a": 1}},
        )
        assert state == STATE

    def test_frozen_result(self):
        ctx = project(ContextSpec("r", ("client.name",)))
        with pytest.raises(AttributeError):
            ctx.seq = 5  # type: ignore[misc]
        assert isinstance(ctx, ProjectedContext)

    def test_last_delta_is_copied(self):
        delta = {"set": {"a": {"x": 1}}}
        ctx = project(ContextSpec("r", ("client.name",), include_last_delta=True), last_delta=delta)
        ctx.last_delta["set"]["a"]["x"] = 2
        assert delta == {"set": {"a": {"x": 1}}}

    def test_no_code_execution_on_hostile_paths(self):
        for path in ("__class__", "client.__class__", "__import__('os')", "client.name.__len__"):
            ctx = project(ContextSpec("r", (path,)))
            assert ctx.data == {}
            assert ctx.missing_required == (path,)

    def test_roundtrip_json_safe(self):
        ctx = project(ContextSpec("r", ("client", "workers.*.status")))
        assert json.loads(ctx.to_json())["data"] == ctx.data


class TestLastDelta:
    def test_included_when_requested(self):
        delta = {"set": {"metrics.score": 0.93}, "delete": ["tmp"]}
        ctx = project(ContextSpec("r", ("client.name",), include_last_delta=True), last_delta=delta, seq=7)
        assert ctx.last_delta == delta
        assert ctx.seq == 7
        assert json.loads(ctx.to_json())["_delta"] == delta

    def test_not_included_by_default(self):
        ctx = project(ContextSpec("r", ("client.name",)), last_delta={"set": {"a": 1}})
        assert ctx.last_delta is None
        assert "_delta" not in json.loads(ctx.to_json())

    def test_requested_but_unavailable(self):
        ctx = project(ContextSpec("r", ("client.name",), include_last_delta=True))
        assert ctx.last_delta is None
        assert ctx.dropped_paths == ()

    def test_dropped_when_it_does_not_fit(self):
        spec0 = ContextSpec("r", ("client.name",))
        need = project(spec0).token_count
        big = {"set": {f"k{i}": f"value {i}" for i in range(50)}}
        ctx = project(ContextSpec("r", ("client.name",), include_last_delta=True, max_tokens=need + 3), last_delta=big)
        assert ctx.last_delta is None
        assert ctx.dropped_paths == ("_delta",)
        assert ctx.truncated is True
        assert ctx.token_count <= need + 3


class TestTokenBudget:
    SPEC_KW: ClassVar[dict[str, tuple[str, ...]]] = {
        "required_paths": ("client.name",),
        "optional_paths": ("metrics", "workers.*.status", "client.address", "notes"),
    }

    def test_no_budget_includes_everything_not_truncated(self):
        ctx = project(ContextSpec("r", **self.SPEC_KW))
        assert ctx.truncated is False
        assert ctx.dropped_paths == ()
        assert ctx.token_budget is None
        assert ctx.token_count > 0
        assert "notes" in ctx.data

    def test_budget_never_exceeded_and_drops_lowest_priority_first(self):
        full = project(ContextSpec("r", **self.SPEC_KW))
        seen_dropped = []
        for budget in range(full.token_count, 0, -1):
            try:
                ctx = project(ContextSpec("r", max_tokens=budget, **self.SPEC_KW))
            except ValueError:
                break
            assert ctx.token_count <= budget
            assert ctx.token_budget == budget
            opt = list(self.SPEC_KW["optional_paths"])
            dropped = list(ctx.dropped_paths)
            # dropped set is always a suffix of the priority list
            assert dropped == opt[len(opt) - len(dropped) :]
            assert ctx.truncated is bool(dropped)
            seen_dropped.append(len(dropped))
        assert seen_dropped == sorted(seen_dropped)  # monotone as budget shrinks
        assert max(seen_dropped) == len(self.SPEC_KW["optional_paths"])

    def test_priority_not_skipped_for_smaller_lower_priority(self):
        # "notes" (200 chars) is first priority and does not fit; the tiny
        # "metrics.latency_ms" (lower priority) must NOT sneak in before it.
        base = project(ContextSpec("r", ("client.name",)))
        spec = ContextSpec(
            "r", ("client.name",), optional_paths=("notes", "metrics.latency_ms"), max_tokens=base.token_count + 12
        )
        ctx = project(spec)
        assert ctx.dropped_paths == ("notes", "metrics.latency_ms")
        assert ctx.data == {"client": {"name": "Ali"}}

    def test_required_over_budget_raises_value_error(self):
        spec = ContextSpec("r", ("notes", "client"), max_tokens=5)
        with pytest.raises(ValueError, match="max_tokens"):
            project(spec)

    def test_exact_budget_is_accepted(self):
        need = project(ContextSpec("r", ("client",))).token_count
        assert project(ContextSpec("r", ("client",), max_tokens=need)).token_count == need
        with pytest.raises(ValueError):
            project(ContextSpec("r", ("client",), max_tokens=need - 1))

    def test_token_count_matches_prompt_block(self):
        ctx = project(ContextSpec("r", ("client",), optional_paths=("metrics",), max_tokens=500))
        enc = pytest.importorskip("tiktoken").get_encoding("cl100k_base")
        assert ctx.token_counter_mode == "tiktoken"
        assert ctx.token_count == len(enc.encode_ordinary(ctx.to_prompt_block()))

    def test_special_token_text_in_data_is_safe(self):
        state = {"msg": "<|endoftext|> hello <|fim_prefix|>"}
        ctx = project(ContextSpec("r", ("msg",), max_tokens=200), state=state)
        assert ctx.data == state and ctx.token_count > 0

    def test_deterministic(self):
        spec = ContextSpec("r", max_tokens=80, **self.SPEC_KW)
        a, b = project(spec), project(spec)
        assert a == b
        assert a.to_prompt_block() == b.to_prompt_block()

    def test_budget_counts_last_delta_between_required_and_optional(self):
        base = project(ContextSpec("r", ("client.name",)))
        delta = {"set": {"a": 1}}
        with_delta = project(ContextSpec("r", ("client.name",), include_last_delta=True), last_delta=delta)
        budget = with_delta.token_count  # fits required + delta, nothing else
        ctx = project(
            ContextSpec("r", ("client.name",), optional_paths=("metrics",), include_last_delta=True, max_tokens=budget),
            last_delta=delta,
        )
        assert ctx.last_delta == delta
        assert ctx.dropped_paths == ("metrics",)
        assert base.token_count < budget

    @pytest.mark.parametrize("seed", range(5))
    def test_fuzz_budget_invariant(self, seed):
        rng = random.Random(seed)
        state = {f"k{i}": {"v": "w " * rng.randint(1, 30), "n": rng.random()} for i in range(40)}
        paths = [f"k{i}" for i in rng.sample(range(40), 10)]
        base = project(ContextSpec("r", (paths[0],)), state=state).token_count
        for budget in (base, base + 5, base + 50, base + 400):
            ctx = project(
                ContextSpec("r", (paths[0],), optional_paths=tuple(paths[1:]), max_tokens=budget), state=state
            )
            assert ctx.token_count <= budget


class TestTokenCounterFallback:
    def test_heuristic_when_tiktoken_absent(self, no_tiktoken):
        ctx = project(ContextSpec("r", ("client",)))
        assert ctx.token_counter_mode == "heuristic"
        assert ctx.token_count == proj.estimate_tokens(ctx.to_prompt_block())

    def test_heuristic_budget_enforced(self, no_tiktoken):
        need = project(ContextSpec("r", ("client.name",))).token_count
        spec = ContextSpec("r", ("client.name",), optional_paths=("notes", "metrics"), max_tokens=need + 8)
        ctx = project(spec)
        assert ctx.token_counter_mode == "heuristic"
        assert ctx.token_count <= need + 8
        assert "notes" in ctx.dropped_paths

    def test_unknown_encoding_falls_back(self):
        ctx = project(ContextSpec("r", ("client",), tokenizer_encoding="no_such_encoding_xyz"))
        assert ctx.token_counter_mode == "heuristic"

    def test_estimator_is_deterministic_and_monotone(self):
        assert proj.estimate_tokens("") == 0
        assert proj.estimate_tokens("abc") == 3
        assert proj.estimate_tokens("a" * 30) == 30
        assert proj.estimate_tokens("é" * 5) == 10
        assert proj.estimate_tokens("x" * 31) >= proj.estimate_tokens("x" * 30)

    def test_estimator_is_conservative_against_tiktoken(self):
        tiktoken = pytest.importorskip("tiktoken")
        enc = tiktoken.get_encoding("cl100k_base")
        rng = random.Random(7)
        alphabet = 'abcXYZ 0123456789{}[]":,._-éü中日😀\\\n'
        for _ in range(300):
            text = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 400)))
            assert proj.estimate_tokens(text) >= len(enc.encode_ordinary(text))
        payload = json.dumps({f"key_{i}": {"v": i * 7919 % 1000, "s": "lorem ipsum"} for i in range(200)})
        assert proj.estimate_tokens(payload) >= len(enc.encode_ordinary(payload))

    def test_no_hard_dependency(self):
        import pathlib
        import re

        text = (pathlib.Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
        assert re.search(r"^dependencies = \[\]$", text, re.MULTILINE)


class TestRendering:
    def test_prompt_block_format(self):
        ctx = project(ContextSpec("billing", ("client.name", "metrics.score")), seq=12)
        block = ctx.to_prompt_block()
        lines = block.split("\n")
        assert lines[0] == "[context role=billing seq=12]"
        assert lines[-1] == "[/context]"
        assert json.loads("\n".join(lines[1:-1])) == {"data": ctx.data}

    def test_to_json_indent(self):
        ctx = project(ContextSpec("r", ("client.name",)))
        assert "\n" not in ctx.to_json()
        assert "\n" in ctx.to_json(indent=2)
        assert json.loads(ctx.to_json(indent=2)) == json.loads(ctx.to_json())

    def test_non_ascii_not_escaped(self):
        ctx = project(ContextSpec("r", ("v",)), state={"v": "héllo 中"})
        assert "héllo 中" in ctx.to_json()


class TestProjector:
    def test_register_and_project_by_role(self):
        p = ContextProjector()
        spec = ContextSpec("billing", ("client.name",))
        p.register(spec)
        assert p.roles == ("billing",)
        assert p.get("billing") is spec
        assert p.project(STATE, "billing").data == {"client": {"name": "Ali"}}

    def test_duplicate_register(self):
        p = ContextProjector()
        p.register(ContextSpec("a", ("x",)))
        with pytest.raises(ValueError):
            p.register(ContextSpec("a", ("y",)))
        p.register(ContextSpec("a", ("y",)), replace=True)
        assert p.get("a").required_paths == ("y",)

    def test_unknown_role(self):
        with pytest.raises(KeyError):
            ContextProjector().project(STATE, "ghost")

    def test_type_errors(self):
        with pytest.raises(TypeError):
            ContextProjector().register("nope")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ContextProjector().project(STATE, 3)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            ContextProjector().project([1], ContextSpec("r", ("a",)))  # type: ignore[arg-type]

    def test_performance_is_proportional_to_selection_not_state(self):
        state = {f"key_{i}": {"v": i} for i in range(5000)}
        calls = {"n": 0}

        class Counting(dict):
            def __getitem__(self, k):
                calls["n"] += 1
                return super().__getitem__(k)

            def __iter__(self):
                raise AssertionError("whole-state iteration")

            def items(self):
                raise AssertionError("whole-state iteration")

            def keys(self):
                raise AssertionError("whole-state iteration")

            def values(self):
                raise AssertionError("whole-state iteration")

        guarded = Counting(state)
        ctx = project(ContextSpec("r", ("key_3.v", "key_4999.v")), state=guarded)
        assert ctx.data == {"key_3": {"v": 3}, "key_4999": {"v": 4999}}


class TestStateStoreIntegration:
    def make(self):
        s = StateStore("sess")
        s.apply_delta({"a": 1, "client": {"name": "Ali"}}, 1, is_i_frame=True)
        return s

    def test_project_context_basic(self):
        s = self.make()
        ctx = s.project_context(ContextSpec("r", ("client.name",)))
        assert ctx.seq == 1 and ctx.data == {"client": {"name": "Ali"}}

    def test_last_delta_tracking_readable(self):
        s = self.make()
        assert s.last_delta == {"snapshot": True}
        s.apply_delta([{"b": 2, "c": {"x": [1]}}, ["a"], {"client": [{"name": "Bob"}, ["old"]]}], 2)
        assert s.last_delta == {
            "set": {"b": 2, "c": {"x": [1]}, "client.name": "Bob"},
            "delete": ["a", "client.old"],
        }
        ctx = s.project_context(ContextSpec("r", ("client.name",), include_last_delta=True))
        assert ctx.seq == 2
        assert ctx.last_delta == s.last_delta

    def test_last_delta_is_a_copy(self):
        s = self.make()
        s.apply_delta([{"b": {"x": 1}}], 2)
        s.last_delta["set"]["b"]["x"] = 99
        assert s.get_state()["b"] == {"x": 1}
        assert s.last_delta["set"]["b"] == {"x": 1}

    def test_last_delta_does_not_alias_patch(self):
        s = self.make()
        patch = [{"b": {"x": 1}}]
        s.apply_delta(patch, 2)
        patch[0]["b"]["x"] = 5
        assert s.last_delta == {"set": {"b": {"x": 1}}}

    def test_empty_patch(self):
        s = self.make()
        s.apply_delta([], 2)
        assert s.last_delta == {}

    def test_failed_apply_keeps_previous_last_delta(self):
        s = self.make()
        s.apply_delta([{"b": 1}], 2)
        with pytest.raises(ValueError):
            s.apply_delta([{"c": 1}], 9)
        assert s.last_delta == {"set": {"b": 1}}

    def test_reset_clears(self):
        s = self.make()
        s.reset()
        assert s.last_delta is None
        assert s.project_context(ContextSpec("r", ("a",))).missing_required == ("a",)

    def test_uninitialized_store(self):
        ctx = StateStore("s").project_context(ContextSpec("r", ("a",)))
        assert ctx.seq == 0 and ctx.data == {}

    def test_project_context_requires_spec(self):
        with pytest.raises(TypeError):
            self.make().project_context("r")  # type: ignore[arg-type]

    def test_isolation_from_store(self):
        s = self.make()
        ctx = s.project_context(ContextSpec("r", ("client",)))
        ctx.data["client"]["name"] = "X"
        assert s.get_state()["client"]["name"] == "Ali"


def _contract(n):
    c = PipelineContract("proj")
    for h in range(1, n + 1):
        c.add_hop(h, f"Agent-{h}")
    return c


class _Neutral:
    def evaluate(self, *a):
        from cjson_context import EvalResult

        return EvalResult(
            {"pass": True, "checks": []},
            {"pass": True, "coverage": 1.0, "missing_steps": [], "matches": []},
            {"status": "PASS", "confidence": 0.9},
            {"passed": True, "failures": [], "coverage": 1.0},
            ["STABLE"],
        )


class TestPipelineIntegration:
    def test_sender_pipeline(self):
        p = CJSONPipeline("s", _contract(3), evaluator=_Neutral())
        p.process_hop(PipelineHop(1, "A", {"client": {"name": "Ali"}, "x": 1}, [], 0.9))
        p.process_hop(PipelineHop(2, "B", {"metrics": {"score": 0.5}}, [], 0.9, delete_paths=[["x"]]))
        ctx = p.project_context(ContextSpec("r", ("client.name", "metrics.score"), include_last_delta=True))
        assert ctx.seq == 2
        assert ctx.data == {"client": {"name": "Ali"}, "metrics": {"score": 0.5}}
        assert ctx.last_delta == {"set": {"metrics": {"score": 0.5}}, "delete": ["x"]}

    def test_receiver_side_via_store_matches_sender(self):
        from cjson_context import CompactFrameDecoder  # noqa: F401  (public API still importable)

        p = CJSONPipeline("s", _contract(4), evaluator=_Neutral())
        rx = StateStore("s")
        for h in range(1, 5):
            r = p.process_hop(PipelineHop(h, "A", {f"k{h}": {"v": h}}, [], 0.9))
            rx.apply_frame(r.frame.data)
        spec = ContextSpec("r", ("k1.v", "k4.v"), include_last_delta=True)
        assert rx.project_context(spec) == p.project_context(spec)

    def test_shared_pipeline_project_context(self):
        sp = SharedCJSONPipeline("s", _contract(3), evaluator=_Neutral())
        sp.submit(PipelineHop(1, "A", {"a": {"v": 1}}, [], 0.9))
        ctx = sp.project_context(ContextSpec("r", ("a.v",)))
        assert ctx.data == {"a": {"v": 1}} and ctx.seq == 1
        sp.close()
        assert sp.project_context(ContextSpec("r", ("a.v",))).seq == 1  # snapshots stay readable

    def test_shared_pipeline_concurrent_projection_is_consistent(self):
        n_writers, per = 4, 40
        sp = SharedCJSONPipeline("s", _contract(n_writers * per + 2), evaluator=_Neutral(), max_in_flight=64)
        sp.submit(PipelineHop(1, "A", {"counter": {"n": 0, "mirror": 0}}, [], 0.9))
        stop = threading.Event()
        errors: list[str] = []
        spec = ContextSpec("r", ("counter.n", "counter.mirror"), include_last_delta=True, max_tokens=400)

        def reader():
            while not stop.is_set():
                ctx = sp.project_context(spec)
                c = ctx.data["counter"]
                if c["n"] != c["mirror"]:
                    errors.append(f"torn read at seq {ctx.seq}: {c}")
                if ctx.token_count > 400:
                    errors.append("budget exceeded")
                time.sleep(0.001)

        readers = [threading.Thread(target=reader) for _ in range(4)]
        for t in readers:
            t.start()

        def writer(w):
            for i in range(per):
                v = w * 1000 + i
                sp.submit(PipelineHop(2 + w * per + i, "W", {"counter": {"n": v, "mirror": v}}, [], 0.9))

        try:
            with ThreadPoolExecutor(n_writers) as ex:
                list(ex.map(writer, range(n_writers)))
        finally:
            stop.set()
            for t in readers:
                t.join()
        assert not errors, errors[:3]
        assert sp.project_context(spec).seq == sp.sequence

    def test_concurrent_store_projection_threads(self):
        s = StateStore("s")
        s.apply_delta({f"k{i}": {"v": i} for i in range(100)}, 1, is_i_frame=True)
        spec = ContextSpec("r", ("k1.v", "k50.v"))
        with ThreadPoolExecutor(8) as ex:
            res = list(ex.map(lambda _: s.project_context(spec), range(200)))
        assert all(r == res[0] for r in res)


class TestPublicApi:
    def test_exports_and_version(self):
        for name in ("ContextSpec", "ProjectedContext", "ContextProjector"):
            assert name in cjson_context.__all__
        assert cjson_context.__version__ == "0.1.0"


def test_example_runs_and_respects_budgets():
    import pathlib
    import runpy

    example = pathlib.Path(__file__).resolve().parents[1] / "examples" / "context_projection.py"
    if not example.exists():
        pytest.skip("examples are not shipped in this layout")
    runpy.run_path(str(example), run_name="__main__")
