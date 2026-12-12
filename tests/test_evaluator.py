"""Iteration 3 (5.3.0): consistent tokenisation, grounding cross-check, benchmark."""

from __future__ import annotations

import pytest

from cjson_context import CJSONPipeline, Evaluator, PipelineContract, PipelineHop
from cjson_context.similarity import LexicalSimilarity, content_tokens
from examples.anomaly_detection import build_contract, build_hops


class TestTokenisation:
    @pytest.mark.parametrize("name", ["raw_count", "rawCount", "raw-count", "RawCount", "raw count", "RAW_COUNT"])
    def test_identifier_styles_are_equivalent(self, name):
        assert content_tokens(name) == ["raw", "count"]

    def test_light_stemming_and_stopwords(self):
        assert content_tokens("loaded the raw data from S3") == ["load", "raw", "data", "s3"]
        assert content_tokens("applied anomalies") == ["apply", "anomaly"]
        assert content_tokens("HTTPServerError") == ["http", "server", "error"]

    def test_evaluator_and_engine_share_tokeniser(self):
        from cjson_context import evaluator

        assert evaluator.content_tokens is content_tokens


class TestCrossCheck:
    def test_readme_quickstart_passes(self):
        c = PipelineContract(name="demo")
        c.add_hop(1, "Agent1")
        c.get_hop(1)[0].add_field("score", expected_range=(0.0, 1.0))
        c.get_hop(1)[1].add_step("compute score")
        c.get_hop(1)[1].add_source("data_store")
        p = CJSONPipeline(session_id="s1", contract=c)
        r = p.process_hop(
            PipelineHop(1, "Agent1", {"score": 0.85}, ["computed score from data store"], 0.9, ["data_store"])
        )
        assert r.eval_result.all_passed and r.eval_result.co_adapt_signals == ["STABLE"]

    def test_12_hop_example_only_genuine_violations_remain(self):
        p = CJSONPipeline("s", build_contract(), evaluator=Evaluator(embedding_engine=LexicalSimilarity()))
        res = [p.process_hop(h) for h in build_hops()]
        assert all(r.eval_result.cross_check["passed"] for r in res)
        assert all(r.eval_result.reasoning_eval_gt["pass"] for r in res)
        non_stable = {
            r.hop: r.eval_result.co_adapt_signals for r in res if r.eval_result.co_adapt_signals != ["STABLE"]
        }
        # hop 3: train_size=672 outside the contract range [700, 800] (real data defect)
        # hop 6: contract source "macro_signals" was not used (real omission)
        assert non_stable == {3: ["ADAPT_TOOL"], 6: ["ADAPT_BOTH"]}

    def test_incoherent_reasoning_still_fails(self):
        p = CJSONPipeline("s", build_contract(), evaluator=Evaluator(embedding_engine=LexicalSimilarity()))
        hop = build_hops()[0]
        hop.reasoning_steps = ["baked a chocolate cake", "watered the garden plants"]
        r = p.process_hop(hop)
        assert not r.eval_result.cross_check["passed"]
        assert not r.eval_result.reasoning_eval_gt["pass"]
        assert "ADAPT_BOTH" in r.eval_result.co_adapt_signals

    def test_partially_grounded_hop_below_threshold_fails(self):
        ev = Evaluator(embedding_engine=LexicalSimilarity(), cross_check_threshold=0.5)
        out = ev.cross_check({"alpha_rate": 1, "beta_count": 2, "gamma": 3}, ["computed the alpha rate"])
        assert not out["passed"] and out["coverage"] == pytest.approx(1 / 3, abs=1e-3)

    def test_value_mention_grounds_a_field(self):
        ev = Evaluator(embedding_engine=LexicalSimilarity(), cross_check_threshold=1.0)
        assert ev.cross_check({"clean_count": 960}, ["kept 960 rows"])["passed"]
        assert not ev.cross_check({"clean_count": 960}, ["kept 961 rows"])["passed"]

    def test_expected_step_coverage_negative(self):
        from cjson_context import ReasoningContract

        rc = ReasoningContract("A", 1, expected_steps=["validate schema", "compute null rate"])
        out = Evaluator(embedding_engine=LexicalSimilarity()).evaluate_reasoning(["published the report"], rc)
        assert not out["pass"] and out["coverage"] == 0.0
