"""Benchmark of the public API pipeline.project_context(spec) (CJSON 5.4).

Compares, on 6 agent architectures (A linear, B supervisor, C parallel fan-out/
fan-in, D generator<->critic, E router/DAG, F hierarchical) and 100 / 500 hops,
what an LLM reads per hop through the real API versus the naive references:

  full_state_json       complete cumulative state + accumulated reasoning, every hop
  full_state_data_only  complete cumulative state only (lower bound of the naive method)
  project_context       ContextSpec(required = the keys the next agent declared it needs,
                        include_last_delta=True, no budget) -> ProjectedContext.to_prompt_block()

Per hop: the projection is checked key-for-key against an independent ground truth
(100% of the required context, 0 missing), tokens are exact (tiktoken cl100k_base) and
the latency of project_context() is timed alone. A second part times project_context on
states of 100 .. 20 000 keys with a fixed selection (O(|selection|) check), with the
exact tiktoken counter and with the heuristic fallback.

Usage: python benchmarks/benchmark_projection.py [--out FILE] [--max-hops 500]
Requires: pip install tiktoken
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tiktoken

import cjson_context
from cjson_context import CJSONPipeline, ContextSpec, PipelineContract, PipelineHop, SharedCJSONPipeline
from cjson_context import projection as proj
from cjson_context.evaluator import EvalResult

ENC = tiktoken.get_encoding("cl100k_base")
Hop = dict[str, Any]

# ----------------------------------------------------------------- workload generators
WORDS = [
    "analysis",
    "customer",
    "invoice",
    "latency",
    "throughput",
    "anomaly",
    "baseline",
    "pipeline",
    "cluster",
    "schema",
    "ledger",
    "token",
    "policy",
    "vendor",
    "shipment",
    "forecast",
    "quality",
    "review",
    "draft",
    "summary",
    "metric",
    "threshold",
    "region",
    "segment",
    "account",
    "refund",
    "contract",
    "audit",
    "cache",
    "queue",
    "index",
    "report",
    "signal",
    "feature",
    "model",
    "dataset",
    "sample",
    "outlier",
    "trend",
    "budget",
    "risk",
    "compliance",
    "partner",
    "service",
    "endpoint",
    "release",
    "rollback",
    "deploy",
    "monitor",
    "alert",
    "incident",
    "ticket",
    "priority",
    "backlog",
    "sprint",
    "module",
    "parser",
    "encoder",
    "decoder",
    "gateway",
    "router",
    "worker",
    "planner",
    "critic",
    "generator",
    "retrieval",
    "embedding",
    "ranking",
    "filter",
    "merge",
    "split",
    "validate",
    "normalize",
    "enrich",
    "aggregate",
    "compare",
    "estimate",
    "confirm",
    "reject",
    "approve",
    "escalate",
    "resolve",
    "archive",
    "notify",
    "schedule",
    "allocate",
    "balance",
    "reconcile",
    "trace",
]


def rng(tag: str, i: int) -> random.Random:
    return random.Random(f"cjson-arch-bench:{tag}:{i}")  # str seeds are deterministic across runs


def sent(r: random.Random, n: int) -> str:
    return " ".join(r.choice(WORDS) for _ in range(n)).capitalize() + "."


def dumps(v: Any) -> str:
    return json.dumps(v, separators=(",", ":"), ensure_ascii=False)


def merge(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict) and v:
            merge(dst[k], v)
        else:
            dst[k] = copy.deepcopy(v)


def delete_paths(state: dict[str, Any], paths: list[list[str]]) -> None:
    for path in paths:
        parent: Any = state
        for key in path[:-1]:
            parent = parent.get(key) if isinstance(parent, dict) else None
        if isinstance(parent, dict):
            parent.pop(path[-1], None)


def strict_equal(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(strict_equal(x, y) for x, y in zip(a, b))
    return bool(a == b)


_MISSING = object()


def get_path(state: Any, path: list[str]) -> Any:
    cur = state
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return _MISSING
        cur = cur[k]
    return cur


def project(state: dict[str, Any], paths: list[list[str]]) -> tuple[dict[str, Any], int]:
    """Role projection: only ``paths`` (deep-copied) keeping their nesting. Returns (ctx, n_missing)."""
    out: dict[str, Any] = {}
    missing = 0
    for path in paths:
        val = get_path(state, path)
        if val is _MISSING:
            missing += 1
            continue
        cur = out
        for k in path[:-1]:
            cur = cur.setdefault(k, {})
        cur[path[-1]] = copy.deepcopy(val)
    return out, missing


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(len(s) * q))]


def tokens_of(texts: list[str]) -> list[int]:
    return [len(t) for t in ENC.encode_ordinary_batch(texts, num_threads=8)]


class Neutral:
    """Pass-through evaluator: isolates transport cost from evaluation cost."""

    def evaluate(self, *a: Any, **k: Any) -> Any:
        return EvalResult({"pass": True}, {"pass": True}, {"status": "PASS"}, {"passed": True}, ["STABLE"])


def mk_hop(
    i: int,
    agent: str,
    data: dict[str, Any],
    r: random.Random,
    needs: list[list[str]],
    delete: list[list[str]] | None = None,
) -> Hop:
    return {
        "hop": i,
        "agent": agent,
        "data": data,
        "delete": delete or [],
        "steps": [f"{agent} step {i}: {sent(r, 8)}"],
        "confidence": round(0.6 + 0.39 * r.random(), 2),
        "sources": [f"src:{r.choice(['db', 'search', 'cache', 'api'])}-{i % 7}"],
        "needs": needs,
    }


def make_contract(n: int) -> PipelineContract:
    c = PipelineContract(name="arch-bench")
    for i in range(1, n + 1):
        c.add_hop(i, f"agent{i}")
    return c


# ----------------------------------------------------------------------------- architectures
def gen_linear(n: int) -> list[Hop]:
    hops: list[Hop] = []
    for i in range(1, n + 1):
        r, name = rng("A", i), f"A{i}"
        data: dict[str, Any] = {
            "stages": {
                name: {
                    "summary": sent(r, 24),
                    "metrics": {
                        "score": round(r.random(), 3),
                        "latency_ms": r.randint(20, 900),
                        "n_items": r.randint(1, 200),
                    },
                    "artifacts": [f"art-{i}-{k}" for k in range(3)],
                }
            },
            "status": {"stage": i, "agent": name, "state": "running"},
        }
        needs: list[list[str]] = []
        if i == 1:
            data["task"] = {"id": "task-001", "goal": sent(r, 30), "constraints": {"max_cost_usd": 5.0, "lang": "fr"}}
        else:
            needs = [["task"], ["stages", f"A{i - 1}"], ["status"]]
        hops.append(mk_hop(i, name, data, r, needs))
    return hops


WORKERS_B = ["research", "coder", "analyst", "writer"]


def gen_supervisor(n: int) -> list[Hop]:
    hops: list[Hop] = []
    for i in range(1, n + 1):
        r = rng("B", i)
        p, rd = (i - 1) % 6, (i - 1) // 6 + 1
        if p == 0:
            data = {
                "round": rd,
                "dispatch": {
                    "round": rd,
                    "tasks": {w: {"instruction": sent(r, 18), "priority": r.randint(1, 5)} for w in WORKERS_B},
                },
            }
            needs = [["aggregate"], ["rounds_log"]] if rd > 1 else []
            hops.append(mk_hop(i, "supervisor", data, r, needs))
        elif p <= 4:
            w = WORKERS_B[p - 1]
            data = {
                "workers": {
                    w: {
                        "round": rd,
                        "status": "done",
                        "result": {
                            "text": sent(r, 30),
                            "confidence": round(r.random(), 3),
                            "tokens_used": r.randint(200, 4000),
                        },
                    }
                }
            }
            hops.append(mk_hop(i, w, data, r, [["dispatch", "tasks", w], ["round"]]))
        else:
            data = {
                "aggregate": {
                    "round": rd,
                    "summary": sent(r, 35),
                    "workers_done": 4,
                    "consensus": round(r.random(), 3),
                },
                "rounds_log": {f"r{rd}": sent(r, 8)},
            }
            hops.append(mk_hop(i, "supervisor", data, r, [["workers"], ["dispatch", "round"]]))
    return hops


def gen_reflection(n: int) -> list[Hop]:
    hops: list[Hop] = []
    for i in range(1, n + 1):
        r = rng("D", i)
        t, k, is_gen = (i - 1) // 12 + 1, ((i - 1) % 12) // 2 + 1, (i - 1) % 2 == 0
        if is_gen:
            if k == 1:
                data: dict[str, Any] = {
                    "task": {"id": f"t{t}", "brief": sent(r, 25)},
                    "draft": {
                        "revision": 1,
                        "score": round(0.30 + 0.05 * r.random(), 3),
                        "sections": {f"s{j}": sent(r, 40) for j in range(1, 5)},
                    },
                }
                dele = [["critique"]] if t > 1 else []
                needs: list[list[str]] = []
            else:
                touched = [f"s{(k + j) % 4 + 1}" for j in range(r.randint(1, 2))]
                data = {
                    "draft": {
                        "revision": k,
                        "score": round(min(0.99, 0.30 + 0.12 * k + 0.03 * r.random()), 3),
                        "sections": {s: sent(r, 40) for s in dict.fromkeys(touched)},
                    }
                }
                dele, needs = [], [["task"], ["draft"], ["critique"]]
            hops.append(mk_hop(i, "generator", data, r, needs, dele))
        else:
            dele = []
            if k == 1:
                crit: dict[str, Any] = {
                    "revision": k,
                    "verdict": "revise",
                    "remarks": sent(r, 40),
                    "issues": {
                        f"e{j}": {"section": f"s{j}", "severity": r.randint(1, 3), "note": sent(r, 10)}
                        for j in range(1, 5)
                    },
                }
            elif k <= 5:
                crit = {"revision": k, "verdict": "revise", "remarks": sent(r, 40)}
                dele = [["critique", "issues", f"e{k - 1}"]]
            else:
                crit = {"revision": k, "verdict": "approve", "remarks": sent(r, 20)}
            data = {"critique": crit}
            if k == 6:
                data["history"] = {f"t{t}": {"revisions": 6, "final_note": sent(r, 8)}}
            hops.append(mk_hop(i, "critic", data, r, [["task"], ["draft"]], dele))
    return hops


PATTERNS_E = [
    ["branch_a"],
    ["branch_a", "branch_b"],
    ["branch_b", "branch_c"],
    ["branch_a", "branch_b", "branch_c"],
    ["branch_c"],
    ["branch_a", "branch_c"],
]


def gen_router(n: int) -> list[Hop]:
    hops: list[Hop] = []
    q, prev_active, i = 0, [], 0
    while len(hops) < n:
        q += 1
        active = PATTERNS_E[(q - 1) % len(PATTERNS_E)]
        i += 1
        r = rng("E", i)
        dele = [["branches", b] for b in prev_active if b not in active]
        if q > 1:
            dele.append(["merged"])
        data = {
            "request": {"id": q, "text": sent(r, 20)},
            "route": {"request_id": q, "active": list(active), "reason": sent(r, 10)},
        }
        hops.append(mk_hop(i, "router", data, r, [["stats"]] if q > 1 else [], dele))
        for b in active:
            i += 1
            r = rng("E", i)
            data = {
                "branches": {
                    b: {
                        "request_id": q,
                        "status": "done",
                        "result": {"text": sent(r, 28), "score": round(r.random(), 3)},
                    }
                }
            }
            hops.append(mk_hop(i, b, data, r, [["request"], ["route"]]))
        i += 1
        r = rng("E", i)
        data = {
            "merged": {"request_id": q, "answer": sent(r, 40), "n_branches": len(active)},
            "stats": {"requests_done": q},
        }
        hops.append(mk_hop(i, "merge", data, r, [["branches"], ["route", "active"]]))
        prev_active = list(active)
    return hops[:n]


LEADS_F = ["L1", "L2", "L3"]
WORK_F = ["w1", "w2", "w3"]


def gen_hier(n: int) -> list[Hop]:
    hops: list[Hop] = []
    c, i = 0, 0

    def nxt() -> tuple[int, random.Random]:
        nonlocal i
        i += 1
        return i, rng("F", i)

    while len(hops) < n:
        c += 1
        i1, r = nxt()
        hops.append(
            mk_hop(
                i1,
                "director",
                {"org": {"director": {"cycle": c, "plan": sent(r, 25), "status": "planning"}}},
                r,
                [["cycles_log"]] if c > 1 else [],
            )
        )
        for L in LEADS_F:
            i1, r = nxt()
            hops.append(
                mk_hop(
                    i1,
                    f"lead-{L}",
                    {"org": {L: {"lead": {"cycle": c, "plan": sent(r, 18), "status": "dispatching"}}}},
                    r,
                    [["org", "director", "plan"]],
                )
            )
            for w in WORK_F:
                i1, r = nxt()
                data = {
                    "org": {
                        L: {
                            w: {
                                "cycle": c,
                                "task": sent(r, 12),
                                "status": "done",
                                "result": {
                                    "text": sent(r, 22),
                                    "metrics": {"score": round(r.random(), 3), "items": r.randint(1, 80)},
                                },
                            }
                        }
                    }
                }
                hops.append(mk_hop(i1, f"worker-{L}-{w}", data, r, [["org", L, "lead", "plan"]]))
            i1, r = nxt()
            hops.append(
                mk_hop(
                    i1,
                    f"lead-{L}",
                    {"org": {L: {"lead": {"status": "reported", "report": sent(r, 20), "workers_done": 3}}}},
                    r,
                    [["org", L, w] for w in WORK_F],
                )
            )
        i1, r = nxt()
        data = {"org": {"director": {"status": "done", "summary": sent(r, 30)}}, "cycles_log": {f"c{c}": sent(r, 8)}}
        hops.append(mk_hop(i1, "director", data, r, [["org", L, "lead", "report"] for L in LEADS_F]))
    return hops[:n]


def gen_parallel(n: int, threads: int) -> list[Hop]:
    """hop 1 = dispatcher (fan-out), hops 2..n-1 = concurrent workers, hop n = aggregator (fan-in)."""
    hops: list[Hop] = []
    r = rng("C", 1)
    nw = min(threads, n - 2)
    data = {
        "task": {"id": "job-1", "goal": sent(r, 25)},
        "workers": {f"w{k}": {"latest": 0, "assignment": sent(r, 12)} for k in range(nw)},
        "progress": {"last_task": 0, "last_worker": -1},
    }
    hops.append(mk_hop(1, "dispatcher", data, r, []))
    for tid in range(2, n):
        r = rng("C", tid)
        k = (tid - 2) % threads
        data = {
            "results": {
                f"t{tid}": {"worker": k, "text": sent(r, 22), "score": round(r.random(), 3), "n": r.randint(1, 500)}
            },
            "workers": {f"w{k}": {"latest": tid}},
            "progress": {"last_task": tid, "last_worker": k},
        }
        hops.append(mk_hop(tid, f"worker-{k}", data, r, [["task"], ["workers", f"w{k}", "assignment"]]))
    r = rng("C", n)
    hops.append(mk_hop(n, "aggregator", {"aggregate": {"count": n - 2, "summary": sent(r, 30)}}, r, [["results"]]))
    return hops


GENS = {
    "A": ("linear", gen_linear),
    "B": ("supervisor", gen_supervisor),
    "D": ("reflection", gen_reflection),
    "E": ("router_dag", gen_router),
    "F": ("hierarchical", gen_hier),
}
ARCH_NAMES = {
    "A": "Linéaire",
    "B": "Superviseur hub-and-spoke",
    "C": "Fan-out/Fan-in parallèle (threads)",
    "D": "Boucle Générateur↔Critique",
    "E": "Routeur / DAG conditionnel",
    "F": "Hiérarchique Directeur→Leads→Workers",
}


# ----------------------------------------------------------------------------- reference (independent ground truth)
class Prepared:
    """Ground truth computed by this script's own merge/delete (independent of cjson)."""

    def __init__(self, hops: list[Hop], snap_at: set[int]) -> None:
        self.hops = hops
        self.snapshots: dict[int, dict[str, Any]] = {}
        self.expected_ctx: list[dict[str, Any]] = []
        self.expected_payload: list[str] = []
        st: dict[str, Any] = {}
        for idx, h in enumerate(hops):
            ctx, miss = project(st, h["needs"])
            assert miss == 0, f"declared need absent at hop {h['hop']} ({h['agent']}): {h['needs']}"
            self.expected_ctx.append(ctx)
            merge(st, h["data"])
            delete_paths(st, h["delete"])
            if (idx + 1) in snap_at:
                self.snapshots[idx + 1] = copy.deepcopy(st)
        self.final = st
        self.final_bytes = len(dumps(st).encode())


def projection_payload(h_idx: int, hops: list[Hop], ctx: dict[str, Any]) -> str:
    doc: dict[str, Any] = {"seq": hops[h_idx]["hop"], "agent": hops[h_idx]["agent"], "ctx": ctx}
    if h_idx > 0:
        doc["delta"] = {"data": hops[h_idx - 1]["data"], "delete": hops[h_idx - 1]["delete"]}
    return dumps(doc)


def mk_pipeline_hop(h: Hop, **kw: Any) -> PipelineHop:
    return PipelineHop(
        h["hop"], h["agent"], h["data"], h["steps"], h["confidence"], h["sources"], delete_paths=h["delete"], **kw
    )


# ----------------------------------------------------------------------------- measurements
def tokens(text: str) -> int:
    return len(ENC.encode_ordinary(text))


def pctl(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(len(s) * q))]


def needs_to_paths(needs: list[list[str]]) -> tuple[str, ...]:
    return tuple(".".join(p) for p in needs)


def run_arch(arch: str, n: int) -> dict[str, Any]:
    name, gen = ARCHS[arch]
    hops = gen(n) if arch != "C" else gen_parallel(n, 8)
    prep = Prepared(copy.deepcopy(hops), set())
    contract = make_contract(n)
    if arch == "C":
        pipe: Any = SharedCJSONPipeline("proj-bench", contract, evaluator=Neutral())
        submit = pipe.submit
    else:
        pipe = CJSONPipeline("proj-bench", contract, evaluator=Neutral())
        submit = pipe.process_hop
    steps: list[str] = []
    sources: set[str] = set()
    lat: list[float] = []
    rows: list[tuple[int, int, int, int]] = []  # hop, full_json_tok, full_data_tok, proj_tok
    mismatches = missing = checked = 0
    fresh = copy.deepcopy(hops)
    for idx, h in enumerate(fresh):
        spec = ContextSpec(h["agent"], needs_to_paths(h["needs"]), include_last_delta=True)
        t0 = time.perf_counter()
        ctx = pipe.project_context(spec)
        lat.append((time.perf_counter() - t0) * 1000)
        checked += 1
        missing += len(ctx.missing_required)
        if not strict_equal(ctx.data, prep.expected_ctx[idx]):
            mismatches += 1
        state = pipe.get_state()
        full_data = dumps(state)
        full_json = dumps(
            {"sequence": h["hop"], "state": state, "reasoning": {"steps": steps, "sources": sorted(sources)}}
        )
        rows.append((h["hop"], tokens(full_json), tokens(full_data), ctx.token_count))
        submit(mk_pipeline_hop(h))
        for s in h["steps"]:
            if s not in steps:
                steps.append(s)
        sources.update(h["sources"])
    out: dict[str, Any] = {
        "architecture": name,
        "hops_checked": checked,
        "mismatches_vs_ground_truth": mismatches,
        "missing_required": missing,
        "project_context_ms_p50": round(statistics.median(lat), 4),
        "project_context_ms_p95": round(pctl(lat, 0.95), 4),
        "project_context_ms_max": round(max(lat), 4),
        "counter_mode": ctx.token_counter_mode,
        "totals": {},
    }
    for upto in (100, 500):
        if upto > n:
            continue
        sel = rows[:upto]
        fj, fd, pj = (sum(r[i] for r in sel) for i in (1, 2, 3))
        out["totals"][str(upto)] = {
            "full_state_json_tokens": fj,
            "full_state_data_only_tokens": fd,
            "project_context_tokens": pj,
            "ratio_vs_full_state_json": round(fj / pj, 2),
            "ratio_vs_full_state_data_only": round(fd / pj, 2),
        }
    return out


def scaling(keys_list: list[int], repeats: int) -> list[dict[str, Any]]:
    from cjson_context import StateStore

    rows = []
    for n_keys in keys_list:
        r = random.Random(n_keys)
        state = {
            f"k{i}": {"name": f"item-{i}", "score": r.random(), "tags": ["a", "b"], "note": "lorem ipsum " * 3}
            for i in range(n_keys)
        }
        store = StateStore("scale")
        store.apply_delta(state, 1, is_i_frame=True)
        store.apply_delta([{"k1": {"name": "item-1", "score": 0.5, "tags": ["a"], "note": "changed"}}], 2)
        spec_kw: dict[str, Any] = {
            "required_paths": ("k1.name", "k1.score", f"k{n_keys // 2}", f"k{n_keys - 1}.note"),
            "optional_paths": ("k2", "k3.tags", "k4"),
            "include_last_delta": True,
        }
        res: dict[str, Any] = {"state_keys": n_keys, "state_json_bytes": len(dumps(state).encode())}
        for mode in ("tiktoken", "heuristic"):
            proj._reset_token_counter_cache()
            spec = (
                ContextSpec("scale", max_tokens=2000, **spec_kw)
                if mode == "tiktoken"
                else ContextSpec("scale", max_tokens=2000, tokenizer_encoding="__missing_encoding__", **spec_kw)
            )
            ctx = store.project_context(spec)
            assert ctx.token_counter_mode == mode, ctx.token_counter_mode
            lat = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                store.project_context(spec)
                lat.append((time.perf_counter() - t0) * 1000)
            res[mode] = {
                "ms_p50": round(statistics.median(lat), 4),
                "ms_p95": round(pctl(lat, 0.95), 4),
                "tokens": ctx.token_count,
                "truncated": ctx.truncated,
                "dropped": list(ctx.dropped_paths),
            }
        rows.append(res)
    proj._reset_token_counter_cache()
    return rows


ARCHS = {
    "A": ("linear", gen_linear),
    "B": ("supervisor", gen_supervisor),
    "C": ("parallel (8 workers)", gen_parallel),
    "D": ("generator<->critic", gen_reflection),
    "E": ("router/DAG", gen_router),
    "F": ("hierarchical", gen_hier),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).with_name("benchmark_projection_5.4.0.json")))
    ap.add_argument("--max-hops", type=int, default=500)
    ap.add_argument("--repeats", type=int, default=2000)
    args = ap.parse_args()
    result: dict[str, Any] = {
        "cjson_version": cjson_context.__version__,
        "python": platform.python_version(),
        "tiktoken": tiktoken.__version__,
        "platform": platform.platform(),
        "architectures": {},
    }
    for arch in ARCHS:
        print(f"arch {arch} ...", flush=True)
        result["architectures"][arch] = run_arch(arch, args.max_hops)
    print("scaling ...", flush=True)
    result["scaling"] = scaling([100, 1000, 5000, 20000], args.repeats)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
