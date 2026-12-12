"""Scientific multi-reference transport benchmark for CJSON.

Every method is simulated end to end (sender encode + receiver decode and
state reconstruction) from the same per-hop contributions, on the same
machine, in the same process:

* ``cjson`` / ``cjson_hmac``  - CJSON compact frames (+ one-time handshake),
  without / with HMAC-SHA256 authentication;
* ``full_state_json``         - complete cumulative state + accumulated reasoning
  retransmitted every hop (the 5.2.x reference);
* ``hop_delta_json``          - the hop's own contribution only (data, steps,
  confidence, sources, delete paths);
* ``rfc7386_merge_patch``     - JSON Merge Patch (RFC 7386) of the message
  document {state, steps, sources, confidence} between consecutive hops;
* ``full_state_gzip`` / ``hop_delta_gzip`` - per-message gzip (level 9);
* ``full_state_zlib_stream``  - stateful deflate stream across hops
  (shared history, Z_SYNC_FLUSH per message).

Reported per regime: bytes, exact tokens (tiktoken ``cl100k_base`` and
``o200k_base``; text methods only - compressed bytes cannot enter an LLM
context), latency p50/p95 per hop (encode + decode), peak memory
(``tracemalloc``) and, for CJSON, evaluation outcomes.

Usage: python benchmarks/benchmark_transport.py [--root PATH] [--require-tokenizer]
       [--repeats N] [--out FILE]
"""

from __future__ import annotations

import argparse
import copy
import gzip
import inspect
import json
import sys
import time
import tracemalloc
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parents[1]
KEY = b"benchmark-key-0123456789abcdef!!"
Hop = dict[str, Any]


def dumps(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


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


def merge_patch_diff(old: Any, new: Any) -> Any:
    """RFC 7386 patch turning ``old`` into ``new`` (objects recurse, rest replaces)."""
    if not isinstance(old, dict) or not isinstance(new, dict):
        return copy.deepcopy(new)
    patch: dict[str, Any] = {k: None for k in old if k not in new}
    for k, v in new.items():
        if k not in old:
            patch[k] = copy.deepcopy(v)
        elif not strict_equal(old[k], v):
            patch[k] = (
                merge_patch_diff(old[k], v) if isinstance(old[k], dict) and isinstance(v, dict) else copy.deepcopy(v)
            )
    return patch


def merge_patch_apply(target: Any, patch: Any) -> Any:
    if not isinstance(patch, dict):
        return copy.deepcopy(patch)
    if not isinstance(target, dict):
        target = {}
    for k, v in patch.items():
        if v is None:
            target.pop(k, None)
        else:
            target[k] = merge_patch_apply(target.get(k), v)
    return target


# --------------------------------------------------------------------------- regimes
def regime_12hop(ctx: Any) -> tuple[Any, list[Hop]]:
    contract, hops = ctx.build_contract(), ctx.build_hops()
    out = [
        {
            "hop": h.hop,
            "data": h.data_output,
            "steps": h.reasoning_steps,
            "confidence": h.confidence,
            "sources": h.sources,
            "delete": h.delete_paths,
        }
        for h in hops
    ]
    return contract, out


def synthetic(ctx: Any, n_hops: int, n_keys: int, changed: int) -> tuple[Any, list[Hop]]:
    contract = ctx.PipelineContract("synthetic")
    for i in range(1, n_hops + 1):
        contract.add_hop(i, f"agent{i}")
    hops: list[Hop] = [
        {
            "hop": 1,
            "data": {f"k{i}": {"v": i, "label": f"item-{i}"} for i in range(n_keys)},
            "steps": ["loaded initial state"],
            "confidence": 0.9,
            "sources": ["store"],
            "delete": [],
        }
    ]
    for h in range(2, n_hops + 1):
        keys = [f"k{(h * 7919 + j) % n_keys}" for j in range(changed)]
        hops.append(
            {
                "hop": h,
                "data": {k: {"v": h * 1000 + j} for j, k in enumerate(keys)},
                "steps": [f"updated {changed} entries at hop {h}"],
                "confidence": 0.9 if h % 3 else 0.8,
                "sources": [f"feed{h % 4}"],
                "delete": [],
            }
        )
    return contract, hops


# --------------------------------------------------------------------------- methods
class Ctx:
    def __init__(self, root: Path) -> None:
        sys.path.insert(0, str(root))
        import cjson_context
        from cjson_context import CJSONPipeline, CompactFrameDecoder, Evaluator, PipelineContract, PipelineHop
        from examples.anomaly_detection import build_contract, build_hops

        self.version = cjson_context.__version__
        self.CJSONPipeline, self.CompactFrameDecoder = CJSONPipeline, CompactFrameDecoder
        self.Evaluator, self.PipelineContract, self.PipelineHop = Evaluator, PipelineContract, PipelineHop
        self.build_contract, self.build_hops = build_contract, build_hops
        params = inspect.signature(CJSONPipeline.__init__).parameters
        self.has_hmac = "hmac_key" in params
        self.has_measure = "measure_baseline" in params
        self.has_include_state = "include_state" in inspect.signature(CompactFrameDecoder.apply_json).parameters


class Neutral:
    """Pass-through evaluator: isolates transport cost from evaluation cost."""

    def __init__(self, ctx: Ctx) -> None:
        from cjson_context.evaluator import EvalResult

        self._r = EvalResult

    def evaluate(self, *a: Any, **k: Any) -> Any:
        return self._r({"pass": True}, {"pass": True}, {"status": "PASS"}, {"passed": True}, ["STABLE"])


def run_cjson(
    ctx: Ctx,
    contract: Any,
    hops: list[Hop],
    hmac_on: bool,
    evaluator: Any,
    on_frame: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    kw: dict[str, Any] = {"evaluator": evaluator, "i_frame_interval": 50}
    if hmac_on:
        kw["hmac_key"] = KEY
    p = ctx.CJSONPipeline("bench", contract, **kw)
    rx = ctx.CompactFrameDecoder("bench", hmac_key=KEY) if hmac_on else ctx.CompactFrameDecoder("bench")
    handshake = dumps(p.session_handshake())
    sizes, lat, kinds, evals = [], [], "", []
    for h in hops:
        t = time.perf_counter()
        r = p.process_hop(
            ctx.PipelineHop(
                h["hop"], "agent", h["data"], h["steps"], h["confidence"], h["sources"], delete_paths=h["delete"]
            )
        )
        wire = r.frame.to_compact_json()
        if ctx.has_include_state:
            rx.apply_json(wire, include_state=False)
        else:
            rx.apply_json(wire)
        lat.append((time.perf_counter() - t) * 1000)
        sizes.append(len(wire.encode()))
        kinds += r.frame.data.frame_type.value
        evals.append(r.eval_result)
        if on_frame:
            on_frame(wire)
    assert rx.state == p.get_state(), "CJSON reconstruction mismatch"
    return {
        "bytes": sum(sizes) + len(handshake.encode()),
        "handshake": handshake,
        "lat": lat,
        "frame_types": kinds,
        "evals": evals,
    }


def run_reference(name: str, hops: list[Hop], on_msg: Callable[[str], None] | None = None) -> dict[str, Any]:
    sender: dict[str, Any] = {}
    receiver: dict[str, Any] = {}
    steps: list[str] = []
    sources: list[str] = []
    prev_doc: dict[str, Any] = {}
    rx_doc: dict[str, Any] = {}
    comp = zlib.compressobj(9)
    decomp = zlib.decompressobj()
    total, lat = 0, []
    for h in hops:
        t = time.perf_counter()
        merge(sender, h["data"])
        delete_paths(sender, h["delete"])
        steps.extend(s for s in h["steps"] if s not in steps)
        sources.extend(s for s in h["sources"] if s not in sources)
        doc = {
            "seq": h["hop"],
            "state": sender,
            "steps": steps,
            "sources": sorted(sources),
            "confidence": h["confidence"],
        }
        if name.startswith("full_state"):
            text = dumps(doc)
        elif name.startswith("hop_delta"):
            text = dumps(
                {
                    "seq": h["hop"],
                    "data": h["data"],
                    "delete": h["delete"],
                    "steps": h["steps"],
                    "confidence": h["confidence"],
                    "sources": h["sources"],
                }
            )
        else:  # rfc7386_merge_patch
            text = dumps(merge_patch_diff(prev_doc, doc))
            prev_doc = copy.deepcopy(doc)
        raw = text.encode()
        if name.endswith("_gzip"):
            wire = gzip.compress(raw, 9, mtime=0)
            raw = gzip.decompress(wire)
        elif name.endswith("_zlib_stream"):
            wire = comp.compress(raw) + comp.flush(zlib.Z_SYNC_FLUSH)
            raw = decomp.decompress(wire)
        else:
            wire = raw
        msg = json.loads(raw)
        if name.startswith("full_state"):
            receiver = msg["state"]
        elif name.startswith("hop_delta"):
            merge(receiver, msg["data"])
            delete_paths(receiver, msg["delete"])
        else:
            rx_doc = merge_patch_apply(rx_doc, msg)
            receiver = rx_doc.get("state", {})
        lat.append((time.perf_counter() - t) * 1000)
        total += len(wire)
        if on_msg is not None and not name.endswith(("_gzip", "_zlib_stream")):
            on_msg(text)
    assert receiver == sender, f"{name} reconstruction mismatch"
    return {"bytes": total, "lat": lat}


REFERENCES = [
    "full_state_json",
    "hop_delta_json",
    "rfc7386_merge_patch",
    "full_state_gzip",
    "hop_delta_gzip",
    "full_state_zlib_stream",
]


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return round(s[min(len(s) - 1, int(len(s) * q))], 4)


def peak_memory(fn: Callable[[], Any]) -> int:
    tracemalloc.start()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak


def bench_regime(
    ctx: Ctx, name: str, contract: Any, hops: list[Hop], encs: dict[str, Any], repeats: int, real_eval: bool
) -> dict[str, Any]:
    out: dict[str, Any] = {"hops": len(hops), "methods": {}}
    methods = ["cjson"] + (["cjson_hmac"] if ctx.has_hmac else []) + REFERENCES
    for m in methods:
        texts: list[str] = []
        if m.startswith("cjson"):
            hm = m == "cjson_hmac"
            ev = ctx.Evaluator() if real_eval else Neutral(ctx)
            res = run_cjson(ctx, contract, hops, hm, ev, texts.append)
            texts.append(res["handshake"])
            lat = []
            for _ in range(repeats):
                lat += run_cjson(ctx, contract, hops, hm, Neutral(ctx))["lat"]
            peak = peak_memory(lambda hm=hm: run_cjson(ctx, contract, hops, hm, Neutral(ctx)))
            row: dict[str, Any] = {"bytes": res["bytes"], "frame_types": res["frame_types"]}
            if m == "cjson":
                evs = res["evals"]
                sig: dict[str, int] = {}
                for e in evs:
                    for s in e.co_adapt_signals:
                        sig[s] = sig.get(s, 0) + 1
                row["evaluation"] = {
                    "evaluator": "default Evaluator()" if real_eval else "pass-through (synthetic regime)",
                    "cross_check_passed": sum(bool(e.cross_check.get("passed")) for e in evs),
                    "reasoning_eval_passed": sum(bool(e.reasoning_eval_gt.get("pass")) for e in evs),
                    "all_evals_passed": sum(bool(e.all_passed) for e in evs),
                    "signals": sig,
                }
        else:
            res = run_reference(m, hops, texts.append)
            lat = []
            for _ in range(repeats):
                lat += run_reference(m, hops)["lat"]
            peak = peak_memory(lambda m=m: run_reference(m, hops))
            row = {"bytes": res["bytes"]}
        row["latency_ms_p50"], row["latency_ms_p95"] = pct(lat, 0.5), pct(lat, 0.95)
        row["peak_memory_bytes"] = peak
        if encs and not m.endswith(("_gzip", "_zlib_stream")):
            row["tokens"] = {
                e: sum(len(enc.encode(t, disallowed_special=())) for t in texts) for e, enc in encs.items()
            }
        else:
            row["tokens"] = None
        out["methods"][m] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=HERE, help="framework root to import cjson_context from")
    ap.add_argument("--require-tokenizer", action="store_true")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", type=Path, default=HERE / "benchmarks" / "benchmark_results.json")
    args = ap.parse_args()
    ctx = Ctx(args.root.resolve())
    try:
        import tiktoken

        encs = {n: tiktoken.get_encoding(n) for n in ("cl100k_base", "o200k_base")}
    except ImportError:
        if args.require_tokenizer:
            raise SystemExit("tiktoken is required: pip install 'cjson-context[tokenizer]'") from None
        encs = {}
    regimes = {
        "realistic_12hop": (*regime_12hop(ctx), True),
        "sparse_30hop_1000keys_1change": (*synthetic(ctx, 30, 1000, 1), False),
        "dense_30hop_200keys_200changes": (*synthetic(ctx, 30, 200, 200), False),
        "large_30hop_5000keys_10changes": (*synthetic(ctx, 30, 5000, 10), False),
    }
    report: dict[str, Any] = {
        "cjson_version": ctx.version,
        "python": sys.version.split()[0],
        "repeats": args.repeats,
        "tokenizers": list(encs) or "not installed",
        "regimes": {},
    }
    for name, (contract, hops, real_eval) in regimes.items():
        report["regimes"][name] = bench_regime(ctx, name, contract, hops, encs, args.repeats, real_eval)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, reg in report["regimes"].items():
        print(f"\n## {name} ({reg['hops']} hops)")
        print("| method | bytes | cl100k | o200k | p50 ms | p95 ms | peak KiB |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for m, r in reg["methods"].items():
            tk = r["tokens"] or {}
            print(
                f"| {m} | {r['bytes']:,} | {tk.get('cl100k_base', 'n/a')} | {tk.get('o200k_base', 'n/a')} | "
                f"{r['latency_ms_p50']} | {r['latency_ms_p95']} | {r['peak_memory_bytes'] // 1024:,} |"
            )
        ev = reg["methods"]["cjson"].get("evaluation")
        if ev:
            print("evaluation:", json.dumps(ev))
    print(f"\nreport written to {args.out}")


if __name__ == "__main__":
    main()
