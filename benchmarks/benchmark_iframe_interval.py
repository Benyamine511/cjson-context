"""Total CJSON wire bytes for periodic I-frame intervals 50 / 250 / disabled (None), 6 architectures.

Measured on the workloads of benchmark_projection.py; sender + wire size only (neutral evaluator).
Usage: python benchmarks/benchmark_iframe_interval.py [--hops 500] [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_projection import ARCHS, Neutral, gen_parallel, make_contract, mk_pipeline_hop

from cjson_context import CJSONPipeline, SharedCJSONPipeline
from cjson_context.types import FrameType


def total_bytes(arch: str, n: int, interval: int | None) -> tuple[int, int]:
    gen = ARCHS[arch][1]
    hops = gen(n) if arch != "C" else gen_parallel(n, 8)
    contract = make_contract(n)
    if arch == "C":
        shared = SharedCJSONPipeline("ifi", contract, evaluator=Neutral(), i_frame_interval=interval)
        results = [shared.submit(mk_pipeline_hop(h)) for h in hops]
        handshake = shared.session_handshake()
    else:
        pipe = CJSONPipeline("ifi", contract, evaluator=Neutral(), i_frame_interval=interval)
        results = [pipe.process_hop(mk_pipeline_hop(h)) for h in hops]
        handshake = pipe.session_handshake()
    total = sum(r.cjson_bytes for r in results) + len(json.dumps(handshake, separators=(",", ":")))
    i_frames = sum(r.frame.data.frame_type == FrameType.I_FRAME for r in results)
    return total, i_frames


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hops", type=int, default=500)
    ap.add_argument("--out", default=str(Path(__file__).with_name("benchmark_iframe_interval_5.4.0.json")))
    args = ap.parse_args()
    out: dict[str, Any] = {}
    for arch, (name, _) in ARCHS.items():
        row: dict[str, Any] = {"architecture": name}
        for label, interval in (("50", 50), ("250", 250), ("none", None)):
            total, i_frames = total_bytes(arch, args.hops, interval)
            row[label] = {"total_bytes": total, "i_frames": i_frames}
        row["ratio_50_over_250"] = round(row["50"]["total_bytes"] / row["250"]["total_bytes"], 3)
        row["ratio_250_over_none"] = round(row["250"]["total_bytes"] / row["none"]["total_bytes"], 3)
        out[arch] = row
        print(arch, name, {k: row[k]["total_bytes"] for k in ("50", "250", "none")}, row["ratio_50_over_250"])
    Path(args.out).write_text(json.dumps({"hops": args.hops, "results": out}, indent=1) + "\n")


if __name__ == "__main__":
    main()
