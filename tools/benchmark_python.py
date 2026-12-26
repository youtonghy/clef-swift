#!/usr/bin/env python3
"""Benchmark Python MLX Clef-Flash and optionally verify probability parity against Swift clef-bench."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Python clef_mlx.py and compare with Swift output")
    parser.add_argument("--model", required=True, help="Local Clef MLX model directory")
    parser.add_argument("--request", required=True, help="Path to request JSON file")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--head-dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--swift-result", help="Optional JSON output from clef-bench for parity diff")
    parser.add_argument("--json-out", help="Optional path to save benchmark JSON")
    args = parser.parse_args()

    model_dir = Path(args.model).expanduser().resolve()
    sys.path.insert(0, str(model_dir))
    import clef_mlx
    import mlx.core as mx

    request = json.loads(Path(args.request).read_text())
    head_dtype = mx.float16 if args.head_dtype == "fp16" else mx.bfloat16

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    model = clef_mlx.load(model_dir, head_dtype=head_dtype, backend="lm")
    load_ms = (time.perf_counter() - t0) * 1000.0

    for _ in range(args.warmup):
        _ = model.predict(request)

    mx.reset_peak_memory()
    latencies = []
    last_probs = None
    last_tokens = 0
    for _ in range(args.iters):
        t_start = time.perf_counter()
        enc, logits = model.logits(request)
        probs = {
            q.question_id: dict(zip(q.option_ids, mx.softmax(lg.astype(mx.float32)).tolist()))
            for q, lg in zip(enc.questions, logits)
        }
        latencies.append((time.perf_counter() - t_start) * 1000.0)
        last_probs = probs
        last_tokens = len(enc.input_ids)

    active_mb = mx.get_active_memory() / (1024 * 1024)
    peak_mb = mx.get_peak_memory() / (1024 * 1024)

    summary = {
        "runtime": "python-mlx",
        "model": str(model_dir),
        "head_dtype": args.head_dtype,
        "input_tokens": last_tokens,
        "load_ms": round(load_ms, 2),
        "mean_ms": round(statistics.mean(latencies), 2),
        "median_ms": round(statistics.median(latencies), 2),
        "min_ms": round(min(latencies), 2),
        "max_ms": round(max(latencies), 2),
        "active_memory_mb": round(active_mb, 1),
        "peak_memory_mb": round(peak_mb, 1),
        "probabilities": last_probs,
    }

    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.swift_result:
        swift_data = json.loads(Path(args.swift_result).read_text())
        swift_probs = swift_data["probabilities"]
        max_diff = 0.0
        for qid, opts in last_probs.items():
            for oid, p_py in opts.items():
                p_sw = swift_probs[qid][oid]
                max_diff = max(max_diff, abs(p_py - p_sw))
        print(f"\nParity check vs Swift: max_abs_prob_diff = {max_diff:.6f}")
        summary["max_abs_prob_diff"] = max_diff

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
