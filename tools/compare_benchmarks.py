#!/usr/bin/env python3
"""Compare Route A (ClefMetal), Route B (ClefMLX), and Python MLX benchmark JSON outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def max_prob_diff(p1: dict, p2: dict) -> float:
    m = 0.0
    for qid, opts in p1.items():
        for oid, v1 in opts.items():
            m = max(m, abs(v1 - p2[qid][oid]))
    return m


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", required=True)
    parser.add_argument("--route-b", required=True)
    parser.add_argument("--route-a", required=True)
    args = parser.parse_args()

    py = json.loads(Path(args.python).read_text())
    rb = json.loads(Path(args.route_b).read_text())
    ra = json.loads(Path(args.route_a).read_text())

    diff_a_py = max_prob_diff(ra["probabilities"], py["probabilities"])
    diff_a_b = max_prob_diff(ra["probabilities"], rb["probabilities"])

    print(f"Tokens: {ra['input_tokens']}")
    print(f"Parity Route A vs Python MLX : max_abs_prob_diff = {diff_a_py:.6f}")
    print(f"Parity Route A vs Route B    : max_abs_prob_diff = {diff_a_b:.6f}")
    print()
    print(f"{'Metric':<28} {'Python MLX':>14} {'Route B (MLX)':>14} {'Route A (Metal)':>16}")
    print("-" * 76)
    print(f"{'Load time (ms)':<28} {py['load_ms']:>14.2f} {rb['load_ms']:>14.2f} {ra['load_ms']:>16.2f}")
    print(f"{'Median latency (ms)':<28} {py['median_ms']:>14.2f} {rb['median_ms']:>14.2f} {ra['median_ms']:>16.2f}")
    print(f"{'Mean latency (ms)':<28} {py['mean_ms']:>14.2f} {rb['mean_ms']:>14.2f} {ra['mean_ms']:>16.2f}")
    print(f"{'Min latency (ms)':<28} {py['min_ms']:>14.2f} {rb['min_ms']:>14.2f} {ra['min_ms']:>16.2f}")
    if "mean_backbone_ms" in ra and "mean_backbone_ms" in rb:
        print(f"{'Backbone (ms)':<28} {'-':>14} {rb['mean_backbone_ms']:>14.2f} {ra['mean_backbone_ms']:>16.2f}")
        print(f"{'JointSchemaHead (ms)':<28} {'-':>14} {rb['mean_head_ms']:>14.2f} {ra['mean_head_ms']:>16.2f}")
    print(f"{'Process phys_footprint (MB)':<28} {'-':>14} {rb.get('process_phys_footprint_mb', 0):>14.1f} {ra.get('process_phys_footprint_mb', 0):>16.1f}")
    print(f"{'Peak GPU / Metal alloc (MB)':<28} {py['peak_memory_mb']:>14.1f} {rb['peak_memory_mb']:>14.1f} {ra['metal_allocated_mb']:>16.1f}")


if __name__ == "__main__":
    main()
