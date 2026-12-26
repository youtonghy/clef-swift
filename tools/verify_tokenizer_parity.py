#!/usr/bin/env python3
"""Verify 100% token-ID and span parity between Swift `clef-bench dump-tokens` and Python `clef_mlx.py`."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Check tokenizer + span parity between Swift and Python")
    parser.add_argument("--swift-bin", required=True, help="Path to compiled clef-bench binary")
    parser.add_argument("--model", required=True, help="Local Clef model directory")
    parser.add_argument("--request", required=True, help="Request JSON file")
    args = parser.parse_args()

    model_dir = Path(args.model).expanduser().resolve()
    req_path = Path(args.request).expanduser().resolve()

    swift_out = subprocess.check_output(
        [args.swift_bin, "dump-tokens", "--model", str(model_dir), "--request", str(req_path)],
        text=True,
    )
    sw = json.loads(swift_out)

    sys.path.insert(0, str(model_dir))
    import clef_mlx
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    req = json.loads(req_path.read_text())
    py_enc = clef_mlx.encode_record(tok, req)

    py_ids = list(py_enc.input_ids)
    sw_ids = sw["input_ids"]

    if py_ids != sw_ids:
        print(f"MISMATCH in input_ids! python len={len(py_ids)}, swift len={len(sw_ids)}")
        for i, (a, b) in enumerate(zip(py_ids, sw_ids)):
            if a != b:
                print(f"First diff at index {i}: python={a} ({tok.decode([a])!r}) vs swift={b} ({tok.decode([b])!r})")
                break
        sys.exit(1)

    for py_q, sw_q in zip(py_enc.questions, sw["questions"]):
        assert py_q.question_id == sw_q["question_id"], (py_q.question_id, sw_q["question_id"])
        assert py_q.question_type == sw_q["question_type"], (py_q.question_type, sw_q["question_type"])
        assert list(py_q.question_span) == sw_q["question_span"], (py_q.question_span, sw_q["question_span"])
        assert list(py_q.option_ids) == sw_q["option_ids"], (py_q.option_ids, sw_q["option_ids"])
        assert [list(s) for s in py_q.option_spans] == sw_q["option_spans"], (
            py_q.option_spans,
            sw_q["option_spans"],
        )

    print(f"OK! 100% exact token-ID & span parity across {len(py_ids)} tokens and {len(py_enc.questions)} questions.")


if __name__ == "__main__":
    main()
