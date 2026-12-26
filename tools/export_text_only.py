#!/usr/bin/env python3
"""Prepare a lean, text-only MLX checkpoint for Cloudflare Clef-Flash.

Supports two lossless/clean workflows:
  1. From existing quantized MLX weights (zero dequantization / zero extra loss):
       python3 tools/export_text_only.py \\
         --source /path/to/clef-flash-4bit \\
         --output ./models/clef-flash-text-4bit \\
         --mode strip-mlx \\
         --head-dtype fp16

  2. Directly from original Cloudflare/clef-flash BF16 weights:
       python3 tools/export_text_only.py \\
         --source Cloudflare/clef-flash \\
         --output ./models/clef-flash-text-4bit \\
         --mode quantize-bf16 \\
         --bits 4 --group-size 64 \\
         --head-dtype fp16

What this strips / preserves:
  - Strips: vision_tower.* / model.visual.* / visual.* / mtp.* (unused for text/JSON).
  - Keeps:  language_model.model.* AND language_model.lm_head.*
            (IMPORTANT: Clef's JointSchemaHead reads rows of lm_head as lexical embeddings
             for option tokens, so lm_head MUST be preserved!)
  - Head:   Converts joint_head.safetensors to fp16 (faster on M1/M2) or keeps bf16.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

VISION_OR_UNUSED_PREFIXES = (
    "vision_tower.",
    "model.visual.",
    "visual.",
    "mtp.",
)

NORM_SHIFT_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    "model.norm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
)

COPY_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "joint_head_config.json",
    "generation_config.json",
    "chat_template.jinja",
    "LICENSE",
)


def _resolve_source(source: str) -> Path:
    p = Path(source).expanduser()
    if p.is_dir():
        return p
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            f"Source '{source}' is not a local directory and huggingface_hub is not installed: {exc}"
        )
    print(f"Downloading / locating Hugging Face repo: {source} ...")
    return Path(snapshot_download(source))


def _load_all_backbone_weights(src_dir: Path) -> dict[str, Any]:
    import mlx.core as mx

    index_path = src_dir / "model.safetensors.index.json"
    weights: dict[str, Any] = {}
    if index_path.exists():
        index = json.loads(index_path.read_text())
        weight_map: dict[str, str] = index["weight_map"]
        needed_files = sorted(
            {
                fname
                for k, fname in weight_map.items()
                if not k.startswith(VISION_OR_UNUSED_PREFIXES)
            }
        )
        for fname in needed_files:
            shard = mx.load(str(src_dir / fname))
            for k, v in shard.items():
                if not k.startswith(VISION_OR_UNUSED_PREFIXES):
                    weights[k] = v
    else:
        single = src_dir / "model.safetensors"
        if not single.exists():
            raise FileNotFoundError(f"No model.safetensors or index.json found in {src_dir}")
        shard = mx.load(str(single))
        for k, v in shard.items():
            if not k.startswith(VISION_OR_UNUSED_PREFIXES):
                weights[k] = v
    return weights


def _save_sharded_safetensors(
    weights: dict[str, Any], out_dir: Path, max_shard_bytes: int = 4_500_000_000
) -> None:
    import mlx.core as mx

    shards: list[dict[str, Any]] = []
    current: dict[str, Any] = {}
    current_bytes = 0
    total_bytes = 0

    for k in sorted(weights.keys()):
        arr = weights[k]
        nbytes = arr.nbytes
        if current and current_bytes + nbytes > max_shard_bytes:
            shards.append(current)
            current = {}
            current_bytes = 0
        current[k] = arr
        current_bytes += nbytes
        total_bytes += nbytes
    if current:
        shards.append(current)

    if len(shards) == 1:
        mx.save_safetensors(str(out_dir / "model.safetensors"), shards[0])
        weight_map = {k: "model.safetensors" for k in shards[0]}
    else:
        weight_map = {}
        n = len(shards)
        for idx, shard in enumerate(shards, start=1):
            fname = f"model-{idx:05d}-of-{n:05d}.safetensors"
            mx.save_safetensors(str(out_dir / fname), shard)
            for k in shard:
                weight_map[k] = fname

    index_obj = {
        "metadata": {"total_size": total_bytes},
        "weight_map": weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(index_obj, indent=2, sort_keys=True) + "\n"
    )
    print(f"Saved {len(weight_map)} tensors across {len(shards)} shard(s), total {total_bytes / 1e9:.2f} GB")


def _export_joint_head(src_dir: Path, out_dir: Path, head_dtype: str) -> None:
    import mlx.core as mx

    src_head = src_dir / "joint_head.safetensors"
    if not src_head.exists():
        raise FileNotFoundError(f"Missing joint_head.safetensors in {src_dir}")

    if head_dtype == "keep":
        shutil.copy2(src_head, out_dir / "joint_head.safetensors")
        print(f"Copied joint_head.safetensors unchanged ({src_head.stat().st_size / 1e6:.1f} MB)")
        return

    dtype_map = {
        "fp16": mx.float16,
        "bf16": mx.bfloat16,
        "fp32": mx.float32,
    }
    target_dtype = dtype_map[head_dtype]
    head_weights = mx.load(str(src_head))
    converted = {k: v.astype(target_dtype) for k, v in head_weights.items()}
    mx.eval(converted)
    out_head = out_dir / "joint_head.safetensors"
    mx.save_safetensors(str(out_head), converted)
    print(f"Saved joint_head.safetensors as {head_dtype} ({out_head.stat().st_size / 1e6:.1f} MB)")


def _normalize_key_to_wrapped_text(key: str) -> str:
    """Ensure all text backbone keys live under `language_model.*` to match mlx-swift-lm Qwen35Model."""
    if key.startswith("language_model."):
        return key
    if key.startswith("model.language_model."):
        return "language_model.model." + key[len("model.language_model.") :]
    if key.startswith("model."):
        return "language_model." + key
    if key.startswith("lm_head."):
        return "language_model." + key
    return key


def _sanitize_raw_qwen35_bf16(weights: dict[str, Any]) -> dict[str, Any]:
    """Match mlx-lm / mlx-swift-lm Qwen3.5 sanitized layout:
    - conv1d.weight: (C, 1, K) -> (C, K, 1)
    - RMSNorm weights: w -> w + 1 (only when raw conv1d layout is detected)
    """
    import mlx.core as mx

    remapped = {_normalize_key_to_wrapped_text(k): v for k, v in weights.items()}
    has_raw_conv = any(
        k.endswith("conv1d.weight") and v.shape[-1] != 1 for k, v in remapped.items()
    )
    if not has_raw_conv:
        return remapped

    out: dict[str, Any] = {}
    for k, v in remapped.items():
        if k.endswith("conv1d.weight") and v.shape[-1] != 1:
            out[k] = mx.moveaxis(v, 2, 1)
        elif v.ndim == 1 and any(k.endswith(s) for s in NORM_SHIFT_SUFFIXES):
            out[k] = v + mx.array(1, dtype=v.dtype)
        else:
            out[k] = v
    return out


def _quantize_weights_affine(
    weights: dict[str, Any],
    bits: int,
    group_size: int,
    embed_bits: int | None,
    lm_head_bits: int | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    import mlx.core as mx

    out: dict[str, Any] = {}
    quant_config: dict[str, Any] = {
        "group_size": group_size,
        "bits": bits,
        "mode": "affine",
    }

    for k, v in weights.items():
        should_quant = (
            k.endswith(".weight")
            and v.ndim == 2
            and v.shape[-1] % group_size == 0
            and not any(k.endswith(s) for s in NORM_SHIFT_SUFFIXES)
        )
        if not should_quant:
            out[k] = v
            continue

        layer_bits = bits
        if k.endswith("embed_tokens.weight") and embed_bits is not None:
            layer_bits = embed_bits
        elif k.endswith("lm_head.weight") and lm_head_bits is not None:
            layer_bits = lm_head_bits

        if layer_bits == 16:
            out[k] = v.astype(mx.float16)
            quant_config[k[: -len(".weight")]] = False
            continue

        qw, scales, biases = mx.quantize(v, group_size=group_size, bits=layer_bits, mode="affine")
        prefix = k[: -len(".weight")]
        out[f"{prefix}.weight"] = qw
        out[f"{prefix}.scales"] = scales
        out[f"{prefix}.biases"] = biases
        if layer_bits != bits:
            quant_config[prefix] = {
                "group_size": group_size,
                "bits": layer_bits,
                "mode": "affine",
            }
        mx.eval(qw, scales, biases)

    return out, quant_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Export text-only Clef-Flash MLX checkpoint")
    parser.add_argument("--source", required=True, help="Local dir or HF repo id")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument(
        "--mode",
        choices=("strip-mlx", "quantize-bf16"),
        required=True,
        help="strip-mlx: strip vision weights without re-quantizing; quantize-bf16: quantize from BF16",
    )
    parser.add_argument("--bits", type=int, default=4, help="Quantization bits (quantize-bf16)")
    parser.add_argument("--group-size", type=int, default=64, help="Quantization group size")
    parser.add_argument("--embed-bits", type=int, default=None, help="Optional override bits for embed_tokens (e.g. 4, 8, 16)")
    parser.add_argument("--lm-head-bits", type=int, default=None, help="Optional override bits for lm_head (e.g. 4, 8, 16)")
    parser.add_argument(
        "--head-dtype",
        choices=("fp16", "bf16", "fp32", "keep"),
        default="fp16",
        help="Target dtype for joint_head.safetensors (default: fp16)",
    )
    args = parser.parse_args()

    try:
        import mlx.core as mx  # noqa: F401
    except ImportError as exc:
        sys.exit(f"mlx is required to run this export script: {exc}")

    src_dir = _resolve_source(args.source)
    out_dir = Path(args.output).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads((src_dir / "config.json").read_text())
    config.pop("vision_config", None)

    print(f"Loading text backbone weights from {src_dir} (mode={args.mode}) ...")
    weights = _load_all_backbone_weights(src_dir)

    if args.mode == "strip-mlx":
        weights = {_normalize_key_to_wrapped_text(k): v for k, v in weights.items()}
    else:
        weights = _sanitize_raw_qwen35_bf16(weights)
        weights, quant_cfg = _quantize_weights_affine(
            weights,
            bits=args.bits,
            group_size=args.group_size,
            embed_bits=args.embed_bits,
            lm_head_bits=args.lm_head_bits,
        )
        config["quantization"] = quant_cfg
        config["quantization_config"] = quant_cfg

    _save_sharded_safetensors(weights, out_dir)
    _export_joint_head(src_dir, out_dir, args.head_dtype)

    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for fname in COPY_FILES:
        src_file = src_dir / fname
        if src_file.exists():
            shutil.copy2(src_file, out_dir / fname)

    print(f"Done! Text-only checkpoint written to: {out_dir}")


if __name__ == "__main__":
    main()
