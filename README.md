# clef-swift

Native Apple Silicon Swift 6 implementation of **Cloudflare Clef-Flash** (`Qwen3.5-9B` hybrid Gated DeltaNet + Full Attention backbone + 128M `JointSchemaHead`) powered by embedded **`mlx-swift`** and **`mlx-swift-lm`**, designed for text / JSON decision-making with **zero Python and zero external inference server**.

> Want a **zero-framework** pure Metal 4.0 NAX implementation with ~327 MB `phys_footprint` and faster latency? See [`clef-metal`](https://github.com/youtonghy/clef-metal).

## Architecture Highlights

- **Embedded `mlx-swift` + `mlx-swift-lm`**: Reuses Apple's official Qwen3.5 backbone (fused Gated DeltaNet projections, Metal 4 NAX kernels, concurrent range safetensors loading).
- **Zero wasted 248K-vocab output matmul**: Replaces `lm_head` with `HiddenPassThroughLinear` to extract final hidden states directly, while preserving sparse option-token lexical lookup via `LexicalLookupTable` (`QuantizedLinear` row dequantization).
- **Automatic vision stripping**: Skips `vision_tower.*` weights at load time (or use `tools/export_text_only.py` to strip them offline from disk).
- **Exact tokenizer & JSON canonicalization parity**: `ClefCore` matches Python `clef_mlx.py` token-for-token across English, Chinese, and nested JSON inputs.

## Benchmarks (Apple M5 Pro 64 GB)

| Workload | Runtime | Load (ms) | Median (ms) | Min (ms) | `phys_footprint` (MB) | Peak GPU (MB) |
|---|---|---:|---:|---:|---:|---:|
| Triage (395 tok) | Python MLX | 1216.7 | 235.66 | 232.11 | — | 5679.4 |
| **Triage (395 tok)** | **`clef-swift` (`mlx-swift`)** | **2479.2** *(warm: ~280)* | **227.12** | **223.37** | **6016.7** | **5752.0** |
| Triage (395 tok) | [`clef-metal`](https://github.com/youtonghy/clef-metal) (Pure Metal 4) | 176.9 | 214.19 | 212.71 | 326.6 | 5182.8 |
| Chinese + JSON (427 tok) | Python MLX | 1160.0 | 248.57 | 232.11 | — | 5656.8 |
| **Chinese + JSON (427 tok)** | **`clef-swift` (`mlx-swift`)** | **281.9** | **234.77** | **233.02** | **6035.5** | **5776.8** |
| Long JSON (1,655 tok) | Python MLX | 1236.5 | 892.60 | 888.53 | — | 5849.2 |
| **Long JSON (1,655 tok)** | **`clef-swift` (`mlx-swift`)** | **273.0** | **921.37** | **915.06** | **6283.6** | **5874.6** |

## Build, Test & Benchmark

Note: `mlx-swift` compiles its Metal library (`mlx.metallib`) via `xcodebuild`:

```bash
# Run all 7 unit tests
xcodebuild test -scheme clef-swift-Package \
  -destination 'platform=macOS,arch=arm64' \
  -derivedDataPath .derivedData

# Build Release CLI
xcodebuild build -scheme clef-bench \
  -destination 'platform=macOS,arch=arm64' \
  -configuration Release \
  -derivedDataPath .derivedData

# Run benchmark against a local 4-bit MLX checkpoint (e.g. mlx-community/clef-flash-4bit)
.derivedData/Build/Products/Release/clef-bench bench \
  --model /path/to/clef-flash-4bit \
  --request benchmarks/sample_triage.json \
  --dtype bf16 --warmup 3 --iters 5
```

## Optional: Export Text-Only MLX Checkpoint

Strip `vision_tower.*` weights on disk to save ~800 MB:

```bash
uv run --python 3.12 --with mlx --with safetensors tools/export_text_only.py \
  --source /path/to/clef-flash-4bit \
  --output ./models/clef-flash-text-only-4bit
```

## Embedding in a Swift App

```swift
import ClefMLX

let engine = try await ClefEngine.load(from: modelDirectoryURL)
let request = ClefRequest(
    state: "Customer reports payment checkout returns HTTP 500 for all cards",
    questions: [
        ClefQuestion(id: "urgent", type: .noul, instructions: "Is this urgent?"),
        ClefQuestion(
            id: "department",
            type: .choice,
            instructions: "Route to department",
            criteria: .map([
                ("billing", .string("Billing or invoices")),
                ("technical", .string("Engineering / outages")),
            ])
        ),
    ]
)
let response = try engine.decide(request)
```
