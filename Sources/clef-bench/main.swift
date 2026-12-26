import ClefMLX
import Darwin
import Foundation
import MLX

@main
struct ClefBenchCLI {
    static func main() async {
        do {
            try await run()
        } catch {
            fputs("error: \(error.localizedDescription)\n", stderr)
            exit(1)
        }
    }

    private static func run() async throws {
        let args = Array(CommandLine.arguments.dropFirst())
        guard let subcommand = args.first else {
            printUsage()
            exit(1)
        }

        let opts = parseOptions(Array(args.dropFirst()))
        guard let modelPath = opts["--model"] else {
            fputs("error: missing --model <path>\n", stderr)
            printUsage()
            exit(1)
        }
        guard let requestPath = opts["--request"] else {
            fputs("error: missing --request <json-file>\n", stderr)
            printUsage()
            exit(1)
        }

        let modelURL = URL(fileURLWithPath: (modelPath as NSString).expandingTildeInPath)
        let requestURL = URL(fileURLWithPath: (requestPath as NSString).expandingTildeInPath)
        let requestData = try Data(contentsOf: requestURL)
        let request = try ClefRequest.parse(jsonData: requestData)

        let headDTypeStr = opts["--head-dtype"] ?? "fp16"
        guard let headDType = ClefHeadDType(rawValue: headDTypeStr) else {
            fputs("error: invalid --head-dtype '\(headDTypeStr)' (expected fp16|bf16|fp32|keep)\n", stderr)
            exit(1)
        }

        switch subcommand {
        case "predict":
            let engine = try await ClefEngine.load(from: modelURL, headDType: headDType)
            let response = try engine.decide(request, measureStages: true)
            let json = response.toSystemOneJSONValue().toOrderedJSON()
            print(json)

        case "dump-tokens":
            let encoded = try await ClefEngine.encodeOnly(from: modelURL, request: request)
            let obj = JSONValue.object([
                ("input_tokens", .int(Int64(encoded.inputIds.count))),
                ("input_ids", .array(encoded.inputIds.map { .int(Int64($0)) })),
                ("questions", .array(encoded.questions.map { q in
                    .object([
                        ("question_id", .string(q.questionId)),
                        ("question_type", .int(Int64(q.questionType))),
                        ("question_span", .array([.int(Int64(q.questionSpan.lowerBound)), .int(Int64(q.questionSpan.upperBound))])),
                        ("option_ids", .array(q.optionIds.map { .string($0) })),
                        ("option_spans", .array(q.optionSpans.map { .array([.int(Int64($0.lowerBound)), .int(Int64($0.upperBound))]) })),
                    ])
                })),
            ])
            print(obj.toOrderedJSON())

        case "bench":
            let warmup = Int(opts["--warmup"] ?? "2") ?? 2
            let iters = Int(opts["--iters"] ?? "5") ?? 5
            let measureStages = opts["--split-stages"] == "true"

            Memory.peakMemory = 0
            let engine = try await ClefEngine.load(from: modelURL, headDType: headDType)

            for _ in 0 ..< warmup {
                _ = try engine.decide(request, measureStages: false)
            }

            Memory.peakMemory = 0
            var totals: [Double] = []
            var encodes: [Double] = []
            var backbones: [Double] = []
            var heads: [Double] = []
            totals.reserveCapacity(iters)

            var lastResponse: ClefResponse?
            for _ in 0 ..< iters {
                let res = try engine.decide(request, measureStages: measureStages)
                totals.append(res.timings.totalMs)
                encodes.append(res.timings.encodeMs)
                backbones.append(res.timings.backboneMs)
                heads.append(res.timings.headMs)
                lastResponse = res
            }

            guard let response = lastResponse else { return }
            let mem = Memory.snapshot()
            let physMB = Double(currentPhysicalFootprintBytes()) / (1024.0 * 1024.0)

            let sortedTotals = totals.sorted()
            let meanMs = totals.reduce(0, +) / Double(totals.count)
            let medianMs = sortedTotals[sortedTotals.count / 2]
            let p95Index = min(sortedTotals.count - 1, Int(Double(sortedTotals.count) * 0.95))
            let p95Ms = sortedTotals[p95Index]
            let minMs = sortedTotals.first ?? 0
            let maxMs = sortedTotals.last ?? 0

            let probsJSON = JSONValue.object(
                response.rawProbabilities.map { (qid, pairs) in
                    (qid, .object(pairs.map { ($0.0, .double($0.1)) }))
                }
            )

            var summaryPairs: [(String, JSONValue)] = [
                ("runtime", .string("swift-mlx")),
                ("model", .string(modelURL.path)),
                ("head_dtype", .string("\(engine.headDType)")),
                ("input_tokens", .int(Int64(response.inputTokens))),
                ("warmup", .int(Int64(warmup))),
                ("iters", .int(Int64(iters))),
                ("load_ms", .double(round2(engine.loadTimeMs))),
                ("mean_ms", .double(round2(meanMs))),
                ("median_ms", .double(round2(medianMs))),
                ("p95_ms", .double(round2(p95Ms))),
                ("min_ms", .double(round2(minMs))),
                ("max_ms", .double(round2(maxMs))),
                ("mean_encode_ms", .double(round2(encodes.reduce(0, +) / Double(encodes.count)))),
                ("active_memory_mb", .double(round1(Double(mem.activeMemory) / (1024.0 * 1024.0)))),
                ("cache_memory_mb", .double(round1(Double(mem.cacheMemory) / (1024.0 * 1024.0)))),
                ("peak_memory_mb", .double(round1(Double(mem.peakMemory) / (1024.0 * 1024.0)))),
                ("process_phys_footprint_mb", .double(round1(physMB))),
                ("answers", .object(response.answers.map { ($0.0, $0.1.toJSONValue()) })),
                ("probabilities", probsJSON),
            ]
            if measureStages {
                summaryPairs.insert(("mean_backbone_ms", .double(round2(backbones.reduce(0, +) / Double(backbones.count)))), at: 13)
                summaryPairs.insert(("mean_head_ms", .double(round2(heads.reduce(0, +) / Double(heads.count)))), at: 14)
            }

            let outText = JSONValue.object(summaryPairs).toOrderedJSON()
            print(outText)

            if let outPath = opts["--json-out"] {
                let outURL = URL(fileURLWithPath: (outPath as NSString).expandingTildeInPath)
                try (outText + "\n").write(to: outURL, atomically: true, encoding: .utf8)
            }

        default:
            fputs("error: unknown subcommand '\(subcommand)'\n", stderr)
            printUsage()
            exit(1)
        }
    }

    private static func parseOptions(_ args: [String]) -> [String: String] {
        var result: [String: String] = [:]
        var i = 0
        while i < args.count {
            let arg = args[i]
            if arg.hasPrefix("--") {
                if i + 1 < args.count, !args[i + 1].hasPrefix("--") {
                    result[arg] = args[i + 1]
                    i += 2
                } else {
                    result[arg] = "true"
                    i += 1
                }
            } else {
                i += 1
            }
        }
        return result
    }

    private static func round1(_ x: Double) -> Double { (x * 10.0).rounded() / 10.0 }
    private static func round2(_ x: Double) -> Double { (x * 100.0).rounded() / 100.0 }

    private static func currentPhysicalFootprintBytes() -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr: kern_return_t = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &count)
            }
        }
        return kr == KERN_SUCCESS ? info.phys_footprint : 0
    }

    private static func printUsage() {
        fputs(
            """
            Usage:
              clef-bench predict --model <dir> --request <json> [--head-dtype fp16|bf16|fp32|keep]
              clef-bench bench   --model <dir> --request <json> [--warmup 2] [--iters 5] [--head-dtype fp16|bf16|keep] [--split-stages] [--json-out <file>]
              clef-bench dump-tokens --model <dir> --request <json>
            """,
            stderr
        )
    }
}
