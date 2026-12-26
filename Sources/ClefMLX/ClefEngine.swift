@_exported import ClefCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Tokenizers

// MARK: - Head DType Selection

public enum ClefHeadDType: String, Sendable, CaseIterable {
    /// Keep whatever dtype is stored in `joint_head.safetensors`.
    case keep
    /// Cast `joint_head` to FP16 (native hardware speed on M1/M2 as well as M3/M4+).
    case fp16
    /// Cast `joint_head` to BF16 (matches official Cloudflare reference).
    case bf16
    /// Cast `joint_head` to FP32 (debugging / reference parity).
    case fp32

    public var mlxDType: DType? {
        switch self {
        case .keep: return nil
        case .fp16: return .float16
        case .bf16: return .bfloat16
        case .fp32: return .float32
        }
    }
}

// MARK: - Pass-through LM Head (Zero-MatMul Hidden State Extraction)

/// Drop-in `Linear` replacement swapped into `Qwen35TextModel.lmHead` after loading.
/// This lets us execute the 100% official `mlx-swift-lm` `Qwen35TextModelInner`
/// (including fused 4-way GatedDeltaNet projections and Metal GDN kernels) while
/// returning post-RMSNorm hidden states directly without computing the 248K-vocab projection.
final class HiddenPassThroughLinear: Linear {
    init() {
        super.init(weight: MLXArray.zeros([1, 1], dtype: .float16), bias: nil)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        x
    }
}

// MARK: - Lexical Row Lookup

/// Holds the original `lm_head` (or fallback `embed_tokens`) so `JointSchemaHead`
/// can look up and dequantize ONLY the small slice of option token rows.
final class LexicalLookupTable {
    private let module: Module

    init(_ module: Module) {
        self.module = module
    }

    func lookup(_ tokenIds: MLXArray) -> MLXArray {
        if let ql = module as? QuantizedLinear {
            return dequantized(
                ql.weight[tokenIds],
                scales: ql.scales[tokenIds],
                biases: ql.biases.map { $0[tokenIds] },
                groupSize: ql.groupSize,
                bits: ql.bits,
                mode: ql.mode
            )
        }
        if let qe = module as? QuantizedEmbedding {
            return dequantized(
                qe.weight[tokenIds],
                scales: qe.scales[tokenIds],
                biases: qe.biases.map { $0[tokenIds] },
                groupSize: qe.groupSize,
                bits: qe.bits,
                mode: qe.mode
            )
        }
        if let linear = module as? Linear {
            return linear.weight[tokenIds]
        }
        if let embedding = module as? Embedding {
            return embedding.weight[tokenIds]
        }
        preconditionFailure("Unsupported lexical lookup module type: \(type(of: module))")
    }
}

// MARK: - ClefEngine

/// Native Swift + MLX (Metal) inference engine for Cloudflare Clef / Clef-Flash (text/JSON path).
///
/// Reuses `mlx-swift-lm`'s optimized Qwen 3.5 text backbone (Gated DeltaNet + Gated Full Attention)
/// and automatically skips loading `vision_tower` weights, then runs the custom `JointSchemaHead`.
public final class ClefEngine {
    public let modelDirectory: URL
    public let modelName: String
    public let headDType: DType
    public let loadTimeMs: Double

    private let backbone: any LLMModel
    private let lexicalTable: LexicalLookupTable
    private let head: JointSchemaHead
    private let tokenizer: HuggingFaceTextTokenizer

    private init(
        modelDirectory: URL,
        modelName: String,
        headDType: DType,
        loadTimeMs: Double,
        backbone: any LLMModel,
        lexicalTable: LexicalLookupTable,
        head: JointSchemaHead,
        tokenizer: HuggingFaceTextTokenizer
    ) {
        self.modelDirectory = modelDirectory
        self.modelName = modelName
        self.headDType = headDType
        self.loadTimeMs = loadTimeMs
        self.backbone = backbone
        self.lexicalTable = lexicalTable
        self.head = head
        self.tokenizer = tokenizer
    }

    /// Loads a local Clef / Clef-Flash MLX checkpoint (either the full `clef-flash-4bit`
    /// repository or a text-only stripped checkpoint created by `tools/export_text_only.py`).
    public static func load(
        from modelDirectory: URL,
        headDType: ClefHeadDType = .fp16,
        modelName: String? = nil
    ) async throws -> ClefEngine {
        let startNanos = DispatchTime.now().uptimeNanoseconds

        let configURL = modelDirectory.appendingPathComponent("config.json")
        guard FileManager.default.fileExists(atPath: configURL.path) else {
            throw ClefError.modelLoadFailed("Missing config.json in \(modelDirectory.path)")
        }
        let configData = try Data(contentsOf: configURL)
        let baseConfig = try JSONDecoder().decode(BaseConfiguration.self, from: configData)

        let backbone: any LLMModel
        let lmHeadPath: String
        let embedFallbackPath: String

        switch baseConfig.modelType {
        case "qwen3_5":
            let cfg = try JSONDecoder().decode(Qwen35Configuration.self, from: configData)
            backbone = Qwen35Model(cfg)
            lmHeadPath = "language_model.lm_head"
            embedFallbackPath = "language_model.model.embed_tokens"
        case "qwen3_5_text":
            let cfg = try JSONDecoder().decode(Qwen35TextConfiguration.self, from: configData)
            backbone = Qwen35TextModel(cfg)
            lmHeadPath = "lm_head"
            embedFallbackPath = "model.embed_tokens"
        default:
            throw ClefError.unsupportedArchitecture(
                "Expected model_type 'qwen3_5' or 'qwen3_5_text', got '\(baseConfig.modelType)'"
            )
        }

        // Load tokenizer concurrently with weight I/O.
        async let loadedTokenizer = AutoTokenizer.from(modelFolder: modelDirectory)

        // Official concurrent range-based safetensors loader (automatically skips vision_tower.*
        // and builds fused 4-way GatedDeltaNet input projections via prepare()).
        try await loadWeights(
            modelDirectory: modelDirectory,
            model: backbone,
            perLayerQuantization: baseConfig.perLayerQuantization
        )

        // Extract the real lm_head (or embed_tokens) for lexical option lookup,
        // then swap in HiddenPassThroughLinear so backbone(ids) returns [1, L, H] directly.
        let leaves = Dictionary(uniqueKeysWithValues: backbone.leafModules().flattened())
        guard let lexicalModule = leaves[lmHeadPath] ?? leaves[embedFallbackPath] else {
            throw ClefError.missingWeights(
                "Could not locate '\(lmHeadPath)' or '\(embedFallbackPath)' in loaded backbone"
            )
        }
        let lexicalTable = LexicalLookupTable(lexicalModule)
        try backbone.update(
            modules: ModuleChildren.unflattened([(lmHeadPath, HiddenPassThroughLinear())]),
            verify: [.noUnusedKeys]
        )

        // Load JointSchemaHead from joint_head_config.json + joint_head.safetensors.
        let headConfigURL = modelDirectory.appendingPathComponent("joint_head_config.json")
        let headWeightsURL = modelDirectory.appendingPathComponent("joint_head.safetensors")
        guard FileManager.default.fileExists(atPath: headConfigURL.path),
              FileManager.default.fileExists(atPath: headWeightsURL.path)
        else {
            throw ClefError.missingWeights(
                "Missing joint_head_config.json or joint_head.safetensors in \(modelDirectory.path)"
            )
        }

        let headConfig = try JSONDecoder().decode(
            JointSchemaHeadConfiguration.self,
            from: Data(contentsOf: headConfigURL)
        )
        let head = JointSchemaHead(headConfig)
        let rawHeadWeights = try loadArrays(url: headWeightsURL, stream: .cpu)
        var sanitizedHeadWeights = JointSchemaHead.sanitize(weights: rawHeadWeights)
        if let targetDType = headDType.mlxDType {
            sanitizedHeadWeights = sanitizedHeadWeights.mapValues { $0.asType(targetDType) }
        }
        try head.update(
            parameters: ModuleParameters.unflattened(sanitizedHeadWeights),
            verify: [.all]
        )
        head.freeze()
        eval(head.parameters())

        let resolvedHeadDType = head.hiddenNorm.weight?.dtype ?? .float32
        let hfTokenizer = try await loadedTokenizer

        let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - startNanos) / 1_000_000.0
        let resolvedName = modelName ?? Self.inferModelName(from: modelDirectory)

        return ClefEngine(
            modelDirectory: modelDirectory,
            modelName: resolvedName,
            headDType: resolvedHeadDType,
            loadTimeMs: elapsedMs,
            backbone: backbone,
            lexicalTable: lexicalTable,
            head: head,
            tokenizer: HuggingFaceTextTokenizer(hfTokenizer)
        )
    }

    /// Encode a request using only the tokenizer in `modelDirectory` (without loading model weights).
    public static func encodeOnly(
        from modelDirectory: URL,
        request: ClefRequest,
        maxLength: Int = 16384,
        maxStateTokens: Int? = nil,
        truncate: Bool = true
    ) async throws -> EncodedRecord {
        let hfTokenizer = try await AutoTokenizer.from(modelFolder: modelDirectory)
        return try ClefEncoder.encodeRecord(
            tokenizer: HuggingFaceTextTokenizer(hfTokenizer),
            request: request,
            maxLength: maxLength,
            maxStateTokens: maxStateTokens,
            truncate: truncate
        )
    }

    /// Encode a request into token IDs and question/option spans without running GPU inference.
    public func encode(
        _ request: ClefRequest,
        maxLength: Int = 16384,
        maxStateTokens: Int? = nil,
        truncate: Bool = true
    ) throws -> EncodedRecord {
        try ClefEncoder.encodeRecord(
            tokenizer: tokenizer,
            request: request,
            maxLength: maxLength,
            maxStateTokens: maxStateTokens,
            truncate: truncate
        )
    }

    /// Run full Clef inference and return SystemOne answers, raw probabilities, and per-stage timings.
    ///
    /// - Parameter measureStages: When `true`, inserts an intermediate `eval(hidden)` between
    ///   backbone and `JointSchemaHead` to report exact split timings. When `false`, evaluates
    ///   backbone + head together in one fused graph for minimum end-to-end latency.
    public func decide(
        _ request: ClefRequest,
        maxLength: Int = 16384,
        maxStateTokens: Int? = nil,
        truncate: Bool = true,
        measureStages: Bool = false
    ) throws -> ClefResponse {
        let tTotalStart = DispatchTime.now().uptimeNanoseconds

        let encoded = try encode(
            request,
            maxLength: maxLength,
            maxStateTokens: maxStateTokens,
            truncate: truncate
        )
        let tEncodeEnd = DispatchTime.now().uptimeNanoseconds

        let ids1D = MLXArray(encoded.inputIds.map(Int32.init))
        let ids2D = ids1D.expandedDimensions(axis: 0)

        let hidden2D = backbone(ids2D, cache: nil)[0]
        if measureStages {
            eval(hidden2D)
        }
        let tBackboneEnd = DispatchTime.now().uptimeNanoseconds

        let logitsList = head(
            hidden: hidden2D,
            inputIds: ids1D,
            record: encoded,
            lexicalLookup: lexicalTable.lookup
        )
        let probsList = logitsList.map { softmax($0.asType(.float32), axis: -1) }
        eval(probsList)
        let tHeadEnd = DispatchTime.now().uptimeNanoseconds

        var rawProbabilities: [(String, [(String, Double)])] = []
        var answers: [(String, ClefAnswer)] = []
        rawProbabilities.reserveCapacity(encoded.questions.count)
        answers.reserveCapacity(encoded.questions.count)

        for (i, encodedQ) in encoded.questions.enumerated() {
            let floats = probsList[i].asArray(Float.self)
            let pairs = zip(encodedQ.optionIds, floats).map { ($0.0, Double($0.1)) }
            rawProbabilities.append((encodedQ.questionId, pairs))
            answers.append((encodedQ.questionId, makeSystemOneAnswer(question: request.questions[i], probabilities: pairs)))
        }

        let tTotalEnd = DispatchTime.now().uptimeNanoseconds
        let timings = ClefTimings(
            encodeMs: Double(tEncodeEnd - tTotalStart) / 1_000_000.0,
            backboneMs: measureStages ? Double(tBackboneEnd - tEncodeEnd) / 1_000_000.0 : 0.0,
            headMs: measureStages ? Double(tHeadEnd - tBackboneEnd) / 1_000_000.0 : 0.0,
            totalMs: Double(tTotalEnd - tTotalStart) / 1_000_000.0
        )

        return ClefResponse(
            model: request.model.isEmpty ? modelName : request.model,
            answers: answers,
            rawProbabilities: rawProbabilities,
            inputTokens: encoded.inputIds.count,
            timings: timings
        )
    }

    private static func inferModelName(from dir: URL) -> String {
        let parent = dir.deletingLastPathComponent()
        let grandParent = parent.deletingLastPathComponent()
        if parent.lastPathComponent == "snapshots",
           grandParent.lastPathComponent.hasPrefix("models--")
        {
            return grandParent.lastPathComponent.components(separatedBy: "--").last ?? dir.lastPathComponent
        }
        return dir.lastPathComponent
    }
}
