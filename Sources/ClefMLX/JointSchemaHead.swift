import ClefCore
import Foundation
import MLX
import MLXNN

// MARK: - Joint Head Configuration

public struct JointSchemaHeadConfiguration: Codable, Sendable {
    public let hiddenSize: Int
    public let width: Int
    public let routingLayers: Int
    public let layers: Int
    public let heads: Int
    public let feedforward: Int

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case width
        case routingLayers = "routing_layers"
        case layers
        case heads
        case feedforward
    }

    public init(
        hiddenSize: Int,
        width: Int,
        routingLayers: Int,
        layers: Int,
        heads: Int,
        feedforward: Int
    ) {
        self.hiddenSize = hiddenSize
        self.width = width
        self.routingLayers = routingLayers
        self.layers = layers
        self.heads = heads
        self.feedforward = feedforward
    }
}

// MARK: - Submodules (mirroring clef_mlx.py / joint_schema_model.py)

/// Equivalent of `torch.nn.MultiheadAttention(batch_first=True)` with packed `in_proj_weight` / `in_proj_bias`.
public final class ClefMultiheadAttention: Module {
    public let width: Int
    public let heads: Int

    @ParameterInfo(key: "in_proj_weight") public var inProjWeight: MLXArray
    @ParameterInfo(key: "in_proj_bias") public var inProjBias: MLXArray
    @ModuleInfo(key: "out_proj") public var outProj: Linear

    public init(width: Int, heads: Int) {
        self.width = width
        self.heads = heads
        self._inProjWeight.wrappedValue = MLXArray.zeros([3 * width, width])
        self._inProjBias.wrappedValue = MLXArray.zeros([3 * width])
        self._outProj.wrappedValue = Linear(width, width)
        super.init()
    }

    public func callAsFunction(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray) -> MLXArray {
        let d = inProjWeight.dim(1)
        let wQ = inProjWeight[0 ..< d]
        let wK = inProjWeight[d ..< (2 * d)]
        let wV = inProjWeight[(2 * d)...]
        let bQ = inProjBias[0 ..< d]
        let bK = inProjBias[d ..< (2 * d)]
        let bV = inProjBias[(2 * d)...]

        var qProj = matmul(q, wQ.T) + bQ
        var kProj = matmul(k, wK.T) + bK
        var vProj = matmul(v, wV.T) + bV

        let batch = qProj.dim(0)
        let lenQ = qProj.dim(1)
        let lenK = kProj.dim(1)
        let headDim = d / heads

        qProj = qProj.reshaped(batch, lenQ, heads, headDim).transposed(0, 2, 1, 3)
        kProj = kProj.reshaped(batch, lenK, heads, headDim).transposed(0, 2, 1, 3)
        vProj = vProj.reshaped(batch, lenK, heads, headDim).transposed(0, 2, 1, 3)

        let attn = MLXFast.scaledDotProductAttention(
            queries: qProj,
            keys: kProj,
            values: vProj,
            scale: 1.0 / Foundation.sqrt(Float(headDim)),
            mask: .none
        )
        let merged = attn.transposed(0, 2, 1, 3).reshaped(batch, lenQ, d)
        return outProj(merged)
    }
}

public final class ClefFeedForward: Module {
    @ModuleInfo(key: "fc1") public var fc1: Linear
    @ModuleInfo(key: "fc2") public var fc2: Linear

    public init(width: Int, feedforward: Int) {
        self._fc1.wrappedValue = Linear(width, feedforward)
        self._fc2.wrappedValue = Linear(feedforward, width)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        fc2(gelu(fc1(x)))
    }
}

public final class ClefEvidenceRoutingLayer: Module {
    @ModuleInfo(key: "query_norm") public var queryNorm: LayerNorm
    @ModuleInfo(key: "memory_norm") public var memoryNorm: LayerNorm
    @ModuleInfo(key: "attention") public var attention: ClefMultiheadAttention
    @ModuleInfo(key: "feedforward_norm") public var feedforwardNorm: LayerNorm
    @ModuleInfo(key: "feedforward") public var feedforward: ClefFeedForward

    public init(width: Int, heads: Int, feedforward: Int) {
        self._queryNorm.wrappedValue = LayerNorm(dimensions: width)
        self._memoryNorm.wrappedValue = LayerNorm(dimensions: width)
        self._attention.wrappedValue = ClefMultiheadAttention(width: width, heads: heads)
        self._feedforwardNorm.wrappedValue = LayerNorm(dimensions: width)
        self._feedforward.wrappedValue = ClefFeedForward(width: width, feedforward: feedforward)
        super.init()
    }

    public func callAsFunction(queries: MLXArray, memory: MLXArray) -> MLXArray {
        let normMem = memoryNorm(memory)
        let routed = queries + attention(queryNorm(queries), normMem, normMem)
        return routed + feedforward(feedforwardNorm(routed))
    }
}

public final class ClefTransformerDecoderLayer: Module {
    @ModuleInfo(key: "self_attn") public var selfAttn: ClefMultiheadAttention
    @ModuleInfo(key: "multihead_attn") public var multiheadAttn: ClefMultiheadAttention
    @ModuleInfo(key: "linear1") public var linear1: Linear
    @ModuleInfo(key: "linear2") public var linear2: Linear
    @ModuleInfo(key: "norm1") public var norm1: LayerNorm
    @ModuleInfo(key: "norm2") public var norm2: LayerNorm
    @ModuleInfo(key: "norm3") public var norm3: LayerNorm

    public init(width: Int, heads: Int, feedforward: Int) {
        self._selfAttn.wrappedValue = ClefMultiheadAttention(width: width, heads: heads)
        self._multiheadAttn.wrappedValue = ClefMultiheadAttention(width: width, heads: heads)
        self._linear1.wrappedValue = Linear(width, feedforward)
        self._linear2.wrappedValue = Linear(feedforward, width)
        self._norm1.wrappedValue = LayerNorm(dimensions: width)
        self._norm2.wrappedValue = LayerNorm(dimensions: width)
        self._norm3.wrappedValue = LayerNorm(dimensions: width)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray, memory: MLXArray) -> MLXArray {
        let h = norm1(x)
        var out = x + selfAttn(h, h, h)
        out = out + multiheadAttn(norm2(out), memory, memory)
        return out + linear2(gelu(linear1(norm3(out))))
    }
}

// MARK: - JointSchemaHead

private func l2Normalize(_ x: MLXArray, eps: Float = 1e-12) -> MLXArray {
    let x32 = x.asType(.float32)
    let normVal = MLX.sqrt(MLX.sum(x32 * x32, axis: -1, keepDims: true))
    return (x32 / MLX.maximum(normVal, MLXArray(eps))).asType(x.dtype)
}

public final class JointSchemaHead: Module {
    public let config: JointSchemaHeadConfiguration

    @ModuleInfo(key: "hidden_norm") public var hiddenNorm: LayerNorm
    @ModuleInfo(key: "memory_projection") public var memoryProjection: Linear
    @ModuleInfo(key: "question_projection") public var questionProjection: Linear
    @ModuleInfo(key: "option_question_projection") public var optionQuestionProjection: Linear
    @ModuleInfo(key: "global_projection") public var globalProjection: Linear
    @ModuleInfo(key: "option_context_projection") public var optionContextProjection: Linear
    @ModuleInfo(key: "option_lexical_projection") public var optionLexicalProjection: Linear
    @ModuleInfo(key: "type_embedding") public var typeEmbedding: Embedding
    @ModuleInfo(key: "evidence_layers") public var evidenceLayers: [ClefEvidenceRoutingLayer]
    @ModuleInfo(key: "option_summary_norm") public var optionSummaryNorm: LayerNorm
    @ModuleInfo(key: "layers") public var layers: [ClefTransformerDecoderLayer]
    @ModuleInfo(key: "field_norm") public var fieldNorm: LayerNorm
    @ModuleInfo(key: "option_norm") public var optionNorm: LayerNorm
    @ModuleInfo(key: "scorer1") public var scorer1: Linear
    @ModuleInfo(key: "scorer2") public var scorer2: Linear

    @ParameterInfo(key: "prior_logit_scale") public var priorLogitScale: MLXArray
    @ParameterInfo(key: "joint_logit_scale") public var jointLogitScale: MLXArray
    @ParameterInfo(key: "residual_gate") public var residualGate: MLXArray

    public init(_ config: JointSchemaHeadConfiguration) {
        self.config = config
        let h = config.hiddenSize
        let w = config.width
        let ff = config.feedforward
        let heads = config.heads

        self._hiddenNorm.wrappedValue = LayerNorm(dimensions: h)
        self._memoryProjection.wrappedValue = Linear(h, w, bias: false)
        self._questionProjection.wrappedValue = Linear(h, w, bias: false)
        self._optionQuestionProjection.wrappedValue = Linear(h, w, bias: false)
        self._globalProjection.wrappedValue = Linear(h, w, bias: false)
        self._optionContextProjection.wrappedValue = Linear(h, w, bias: false)
        self._optionLexicalProjection.wrappedValue = Linear(h, w, bias: false)
        self._typeEmbedding.wrappedValue = Embedding(embeddingCount: 3, dimensions: w)
        self._evidenceLayers.wrappedValue = (0 ..< config.routingLayers).map { _ in
            ClefEvidenceRoutingLayer(width: w, heads: heads, feedforward: ff)
        }
        self._optionSummaryNorm.wrappedValue = LayerNorm(dimensions: w)
        self._layers.wrappedValue = (0 ..< config.layers).map { _ in
            ClefTransformerDecoderLayer(width: w, heads: heads, feedforward: ff)
        }
        self._fieldNorm.wrappedValue = LayerNorm(dimensions: w)
        self._optionNorm.wrappedValue = LayerNorm(dimensions: w)
        self._scorer1.wrappedValue = Linear(w * 4, w)
        self._scorer2.wrappedValue = Linear(w, 1)

        self._priorLogitScale.wrappedValue = MLXArray(Float(0))
        self._jointLogitScale.wrappedValue = MLXArray(Float(0))
        self._residualGate.wrappedValue = MLXArray(Float(0))

        super.init()
    }

    /// Remaps PyTorch `Sequential` weight keys from `joint_head.safetensors` to Swift module names.
    public static func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            let k = rawKey
                .replacingOccurrences(of: ".feedforward.0.", with: ".feedforward.fc1.")
                .replacingOccurrences(of: ".feedforward.3.", with: ".feedforward.fc2.")
                .replacingOccurrences(of: "residual_scorer.0.", with: "scorer1.")
                .replacingOccurrences(of: "residual_scorer.3.", with: "scorer2.")
            out[k] = value
        }
        return out
    }

    /// Forward pass matching `clef_mlx.JointSchemaHead.__call__`.
    /// - Parameters:
    ///   - hidden: Backbone final hidden states of shape `[L, H]`.
    ///   - inputIds: 1-D token IDs of shape `[L]`.
    ///   - record: Encoded question and option token spans.
    ///   - lexicalLookup: Returns `[n, H]` output-embedding rows for a 1-D slice of token IDs.
    /// - Returns: One `[n_options]` logit tensor per question in `record.questions`.
    public func callAsFunction(
        hidden: MLXArray,
        inputIds: MLXArray,
        record: EncodedRecord,
        lexicalLookup: (MLXArray) -> MLXArray
    ) -> [MLXArray] {
        let headDType = hiddenNorm.weight?.dtype ?? hidden.dtype
        let h = hiddenNorm(hidden.asType(headDType))
        let memory = memoryProjection(h).expandedDimensions(axis: 0)
        let globalVector = h[h.dim(0) - 1]
        let qs = record.questions

        let questionVectors = stacked(
            qs.map { q in
                h[q.questionSpan.lowerBound ..< q.questionSpan.upperBound].mean(axis: 0)
            }
        )
        let typeIds = MLXArray(qs.map { Int32($0.questionType) })

        var optionContexts: [MLXArray] = []
        var lexicalOptions: [MLXArray] = []
        var counts: [Int] = []
        optionContexts.reserveCapacity(qs.count)
        lexicalOptions.reserveCapacity(qs.count)
        counts.reserveCapacity(qs.count)

        for q in qs {
            let ctx = stacked(
                q.optionSpans.map { span in
                    h[span.lowerBound ..< span.upperBound].mean(axis: 0)
                }
            )
            let lex = stacked(
                q.optionSpans.map { span in
                    let slice = inputIds[span.lowerBound ..< span.upperBound]
                    return lexicalLookup(slice).asType(headDType).mean(axis: 0)
                }
            )
            optionContexts.append(ctx)
            lexicalOptions.append(lex)
            counts.append(q.optionSpans.count)
        }

        var optionQueries: [MLXArray] = []
        optionQueries.reserveCapacity(qs.count)
        for i in 0 ..< qs.count {
            let query =
                optionContextProjection(optionContexts[i])
                + optionLexicalProjection(lexicalOptions[i])
                + optionQuestionProjection(questionVectors[i]).expandedDimensions(axis: 0)
            optionQueries.append(query)
        }

        var routed = concatenated(optionQueries, axis: 0).expandedDimensions(axis: 0)
        for layer in evidenceLayers {
            routed = layer(queries: routed, memory: memory)
        }
        routed = routed[0]

        var splitOptions: [MLXArray] = []
        splitOptions.reserveCapacity(counts.count)
        var cursor = 0
        for count in counts {
            splitOptions.append(routed[cursor ..< (cursor + count)])
            cursor += count
        }

        let baseFields = questionProjection(questionVectors)
        var summaries: [MLXArray] = []
        summaries.reserveCapacity(qs.count)
        let invSqrtWidth = Float(1.0 / Foundation.sqrt(Double(config.width)))
        for i in 0 ..< qs.count {
            let field = baseFields[i]
            let options = splitOptions[i]
            let scores = matmul(options, field) * invSqrtWidth
            let weights = softmax(scores, axis: 0)
            summaries.append((weights.expandedDimensions(axis: -1) * options).sum(axis: 0))
        }

        var fields = (
            baseFields
            + optionSummaryNorm(stacked(summaries))
            + globalProjection(globalVector).expandedDimensions(axis: 0)
            + typeEmbedding(typeIds)
        ).expandedDimensions(axis: 0)

        for layer in layers {
            fields = layer(fields, memory: memory)
        }
        let finalFields = fieldNorm(fields[0])

        let log100 = MLXArray(Float(Foundation.log(100.0))).asType(headDType)
        let priorScale = exp(minimum(priorLogitScale, log100))
        let jointScale = exp(minimum(jointLogitScale, log100))
        let gate = sigmoid(residualGate)

        var logits: [MLXArray] = []
        logits.reserveCapacity(qs.count)
        for i in 0 ..< qs.count {
            let field = finalFields[i]
            let lexical = lexicalOptions[i]
            let routedOpts = splitOptions[i]

            let anchor = l2Normalize(questionVectors[i] + globalVector)
            let prior = priorScale * matmul(l2Normalize(lexical), anchor)

            let options = optionNorm(routedOpts)
            let rf = broadcast(field.expandedDimensions(axis: 0), to: options.shape)

            let rf32 = rf.asType(.float32)
            let opt32 = options.asType(.float32)
            let dot = sum(rf32 * opt32, axis: -1)
            let rfNorm = MLX.sqrt(sum(rf32 * rf32, axis: -1))
            let optNorm = MLX.sqrt(sum(opt32 * opt32, axis: -1))
            let cosine = (dot / MLX.maximum(rfNorm * optNorm, MLXArray(Float(1e-8)))).asType(headDType)

            let feats = concatenated([rf, options, rf * options, abs(rf - options)], axis: -1)
            let residual = scorer2(gelu(scorer1(feats)))[0..., 0]
            logits.append(prior + gate * (jointScale * cosine + residual))
        }

        return logits
    }
}
