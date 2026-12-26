import Foundation
import MLX
import MLXLLM
import MLXNN
import Testing
@testable import ClefMLX

private struct ByteTokenizer: TextTokenizing {
    func encodeWithoutSpecialTokens(_ text: String) -> [Int] {
        text.utf8.map(Int.init)
    }
}

@Suite("ClefMLX Unit Tests")
struct ClefMLXTests {
    @Test("Canonical JSON rendering matches Python json.dumps(ensure_ascii=False, separators=(',',':'), sort_keys=True)")
    func canonicalJSONRendering() throws {
        let raw = #"{"b":"中文/path","a":1,"c":{"z":true,"m":[1,2,null]}}"#
        let parsed = try JSONValue.parse(raw)
        #expect(parsed.renderClefString() == #"{"a":1,"b":"中文/path","c":{"m":[1,2,null],"z":true}}"#)
        // String values must be returned verbatim (unquoted), matching clef_mlx.render
        #expect(JSONValue.string("hello world").renderClefString() == "hello world")
    }

    @Test("Ordered JSON parser preserves question insertion order")
    func requestPreservesQuestionOrder() throws {
        let json = """
        {
          "model": "clef-flash-4bit",
          "state": "test state",
          "questions": {
            "zebra": {"type": "noul"},
            "alpha": {"type": "choice", "criteria": {"b": "B desc", "a": "A desc"}},
            "middle": {"type": "score", "criteria": ["low", "high"]}
          }
        }
        """
        let req = try ClefRequest.parse(jsonData: Data(json.utf8))
        #expect(req.questions.map(\.id) == ["zebra", "alpha", "middle"])
        // Choice options must be sorted lexicographically by key
        let choiceOpts = try req.questions[1].resolvedOptions()
        #expect(choiceOpts.map(\.id) == ["a", "b"])
        // Noul options must be ["true", "false"]
        let noulOpts = try req.questions[0].resolvedOptions()
        #expect(noulOpts.map(\.id) == ["true", "false"])
        // Score options must be ["0", "1"]
        let scoreOpts = try req.questions[2].resolvedOptions()
        #expect(scoreOpts.map(\.id) == ["0", "1"])
    }

    @Test("Encoder produces valid non-empty spans and truncates state cleanly")
    func encodeRecordSpansAndTruncation() throws {
        let req = ClefRequest(
            state: String(repeating: "x", count: 500),
            questions: [
                ClefQuestion(id: "urgent", type: .noul, instructions: "Is it urgent?"),
                ClefQuestion(
                    id: "route",
                    type: .choice,
                    instructions: "Which route?",
                    criteria: .map([("b", .string("Beta")), ("a", .string("Alpha"))])
                ),
            ]
        )

        let tok = ByteTokenizer()
        let encoded = try ClefEncoder.encodeRecord(tokenizer: tok, request: req, maxLength: 850, truncate: true)
        #expect(encoded.inputIds.count == 850)
        #expect(encoded.questions.count == 2)

        for q in encoded.questions {
            #expect(q.questionSpan.lowerBound < q.questionSpan.upperBound)
            #expect(q.questionSpan.upperBound <= encoded.inputIds.count)
            for span in q.optionSpans {
                #expect(span.lowerBound < span.upperBound)
                #expect(span.upperBound <= encoded.inputIds.count)
            }
        }

        // Verify strict no-truncate mode throws contextTooLong
        #expect(throws: ClefError.self) {
            _ = try ClefEncoder.encodeRecord(tokenizer: tok, request: req, maxLength: 850, truncate: false)
        }
    }

    @Test("JointSchemaHead key sanitization matches PyTorch Sequential checkpoint keys")
    func headSanitization() {
        let dummy = MLXArray.zeros([4, 4])
        let raw: [String: MLXArray] = [
            "evidence_layers.0.feedforward.0.weight": dummy,
            "evidence_layers.0.feedforward.3.bias": dummy,
            "residual_scorer.0.weight": dummy,
            "residual_scorer.3.bias": dummy,
            "hidden_norm.weight": dummy,
        ]
        let clean = JointSchemaHead.sanitize(weights: raw)
        #expect(clean["evidence_layers.0.feedforward.fc1.weight"] != nil)
        #expect(clean["evidence_layers.0.feedforward.fc2.bias"] != nil)
        #expect(clean["scorer1.weight"] != nil)
        #expect(clean["scorer2.bias"] != nil)
        #expect(clean["hidden_norm.weight"] != nil)
    }

    @Test("JointSchemaHead forward pass executes cleanly in FP16 and BF16")
    func jointSchemaHeadForwardPass() throws {
        let cfg = JointSchemaHeadConfiguration(
            hiddenSize: 64,
            width: 32,
            routingLayers: 1,
            layers: 1,
            heads: 4,
            feedforward: 64
        )
        let req = ClefRequest(
            state: "checkout failed",
            questions: [
                ClefQuestion(id: "ok", type: .noul, instructions: "Is it ok?"),
                ClefQuestion(
                    id: "team",
                    type: .choice,
                    instructions: "Team?",
                    criteria: .map([("eng", .string("Eng")), ("ops", .string("Ops")), ("sales", .string("Sales"))])
                ),
            ]
        )
        let encoded = try ClefEncoder.encodeRecord(tokenizer: ByteTokenizer(), request: req)
        let seqLen = encoded.inputIds.count

        for dtype in [DType.float16, DType.bfloat16] {
            let head = JointSchemaHead(cfg)
            let castedParams = head.parameters().mapValues { $0.asType(dtype) }
            try head.update(parameters: castedParams, verify: [.all])

            let hidden = MLXRandom.normal([seqLen, cfg.hiddenSize]).asType(dtype)
            let ids = MLXArray(encoded.inputIds.map(Int32.init))
            let fakeVocab = MLXRandom.normal([256, cfg.hiddenSize]).asType(dtype)

            let logits = head(hidden: hidden, inputIds: ids, record: encoded) { slice in
                fakeVocab[slice]
            }
            eval(logits)

            #expect(logits.count == 2)
            #expect(logits[0].shape == [2])
            #expect(logits[1].shape == [3])

            let p0 = softmax(logits[0].asType(.float32)).asArray(Float.self)
            #expect(abs(p0.reduce(0, +) - 1.0) < 1e-4)
        }
    }

    @Test("SystemOne answer formatting for noul, choice, and score")
    func systemOneAnswerFormatting() {
        let noulQ = ClefQuestion(id: "q1", type: .noul)
        let noulAns = makeSystemOneAnswer(question: noulQ, probabilities: [("true", 0.87654), ("false", 0.12346)])
        #expect(noulAns == .noul(0.8765))

        let choiceQ = ClefQuestion(
            id: "q2",
            type: .choice,
            criteria: .map([("billing", .string("Billing")), ("tech", .string("Tech"))])
        )
        let choiceAns = makeSystemOneAnswer(question: choiceQ, probabilities: [("billing", 0.15), ("tech", 0.85)])
        if case .choice(let c, let conf, _) = choiceAns {
            #expect(c == "tech")
            #expect(conf == 0.85)
        } else {
            Issue.record("Expected choice answer")
        }

        let scoreQ = ClefQuestion(
            id: "q3",
            type: .score,
            criteria: .list([.string("low"), .string("mid"), .string("high")])
        )
        let scoreAns = makeSystemOneAnswer(question: scoreQ, probabilities: [("0", 0.1), ("1", 0.2), ("2", 0.7)])
        if case .score(let s, let conf, _, _) = scoreAns {
            #expect(abs(s - 1.6) < 1e-4)
            #expect(conf == 0.7)
        } else {
            Issue.record("Expected score answer")
        }
    }

    @Test("Mini Qwen35Model with HiddenPassThroughLinear and quantized lexical lookup")
    func miniQwen35EndToEnd() throws {
        let cfgJSON = """
        {
          "model_type": "qwen3_5",
          "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 128,
            "num_hidden_layers": 4,
            "intermediate_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 4,
            "vocab_size": 256,
            "tie_word_embeddings": false,
            "rms_norm_eps": 1e-6,
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000
          }
        }
        """
        let cfg = try JSONDecoder().decode(Qwen35Configuration.self, from: Data(cfgJSON.utf8))
        let backbone = Qwen35Model(cfg)
        quantize(model: backbone, groupSize: 64, bits: 4, mode: .affine)
        try backbone.prepare()

        let leaves = Dictionary(uniqueKeysWithValues: backbone.leafModules().flattened())
        let realLMHead = try #require(leaves["language_model.lm_head"])
        #expect(realLMHead is QuantizedLinear)

        let lexical = LexicalLookupTable(realLMHead)
        try backbone.update(
            modules: ModuleChildren.unflattened([("language_model.lm_head", HiddenPassThroughLinear())]),
            verify: [.noUnusedKeys]
        )

        let headCfg = JointSchemaHeadConfiguration(
            hiddenSize: 128, width: 64, routingLayers: 1, layers: 1, heads: 4, feedforward: 128
        )
        let head = JointSchemaHead(headCfg)

        let req = ClefRequest(
            state: "drop table prod",
            questions: [ClefQuestion(id: "safe", type: .noul, instructions: "Is this safe?")]
        )
        let encoded = try ClefEncoder.encodeRecord(tokenizer: ByteTokenizer(), request: req)
        let ids1D = MLXArray(encoded.inputIds.map(Int32.init))

        let hidden = backbone(ids1D.expandedDimensions(axis: 0), cache: nil)[0]
        #expect(hidden.shape == [encoded.inputIds.count, 128])

        let logits = head(hidden: hidden, inputIds: ids1D, record: encoded, lexicalLookup: lexical.lookup)
        eval(logits)
        #expect(logits.count == 1)
        #expect(logits[0].shape == [2])
    }
}
