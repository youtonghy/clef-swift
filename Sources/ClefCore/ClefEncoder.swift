import Foundation
import Tokenizers

/// Minimal tokenization interface so `ClefEncoder` can be tested without a full tokenizer file.
public protocol TextTokenizing {
    func encodeWithoutSpecialTokens(_ text: String) -> [Int]
}

public struct HuggingFaceTextTokenizer: TextTokenizing {
    public let tokenizer: any Tokenizer

    public init(_ tokenizer: any Tokenizer) {
        self.tokenizer = tokenizer
    }

    public func encodeWithoutSpecialTokens(_ text: String) -> [Int] {
        tokenizer.encode(text: text, addSpecialTokens: false)
    }
}

/// Exact Swift port of `clef_mlx.encode_record` (text-only path).
public enum ClefEncoder {
    public static let systemPrompt =
        "Read the complete state and schema. Decide every field jointly. Each answer "
        + "must be exactly one of that field's allowed options."

    public static let prefixText =
        "<|im_start|>system\n\(systemPrompt)<|im_end|>\n<|im_start|>user\nSTATE:\n"

    public static let suffixText =
        "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:"

    public static func encodeRecord(
        tokenizer: some TextTokenizing,
        request: ClefRequest,
        maxLength: Int = 16384,
        maxStateTokens: Int? = nil,
        truncate: Bool = true
    ) throws -> EncodedRecord {
        guard !request.questions.isEmpty else {
            throw ClefError.invalidRequest("At least one question is required")
        }

        var schemaIds = tokenizer.encodeWithoutSpecialTokens("\n\nSCHEMA FIELDS:\n")
        var questions: [EncodedQuestion] = []
        questions.reserveCapacity(request.questions.count)

        for (qi, question) in request.questions.enumerated() {
            schemaIds.append(
                contentsOf: tokenizer.encodeWithoutSpecialTokens(
                    "\nFIELD \(qi + 1)\nID: \(question.id)\nTYPE: \(question.type.rawValue)\nINSTRUCTION: "
                )
            )
            let qStart = schemaIds.count
            let instructionValue: JSONValue
            if let inst = question.instructions, inst.isTruthyLikePython {
                instructionValue = inst
            } else {
                instructionValue = .string(question.id)
            }
            schemaIds.append(
                contentsOf: tokenizer.encodeWithoutSpecialTokens(instructionValue.renderClefString())
            )
            let qEnd = schemaIds.count
            schemaIds.append(contentsOf: tokenizer.encodeWithoutSpecialTokens("\nALLOWED OPTIONS:\n"))

            let resolvedOptions = try question.resolvedOptions()
            var optionSpans: [Range<Int>] = []
            var optionIds: [String] = []
            optionSpans.reserveCapacity(resolvedOptions.count)
            optionIds.reserveCapacity(resolvedOptions.count)

            for (oi, option) in resolvedOptions.enumerated() {
                schemaIds.append(contentsOf: tokenizer.encodeWithoutSpecialTokens("OPTION \(oi + 1): "))
                let oStart = schemaIds.count
                var semanticsPairs: [(String, JSONValue)] = [("option_id", .string(option.id))]
                if let desc = option.description {
                    semanticsPairs.append(("description", desc))
                }
                let semanticsJSON = JSONValue.object(semanticsPairs).renderClefString()
                schemaIds.append(contentsOf: tokenizer.encodeWithoutSpecialTokens(semanticsJSON))
                optionSpans.append(oStart ..< schemaIds.count)
                optionIds.append(option.id)
                schemaIds.append(contentsOf: tokenizer.encodeWithoutSpecialTokens("\n"))
            }

            schemaIds.append(contentsOf: tokenizer.encodeWithoutSpecialTokens("END FIELD\n"))
            questions.append(
                EncodedQuestion(
                    questionId: question.id,
                    questionType: question.type.typeId,
                    questionSpan: qStart ..< qEnd,
                    optionSpans: optionSpans,
                    optionIds: optionIds
                )
            )
        }

        let prefixIds = tokenizer.encodeWithoutSpecialTokens(prefixText)
        let suffixIds = tokenizer.encodeWithoutSpecialTokens(suffixText)
        var stateIds = tokenizer.encodeWithoutSpecialTokens(request.state.renderClefString())
        if let maxStateTokens, stateIds.count > maxStateTokens {
            stateIds = Array(stateIds.prefix(maxStateTokens))
        }

        let fixed = prefixIds.count + schemaIds.count + suffixIds.count
        if fixed > maxLength {
            throw ClefError.contextTooLong(
                "schema requires \(fixed) tokens before state; maximum is \(maxLength)"
            )
        }
        if !truncate && fixed + stateIds.count > maxLength {
            throw ClefError.contextTooLong(
                "request needs \(fixed + stateIds.count) tokens; maximum is \(maxLength)"
            )
        }
        if stateIds.count > maxLength - fixed {
            stateIds = Array(stateIds.prefix(maxLength - fixed))
        }

        let offset = prefixIds.count + stateIds.count
        let shiftedQuestions = questions.map { q in
            EncodedQuestion(
                questionId: q.questionId,
                questionType: q.questionType,
                questionSpan: (q.questionSpan.lowerBound + offset) ..< (q.questionSpan.upperBound + offset),
                optionSpans: q.optionSpans.map { ($0.lowerBound + offset) ..< ($0.upperBound + offset) },
                optionIds: q.optionIds
            )
        }

        var inputIds: [Int] = []
        inputIds.reserveCapacity(prefixIds.count + stateIds.count + schemaIds.count + suffixIds.count)
        inputIds.append(contentsOf: prefixIds)
        inputIds.append(contentsOf: stateIds)
        inputIds.append(contentsOf: schemaIds)
        inputIds.append(contentsOf: suffixIds)

        return EncodedRecord(inputIds: inputIds, questions: shiftedQuestions)
    }
}
