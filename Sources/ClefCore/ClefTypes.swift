import Foundation

/// A JSON value that preserves object key insertion order and renders identically to
/// Python's `json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)`.
public enum JSONValue: Sendable, Equatable {
    case null
    case bool(Bool)
    case int(Int64)
    case double(Double)
    case string(String)
    case array([JSONValue])
    /// Ordered key-value pairs preserving insertion order (critical for `questions` order).
    case object([(String, JSONValue)])

    public static func == (lhs: JSONValue, rhs: JSONValue) -> Bool {
        switch (lhs, rhs) {
        case (.null, .null): return true
        case (.bool(let a), .bool(let b)): return a == b
        case (.int(let a), .int(let b)): return a == b
        case (.double(let a), .double(let b)): return a == b
        case (.string(let a), .string(let b)): return a == b
        case (.array(let a), .array(let b)): return a == b
        case (.object(let a), .object(let b)):
            guard a.count == b.count else { return false }
            return zip(a, b).allSatisfy { $0.0 == $1.0 && $0.1 == $1.1 }
        default:
            return false
        }
    }

    public var isTruthyLikePython: Bool {
        switch self {
        case .null: return false
        case .bool(let b): return b
        case .int(let i): return i != 0
        case .double(let d): return d != 0.0
        case .string(let s): return !s.isEmpty
        case .array(let a): return !a.isEmpty
        case .object(let o): return !o.isEmpty
        }
    }

    /// Mirrors `clef_mlx.render(value)`: strings are returned verbatim; all other values
    /// are serialized as compact, UTF-8, key-sorted JSON.
    public func renderClefString() -> String {
        if case .string(let s) = self {
            return s
        }
        return toCanonicalJSON()
    }

    /// Compact JSON matching `json.dumps(v, ensure_ascii=False, separators=(",", ":"), sort_keys=True)`.
    public func toCanonicalJSON() -> String {
        var out = ""
        writeJSON(into: &out, sortKeys: true)
        return out
    }

    /// Compact JSON preserving original object key order.
    public func toOrderedJSON() -> String {
        var out = ""
        writeJSON(into: &out, sortKeys: false)
        return out
    }

    private func writeJSON(into out: inout String, sortKeys: Bool) {
        switch self {
        case .null:
            out.append("null")
        case .bool(let b):
            out.append(b ? "true" : "false")
        case .int(let i):
            out.append(String(i))
        case .double(let d):
            if d.isFinite {
                // Match Python's repr(float): ensure whole numbers still include ".0"
                let s = String(d)
                out.append(s)
            } else if d.isNaN {
                out.append("NaN")
            } else {
                out.append(d > 0 ? "Infinity" : "-Infinity")
            }
        case .string(let s):
            Self.writeEscapedString(s, into: &out)
        case .array(let items):
            out.append("[")
            for (i, item) in items.enumerated() {
                if i > 0 { out.append(",") }
                item.writeJSON(into: &out, sortKeys: sortKeys)
            }
            out.append("]")
        case .object(let pairs):
            let ordered = sortKeys
                ? pairs.sorted { $0.0.unicodeScalars.lexicographicallyPrecedes($1.0.unicodeScalars) }
                : pairs
            out.append("{")
            for (i, pair) in ordered.enumerated() {
                if i > 0 { out.append(",") }
                Self.writeEscapedString(pair.0, into: &out)
                out.append(":")
                pair.1.writeJSON(into: &out, sortKeys: sortKeys)
            }
            out.append("}")
        }
    }

    private static func writeEscapedString(_ s: String, into out: inout String) {
        out.append("\"")
        for scalar in s.unicodeScalars {
            switch scalar.value {
            case 0x22: out.append("\\\"")
            case 0x5C: out.append("\\\\")
            case 0x08: out.append("\\b")
            case 0x0C: out.append("\\f")
            case 0x0A: out.append("\\n")
            case 0x0D: out.append("\\r")
            case 0x09: out.append("\\t")
            case 0x00 ..< 0x20:
                let hex = String(scalar.value, radix: 16, uppercase: false)
                out.append("\\u")
                out.append(String(repeating: "0", count: max(0, 4 - hex.count)))
                out.append(hex)
            default:
                out.unicodeScalars.append(scalar)
            }
        }
        out.append("\"")
    }
}

// MARK: - Order-preserving JSON parser

public enum JSONParseError: Error, LocalizedError, Sendable {
    case unexpectedEnd
    case unexpectedCharacter(Character, Int)
    case invalidEscape(Int)
    case invalidNumber(String)
    case trailingGarbage(Int)

    public var errorDescription: String? {
        switch self {
        case .unexpectedEnd: return "Unexpected end of JSON input"
        case .unexpectedCharacter(let c, let pos): return "Unexpected character '\(c)' at byte \(pos)"
        case .invalidEscape(let pos): return "Invalid escape sequence at byte \(pos)"
        case .invalidNumber(let s): return "Invalid number '\(s)'"
        case .trailingGarbage(let pos): return "Trailing content after JSON value at byte \(pos)"
        }
    }
}

public extension JSONValue {
    static func parse(_ data: Data) throws -> JSONValue {
        guard let text = String(data: data, encoding: .utf8) else {
            throw JSONParseError.unexpectedEnd
        }
        return try parse(text)
    }

    static func parse(_ text: String) throws -> JSONValue {
        var parser = OrderedJSONParser(text)
        let value = try parser.parseValue()
        parser.skipWhitespace()
        if !parser.isAtEnd {
            throw JSONParseError.trailingGarbage(parser.offset)
        }
        return value
    }
}

private struct OrderedJSONParser {
    let bytes: [UInt8]
    var offset: Int = 0

    init(_ text: String) {
        self.bytes = Array(text.utf8)
    }

    var isAtEnd: Bool { offset >= bytes.count }

    mutating func skipWhitespace() {
        while offset < bytes.count {
            switch bytes[offset] {
            case 0x20, 0x09, 0x0A, 0x0D:
                offset += 1
            default:
                return
            }
        }
    }

    mutating func parseValue() throws -> JSONValue {
        skipWhitespace()
        guard offset < bytes.count else { throw JSONParseError.unexpectedEnd }
        switch bytes[offset] {
        case 0x7B: return try parseObject()  // {
        case 0x5B: return try parseArray()   // [
        case 0x22: return .string(try parseString())  // "
        case 0x74: return try parseLiteral("true", .bool(true))
        case 0x66: return try parseLiteral("false", .bool(false))
        case 0x6E: return try parseLiteral("null", .null)
        case 0x2D, 0x30 ... 0x39: return try parseNumber()
        default:
            throw JSONParseError.unexpectedCharacter(Character(UnicodeScalar(bytes[offset])), offset)
        }
    }

    private mutating func parseLiteral(_ literal: String, _ value: JSONValue) throws -> JSONValue {
        let target = Array(literal.utf8)
        guard offset + target.count <= bytes.count else { throw JSONParseError.unexpectedEnd }
        for i in 0 ..< target.count {
            if bytes[offset + i] != target[i] {
                throw JSONParseError.unexpectedCharacter(
                    Character(UnicodeScalar(bytes[offset + i])), offset + i)
            }
        }
        offset += target.count
        return value
    }

    private mutating func parseObject() throws -> JSONValue {
        offset += 1 // '{'
        skipWhitespace()
        var pairs: [(String, JSONValue)] = []
        if offset < bytes.count, bytes[offset] == 0x7D {
            offset += 1
            return .object(pairs)
        }
        while true {
            skipWhitespace()
            guard offset < bytes.count, bytes[offset] == 0x22 else {
                throw offset < bytes.count
                    ? JSONParseError.unexpectedCharacter(Character(UnicodeScalar(bytes[offset])), offset)
                    : JSONParseError.unexpectedEnd
            }
            let key = try parseString()
            skipWhitespace()
            guard offset < bytes.count, bytes[offset] == 0x3A else { // ':'
                throw offset < bytes.count
                    ? JSONParseError.unexpectedCharacter(Character(UnicodeScalar(bytes[offset])), offset)
                    : JSONParseError.unexpectedEnd
            }
            offset += 1
            let val = try parseValue()
            // Match Python dict duplicate-key behavior (update in-place if key exists)
            if let idx = pairs.firstIndex(where: { $0.0 == key }) {
                pairs[idx].1 = val
            } else {
                pairs.append((key, val))
            }
            skipWhitespace()
            guard offset < bytes.count else { throw JSONParseError.unexpectedEnd }
            if bytes[offset] == 0x7D { // '}'
                offset += 1
                return .object(pairs)
            } else if bytes[offset] == 0x2C { // ','
                offset += 1
            } else {
                throw JSONParseError.unexpectedCharacter(Character(UnicodeScalar(bytes[offset])), offset)
            }
        }
    }

    private mutating func parseArray() throws -> JSONValue {
        offset += 1 // '['
        skipWhitespace()
        var items: [JSONValue] = []
        if offset < bytes.count, bytes[offset] == 0x5D {
            offset += 1
            return .array(items)
        }
        while true {
            items.append(try parseValue())
            skipWhitespace()
            guard offset < bytes.count else { throw JSONParseError.unexpectedEnd }
            if bytes[offset] == 0x5D { // ']'
                offset += 1
                return .array(items)
            } else if bytes[offset] == 0x2C { // ','
                offset += 1
            } else {
                throw JSONParseError.unexpectedCharacter(Character(UnicodeScalar(bytes[offset])), offset)
            }
        }
    }

    private mutating func parseString() throws -> String {
        offset += 1 // opening '"'
        var rawBytes: [UInt8] = []
        while offset < bytes.count {
            let b = bytes[offset]
            if b == 0x22 { // closing '"'
                offset += 1
                return String(decoding: rawBytes, as: UTF8.self)
            } else if b == 0x5C { // '\'
                offset += 1
                guard offset < bytes.count else { throw JSONParseError.unexpectedEnd }
                let esc = bytes[offset]
                offset += 1
                switch esc {
                case 0x22: rawBytes.append(0x22)
                case 0x5C: rawBytes.append(0x5C)
                case 0x2F: rawBytes.append(0x2F)
                case 0x62: rawBytes.append(0x08)
                case 0x66: rawBytes.append(0x0C)
                case 0x6E: rawBytes.append(0x0A)
                case 0x72: rawBytes.append(0x0D)
                case 0x74: rawBytes.append(0x09)
                case 0x75:
                    let codeUnit = try parseHex4()
                    if (0xD800 ... 0xDBFF).contains(codeUnit) {
                        guard offset + 2 <= bytes.count,
                              bytes[offset] == 0x5C, bytes[offset + 1] == 0x75
                        else { throw JSONParseError.invalidEscape(offset) }
                        offset += 2
                        let low = try parseHex4()
                        guard (0xDC00 ... 0xDFFF).contains(low) else {
                            throw JSONParseError.invalidEscape(offset)
                        }
                        let scalarValue = 0x10000 + ((UInt32(codeUnit) - 0xD800) << 10) + (UInt32(low) - 0xDC00)
                        guard let scalar = UnicodeScalar(scalarValue) else {
                            throw JSONParseError.invalidEscape(offset)
                        }
                        rawBytes.append(contentsOf: String(scalar).utf8)
                    } else if let scalar = UnicodeScalar(codeUnit) {
                        rawBytes.append(contentsOf: String(scalar).utf8)
                    } else {
                        throw JSONParseError.invalidEscape(offset)
                    }
                default:
                    throw JSONParseError.invalidEscape(offset - 1)
                }
            } else {
                rawBytes.append(b)
                offset += 1
            }
        }
        throw JSONParseError.unexpectedEnd
    }

    private mutating func parseHex4() throws -> UInt16 {
        guard offset + 4 <= bytes.count else { throw JSONParseError.unexpectedEnd }
        var val: UInt16 = 0
        for _ in 0 ..< 4 {
            let b = bytes[offset]
            offset += 1
            val <<= 4
            switch b {
            case 0x30 ... 0x39: val |= UInt16(b - 0x30)
            case 0x41 ... 0x46: val |= UInt16(b - 0x41 + 10)
            case 0x61 ... 0x66: val |= UInt16(b - 0x61 + 10)
            default: throw JSONParseError.invalidEscape(offset - 1)
            }
        }
        return val
    }

    private mutating func parseNumber() throws -> JSONValue {
        let start = offset
        var isFloat = false
        if bytes[offset] == 0x2D { offset += 1 }
        while offset < bytes.count, (0x30 ... 0x39).contains(bytes[offset]) { offset += 1 }
        if offset < bytes.count, bytes[offset] == 0x2E {
            isFloat = true
            offset += 1
            while offset < bytes.count, (0x30 ... 0x39).contains(bytes[offset]) { offset += 1 }
        }
        if offset < bytes.count, bytes[offset] == 0x65 || bytes[offset] == 0x45 {
            isFloat = true
            offset += 1
            if offset < bytes.count, bytes[offset] == 0x2B || bytes[offset] == 0x2D { offset += 1 }
            while offset < bytes.count, (0x30 ... 0x39).contains(bytes[offset]) { offset += 1 }
        }
        let s = String(decoding: bytes[start ..< offset], as: UTF8.self)
        if !isFloat, let i = Int64(s) {
            return .int(i)
        }
        if let d = Double(s) {
            return .double(d)
        }
        throw JSONParseError.invalidNumber(s)
    }
}

// MARK: - Clef Request & Response Models

public enum ClefQuestionType: String, Codable, Sendable {
    case noul
    case choice
    case score

    public var typeId: Int {
        switch self {
        case .noul: return 0
        case .choice: return 1
        case .score: return 2
        }
    }
}

public enum ClefCriteria: Sendable, Equatable {
    case map([(String, JSONValue)])
    case list([JSONValue])

    public static func == (lhs: ClefCriteria, rhs: ClefCriteria) -> Bool {
        switch (lhs, rhs) {
        case (.map(let a), .map(let b)):
            return a.count == b.count && zip(a, b).allSatisfy { $0.0 == $1.0 && $0.1 == $1.1 }
        case (.list(let a), .list(let b)):
            return a == b
        default:
            return false
        }
    }
}

public struct ClefQuestion: Sendable, Equatable {
    public let id: String
    public let type: ClefQuestionType
    public let instructions: JSONValue?
    public let criteria: ClefCriteria?

    public init(
        id: String,
        type: ClefQuestionType,
        instructions: JSONValue? = nil,
        criteria: ClefCriteria? = nil
    ) {
        self.id = id
        self.type = type
        self.instructions = instructions
        self.criteria = criteria
    }

    public init(
        id: String,
        type: ClefQuestionType,
        instructions: String?,
        criteria: ClefCriteria? = nil
    ) {
        self.id = id
        self.type = type
        self.instructions = instructions.map { .string($0) }
        self.criteria = criteria
    }

    /// Mirrors `clef_mlx.question_options(question)`.
    public func resolvedOptions() throws -> [(id: String, description: JSONValue?)] {
        switch type {
        case .noul:
            var trueDesc: JSONValue? = .string("The proposition is true or the answer is yes.")
            var falseDesc: JSONValue? = .string("The proposition is false or the answer is no.")
            if case .map(let pairs) = criteria {
                for (k, v) in pairs {
                    if k == "true" { trueDesc = v == .null ? nil : v }
                    if k == "false" { falseDesc = v == .null ? nil : v }
                }
            }
            return [("true", trueDesc), ("false", falseDesc)]

        case .choice:
            guard case .map(let pairs) = criteria, !pairs.isEmpty else {
                throw ClefError.invalidRequest("\(id): choice criteria must be a non-empty object")
            }
            let sorted = pairs.sorted {
                $0.0.unicodeScalars.lexicographicallyPrecedes($1.0.unicodeScalars)
            }
            return sorted.map { ($0.0, $0.1 == .null ? nil : $0.1) }

        case .score:
            guard case .list(let items) = criteria, !items.isEmpty else {
                throw ClefError.invalidRequest("\(id): score criteria must be a non-empty array")
            }
            return items.enumerated().map { (String($0.offset), $0.element == .null ? nil : $0.element) }
        }
    }
}

public struct ClefRequest: Sendable, Equatable {
    public let model: String
    public let state: JSONValue
    public let questions: [ClefQuestion]

    public init(model: String = "clef-flash", state: JSONValue, questions: [ClefQuestion]) {
        self.model = model
        self.state = state
        self.questions = questions
    }

    public init(model: String = "clef-flash", state: String, questions: [ClefQuestion]) {
        self.model = model
        self.state = .string(state)
        self.questions = questions
    }

    /// Parse a `/v1/systemone` request JSON preserving exact question order.
    public static func parse(jsonData: Data, defaultModel: String = "clef-flash") throws -> ClefRequest {
        let root = try JSONValue.parse(jsonData)
        guard case .object(let fields) = root else {
            throw ClefError.invalidRequest("Request body must be a JSON object")
        }
        let lookup = Dictionary(uniqueKeysWithValues: fields)

        let modelName: String
        if case .string(let m) = lookup["model"] {
            modelName = m
        } else {
            modelName = defaultModel
        }

        guard let state = lookup["state"] else {
            throw ClefError.invalidRequest("Missing required field 'state'")
        }

        guard case .object(let qPairs) = lookup["questions"], !qPairs.isEmpty else {
            throw ClefError.invalidRequest("Field 'questions' must be a non-empty JSON object")
        }

        var questions: [ClefQuestion] = []
        questions.reserveCapacity(qPairs.count)
        for (qid, qVal) in qPairs {
            guard case .object(let qFields) = qVal else {
                throw ClefError.invalidRequest("\(qid): question must be a JSON object")
            }
            let qMap = Dictionary(uniqueKeysWithValues: qFields)
            guard case .string(let typeStr) = qMap["type"],
                  let qType = ClefQuestionType(rawValue: typeStr)
            else {
                throw ClefError.invalidRequest("\(qid): type must be noul, choice, or score")
            }

            let instructions = qMap["instructions"]
            let criteria: ClefCriteria?
            if let critVal = qMap["criteria"], critVal != .null {
                switch critVal {
                case .object(let pairs):
                    criteria = .map(pairs)
                case .array(let items):
                    criteria = .list(items)
                default:
                    throw ClefError.invalidRequest("\(qid): criteria must be an object or array")
                }
            } else {
                criteria = nil
            }

            let question = ClefQuestion(
                id: qid,
                type: qType,
                instructions: instructions,
                criteria: criteria
            )
            // Validate options eagerly
            _ = try question.resolvedOptions()
            questions.append(question)
        }

        return ClefRequest(model: modelName, state: state, questions: questions)
    }
}

public enum ClefAnswer: Sendable, Equatable {
    case noul(Double)
    case choice(choice: String, confidence: Double, probabilities: [(String, Double)])
    case score(score: Double, confidence: Double, legend: [(String, JSONValue)], probabilities: [(String, Double)])

    public static func == (lhs: ClefAnswer, rhs: ClefAnswer) -> Bool {
        switch (lhs, rhs) {
        case (.noul(let a), .noul(let b)):
            return a == b
        case (.choice(let c1, let f1, let p1), .choice(let c2, let f2, let p2)):
            return c1 == c2 && f1 == f2 && p1.count == p2.count
                && zip(p1, p2).allSatisfy { $0.0 == $1.0 && $0.1 == $1.1 }
        case (.score(let s1, let f1, let l1, let p1), .score(let s2, let f2, let l2, let p2)):
            return s1 == s2 && f1 == f2
                && l1.count == l2.count && zip(l1, l2).allSatisfy { $0.0 == $1.0 && $0.1 == $1.1 }
                && p1.count == p2.count && zip(p1, p2).allSatisfy { $0.0 == $1.0 && $0.1 == $1.1 }
        default:
            return false
        }
    }

    public func toJSONValue() -> JSONValue {
        switch self {
        case .noul(let value):
            return .object([
                ("type", .string("noul")),
                ("noul", .double(value)),
            ])
        case .choice(let choice, let confidence, let probs):
            return .object([
                ("type", .string("choice")),
                ("choice", .string(choice)),
                ("confidence", .double(confidence)),
                ("probabilities", .object(probs.map { ($0.0, .double($0.1)) })),
            ])
        case .score(let score, let confidence, let legend, let probs):
            return .object([
                ("type", .string("score")),
                ("score", .double(score)),
                ("confidence", .double(confidence)),
                ("legend", .object(legend)),
                ("probabilities", .object(probs.map { ($0.0, .double($0.1)) })),
            ])
        }
    }
}

public struct ClefTimings: Sendable, Equatable {
    public let encodeMs: Double
    public let backboneMs: Double
    public let headMs: Double
    public let totalMs: Double

    public init(encodeMs: Double, backboneMs: Double, headMs: Double, totalMs: Double) {
        self.encodeMs = encodeMs
        self.backboneMs = backboneMs
        self.headMs = headMs
        self.totalMs = totalMs
    }
}

public struct ClefResponse: Sendable, Equatable {
    public let model: String
    public let answers: [(String, ClefAnswer)]
    public let rawProbabilities: [(String, [(String, Double)])]
    public let inputTokens: Int
    public let timings: ClefTimings

    public init(
        model: String,
        answers: [(String, ClefAnswer)],
        rawProbabilities: [(String, [(String, Double)])],
        inputTokens: Int,
        timings: ClefTimings
    ) {
        self.model = model
        self.answers = answers
        self.rawProbabilities = rawProbabilities
        self.inputTokens = inputTokens
        self.timings = timings
    }

    public static func == (lhs: ClefResponse, rhs: ClefResponse) -> Bool {
        lhs.model == rhs.model && lhs.inputTokens == rhs.inputTokens && lhs.timings == rhs.timings
            && lhs.answers.count == rhs.answers.count
            && zip(lhs.answers, rhs.answers).allSatisfy { $0.0 == $1.0 && $0.1 == $1.1 }
    }

    public func toSystemOneJSONValue() -> JSONValue {
        .object([
            ("model", .string(model)),
            ("answers", .object(answers.map { ($0.0, $0.1.toJSONValue()) })),
            ("usage", .object([
                ("input_tokens", .int(Int64(inputTokens))),
                ("output_tokens", .int(0)),
                ("latency_ms", .double((timings.totalMs * 10).rounded() / 10)),
            ])),
        ])
    }
}

public struct EncodedQuestion: Sendable, Equatable {
    public let questionId: String
    public let questionType: Int
    public let questionSpan: Range<Int>
    public let optionSpans: [Range<Int>]
    public let optionIds: [String]

    public init(
        questionId: String,
        questionType: Int,
        questionSpan: Range<Int>,
        optionSpans: [Range<Int>],
        optionIds: [String]
    ) {
        self.questionId = questionId
        self.questionType = questionType
        self.questionSpan = questionSpan
        self.optionSpans = optionSpans
        self.optionIds = optionIds
    }
}

public struct EncodedRecord: Sendable, Equatable {
    public let inputIds: [Int]
    public let questions: [EncodedQuestion]

    public init(inputIds: [Int], questions: [EncodedQuestion]) {
        self.inputIds = inputIds
        self.questions = questions
    }
}

public enum ClefError: Error, LocalizedError, Sendable {
    case invalidRequest(String)
    case contextTooLong(String)
    case modelLoadFailed(String)
    case missingWeights(String)
    case unsupportedArchitecture(String)

    public var errorDescription: String? {
        switch self {
        case .invalidRequest(let msg): return "Invalid Clef request: \(msg)"
        case .contextTooLong(let msg): return "Context too long: \(msg)"
        case .modelLoadFailed(let msg): return "Model load failed: \(msg)"
        case .missingWeights(let msg): return "Missing weights: \(msg)"
        case .unsupportedArchitecture(let msg): return "Unsupported architecture: \(msg)"
        }
    }
}

/// Formats per-option probabilities into a SystemOne answer matching `clef_mlx.systemone_answer`.
public func makeSystemOneAnswer(
    question: ClefQuestion,
    probabilities: [(String, Double)]
) -> ClefAnswer {
    func round4(_ x: Double) -> Double {
        (x * 10_000.0).rounded() / 10_000.0
    }

    let probMap = Dictionary(uniqueKeysWithValues: probabilities)
    switch question.type {
    case .noul:
        return .noul(round4(probMap["true"] ?? 0.0))

    case .choice:
        let options: [String]
        if case .map(let pairs) = question.criteria {
            options = pairs.map(\.0)
        } else {
            options = probabilities.map(\.0)
        }
        let best = options.max { (probMap[$0] ?? -1) < (probMap[$1] ?? -1) } ?? (options.first ?? "")
        let confidence = round4(probMap[best] ?? 0.0)
        let roundedProbs = options.map { ($0, round4(probMap[$0] ?? 0.0)) }
        return .choice(choice: best, confidence: confidence, probabilities: roundedProbs)

    case .score:
        let items: [JSONValue]
        if case .list(let list) = question.criteria {
            items = list
        } else {
            items = []
        }
        let levels = (0 ..< items.count).map(String.init)
        var expected = 0.0
        var maxProb = 0.0
        for (idx, lv) in levels.enumerated() {
            let p = probMap[lv] ?? 0.0
            expected += Double(idx) * p
            if p > maxProb { maxProb = p }
        }
        let legend = zip(levels, items).map { ($0, $1) }
        let roundedProbs = levels.map { ($0, round4(probMap[$0] ?? 0.0)) }
        return .score(
            score: round4(expected),
            confidence: round4(maxProb),
            legend: legend,
            probabilities: roundedProbs
        )
    }
}
