import Foundation
import MLXLMCommon
import MLXVLM
import MLXHuggingFace
import HuggingFace
import Tokenizers

// MARK: - Config

let defaultModel = "mlx-community/Qwen3.5-0.8B-MLX-4bit"
let defaultPrompt = "Explain quantum computing in 3 sentences."
let defaultMaxTokens = 200

// MARK: - Parse args

let args = CommandLine.arguments
let modelId = args.count > 1 ? args[1] : defaultModel
let prompt = args.count > 2 ? args[2] : defaultPrompt
let maxTokens = args.count > 3 ? (Int(args[3]) ?? defaultMaxTokens) : defaultMaxTokens

// MARK: - Run

print("")
print("🧠 MLX Bench")
print("  Model:      \(modelId)")
print("  Prompt:     \(prompt)")
print("  Max tokens: \(maxTokens)")
print("")

// Load model
print("Loading model...")
let loadStart = Date()

let config = ModelConfiguration(id: modelId)
let container = try await VLMModelFactory.shared.loadContainer(
    from: #hubDownloader(),
    using: #huggingFaceTokenizerLoader(),
    configuration: config
) { progress in
    let pct = Int(progress.fractionCompleted * 100)
    if pct % 10 == 0 {
        print("  \(pct)%", terminator: "")
        fflush(stdout)
    }
}
print("")

let loadTime = Date().timeIntervalSince(loadStart)
print("✓ Loaded in \(String(format: "%.1f", loadTime))s")
print("")

// Prepare + generate inside container.perform to avoid Sendable issues
let messages: [[String: String]] = [
    ["role": "user", "content": prompt]
]

print("Generating...")
let genStart = Date()

let (output, tokenCount, ttft, decodeTime) = try await container.perform { context in
    let input = try await context.processor.prepare(input: .init(messages: messages))

    var count = 0
    var firstTokenAt: Date?
    var lastTokenAt: Date?
    let result = try MLXLMCommon.generate(
        input: input,
        parameters: GenerateParameters(temperature: 0.7),
        context: context
    ) { tokens in
        if firstTokenAt == nil { firstTokenAt = Date() }
        lastTokenAt = Date()
        count = tokens.count
        return tokens.count >= maxTokens ? .stop : .more
    }

    let ttftSec = firstTokenAt.map { $0.timeIntervalSince(genStart) } ?? 0
    let decodeSec: Double = {
        guard let first = firstTokenAt, let last = lastTokenAt, count > 1 else { return 0 }
        return last.timeIntervalSince(first)
    }()
    return (result.output, count, ttftSec, decodeSec)
}

let totalTime = Date().timeIntervalSince(genStart)
// Decode tok/s excludes prefill — measures (N-1) tokens between first and last callback.
let decodeTokPerSec = decodeTime > 0 ? Double(tokenCount - 1) / decodeTime : 0

print("")
print("═══════════════════════════════════════")
print("  Response:")
print("  \(output)")
print("")
print("  Tokens:     \(tokenCount)")
print("  TTFT:       \(String(format: "%.2f", ttft))s")
print("  Decode:     \(String(format: "%.2f", decodeTime))s  (\(String(format: "%.1f", decodeTokPerSec)) tok/s)")
print("  Total:      \(String(format: "%.2f", totalTime))s")
print("  Load time:  \(String(format: "%.1f", loadTime))s")
print("═══════════════════════════════════════")
print("")
