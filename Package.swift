// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "clef-swift",
    platforms: [
        .macOS(.v14),
        .iOS(.v17),
    ],
    products: [
        .library(
            name: "ClefCore",
            targets: ["ClefCore"]
        ),
        .library(
            name: "ClefMLX",
            targets: ["ClefMLX"]
        ),
        .executable(
            name: "clef-bench",
            targets: ["clef-bench"]
        ),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", .upToNextMinor(from: "0.33.0")),
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", .upToNextMinor(from: "3.33.0")),
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.3.0"),
    ],
    targets: [
        .target(
            name: "ClefCore",
            dependencies: [
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .target(
            name: "ClefMLX",
            dependencies: [
                "ClefCore",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .executableTarget(
            name: "clef-bench",
            dependencies: [
                "ClefCore",
                "ClefMLX",
                .product(name: "MLX", package: "mlx-swift"),
            ]
        ),
        .testTarget(
            name: "ClefMLXTests",
            dependencies: [
                "ClefCore",
                "ClefMLX",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
            ]
        ),
    ]
)
