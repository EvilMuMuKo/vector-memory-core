// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "VectorMemoryCore",
    products: [
        .library(name: "VectorMemoryCore", targets: ["VectorMemoryCore"]),
        .executable(name: "Benchmark", targets: ["Benchmark"]),
    ],
    targets: [
        .target(name: "VectorMemoryCore"),
        .executableTarget(name: "Benchmark", dependencies: ["VectorMemoryCore"]),
        .testTarget(name: "VectorMemoryCoreTests", dependencies: ["VectorMemoryCore"]),
    ]
)
