// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "VectorMemoryCore",
    products: [
        .library(name: "VectorMemoryCore", targets: ["VectorMemoryCore"]),
    ],
    targets: [
        .target(name: "VectorMemoryCore"),
        .testTarget(name: "VectorMemoryCoreTests", dependencies: ["VectorMemoryCore"]),
    ]
)
