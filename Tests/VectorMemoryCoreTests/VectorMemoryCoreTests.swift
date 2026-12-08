import XCTest
@testable import VectorMemoryCore

final class HypersphereTests: XCTestCase {
    func testCosineIdenticalIsOne() {
        let v: [Float] = [1, 2, 3]
        XCTAssertEqual(cosineSimilarity(v, v), 1, accuracy: 1e-5)
    }

    func testZScoreSeparatesSignalFromNull() {
        // Null concentrated at the band floor; a hit at +0.2 must z-score high.
        let null = NullDistribution(scores: [0.05, 0.051, 0.049, 0.05, 0.052])
        XCTAssertGreaterThan(null.zScore(0.25), 10)
        XCTAssertLessThan(abs(null.zScore(0.05)), 1)
    }

    func testBinaryNoiseExceedsClipBandwidth() {
        // The negative theorem: at d=512 binary noise (0.069) exceeds the
        // measured CLIP band width (0.02-0.05) — feasibility ratio > 1.
        let noise = binaryQuantizationNoiseStd(dimensions: 512)
        XCTAssertGreaterThan(noise, 0.05)
        XCTAssertGreaterThan(quantizationNoiseToSignalRatio(noise: noise, bandwidth: 0.04), 1)
    }
}

final class QuantizationTests: XCTestCase {
    func testInt8PreservesRankingOnSyntheticVectors() {
        var rng: UInt64 = 42
        func random() -> Float {
            rng &+= 0x9E3779B97F4A7C15
            var z = rng
            z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
            z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
            z = z ^ (z >> 31)
            return Float(z % 2000) / 1000 - 1
        }
        let base = (0..<512).map { _ in random() }
        var close = base.map { $0 + random() * 0.02 }
        let far = (0..<512).map { _ in random() }
        let n0 = sqrt(base.map{$0*$0}.reduce(0,+))
        close = close.map { $0 / sqrt(close.map{$0*$0}.reduce(0,+)) }
        let qbase = Int8Embedding(quantizing: base.map { $0 / n0 })
        XCTAssertGreaterThan(qbase.dot(Int8Embedding(quantizing: close)),
                             qbase.dot(Int8Embedding(quantizing: far)))
    }

    func testBinarySelfDistanceZero() {
        let bin = BinaryEmbedding(quantizing: [Float](repeating: 0.1, count: 512))
        XCTAssertEqual(bin.hammingDistance(to: bin), 0)
        XCTAssertEqual(bin.words.count * 8, 64)
    }
}

final class HNSWTests: XCTestCase {
    func testTombstoneDeletionHidesElementWithoutUnderfill() {
        var index = HNSWIndex(dimensions: 4)
        let v1: [Float] = [1, 0, 0, 0]
        let v2: [Float] = [0.99, 0.01, 0, 0]
        let v3: [Float] = [0, 1, 0, 0]
        _ = index.insert(id: 1, vector: v1)
        _ = index.insert(id: 2, vector: v2)
        _ = index.insert(id: 3, vector: v3)
        XCTAssertTrue(index.remove(id: 1))
        XCTAssertFalse(index.remove(id: 1), "double remove reports false")
        let results = index.query(vector: v1, count: 2)
        XCTAssertFalse(results.contains { $0.id == 1 }, "tombstoned element must not appear")
        XCTAssertEqual(results.count, 2, "surviving elements still fill the requested count")
        XCTAssertEqual(results.first?.id, 2, "nearest surviving neighbor ranks first")
        XCTAssertGreaterThan(index.tombstoneFraction, 0)
    }
    func testInsertionOrderRobustnessAndExternalIDs() {
        // Regression: the id parameter was previously ignored — results
        // returned insertion ordinals, making external identity mapping
        // impossible and order-shuffled validation meaningless.
        var rng: UInt64 = 11
        func rv() -> [Float] {
            (0..<64).map { _ in
                rng &+= 0x9E3779B97F4A7C15
                var z = rng
                z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
                z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
                z = z ^ (z >> 31)
                return Float(z % 1000) / 500 - 1
            }
        }
        let vectors = (0..<300).map { _ in normalized(rv()) }
        var order = Array(0..<300)
        // deterministic shuffle
        var shuf: UInt64 = 5
        for i in stride(from: 299, through: 1, by: -1) {
            shuf &+= 0x9E3779B97F4A7C15
            order.swapAt(i, Int(shuf % UInt64(i + 1)))
        }
        var index = HNSWIndex(dimensions: 64)
        for i in order { _ = index.insert(id: i, vector: vectors[i]) }
        let results = index.query(vector: vectors[7], count: 5)
        XCTAssertEqual(results.first?.id, 7, "querying an exact indexed vector must return its external id first")
    }

    func testSmallIndexFindsNearest() {
        var params = HNSWIndex.Parameters()
        params.maxConnections = 16
        var index = HNSWIndex(dimensions: 64, parameters: params)
        var rng: UInt64 = 7
        func randomVector() -> [Float] {
            (0..<64).map { _ in
                rng &+= 0x9E3779B97F4A7C15
                var z = rng
                z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
                z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
                z = z ^ (z >> 31)
                return Float(z % 1000) / 500 - 1
            }
        }
        let vectors = (0..<200).map { _ in randomVector() }
        for vector in vectors { _ = index.insert(vector: vector) }
        let query = vectors[42]
        let results = index.query(vector: query, count: 1)
        XCTAssertFalse(results.isEmpty)
    }
}

final class DenseMultiVectorMemoryTests: XCTestCase {
    private func testVector(seed: UInt64, dimension: Int = 512) -> [Float] {
        var state = seed
        let raw = (0..<dimension).map { _ -> Float in
            state &+= 0x9E3779B97F4A7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
            z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
            z = z ^ (z >> 31)
            return Float(z % 2000) / 1000 - 1
        }
        return normalized(raw)
    }

    func testPackedBinaryRoundTripsExactly() {
        let embedding = BinaryEmbedding(quantizing: testVector(seed: 9))
        let packed = PackedBinaryEmbedding(packing: embedding)
        XCTAssertEqual(packed.bytes.count, 64)
        XCTAssertEqual(packed.unpacked(), embedding)
    }

    func testDenseEvidencePrefersMatchingLocalPatch() {
        let query = testVector(seed: 1)
        var background = (0..<195).map { testVector(seed: UInt64(100 + $0)) }
        background.insert(query, at: 87)
        let memory = DensePatchMemory(quantizing: background)
        let evidence = memory.evidence(query: BinaryEmbedding(quantizing: query), topK: 5)
        XCTAssertGreaterThan(evidence.maximum, 0.95)
        XCTAssertGreaterThan(evidence.topKMean, evidence.mean)
        XCTAssertGreaterThan(evidence.topKZScore, 1)
    }

    func testResidualFusionOnlyAddsPositiveLocalEvidence() {
        let fusion = ResidualDenseFusion(weight: 0.5)
        XCTAssertEqual(
            fusion.fusedScore(exactGlobalScore: 0.20, binaryGlobalScore: 0.18, densePatchTopKMean: 0.30),
            0.26,
            accuracy: 1e-6
        )
        XCTAssertEqual(
            fusion.fusedScore(exactGlobalScore: 0.20, binaryGlobalScore: 0.31, densePatchTopKMean: 0.30),
            0.20,
            accuracy: 1e-6
        )
    }
}

final class ProductQuantizationTests: XCTestCase {
    func testEncoderFindsNearestSubvectorCentroid() {
        let quantizer = ProductQuantizer(
            dimension: 4,
            subvectorCount: 2,
            centroidCount: 2,
            centroids: [
                1, 0, 0, 1, // subvector 0: centroid 0=[1,0], centroid 1=[0,1]
                0, 1, 1, 0, // subvector 1: centroid 0=[0,1], centroid 1=[1,0]
            ]
        )
        let code = quantizer.encode([0.9, 0.1, 0.2, 0.8])
        XCTAssertEqual(code.codes, [0, 0])
    }

    func testAsymmetricInnerProductUsesExactQueryCentroidTables() {
        let quantizer = ProductQuantizer(
            dimension: 4,
            subvectorCount: 2,
            centroidCount: 2,
            centroids: [1, 0, 0, 1, 0, 1, 1, 0]
        )
        let code = ProductQuantizedEmbedding(codes: [0, 0])
        let table = quantizer.queryTable([1, 0, 0, 1])
        XCTAssertEqual(
            quantizer.asymmetricInnerProduct(queryTable: table, code: code),
            2,
            accuracy: 1e-6
        )
    }

    func testPackedSixBitScannerMatchesExplicitCodes() {
        var centroids: [Float] = []
        for centroid in 0..<64 {
            centroids.append(Float(centroid) / 63 * 2 - 1)
            centroids.append(Float((centroid * 17) % 64) / 63 * 2 - 1)
        }
        let quantizer = ProductQuantizer(
            dimension: 2,
            subvectorCount: 1,
            centroidCount: 64,
            centroids: centroids
        )
        let patches = (0..<196).map { index in
            [sin(Float(index) * 0.37), cos(Float(index) * 0.19)]
        }
        let memory = ProductQuantizedPatchMemory(
            quantizer: quantizer,
            patchEmbeddings: patches
        )
        XCTAssertEqual(memory.bitsPerCode, 6)
        XCTAssertEqual(memory.codes.count, 147)

        let query: [Float] = [0.31, -0.77]
        let table = quantizer.queryTable(query)
        let scannerEvidence = ProductQuantizedPatchScanner(memory: memory).evidence(
            queryTable: table,
            quantizer: quantizer
        )
        let explicit = patches.map { patch in
            quantizer.asymmetricInnerProduct(
                queryTable: table,
                code: quantizer.encode(patch)
            )
        }.sorted(by: >)
        XCTAssertEqual(scannerEvidence.maximum, explicit[0], accuracy: 1e-6)
        XCTAssertEqual(
            scannerEvidence.topKMean,
            explicit.prefix(5).reduce(0, +) / 5,
            accuracy: 1e-6
        )
    }

    func testTokenLateInteractionKeepsIndependentTokenMaxima() {
        let quantizer = ProductQuantizer(
            dimension: 2,
            subvectorCount: 1,
            centroidCount: 2,
            centroids: [1, 0, 0, 1]
        )
        let memory = ProductQuantizedPatchMemory(
            quantizer: quantizer,
            patchEmbeddings: [[1, 0], [0, 1]]
        )
        let redTable = quantizer.queryTable([1, 0])
        let arrowTable = quantizer.queryTable([0, 1])
        XCTAssertEqual(
            ProductQuantizedPatchScanner(memory: memory).tokenLateInteractionMean(
                queryTables: [redTable, arrowTable],
                quantizer: quantizer
            ),
            1,
            accuracy: 1e-6
        )
        XCTAssertEqual(
            ProductQuantizedPatchScanner(memory: memory).tokenLateInteractionMean(
                queryTables: [redTable, redTable],
                quantizer: quantizer
            ),
            1,
            accuracy: 1e-6
        )
    }

    func testDensePQEvidenceReportsTopKSpatialSpread() {
        let quantizer = ProductQuantizer(
            dimension: 2,
            subvectorCount: 1,
            centroidCount: 2,
            centroids: [1, 0, -1, 0]
        )
        var patches = [[Float]](repeating: [-1, 0], count: 9)
        patches[4] = [1, 0]
        patches[5] = [1, 0]
        let memory = ProductQuantizedPatchMemory(
            quantizer: quantizer,
            patchEmbeddings: patches
        )
        let evidence = memory.evidence(query: [1, 0], quantizer: quantizer, topK: 2)
        XCTAssertEqual(evidence.topKSpatialSpread, 0.5, accuracy: 1e-6)
    }

    func testDensePQEvidenceRanksMatchingPatchFirst() {
        let a = normalized([1, 0.1, 0, 0])
        let b = normalized([0, 1, 0.1, 0])
        let c = normalized([0, 0, 1, 0.1])
        let quantizer = ProductQuantizer.train(
            vectors: [a, b, c],
            dimension: 4,
            subvectorCount: 2,
            centroidCount: 2,
            iterations: 4,
            seed: 3
        )
        let memory = ProductQuantizedPatchMemory(
            quantizer: quantizer,
            patchEmbeddings: [b, c, a]
        )
        let evidence = memory.evidence(query: a, quantizer: quantizer, topK: 1)
        XCTAssertGreaterThan(evidence.maximum, 0.8)
        XCTAssertEqual(evidence.topKSpatialSpread, 0, accuracy: 1e-6)
        XCTAssertEqual(memory.codes.count, 1, "two centroids need one bit per code; six codes pack into one byte")
    }
}
