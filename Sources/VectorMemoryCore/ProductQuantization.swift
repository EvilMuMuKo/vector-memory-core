import Foundation

/// Product-quantized embedding code.
///
/// Product quantization (Jégou, Douze & Schmid, TPAMI 2011) partitions a
/// vector into independent subvectors and stores one centroid index per
/// subvector. With 256 centroids per subspace every code is one byte. The
/// asymmetric inner-product path keeps the query exact and approximates only
/// the database vector, which is materially more accurate than quantizing
/// both sides.
public struct ProductQuantizedEmbedding: Equatable, Codable, Sendable {
    public var codes: [UInt8]

    public init(codes: [UInt8]) {
        self.codes = codes
    }
}

/// A trained product quantization codebook.
///
/// The codebook is data- or model-distribution dependent and therefore is an
/// explicit serializable value rather than hidden global state. Training is
/// intentionally outside the query-time core: consumers may train offline and
/// ship the resulting codebook. Encoding and scoring themselves are
/// deterministic and embedding-source agnostic.
public struct ProductQuantizer: Equatable, Codable, Sendable {
    public var dimension: Int
    public var subvectorCount: Int
    public var centroidCount: Int
    /// Layout: subvector-major, then centroid-major, then coordinate:
    /// centroids[(subvector * centroidCount + centroid) * subvectorDimension + coordinate].
    public var centroids: [Float]

    public var subvectorDimension: Int {
        dimension / subvectorCount
    }

    public init(
        dimension: Int,
        subvectorCount: Int,
        centroidCount: Int,
        centroids: [Float]
    ) {
        precondition(dimension > 0)
        precondition(subvectorCount > 0 && dimension % subvectorCount == 0)
        precondition(centroidCount > 0 && centroidCount <= 256)
        precondition(centroids.count == subvectorCount * centroidCount * (dimension / subvectorCount))
        self.dimension = dimension
        self.subvectorCount = subvectorCount
        self.centroidCount = centroidCount
        self.centroids = centroids
    }

    /// Encode by nearest-centroid assignment in each independent subspace.
    /// This is indexing-time work; query-time scoring uses lookup tables.
    public func encode(_ vector: [Float]) -> ProductQuantizedEmbedding {
        precondition(vector.count == dimension)
        let subDim = subvectorDimension
        var codes = [UInt8](repeating: 0, count: subvectorCount)
        for subvector in 0..<subvectorCount {
            let vectorBase = subvector * subDim
            var best = 0
            var bestDistance = Float.greatestFiniteMagnitude
            for centroid in 0..<centroidCount {
                let centroidBase = (subvector * centroidCount + centroid) * subDim
                var distance: Float = 0
                for coordinate in 0..<subDim {
                    let delta = vector[vectorBase + coordinate] - centroids[centroidBase + coordinate]
                    distance += delta * delta
                }
                if distance < bestDistance {
                    bestDistance = distance
                    best = centroid
                }
            }
            codes[subvector] = UInt8(best)
        }
        return ProductQuantizedEmbedding(codes: codes)
    }

    /// Precompute query-to-centroid inner products for every subspace. The
    /// table costs subvectorCount × centroidCount operations once per query,
    /// after which every database patch costs only subvectorCount table reads.
    public func queryTable(_ query: [Float]) -> [Float] {
        precondition(query.count == dimension)
        let subDim = subvectorDimension
        var table = [Float](repeating: 0, count: subvectorCount * centroidCount)
        for subvector in 0..<subvectorCount {
            let queryBase = subvector * subDim
            for centroid in 0..<centroidCount {
                let centroidBase = (subvector * centroidCount + centroid) * subDim
                var sum: Float = 0
                for coordinate in 0..<subDim {
                    sum += query[queryBase + coordinate] * centroids[centroidBase + coordinate]
                }
                table[subvector * centroidCount + centroid] = sum
            }
        }
        return table
    }

    /// Asymmetric approximate inner product. For L2-normalized embeddings
    /// this is an approximate cosine. Do not quantize the query as well: the
    /// asymmetric estimator is the accuracy-preserving form of ADC retrieval.
    public func asymmetricInnerProduct(
        queryTable table: [Float],
        code: ProductQuantizedEmbedding
    ) -> Float {
        precondition(table.count == subvectorCount * centroidCount)
        precondition(code.codes.count == subvectorCount)
        var sum: Float = 0
        for subvector in 0..<subvectorCount {
            sum += table[subvector * centroidCount + Int(code.codes[subvector])]
        }
        return sum
    }

    /// Deterministic Lloyd/k-means++ trainer for offline codebook generation.
    /// It is intentionally simple and reproducible rather than fast; large
    /// production training can happen ahead of time in Python or another
    /// pipeline and be serialized into the same public layout.
    public static func train(
        vectors: [[Float]],
        dimension: Int,
        subvectorCount: Int,
        centroidCount: Int,
        iterations: Int = 20,
        seed: UInt64 = 0x9E3779B97F4A7C15
    ) -> ProductQuantizer {
        precondition(!vectors.isEmpty)
        precondition(vectors.allSatisfy { $0.count == dimension })
        precondition(dimension % subvectorCount == 0)
        let subDim = dimension / subvectorCount
        var centroids = [Float](repeating: 0, count: subvectorCount * centroidCount * subDim)
        var rngState = seed

        func nextRandom() -> UInt64 {
            rngState &+= 0x9E3779B97F4A7C15
            var z = rngState
            z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
            z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
            return z ^ (z >> 31)
        }

        for subvector in 0..<subvectorCount {
            let vectorBase = subvector * subDim
            var chosen: [[Float]] = []
            chosen.append(vectors[Int(nextRandom() % UInt64(vectors.count))].slice(vectorBase, count: subDim))

            // k-means++ seeding: probability proportional to squared distance
            // from the nearest already-chosen centroid.
            while chosen.count < centroidCount {
                var weights = [Float](repeating: 0, count: vectors.count)
                var total: Float = 0
                for (index, vector) in vectors.enumerated() {
                    var best = Float.greatestFiniteMagnitude
                    for center in chosen {
                        var distance: Float = 0
                        for coordinate in 0..<subDim {
                            let delta = vector[vectorBase + coordinate] - center[coordinate]
                            distance += delta * delta
                        }
                        best = min(best, distance)
                    }
                    weights[index] = best
                    total += best
                }
                var threshold = Float(nextRandom() % 1_000_000) / 1_000_000 * max(total, 1e-9)
                var selected = vectors.count - 1
                for (index, weight) in weights.enumerated() {
                    threshold -= weight
                    if threshold <= 0 {
                        selected = index
                        break
                    }
                }
                chosen.append(vectors[selected].slice(vectorBase, count: subDim))
            }

            for _ in 0..<iterations {
                var sums = [[Float]](repeating: [Float](repeating: 0, count: subDim), count: centroidCount)
                var counts = [Int](repeating: 0, count: centroidCount)
                for vector in vectors {
                    var best = 0
                    var bestDistance = Float.greatestFiniteMagnitude
                    for (centroid, center) in chosen.enumerated() {
                        var distance: Float = 0
                        for coordinate in 0..<subDim {
                            let delta = vector[vectorBase + coordinate] - center[coordinate]
                            distance += delta * delta
                        }
                        if distance < bestDistance {
                            bestDistance = distance
                            best = centroid
                        }
                    }
                    counts[best] += 1
                    for coordinate in 0..<subDim {
                        sums[best][coordinate] += vector[vectorBase + coordinate]
                    }
                }
                for centroid in 0..<centroidCount where counts[centroid] > 0 {
                    let inv = 1 / Float(counts[centroid])
                    for coordinate in 0..<subDim {
                        chosen[centroid][coordinate] = sums[centroid][coordinate] * inv
                    }
                }
            }

            for centroid in 0..<centroidCount {
                for coordinate in 0..<subDim {
                    centroids[(subvector * centroidCount + centroid) * subDim + coordinate] = chosen[centroid][coordinate]
                }
            }
        }
        return ProductQuantizer(
            dimension: dimension,
            subvectorCount: subvectorCount,
            centroidCount: centroidCount,
            centroids: centroids
        )
    }
}

/// Product-quantized dense multi-vector memory for one visual record.
///
/// At m=128 and 256 centroids, a 512-dimensional patch costs 128 bytes versus
/// 2,048 bytes in float32 (16× compression); a full 14×14 field therefore
/// costs about 25 KB before container overhead. Unlike binary signatures,
/// the asymmetric estimator preserves enough fine-grained ordering to be a
/// realistic ranking representation, subject to the empirical gates documented
/// in MATH.md.
public struct ProductQuantizedPatchMemory: Equatable, Codable, Sendable {
    public var dimension: Int
    public var subvectorCount: Int
    public var patchCount: Int
    public var bitsPerCode: Int
    /// Row-major patch bits: patchCount × subvectorCount centroid indices,
    /// each consuming bitsPerCode bits in little-endian bit-stream order.
    /// `Data` archives as compact base64 in JSON rather than decimal arrays.
    public var codes: Data

    public static func packedByteCount(
        patchCount: Int,
        subvectorCount: Int,
        bitsPerCode: Int
    ) -> Int {
        (patchCount * subvectorCount * bitsPerCode + 7) / 8
    }

    public init(
        dimension: Int,
        subvectorCount: Int,
        patchCount: Int,
        bitsPerCode: Int,
        codes: Data
    ) {
        precondition(patchCount >= 0)
        precondition((1...8).contains(bitsPerCode))
        precondition(codes.count == Self.packedByteCount(
            patchCount: patchCount,
            subvectorCount: subvectorCount,
            bitsPerCode: bitsPerCode
        ))
        self.dimension = dimension
        self.subvectorCount = subvectorCount
        self.patchCount = patchCount
        self.bitsPerCode = bitsPerCode
        self.codes = codes
    }

    public init(
        quantizer: ProductQuantizer,
        patchEmbeddings: [[Float]]
    ) {
        precondition(!patchEmbeddings.isEmpty)
        let bitsPerCode = quantizer.centroidCount <= 1 ? 1 : Int(ceil(log2(Double(quantizer.centroidCount))))
        let bitCount = patchEmbeddings.count * quantizer.subvectorCount * bitsPerCode
        var bytes = [UInt8](repeating: 0, count: (bitCount + 7) / 8)
        var bitIndex = 0
        for embedding in patchEmbeddings {
            for code in quantizer.encode(embedding).codes {
                for bit in 0..<bitsPerCode where (code & (UInt8(1) << UInt8(bit))) != 0 {
                    bytes[(bitIndex + bit) / 8] |= UInt8(1) << UInt8((bitIndex + bit) % 8)
                }
                bitIndex += bitsPerCode
            }
        }
        self.init(
            dimension: quantizer.dimension,
            subvectorCount: quantizer.subvectorCount,
            patchCount: patchEmbeddings.count,
            bitsPerCode: bitsPerCode,
            codes: Data(bytes)
        )
    }

    public func evidence(
        query: [Float],
        quantizer: ProductQuantizer,
        topK k: Int = 5
    ) -> DensePatchEvidence {
        let table = quantizer.queryTable(query)
        return ProductQuantizedPatchScanner(memory: self).evidence(
            queryTable: table,
            quantizer: quantizer,
            topK: k
        )
    }
}

/// Runtime scanner for product-quantized dense memory. The query table is
/// deliberately external so one semantic query pays table construction once
/// across the whole corpus, not once per record.
public struct ProductQuantizedPatchScanner: Sendable {
    public let patchCount: Int
    public let subvectorCount: Int
    public let codes: [UInt8]

    public init(memory: ProductQuantizedPatchMemory) {
        patchCount = memory.patchCount
        subvectorCount = memory.subvectorCount
        let packed = [UInt8](memory.codes)
        if memory.bitsPerCode == 8 {
            codes = packed
        } else {
            var unpacked = [UInt8](repeating: 0, count: patchCount * subvectorCount)
            let mask = UInt8((1 << memory.bitsPerCode) - 1)
            for index in unpacked.indices {
                let bitIndex = index * memory.bitsPerCode
                var value: UInt8 = 0
                for bit in 0..<memory.bitsPerCode {
                    let sourceBit = bitIndex + bit
                    if (packed[sourceBit / 8] & (UInt8(1) << UInt8(sourceBit % 8))) != 0 {
                        value |= UInt8(1) << UInt8(bit)
                    }
                }
                unpacked[index] = value & mask
            }
            codes = unpacked
        }
    }

    public func evidence(
        queryTable table: [Float],
        quantizer: ProductQuantizer,
        topK k: Int = 5
    ) -> DensePatchEvidence {
        precondition(quantizer.subvectorCount == subvectorCount)
        var scores = [Float](repeating: 0, count: patchCount)
        for patch in 0..<patchCount {
            let base = patch * subvectorCount
            var sum: Float = 0
            for subvector in 0..<subvectorCount {
                sum += table[subvector * quantizer.centroidCount + Int(codes[base + subvector])]
            }
            scores[patch] = sum
        }
        guard !scores.isEmpty else {
            return DensePatchEvidence(maximum: 0, topKMean: 0, mean: 0, standardDeviation: 0)
        }
        let count = max(1, min(k, scores.count))
        let sorted = scores.sorted(by: >)
        let topMean = sorted.prefix(count).reduce(0, +) / Float(count)
        let mean = scores.reduce(0, +) / Float(scores.count)
        let variance = scores.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(scores.count)
        return DensePatchEvidence(
            maximum: sorted[0],
            topKMean: topMean,
            mean: mean,
            standardDeviation: sqrt(variance)
        )
    }
}

private extension Array where Element == Float {
    func slice(_ start: Int, count: Int) -> [Float] {
        Array(self[start..<(start + count)])
    }
}
