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
    public let bitsPerCode: Int
    public let packedCodes: [UInt8]

    public init(memory: ProductQuantizedPatchMemory) {
        patchCount = memory.patchCount
        subvectorCount = memory.subvectorCount
        bitsPerCode = memory.bitsPerCode
        packedCodes = [UInt8](memory.codes)
    }

    /// Zero-copy logical centroid lookup. Codes within a patch use the same
    /// little-endian bit order as the archiver. For the production m=256
    /// layouts every patch starts on a byte boundary, but this routine does
    /// not depend on that alignment.
    @inline(__always)
    private func code(patch: Int, subvector: Int) -> Int {
        if bitsPerCode == 8 {
            return Int(packedCodes[patch * subvectorCount + subvector])
        }
        let bitIndex = (patch * subvectorCount + subvector) * bitsPerCode
        let byteIndex = bitIndex / 8
        let bitOffset = bitIndex % 8
        var value = Int(packedCodes[byteIndex] >> UInt8(bitOffset))
        let consumed = 8 - bitOffset
        if consumed < bitsPerCode {
            value |= Int(packedCodes[byteIndex + 1]) << consumed
        }
        return value & ((1 << bitsPerCode) - 1)
    }

    /// FILIP/ColBERT-style token-wise late interaction: every query token
    /// keeps only its best patch, then token maxima are averaged. The image
    /// side remains compressed and is scanned once; no token evidence is
    /// collapsed into a single query point before local comparison.
    public func tokenLateInteractionMean(
        queryTables tables: [[Float]],
        quantizer: ProductQuantizer
    ) -> Float {
        precondition(quantizer.subvectorCount == subvectorCount)
        precondition(!tables.isEmpty)
        precondition(tables.allSatisfy { $0.count == quantizer.subvectorCount * quantizer.centroidCount })
        guard patchCount > 0 else { return 0 }
        var best = [Float](repeating: -.greatestFiniteMagnitude, count: tables.count)
        for patch in 0..<patchCount {
            for (tokenIndex, table) in tables.enumerated() {
                var score: Float = 0
                for subvector in 0..<subvectorCount {
                    score += table[subvector * quantizer.centroidCount + code(patch: patch, subvector: subvector)]
                }
                best[tokenIndex] = max(best[tokenIndex], score)
            }
        }
        return best.reduce(0, +) / Float(best.count)
    }

    public func evidence(
        queryTable table: [Float],
        quantizer: ProductQuantizer,
        topK k: Int = 5
    ) -> DensePatchEvidence {
        precondition(quantizer.subvectorCount == subvectorCount)
        guard patchCount > 0 else {
            return DensePatchEvidence(maximum: 0, topKMean: 0, mean: 0, standardDeviation: 0, topKSpatialSpread: 0)
        }

        // One-pass sufficient statistics plus a small sorted reservoir for
        // top-k. Avoiding a 196-entry score array matters because this scan
        // runs once per visual record for every semantic query.
        let count = max(1, min(k, patchCount))
        var top = [Float]()
        var topPatches = [Int]()
        top.reserveCapacity(count)
        topPatches.reserveCapacity(count)
        var sum: Float = 0
        var sumSquares: Float = 0

        for patch in 0..<patchCount {
            var score: Float = 0
            for subvector in 0..<subvectorCount {
                score += table[subvector * quantizer.centroidCount + code(patch: patch, subvector: subvector)]
            }
            sum += score
            sumSquares += score * score

            if top.count < count {
                let insertion = top.firstIndex { score > $0 } ?? top.count
                top.insert(score, at: insertion)
                topPatches.insert(patch, at: insertion)
            } else if score > top[count - 1] {
                var insertion = count - 1
                while insertion > 0 && score > top[insertion - 1] {
                    insertion -= 1
                }
                top.insert(score, at: insertion)
                topPatches.insert(patch, at: insertion)
                top.removeLast()
                topPatches.removeLast()
            }
        }

        let mean = sum / Float(patchCount)
        let variance = max(0, sumSquares / Float(patchCount) - mean * mean)
        return DensePatchEvidence(
            maximum: top[0],
            topKMean: top.reduce(0, +) / Float(top.count),
            mean: mean,
            standardDeviation: sqrt(variance),
            topKSpatialSpread: densePatchSpatialSpread(
                patchIndices: topPatches,
                patchCount: patchCount
            )
        )
    }
}

private extension Array where Element == Float {
    func slice(_ start: Int, count: Int) -> [Float] {
        Array(self[start..<(start + count)])
    }
}
