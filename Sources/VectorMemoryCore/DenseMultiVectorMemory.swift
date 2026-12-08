import Foundation

/// Bit-packed representation of a rotated sign-bit embedding.
///
/// `BinaryEmbedding` stores machine words because that is the fastest form for
/// in-memory Hamming scans. It is a poor archival form: JSON arrays of UInt64
/// are decimal text and can be several times larger than the bits they encode.
/// `PackedBinaryEmbedding` is the archival boundary representation. `Data` is
/// byte-oriented and platform-neutral; Foundation's JSON encoder stores it as
/// base64, preserving exact bits without embedding-model or platform coupling.
public struct PackedBinaryEmbedding: Equatable, Codable, Sendable {
    public var dimension: Int
    public var bytes: Data

    public init(dimension: Int, bytes: Data) {
        precondition(dimension > 0 && dimension % 8 == 0)
        precondition(bytes.count == dimension / 8)
        self.dimension = dimension
        self.bytes = bytes
    }

    public init(packing binary: BinaryEmbedding) {
        let dimension = binary.words.count * 64
        var bytes = [UInt8](repeating: 0, count: dimension / 8)
        for (wordIndex, word) in binary.words.enumerated() {
            for bit in 0..<64 where (word & (UInt64(1) << UInt64(bit))) != 0 {
                let index = wordIndex * 64 + bit
                bytes[index / 8] |= UInt8(1) << UInt8(index % 8)
            }
        }
        self.init(dimension: dimension, bytes: Data(bytes))
    }

    public func unpacked() -> BinaryEmbedding {
        var words = [UInt64](repeating: 0, count: dimension / 64)
        let raw = [UInt8](bytes)
        for index in 0..<dimension where (raw[index / 8] & (UInt8(1) << UInt8(index % 8))) != 0 {
            words[index / 64] |= UInt64(1) << UInt64(index % 64)
        }
        return BinaryEmbedding(words: words)
    }
}

/// Query-dependent statistics of one dense multi-vector field.
///
/// Dense patch retrieval is a late-interaction problem: a query is compared
/// with many local vectors and the strongest local evidence is aggregated.
/// Keeping the distribution summary explicit prevents two common category
/// errors: treating raw maxima as calibrated confidence, and comparing binary
/// estimator magnitudes directly with exact float cosine magnitudes.
public struct DensePatchEvidence: Equatable, Codable, Sendable {
    public var maximum: Float
    public var topKMean: Float
    public var mean: Float
    public var standardDeviation: Float
    /// RMS spatial spread of the top-k patch positions in row-major patch-grid
    /// coordinates. Lower values mean the strongest local evidence is spatially
    /// coherent; high values usually indicate diffuse background or text noise.
    /// This is a topology/compactness diagnostic, not a semantic confidence.
    public var topKSpatialSpread: Float

    /// Within-field z-score of the top-k aggregate. This measures spatial
    /// concentration, not semantic confidence. It is useful as a diagnostic
    /// or secondary gate, but benchmark evidence shows it is not sufficient
    /// as a standalone ranking score for cluttered screenshots.
    public var topKZScore: Float {
        (topKMean - mean) / max(1e-6, standardDeviation)
    }
}

/// Compressed dense multi-vector memory for one visual record.
///
/// The motivating model class is fine-grained CLIP-style retrieval
/// (FILIP/SPARC/FG-CLIP): image patch vectors and text token/query vectors
/// interact late rather than being collapsed into one global point. This
/// type is deliberately model-agnostic. It accepts already-normalized patch
/// embeddings, rotates and sign-quantizes them once at write time, and then
/// performs integer-only Hamming scans at query time.
///
/// Memory for a 14×14 field of 512-dimensional patches is 196×64 bytes =
/// 12,544 bytes before container/archive overhead, versus 401,408 bytes for
/// float32. The 32× compression is why dense local evidence is viable inside
/// a local clipboard archive at all.
public struct DensePatchMemory: Equatable, Codable, Sendable {
    public var dimension: Int
    public var patches: [PackedBinaryEmbedding]

    public init(dimension: Int, patches: [PackedBinaryEmbedding]) {
        precondition(dimension > 0)
        precondition(patches.allSatisfy { $0.dimension == dimension })
        self.dimension = dimension
        self.patches = patches
    }

    public init(quantizing patchEmbeddings: [[Float]]) {
        precondition(!patchEmbeddings.isEmpty)
        let dimension = patchEmbeddings[0].count
        precondition(patchEmbeddings.allSatisfy { $0.count == dimension })
        self.init(
            dimension: dimension,
            patches: patchEmbeddings.map {
                PackedBinaryEmbedding(packing: BinaryEmbedding(quantizing: $0))
            }
        )
    }

    public var patchCount: Int { patches.count }

    /// Approximate cosine for every patch against a binary query. The query
    /// must be quantized with the same Hadamard rotation as the patches.
    public func similarities(query: BinaryEmbedding) -> [Float] {
        patches.map { $0.unpacked().approximateCosine(to: query) }
    }

    /// Top-k late-interaction evidence. `k` is deliberately small: mean of
    /// the best few patches preserves object locality, while max alone is too
    /// sensitive to binary estimator noise and corpus clutter.
    ///
    /// This convenience path unpacks on every call. Query-time consumers should
    /// build a `DensePatchScanner` once per record generation instead.
    public func evidence(query: BinaryEmbedding, topK k: Int = 5) -> DensePatchEvidence {
        DensePatchScanner(memory: self).evidence(query: query, topK: k)
    }
}

/// Runtime scanner for compressed dense patch memory.
///
/// Archival memory is bit-packed; runtime scoring uses unpacked machine words.
/// Reconstructing those words once at index/load time keeps repeated searches
/// integer-only and avoids hidden allocation or bit-loop costs in typeahead.
public struct DensePatchScanner: Sendable {
    public let patches: [BinaryEmbedding]

    public init(memory: DensePatchMemory) {
        patches = memory.patches.map { $0.unpacked() }
    }

    public init(patchEmbeddings: [[Float]]) {
        patches = patchEmbeddings.map { BinaryEmbedding(quantizing: $0) }
    }

    public func similarities(query: BinaryEmbedding) -> [Float] {
        patches.map { $0.approximateCosine(to: query) }
    }

    public func evidence(query: BinaryEmbedding, topK k: Int = 5) -> DensePatchEvidence {
        let scores = similarities(query: query)
        guard !scores.isEmpty else {
            return DensePatchEvidence(maximum: 0, topKMean: 0, mean: 0, standardDeviation: 0, topKSpatialSpread: 0)
        }
        let count = max(1, min(k, scores.count))
        let ranked = scores.enumerated().sorted { $0.element > $1.element }
        let top = ranked.prefix(count)
        let topMean = top.reduce(Float(0)) { $0 + $1.element } / Float(count)
        let mean = scores.reduce(0, +) / Float(scores.count)
        let variance = scores.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(scores.count)
        return DensePatchEvidence(
            maximum: ranked[0].element,
            topKMean: topMean,
            mean: mean,
            standardDeviation: sqrt(variance),
            topKSpatialSpread: densePatchSpatialSpread(
                patchIndices: top.map(\.offset),
                patchCount: scores.count
            )
        )
    }
}

/// Residual fusion for exact global evidence plus compressed local evidence.
///
/// The fusion contract is asymmetric by design:
/// - exact/global vectors remain the base ranking because their estimator
///   noise is much lower;
/// - dense binary patches may only add evidence when their best local score
///   rises above the same binary estimator's global score;
/// - local evidence never replaces the base score, which empirical probes
///   show would inflate absent-query noise.
public struct ResidualDenseFusion: Equatable, Codable, Sendable {
    public var weight: Float

    public init(weight: Float = 0.5) {
        precondition((0...1).contains(weight))
        self.weight = weight
    }

    public func fusedScore(
        exactGlobalScore: Float,
        binaryGlobalScore: Float,
        densePatchTopKMean: Float
    ) -> Float {
        let residual = max(0, densePatchTopKMean - binaryGlobalScore)
        return exactGlobalScore + residual * weight
    }
}

/// RMS spread of row-major patch indices around their centroid. Square grids
/// use their exact side length; non-square fields fall back to a near-square
/// row width, which still preserves the local-vs-diffuse distinction needed
/// for secondary ranking evidence.
func densePatchSpatialSpread(patchIndices: [Int], patchCount: Int) -> Float {
    guard patchIndices.count > 1, patchCount > 0 else { return 0 }
    let exactSide = Int(sqrt(Double(patchCount)))
    let width = exactSide * exactSide == patchCount
        ? exactSide
        : Int(ceil(sqrt(Double(patchCount))))
    var meanX: Float = 0
    var meanY: Float = 0
    for index in patchIndices {
        meanX += Float(index % width)
        meanY += Float(index / width)
    }
    meanX /= Float(patchIndices.count)
    meanY /= Float(patchIndices.count)
    var squared: Float = 0
    for index in patchIndices {
        let dx = Float(index % width) - meanX
        let dy = Float(index / width) - meanY
        squared += dx * dx + dy * dy
    }
    return sqrt(squared / Float(patchIndices.count))
}
