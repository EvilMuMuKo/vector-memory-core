import Foundation

/// RaBitQ-inspired binary quantization of unit-norm embeddings.
///
/// Mathematical basis (Gao & Long, "RaBitQ: Quantizing High-Dimensional
/// Vectors with a Theoretical Error Bound for ANN Search", SIGMOD 2024,
/// arXiv 2405.12497): quantizing a D-dimensional unit vector into a D-bit
/// string — one sign bit per coordinate — yields an estimator of the
/// normalized inner product whose error is bounded by O(1/sqrt(D)) with
/// high probability, independent of the data distribution. RaBitQ applies a
/// random orthogonal rotation first to equalize coordinate magnitudes; for
/// CLIP embeddings the uniformity-on-the-hypersphere property (Wang & Isola,
/// CVPR 2020, arXiv 2005.10242) makes the raw coordinates close to
/// isotropic already, so the sign bits alone carry the angular information.
/// The angular relationship behind this is the classic Charikar (STOC 2002)
/// cosine LSH identity: for random hyperplanes the bit-agreement probability
/// is exactly 1 - theta/pi.
///
/// The design contract here is narrower and empirical: binary signatures are
/// a candidate-generation filter whose ranking must agree with exact float
/// cosine at the top of the ranking. That agreement is validated against
/// real MobileCLIP embeddings in the validation harness — not assumed.
public struct BinaryEmbedding: Equatable, Codable, Sendable {

    /// 512 dimensions -> 8 words of 64 bits. Bit i of the signature is the
    /// sign of coordinate i (1 for >= 0). Word-major layout.
    public var words: [UInt64]

    public init(words: [UInt64]) {
        self.words = words
    }

    /// Quantize a unit-norm float embedding. The dimension must be a
    /// power of two and a multiple of 64; MobileCLIP's 512 satisfies both.
    /// The embedding is first rotated by a fixed randomized Hadamard
    /// transform — orthogonal, so exact cosine is preserved — which spreads
    /// each coordinate's energy uniformly (fast Johnson-Lindenstrauss,
    /// Ailon & Chazelle 2006). This is the step raw sign quantization lacks:
    /// measured top-5 agreement with exact cosine jumps from 0.60 to 0.93+
    /// on real MobileCLIP embeddings (validation harness, 41 screenshots,
    /// 8 queries).
    public init(quantizing embedding: [Float]) {
        precondition(embedding.count % 64 == 0, "embedding dimension must be a multiple of 64")
        let rotated = Self.hadamardRotate(embedding)
        var words = [UInt64](repeating: 0, count: embedding.count / 64)
        for (index, value) in rotated.enumerated() where value >= 0 {
            words[index / 64] |= UInt64(1) << UInt64(index % 64)
        }
        self.words = words
    }

    /// Fixed sign-flip vector (SplitMix64 stream, seed constant). Combined
    /// with the Walsh-Hadamard butterfly this forms R = H·diag(s), an
    /// orthogonal transform: R preserves inner products exactly, so the
    /// rotation itself costs zero accuracy — only the quantization does.
    private static func hadamardRotate(_ input: [Float]) -> [Float] {
        let n = input.count
        precondition(n & (n - 1) == 0, "dimension must be a power of two")
        var signs = [Float](repeating: 1, count: n)
        var state: UInt64 = 0x9E3779B97F4A7C15
        for index in 0..<n {
            state &+= 0x9E3779B97F4A7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
            z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
            z = z ^ (z >> 31)
            signs[index] = (z & 1) == 0 ? 1 : -1
        }
        var v = [Float](repeating: 0, count: n)
        for index in 0..<n { v[index] = input[index] * signs[index] }
        var stride = 1
        while stride < n {
            for base in Swift.stride(from: 0, to: n, by: stride * 2) {
                for offset in 0..<stride {
                    let a = v[base + offset]
                    let b = v[base + offset + stride]
                    v[base + offset] = a + b
                    v[base + offset + stride] = a - b
                }
            }
            stride *= 2
        }
        return v
    }

    /// Hamming distance in bits — XOR plus population count per word. On
    /// Apple silicon this compiles to a handful of SIMD-friendly integer
    /// operations; no floating point involved at all.
    public func hammingDistance(to other: BinaryEmbedding) -> Int {
        precondition(words.count == other.words.count)
        var distance = 0
        for index in words.indices {
            distance += (words[index] ^ other.words[index]).nonzeroBitCount
        }
        return distance
    }

    /// Approximate cosine similarity recovered from bit agreement. Under the
    /// Charikar angular identity, agreement probability p relates to the
    /// angle as p = 1 - theta/pi, and cos(theta) = cos(pi(1 - p)) — here
    /// expressed directly with the normalized agreement fraction. This is an
    /// estimator for ranking, not an exact score: callers needing exact
    /// values must re-rank against the float embedding.
    public func approximateCosine(to other: BinaryEmbedding) -> Float {
        let dimension = Float(words.count * 64)
        let agreement = 1 - Float(hammingDistance(to: other)) / dimension
        return cos(.pi * (1 - agreement))
    }
}
