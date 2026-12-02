import Foundation
/// Hypersphere geometry and similarity calibration — the platform-independent
/// mathematical core of semantic vector retrieval.
///
/// The theory backing this module: Wang & Isola (CVPR 2020, arXiv 2005.10242)
/// prove that contrastive training optimizes alignment of positive pairs and
/// uniformity of the induced distribution on the hypersphere. Uniformity has
/// an operational consequence every retrieval system built on these
/// embeddings must confront: irrelevant pairs concentrate near orthogonality,
/// compressing the entire similarity distribution into a narrow band
/// (measured on MobileCLIP: noise floor ≈ 0.05, strong hits ≈ 0.27 — a
/// bandwidth of ~0.02–0.05 for genuine ranking signal).
///
/// Two consequences are implemented here:
/// 1. Absolute similarity thresholds are mathematically meaningless — only
///    rank order and within-query relative scores carry information.
/// 2. Scores become comparable across queries only after per-query
///    calibration against the null (irrelevant) distribution.
///
/// Nothing in this module depends on any embedding model, ML framework, or
/// platform. Vectors are plain float arrays; the geometry is the geometry.

/// Exact cosine similarity over float vectors. Auto-vectorizes to SIMD on
/// any platform with a competent Swift toolchain; this is the reference
/// implementation against which every quantized estimator is validated.
public func cosineSimilarity(_ a: [Float], _ b: [Float]) -> Float {
    let dot = simdDot(a, b)
    let normA = simdDot(a, a)
    let normB = simdDot(b, b)
    return dot / max(1e-9, sqrt(normA) * sqrt(normB))
}

/// Statistics of the null distribution for one query: the similarities of
/// that query against items assumed irrelevant. Under uniformity the null
/// concentrates tightly near the band floor, so the z-score of a candidate
/// is a calibrated measure of how strongly it rises above noise.
///
/// SAMPLING GUIDANCE: use at least 20–30 known-irrelevant scores for a
/// stable standard deviation. The corpus itself minus top candidates is the
/// cheapest null sample — nearly everything in a real corpus is irrelevant
/// to any given query, which is exactly the uniformity property. Do not
/// include the candidates being scored in the null sample.
public struct NullDistribution: Sendable {
    public let mean: Float
    public let standardDeviation: Float

    public init(scores: [Float]) {
        guard !scores.isEmpty else {
            mean = 0
            standardDeviation = 1
            return
        }
        let m = scores.reduce(0, +) / Float(scores.count)
        mean = m
        let variance = scores.reduce(0) { $0 + ($1 - m) * ($1 - m) } / Float(scores.count)
        standardDeviation = max(1e-6, sqrt(variance))
    }

    /// Calibrated surprise of a candidate score: how many null standard
    /// deviations above the null mean it lies. Positive values around 2+
    /// indicate genuine signal even when absolute cosine differences look
    /// tiny — this is the correct scoring function inside compressed bands.
    public func zScore(_ score: Float) -> Float {
        (score - mean) / standardDeviation
    }
}

/// The quantization feasibility condition (derived in MATH.md, theorem 1):
/// a quantization scheme can preserve ranking inside a compressed similarity
/// band only when its estimation noise is well below the band width.
/// `noise` is the estimator's standard deviation in cosine units,
/// `bandwidth` the typical similarity separation between ranked items.
/// Returns the noise-to-signal ratio; values below ~0.5 preserve ranking,
/// above ~1 ranking is destroyed regardless of implementation quality.
public func quantizationNoiseToSignalRatio(noise: Float, bandwidth: Float) -> Float {
    noise / max(1e-9, bandwidth)
}

/// Noise standard deviation of binary (one-bit-per-dimension) quantization
/// for nearly-orthogonal unit vectors of dimension d, in cosine units.
/// Derivation in MATH.md: agreement count ~ Binomial(d, 1 - θ/π); the delta
/// method gives std ≈ π·√(p(1−p)/d), maximized at p = 1/2 near orthogonality.
public func binaryQuantizationNoiseStd(dimensions: Int) -> Float {
    .pi * sqrt(0.25 / Float(dimensions))
}

/// SIMD8-accelerated dot product — measured 4.2× faster than the indexed
/// loop at d=512 on Apple silicon (0.0118s vs 0.0495s per 200k evaluations).
/// Uses unaligned raw loads; portable Swift standard library SIMD types, no
/// platform framework dependency. Tail elements handled scalarily, so any
/// dimension is correct.
@inline(__always)
func simdDot(_ a: [Float], _ b: [Float]) -> Float {
    let count = min(a.count, b.count)
    return a.withUnsafeBufferPointer { pa in
        b.withUnsafeBufferPointer { pb in
            var acc = SIMD8<Float>(repeating: 0)
            var index = 0
            while index + 8 <= count {
                let va = UnsafeRawPointer(pa.baseAddress! + index).load(as: SIMD8<Float>.self)
                let vb = UnsafeRawPointer(pb.baseAddress! + index).load(as: SIMD8<Float>.self)
                acc += va * vb
                index += 8
            }
            var total = acc.sum()
            while index < count {
                total += pa[index] * pb[index]
                index += 1
            }
            return total
        }
    }
}
