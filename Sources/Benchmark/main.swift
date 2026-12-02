import Foundation
import VectorMemoryCore

// Reproducible validation harness — the stability gate for this library.
// Synthetic clustered hypersphere data with ground-truth neighborhoods.
// Usage: swift run -c release Benchmark

struct SplitMix64 {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
    mutating func float() -> Float {
        Float(next() >> 40) / Float(1 << 24) * 2 - 1
    }
}

func gaussianVector(_ rng: inout SplitMix64, dim: Int) -> [Float] {
    (0..<dim).map { _ in rng.float() }
}

func makeCorpus(dim: Int, clusters: Int, perCluster: Int, seed: UInt64)
    -> (vectors: [[Float]], clusterOf: [Int], centers: [[Float]])
{
    var rng = SplitMix64(state: seed)
    let centers = (0..<clusters).map { _ in normalized(gaussianVector(&rng, dim: dim)) }
    var vectors: [[Float]] = []
    var clusterOf: [Int] = []
    for c in 0..<clusters {
        for _ in 0..<perCluster {
            // Tight-cluster generation: noise must be unit-normalized BEFORE
            // scaling — raw per-coordinate noise has magnitude ~sqrt(d/3)
            // which swamps the unit center entirely (measured 4.5x), turning
            // "clusters" into uniform noise and invalidating recall numbers.
            // This data-generation defect was caught by the ef-scaling probe:
            // recall collapse tracked noise dominance, not graph connectivity.
            let noise = normalized(gaussianVector(&rng, dim: dim))
            var v = zip(centers[c], noise).map { $0.0 + 0.25 * $0.1 }
            v = normalized(v)
            vectors.append(v)
            clusterOf.append(c)
        }
    }
    return (vectors, clusterOf, centers)
}

func bruteForceTopK(query: [Float], corpus: [[Float]], k: Int) -> [Int] {
    var scored: [(Float, Int)] = []
    scored.reserveCapacity(corpus.count)
    for (i, v) in corpus.enumerated() {
        scored.append((cosineSimilarity(query, v), i))
    }
    scored.sort { $0.0 > $1.0 }
    return scored.prefix(k).map { $0.1 }
}

let dim = 512
print("VectorMemoryCore validation matrix — dim \(dim), clustered hypersphere")
print("corpus | brute ms/query | hnsw recall@10 | hnsw us/query | int8 recall@10 | int8 us/scan-item")
for (clusters, perCluster) in [(20, 50), (100, 100), (200, 500)] {
    let (corpus, _, _) = makeCorpus(dim: dim, clusters: clusters, perCluster: perCluster, seed: 42)
    let n = corpus.count
    var rng = SplitMix64(state: 7)
    let queries = (0..<20).map { _ in corpus[Int(rng.next() % UInt64(n))] }

    var t0 = Date()
    var truth: [[Int]] = []
    for q in queries { truth.append(bruteForceTopK(query: q, corpus: corpus, k: 10)) }
    let bruteMs = Date().timeIntervalSince(t0) * 1000 / Double(queries.count)

    var index = HNSWIndex(dimensions: dim)
    for (i, v) in corpus.enumerated() { _ = index.insert(id: i, vector: v) }
    t0 = Date()
    var hits = 0
    var total = 0
    for (qi, q) in queries.enumerated() {
        let found = index.query(vector: q, count: 10)
        let truthSet = Set(truth[qi])
        hits += found.filter { truthSet.contains($0.id) }.count
        total += 10
    }
    let hnswUs = Date().timeIntervalSince(t0) * 1e6 / Double(queries.count)
    let hnswRecall = Double(hits) / Double(total)

    let compressed = corpus.map { Int8Embedding(quantizing: $0) }
    var int8Hits = 0
    t0 = Date()
    for (qi, q) in queries.enumerated() {
        let qq = Int8Embedding(quantizing: q)
        var scored: [(Float, Int)] = []
        for (i, c) in compressed.enumerated() { scored.append((qq.dot(c), i)) }
        scored.sort { $0.0 > $1.0 }
        let truthSet = Set(truth[qi])
        int8Hits += scored.prefix(10).filter { truthSet.contains($0.1) }.count
    }
    let int8Us = Date().timeIntervalSince(t0) * 1e6 / Double(queries.count) / Double(n)
    let int8Recall = Double(int8Hits) / Double(total)

    print("\(n) | \(String(format: "%.2f", bruteMs)) | \(String(format: "%.3f", hnswRecall)) | \(String(format: "%.1f", hnswUs)) | \(String(format: "%.3f", int8Recall)) | \(String(format: "%.2f", int8Us))")
}
print("done")
