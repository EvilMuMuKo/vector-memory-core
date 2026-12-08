# VectorMemoryCore

Platform-independent mathematical core for semantic vector retrieval.

This library is **mathematics, not machine learning**: it implements the
geometry of high-dimensional vector search — hypersphere similarity,
quantization with error bounds, calibrated scoring, and graph-based
approximate nearest-neighbor indexing — with zero dependencies on any ML
framework, embedding model, operating system, or cloud service. Vectors are
plain float arrays; whatever produces them is your business.

## Why it exists

Contrastively trained embedding spaces compress ranking signal into a narrow
cosine band. That single fact invalidates naive designs (absolute thresholds,
binary quantization as a ranking primitive) and dictates correct ones
(rank-order retrieval, null-calibrated scoring, int8 quantization at scale).
The proofs, error bounds, and empirical validation are in [MATH.md](MATH.md);
the library is their executable form.

## Modules

- **Hypersphere** — exact cosine geometry, null-distribution calibration
  (z-scoring), the quantization feasibility condition and noise bounds
- **ScalarQuantization** — int8 per-vector quantization: the validated design
  point (recall@5 agreement 0.90 at 4× compression on real embeddings)
- **BinaryQuantization** — Hadamard-rotated sign-bit signatures: 32×
  compression candidate generation, with the information-theoretic analysis
  of why it cannot rank inside compressed bands
- **HNSW** — paper-correct hierarchical navigable small-world index with the
  algorithm-4 connectivity-preserving backfill
- **DenseMultiVectorMemory** — bit-packed dense patch memory, integer-only
  late-interaction scanning, and conservative residual fusion for
  fine-grained object/attribute evidence

## Usage

```swift
import VectorMemoryCore

// Exact retrieval at small scale
let score = cosineSimilarity(query, candidate)

// Compressed storage at scale
let compressed = Int8Embedding(quantizing: embedding)
let approximate = compressed.dot(queryCompressed)

// Calibrated scoring inside compressed bands
let null = NullDistribution(scores: irrelevantScores)
let surprise = null.zScore(candidateScore)

// Approximate indexing at scale
var index = HNSWIndex()
_ = index.insert(vector: embedding)
let nearest = index.search(query: query, count: 10)

// Dense multi-vector local evidence (model-produced patch vectors in,
// compressed mathematical memory out)
let dense = DensePatchMemory(quantizing: patchEmbeddings)
let scanner = DensePatchScanner(memory: dense)
let local = scanner.evidence(query: BinaryEmbedding(quantizing: query))
let fused = ResidualDenseFusion().fusedScore(
    exactGlobalScore: exactScore,
    binaryGlobalScore: binaryGlobalScore,
    densePatchTopKMean: local.topKMean
)
```

Pure Swift, no dependencies, Swift 5.9+.

## Versioning

Releases are tagged semver. Consumers should depend on version tags, not the
main branch — the validation matrix is reproduced before each tag.
