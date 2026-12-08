# Mathematical Specification — Vector Memory Core

This document specifies the mathematics this library implements, independent
of any embedding model, machine-learning framework, or platform. Everything
here is stated for vectors in ℝ^d treated as points on the unit hypersphere
S^(d−1) after L2 normalization.

## 1. Geometry: why cosine, and what uniformity implies

Semantic embedding spaces (contrastively trained or otherwise) place meaning
in direction, not magnitude. The retrieval primitive is therefore the angular
structure of S^(d−1): similarity(x, y) = ⟨x/|x|, y/|y|⟩ = cos θ.

Wang & Isola (CVPR 2020) prove contrastive objectives optimize (a) alignment
of positive pairs and (b) uniformity of the feature distribution on S^(d−1).
Uniformity implies the **band compression phenomenon**: the similarity of
irrelevant pairs concentrates in a narrow band around orthogonality, so the
entire usable ranking signal occupies a small bandwidth B (empirically
0.02–0.05 in cosine units for MobileCLIP-S0). Consequences:

- Absolute thresholds are degenerate; only rank order is informative.
- Cross-query comparability requires calibration against the per-query null
  distribution (implemented as z-scoring in `NullDistribution`).

## 2. Theorem 1 — the quantization feasibility condition

Let Q be a quantization estimator of cos θ with per-estimate noise standard
deviation σ(d, q) depending on dimension d and bit budget q. Then ranking
inside a band of width B is preserved only if

    σ(d, q) / B ≲ 0.5          (feasibility condition)

**Proof sketch.** Ranking two items whose true cosines differ by Δ requires
the estimator's error on their difference, bounded by ~2σ independent noise,
not to exceed Δ. Since within-band separations are at most B, requiring
2σ ≤ B gives the stated ratio; the empirical validation (§5) confirms the
threshold behavior around 0.5–1. ∎

## 3. Corollary — binary quantization is infeasible for compressed bands

For one-bit-per-dimension quantization of nearly-orthogonal unit vectors,
bit agreements are Binomial(d, p) with p = 1 − θ/π (Charikar, STOC 2002).
Near orthogonality p ≈ 1/2, and the delta method on cos θ̂ = cos(π(1 − p̂))
yields

    σ_binary(d) = π·√(p(1−p)/d) ≈ π/(2√d)

At d = 512: σ ≈ 0.069. With B ≈ 0.02–0.05, the ratio is 1.4–3.5 — far above
the feasibility threshold. **No rotation, calibration, or implementation
improvement can repair this**: the information budget of d bits is the wall.
Random orthogonal rotation (RaBitQ, SIGMOD 2024) tightens the worst-case
bound by uniformizing coordinate magnitudes but cannot increase the bit
budget; empirically it performs no better inside compressed bands
(measured: agreement 0.40 vs 0.60 unrotated — both infeasible).

Binary quantization remains correct as a *candidate-generation* filter when
followed by exact re-ranking with generous over-fetch, because noise is
zero-mean and true positives cluster in the upper tail.

## 4. Scalar quantization: the feasible design point

Uniform per-vector scalar quantization to b bits per coordinate has noise
σ_int8 ≈ c/(2^b·√d) with a small constant c from the rounding process — for
b = 8 and d = 512, roughly two orders of magnitude below binary noise and
comfortably inside the feasibility condition. Measured recall@5 agreement
with exact cosine: **0.90** at 4× compression. This is the library's default
compressed representation.

## 5. Empirical validation matrix

Measured on 41 real-world screenshots embedded with MobileCLIP-S0, 8 natural
queries, exact float cosine as ground truth (validation harness, Apple
silicon VM):

| estimator          | compression | scan speed | recall@5 agreement |
|--------------------|-------------|------------|--------------------|
| raw sign bits      | 32×         | 90×        | 0.60               |
| Hadamard sign bits | 32×         | 90×        | 0.40               |
| int8 absmax        | 4×          | SIMD-bound | 0.90               |

Scaling validation (in-repo Benchmark executable, d=512 clustered
hypersphere, recall@10 against exact brute force, Apple silicon VM):

| corpus  | brute ms/query | HNSW recall@10 | HNSW µs/query | int8 recall@10 |
|---------|----------------|----------------|---------------|----------------|
| 1,000   | 0.16           | 1.000          | 148           | 0.920          |
| 10,000  | 1.38           | 0.990          | 263           | 0.930          |
| 100,000 | 16.62          | 0.930          | 250           | 0.915          |

(post-SIMD numbers, round 3: portable SIMD8 dot product — measured 4.2× on
the isolated kernel — cut HNSW construction at 100k from 61s to 18.5s at
M=16, brute scan by 2.3×, and query latency to 148–250µs. Recall unchanged:
the optimization is pure performance, zero semantic effect. Notable: at 1k
brute force (160µs) now matches HNSW query latency (148µs), strengthening
the small-scale brute-force recommendation.)

HNSW query latency grows 218→435µs across a 100× corpus increase — the
logarithmic scaling claim, verified empirically. Insertion-order robustness
verified: clustered-order recall 0.973 vs shuffled-order 1.0 at 10k (random
order is mildly beneficial, consistent with the literature). Two defects
were caught by this harness during validation: a noise-dominance data
generation bug masquerading as recall collapse, and a broken external-id
mapping in the index API — both fixed, both now regression-tested.

## 6. Graph indexing — HNSW

Layered navigable small-world graphs (Malkov & Yashunin, TPAMI 2020).
Exponentially decaying layer assignment yields logarithmic greedy descent;
the algorithm-4 neighbor-selection heuristic with keepPrunedConnections
backfill is required for connectivity under clustered data — dropping
dominated candidates entirely is a connectivity-collapsing defect (verified
empirically: recall 0.81 → 0.92+ after the fix). ef must scale as
Θ(log n) to hold recall constant as the index grows.

## 7. Scale decision procedure

Given corpus size n, dimension d, band width B:

1. n·d·4 bytes small (≲ 40 MB): brute-force float — exact, simplest, fast.
2. Larger: int8-quantized scan or HNSW over float/int8 vectors.
3. Beyond memory for int8: binary candidate generation with over-fetch
   factor ≥ 10× and exact float re-ranking of survivors.

Nothing above depends on how the vectors were produced. Any embedding
source — neural, hand-crafted, hashed — that places meaning in direction is
a valid input.

## 8. Scalar versus vector quantization — the ScaNN analysis (added 2026-12-03)

ScaNN (Guo et al., ICML 2020, arXiv 1908.10396) establishes that minimizing
reconstruction error is the wrong objective for inner-product retrieval:
the correct loss is **anisotropic** — the query-parallel component of the
quantization residual corrupts the inner product directly, while the
orthogonal component mostly does not, so optimal codebooks penalize the
parallel component more (their η-weighted loss, O(kd + n) lookup-table
inference).

Careful reading yields two conclusions for this library:

**1. The anisotropic correction is a property of vector (codebook)
quantization, not scalar quantization.** Scalar quantization error is
independent per coordinate with zero mean; its projection onto any fixed
query direction has expectation zero and variance σ²/d — the noise is
isotropic by construction, so there is no parallel component to over-penalize
at design time. The anisotropic insight does not overturn the int8 design;
it explains why codebook methods (PQ/OPQ) need learned rotations and
loss-aware training to compete at all.

**2. L2 normalization neutralizes ScaNN's norm-aware correction.** ScaNN's
analysis weights quantization precision by database vector norms because in
maximum inner product search high-norm items dominate. On the hypersphere
all norms are one — cosine retrieval is exactly the case where this
correction vanishes, leaving only the residual-direction effect of §8.1,
which is zero-mean for scalar quantization. Conclusion: for unit-norm
cosine retrieval, uniform scalar quantization is not merely convenient but
structurally appropriate; the remaining design lever is bit width, and the
feasibility condition of theorem 1 governs it.

The cost paid for vector quantization — a learned codebook, a training
corpus, rotational optimization (OPQ) — buys compression ratios scalar
quantization cannot reach (PQ achieves effective 8×-64× over int8 at
comparable recall on billion-scale benchmarks). That trade is correct only
at scales this library's decision procedure (§7) already routes to dedicated
infrastructure. For embedded, on-device, embedding-source-agnostic retrieval,
scalar quantization's deterministic zero-training properties dominate.

## 9. Product quantization — what we consciously did not implement (added 2026-12-03)

Jégou, Douze & Schmid, "Product Quantization for Nearest Neighbor Search"
(TPAMI 2011), is the reference frame for all codebook quantization: split
the d-dimensional vector into m subvectors, quantize each independently
with a k-means codebook of 256 centroids (one byte per subvector), and score
by asymmetric distance computation — a precomputed query-to-centroid lookup
table per subspace, so each database vector costs m table lookups rather
than a d-dimensional multiply. Compression is d/m bytes per vector (e.g. 64
bytes at m=64 for d=512 float32, matching binary at far better accuracy);
OPQ (Ge et al., TPAMI 2013) adds a learned rotation that redistributes
variance across subspaces to minimize reconstruction error, and ScaNN (§8)
replaces the reconstruction objective with an anisotropic retrieval-aware
one.

Three properties decide when PQ is the right tool, and all three argue
against it for this library's target envelope:

1. **Codebooks are trained, not derived.** k-means over a representative
   corpus couples the index format to the data distribution — retrain when
   the corpus drifts. Scalar quantization is distribution-free: the format
   is fully specified by the vector itself, which is what makes this library
   embedding-source-agnostic in practice rather than in slogan.
2. **ADC error is structured, not uniform.** Subvector centroids produce
   piecewise-constant approximations whose error concentrates in high-
   density regions — exactly where tight-cluster ranking happens. The int8
   measurements in §5 (0.915–0.93 recall@10 agreement at scale) are the
   level PQ reaches only with OPQ rotation plus anisotropic training; the
   marginal compression win (2× over int8 at m=256... in practice parity
   at m=64) does not pay for the training pipeline at our scales.
3. **The IVF combination reintroduces the infrastructure we avoid.** PQ at
   billion scale is really IVFADC — inverted-index partitioning with PQ
   residual coding — a database architecture, not a library primitive.

PQ is documented here because the decision procedure in §7 routes to it:
when corpus size exceeds memory for int8 AND retraining is acceptable AND a
training corpus exists, PQ/OPQ with anisotropic loss is the correct answer —
in a dedicated vector database, not embedded in an application.

## 10. Dense multi-vector memory — late interaction under compression (added 2026-12-08)

Single-vector contrastive embeddings collapse an image into one point on the
hypersphere. That representation is efficient but structurally lossy for
object-local and compositional queries: “red arrow”, “black speaker”, and
other attribute-object bindings depend on where evidence occurs, not merely
on whether all concepts occur somewhere in the global mixture. FILIP
(arXiv 2111.07783) formalized token-wise late interaction; SPARC
(arXiv 2401.09865) learned sparse token-region alignment; FG-CLIP
(arXiv 2505.05071) showed that region captions and attribute-level hard
negatives materially improve fine-grained alignment. The common mathematical
object is a field of local vectors rather than one global vector.

For a record with patch vectors p₁…pₘ and query vector q, the core local
evidence is the mean of the top-k patch similarities:

    E(q, P) = mean_{j in TopK} cos(q, p_j)

Top-k is a bias-variance compromise: max is dominated by estimator noise and
unrelated clutter; averaging all patches dilutes a small object back toward
the global representation. k=5 over a 14×14 CLIP patch grid is small enough
to preserve locality and large enough to average quantization noise.

### Compression decision

Dense fields are memory-bound before they are compute-bound. A 14×14 field
of 512-dimensional float32 patches costs 401,408 bytes per image. The
2026-12 FG-CLIP probe compared the plausible compression families on real
Catro screenshots and controlled hard negatives:

- binary bit-bit cosine and a simplified RaBitQ asymmetric estimator are
  mathematically attractive but too noisy for close object negatives: they
  reorder `speaker` / `black speaker` and inflate unrelated editor patches;
- query-independent patch pruning is lossy because the crucial object may
  occupy only a few non-salient patches; norm, uniform-grid, and
  farthest-point subsets all degraded at least one hard-negative target;
- scalar quantization is simple and accurate at 5–6 bits, but costs
  62–75 KB per image field;
- product quantization with 256 two-dimensional subspaces is the current
  accuracy/memory frontier.

Held-out PQ validation used 40 images for training and 40 disjoint images
for evaluation (7,840 training patches). With 64 centroids per 2D subspace,
mean absolute patch-score error was 0.0040, p95 0.0047, and top-10 patch
agreement 0.846. With 128 centroids, error fell to 0.0029 and agreement rose
to 0.878; with 256 centroids, error was 0.0021 and agreement 0.915. On the
controlled target probe all three variants kept `speaker` and
`black speaker` dense evidence on the correct photo first. Codes are bit
packed, so m=256 costs:

    k=64:  6 bits × 256 codes × 196 patches / 8 = 37,632 bytes/image
    k=128: 7 bits × 256 codes × 196 patches / 8 = 43,904 bytes/image
    k=256: 8 bits × 256 codes × 196 patches / 8 = 50,176 bytes/image

This overturns the earlier blanket “no PQ” position in §9 for one narrow
reason: dense multi-vector memory multiplies vector count by two orders of
magnitude. At that point a trained codebook stops being optional vector-
database infrastructure and becomes the minimum viable representation. The
codebook is still explicit, serializable, and model-versioned; it is not
hidden global state or a per-user training dependency.

### Scoring boundary

Asymmetric scoring is mandatory: the query remains exact and only database
patches are quantized. Quantizing both sides needlessly doubles estimator
noise. Dense evidence may correct a global score, but it must not replace it
without corpus calibration — cluttered editor images produce nonzero patch
responses to absent concepts. Within-image top-k z-scores are diagnostics,
not confidence. Product integration therefore uses dense evidence only as a
conservative residual/arbiter together with the exact or int8 global score
and the query-specific corpus null distribution.

Release-mode measurement on the cloud-Mac lane (2026-12-08) gives 69.7 µs
per 14×14 record for direct bit-packed m=256/k64 scanning after one query
lookup table has been built. Dense scanning is therefore a re-ranking
operation over globally plausible candidates, not a full-corpus replacement
for global retrieval: scanning every record costs about 70 ms at 1,000
images, while re-ranking the top 50 costs about 3.5 ms. This operational
boundary follows the same arbitration theory as the scoring boundary and is
a product constraint, not an optional optimization detail.

This module does not claim that dense patches solve compositional
understanding. It supplies the missing mathematical substrate — compact
multi-vector storage, asymmetric scoring, distributional evidence, and
residual fusion — so a fine-grained model can be evaluated honestly instead
of being approximated by pooling hacks.

### Spatial compactness (v1.2.0)

Dense evidence also reports the RMS spread of the top-k patch positions in
row-major patch-grid coordinates. This is not another similarity score: two
records can have the same top-k cosine mean while one concentrates evidence
on a coherent object and the other spreads it across unrelated text/background
patches. FG-CLIP lane evidence on 2026-12-08 made the distinction concrete:
the correct speaker photograph had top-5 spread about 2–3 grid units, while
text-strip and UI false positives were commonly diffuse at 5–7 units. Spread
must remain secondary arbitration evidence because large or elongated objects
can legitimately activate a wide support region.


## 11. Stability declaration (2026-12-03)

After three validation rounds the library declares stability for the
following envelope, with every claim backed by the in-repo Benchmark
executable or regression tests:

**Verified properties**
- Exactness: brute-force cosine is the reference implementation; all
  approximate structures are validated against it (never assumed correct)
- HNSW recall@10: 1.000 @ 1k, 0.980 @ 10k, 0.930 @ 100k corpus, tight-cluster
  d=512 regime; insertion-order independent (0.973 clustered vs 1.0 shuffled)
- HNSW scaling: query latency grows 238→365µs across 100× corpus growth —
  the logarithmic claim, empirically verified
- int8 recall@10 agreement with exact cosine: 0.915–0.93 across scales
- ef plateau: recall saturates regardless of search width beyond ef≈365 at
  100k — consumers must not expect recall fixes from ef tuning
- deletion: tombstone semantics, O(1), no result underfill, rebuild guidance
  at 50% tombstone fraction

**Known limitations, consciously accepted**
- Build cost at 100k is 18–45s depending on M (post-SIMD) — acceptable for incremental
  insertion (≈1ms/item) but batch construction of very large corpora should
  be budgeted; this is the price of exact-distance construction in scalar
  Swift and can be SIMD-accelerated later without API change
- recall@10 ≈ 0.93 is the practical ceiling in the tight-cluster high-dim
  regime regardless of ef/M (measured non-monotonic within build variance)
  — applications needing exactness must re-rank or use brute force
- int8 scan is scalar Swift; platform SIMD shims are a drop-in acceleration
  that does not change any semantic property

**Out of scope by design**: binary-only multi-vector retrieval, GPU
execution, distributed indexes, learned index structures. Product quantization
is in scope only for dense patch memory where the multiplication of vector
count makes a trained codebook empirically necessary (§10); it is not the
default representation for single global embeddings.
