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
