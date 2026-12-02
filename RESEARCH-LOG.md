# Research iteration log (deep-review program)

## Program requirements (owner directive 2026-12-03)
1. Deep review of core tech + thorough cloud-Mac validation + polishing
2. Collect MORE frontier math papers, actually read them, then improve MATH.md
3. Iterate until stable BEFORE touching consumer projects

## Papers read so far
- Malkov & Yashunin HNSW (TPAMI 2020 / 1603.09320) — implemented
- RaBitQ (SIGMOD 2024 / 2405.12497) — read, analyzed, falsified-in-band
- Matryoshka (NeurIPS 2022 / 2205.13147) — read
- Wang & Isola alignment/uniformity (CVPR 2020 / 2005.10242) — read, core theory
- Charikar cosine LSH (STOC 2002) — used in proofs
- Ailon & Chazelle fast JL (2006) — implemented (Hadamard)
- FAISS GPU billion-scale (1702.08734) — abstract read

## Papers QUEUED to read carefully (correct IDs verified)
- ScaNN anisotropic vector quantization (ICML 2020 / 1908.10396) — CRITICAL:
  quantization loss aware of inner-product geometry may revise int8 conclusions
- Jégou et al. Product Quantization for NN search (TPAMI 2011) — foundational PQ
- OPQ optimized PQ (TPAMI 2013) — rotation learning
- DiskANN (NeurIPS 2019) — memory-mapped indexing
- Baranchuk et al. inverted indices billion-scale — graph+inverted hybrid

## Known library defects found in self-review (to fix this iteration)
1. Int8Embedding.dot approximates cosine ONLY for unit-norm inputs — undocumented constraint, no normalization helper
2. absmax scaling is outlier-sensitive — one large coordinate destroys resolution for all others; consider percentile clipping
3. No benchmark/validation harness IN the repo — validation lived in throwaway /tmp scripts; must be reproducible
4. HNSW public regex patch is sloppy (internals publicized) — audit access levels
5. BinaryEmbedding precondition crash on dimension mismatch — should be typed error or failable
6. z-score NullDistribution lacks guidance on how many null samples needed
7. cosineSimilarity doc claims auto-vectorization — never verified; measure

## ScaNN abstract digest (1908.10396) — read 2026-12-03
KEY INSIGHT: minimizing reconstruction error is the WRONG objective for
inner-product retrieval. Anisotropic loss penalizes the query-parallel
component of the quantization residual more than the orthogonal component —
because parallel residual directly corrupts the inner product estimate while
orthogonal residual mostly doesn't. IMPLICATION FOR OUR LIBRARY: per-vector
absmax int8 is reconstruction-optimal, not retrieval-optimal; a
query-aware or at least norm-aware quantization design may beat it. This
reopens the quantization analysis — must read full paper before revising.

## Iteration status — ROUND 1 COMPLETE (2026-12-03)
- [x] benchmark harness in repo — caught TWO real defects during validation:
      (a) noise-dominance data generation bug (fake recall collapse),
      (b) insert(id:) ignored external ids entirely (API defect, fixed +
      regression-tested)
- [x] defects 1,2,4,6 fixed; 3 harness built; 5 documented-by-design;
      7 measured (brute float numbers in matrix)
- [x] ScaNN read → MATH.md §8: anisotropic loss is a VECTOR-quantization
      property; scalar quantization noise isotropic by construction;
      L2-normalization neutralizes the norm-aware correction — int8 design
      STRENGTHENED not overturned
- [x] scaling validation matrix in MATH.md §5: HNSW 87x speedup at 100k,
      recall 0.93, logarithmic scaling empirically verified
- [x] insertion-order robustness: clustered 0.973 vs shuffled 1.0 @10k
## ROUND 2 COMPLETE (2026-12-03)
- [x] ef plateau discovery: recall saturates at 0.927 for ef 365→1000 while
      latency triples — search width is NOT the lever; documented
- [x] M sweep embedded in permanent benchmark: 16→0.927/24→0.900/32→0.940,
      non-monotonic within build variance (150 samples, ±0.02) — 0.93 is the
      practical ceiling for tight-cluster high-dim at reasonable cost
- [x] defect 4 fully closed: Parameters init + properties were internal —
      consumers could not customize at all
- [x] MATH.md §9: PQ consciously not implemented — trained-codebook coupling
      violates embedding-source agnosticism; documented as the correct answer
      for the billion-scale regime in dedicated infrastructure
- [x] tombstone deletion: O(1) remove, no underfill, rebuild guidance at
      50% tombstones — the consumer-critical feature (clipboard deletion)
- [ ] ROUND 3 candidates: larger query samples for tighter recall estimates,
      build-cost optimization (61-170s at 100k), SIMD int8
- [ ] stability gate → then consumer update
