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

## Iteration status
- [ ] benchmark harness in repo (recall + latency + compression vs corpus size)
- [ ] fix defects 1-7
- [ ] read ScaNN + PQ papers, revise MATH.md if conclusions change
- [ ] stability gate: reproducible validation matrix in CI-like script
- [ ] only then update consumer (Catro)
