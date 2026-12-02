import Foundation

/// Hierarchical Navigable Small World approximate nearest-neighbor index,
/// after Malkov & Yashunin ("Efficient and robust approximate nearest
/// neighbor search using Hierarchical Navigable Small World graphs",
/// IEEE TPAMI 2020 / arXiv 1603.09320).
///
/// The index incrementally builds a layered set of proximity graphs. Each
/// element's maximum layer is drawn from an exponentially decaying
/// distribution, so upper layers hold long-range links and layer zero holds
/// everything — search descends greedily from the sparse top, which is what
/// yields logarithmic scaling. Neighbor selection uses the paper's heuristic
/// (algorithm 4), which keeps the graph connected under clustered data.
///
/// Distance is cosine over L2-normalized vectors — the geometry of
/// multimodal embedding spaces, where magnitude carries no meaning.
public struct HNSWIndex: Sendable {

    public struct Parameters: Sendable {
        /// Max connections per element per layer (paper's M). Higher is
        /// denser: better recall, slower queries, more memory.
        public var maxConnections = 16
        /// Dynamic candidate list size during construction (efConstruction).
        public var constructionCandidateCount = 128
        /// Level-generation multiplier: 1/ln(M) per the paper.
        public var levelMultiplier: Double {
            1.0 / log(Double(maxConnections))
        }
        public static let `default` = Parameters()

        public init(maxConnections: Int = 16, constructionCandidateCount: Int = 128) {
            self.maxConnections = maxConnections
            self.constructionCandidateCount = constructionCandidateCount
        }
    }

    public struct SearchResult: Equatable, Sendable {
        public let id: Int
        public let distance: Float
    }

    private struct Element {
        /// Caller-supplied identity. Returned in search results so consumers
        /// can map hits back to their own records; defaults to the insertion
        /// ordinal when not supplied.
        let externalID: Int
        let vector: [Float]
        let maxLayer: Int
        /// Per-layer adjacency; index 0 is the base layer.
        var neighbors: [[Int]]
    }

    private var elements: [Element] = []
    private var entryPoint: Int?
    private var maximumLevel = 0
    public let parameters: Parameters
    public let dimensions: Int
    private var rngState: UInt64

    public var count: Int { elements.count }

    public init(dimensions: Int, parameters: Parameters = .default, seed: UInt64 = 42) {
        precondition(dimensions > 0)
        self.dimensions = dimensions
        self.parameters = parameters
        self.rngState = seed &* 6364136223846793005 &+ 1442695040888963407
    }

    /// Cosine distance in [0, 2] for unit vectors; inputs are normalized at
    /// insertion so inner product is cosine similarity.
    private func distance(_ a: [Float], _ b: [Float]) -> Float {
        var dot: Float = 0
        for index in 0..<dimensions {
            dot += a[index] * b[index]
        }
        return max(0, 1 - dot)
    }

    private mutating func drawLevel() -> Int {
        // Exponentially decaying layer assignment: -ln(U) * mL, the paper's
        // scale-separating distribution. SplitMix64 supplies the uniform.
        rngState &+= 0x9E3779B97F4A7C15
        var z = rngState
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        z = z ^ (z >> 31)
        let uniform = Double(z >> 11) / Double(1 << 53)
        return Int(-log(max(uniform, 1e-12)) * parameters.levelMultiplier)
    }

    private static func normalized(_ vector: [Float]) -> [Float] {
        var norm: Float = 0
        for value in vector { norm += value * value }
        guard norm > 0 else { return vector }
        let scale = 1 / sqrt(norm)
        return vector.map { $0 * scale }
    }

    /// External ids logically removed from the index. HNSW graphs do not
    /// support structural node removal without risking connectivity, so
    /// deletion is a tombstone: the element stops appearing in results but
    /// remains part of the routing graph — which is actually beneficial,
    /// since its links still serve connectivity. The documented maintenance
    /// contract: when tombstones exceed roughly half the corpus, rebuild.
    private var tombstonedIDs: Set<Int> = []

    /// External id → internal element index, maintained at insertion so
    /// removal stays O(1) instead of scanning the corpus.
    private var elementIndexByExternalID: [Int: Int] = [:]

    /// Logically remove an element by its external id. Returns true when the
    /// id was present. O(1) — no graph surgery.
    public mutating func remove(id: Int) -> Bool {
        guard elementIndexByExternalID[id] != nil, !tombstonedIDs.contains(id) else { return false }
        tombstonedIDs.insert(id)
        return true
    }

    /// Fraction of tombstoned elements — the rebuild signal.
    public var tombstoneFraction: Double {
        guard !elements.isEmpty else { return 0 }
        return Double(tombstonedIDs.count) / Double(elements.count)
    }

    public mutating func insert(id: Int? = nil, vector: [Float]) -> Int {
        precondition(vector.count == dimensions)
        let elementID = elements.count
        let level = drawLevel()
        let vector = Self.normalized(vector)
        var element = Element(
            externalID: id ?? elementID,
            vector: vector,
            maxLayer: level,
            neighbors: Array(
                repeating: [],
                count: level + 1
            )
        )
        elements.append(element)
        elementIndexByExternalID[element.externalID] = elementID

        guard let entry = entryPoint else {
            entryPoint = elementID
            maximumLevel = level
            return element.externalID
        }

        var nearest = entry
        // Greedy descent through layers above the element's own: only the
        // single closest element matters, per the paper's algorithm 1.
        if level < maximumLevel {
            for layer in stride(from: maximumLevel, through: level + 1, by: -1) {
                nearest = greedyClosest(from: nearest, to: vector, layer: layer)
            }
        }

        let connectFrom = min(level, maximumLevel)
        for layer in stride(from: connectFrom, through: 0, by: -1) {
            let candidates = searchLayer(
                query: vector,
                entryPoints: [nearest],
                candidateCount: parameters.constructionCandidateCount,
                layer: layer
            )
            let selected = selectNeighborsHeuristic(
                candidates: candidates,
                vector: vector,
                maximumCount: parameters.maxConnections,
                layer: layer
            )
            element.neighbors[layer] = selected
            for neighbor in selected {
                var adjacency = elements[neighbor].neighbors[layer]
                if !adjacency.contains(elementID) {
                    adjacency.append(elementID)
                    if adjacency.count > parameters.maxConnections {
                        // Prune the overflowing neighbor list back to the
                        // heuristic-selected best M, keeping bidirectionality
                        // approximately symmetric as the paper intends.
                        let neighborVector = elements[neighbor].vector
                        let rescored = adjacency.map { candidate in
                            (
                                candidate,
                                distance(neighborVector, elements[candidate].vector)
                            )
                        }.sorted { $0.1 < $1.1 }
                        let kept = selectNeighborsHeuristic(
                            candidates: rescored,
                            vector: neighborVector,
                            maximumCount: parameters.maxConnections,
                            layer: layer
                        )
                        adjacency = kept
                    }
                    elements[neighbor].neighbors[layer] = adjacency
                }
            }
            if let closest = candidates.first {
                nearest = closest.0
            }
        }

        elements[elementID] = element
        if level > maximumLevel {
            maximumLevel = level
            entryPoint = elementID
        }
        return element.externalID
    }

    /// Algorithm 2: greedy layer walk. Returns the single closest element.
    private func greedyClosest(from start: Int, to query: [Float], layer: Int) -> Int {
        var current = start
        var currentDistance = distance(query, elements[current].vector)
        var improved = true
        while improved {
            improved = false
            guard layer < elements[current].neighbors.count else { break }
            for neighbor in elements[current].neighbors[layer] {
                let neighborDistance = distance(query, elements[neighbor].vector)
                if neighborDistance < currentDistance {
                    current = neighbor
                    currentDistance = neighborDistance
                    improved = true
                }
            }
        }
        return current
    }

    /// Algorithm 2's full form: best-first beam search within one layer,
    /// tracking the `candidateCount` closest results seen so far. Both the
    /// frontier and the result window are maintained insertion-sorted —
    /// the candidate count is small (tens), so linear insertion beats the
    /// constant factors of heap machinery while keeping the loop honest.
    private func searchLayer(
        query: [Float],
        entryPoints: [Int],
        candidateCount: Int,
        layer: Int
    ) -> [(Int, Float)] {
        var visited: Set<Int> = Set(entryPoints)
        var frontier: [(Int, Float)] = []
        var results: [(Int, Float)] = []

        func insertSorted(
            _ pair: (Int, Float),
            into list: inout [(Int, Float)]
        ) {
            var position = list.count
            while position > 0, list[position - 1].1 > pair.1 {
                position -= 1
            }
            list.insert(pair, at: position)
        }

        for entry in entryPoints {
            let entryDistance = distance(query, elements[entry].vector)
            insertSorted((entry, entryDistance), into: &frontier)
            insertSorted((entry, entryDistance), into: &results)
        }
        var worstResultDistance = results.last?.1 ?? .infinity

        while !frontier.isEmpty {
            let (closest, closestDistance) = frontier.removeFirst()
            if closestDistance > worstResultDistance,
               results.count >= candidateCount {
                break
            }
            guard layer < elements[closest].neighbors.count else { continue }
            for neighbor in elements[closest].neighbors[layer]
            where !visited.contains(neighbor) {
                visited.insert(neighbor)
                let neighborDistance = distance(query, elements[neighbor].vector)
                if neighborDistance < worstResultDistance
                    || results.count < candidateCount {
                    insertSorted((neighbor, neighborDistance), into: &frontier)
                    insertSorted((neighbor, neighborDistance), into: &results)
                    if results.count > candidateCount {
                        results.removeLast()
                    }
                    worstResultDistance = results.last?.1 ?? .infinity
                }
            }
        }
        return results
    }

    /// Algorithm 4: heuristic neighbor selection. Extends the candidate list
    /// only with elements closer to the query than to any already-selected
    /// neighbor, which spreads connections across directions instead of
    /// collapsing onto the nearest cluster.
    private func selectNeighborsHeuristic(
        candidates: [(Int, Float)],
        vector: [Float],
        maximumCount: Int,
        layer: Int
    ) -> [Int] {
        var input = candidates.sorted { $0.1 < $1.1 }
        var selected: [(Int, Float)] = []
        var dominated: [(Int, Float)] = []
        while !input.isEmpty, selected.count < maximumCount {
            let (candidate, candidateDistance) = input.removeFirst()
            var isDominated = false
            for (chosen, _) in selected {
                let separation = distance(
                    elements[candidate].vector,
                    elements[chosen].vector
                )
                if separation < candidateDistance {
                    isDominated = true
                    break
                }
            }
            if isDominated {
                dominated.append((candidate, candidateDistance))
            } else {
                selected.append((candidate, candidateDistance))
            }
        }
        // Paper algorithm 4 with keepPrunedConnections: when the heuristic
        // starves the list (clustered data), backfill from the closest
        // dominated candidates so graph connectivity never collapses.
        if selected.count < maximumCount {
            for (candidate, _) in dominated where selected.count < maximumCount {
                selected.append((candidate, 0))
            }
        }
        return selected.map(\.0)
    }

    /// Query the index. `candidateCount` (ef) trades recall for latency;
    /// the paper's guidance is ef >= k, with ef = k already strong.
    public func query(
        vector: [Float],
        count: Int,
        candidateCount: Int? = nil
    ) -> [SearchResult] {
        precondition(vector.count == dimensions)
        guard let entry = entryPoint else { return [] }
        let query = Self.normalized(vector)
        let scaledFloor = 32 + 20 * (elements.count > 1 ? Int(log2(Double(elements.count))) : 0)
        let ef = max(count, candidateCount ?? max(count, scaledFloor))

        var nearest = entry
        for layer in stride(from: maximumLevel, through: 1, by: -1) {
            nearest = greedyClosest(from: nearest, to: query, layer: layer)
        }
        let found = searchLayer(
            query: query,
            entryPoints: [nearest],
            candidateCount: ef,
            layer: 0
        )
        // Tombstone filtering happens before truncation: filtering after
        // prefix(count) would silently underfill results whenever a deleted
        // element ranks inside the top-k.
        var results: [SearchResult] = []
        for (elementIndex, distance) in found {
            let external = elements[elementIndex].externalID
            guard !tombstonedIDs.contains(external) else { continue }
            results.append(SearchResult(id: external, distance: distance))
            if results.count == count { break }
        }
        return results
    }
}
