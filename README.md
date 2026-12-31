# ds-app

A dependency-free JavaScript library of data structures, implemented from the
*Handbook of Data Structures and Applications* (Dinesh P. Mehta and Sartaj Sahni,
eds.). It covers all 38 structure parts of the book with one consistent API,
documented complexity guarantees, and tests that pin behavior to the published
algorithms. The book's application areas are included as well: A1 (IP router
tables), A2 (multi-dimensional packet classification), A3 (dynamic web graph), A4 (VLSI
layout), A5 (floorplan representation), A6 (computer graphics), A7 (GIS), A8 (collision
detection), A9 (computational geometry), A10 (text retrieval), A11 (image data structures),
A12 (data mining), A13 (compression), A14 (route planning), A15 (caching and simulation), A16 (NPC crowd pathfinding), A17 (Black-Scholes-Merton option pricing and Greeks), and A18 (stereo vision and feature matching) are implemented. The Part 39 numeric
extension is implemented: its matrix container layer (dense, banded, sparse,
structured, and low-rank matrices), dense and sparse decompositions (LU, QR, Cholesky, SVD,
symmetric eigen, Schur, generalized eigen for SPD `B`), Krylov subspaces,
FFT/spectral plans (arbitrary-length FFT, real FFT, convolution, DCT, windows,
STFT, and power-spectral-density helpers), polynomials, Chebyshev series,
multipoint evaluation, Sturm sequences, root finders, sparse iterative solvers
(preconditioned CG, restarted GMRES, BiCGSTAB), adaptive quadrature
(Gauss–Legendre/Gauss–Kronrod rules and adaptive refinement), and ODE
integrators (RK4, Dormand–Prince, implicit Euler) are implemented in
`ds-app/numeric`. The Part 40 calculus layers (`Dual`, `TaylorSeries` jets, finite-difference
stencils/plans, Richardson tables, Chebyshev spectral differentiation, sampled
curves with cumulative integrals, unified quadrature rules, composite
quadrature, Romberg tables, sampled integration, and tableau-driven ODE
integration with dense output, step-size controllers, and event detection) are
implemented in `ds-app/calculus`. The Part 41 folded extensions
(`FenwickTree2D` and `SparseTable2D` in `ds-app/interval-trees`, `MonotonicWindow`
and `slidingExtremum1D`/`slidingExtremum2D` in `ds-app/lists`, and `FFTPlan2D` in
`ds-app/numeric`) are implemented, and the Part 41 raster, filtering,
window-query, scale-space, feature, and descriptor layer (`Raster`,
`SeparableKernel`, `SummedAreaTable`, `ScaleSpacePyramid`, `KeypointSet`,
`DescriptorMatrix`, `BinaryDescriptorSet`, and `describeKeypoints` in
`ds-app/vision`) is implemented. `describeKeypoints` assigns orientations and
computes SIFT/RootSIFT float descriptors or BRIEF/ORB binary descriptors.
The descriptor indexes (`LinearDescriptorIndex`, `RandomizedKdForest`,
`HNSWIndex`, `IVFPQIndex`, and `MultiIndexHash`) and `VocabularyTree` are also
implemented in `ds-app/vision`, as are the stereo and grid optimization layer
(`CostVolume`, `GridMaxFlow`, `GridMRF`, and `HoughAccumulator`) and the
geometry layer (`SO3`, `SE3`, `BlockSparseMatrix`, and
`SchurComplementSolver`). The Part 42 reconstruction camera, point-cloud, voxel-volume, and mesh layer
(`PinholeCamera`, `PointCloud`, PLY `readPly`/`writePly` for clouds and meshes,
`DenseVoxelGrid`, `VoxelBlockHash`, `traverseVoxels`, `TSDFVolume`,
`TriangleMesh`, `HalfEdgeMesh`, `marchingCubes`, and `smoothMesh`, plus the
registration layer `RegistrationTarget`, `icp`, `projectiveIcp`, and
`alignPoints`, plus the minimal pose solvers (`fivePointEssential`,
`sevenPointFundamental`, `decomposeEssential`, `selectPoseByCheirality`, and
`triangulate`), in `ds-app/reconstruction`) is implemented. The application A18 (stereo vision and feature matching) is implemented in
`ds-app/applications/stereo-vision`; A19 (image matching) is proposed and
documented but not yet implemented.
- **Zero runtime dependencies.** Plain ES2022 modules that run in browsers, Node,
  Deno, and Bun.
- **Minified and tree-shakeable.** One subpath export per part, with shared code
  split into common chunks, so importing `lists` never pulls in `r-trees`.
- **Typed.** Authored in TypeScript; declarations ship for every public symbol.
- **Verified.** Every structure exposes `validate()` and is differential-tested
  against a naive reference model.

---

## Installation

```sh
npm install ds-app
```

The package is ESM-only (`"type": "module"`).

## Quick start

```js
import { BinaryHeap } from 'ds-app/heaps';
import { SplayTree } from 'ds-app/splay-trees';

const tasks = new BinaryHeap((a, b) => a.priority - b.priority);
tasks.push({ id: 'a', priority: 2 });
tasks.push({ id: 'b', priority: 1 });
tasks.peek(); // { id: 'b', priority: 1 }
[...tasks];   // snapshot in heap order, not sorted; never consumes the queue

const idx = new SplayTree((x, y) => x.localeCompare(y));
idx.set('gamma', 3);
idx.get('gamma'); // 3
idx.validate();   // true
```

### Importing

Import each part from its subpath, such as `ds-app/heaps` or
`ds-app/r-trees`. The subpaths are listed in the catalog below. The root
`ds-app` re-exports everything for convenience. Prefer subpaths in code that
cares about bundle size.

Each import resolves to a minified build in `dist/`. Code shared between parts,
such as `core` or a part that another part builds on, lives in shared chunks,
so loading several subpaths does not duplicate it and `instanceof` checks work
across subpaths. TypeScript picks up the matching declarations from
`dist/types/` automatically.

The root barrel renames four exports that would otherwise collide:
`external-memory`'s element-oriented `MemoryBlockStore` is exported from the
root as `ExternalMemoryBlockStore`, because `b-trees` already exports a
byte-oriented `MemoryBlockStore`; `applications/graphics`'s `RayHit` is
exported from the root as `GraphicsRayHit`, because `r-trees` already exports
a generic `RayHit`; `numeric`'s `SparseMatrix` is exported from the root as
`NumericSparseMatrix`, because `lists` already exports the teaching-oriented
sparse matrix. Import `SparseMatrix` from `ds-app/numeric` directly to get the
CSR/CSC numeric matrix; `applications/image`'s raster `RegionQuadtree` is exported from the root as
`ImageRegionQuadtree`, because Part 18 retired that legacy name (import `RegionQuadtree` from
`ds-app/applications/image` directly).

---

## Structure catalog

The numbers are the book's part numbers. Each module has a README in
`src/<module>/` with its ADT, invariants, complexity table, and examples. Its
generic contract is in [`docs/api/`](./docs/api/README.md).

### Fundamental structures

| # | Module | Contents |
|---|--------|----------|
| 1 | `lists` | Array-backed and linked lists: singly, doubly, circular, sorted, cursor, and XOR-linked lists. Ring-buffer deque with stack and queue views, order-maintenance list, generalized and orthogonal lists, merge and split. |
| 2 | `trees` | Binary and n-ary trees, traversals (pre/in/post/level, Euler tour), threaded trees, binary search tree, parent pointers, static LCA (Euler tour + RMQ, binary lifting), serialization. |
| 3 | `graphs` | Adjacency list and matrix, BFS/DFS, connected and strongly connected components, bridges and articulation points, topological sort, spanning trees, shortest paths (Dijkstra, Bellman-Ford, Floyd-Warshall, A*). Also max-flow (Edmonds-Karp, Dinic), min-cost flow, bipartite matching, Euler paths, 2-SAT, and generators. |

### Hashing and sets

| # | Module | Contents |
|---|--------|----------|
| 8 | `hash-tables` | Separate chaining, open addressing (linear, quadratic, double hashing), coalesced, Robin Hood, and cuckoo hashing. Universal and perfect hashing, extendible and dynamic hashing, ordered hash maps. |
| 24 | `sets` | Set ADT, bitsets, union-find (quick-find, quick-union, weighted, path compression), interval sets. Bloom filters (counting, partitioned, scalable), cuckoo filter, k-way merge and set operations over sorted runs. |

### Priority queues

| # | Module | Contents |
|---|--------|----------|
| 4 | `leftist-trees` | Leftist, height-biased, and weight-biased heaps; O(log n) meld; min, max, and double-ended variants. |
| 5 | `skew-heaps` | Self-adjusting meldable heap with recursive and iterative meld. |
| 6 | `heaps` | Binary and d-ary heaps, pairing, binomial, and Fibonacci heaps, indexed heaps with decrease-key, bucket queue and radix heap, calendar queue and hierarchical timing wheel. |
| 7 | `depq` | Double-ended priority queues: min-max heap, deap, interval heap, symmetric variants. |
| 13 | `mwpl-trees` | Huffman, adaptive Huffman, and length-limited Huffman coding, Hu-Tucker and Garsia–Wachs optimal alphabetic trees, minimum weighted path length trees. |

### Search trees

| # | Module | Contents |
|---|--------|----------|
| 9 | `balanced-trees` | AVL, red-black, and weight-balanced (BB[α]) trees with order statistics, range iteration, `join`/`split`, and serialization. |
| 10 | `finger-search-trees` | `LevelLinkedTree` (level-linked (2,4)-tree) and `FingerTreap`, with finger search, neighbor queries, and `join`/`splitAt`. |
| 11 | `splay-trees` | Bottom-up (`SplayTree`) and top-down (`TopDownSplayTree`) splaying with `join`/`split`. |
| 12 | `randomized` | `Treap`, `RandomizedBST`, `SkipList`, and `RandomizedMeldableHeap`, driven by a seeded xoshiro128** PRNG. |
| 14 | `b-trees` | `BTree`, `BPlusTree`, `BStarTree`, and `TwoThreeFourTree`, with bulk loading, simulated disk pages, block-transfer counters, and a Promise API. |

Every ordered tree passes one shared ordered-map conformance suite.

### String indexes

| # | Module | Contents |
|---|--------|----------|
| 22 | `tries` | `StandardTrie`, `CompressedTrie`, `PatriciaTrie`, `TernarySearchTrie`, `DoubleArrayTrie`, and `AhoCorasick`, with prefix iteration, longest-prefix match, case folding, and alphabet restrictions. |
| 23 | `suffix` | `SuffixArray` (SA-IS and prefix doubling), `SuffixTree` (Ukkonen), `LCPArray` (Kasai + RMQ), and `FMIndex` (BWT over a wavelet tree). Also pattern search, longest repeated and common substrings, and the Burrows-Wheeler transform. |

### Spatial and geometric structures

| # | Module | Contents |
|---|--------|----------|
| 15 | `spatial` | `KdTree`, `RangeTreeD`, `VantagePointTree`, `MetricTree`, `BallTree`, `CoverTree`, and `SpatialHash`, sharing one `PointIndex` contract with box, k-NN, and radius queries. |
| 16 | `pslg` | DCEL `PlanarGraph`, segment intersection, ear-clipping triangulation with holes, slab and trapezoidal-map point location, overlay. |
| 17 | `interval-trees` | Centered and augmented interval trees, interval and aggregate segment trees with lazy propagation, 1D and d-dimensional range trees, priority search tree, Fenwick tree, sparse table, RMQ. |
| 18 | `quadtrees` | Point, PR, region, and linear quadtrees, and the `Octree`. |
| 19 | `bsp` | `BSPTree` with four splitter strategies, point classification, visibility-order traversal, clipping, and CSG (union, intersection, difference). |
| 20 | `r-trees` | `RTree` (quadratic, linear, R* splits), `RPlusTree`, `RStarTree`, `HilbertRTree`, the packed `STRTree`, and `BVH` (SAH, median, and LBVH builds, refit, ray casting, pairwise overlap). |
| 21 | `approximate` | `BBDTree`, `ApproximateKdTree`, `AnnulusIndex`, and `EpsilonKernel`: epsilon-bounded range, nearest-neighbor, and annulus queries, plus core-set width, diameter, extent, and minimum enclosing ball. |

### Advanced structures

| # | Module | Contents |
|---|--------|----------|
| 25 | `dynamic-trees` | `LinkCutTree`, `EulerTourTree`, and `TopTree`: path and subtree aggregates, evert/reroot, LCA, lazy path updates. |
| 26 | `succinct` | `RankSelectBitVector`, `EliasFanoSequence`, `WaveletTree`, `WaveletMatrix`, `BalancedParenthesesTree`, and `LoudsTree`, with bit-budget accounting. |
| 27 | `integer-keys` | `VanEmdeBoasTree`, `XFastTrie`, `YFastTrie`, `FusionTree`, and `IntegerPriorityQueue`. |
| 28 | `persistent` | `PersistentList`, `PersistentVector`, `PersistentDeque`, `PersistentMap`, `PartiallyPersistentMap`, and `FullyPersistentMap`. |
| 29 | `dynamic-graphs` | `IncrementalConnectivity`, `DecrementalForestConnectivity`, `DynamicConnectivity`, `DynamicMSF`, `FredericksonMSF`, `IncrementalSSSP`, and `DynamicAPSP`. |
| 30 | `cache-oblivious` | `VebLayoutTree`, `PackedMemoryArray`, `CacheObliviousBTree`, `FunnelHeap`, `funnelSort`, and `SimulatedBlockModel` for ideal-cache transfer counting. |
| 31 | `kinetic` | `KineticSortedList`, `KineticTournament`, `KineticHeap`, and `KineticConvexHull` over polynomial trajectories, with a shared certificate event queue and flight-plan updates. |
| 32 | `pq-trees` | `PQTree`, `PCTree`, `hasConsecutiveOnes`, `isIntervalGraph`, and `testPlanarity` (embedding or Kuratowski obstruction). |
| 33 | `spatiotemporal` | `TPRTree`, `TPRStarTree`, `HistoricalRTree`, and `ThreeDRTree` for moving objects, past versions, and trajectories. |
| 34 | `external-memory` | `MemoryBlockStore` with I/O counting, `BufferTree`, `ExternalPriorityQueue`, `ExternalIntervalTree`, `ExternalPrioritySearchTree`, and `externalSort`. |
| 35 | `string-search` | `KnuthMorrisPratt`, `BoyerMoore`, `BoyerMooreHorspool`, `Sunday`, `RabinKarp`, `ZMatcher`, `ShiftOr`, and `TwoWay`, sharing one `PatternMatcher` contract. |
| 36 | `distance-oracles` | `ThorupZwickOracle`, `LandmarkOracle`, and `buildSpanner` (greedy and Baswana-Sen spanners). |
| 37 | `cuttings` | `buildCutting` ((1/r)-cuttings), `HierarchicalCutting` for point location in arrangements, `PartitionTree` and `CuttingPartitionTree` for simplex range searching. |
| 38 | `online-dictionaries` | `LcpTree` and `StringBTree`: LCP-augmented dictionaries for variable-length string keys. |

### Numeric and vision extensions

| # | Module | Contents |
|---|--------|----------|
| 39 | `numeric` | Matrix containers sharing one `NumericMatrix` contract: `DenseMatrix`/`DenseMatrixView`/`DenseVector`, `BandedMatrix`, canonical CSR/CSC `SparseMatrix` and `SparseMatrixBuilder`, `SymmetricMatrix` (dense and banded), structured `DiagonalMatrix`, `PermutationMatrix`, `ToeplitzMatrix`, `HankelMatrix`, `CirculantMatrix`, `VandermondeMatrix`, and `LowRankMatrix`. Reusable decompositions: `LUFactorization`, `CholeskyFactorization`, `QRFactorization`, `SVDFactorization`, `SymmetricEigen`, `SchurDecomposition`, `GeneralizedEigen`, plus `KrylovSubspace` (Arnoldi/Lanczos, Ritz pairs, GMRES state) and the `Complex` value type. Polynomials and multipoint evaluation: `Polynomial`, `ChebyshevSeries`, and `SubproductTree`. Root finding: `SturmSequence`, closed-form quadratics, `aberth`, `durandKerner`, balanced companion-matrix + Schur roots, `bairstow`, `polynomialRoots`, and scalar `bisection`, `brent`, `ridders`, `secant`, `newton`, and `halley`. Sparse iterative solvers: `ConjugateGradient`, restarted `GMRES`, `BiCGSTAB`, `JacobiPreconditioner`, and solve reports. Quadrature: `GaussLegendreRule`, `GaussKronrodRule`, `AdaptiveQuadrature`. ODEs: `RK4Integrator`, `DormandPrinceIntegrator`, `ImplicitEulerIntegrator`. See [`src/numeric/README.md`](./src/numeric/README.md). |
| 40 | `calculus` | Differentiation, integration, and ODE layer: `Dual`, truncated `TaylorSeries` jets, `FiniteDifferenceStencil`, `FiniteDifferencePlan`, `RichardsonTable`, `SpectralDerivative`, `SampledCurve`, `CumulativeIntegral`, unified `QuadratureRule` implementations (`GaussLegendreRule`, `GaussKronrodRule`, `NewtonCotesRule`), `CompositeQuadrature`, `RombergTable`, `SampledIntegration`, heap-driven `AdaptiveQuadrature`, reusable `ButcherTableau` data with named explicit/implicit tableaux, `RungeKuttaIntegrator`, `ImplicitRungeKutta`, `ODEProblem`, `ODESolution`, `DenseOutput`, `StepSizeController`, and `EventDetector`/`ODEEventRecord`. See [`src/calculus/README.md`](./src/calculus/README.md). |
| 41 | `vision` | Implemented raster, filtering, window-query, scale-space, feature, descriptor, descriptor-index, stereo/grid, and geometry layer: `Raster` (typed, strided, multi-channel, zero-copy views, border modes, interpolated sampling), `SeparableKernel` (Gaussian, derivative, box, Sobel, and Scharr kernels), `SummedAreaTable` (O(1) box sums, means, variances, and box filtering), `ScaleSpacePyramid` (octaves, DoG stack, σ bookkeeping, coordinate maps), `KeypointSet` (columnar storage with top-K, grid, adaptive, and radius suppression), `DescriptorMatrix` (L2/L1/RootSIFT normalization and distances), `BinaryDescriptorSet` (packed words and Hamming distance), `describeKeypoints` (orientation assignment plus SIFT/RootSIFT 128-D float descriptors and BRIEF/ORB binary descriptors), the `DescriptorIndex<T>` family (`LinearDescriptorIndex`, `RandomizedKdForest`, `HNSWIndex`, `IVFPQIndex`, `MultiIndexHash`) with exact, approximate, budgeted, serializable search, and `VocabularyTree` (hierarchical k-means codebook plus tf-idf image retrieval), plus the stereo and grid optimization layer (`CostVolume` with SGM aggregation, WTA, and right-view derivation; Boykov–Kolmogorov `GridMaxFlow` with incremental re-solve; `GridMRF` with min-sum belief propagation, ICM, and α-expansion; and `HoughAccumulator`), the geometry and optimization layer (`SO3` and `SE3` rigid motions with exp/log maps and adjoints, `BlockSparseMatrix` with normal equations and conversions, and `SchurComplementSolver` with dense-Cholesky and block-Jacobi CG paths), and re-exports of `FenwickTree2D`/`SparseTable2D` (Part 17), `FFTPlan2D` (Part 39), and `MonotonicWindow`/`slidingExtremum1D`/`slidingExtremum2D` (Part 1). See [`docs/api/41-vision.md`](./docs/api/41-vision.md). |
| 42 | `reconstruction` | Camera, point-cloud, voxel-volume, mesh, registration, and minimal pose layer: `PinholeCamera` (projection, back-projection, rays, matrices, pyramid scaling), `PointCloud` (columnar positions/normals/colours/attributes, depth-raster construction, voxel downsampling, PCA normals with viewpoint/MST orientation, statistical and radius outlier removal, k-d tree index), PLY reader/writer for point clouds and meshes, `DenseVoxelGrid`, `VoxelBlockHash`, `traverseVoxels`, `TSDFVolume` (weighted integration, space carving, raycast, point and surface extraction, pruning, eviction), `TriangleMesh`, `HalfEdgeMesh` (one-ring and boundary queries, Euler characteristic, genus, flips, splits, link-condition collapses, compaction), `marchingCubes` over dense and sparse volumes, `smoothMesh` (uniform/cotangent explicit and implicit Laplacian smoothing), registration (`RegistrationTarget`, point-to-point and point-to-plane `icp` with trimming, robust kernels, reciprocal matching, and coarse-to-fine schedules, frame-to-model `projectiveIcp`, and Umeyama `alignPoints`), and the `MinimalSolver<M>` contract with `fivePointEssential` (Sturm-sequence and action-matrix paths), `sevenPointFundamental`, `decomposeEssential`, `selectPoseByCheirality`, and `triangulate` (DLT and midpoint). See [`docs/api/42-reconstruction.md`](./docs/api/42-reconstruction.md). |

`core` (`ds-app/core`) holds the shared comparators, iterator helpers, error
types, invariant helpers, and the seeded PRNG.

### Practical or teaching?

The book covers both workhorse structures and structures that matter mainly
for teaching or for theoretical bounds. This table marks each one:

- **Practical**: a reasonable choice for real workloads today. *Uses* lists
  typical applications.
- **Teaching/theory**: worth studying, or important for asymptotic results,
  but rarely the best choice in practice.

*Superseded by* names what is usually used instead, when something has
replaced it. Pure algorithms (traversals, shortest paths, flows, sorts) are
left out, except where the module exposes them as a structure.

#### Fundamental structures

| Module | Structure | Status | Superseded by | Uses |
|--------|-----------|--------|---------------|------|
| `lists` | Array list (dynamic array) | Practical | — | Default sequence, stacks, buffers |
| | Singly linked list | Practical | — | Free lists, intrusive queues, hash chains |
| | Doubly linked list | Practical | — | LRU caches, O(1) removal by handle |
| | Circular linked list | Practical | — | Round-robin scheduling, rings of buffers |
| | Sorted list | Teaching/theory | Balanced trees, skip lists, sorted arrays | — |
| | Cursor list (array-backed links) | Practical | — | Linked lists in arenas or pools without per-node allocation |
| | XOR-linked list | Teaching/theory | Doubly linked list (the saving is minor, and it defeats GC and debuggers) | — |
| | Ring-buffer deque | Practical | — | Queues, sliding windows, BFS frontiers, I/O buffers |
| | Order-maintenance list | Practical | — | Order queries in persistent and incremental structures, sequence CRDTs |
| | Generalized list | Teaching/theory | Nested arrays, trees, JSON | — |
| | Orthogonal list (sparse matrix) | Teaching/theory | CSR/CSC sparse formats | — |
| `trees` | Binary and n-ary trees | Practical | — | ASTs, DOMs, file hierarchies |
| | Threaded tree | Teaching/theory | Parent pointers or an explicit stack | — |
| | Binary search tree (unbalanced) | Teaching/theory | Balanced trees, treaps | — |
| | Static LCA (Euler tour + RMQ) | Practical | — | Phylogenetics, merge bases, tree-distance queries |
| | Binary lifting | Practical | — | LCA and k-th ancestor queries |
| `graphs` | Adjacency list | Practical | — | Sparse graphs: networks, dependencies, road maps |
| | Adjacency matrix | Practical | — | Dense or small graphs, Floyd–Warshall |

#### Hashing and sets

| Module | Structure | Status | Superseded by | Uses |
|--------|-----------|--------|---------------|------|
| `hash-tables` | Separate chaining | Practical | — | General maps (Java `HashMap`, C++ `unordered_map`) |
| | Linear probing | Practical | — | Fast cache-friendly maps (the basis of Swiss tables) |
| | Quadratic probing | Practical | — | Open-addressing maps that resist clustering |
| | Double hashing | Teaching/theory | Linear probing and Robin Hood (better cache locality) | — |
| | Coalesced hashing | Teaching/theory | Open addressing, Robin Hood | — |
| | Robin Hood hashing | Practical | — | High-load-factor maps with low probe variance |
| | Cuckoo hashing | Practical | — | Worst-case O(1) lookups, network and hardware tables |
| | Universal hashing | Practical | — | Hash families that resist adversarial inputs, sketches |
| | Perfect hashing (static) | Practical | Modern minimal perfect hashing (CHD, BBHash, PTHash) is more compact | Keyword tables, static lookup tables |
| | Extendible hashing | Practical | Mostly B+-trees and LSM-trees | Disk-based hash indexes |
| | Dynamic (linear) hashing | Practical | — | Database hash indexes (Berkeley DB, PostgreSQL) |
| | Ordered hash map | Practical | — | Insertion-ordered maps (JS `Map`, Python `dict`) |
| `sets` | Set ADT, bitset | Practical | — | Membership, flags, bitmap indexes |
| | Union-find, quick-find and quick-union | Teaching/theory | Weighted union-find with path compression | — |
| | Union-find, weighted with path compression | Practical | — | Kruskal's MST, connected components, image labeling |
| | Interval set | Practical | — | Calendars, IP ranges, allocators |
| | Bloom filter | Practical | — | LSM-tree SSTable filters, cache admission, dedup |
| | Counting Bloom filter | Practical | Often cuckoo filters | Filters that need deletion |
| | Partitioned Bloom filter | Practical | — | Parallel or hardware filters |
| | Scalable Bloom filter | Practical | — | Filters for sets of unknown size |
| | Cuckoo filter | Practical | — | Filters with deletion and low false-positive rates |
| | k-way merge over sorted runs | Practical | — | External sort, merging posting lists, LSM compaction |

#### Priority queues

| Module | Structure | Status | Superseded by | Uses |
|--------|-----------|--------|---------------|------|
| `leftist-trees` | Leftist heap (height- and weight-biased; min, max, double-ended) | Teaching/theory | Pairing heap, or a binary heap when meld isn't needed | — |
| `skew-heaps` | Skew heap | Teaching/theory | Pairing heap | — |
| `heaps` | Binary heap | Practical | — | Schedulers, top-k, Dijkstra, heapsort |
| | d-ary heap | Practical | — | Cache-friendlier priority queues, Dijkstra |
| | Pairing heap | Practical | — | Meldable heaps, fast decrease-key in practice |
| | Binomial heap | Teaching/theory | Pairing heap | — |
| | Fibonacci heap | Teaching/theory | Pairing or binary heaps (Fibonacci heaps give the theoretical Dijkstra and Prim bounds) | — |
| | Indexed heap with decrease-key | Practical | — | Dijkstra, Prim, event updates |
| | Bucket queue | Practical | — | Small integer priorities: Dial's algorithm, graph degeneracy |
| | Radix heap | Practical | — | Monotone integer keys, such as Dijkstra with integer weights |
| | Calendar queue | Practical | — | Discrete-event simulation |
| | Hierarchical timing wheel | Practical | — | OS and network timers (Linux, Kafka, Netty) |
| `depq` | Min-max heap | Practical | — | Double-ended priority queues, bounded top-k from both ends |
| | Deap | Teaching/theory | Min-max heap, interval heap | — |
| | Interval heap | Practical | — | Double-ended priority queues, external quicksort buffers |
| | Symmetric min-max heap | Teaching/theory | Interval heap | — |
| `mwpl-trees` | Huffman coding | Practical | — | DEFLATE, JPEG, entropy coding |
| | Adaptive Huffman coding | Teaching/theory | Adaptive arithmetic coding, ANS | — |
| | Length-limited Huffman (package-merge) | Practical | — | Codecs that cap code lengths (DEFLATE, zstd, Brotli) |
| | Hu–Tucker optimal alphabetic tree | Teaching/theory | Garsia–Wachs (same result, simpler) | — |
| | Garsia–Wachs optimal alphabetic tree | Practical | — | Order-preserving codes for sorted keys, optimal alphabetic search trees |
| | Minimum weighted path length tree | Teaching/theory | Balanced or self-adjusting trees | — |

#### Search trees

| Module | Structure | Status | Superseded by | Uses |
|--------|-----------|--------|---------------|------|
| `balanced-trees` | AVL tree | Practical | — | Read-heavy ordered maps |
| | Red-black tree | Practical | — | Ordered maps (`std::map`, Java `TreeMap`, the Linux kernel) |
| | Weight-balanced tree (BB[α]) | Practical | — | Functional ordered sets with fast join/split (Haskell `Data.Map`) |
| `finger-search-trees` | Level-linked (2,4)-tree | Teaching/theory | B-trees, skip lists | — |
| | Finger treap | Teaching/theory | Treaps with join/split | — |
| `splay-trees` | Bottom-up splay tree | Teaching/theory | Top-down splay tree | — |
| | Top-down splay tree | Practical | — | Caches with access locality, memory-region maps, ropes |
| `randomized` | Treap | Practical | — | Simple balanced BST with split/join, implicit sequences |
| | Randomized BST | Teaching/theory | Treap | — |
| | Skip list | Practical | — | Redis sorted sets, LSM memtables, concurrent ordered maps |
| | Randomized meldable heap | Teaching/theory | Pairing heap | — |
| `b-trees` | B-tree | Practical | — | Filesystems, databases |
| | B+-tree | Practical | — | Database indexes, range scans |
| | B*-tree | Practical | Usually folded into B+-tree implementations | Filesystem catalogs (HFS+) |
| | 2-3-4 tree | Teaching/theory | Red-black tree (equivalent) | — |

#### String indexes

| Module | Structure | Status | Superseded by | Uses |
|--------|-----------|--------|---------------|------|
| `tries` | Standard trie | Practical | — | Autocomplete, small-alphabet dictionaries |
| | Compressed trie | Practical | — | Prefix maps, routing tables |
| | Patricia trie | Practical | — | IP longest-prefix match, kernel radix trees |
| | Ternary search trie | Practical | — | Autocomplete, spell-check dictionaries |
| | Double-array trie | Practical | — | Compact static dictionaries, morphological analyzers |
| | Aho–Corasick automaton | Practical | — | Multi-pattern search: `grep -F`, intrusion detection, antivirus |
| `suffix` | Suffix array (SA-IS) | Practical | — | Genome indexing, compression, full-text search |
| | Suffix array (prefix doubling) | Teaching/theory | SA-IS, libdivsufsort | — |
| | Suffix tree (Ukkonen) | Teaching/theory | Suffix array + LCP, FM-index (far less memory) | — |
| | LCP array (Kasai) | Practical | — | Repeat finding, suffix-tree emulation |
| | FM-index | Practical | — | Read alignment (BWA, Bowtie), compressed full-text search |
| | Burrows–Wheeler transform | Practical | — | Compression (bzip2), FM-index |

#### Spatial and geometric structures

| Module | Structure | Status | Superseded by | Uses |
|--------|-----------|--------|---------------|------|
| `spatial` | k-d tree | Practical | — | Low-dimensional k-NN, point clouds, range queries |
| | d-dimensional range tree | Teaching/theory | k-d trees, R-trees (less space) | — |
| | Vantage-point tree | Practical | — | Similarity search in general metric spaces |
| | Metric tree | Practical | — | k-NN in metric spaces |
| | Ball tree | Practical | — | k-NN in moderate dimensions (scikit-learn) |
| | Cover tree | Practical | — | k-NN with guarantees on intrinsically low-dimensional data |
| | Spatial hash | Practical | — | Particles, game broad phase, neighbor search |
| `pslg` | DCEL planar graph | Practical | — | Mesh and map topology, overlay |
| | Slab point location | Teaching/theory | Trapezoidal map (O(n) vs O(n²) space) | — |
| | Trapezoidal map | Practical | — | Point location in planar subdivisions |
| | Ear-clipping triangulation | Practical | — | Polygon rendering and filling (earcut) |
| | Segment intersection, overlay | Practical | — | GIS overlay, CAD |
| `interval-trees` | Centered interval tree | Practical | — | Static stabbing queries, genomic intervals |
| | Augmented interval tree | Practical | — | Dynamic interval overlap: schedulers, kernel memory maps |
| | Segment tree (lazy propagation) | Practical | — | Range update and range query aggregates |
| | 1D range tree | Teaching/theory | Balanced BST range iteration | — |
| | d-dimensional range tree | Teaching/theory | k-d trees, R-trees | — |
| | Priority search tree | Teaching/theory | k-d trees, R-trees for 3-sided queries | — |
| | Fenwick tree | Practical | — | Prefix sums, frequency tables, arithmetic coding |
| | Sparse table, RMQ | Practical | — | Static range minimum, LCA |
| `quadtrees` | Point quadtree | Teaching/theory | k-d tree, PR quadtree | — |
| | PR quadtree | Practical | — | 2D games, Barnes–Hut, spatial indexing |
| | Region quadtree | Practical | — | Image compression, terrain level of detail |
| | Linear quadtree | Practical | — | Map tiles, Morton-order indexes |
| | Octree | Practical | — | Voxels, point clouds, 3D Barnes–Hut |
| `bsp` | BSP tree | Practical | Z-buffer + BVH for visibility ordering | CSG modeling, polygon clipping |
| `r-trees` | R-tree (quadratic and linear splits) | Practical | R*-tree for most dynamic workloads | Spatial database indexes |
| | R+-tree | Teaching/theory | R*-tree | — |
| | R*-tree | Practical | — | Spatial indexes (SQLite, Boost.Geometry) |
| | Hilbert R-tree | Practical | — | Dynamic spatial indexes with good packing |
| | STR tree (packed) | Practical | — | Static spatial indexes (JTS, Shapely) |
| | BVH | Practical | — | Ray tracing, collision broad phase |
| `approximate` | BBD tree | Teaching/theory | k-d trees with ε search; graph-based ANN (HNSW) in high dimensions | — |
| | Approximate k-d tree | Practical | — | Approximate nearest neighbor (FLANN-style) |
| | Annulus index | Teaching/theory | — | — |
| | ε-kernel (core-sets) | Teaching/theory | — | — |

#### Advanced structures

| Module | Structure | Status | Superseded by | Uses |
|--------|-----------|--------|---------------|------|
| `dynamic-trees` | Link-cut tree | Teaching/theory | Push-relabel flow without dynamic trees is faster in practice | — |
| | Euler tour tree | Teaching/theory | — | — |
| | Top tree | Teaching/theory | — | — |
| `succinct` | Rank/select bit vector | Practical | — | Succinct indexes, FM-indexes, bitmap indexes |
| | Elias–Fano sequence | Practical | — | Posting lists, monotone integer sequences |
| | Wavelet tree | Practical | Wavelet matrix for large alphabets | FM-indexes, rank/select over sequences |
| | Wavelet matrix | Practical | — | Large-alphabet rank/select, compressed text indexes |
| | Balanced-parentheses tree | Practical | — | Succinct XML/JSON and tree indexes |
| | LOUDS tree | Practical | — | Compact static tries (marisa-trie, input-method dictionaries) |
| `integer-keys` | van Emde Boas tree | Teaching/theory | Hash tables, B-trees, radix trees on machine words | — |
| | X-fast trie | Teaching/theory | Y-fast trie (and the same practical alternatives) | — |
| | Y-fast trie | Teaching/theory | Hash tables, B-trees, radix trees | — |
| | Fusion tree | Teaching/theory | B-trees, radix trees | — |
| | Integer priority queue | Teaching/theory | Radix heap, bucket queue | — |
| `persistent` | Persistent list | Practical | — | Functional programming, immutable sharing |
| | Persistent vector | Practical | — | Immutable collections (Clojure, Immutable.js) |
| | Persistent deque | Practical | — | Functional queues |
| | Persistent map | Practical | — | Immutable state, undo/redo, snapshots |
| | Partially persistent map (fat node / node copying) | Teaching/theory | Path-copying persistent maps | — |
| | Fully persistent map (node splitting) | Teaching/theory | Path-copying persistent maps | — |
| `dynamic-graphs` | Incremental connectivity | Practical | — | Online union-find, network merges |
| | Decremental forest connectivity | Teaching/theory | — | — |
| | Dynamic connectivity | Teaching/theory | Recomputation, or offline divide-and-conquer | — |
| | Dynamic MSF | Teaching/theory | Recomputation | — |
| | Frederickson MSF | Teaching/theory | Dynamic MSF via dynamic connectivity | — |
| | Incremental SSSP | Practical | — | Routing updates after edge changes, incremental builds |
| | Dynamic APSP | Teaching/theory | Recomputation or distance oracles | — |
| `cache-oblivious` | vEB-layout tree | Teaching/theory | Eytzinger or B-tree layouts for static search | — |
| | Packed memory array | Practical | — | Sorted arrays with fast inserts, dynamic graph storage (PCSR) |
| | Cache-oblivious B-tree | Teaching/theory | Tuned B-trees, B^ε-trees | — |
| | Funnel heap | Teaching/theory | Binary/d-ary heaps, external priority queues | — |
| | Funnelsort | Teaching/theory | Tuned multiway mergesort | — |
| | Simulated block model | Teaching/theory | — | — |
| `kinetic` | Kinetic sorted list, tournament, heap, convex hull | Teaching/theory | Time-stepped simulation with rebuilds | — |
| `pq-trees` | PQ-tree | Practical | — | Consecutive-ones testing (genome mapping, seriation) |
| | PC-tree | Practical | — | Circular-ones testing, planarity |
| | Interval graph recognition | Practical | — | Scheduling, physical mapping |
| | Planarity testing (embedding or Kuratowski) | Practical | — | Graph drawing, circuit layout |
| `spatiotemporal` | TPR-tree | Teaching/theory | TPR*-tree; grids rebuilt each period in practice | — |
| | TPR*-tree | Teaching/theory | Grids rebuilt each period | — |
| | Historical R-tree | Teaching/theory | MV3R-tree, temporal databases | — |
| | 3D R-tree (time as a dimension) | Practical | — | Trajectory and time-range indexing |
| `external-memory` | Buffer tree | Teaching/theory | B^ε-trees, LSM-trees | — |
| | External priority queue | Practical | — | Large Dijkstra, time-forward processing |
| | External interval tree | Teaching/theory | — | — |
| | External priority search tree | Teaching/theory | — | — |
| | External sort | Practical | — | Sorting data larger than memory, bulk loading |
| `string-search` | Knuth–Morris–Pratt | Teaching/theory | Two-Way, Boyer–Moore family | — |
| | Boyer–Moore | Practical | — | Long-pattern search (GNU grep) |
| | Boyer–Moore–Horspool | Practical | — | General substring search (`memmem`) |
| | Sunday | Practical | — | Short-text substring search |
| | Rabin–Karp | Practical | — | Multi-pattern and plagiarism detection, rolling hashes (rsync) |
| | Z algorithm | Teaching/theory | — | — |
| | Shift-Or (bitap) | Practical | — | Fuzzy and short-pattern matching (agrep) |
| | Two-Way | Practical | — | Constant-space substring search (glibc `strstr`, Rust `str::find`) |
| `distance-oracles` | Thorup–Zwick oracle | Teaching/theory | Landmark/ALT, contraction hierarchies | — |
| | Landmark oracle | Practical | — | Route planning (ALT), social-network distance estimates |
| | Greedy spanner | Practical | — | Sparse network design, geometric spanners |
| | Baswana–Sen spanner | Teaching/theory | Greedy spanner (sparser) | — |
| `cuttings` | (1/r)-cutting | Teaching/theory | — | — |
| | Hierarchical cutting | Teaching/theory | Trapezoidal maps in 2D; direct classification | — |
| | Partition tree (linear space) | Practical | — | Triangle and simplex range counting and reporting |
| | Cutting partition tree (polylog query) | Teaching/theory | Partition tree, k-d tree, BVH (polylog queries only pay off where O(n^d) space is unaffordable) | — |
| `online-dictionaries` | LCP tree | Teaching/theory | Tries, prefix-compressed B-trees | — |
| | String B-tree | Teaching/theory | Prefix-compressed B+-trees, LSM-trees | — |

### Known performance gaps

These are known shortfalls against the bounds in `docs/api/`. They are deferred
and will be revisited if an application needs the performance.

- **3D cuttings are not robust.** Both 3D `buildCutting` methods (random and
  deterministic) use floating-point polytopes. With many concurrent planes they
  can produce overlapping cells, which `validate()` reports. The fix is exact
  symbolic 3D polyhedra, as `planar.ts` already provides in 2D.
- **3D cutting build is O(n³).** Finding the bounding tetrahedron enumerates
  every triple of planes, in both builders, against the documented O(n r²).
  The 2D builder already uses an O(n log n) bound.
- **3D `CuttingPartitionTree` is impractical.** It is correct, but its space is
  O(n³ log³ n) with a large constant: n = 48 stores 1.65M indices, and n = 100
  runs out of memory.
- **2D `CuttingPartitionTree` space is not yet shown flat.** Stored indices
  divided by n² log² n climb from 0.3 to 5.8 for n = 16…256. The per-level
  measurements suggest a constant near 25, but that has not been reached at
  sizes that build quickly. Build takes 15 s at n = 256.
- **Polylog queries cover proper simplices only.** Point, segment, and polygon
  queries on `CuttingPartitionTree` fall back to the linear-space
  `PartitionTree`.
- **External-memory deletes with duplicate endpoints.** `delete(lo, hi, value)`
  on `ExternalIntervalTree` and `ExternalPrioritySearchTree` scans entries with
  the same endpoints in insertion order: O(log_B n + d/B) for `d` duplicates.
- **External-memory inserts at tiny `B` and `M`.** Node splits sort records
  externally, so the O(log_B n) amortized insert holds only while
  log_{M/B}(n/B) ≤ B. For example, B = 2 and M = 4 is asymptotically slower.
- **External-memory constants.** Measured space is about 10·n/B blocks for the
  interval tree and 6–10·n/B for the priority search tree, up to twice that
  before a deletion rebuild. Updates cost about 10–15·log_B n transfers.
  Priority-search-tree queries read up to about 5.6·(log_B n + k/B) blocks
  (about 9 for small `k` at B = 4).

---

## Part 39 — numeric extension

The extension beyond the Handbook's 38 parts is **Part 39 — `numeric`**, for
matrix, spectral, polynomial, and numerical data structures. All planned Part
39 layers are implemented, validated, exported from both the root barrel and
`ds-app/numeric`, and documented in
[`src/numeric/README.md`](./src/numeric/README.md) and
[`docs/api/39-numeric.md`](./docs/api/39-numeric.md):

- **Matrix containers:** `DenseVector`, `DenseMatrix`, zero-copy
  `DenseMatrixView`, `BandedMatrix`, canonical CSR/CSC `SparseMatrix` and
  `SparseMatrixBuilder`, dense/banded `SymmetricMatrix`, structured matrices
  (`DiagonalMatrix`, `PermutationMatrix`, `ToeplitzMatrix`, `HankelMatrix`,
  `CirculantMatrix`, `VandermondeMatrix`), `LowRankMatrix`, and `Complex`.
- **Decompositions and Krylov state:** `LUFactorization`,
  `CholeskyFactorization`, `QRFactorization`, `SVDFactorization`,
  `SymmetricEigen`, `SchurDecomposition`, `GeneralizedEigen` (SPD `B`), and
  `KrylovSubspace` with Arnoldi/Lanczos bases, projected matrices, Ritz pairs,
  and GMRES state.
- **FFT plans and spectral helpers:** `FFTPlan` with arbitrary-length support
  (mixed radix and Bluestein), `RealFFTPlan`,
  `ConvolutionPlan`/`convolve`/`correlate` with overlap-add and overlap-save,
  `DCTPlan`/`dct`/`idct` I–IV, `Window` and the window functions with
  gain/energy statistics, `ShortTimeFourierTransform`/`stft`, and
  `PowerSpectralDensity` with periodogram, Welch, and frequency helpers.
- **Polynomials, multipoint evaluation, and roots:** `Polynomial` arithmetic,
  calculus, division, GCD, square-free decomposition, composition, and
  companion matrices; `ChebyshevSeries`; `SubproductTree` for multipoint
  evaluation and interpolation; and `SturmSequence` for certified real-root
  counting and isolation.
- **Root finders:** closed-form quadratics, `aberth`/`aberthEhrlich`,
  `durandKerner`, balanced companion-matrix + Schur roots, `bairstow`,
  `polynomialRoots`, `sturmRoots`/`sturmRealRoots`, and scalar `bisection`,
  `brent`, `ridders`, `secant`, `newton`, and `halley`.
- **Sparse iterative solvers:** preconditioned `ConjugateGradient`, restarted
  `GMRES`, and `BiCGSTAB` with `JacobiPreconditioner`, callback/named
  preconditioners, optional destinations, and explicit solve reports.
- **Adaptive quadrature:** reusable `GaussLegendreRule` and
  `GaussKronrodRule` (G7/K15) rules plus heap-driven `AdaptiveQuadrature`
  refining the worst interval first with error/budget reporting.
- **ODE integrators:** fixed-step `RK4Integrator`, adaptive
  `DormandPrinceIntegrator` 5(4), and fixed-step `ImplicitEulerIntegrator`
  with a dense Newton solver for scalar and vector problems.

The [Part 39 proposal](./docs/proposals/39-numeric.md) records the design,
accuracy contract, suggested uses alongside the existing modules, and delivery
order.

---

## Parts 41 and 42 — vision and reconstruction extensions

**Part 41 — `vision`** is an extension for computer-vision data structures.
It is specified in [`docs/api/41-vision.md`](./docs/api/41-vision.md) and
motivated in the [Part 41 proposal](./docs/proposals/41-vision.md). The raster
and filtering layer is implemented in `ds-app/vision`; its folded extensions
listed below are implemented in their home modules and re-exported from
`ds-app/vision`:

- **Rasters and filtering:** `Raster` (typed, strided, multi-channel, with
  zero-copy views, border modes, and interpolated sampling) and
  `SeparableKernel` (Gaussian, derivative, box, Sobel, and Scharr kernels), both
  implemented.
- **Window queries:** `SummedAreaTable` for O(1) box sums, means, and variances;
  `FenwickTree2D` and `SparseTable2D` (folded into Part 17); `MonotonicWindow`
  and window-size-independent `slidingExtremum2D` (folded into Part 1); and
  `FFTPlan2D` with convolution, correlation, and phase correlation (folded into
  Part 39).
- **Scale space and features:** `ScaleSpacePyramid` with a
  difference-of-Gaussians stack; columnar `KeypointSet` with top-K, grid,
  adaptive, and radius suppression; `DescriptorMatrix` and packed
  `BinaryDescriptorSet`; and `describeKeypoints`, which assigns orientations
  and computes SIFT/RootSIFT float descriptors or BRIEF/ORB binary
  descriptors, all implemented.
- **Descriptor indexes:** one `DescriptorIndex<T>` contract with exact
  `LinearDescriptorIndex`, `RandomizedKdForest`, `HNSWIndex`, `IVFPQIndex`, and
  exact-Hamming `MultiIndexHash`; `VocabularyTree` for tf-idf image retrieval,
  all implemented.
- **Stereo and grid optimization (implemented):** `CostVolume` with SGM
  aggregation, Boykov–Kolmogorov `GridMaxFlow` with incremental re-solve,
  `GridMRF` with min-sum belief propagation and α-expansion, and
  `HoughAccumulator`.
- **Geometry and optimization (implemented):** immutable `SO3`/`SE3` with
  exp/log maps, and `BlockSparseMatrix` with a `SchurComplementSolver` for
  bundle adjustment.

**Part 42 — `reconstruction`** extends Part 41 to 3-D geometry. It is specified
in [`docs/api/42-reconstruction.md`](./docs/api/42-reconstruction.md) and
motivated in the [Part 42 proposal](./docs/proposals/42-reconstruction.md). The
camera, point-cloud, voxel-volume, and mesh layer is implemented in
`ds-app/reconstruction`:

- **Cameras and point clouds (implemented):** `PinholeCamera`; columnar
  `PointCloud` with depth-raster construction, voxel downsampling, PCA normal
  estimation, viewpoint/MST normal orientation, statistical/radius outlier
  removal, and PLY I/O through `readPly` and `writePly` for clouds and meshes.
- **Voxel volumes (implemented):** `DenseVoxelGrid`, sparse `VoxelBlockHash`
  (voxel hashing in `B³` blocks with eviction), Amanatides–Woo `traverseVoxels`,
  and `TSDFVolume` with weighted depth/colour integration, space carving,
  raycasting, and point/mesh extraction.
- **Meshes (implemented):** `TriangleMesh` (welding, components, watertightness,
  normals, A6 interop); manifold `HalfEdgeMesh` with one-ring iteration,
  boundary loops, Euler characteristic, genus, flip/split/collapse under the
  link condition, compaction, and serialization; public crack-free
  `marchingCubes` over dense grids and `TSDFVolume`; and uniform/cotangent
  explicit and implicit `smoothMesh` via Part 39 sparse matrices.
- **Registration (implemented):** `RegistrationTarget` with a reusable k-d tree
  and optional normal estimation, point-to-point and point-to-plane `icp` with
  trimming, Huber/Tukey/Cauchy kernels, reciprocal matching, and coarse-to-fine
  schedules, frame-to-model `projectiveIcp`, and Umeyama `alignPoints`.
- **Minimal pose solvers (implemented):** the `MinimalSolver<M>` contract,
  `fivePointEssential` (Nistér, via Sturm sequences or an action matrix),
  `sevenPointFundamental` (Hartley-normalized closed-form cubic),
  `decomposeEssential`, `selectPoseByCheirality`, and `triangulate` (DLT and
  midpoint).

---

## Applications

The applications compose the structures above. Each has a write-up in
[`docs/applications/`](./docs/applications/README.md). A1-A18 are implemented; A19 is proposed.

| # | Module | Scope |
|---|--------|-------|
| A1 | `applications/ip-router` | Longest-prefix matching for IPv4/IPv6: binary trie, path-compressed trie, multibit trie, LC-trie, Lulea-style compressed trie, update support. |
| A2 | `applications/packet-classifier` | Multi-dimensional packet classification: hierarchical tries, tuple-space search, decision trees, HiCuts/HyperCuts, incremental updates. |
| A3 | `applications/web-graph` | Dynamic web graph: gap-encoded adjacency over Elias-Fano sequences, reachability, PageRank/HITS; link updates and connectivity delegate to `dynamic-graphs`. |
| A4 | `applications/layout` | VLSI layout: corner stitching, rectangle overlap and neighbor queries; point location uses the `pslg` trapezoidal map. |
| A5 | `applications/floorplan` | Floorplan representation: slicing trees, mosaic floorplans, sequence pairs, area/perimeter optimization hooks. |
| A6 | `applications/graphics` | Scene graphs with instancing and frustum culling, BSP-based visibility, BVH and kd-tree ray-tracing accelerators, spatial hashing for particles, mesh subdivision and quadric decimation. |
| A7 | `applications/gis` | Spatial indexing for maps: R-tree/quadtree indexes, TIN and DEM helpers, map overlay, nearest-feature queries, geohash and Hilbert tiling. Projections are out of scope. |
| A8 | `applications/collision` | Broad phase with BVH, sweep-and-prune, uniform grids, octrees; narrow-phase primitive tests; continuous collision support. |
| A9 | `applications/computational-geometry` | Convex hull, Delaunay triangulation and Voronoi diagrams, closest pair, rotating calipers, polygon booleans, point location and proximity queries. |
| A10 | `applications/text-retrieval` | Inverted index with Elias-Fano posting lists, positional phrase queries, BM25 with top-k heaps, autocomplete over tries, spelling correction with a metric tree, near-duplicate detection with shingling and minhash. |
| A11 | `applications/image` | Region-quadtree images, run-length encoding, connected-component labeling with union-find, distance transforms, flood fill, Morton-order tiling, bitset morphology. |
| A12 | `applications/data-mining` | FP-growth, Apriori with a hash tree, k-means and DBSCAN accelerated by spatial indexes, hierarchical clustering, locality-sensitive hashing. |
| A13 | `applications/compression` | Burrows-Wheeler, move-to-front, run-length, Huffman and adaptive Huffman as a bzip2-style pipeline; raw RFC 1951 deflate; LZ77 over hash chains or a suffix structure, LZ78/LZW over a trie; stateful `CompressionSolver`. |
| A14 | `applications/route-planning` | A* and bidirectional Dijkstra over an indexed heap, ALT with landmarks, contraction hierarchies, turn restrictions, snapping, isochrones, and OSM XML import. |
| A15 | `applications/caching-simulation` | LRU, LFU, ARC, and CLOCK caches; discrete-event simulation over calendar queues and timing wheels. |
| A16 | `applications/npc-crowd-pathfinding` | Crowd navigation on a static map: PSLG navmesh and portal graph, A*/flow-field routing, clearance-aware corridors, ORCA/RVO local avoidance, spatial and spatiotemporal indexes, selective replanning. |
| A17 | `applications/black-scholes-merton` | European call/put pricing with continuous dividends; Delta, Gamma, Theta, Vega, Rho, Vanna, and Volga from `Dual`/`TaylorSeries` automatic differentiation over a Chebyshev normal CDF; Brent implied volatility; position book in a `HashMap`. |
| A18 | `applications/stereo-vision` | DoG keypoints with SIFT-style and binary descriptors; HNSW/kd-forest/multi-index-hash matching with ratio and cross checks; PROSAC/LO-RANSAC homography, fundamental, and five-point essential estimation; two-view bundle adjustment; rectification; census/ZNCC costs with SGM, graph-cut, or BP disparity; left/right checks, speckle filtering, depth and point clouds; optional multi-pair TSDF fusion into a mesh. See [`docs/applications/A18-stereo-feature-matching.md`](./docs/applications/A18-stereo-feature-matching.md). |
| A19 | `applications/image-matching` (proposed) | Query-by-image ranking: DoG keypoints and `describeKeypoints` descriptors; `VocabularyTree` candidate retrieval; `DescriptorIndex` ratio and mutual matching; `HoughAccumulator` similarity voting or RANSAC homography verification; quality score from inliers, inlier ratio, spatial coverage, and residual; ranked top-k results with cached library indexes. Not yet implemented; see [`docs/applications/A19-image-matching.md`](./docs/applications/A19-image-matching.md). |

Each application ships a runnable example and a benchmark on realistic data, and
builds only on the public APIs of the structure modules.

---

## Design

### Goals

| Goal | What it means in practice |
|------|---------------------------|
| **Completeness** | All 38 structure parts and 17 application areas are implemented and exported. |
| **Honest complexity** | Each operation documents its asymptotic cost and meets it under a benchmark, including amortized and randomized bounds. |
| **Correctness first** | Unit tests, property-based tests against naive reference models, invariant checks, and fuzzing. |
| **Idiomatic JavaScript** | ES modules, iterables, `Map`/`Set`-like ergonomics, comparator injection, no hidden globals. |
| **Zero runtime dependencies** | No runtime `dependencies`. Browser, Node, Deno, and Bun supported. |
| **Tree-shakeable** | One subpath export per part; importing `lists` never pulls in `r-trees`. |
| **Type safe** | TypeScript declarations ship for every public symbol. |
| **Teachable** | Every module has a README with the ADT, invariants, complexity table, and a link to the source algorithm. |
| **Deterministic** | Randomized structures accept a seeded PRNG so results are reproducible. |

Non-goals: reproducing the book's prose or figures, a visualizer in the core
package, wrapping third-party libraries, WASM/GPU acceleration, and
persistence, databases, or network protocols.

### Common API

1. **ADT first.** Public behavior is defined by the abstract data type. The
   concrete structure is visible only where it matters, as in `SplayTree` or
   `RedBlackTree`.
2. **One shape of API.** All containers support `size`, `isEmpty`, `clear`,
   `toArray`, iteration, and `validate()`. Ordered containers accept an optional
   comparator. Maps support `set/get/has/delete`; queues support
   `push/pop/peek`.
3. **Explicit invariants.** `validate(): true | string` checks the structural
   invariant. The test suite calls it after every mutation.
4. **No silent surprises.** Out-of-range access returns `undefined`. Invalid
   arguments throw `TypeError` or `RangeError`. Empty `pop`/`peek` behavior is
   documented and tested for each structure.

The shared container, ordering, error, ownership, iteration, and serialization
rules are defined once in the
[Common API Contract](./docs/api/00-common-contract.md). Each part's
[contract](./docs/api/README.md) adds its generic interface and per-implementation
complexity tables.

### Testing

- **Reference models:** sorted arrays for ordered sets, arrays for sequences,
  brute-force scans for spatial queries, naive matchers for strings.
- **Differential testing:** the same random operation log runs against the
  reference model and the structure, compared after each step.
- **Invariant validation:** balance factors, heap order, node colors, prefix
  ordering, bounding boxes, trie edges, union-find forest shape.
- **Determinism:** randomized structures use a seeded PRNG; failing seeds are
  replayed as regression tests.

---

## Development

Requires Node 22.18 or later, which runs the TypeScript sources and tests
directly.

```sh
npm install
npm test            # unit tests (node --test)
npm run typecheck   # tsc --noEmit
npm run build       # minified ESM + declarations into dist/
```

### Repository layout

```text
src/<module>/      one directory per part, each with index.ts and a README
src/applications/  one directory per application, each with index.ts and a README
src/core/          comparators, iterators, errors, invariant helpers, seeded RNG
src/index.ts       root barrel
tests/unit/        unit, conformance, and differential tests
benchmarks/        one benchmark script per module group
docs/api/          one contract document per part
docs/applications/ one write-up per application
demo/              interactive playground (separate package, consumes src/)
scripts/build.mjs  package build
```

### Build output

`npm run build` runs `scripts/build.mjs`, which:

1. bundles `src/index.ts` and every `src/<module>/index.ts` with esbuild into
   minified ES2022 modules at `dist/index.js` and `dist/<module>/index.js`, with
   shared code split into `dist/chunks/`;
2. emits `.d.ts` declarations into `dist/types/` with `tsc -p tsconfig.build.json`.

The `exports` map in `package.json` points each subpath at its `dist/` entry and
its declarations. Only `dist/` (plus this README and the license) is published.
`prepublishOnly` runs the typecheck, tests, and build, so `npm publish` always
ships a fresh build. Run `npm pack --dry-run` to inspect the tarball first.

### Benchmarks

Each benchmark prints timings against a baseline or linear-scan reference. Run
one with `npm run benchmark:<name>`:

| Area | Benchmarks |
|------|------------|
| Hashing and sets | `hash-tables` |
| Priority queues | `heaps`, `leftist`, `skew`, `depq`, `mwpl` |
| Search trees | `avl`, `rb`, `wb`, `splay`, `randomized`, `finger`, `b-trees` |
| String indexes | `tries`, `suffix` |
| Spatial and geometric | `spatial`, `pslg`, `interval`, `quadtrees`, `bsp`, `r-trees`, `r-plus-trees`, `r-star-trees`, `hilbert-r-trees`, `approximate` |
| Advanced structures | `dynamic-trees`, `succinct`, `integer-keys`, `persistent`, `dynamic-graphs`, `cache-oblivious`, `kinetic`, `pq-trees`, `spatiotemporal`, `external-memory`, `string-search`, `distance-oracles`, `cuttings`, `online-dictionaries` |
| Numeric | `numeric` |
| Applications | `ip-router`, `packet-classifier`, `web-graph`, `layout`, `floorplan`, `graphics`, `gis`, `collision`, `computational-geometry`, `text-retrieval`, `image`, `data-mining`, `compression`, `route-planning`, `caching-simulation`, `npc-crowd-pathfinding`, `black-scholes-merton` |

### Contributing

A module may import from `core` and from the parts it builds on, never from
`applications`. Each change should come with tests against a reference model,
`validate()` coverage, an updated complexity table in the module README, and
must not regress existing benchmarks.

---

## Book attribution

Based on *Handbook of Data Structures and Applications*, edited by Dinesh P.
Mehta and Sartaj Sahni (Chapman & Hall/CRC). This project is an independent
implementation and is not affiliated with or endorsed by the editors or
publisher. Book text and figures are not reproduced.

## License

Apache-2.0. See [LICENSE](./LICENSE).
