# ds-app

A JavaScript library of data structures and applications, implemented from the
*Handbook of Data Structures and Applications* (Dinesh P. Mehta and Sartaj Sahni,
eds.). The goal is a complete, dependency-free, production-quality implementation
of every structure and application in the book — not a collection of demos.

This document is the project roadmap and definition of done. It is a living
document: phases, module names, and acceptance criteria evolve as the library
grows.

---

## Vision

Turn the book's catalog of data structures into a coherent JavaScript library
with one consistent API, documented complexity guarantees, and tests that pin
behavior to the published algorithms. Every structure should be usable directly
by application code, teachable as a reference implementation, and fast enough
for real workloads.

## Goals

| # | Goal | What it means in practice |
|---|------|---------------------------|
| G1 | **Completeness** | All 38 structure parts and 15 application areas below are implemented and exported. |
| G2 | **Honest complexity** | Each operation documents its asymptotic cost and meets it under a benchmark, including amortized and randomized bounds. |
| G3 | **Correctness first** | Unit tests, property-based tests against naive reference models, invariant checks, and fuzzing. |
| G4 | **Idiomatic JavaScript** | ES modules, iterables, `Map`/`Set`-like ergonomics, comparator injection, no hidden globals. |
| G5 | **Zero runtime dependencies** | No runtime `dependencies`. Browser, Node, Deno, and Bun supported. |
| G6 | **Tree-shakeable** | One subpath export per part; importing `lists` never pulls in `r-trees`. |
| G7 | **Type safe** | TypeScript declarations shipped for every public symbol; the source is authored in TypeScript and compiled to plain JavaScript. |
| G8 | **Teachable** | Every module has a README with the ADT, invariants, complexity table, diagrams, and a link to the source algorithm. |
| G9 | **Deterministic** | Randomized structures accept a seeded PRNG so results are reproducible. |
| G10 | **Generic interfaces** | Each part is defined by a shared generic contract; every implementation publishes its per-operation time and space complexity. |

## Non-goals

- Reimplementing the book's prose or figures. This is an independent
  implementation; no book text is reproduced.
- A visualizer, playground, or GUI in the core package. Those may live in
  separate packages later.
- Wrapping third-party data structure libraries. Everything is implemented here.
- WASM/GPU acceleration before the pure-JavaScript versions are correct and
  benchmarked.
- Persistence, databases, or network protocols.

## Guiding principles

1. **ADT first, implementation second.** Public behavior is defined by the
   abstract data type; the chosen structure is an implementation detail exposed
   only where it matters (e.g. `SplayTree`, `RedBlackTree`).
2. **One shape of API.** All containers support `size`, `isEmpty`, `clear`,
   `toArray`, iteration, and `validate()`. Ordered containers accept an optional
   comparator. Maps accept `set/get/has/delete`. Queues accept
   `push/pop/peek`.
3. **Explicit invariants.** `validate(): true | string` checks the structural
   invariant and is called by the test suite after every mutation.
4. **No silent surprises.** Out-of-range access returns `undefined`; invalid
   arguments throw `TypeError`/`RangeError`; empty `pop`/`peek` is documented
   per structure and tested.
5. **Reference models.** Every structure is tested against a slow, obviously
   correct model (e.g. a sorted array for ordered sets) with randomized
   operation sequences.
6. **Benchmark or it did not happen.** Performance claims are backed by
   benchmarks with committed baselines and regression thresholds.

---

## Architecture

Single published package with subpath exports. The internal layout mirrors the
book so that code and chapter stay easy to cross-reference.

```text
src/
  core/            # comparators, iterators, errors, invariant helpers, seeded RNG
  lists/           # Part 1
  trees/           # Part 2
  graphs/          # Part 3
  leftist-trees/   # Part 4
  skew-heaps/      # Part 5
  heaps/           # Part 6
  depq/            # Part 7
  hash-tables/     # Part 8
  balanced-trees/  # Part 9
  finger-search-trees/   # Part 10
  splay-trees/     # Part 11
  randomized/      # Part 12
  mwpl-trees/      # Part 13
  b-trees/         # Part 14
  spatial/         # Part 15
  pslg/            # Part 16
  interval-trees/  # Part 17
  quadtrees/       # Part 18
  bsp/             # Part 19
  r-trees/         # Part 20
  approximate/     # Part 21
  tries/           # Part 22
  suffix/          # Part 23
  sets/            # Part 24
  dynamic-trees/   # Part 25
  succinct/        # Part 26
  integer-keys/    # Part 27
  persistent/      # Part 28
  dynamic-graphs/  # Part 29
  cache-oblivious/ # Part 30
  kinetic/         # Part 31
  pq-trees/        # Part 32
  spatiotemporal/  # Part 33
  external-memory/ # Part 34
  string-search/   # Part 35
  distance-oracles/      # Part 36
  cuttings/        # Part 37
  online-dictionaries/   # Part 38
  applications/    # A1-A15
tests/
  unit/ property/ fuzz/ invariants/
benchmarks/
docs/
  api/             # one contract document per part
  applications/    # one write-up per application
```

Each directory exports from an `index.ts`; the package exposes
`ds-app/<module>` subpaths plus a barrel `ds-app` for convenience.

### Public API sketch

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

### API contracts

The generic interfaces for all 38 parts, with per-implementation complexity
tables, live in [`docs/api/`](./docs/api/README.md). The shared container,
ordering, error, ownership, iteration, and serialization rules are defined once
in the [Common API Contract](./docs/api/00-common-contract.md) and referenced by
every part document. Each application in Phase 8 has a write-up in
[`docs/applications/`](./docs/applications/README.md) covering its use case,
the approach, and the parts it composes.

### Complexity documentation format

Every structure README contains a table in this form, and the test suite asserts
the corresponding behavior where it is observable (e.g. node counts, comparisons
counted through the comparator):

| Operation | Average | Worst | Amortized | Notes |
|-----------|---------|-------|-----------|-------|
| `find`    | O(log n)| O(n)  | —         | Splay trees are amortized only. |

---

## Roadmap overview

| Phase | Theme | Parts | Target release |
|-------|-------|-------|----------------|
| 0 | Foundations | tooling, core, docs skeleton | v0.0 |
| 1 | Fundamental structures | 1, 2, 3 | v0.1 |
| 2 | Hashing and sets | 8, 24 | v0.2 |
| 3 | Priority queues | 4, 5, 6, 7, 13 | v0.3 |
| 4 | Search trees | 9, 10, 11, 12, 14 | v0.4 |
| 5 | String indexes | 22, 23 | v0.5 |
| 6 | Spatial and geometric structures | 15, 16, 17, 18, 19, 20, 21 | v0.6 |
| 7 | Advanced structures | 25-38 | v0.7 |
| 8 | Applications | A1-A15 | v1.0 |

Status legend: `planned` · `in progress` · `done`. Current status: **Phase 7 is
complete through Part 38**; Part 15 `spatial` is complete with `KdTree`, `RangeTreeD`,
`VantagePointTree`, `MetricTree`, `BallTree`, `CoverTree`, and `SpatialHash`,
and Part 16 `pslg` is complete with the DCEL `PlanarGraph`, triangulation,
overlay, and the trapezoidal map, and Part 17 `interval-trees` is complete with
centered and augmented interval trees, the interval and aggregate segment trees,
1D and d-dimensional range trees, priority search trees, Fenwick trees, sparse
tables, and range-minimum queries. Part 18 `quadtrees` is complete with region,
point, PR, and linear quadtrees plus the three-dimensional octree. Part 19
`bsp` is complete with polygon BSP construction, all four splitter strategies,
point classification and query, visibility-order traversal, clipping, CSG, and
serialization. Part 20 `r-trees` is complete with the generic `RTree`
(quadratic, linear, and R* splits), the `RPlusTree` (disjoint guillotine
regions, copies in every intersecting leaf, downward split propagation, and
periodic reorganization), the `RStarTree` (overlap-aware descent, per-level
forced reinsertion, and margin/overlap splits), the `HilbertRTree`, the packed
`STRTree`, and the `BVH` (SAH, median, and LBVH builds, refit, ray casting, and
pairwise overlap). Part 21 `approximate` is complete with `BBDTree`,
`ApproximateKdTree`, `AnnulusIndex`, and `EpsilonKernel`, covering
epsilon-bounded range and nearest-neighbour queries, annulus queries, and
core-set width, diameter, extent, and minimum-enclosing-ball constructions.
Phase 5 is complete, including the FM-index that ships with Phase 7 because it
depends on Part 26. Phase 7 is complete through Part 38: Part 25
`dynamic-trees` is complete with `LinkCutTree`, `EulerTourTree`, and `TopTree`, covering path and
subtree aggregates, evert/reroot, LCA, lazy path updates, validation, and
serialization, and Part 26 `succinct` is complete with `RankSelectBitVector`,
`EliasFanoSequence`, `WaveletTree`, `WaveletMatrix`,
`BalancedParenthesesTree`, and `LoudsTree`, covering O(1) rank/select, O(1)
Elias-Fano select, O(log σ) wavelet queries, and O(1)/O(log n) succinct tree
navigation with bit-budget accounting, and Part 27 `integer-keys` is complete
with `VanEmdeBoasTree`, `XFastTrie`, `YFastTrie`, `FusionTree`, and
`IntegerPriorityQueue`, covering O(log log U) ordered operations over a fixed
integer universe, hashed trie levels, bucketed y-fast updates, a static
fusion-tree reference, and duplicate-aware pop-min with `decreaseKey`, and Part
28 `persistent` is complete with `PersistentList`, `PersistentVector`,
`PersistentDeque`, `PersistentMap`, `PartiallyPersistentMap`, and
`FullyPersistentMap`, covering shared cons lists, a 32-ary path-copied vector,
a real-time deque, a path-copied AVL tree, and path-copied version stores with
partial-persistence enforcement and full-persistence branching, and Part 29
`dynamic-graphs` is complete with `IncrementalConnectivity`,
`DecrementalForestConnectivity`, `DynamicConnectivity`, `DynamicMSF`,
`FredericksonMSF`, `IncrementalSSSP`, and `DynamicAPSP`, covering union-find
and spanning-forest connectivity, link-cut dynamic MSF, and incremental plus
deferred-rebuild all-pairs shortest paths, and Part 30 `cache-oblivious` is
complete with `VebLayoutTree`, `PackedMemoryArray`, `CacheObliviousBTree`,
`FunnelHeap`, `funnelSort`, and `SimulatedBlockModel`, covering the van Emde
Boas static layout, a gapped density-maintained array, the vEB-over-PMA
ordered map, and simulated ideal-cache transfer counting, and Part 31 `kinetic`
is complete with `KineticSortedList`, `KineticTournament`, `KineticHeap`, and
`KineticConvexHull`, covering kinetic sorted order, maxima, heap order, and the
two-dimensional convex hull over polynomial trajectories with a shared
certificate event queue and flight-plan updates. All Phase 4
modules pass
one shared ordered-map conformance suite and the Phase 4 exit criteria are
covered by automated tests and benchmarks.
`balanced-trees` ships the AVL, red-black, and weight-balanced trees,
`splay-trees` ships the bottom-up and top-down variants, `randomized` ships
treaps, randomized BSTs, skip lists, and randomized meldable heaps,
`finger-search-trees` ships the level-linked (2,4) tree and the finger treap,
and `b-trees` ships the general B-tree, the linked-leaf B+-tree, the
two-to-three-split B*-tree, and the 2-3-4 tree, plus simulated disk pages,
block-transfer counters, and a Promise API. Phases 1-4 are done; Part 22
`tries` and Part 23 `suffix` complete the Phase 5 work, with the FM-index
shipped in Phase 7 because it depends on Part 26.

Dependencies flow left to right and top to bottom: trees before search trees,
heaps before priority-queue variants, spatial indexes before GIS and collision
detection. Applications are last because they compose the earlier parts.

---

## Phase 0 — Foundations

- Package scaffolding: TypeScript source, ESM output, CJS compatibility build,
  `.d.ts` declarations, subpath exports.
- `src/core`: comparator utilities, `Iterator` helpers, error types, seeded
  PRNG (xoshiro128**), invariant/assert helpers, optional operation counting.
- Test runner, coverage, property-based testing, fuzzing harness.
- Benchmark harness with committed baselines and CI regression thresholds.
- Documentation site skeleton and per-module README template.
- API review: locking the common container interface before Part 1.

**Exit criteria:** CI runs lint, typecheck, unit tests, property tests, and a
benchmark smoke test; a published dry-run package can be imported from both ESM
and CJS.

---

## Phase 1 — Fundamental structures (v0.1)

| # | Module | Scope |
|---|--------|-------|
| 1 | `lists` | Array-backed and linked lists, singly/doubly/circular/sorted variants, cursor lists, XOR-linked list, ring-buffer deque with stack and queue views, order-maintenance list, generalized/orthogonal lists, list merge and split. |
| 2 | `trees` | Binary tree representation, traversals (pre/in/post/level, Euler tour), threaded trees, binary search tree, n-ary/general trees, parent pointers, static lowest common ancestor (Euler tour + RMQ, binary lifting), serialization. |
| 3 | `graphs` | Adjacency list and matrix, BFS/DFS, connected components, strongly connected components, bridges and articulation points, topological sort, spanning trees, shortest paths (Dijkstra, Bellman-Ford, Floyd-Warshall, A*), max-flow (Edmonds-Karp, Dinic), min-cost flow, bipartite matching, Euler paths, 2-SAT, graph generators. |

**Exit criteria:** every traversal iterates without recursion where depth could
overflow the stack; graph algorithms pass against known reference graphs and
randomized cross-checks.

---

## Phase 2 — Hashing and sets (v0.2)

| # | Module | Scope |
|---|--------|-------|
| 8 | `hash-tables` | Separate chaining, open addressing (linear, quadratic, double hashing), coalesced hashing, Robin Hood, cuckoo hashing, universal and perfect hashing, extendible/dynamic hashing, ordered hash maps. |
| 24 | `sets` | Set ADT, bitset/bit-vector sets, union-find (quick-find, quick-union, weighted, path compression), interval sets, Bloom filter with counting, partitioned, and scalable variants, cuckoo filter, k-way merge and set operations over sorted runs. |

**Exit criteria:** load-factor sweeps are benchmarked; adversarial key sets
cannot force pathological behavior beyond documented bounds; union-find matches
inverse-Ackermann expectations in practice.

**Status:** done. Run `npm run benchmark:phase2` for the load-factor sweep;
adversarial constant-hash and union-find depth checks live in
`tests/unit/phase2-exit.test.ts`.

---

## Phase 3 — Priority queues (v0.3)

| # | Module | Scope |
|---|--------|-------|
| 6 | `heaps` | Binary and d-ary heaps, bottom-up heap construction, pairing heap, binomial heap, Fibonacci heap, indexed heaps with decrease-key, monotone integer queues (bucket queue, radix heap), timer queues (calendar queue, hierarchical timing wheel). |
| 4 | `leftist-trees` | Leftist, height-biased, and weight-biased heaps; O(log n) meld; min, max, and double-ended variants. |
| 5 | `skew-heaps` | Self-adjusting meldable heap; amortized O(log n) insert/delete-min; recursive and iterative meld. |
| 7 | `depq` | Double-ended priority queues: min-max heap, deap, interval heap, symmetric variants, `getMin`/`getMax` in O(1). |
| 13 | `mwpl-trees` | Huffman coding, adaptive Huffman, length-limited Huffman, Hu-Tucker optimal alphabetic trees, minimum weighted path length trees. |

**Exit criteria:** meld-based structures are compared against binary heaps on
mixed workloads; decrease-key is tested for indexed variants; Huffman output is
verified by code-length optimality and decode round-trips.

**Status:** done. Run `npm run benchmark:phase3-heaps`,
`npm run benchmark:phase3-leftist`, `npm run benchmark:phase3-skew`,
`npm run benchmark:phase3-depq`, and `npm run benchmark:phase3-mwpl` for the
mixed workload and prefix-code comparisons; `tests/unit/heaps-*.test.ts`,
`tests/unit/leftist-trees.test.ts`, `tests/unit/skew-heaps.test.ts`,
`tests/unit/depq.test.ts`, and `tests/unit/mwpl-trees.test.ts` cover the heap,
indexed, monotone, timer, leftist, skew-heap, double-ended priority-queue, and
prefix-code contracts.

---

## Phase 4 — Search trees (v0.4)

| # | Module | Scope |
|---|--------|-------|
| 9 | `balanced-trees` | AVL, red-black, weight-balanced trees; rotations, join/split, order statistics, range queries, iterator stability. |
| 11 | `splay-trees` | Bottom-up and top-down splaying, `find`/`insert`/`delete`, `join`/`split`, amortized analysis tests. |
| 12 | `randomized` | Treap, skip list, randomized BST, randomized meldable heap; seeded RNG for reproducibility. |
| 10 | `finger-search-trees` | Level-linked B-tree, finger search from a held position, meldable finger search trees, neighbor queries. |
| 14 | `b-trees` | B-tree, B+-tree, B*-tree, 2-3-4 tree, order parameter, bulk loading, sequential access, disk-page simulation. |

**Exit criteria:** all ordered trees share a conformance suite (same operations,
same observable order); balance invariants are validated after every randomized
mutation; finger search shows the expected improvement when the finger moves
locally.

**Status:** done. `balanced-trees` implements the AVL, red-black, and
weight-balanced (BB[α], α = 1/4) trees with cached heights and subtree sizes,
order-statistic queries, range iteration, destructive `join`/`split`,
serialization, and `validate()`. `splay-trees` implements bottom-up
(`SplayTree`, also exported as `BottomUpSplayTree`) and top-down
(`TopDownSplayTree`) self-adjusting trees with cached subtree sizes, destructive
`join`/`split`, serialization, and `validate()`. `randomized` implements
`Treap`, `RandomizedBST`, `SkipList`, and `RandomizedMeldableHeap`, all driven by
the core xoshiro128** `SeededRandom`, with order statistics, range iteration,
meld ownership, serialization, and `validate()`. `finger-search-trees`
implements `LevelLinkedTree`, a level-linked (2,4)-tree with finger search and
neighbour queries, and `FingerTreap`, a treap with parent pointers and
finger-local search; both support `fingerAt`, `findFrom`, `insertAfter`,
`deleteAt`, `successorFrom`, `predecessorFrom`, `distance`, destructive
`join`/`splitAt`, serialization, and `validate()`. `b-trees` implements the
general order-parameterized `BTree`, the linked-leaf `BPlusTree`,
`BStarTree`, the two-to-three-split B*-tree, and `TwoThreeFourTree`, the order-4
special case. All use split-on-overflow insertion, borrow/merge underflow
repair, cached subtree counts for order statistics, linear-time `bulkLoad`,
serialization, and `validate()`. `BTree` and `TwoThreeFourTree` use
predecessor-substitution deletion, while `BPlusTree` deletes from leaves and
keeps a doubly linked leaf chain for sequential access; `BStarTree`
redistributes with a sibling before splitting and turns two full siblings into
three nodes to raise the average fill factor. All four B-tree variants treat a
node as one logical disk page and expose `pageReads`, `pageWrites`, and
`blockTransfers` after `resetPageCounters()`, plus a Promise API through
`PromiseBTree`/`AsyncBTree`, `asPromise()`, and the direct `*Async` methods.
`MemoryBlockStore` (aliases `MemoryPageStore`, `DiskPageStore`) models
asynchronous page I/O with its own transfer counters.
Every Phase 4 ordered tree also runs through the shared suite in
`tests/unit/ordered-map-conformance.ts`; `tests/unit/phase4-conformance.test.ts`
drives all fourteen implementations with the same operations and observable
order. `tests/unit/phase4-validate.test.ts` verifies that `validate()` accepts
intact trees without mutating them and reports deliberate structural corruption.
Run `npm run benchmark:phase4-avl`, `npm run benchmark:phase4-rb`,
`npm run benchmark:phase4-wb`, `npm run benchmark:phase4-splay`,
`npm run benchmark:phase4-randomized`, `npm run benchmark:phase4-finger`, and
`npm run benchmark:phase4-b-trees` for balanced, splay, randomized,
finger-search, and B-tree/B+-tree/B*-tree versus unbalanced-BST comparisons,
including sorted-input, locality-heavy, join/split, meld, finger-distance, and
bulk-load and simulated block-transfer workloads; `tests/unit/balanced-trees-avl.test.ts`,
`tests/unit/balanced-trees-rb.test.ts`, `tests/unit/balanced-trees-wb.test.ts`,
`tests/unit/splay-trees.test.ts`, `tests/unit/randomized.test.ts`,
`tests/unit/finger-search-trees.test.ts`, `tests/unit/b-trees.test.ts`,
`tests/unit/b-trees-bplus.test.ts`, `tests/unit/b-trees-bstar.test.ts`,
`tests/unit/b-trees-234.test.ts`, and `tests/unit/b-trees-disk.test.ts` cover
the ordered-map contract, balance, splay, heap, B-tree, B+-tree, B*-tree, and
2-3-4 invariants, randomized differential checks, expected height/level
bounds, split/join/meld ownership, level links, finger invalidation, leaf
links, redistribution, occupancy, bulk loading, page-store accounting, Promise
API parity, and block-transfer bounds.

---

## Phase 5 — String indexes (v0.5)

| # | Module | Scope |
|---|--------|-------|
| 22 | `tries` | Standard trie, compressed/radix trie, Patricia trie, ternary search trie, double-array trie, Aho-Corasick multi-pattern search, longest-prefix match. |
| 23 | `suffix` | Suffix tree (Ukkonen), suffix array (prefix doubling and SA-IS), LCP array (Kasai), pattern search, longest repeated substring, Burrows-Wheeler transform, FM-index. |

**Exit criteria:** construction and search are validated against brute-force
string search on randomized and adversarial alphabets (single character,
binary, Unicode); memory behavior is measured on large inputs. The FM-index
depends on Part 26 and ships with Phase 7; it is the one permitted forward
dependency.

**Status:** done. `tries` ships `StandardTrie` (one node per code unit),
`CompressedTrie` (radix tree with substring edge labels), `PatriciaTrie` (binary
radix tree over sentinel-terminated 17-bit code-unit encodings),
`TernarySearchTrie` (per-position left/equal/right children), `DoubleArrayTrie`
(`base`/`check` arrays with child-block relocation and a free list), and
`AhoCorasick` (failure and output links). Every dictionary implements the shared
`Trie` contract with lexicographic prefix iteration, `longestPrefix`,
`startsWith`, case folding, binary/ASCII/Unicode alphabet restrictions,
serialization, and `validate()`. `AhoCorasick` reports overlapping matches with
exclusive `end` offsets and supports empty patterns. `tests/unit/tries.test.ts`
differential-tests all six structures against a `Map` and a brute-force
multi-pattern scan, including randomized single-character, binary, ASCII, and
Unicode key alphabets; run `npm run benchmark:phase5-tries` for insertion, lookup,
prefix, longest-prefix, deletion, heap-growth, and Aho-Corasick versus brute-force
measurements. `suffix` ships `SuffixArray` with SA-IS by default and prefix
doubling via `algorithm: "doubling"`, `SuffixTree` with Ukkonen's implicit suffix
links and cached subtree leaf counts, `LCPArray` backed by Kasai's O(n) LCP
construction plus a shared RMQ preprocess that is built lazily on the first LCP
query or `validate()` call, and `FMIndex`, which stores the BWT of the text plus
its terminator in a Part 26 wavelet tree, a cumulative symbol table, and
suffix-array samples every 32 positions for backward-search counting and LF
reporting.
All four implement `SuffixIndex` with binary-search, tree traversal, or
backward search over a
fixed text, `contains`/`count`/`search`, longest repeated and common substrings,
O(1) `lcp(i, j)` queries, the Burrows-Wheeler transform with a configurable
terminator, binary/ASCII/Unicode alphabet gates, serialization, and
`validate()`. `tests/unit/suffix.test.ts` differential-tests the suffix arrays,
tree, LCP index, and FM-index against brute-force suffix sorting and scanning on
randomized single-character, periodic, empty, binary, ASCII, and Unicode texts; run
`npm run benchmark:phase5-suffix` for SA-IS, doubling, Ukkonen, LCP, and FM-index
build, search, count, LCP-query, repeat, BWT, memory, and adversarial-text
measurements. The FM-index depends on Part 26 and is the one permitted forward
dependency; it completes Phase 7.

---

## Phase 6 — Spatial and geometric structures (v0.6)

| # | Module | Scope |
|---|--------|-------|
| 15 | `spatial` | kd-tree, range trees, vantage-point and metric trees, ball trees, cover trees, nearest-neighbor and k-NN search, spatial hashing. |
| 16 | `pslg` | Planar straight-line graphs: DCEL/half-edge representation, segment intersection, ear-clipping triangulation with hole bridges, trapezoidal-map point location, overlay. |
| 17 | `interval-trees` | Interval tree, segment tree, range tree, priority search tree; stabbing, window, and 3-sided queries; lazy propagation for segment trees; Fenwick tree, sparse table, and range-minimum query. |
| 18 | `quadtrees` | Region, point, PR, and linear quadtrees; octrees; spatial decomposition and compression. |
| 19 | `bsp` | BSP tree construction with splitter selection, front-to-back traversal, CSG operations, visibility ordering, polygon classification. |
| 20 | `r-trees` | R-tree, R+-tree, R*-tree, Hilbert R-tree, STR bulk loading, insertion/split strategies, range and nearest-neighbor queries, bounding-volume hierarchy (SAH and LBVH builds, refit, ray cast, pairwise overlap). |
| 21 | `approximate` | Approximate range searching, BBD-tree, annulus queries, epsilon-kernel/core-set constructions, approximation guarantees and error bounds. |

**Exit criteria:** every spatial index passes the same query-conformance suite
against a linear scan; results are exact where the structure is exact and within
the documented epsilon where it is approximate; degenerate geometry (duplicate
points, collinear segments, empty input) is covered.

**Status:** Phase 6 is complete. `spatial` provides `KdTree` (median-split
dynamic kd-tree), `RangeTreeD`
(d-dimensional range tree), `VantagePointTree`, `MetricTree` (a
balanced median-split metric tree, not a BK-tree), `BallTree` (bucket
leaves and metric ball pruning), `CoverTree` (cover tree with nesting, covering,
and separation invariants and duplicate buckets), and `SpatialHash` (fixed cell hashing with exact fallbacks). All seven
implement the shared `PointIndex<T>` contract with insertion-order iteration,
exact box queries, deterministic k-NN and radius results, duplicate points,
defensive point copies, serialization, and `validate()`. `pslg` provides the
DCEL `PlanarGraph` with half-edge navigation, collision-checked edge insertion,
Euler-validated disconnected graphs with holes, slab point location,
ear-clipping triangulation with hole bridges, and a pairwise-splitting overlay,
plus `buildTrapezoidalMap` for above/below queries over non-crossing segments.
`tests/unit/spatial.test.ts` runs one contract suite and a randomized
differential comparison against a linear scan for every point index;
`tests/unit/pslg.test.ts` covers the PSLG conformance checklist. Run
`npm run benchmark:phase6-spatial` for 2D, 3D, and 4D point-index measurements
and `npm run benchmark:phase6-pslg` for graph construction, location,
triangulation, trapezoidal-map, and overlay measurements. `interval-trees`
provides `IntervalTree` (centered), `AugmentedIntervalTree` (dynamic treap),
`IntervalSegmentTree`, `SegmentTree` (aggregate with lazy range updates),
`RangeTree` (1D), `RangeTreeD`/`RangeTree2D` (the Part 15 d-dimensional range
tree), `PrioritySearchTree`, `FenwickTree` (also `BinaryIndexedTree`),
`SparseTable`, and `RangeMinimumQuery` (also `RMQ`). Every interval index runs
through one randomized differential suite against a linear scan, including
empty, touching, nested, point, and duplicate intervals; the aggregate segment
tree is differential-tested under point and lazy range updates; and the
range/priority/Fenwick/sparse-table/RMQ structures are checked against
brute-force folds and scans. `tests/unit/interval-trees.test.ts` covers the Part
17 conformance checklist, and `npm run benchmark:phase6-interval` compares
stabbing, range aggregates, closed key ranges, and three-sided queries against
linear scans. `quadtrees` provides `PointQuadtree` (pivot-point subdivision with
duplicate and depth-limited overflow buckets), `PRQuadtree` (bucket PR
quadtree: equal-quadrant split on leaf overflow, sibling merge after deletes),
`LinearQuadtree` (occupied leaves addressed by sorted Morton codes), and
`Octree` (the three-dimensional eight-way analogue). All four
implement the shared `Quadtree<T>` point-index contract with a fixed closed
universe, bounded `maxDepth`, `leafCapacity`, exact closed-box searches,
deterministic k-NN and radius results, duplicate points, serialization, and
`validate()`. `tests/unit/quadtrees.test.ts` runs one contract suite and a
randomized differential comparison against a linear scan in 2D and 3D, checks
degenerate duplicate and collinear distributions at the depth limit, and
verifies linear-versus-PR parity; run `npm run benchmark:phase6-quadtrees` for
build, k-NN, and box-search measurements. `bsp` provides `BSPTree` with
first, random, best, and longest splitter selection, polygon splitting and
classification, point queries, exact-reverse front/back visibility traversal,
inside-the-solid clipping, union/intersection/difference CSG, insertion,
deletion, serialization, and `validate()`. Logical entries remain distinct from
the fragments produced by cuts, so iteration, size, and serialization keep the
caller's values while traversal and CSG operate on fragments.
`tests/unit/bsp.test.ts` covers classification, splitting, traversal reversal,
cube clipping and CSG volumes, model-based insert/delete, malformed input,
structural corruption, and a 4,000-node degenerate tree for stack safety; run
`npm run benchmark:phase6-bsp` for build, traversal, classification, height,
split, and CSG measurements. `r-trees` provides the generic `RTree`: least-
enlargement insertion, Guttman quadratic and linear split heuristics,
condensation deletion with orphan reinsertion, exact closed-box search,
branch-and-bound nearest-neighbour and radius queries measured to each entry's
box, Sort-Tile-Recursive bulk loading, insertion-order iteration,
serialization, and `validate()`. Logical entries are stored once even when
boxes overlap. `tests/unit/r-trees.test.ts` runs the spatial contract and a
randomized differential model in 2D and 3D for every split/capacity combination,
checks bulk-load parity and post-load dynamic updates, and verifies structural
corruption detection; run `npm run benchmark:phase6-r-trees` for insertion,
bulk-load, box-search, and nearest-neighbour measurements against a linear scan.
`RPlusTree` is the Sellis et al. R+-tree. Child regions tile their parent
without overlap, and each box is stored in every leaf whose region it
intersects. Overfull nodes are cut by axis-aligned planes that copy the fewest
boxes, and internal cuts split crossing children downward. Query results are
deduplicated by record identity, and deletion removes every copy, with periodic
reorganization. `tests/unit/r-plus-trees.test.ts` covers disjoint sibling
regions and MBRs, single-path point queries, spanning-box copies,
oversized leaves, linear space, randomized 2D/3D differential operations, bulk
loading, serialization, and corruption detection; run
`npm run benchmark:phase6-r-plus-trees` for insertion, bulk-load, box-search, and
nearest-neighbour measurements. `RStarTree` adds overlap-aware subtree
selection, 30% forced reinsertion on a first overflow, the R* split that
minimizes group margins and overlap, the same query/deletion/bulk-load surface
as `RTree`, and level-aware validation. `tests/unit/r-star-trees.test.ts` covers
forced reinsertion across capacities 2 through 8, randomized 2D/3D differential
operations, bulk loading, serialization, and corruption detection; run
`npm run benchmark:phase6-r-star-trees` for insertion, bulk-load, box-search, and
nearest-neighbour measurements against the quadratic R-tree baseline.
`HilbertRTree` keys each box by the Hilbert distance of its center, descends
through the smallest subtree largest-Hilbert-value at least as large as the new
key, and sorts and splits overfull nodes along Hilbert order into the two groups
with the least total area. It keeps one copy per entry and shares the
`RTree` query, deletion, bulk-load, and serialization surface.
`tests/unit/hilbert-r-trees.test.ts` covers randomized 2D/3D differential
operations, Hilbert-order splits across capacities 2 through 8, bulk loading,
serialization, exact LHV validation, and corruption detection; run
`npm run benchmark:phase6-hilbert-r-trees` for insertion, bulk-load, box-search,
and nearest-neighbour measurements against the quadratic R-tree baseline.
`STRTree` is the static Sort-Tile-Recursive packed tree (`insert`/`delete` throw
`UnsupportedError`); `tests/unit/str-trees.test.ts` checks fill, depth, disjoint
packing, and query parity. `BVH` is the binary bounding-volume hierarchy with
SAH, median, and LBVH builds, `refit`, `raycast`, `overlaps`, and
`selfOverlaps`; `tests/unit/bvh.test.ts` checks every build against brute force,
refit after motion, and that SAH visits fewer nodes than the median build on a
benchmark mesh. `approximate` provides `BBDTree` (bounded-aspect-ratio
box-decomposition cells), `ApproximateKdTree` (median-split tree with box
pruning), and `AnnulusIndex` (the BBD-tree specialized for closed-shell
queries), all sharing the `ApproximateSpatialIndex<T>` contract with exact
`epsilon = 0` mode, per-query epsilon overrides, insertion-order iteration,
duplicate points, lazy rebuilds, serialization, and `validate()`. `EpsilonKernel`
is the core-set construction: exact endpoints in one dimension, the exact convex
hull in two, and deterministic farthest-point sampling with per-axis extremes in
higher dimensions, plus width, diameter, extent, and minimum-enclosing-ball
queries. `tests/unit/approximate.test.ts` runs one contract suite and randomized
differential comparisons against exact brute force for nearest, k-NN, range, and
annulus queries, checks the `1 + epsilon` ratio and error bound, exercises
degenerate data and corruption detection, and verifies kernel width, diameter,
and ball accuracy. Run `npm run benchmark:phase6-approximate` for build, k-NN,
box-search, and annulus measurements at several epsilon values in 2D, 3D, and 4D
against a linear scan.

---

## Phase 7 — Advanced structures (v0.7)

| # | Module | Scope |
|---|--------|-------|
| 25 | `dynamic-trees` | Link-cut trees, Euler-tour trees, top trees; path and subtree aggregates, evert, lowest common ancestor. |
| 26 | `succinct` | Rank/select bit vectors, Elias-Fano sequences, wavelet trees and matrices, balanced-parentheses and LOUDS trees. |
| 27 | `integer-keys` | van Emde Boas trees, x-fast and y-fast tries, fusion-tree reference, integer priority queues. |
| 28 | `persistent` | Shared lists and real-time deques, path-copied vectors and maps, partially and fully persistent maps by node copying. |
| 29 | `dynamic-graphs` | Incremental, decremental, and fully dynamic connectivity, dynamic minimum spanning forest, incremental and fully dynamic shortest paths. |
| 30 | `cache-oblivious` | van Emde Boas layout, packed-memory array, cache-oblivious B-tree, funnel sort, funnel heap, simulated block model. |
| 31 | `kinetic` | Kinetic sorted list, tournament, heap, and convex hull; certificate event queue; flight-plan updates. |
| 32 | `pq-trees` | PQ trees, PC trees, consecutive-ones test, interval-graph recognition, planarity testing with embedding or obstruction. |
| 33 | `spatiotemporal` | TPR-tree, TPR*-tree, historical R-tree, 3D R-tree for trajectories. |
| 34 | `external-memory` | Block store with I/O counting, buffer tree, external priority queue, external interval and priority search trees, external sort. |
| 35 | `string-search` | Knuth-Morris-Pratt, Boyer-Moore family, Rabin-Karp, Z algorithm, Shift-Or, Two-Way. |
| 36 | `distance-oracles` | Thorup-Zwick distance oracle, greedy and Baswana-Sen spanners, landmark bounds. |
| 37 | `cuttings` | (1/r)-cuttings, hierarchical point location in arrangements, partition trees for simplex range searching. |
| 38 | `online-dictionaries` | LCP-augmented balanced trees and string B-trees for variable-length string keys. |

**Exit criteria:** dynamic structures are differential-tested against the
static Part 3 and Part 25 algorithms after every update; succinct structures
meet their bit budgets; I/O-model structures meet their transfer bounds under
the simulated block store; kinetic structures match from-scratch recomputation
at every event.

**Status:** Part 25 `dynamic-trees` is done. `tests/unit/dynamic-trees.test.ts`
differential-tests link/cut/connectivity, parent/root, LCA, path aggregates,
subtree and tree aggregates, and rerooting against a naive rebuilt forest after
every random operation, and covers lazy path updates, corruption detection,
serialization, and a 100,000-node path. Run
`npm run benchmark:phase7-dynamic-trees` for construction and query timings.
Part 26 `succinct` is done. `tests/unit/succinct.test.ts` differential-tests
`RankSelectBitVector` rank/select, `EliasFanoSequence` get/rank/select,
`WaveletTree`/`WaveletMatrix` access/rank/select/quantile/rangeCount, and
`BalancedParenthesesTree`/`LoudsTree` navigation and LCA against brute-force and
pointer-based references on random, star, path, binary, ASCII, and 10^5-symbol
inputs, checks the 10^7-bit rank/select budget, and verifies directory and
parentheses corruption detection and serialization. Run
`npm run benchmark:phase7-succinct` for build, query, validation, and bit-budget
measurements. Part 27 `integer-keys` is done. `tests/unit/integer-keys.test.ts`
differential-tests `VanEmdeBoasTree`, `XFastTrie`, and `YFastTrie` against a
sorted map over randomized operations, covers 32-bit boundary keys, ranges,
serialization, invalid payloads, and corruption detection, and checks the
priority queue's duplicate and `decreaseKey` behavior and count invariants. Run
`npm run benchmark:phase7-integer-keys` for build, lookup, predecessor,
successor, deletion, validation, fusion-tree, and priority-queue measurements.
Part 28 `persistent` is done. It ships `PersistentList` (shared cons cells),
`PersistentVector` (32-ary trie with a tail buffer), `PersistentDeque` (Okasaki
real-time deque, O(1) worst case), `PersistentMap` (path-copied
AVL tree), and the `PartiallyPersistentMap`/`FullyPersistentMap` version stores
that share version-stamped AVL roots, reject partial-persistence branching, and
validate version parents and node timestamps. `tests/unit/persistent.test.ts`
differential-tests every structure against array/`Map` snapshots, verifies
old versions never change, crosses the vector trie boundaries, branches fully
persistent maps from old versions, and checks serialization and corruption
detection. Run `npm run benchmark:phase7-persistent` for build, read, update,
deletion, validation, historical-version, and branching measurements. Part 29
`dynamic-graphs` is done. It ships `IncrementalConnectivity` (union-find),
`DecrementalForestConnectivity` and `DynamicConnectivity` (spanning Euler-tour
forest with smaller-side replacement search), `DynamicMSF`/`FredericksonMSF`
(link-cut forest with edge nodes and a path-maximum aggregate),
`IncrementalSSSP` (decrease-only Ramalingam-Reps relaxation), and `DynamicAPSP`
(deferred Dijkstra rebuild). `tests/unit/dynamic-graphs.test.ts`
differential-tests connectivity, component sizes, MSF weight, and all-pairs
distances against rebuilt reference models after every randomized update on
multigraphs with parallel edges and disconnected components, and covers
delete-only sealing and the documented exceptions. Run
`npm run benchmark:phase7-dynamic-graphs` for insert, delete, query, forest,
shortest-path, validation, and deferred-rebuild measurements. Part 30
`cache-oblivious` is done. It ships `VebLayoutTree` (static van Emde Boas
layout), `PackedMemoryArray` (gapped sorted array with a density hierarchy),
`CacheObliviousBTree` (van Emde Boas router tree over the packed-array segments, implementing
`OrderedMap`), `FunnelHeap` (portable priority-queue reference), `funnelSort`
(lazy funnelsort with recursively laid-out buffers), and `SimulatedBlockModel` (ideal-cache
transfer counting under configurable `B` and `M`). `transfers` reports the
simulated count and is `0` without a model. `tests/unit/cache-oblivious.test.ts`
differential-tests the static tree, packed array, and B-tree against sorted
reference models, runs the shared ordered-map conformance suite, checks PMA
density and corruption detection, verifies that transfer counts fall as `B`
grows, compares `funnelSort` on random, sorted, reversed, duplicate-heavy, and
string input, and covers serialization and iterator invalidation. Run
`npm run benchmark:phase7-cache-oblivious` for build, search, range, rebalance,
heap, sort, and block-transfer measurements. Part 31 `kinetic` is done. It ships
`KineticSortedList` (adjacent-pair certificates and right-limit tie breaking),
`KineticTournament` (a complete bracket of pairwise winners), `KineticHeap`
(parent-child certificates with local repair), and `KineticConvexHull` (the
two-dimensional hull over hull-edge and convexity certificates), all sharing a
tokenized certificate event queue, polynomial root finding for degrees one and
two with derivative isolation above, flight-plan updates, and corruption
detection. `tests/unit/kinetic.test.ts` differential-tests every structure
against from-scratch recomputation over randomized operations, including exact
ties, simultaneous crossings, collinear and duplicate hull points, insertion and
deletion, and flight-plan updates. Run `npm run benchmark:phase7-kinetic` for
insertion, advancement, validation, event-count, and hull-size measurements.
Part 32 `pq-trees` is done. It ships `PQTree` (Booth-Lueker template reduction, O(U) per reduce),
`PCTree` (circular orders via one cut-tree per element), `hasConsecutiveOnes`,
`isIntervalGraph` (maximal-clique matrix recognition), and `testPlanarity`
(Brandes' left-right test) returning a rotation-system embedding through a new
`PlanarGraph.fromRotationSystem` factory or a minimal Kuratowski obstruction.
`tests/unit/pq-trees.test.ts` differential-tests both order trees against
brute-force permutation enumeration up to seven elements, checks the
consecutive-ones and interval-graph recognizers, and verifies planarity on
`K4`, `K5`, `K3,3`, grids, and wheels with every planar embedding passing
`PlanarGraph.validate()`. Run `npm run benchmark:phase7-pq-trees` for PQ/PC
reduction, recognition, and planarity measurements. Part 33 `spatiotemporal` is
done. It ships `TPRTree` (time-parameterized boxes with integrated-area
insertion and split heuristics), `TPRStarTree` (overlap-aware insertion and
splits), `HistoricalRTree` (immutable path-copied versions that share unchanged
subtrees and answer past queries), and `ThreeDRTree` (trajectory segments as
`(x, y, t)` boxes over the Part 20 R-tree). `tests/unit/spatiotemporal.test.ts`
differential-tests both moving-object trees against brute-force extrapolation
after randomized inserts, updates, deletes, and advances, checks past-version
queries and subtree sharing, matches trajectory queries against exact
segment-versus-box scans, and verifies the documented errors, ordering, and corruption detection.
Run `npm run benchmark:phase7-spatiotemporal` for insertion, range, interval,
nearest, advance, historical-version, trajectory, query, and validation
measurements. Part 34 `external-memory` is done. It ships `MemoryBlockStore`
(an element-sized block device with `reads`/`writes` counters; every
structure keeps its data in encoded blocks in the store), `BufferTree`
(buffered `(M/B)`-ary updates with promise-returning batched queries),
`ExternalPriorityQueue` (stable duplicate ordering over a buffer tree),
`ExternalIntervalTree` and `ExternalPrioritySearchTree` (the Arge–Vitter
external interval tree, a weight-balanced Θ(√B)-ary tree with slab, multislab,
and underflow structures, and the Arge–Samoladas–Vitter external priority
search tree, with Y-sets per child and a per-node sweep query structure; `stab`
and three-sided queries read O(log_B n + k/B) blocks even when results are
scattered, updates are O(log_B n) amortized, space is O(n/B)),
and `externalSort` (stable `M`-run, `(M/B - 1)`-way merge sort). The package root
aliases the element-oriented store as `ExternalMemoryBlockStore` because Part
14 already exports a byte-oriented `MemoryBlockStore`. `tests/unit/external-memory.test.ts`
differential-tests the buffer tree against `Map`, both indexes against
brute-force scans, measures query reads against c·(log_B n + k/B) on scattered
layouts and amortized update cost and space after many deletes, checks same-key update order, corruption detection, stable
external sorting beyond `M`, transfer counts that fall as `B` grows, and the
documented argument errors. Run `npm run benchmark:phase7-external-memory` for
buffer-tree, priority-queue, interval, three-sided, and sort measurements plus
transfer counts across block sizes. Part 35 `string-search` is done. It ships
`KnuthMorrisPratt`, `BoyerMoore`, `BoyerMooreHorspool`, `Sunday`, `RabinKarp`
(with `multi`), `ZMatcher`, `ShiftOr` (with `approximate`), and `TwoWay`, plus
`indexOf`, `zArray`, and `failureFunction`. Every matcher shares the
`PatternMatcher` contract: code-unit or Unicode code-point offsets, binary,
ASCII, and Unicode alphabet gates, case folding, overlapping and
non-overlapping modes, lazy `matches`, `from` offsets, and `validate()` that
recomputes the failure, shift, mask, hash, or critical-factorization tables.
`tests/unit/string-search.test.ts` differential-tests every matcher against a
naive scanner on random, periodic, binary, ASCII, and Unicode texts (including
surrogate pairs), exercises multiword Shift-Or, `RabinKarp.multi`, approximate
matching bounds, the documented errors, and corruption detection. Run
`npm run benchmark:phase7-string-search` for build, search, first-match,
validation, multi-pattern, and approximate measurements on random and
adversarial texts. Part 36 `distance-oracles` is done. It ships
`ThorupZwickOracle` (nested center samples, bunches, O(k) queries, 2k − 1
stretch, exact `k = 1` mode), `LandmarkOracle`/`landmarkOracle` (triangle
upper bounds, `Infinity` stretch), and `buildSpanner` (greedy and Baswana-Sen
`(2k − 1)`-spanners as edge lists). Oracles expose `stretch`, `order`,
`spaceEstimate`, `distance`, `path`, and `validate()`; builders reject directed
graphs and negative weights, ignore self-loops, and accept a seed for
reproducible sampling. `tests/unit/distance-oracles.test.ts` differential-tests
both oracles against Part 3 Dijkstra on random graphs, paths, grids, and
disconnected graphs for `k = 1..4`, checks the two-sided stretch bound, path
weights, space scaling, reproducibility, corruption detection, landmark
bounds, and both spanner algorithms on all pairs. Run
`npm run benchmark:phase7-distance-oracles` for oracle build/query/space
measurements, greedy versus Baswana-Sen spanner builds, and landmark bounds.
Part 37 `cuttings` is done. It ships `buildCutting` (a `(1/r)`-cutting of a
bounding simplex with per-cell crossing and below data, by random sampling or,
with `method: 'deterministic'`, by Chazelle-style deterministic refinement), `HierarchicalCutting`/
`buildArrangementLocator` (a randomized binary space partition of nested cuttings that
classifies a point against every hyperplane with exact predicates by descending
only the cells on its path), and
`PartitionTree`/`buildPartitionTree` (a linear-space median-split partition
tree for closed-simplex range queries and counts, accepting plain points,
parallel value arrays, or `{ point, value }` entries), and
`CuttingPartitionTree`/`buildCuttingPartitionTree` (a multilevel cutting tree
over the dual hyperplanes with O(log^{d+1} n + k) simplex queries). Construction supports
two and three dimensions, duplicates, parallel and concurrent hyperplanes, and
seeded reproducibility. `tests/unit/cuttings.test.ts` checks the documented
example, the `n/r` crossing bound, cell coverage and disjointness, boundary tie
breaking, corruption and overlap detection, arrangement agreement with direct
classification including points on concurrent lines, partition-tree agreement
with a linear scan in 2D and 3D, and a small 3D cutting and arrangement. Run
`npm run benchmark:phase7-cuttings` for cutting build/locate/validation,
hierarchy build/locate/validation, and partition-tree build/query/count/
validation measurements. Part 38 `online-dictionaries` is done. It ships
`LcpTree` (an AVL tree augmented with predecessor gap LCPs and subtree minima,
so stored-key LCPs are order-statistic range-minimum queries) and `StringBTree`
(an LCP-augmented B-tree whose nodes are logical blocks, with a companion LCP
index and counted page reads and writes), both implementing `StringDictionary<V>` with
code-unit or code-point collation, longest-prefix matching, prefix ranges,
order statistics, serialization, and corruption detection.
`tests/unit/online-dictionaries.test.ts` differential-tests both structures in
both collations against sorted maps and direct LCP scans, covers empty and
surrogate-half prefixes, counts character comparisons on long shared prefixes,
checks serialization and iterator invalidation, and verifies one-read-per-level
B-tree transfer bounds. Run `npm run benchmark:phase7-online-dictionaries` for
build, search, prefix, longest-prefix, LCP, validation, and transfer
measurements. Part 23's `FMIndex` also completes Phase 7: it stores the BWT in a
Part 26 wavelet tree, counts by backward search, and reports through sampled
suffix-array positions, with coverage in `tests/unit/suffix.test.ts` and
`npm run benchmark:phase5-suffix`.


### Known performance gaps (Phase 7)

These are known shortfalls against the bounds in `docs/api/`. They are deferred
and will be revisited if a Phase 8 application needs the performance.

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

## Phase 8 — Applications (v1.0)

Each application has a write-up in [`docs/applications/`](./docs/applications/README.md).

| # | Module | Scope |
|---|--------|-------|
| A1 | `applications/ip-router` | Longest-prefix matching for IPv4/IPv6: binary trie, path-compressed trie, multibit trie, LC-trie, Lulea-style compressed trie, update support. |
| A2 | `applications/packet-classification` | Multi-dimensional packet classification: hierarchical tries, tuple-space search, decision trees, HiCuts/HyperCuts, incremental updates. |
| A3 | `applications/web-graph` | Dynamic web graph: gap-encoded adjacency over Part 26 Elias-Fano sequences, reachability, PageRank/HITS; link updates and connectivity delegate to Part 29. |
| A4 | `applications/layout` | VLSI layout data structures: corner stitching, rectangle overlap and neighbor queries; point location uses Part 16's trapezoidal map. |
| A5 | `applications/floorplan` | Floorplan representation: slicing trees, mosaic floorplans, sequence pairs, area/perimeter optimization hooks. |
| A6 | `applications/graphics` | Scene graphs, BSP-based visibility, BVH and kd-tree ray-tracing accelerators, spatial hashing. |
| A7 | `applications/gis` | Spatial indexing for maps: R-tree/quadtree indexes, TIN and DEM helpers, map overlay, nearest-feature queries, geohash and Hilbert tiling over Parts 18 and 20. Projections are out of scope. |
| A8 | `applications/collision` | Broad phase with BVH, sweep-and-prune, uniform grids, octrees; narrow-phase primitive tests; continuous collision support. |
| A9 | `applications/computational-geometry` | Convex hull, Delaunay triangulation and Voronoi diagrams, closest pair, rotating calipers, polygon booleans, point location and proximity queries. PSLG machinery (segment intersection, triangulation, overlay) stays in Part 16. |
| A10 | `applications/text-retrieval` | Inverted index with Elias-Fano posting lists (Part 26), positional phrase queries, BM25 scoring with top-k heaps (Part 6), autocomplete over tries (Part 22), spelling correction with a metric tree (Part 15), near-duplicate detection with shingling and minhash (Part 8). |
| A11 | `applications/image` | Region-quadtree images (on Part 18 Morton codes), run-length encoding, connected-component labeling with union-find (Part 24), distance transforms, flood fill, Morton-order tiling, bitset morphology. |
| A12 | `applications/data-mining` | FP-growth over an FP-tree, Apriori with a hash tree, k-means and DBSCAN accelerated by Parts 15 and 20, hierarchical clustering with a priority queue, locality-sensitive hashing. |
| A13 | `applications/compression` | Burrows-Wheeler (Part 23), move-to-front (Part 1), run-length, Huffman and adaptive Huffman (Part 13) as a bzip2-style pipeline; LZ77 over a suffix structure, LZ78/LZW over a trie (Part 22). |
| A14 | `applications/route-planning` | A* and bidirectional Dijkstra over an indexed heap (Part 6), ALT with Part 36 landmarks, contraction hierarchies, turn restrictions, on an OpenStreetMap extract. |
| A15 | `applications/caching-simulation` | LRU, LFU, ARC, and CLOCK caches from a hash map and linked list (Parts 8 and 1); discrete-event simulation over Part 6 calendar queues and timing wheels. |

**Exit criteria:** each application ships a runnable example and a benchmark
using realistic data (routing tables, packet traces, map extracts, meshes, text
corpora); the module builds on the public APIs of earlier parts and may define
domain-specific structures, which must implement the common contract
(`Container` where applicable, `validate()`, and the shared error types).

---

## Milestones

| Version | Contents | Gate |
|---------|----------|------|
| v0.0 | Tooling, core utilities, docs skeleton | CI green, package importable |
| v0.1 | Lists, Trees, Graphs | Conformance suites pass |
| v0.2 | Hash tables, Sets | Load-factor benchmarks stable |
| v0.3 | Heaps, Leftist, Skew, DEPQ, MWPL | Priority-queue conformance passes |
| v0.4 | Balanced, Splay, Randomized, Finger, B-trees | Ordered-tree conformance passes |
| v0.5 | Tries, Suffix structures | String conformance and memory gates pass |
| v0.6 | Parts 15-21 | Spatial conformance and epsilon checks pass |
| v0.7 | Parts 25-38 | Dynamic, succinct, I/O-model, and kinetic gates pass |
| v1.0 | A1-A15, docs, benchmarks, API freeze | Full suite, docs, and examples complete |

No version ships with a structure marked `done` unless it has: implementation,
type declarations, unit + property tests, invariant checks, complexity docs,
benchmark, and an example.

---

## Definition of done (per part)

1. **Public API** implemented with the common container interface and iterables.
2. **Types** exported; no `any` in the public surface.
3. **Unit tests** for every operation and boundary case.
4. **Property tests** against a naive reference model over randomized operation
   sequences.
5. **Invariant checks** run after every mutation in tests; `validate()` exposed.
6. **Fuzz tests** for parsers/builders and adversarial inputs.
7. **Complexity table** and algorithm notes in the module README, matching the
   part contract in [`docs/api/`](./docs/api/README.md).
8. **Benchmarks** with a committed baseline and a CI regression threshold.
9. **Example** in `examples/` and a runnable snippet in the README.
10. **No runtime dependencies**, no Node-only APIs in portable modules.

## Testing strategy

- **Reference models:** sorted arrays for ordered sets, arrays for sequences,
  brute-force scans for spatial queries, naive matchers for strings.
- **Differential testing:** run the same random operation log against the
  reference model and the structure, compare after each step.
- **Invariant validation:** balance factors, heap order, node colors, prefix
  ordering, bounding boxes, trie edges, union-find forest shape.
- **Determinism:** seeded PRNG for randomized structures; failing seeds are
  recorded and replayed as regression tests.
- **Performance gates:** operations/second and memory per element tracked per
  release; regressions beyond a threshold fail CI.

## Documentation strategy

Each module gets a README with: ADT contract, supported operations, complexity
table (average/worst/amortized and space), invariants, implementation notes,
edge cases, API example, and a pointer to the corresponding book part. The root
README stays focused on the roadmap; the docs site renders the module READMEs.

## Contributing

Work one part at a time, in roadmap order unless a dependency allows otherwise.
Every PR must include the definition-of-done checklist above and must not
regress existing benchmarks. Keep structures independent: a module may import
from `core` and from earlier roadmap parts, never from later ones or from
`applications`.

## Book attribution

Based on *Handbook of Data Structures and Applications*, edited by Dinesh P.
Mehta and Sartaj Sahni (Chapman & Hall/CRC). This project is an independent
implementation and is not affiliated with or endorsed by the editors or
publisher. Book text and figures are not reproduced.

## License

Apache-2.0. See [LICENSE](./LICENSE).
