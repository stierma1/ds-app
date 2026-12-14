/**
 * Catalog of every library module the demo covers, grouped by the README roadmap
 * phase, plus the workstream ownership map. This file is the single source of truth
 * for the sidebar ordering, phase grouping, coverage targets and ownership.
 *
 * Phase 6 is split across seven modules: `spatial` (point indexes), `pslg` (planar graphs and
 * trapezoidal maps), `interval-trees` (1-D range/interval indexes), `quadtrees`, `bsp`,
 * `r-trees` and `approximate` (ANN indexes). Each one's `expected` count is its full public
 * export set, and every module is now at target.
 *
 * Phase 7 is split across fourteen modules: `cache-oblivious`, `cuttings`, `distance-oracles`,
 * `dynamic-graphs`, `dynamic-trees`, `external-memory`, `integer-keys`, `kinetic`,
 * `online-dictionaries`, `persistent`, `pq-trees`, `spatiotemporal`, `string-search` and
 * `succinct`. All fourteen are owned by W9, which also adds the fourth `suffix` structure
 * (`fm-index`). Helper functions stay statics on the natural page rather than becoming pages.
 */
import type { ModuleId, Phase } from "./types.ts";

export interface PhaseInfo {
  phase: Phase;
  title: string;
  blurb: string;
}

export const PHASES: readonly PhaseInfo[] = [
  {
    phase: 1,
    title: "Phase 1 — Linear & Hierarchical",
    blurb: "Sequences, trees and graphs: the structures everything else builds on.",
  },
  {
    phase: 2,
    title: "Phase 2 — Hashing & Sets",
    blurb: "Hash tables, membership sets, bit sets and probabilistic filters.",
  },
  {
    phase: 3,
    title: "Phase 3 — Priority Queues & Meldable Heaps",
    blurb: "Heaps, double-ended queues and optimal prefix codes.",
  },
  {
    phase: 4,
    title: "Phase 4 — Balanced & Randomized Search Trees",
    blurb: "Self-balancing, self-adjusting and randomized ordered maps.",
  },
  {
    phase: 5,
    title: "Phase 5 — String Indexes",
    blurb: "Tries, suffix arrays and suffix trees for text queries.",
  },
  {
    phase: 6,
    title: "Phase 6 — Spatial & Geometric Indexes",
    blurb:
      "Point indexes, planar subdivisions, interval and tree-based range indexes, space partitions and approximate structures.",
  },
  {
    phase: 7,
    title: "Phase 7 — Advanced & Specialised Structures",
    blurb:
      "Cache-aware and external-memory layouts, dynamic and kinetic graphs and trees, succinct and integer-key indexes, persistence, string matching and specialised geometric or temporal structures.",
  },
];

export interface ModuleManifest {
  id: ModuleId;
  phase: Phase;
  title: string;
  /** One-line description used in the sidebar tooltip / page header. */
  blurb: string;
  /** Number of structures the module should register when complete. Progress display only. */
  expected: number;
  /** Owning workstream id: "W0" is the architect reference, W1-W6 are builders. */
  owner: WorkstreamId;
}

export const MODULES: readonly ModuleManifest[] = [
  {
    id: "lists",
    phase: 1,
    title: "Lists & Sequences",
    blurb:
      "Array-backed lists, deques, stacks, queues, linked lists, cursor and order-maintenance lists, sparse matrices.",
    expected: 16,
    owner: "W1",
  },
  {
    id: "trees",
    phase: 1,
    title: "Trees",
    blurb:
      "Binary trees, binary search trees, general trees, threaded trees, plus the LCA index.",
    expected: 4,
    owner: "W1",
  },
  {
    id: "graphs",
    phase: 1,
    title: "Graphs",
    blurb:
      "Adjacency list/matrix, edge list and CSR, plus traversal, shortest-path, flow and connectivity algorithms.",
    expected: 4,
    owner: "W1",
  },
  {
    id: "hash-tables",
    phase: 2,
    title: "Hash Tables",
    blurb:
      "Separate chaining, open addressing, coalesced, cuckoo, robin hood, extendible, universal and perfect hashing.",
    expected: 13,
    owner: "W2",
  },
  {
    id: "sets",
    phase: 2,
    title: "Sets & Filters",
    blurb:
      "Bit sets, interval sets, sorted array sets, union-find variants, Bloom and cuckoo filters.",
    expected: 12,
    owner: "W2",
  },
  {
    id: "heaps",
    phase: 3,
    title: "Heaps",
    blurb:
      "Binary, d-ary, binomial, Fibonacci, pairing, indexed, bucket/radix and timer queues.",
    expected: 11,
    owner: "W3",
  },
  {
    id: "leftist-trees",
    phase: 3,
    title: "Leftist Heaps",
    blurb: "Height- and weight-biased leftist heaps plus the double-ended leftist tree.",
    expected: 3,
    owner: "W3",
  },
  {
    id: "skew-heaps",
    phase: 3,
    title: "Skew Heaps",
    blurb: "Self-adjusting meldable heaps, recursive and iterative.",
    expected: 2,
    owner: "W3",
  },
  {
    id: "depq",
    phase: 3,
    title: "Double-Ended Priority Queues",
    blurb:
      "Deap, interval heap, min-max heap, symmetric min-max heap, sorted-array and two-heap DEPQs.",
    expected: 7,
    owner: "W4",
  },
  {
    id: "mwpl-trees",
    phase: 3,
    title: "Prefix Codes",
    blurb:
      "Huffman, adaptive Huffman, length-limited Huffman, and Hu–Tucker and Garsia–Wachs optimal alphabetic codes.",
    expected: 5,
    owner: "W4",
  },
  {
    id: "balanced-trees",
    phase: 4,
    title: "Balanced Trees",
    blurb: "AVL, red-black and weight-balanced search trees.",
    expected: 3,
    owner: "W5",
  },
  {
    id: "splay-trees",
    phase: 4,
    title: "Splay Trees",
    blurb: "Bottom-up and top-down self-adjusting search trees.",
    expected: 2,
    owner: "W5",
  },
  {
    id: "randomized",
    phase: 4,
    title: "Randomized Structures",
    blurb: "Treap, randomized BST, randomized meldable heap and skip list.",
    expected: 4,
    owner: "W5",
  },
  {
    id: "finger-search-trees",
    phase: 4,
    title: "Finger Search Trees",
    blurb: "Finger treap and level-linked tree with locality-aware search.",
    expected: 2,
    owner: "W5",
  },
  {
    id: "b-trees",
    phase: 4,
    title: "B-Trees",
    blurb: "B-tree, B+ tree, B* tree, 2-3-4 tree and disk-backed page stores.",
    expected: 4,
    owner: "W6",
  },
  {
    id: "tries",
    phase: 5,
    title: "Tries",
    blurb:
      "Standard, compressed, Patricia, ternary-search and double-array tries, plus Aho–Corasick multi-pattern search.",
    expected: 6,
    owner: "W6",
  },
  {
    id: "suffix",
    phase: 5,
    title: "Suffix Structures",
    blurb:
      "Suffix array, suffix tree, LCP array and the FM-index, with substring, BWT and backward-search queries.",
    expected: 4,
    owner: "W6",
  },
  {
    id: "spatial",
    phase: 6,
    title: "Spatial Point Indexes",
    blurb:
      "kd-tree, range tree, vantage-point tree, metric tree, ball tree, cover tree and spatial hash. In 2-3 D the kd-tree (or a grid for uniform data) is the default; the metric trees pay off only for non-Euclidean distances or moderate (~10–50) dimensions.",
    expected: 7,
    owner: "W7",
  },
  {
    id: "pslg",
    phase: 6,
    title: "Planar Graphs & Point Location",
    blurb:
      "Doubly connected edge list (DCEL) with triangulation, overlay and slab point location, plus a static slab-based trapezoidal map. Geometry-pipeline building blocks rather than general indexes.",
    expected: 2,
    owner: "W8",
  },
  {
    id: "interval-trees",
    phase: 6,
    title: "Interval & Range Trees",
    blurb:
      "Augmented and centered interval trees, segment trees, range trees, priority search trees, sparse tables, Fenwick trees and RMQ. The everyday picks are the augmented interval tree, the Fenwick tree and the segment tree.",
    expected: 10,
    owner: "W8",
  },
  {
    id: "quadtrees",
    phase: 6,
    title: "Quadtrees & Octrees",
    blurb:
      "Point, PR (bucket) and linear quadtrees in 2-D plus the octree in 3-D. Bucket PR trees and Morton-coded linear quadtrees are the practical forms; the point quadtree is mostly historical. Point indexes only: raster region quadtrees are not provided.",
    expected: 4,
    owner: "W8",
  },
  {
    id: "bsp",
    phase: 6,
    title: "BSP Trees",
    blurb:
      "Binary space partitioning over polygons: exact solid classification, painter's-order traversal, clipping and CSG. Niche today: mainly CSG and static level geometry.",
    expected: 1,
    owner: "W8",
  },
  {
    id: "r-trees",
    phase: 6,
    title: "R-Trees & Bounding Volumes",
    blurb:
      "R-tree, R+ tree, R* tree, Hilbert and STR bulk-loaded R-trees, plus the bounding volume hierarchy. R* for changing rectangles, STR for static ones, BVH for rays and collision.",
    expected: 6,
    owner: "W8",
  },
  {
    id: "approximate",
    phase: 6,
    title: "Approximate Indexes",
    blurb:
      "Annulus index, approximate kd-tree, BBD-tree and ε-kernel for approximate nearest-neighbour and shape queries. Mostly theory-backed teaching structures; large high-dimensional ANN uses graph or quantization indexes instead.",
    expected: 4,
    owner: "W8",
  },
  {
    id: "cache-oblivious",
    phase: 7,
    title: "Cache-Oblivious Structures",
    blurb:
      "Structures whose layout is tuned for the memory hierarchy without knowing the cache size: recursive blocking, funnel heaps, packed arrays and the block-model simulator.",
    expected: 5,
    owner: "W9",
  },
  {
    id: "cuttings",
    phase: 7,
    title: "Cuttings & Partition Trees",
    blurb:
      "ε-cuttings, hierarchical cuttings, partition trees and the cutting-partition tree for simplex range searching and point location in arrangements.",
    expected: 3,
    owner: "W9",
  },
  {
    id: "distance-oracles",
    phase: 7,
    title: "Distance Oracles",
    blurb:
      "Landmark and Thorup–Zwick oracles that preprocess a graph so approximate distances answer in constant time with near-linear space.",
    expected: 2,
    owner: "W9",
  },
  {
    id: "dynamic-graphs",
    phase: 7,
    title: "Dynamic Graphs",
    blurb:
      "Connectivity, spanning forests and shortest paths under edge insertions and deletions, including decremental and Frederickson-style MSF maintenance.",
    expected: 7,
    owner: "W9",
  },
  {
    id: "dynamic-trees",
    phase: 7,
    title: "Dynamic Trees",
    blurb:
      "Link-cut trees, Euler-tour trees and top trees for path and subtree aggregates on a forest that changes by link and cut.",
    expected: 3,
    owner: "W9",
  },
  {
    id: "external-memory",
    phase: 7,
    title: "External-Memory Structures",
    blurb:
      "Buffer trees, external priority queues, external search and interval trees, plus the block store that models disk I/O.",
    expected: 5,
    owner: "W9",
  },
  {
    id: "integer-keys",
    phase: 7,
    title: "Integer-Key Structures",
    blurb:
      "van Emde Boas trees, x-fast and y-fast tries, fusion trees and integer priority queues for bounded-universe keys in o(log n).",
    expected: 5,
    owner: "W9",
  },
  {
    id: "kinetic",
    phase: 7,
    title: "Kinetic Structures",
    blurb:
      "Kinetic sorted lists, heaps, tournament trees and convex hulls that maintain their state through certificate failures as points move.",
    expected: 4,
    owner: "W9",
  },
  {
    id: "online-dictionaries",
    phase: 7,
    title: "Online Dictionaries",
    blurb:
      "Incremental text dictionaries — LCP trees and string B-trees — that answer prefix and range queries while strings are inserted.",
    expected: 2,
    owner: "W9",
  },
  {
    id: "persistent",
    phase: 7,
    title: "Persistent Structures",
    blurb:
      "Partially and fully persistent maps, lists, vectors and deques that keep every past version reachable after an update.",
    expected: 6,
    owner: "W9",
  },
  {
    id: "pq-trees",
    phase: 7,
    title: "PQ-Trees & Interval Graphs",
    blurb:
      "PQ-trees and PC-trees for consecutive-ones and planarity recognition, with the interval-graph and planarity tests that use them.",
    expected: 2,
    owner: "W9",
  },
  {
    id: "spatiotemporal",
    phase: 7,
    title: "Spatiotemporal Indexes",
    blurb:
      "R-tree variants for moving objects and history: TPR-trees, TPR*, the historical R-tree and the 3-D R-tree.",
    expected: 4,
    owner: "W9",
  },
  {
    id: "string-search",
    phase: 7,
    title: "String Matching",
    blurb:
      "Single-pattern scanners — KMP, Boyer–Moore and its Horspool and Sunday variants, Rabin–Karp, Shift-Or, Two-Way and Z — with their failure-function helpers.",
    expected: 8,
    owner: "W9",
  },
  {
    id: "succinct",
    phase: 7,
    title: "Succinct Structures",
    blurb:
      "Rank/select bit vectors, balanced parentheses, LOUDS, wavelet trees and matrices, and Elias–Fano sequences: near-information-theoretic indexes with rank and select primitives.",
    expected: 6,
    owner: "W9",
  },
];

export const MODULE_BY_ID: ReadonlyMap<ModuleId, ModuleManifest> = new Map(
  MODULES.map((module) => [module.id, module]),
);

/* -------------------------------------------------------------------------- */
/* Workstreams                                                                */
/* -------------------------------------------------------------------------- */

export type WorkstreamId =
  | "W0"
  | "W1"
  | "W2"
  | "W3"
  | "W4"
  | "W5"
  | "W6"
  | "W7"
  | "W8"
  | "W9";

export interface Workstream {
  id: WorkstreamId;
  title: string;
  modules: readonly ModuleId[];
  /** Files/directories this workstream owns. Nothing else may be edited. */
  owns: readonly string[];
  /** Target structure count across the owned modules. */
  target: number;
}

export const WORKSTREAMS: readonly Workstream[] = [
  {
    id: "W0",
    title: "Architect — shell, visualization toolkit & reference adapter",
    modules: [],
    owns: [
      "demo/src/registry/**",
      "demo/src/viz/**",
      "demo/src/ui/**",
      "demo/src/styles/**",
      "demo/src/app.ts",
      "demo/src/main.ts",
      "demo/src/structures/index.ts",
      "demo/src/structures/lists/array-list.ts",
    ],
    target: 1,
  },
  {
    id: "W1",
    title: "Phase 1 — Lists, Trees & Graphs",
    modules: ["lists", "trees", "graphs"],
    owns: [
      "demo/src/structures/lists/** (additions; array-list.ts is the W0 reference)",
      "demo/src/structures/trees/**",
      "demo/src/structures/graphs/**",
    ],
    target: 23,
  },
  {
    id: "W2",
    title: "Hash Tables & Sets",
    modules: ["hash-tables", "sets"],
    owns: ["demo/src/structures/hash-tables/**", "demo/src/structures/sets/**"],
    target: 25,
  },
  {
    id: "W3",
    title: "Heaps, Leftist & Skew Heaps",
    modules: ["heaps", "leftist-trees", "skew-heaps"],
    owns: [
      "demo/src/structures/heaps/**",
      "demo/src/structures/leftist-trees/**",
      "demo/src/structures/skew-heaps/**",
    ],
    target: 16,
  },
  {
    id: "W4",
    title: "DEPQs & Prefix Codes",
    modules: ["depq", "mwpl-trees"],
    owns: [
      "demo/src/structures/depq/**",
      "demo/src/structures/mwpl-trees/**",
    ],
    target: 11,
  },
  {
    id: "W5",
    title: "Balanced, Splay, Randomized & Finger Trees",
    modules: ["balanced-trees", "splay-trees", "randomized", "finger-search-trees"],
    owns: [
      "demo/src/structures/balanced-trees/**",
      "demo/src/structures/splay-trees/**",
      "demo/src/structures/randomized/**",
      "demo/src/structures/finger-search-trees/**",
    ],
    target: 11,
  },
  {
    id: "W6",
    title: "B-Trees, Tries & Suffix Indexes",
    modules: ["b-trees", "tries", "suffix"],
    owns: [
      "demo/src/structures/b-trees/**",
      "demo/src/structures/tries/**",
      "demo/src/structures/suffix/**",
    ],
    target: 13,
  },
  {
    id: "W7",
    title: "Phase 6 — Spatial Point Indexes",
    modules: ["spatial"],
    owns: ["demo/src/structures/spatial/**"],
    target: 7,
  },
  {
    id: "W8",
    title: "Phase 6 — Planar, Interval, Partition & Approximate Indexes",
    modules: ["pslg", "interval-trees", "quadtrees", "bsp", "r-trees", "approximate"],
    owns: [
      "demo/src/structures/pslg/**",
      "demo/src/structures/interval-trees/**",
      "demo/src/structures/quadtrees/**",
      "demo/src/structures/bsp/**",
      "demo/src/structures/r-trees/**",
      "demo/src/structures/approximate/**",
    ],
    target: 28,
  },
  {
    id: "W9",
    title: "Phase 7 — Advanced & Specialised Structures",
    modules: [
      "cache-oblivious",
      "cuttings",
      "distance-oracles",
      "dynamic-graphs",
      "dynamic-trees",
      "external-memory",
      "integer-keys",
      "kinetic",
      "online-dictionaries",
      "persistent",
      "pq-trees",
      "spatiotemporal",
      "string-search",
      "succinct",
      "suffix",
    ],
    owns: [
      "demo/src/structures/cache-oblivious/**",
      "demo/src/structures/cuttings/**",
      "demo/src/structures/distance-oracles/**",
      "demo/src/structures/dynamic-graphs/**",
      "demo/src/structures/dynamic-trees/**",
      "demo/src/structures/external-memory/**",
      "demo/src/structures/integer-keys/**",
      "demo/src/structures/kinetic/**",
      "demo/src/structures/online-dictionaries/**",
      "demo/src/structures/persistent/**",
      "demo/src/structures/pq-trees/**",
      "demo/src/structures/spatiotemporal/**",
      "demo/src/structures/string-search/**",
      "demo/src/structures/succinct/**",
      "demo/src/structures/suffix/fm-index.ts (additions only; the other suffix adapters are W6)",
    ],
    target: 63,
  },
];

export const WORKSTREAM_BY_ID: ReadonlyMap<WorkstreamId, Workstream> = new Map(
  WORKSTREAMS.map((stream) => [stream.id, stream]),
);

export const TOTAL_EXPECTED = MODULES.reduce((sum, module) => sum + module.expected, 0);

/** Modules grouped by phase, in manifest order, for the sidebar. */
export function modulesByPhase(): ReadonlyArray<{
  phase: PhaseInfo;
  modules: readonly ModuleManifest[];
}> {
  return PHASES.map((phase) => ({
    phase,
    modules: MODULES.filter((module) => module.phase === phase.phase),
  }));
}
