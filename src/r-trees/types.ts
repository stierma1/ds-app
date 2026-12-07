import type {
  Bounds,
  NearestResult,
  Point,
  SpatialIndex,
} from "../core/index.ts";

/** Split heuristics available to the generic R-tree. */
export type RTreeSplit = "quadratic" | "linear" | "rstar";

/** Construction options for every generic R-tree. */
export interface RTreeOptions {
  /** Fixed dimensionality of every bounding box; required and at least one. */
  dimensions: number;
  /** Maximum entries or children per node `B`; defaults to 8 and must be at least 2. */
  maxEntries?: number;
  /** Minimum non-root occupancy `m`; defaults to `ceil(B / 2)`. */
  minEntries?: number;
  /** Node-split heuristic; defaults to `quadratic`. */
  split?: RTreeSplit;
}

/** Construction options for the R+-tree. */
export interface RPlusTreeOptions {
  /** Fixed dimensionality of every bounding box; required and at least one. */
  dimensions: number;
  /** Maximum entries or children per node `B`; defaults to 8 and must be at least 2. */
  maxEntries?: number;
  /** Minimum non-root occupancy `m`; defaults to `ceil(B / 2)`. */
  minEntries?: number;
}

/** Construction options for the R*-tree. */
export interface RStarTreeOptions {
  /** Fixed dimensionality of every bounding box; required and at least one. */
  dimensions: number;
  /** Maximum entries or children per node `B`; defaults to 8 and must be at least 2. */
  maxEntries?: number;
  /** Minimum non-root occupancy `m`; defaults to `ceil(B / 2)`. */
  minEntries?: number;
}

/** Construction options for the Hilbert R-tree. */
export interface HilbertRTreeOptions {
  /** Fixed dimensionality of every bounding box; required and at least one. */
  dimensions: number;
  /** Maximum entries or children per node `B`; defaults to 8 and must be at least 2. */
  maxEntries?: number;
  /** Minimum non-root occupancy `m`; defaults to `ceil(B / 2)`. */
  minEntries?: number;
}

/**
 * Generic R-tree over axis-aligned boxes from Part 20. Logical entries are stored once even
 * though their boxes may overlap; `size`, iteration, and serialization count each entry once.
 */
export interface RTree<T> extends SpatialIndex<T> {
  readonly dimensions: number;
  readonly maxEntries: number;
  readonly minEntries: number;
  readonly split: RTreeSplit;
  /** Number of node levels; zero when empty and one for a root leaf. */
  readonly height: number;
  /** Replaces the contents by packing the entries with Sort-Tile-Recursive bulk loading. */
  bulkLoad(entries: Iterable<readonly [Bounds, T]>): void;
  /** Alias for `bulkLoad`. */
  build(entries: Iterable<readonly [Bounds, T]>): void;
  /** Up to `k` boxes nearest to `point`, ordered by box distance then insertion order. */
  nearest(point: Point, k?: number): NearestResult<T>[];
  /** Every box within `radius` of `point`, ordered by box distance then insertion order. */
  range(point: Point, radius: number): NearestResult<T>[];
}

/**
 * R+-tree over axis-aligned boxes from Part 20. Entries whose boxes overlap multiple child regions
 * are stored in each matching leaf, so queries never miss a logical entry even after the tree
 * partitions space; `size`, iteration, and serialization still count each entry once.
 */
export interface RPlusTree<T> extends SpatialIndex<T> {
  readonly dimensions: number;
  readonly maxEntries: number;
  readonly minEntries: number;
  /** Number of node levels; zero when empty and one for a root leaf. */
  readonly height: number;
  /** Replaces the contents by inserting the entries with R+-tree duplication. */
  bulkLoad(entries: Iterable<readonly [Bounds, T]>): void;
  /** Alias for `bulkLoad`. */
  build(entries: Iterable<readonly [Bounds, T]>): void;
  /** Up to `k` boxes nearest to `point`, ordered by box distance then insertion order. */
  nearest(point: Point, k?: number): NearestResult<T>[];
  /** Every box within `radius` of `point`, ordered by box distance then insertion order. */
  range(point: Point, radius: number): NearestResult<T>[];
}

/**
 * R*-tree over axis-aligned boxes from Part 20. Insertion chooses the child by overlap enlargement at
 * the leaf level and area enlargement above it; overfull nodes perform forced reinsertion before
 * using the R* split that minimizes group margins and then overlap. Logical entries are still stored
 * once, so `size`, iteration, queries, deletion, and serialization match the generic `RTree`.
 */
export interface RStarTree<T> extends SpatialIndex<T> {
  readonly dimensions: number;
  readonly maxEntries: number;
  readonly minEntries: number;
  /** Number of node levels; zero when empty and one for a root leaf. */
  readonly height: number;
  /** Replaces the contents by packing the entries with Sort-Tile-Recursive bulk loading. */
  bulkLoad(entries: Iterable<readonly [Bounds, T]>): void;
  /** Alias for `bulkLoad`. */
  build(entries: Iterable<readonly [Bounds, T]>): void;
  /** Up to `k` boxes nearest to `point`, ordered by box distance then insertion order. */
  nearest(point: Point, k?: number): NearestResult<T>[];
  /** Every box within `radius` of `point`, ordered by box distance then insertion order. */
  range(point: Point, radius: number): NearestResult<T>[];
}

/**
 * Hilbert R-tree over axis-aligned boxes from Part 20. Every entry receives a Hilbert key from its
 * box center, nodes track the largest key in their subtree, and insertion follows the smallest
 * subtree key at least as large as the new key. Overfull nodes split along Hilbert order into two
 * groups that minimize total area, so nearby boxes tend to share a leaf. Logical entries are stored
 * once, matching the `RTree` iteration, query, deletion, and serialization semantics.
 */
export interface HilbertRTree<T> extends SpatialIndex<T> {
  readonly dimensions: number;
  readonly maxEntries: number;
  readonly minEntries: number;
  /** Number of node levels; zero when empty and one for a root leaf. */
  readonly height: number;
  /** Replaces the contents by packing entries in Hilbert order. */
  bulkLoad(entries: Iterable<readonly [Bounds, T]>): void;
  /** Alias for `bulkLoad`. */
  build(entries: Iterable<readonly [Bounds, T]>): void;
  /** Up to `k` boxes nearest to `point`, ordered by box distance then insertion order. */
  nearest(point: Point, k?: number): NearestResult<T>[];
  /** Every box within `radius` of `point`, ordered by box distance then insertion order. */
  range(point: Point, radius: number): NearestResult<T>[];
}

/** Construction options for the packed Sort-Tile-Recursive tree. */
export interface STRTreeOptions {
  /** Fixed dimensionality of every bounding box; required and at least one. */
  dimensions: number;
  /** Node capacity `B`; defaults to 8 and must be at least 2. */
  maxEntries?: number;
}

/**
 * Packed, static R-tree from Part 20. `build`/`bulkLoad` pack the entries with Sort-Tile-Recursive
 * tiling into nearly full nodes; the tree is read-only afterwards, so `insert` and `delete` throw
 * `UnsupportedError`.
 */
export interface STRTree<T> extends SpatialIndex<T> {
  readonly dimensions: number;
  readonly maxEntries: number;
  /** Number of node levels; zero when empty and one for a root leaf. */
  readonly height: number;
  /** Replaces the contents with a packed tree. */
  bulkLoad(entries: Iterable<readonly [Bounds, T]>): void;
  /** Alias for `bulkLoad`. */
  build(entries: Iterable<readonly [Bounds, T]>): void;
  nearest(point: Point, k?: number): NearestResult<T>[];
  range(point: Point, radius: number): NearestResult<T>[];
}

/** BVH construction strategies. */
export type BVHBuild = "sah" | "median" | "lbvh";

/** Construction options for the bounding-volume hierarchy. */
export interface BVHOptions {
  /** Fixed dimensionality of every bounding box; required and at least one. */
  dimensions: number;
  /** Build strategy used by `build`; defaults to `sah`. */
  build?: BVHBuild;
  /** Maximum entries per leaf; defaults to 4 and must be at least 1. */
  leafSize?: number;
}

/** One ray hit: the ray is inside `value`'s box for parameters in `[tMin, tMax]`. */
export interface RayHit<T> {
  value: T;
  tMin: number;
  tMax: number;
}

/**
 * Bounding-volume hierarchy from Part 20: a binary, unbalanced tree of boxes built to minimize
 * traversal cost. `build` replaces the contents, `refit` keeps the topology and recomputes boxes,
 * and `raycast`/`overlaps`/`selfOverlaps` answer ray and broad-phase collision queries.
 */
export interface BVH<T> extends SpatialIndex<T> {
  readonly dimensions: number;
  /** The configured build strategy. */
  readonly buildMethod: BVHBuild;
  readonly leafSize: number;
  /** Number of node levels; zero when empty and one for a root leaf. */
  readonly height: number;
  build(entries: Iterable<readonly [Bounds, T]>): void;
  refit(entries: Iterable<readonly [Bounds, T]>): void;
  raycast(origin: Point, direction: Point, maxDistance?: number): RayHit<T>[];
  overlaps(other: BVH<T>): Array<[T, T]>;
  selfOverlaps(): Array<[T, T]>;
}
