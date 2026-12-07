import type {
  Bounds,
  NearestResult,
  Point,
  SpatialIndex,
} from "../core/index.ts";

/** Split heuristics available to the generic R-tree. */
export type RTreeSplit = "quadratic" | "linear";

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
