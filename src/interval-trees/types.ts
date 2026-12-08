import type { Comparator, Container } from "../core/index.ts";

/** A closed interval `[lo, hi]` with finite endpoints and `lo <= hi`. */
export interface Interval {
  lo: number;
  hi: number;
}

/** One active interval/value pair. `seq` preserves insertion order for deterministic results. */
export interface IntervalEntry<T> {
  interval: Interval;
  value: T;
  seq: number;
  active: boolean;
}

/**
 * Index over closed intervals from Part 17.
 *
 * `stab(p)` reports intervals containing `p` (endpoints included); `overlap(q)` reports intervals
 * intersecting `q`; `enclosing(p)` reports intervals strictly containing `p`, i.e. `lo < p < hi`.
 * Every query reports values in insertion order.
 */
export interface IntervalIndex<T> extends Container<[Interval, T]> {
  insert(interval: Interval, value: T): void;
  delete(interval: Interval, value?: T): boolean;
  stab(point: number): T[];
  overlap(interval: Interval): T[];
  enclosing(point: number): T[];
}

/**
 * Options shared by the interval trees. `seed` is accepted for compatibility and ignored: the
 * augmented tree is a deterministic AVL tree.
 */
export interface IntervalTreeOptions {
  seed?: number;
}

/** Coordinates of the elementary intervals used by `IntervalSegmentTree`. */
export interface IntervalSegmentTreeOptions {
  coordinates: Iterable<number>;
}

/** Aggregate segment tree over a fixed array of values. Ranges are half-open `[lo, hi)`. */
export interface SegmentTree<T> extends Container<T> {
  build(values: Iterable<T>): void;
  update(index: number, value: T): void;
  query(lo: number, hi: number): T;
  rangeUpdate(lo: number, hi: number, value: T): void;
}

/** Construction options for the aggregate `SegmentTree`. */
export interface SegmentTreeOptions<T> {
  /** Associative aggregate; defaults to numeric addition. */
  combine?: (a: T, b: T) => number | T;
  /** Aggregate of an empty range. Defaults to `0` for the default addition. */
  identity?: T;
  /** Apply a lazy range update to one node aggregate covering `length` elements. */
  apply?: (aggregate: T, update: T, length: number) => T;
  /** Compose two pending lazy updates; defaults to numeric addition. */
  compose?: (previous: T, next: T) => T;
  /**
   * Equality used by `validate`. The default compares numbers exactly while the data are safe
   * integers and otherwise allows only the accumulated floating-point rounding error; other values
   * use `Object.is`.
   */
  equals?: (a: T, b: T) => boolean;
}

/** One-dimensional range tree over ascending numeric keys. `range` is a closed query. */
export interface RangeTree<T> extends Container<T> {
  build(points: Iterable<readonly [number, T]>): void;
  insert(key: number, value: T): void;
  delete(key: number, value?: T): boolean;
  range(lo: number, hi: number): T[];
}

/** Three-sided priority search tree: `xMin <= x <= xMax` and `y <= yMax`. */
export interface PrioritySearchTree<T> extends Container<[number, number, T]> {
  insert(x: number, y: number, value: T): void;
  delete(x: number, y: number): boolean;
  query3Sided(xMin: number, xMax: number, yMax: number): T[];
}

/** Construction options for the priority search tree. */
export interface PrioritySearchTreeOptions {
  seed?: number;
}

/** Options for `FenwickTree`. The defaults are numeric addition and subtraction. */
export interface FenwickTreeOptions<T> {
  add?: (a: T, b: T) => T;
  subtract?: (a: T, b: T) => T;
  identity?: T;
}

/** Fenwick (binary indexed) tree over an invertible additive group. */
export interface FenwickTree<T> extends Container<T> {
  build(values: Iterable<T>): void;
  update(index: number, delta: T): void;
  prefix(end: number): T;
  query(lo: number, hi: number): T;
  lowerBound(target: T): number;
}

/** Options for the idempotent sparse table. */
export interface SparseTableOptions<T> {
  /** Idempotent aggregate such as `Math.min`; defaults to numeric minimum. */
  combine?: (a: T, b: T) => T;
  /** Aggregate returned by an empty query; defaults to `Infinity` for numeric minimum. */
  identity?: T;
  /** Equality used by `validate`; defaults to `Object.is`. */
  equals?: (a: T, b: T) => boolean;
}

/** Options for `RangeMinimumQuery`. */
export interface RangeMinimumQueryOptions<T> {
  /** Comparator used to choose the leftmost minimum; defaults to `defaultComparator`. */
  compare?: Comparator<T>;
}

/** A point/key pair accepted by `RangeTree.build`. */
export type RangeTreePoint<T> = readonly [number, T];

/** A stored priority-search-tree point. */
export interface PrioritySearchEntry<T> {
  x: number;
  y: number;
  value: T;
  seq: number;
  active: boolean;
}
