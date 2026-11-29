import { assertDefined, ContainerBase } from "../core/index.ts";
import type { Bounds, NearestResult, Point } from "../core/index.ts";

import {
  euclideanDistance,
  euclideanDistanceSquared,
  NearestCollector,
  pointInBounds,
  pointsEqual,
  resolvePointOptions,
  sortCandidates,
  validateBounds,
  validatePoint,
  validateRadius,
} from "./geometry.ts";
import type {
  DistanceCandidate,
  ResolvedPointOptions,
} from "./geometry.ts";
import { serializeSpatialEntries } from "./serialization.ts";
import type {
  Metric,
  PointIndex,
  PointIndexOptions,
  SpatialEntry,
} from "./types.ts";

/**
 * Shared container plumbing for the point indexes: dimension and metric resolution, defensive
 * point copies, insertion-order iteration, deterministic result ordering, serialization, argument
 * validation, and the common `PointIndex` surface.
 *
 * Subclasses supply the per-structure insertion/deletion hooks plus the actual range, nearest, and
 * structural-validation walks.
 */
export abstract class PointIndexBase<T>
  extends ContainerBase<T>
  implements PointIndex<T>
{
  readonly dimensions: number;
  readonly metric: Metric;
  readonly leafSize: number;
  protected readonly euclidean: boolean;
  protected entries: SpatialEntry<T>[] = [];
  protected _nextSeq = 0;

  protected constructor(options: PointIndexOptions | undefined) {
    super();
    const resolved: ResolvedPointOptions = resolvePointOptions(
      options,
      this.constructor.name,
    );
    this.dimensions = resolved.dimensions;
    this.metric = resolved.metric;
    this.leafSize = resolved.leafSize;
    this.euclidean = resolved.euclidean;
  }

  /** Serialized `type` tag used by `serialize` and the static `deserialize` factories. */
  protected abstract get serializationType(): string;

  /** Called after a new active entry has been appended and `size` has been incremented. */
  protected abstract onInsert(entry: SpatialEntry<T>): void;

  /** Called after an entry has been marked inactive and `size` has been decremented. */
  protected abstract onDelete(entry: SpatialEntry<T>): void;

  /** Called when every entry is discarded; resets structure-specific state. */
  protected abstract onClear(): void;

  /** Exact closed-box query over active entries in insertion order. */
  protected abstract searchBounds(bounds: Bounds): T[];

  /** Up to `k` nearest candidates, already sorted by distance then insertion order. */
  protected abstract nearestCandidates(
    point: Point,
    k: number,
  ): DistanceCandidate<T>[];

  /** Every active entry within `radius`, sorted by distance then insertion order. */
  protected abstract rangeCandidates(
    point: Point,
    radius: number,
  ): DistanceCandidate<T>[];

  /** Structure-specific invariant check. Must not mutate the structure. */
  protected abstract validateStructure(): true | string;

  /** O(n): replaces the contents with the supplied point/value pairs. */
  abstract build(points: Iterable<readonly [Point, T]>): void;

  /** O(d): stores a defensive copy of `point` and a non-undefined value. */
  insert(point: Point, value: T): void {
    const copy = validatePoint(point, this.dimensions);
    assertDefined(value, "value");
    const entry: SpatialEntry<T> = {
      point: copy,
      value,
      seq: this._nextSeq++,
      active: true,
    };
    this.entries.push(entry);
    this._size++;
    this.onInsert(entry);
    this.touch();
  }

  /**
   * O(d + n) for the lazy-rebuild indexes and O(d + h) for the kd-tree: removes the first active
   * entry matching `point` and, when supplied, `value`. Returns false when nothing matches.
   */
  delete(point: Point, value?: T): boolean {
    const target = validatePoint(point, this.dimensions);
    for (const entry of this.entries) {
      if (!entry.active) {
        continue;
      }
      if (!pointsEqual(entry.point, target)) {
        continue;
      }
      if (value !== undefined && entry.value !== value) {
        continue;
      }
      entry.active = false;
      this._size--;
      this.onDelete(entry);
      this.touch();
      return true;
    }
    return false;
  }

  /** O(1): discards all entries and resets structure-specific state. */
  override clear(): void {
    this.entries = [];
    this._size = 0;
    this._nextSeq = 0;
    this.onClear();
    this.touch();
  }

  /** O(n): active values in insertion order. */
  override toArray(): T[] {
    const values: T[] = [];
    for (const entry of this.entries) {
      if (entry.active) {
        values.push(entry.value);
      }
    }
    return values;
  }

  /** O(n) to snapshot, O(1) per step; mutating the index invalidates the iterator. */
  override [Symbol.iterator](): IterableIterator<T> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(n) for kd-trees, O(n) scan for the other indexes: exact closed-box query. */
  search(bounds: Bounds): T[] {
    return this.searchBounds(validateBounds(bounds, this.dimensions));
  }

  /** Up to `k` nearest values sorted by increasing distance, ties in insertion order. */
  nearest(point: Point, k = 1): NearestResult<T>[] {
    const query = validatePoint(point, this.dimensions);
    if (typeof k !== "number" || !Number.isInteger(k)) {
      throw new TypeError("k must be an integer");
    }
    if (k < 0) {
      throw new RangeError("k must be non-negative");
    }
    if (k === 0 || this._size === 0) {
      return [];
    }
    return this.nearestCandidates(query, k).map((candidate) => ({
      value: candidate.value,
      distance: candidate.distance,
    }));
  }

  /** Every active entry within `radius`, sorted by distance, ties in insertion order. */
  range(point: Point, radius: number): NearestResult<T>[] {
    const query = validatePoint(point, this.dimensions);
    const distance = validateRadius(radius);
    if (this._size === 0) {
      return [];
    }
    return this.rangeCandidates(query, distance).map((candidate) => ({
      value: candidate.value,
      distance: candidate.distance,
    }));
  }

  /** O(n·d): validates stored points, values, the size counter, and structure invariants. */
  override validate(): true | string {
    let active = 0;
    for (const entry of this.entries) {
      if (entry.value === undefined) {
        return "an entry has an undefined value";
      }
      try {
        validatePoint(entry.point, this.dimensions, "stored point");
      } catch (error) {
        return error instanceof Error ? error.message : "invalid stored point";
      }
      if (entry.active) {
        active++;
      }
    }
    if (active !== this._size) {
      return `size is ${this._size} but ${active} entries are active`;
    }
    return this.validateStructure();
  }

  /** O(n): serializes the active entries in insertion order. */
  serialize(): string {
    return serializeSpatialEntries(
      this.serializationType,
      this.dimensions,
      this.activeEntries(),
    );
  }

  /** O(d): distance under the configured metric, with result validation. */
  protected distance(a: Point, b: Point): number {
    if (this.euclidean) {
      return euclideanDistance(a, b);
    }
    const value = this.metric(a, b);
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new TypeError("metric must return a finite number");
    }
    if (value < 0) {
      throw new RangeError("metric must return a non-negative number");
    }
    return value;
  }

  /** O(d): squared Euclidean distance, used for kd-tree pruning. */
  protected squaredDistance(a: Point, b: Point): number {
    return euclideanDistanceSquared(a, b);
  }

  /** O(n): the live entries in insertion order. */
  protected activeEntries(): SpatialEntry<T>[] {
    return this.entries.filter((entry) => entry.active);
  }

  /** O(n·d): replaces the contents from `[point, value]` pairs without touching the structure. */
  protected load(points: Iterable<readonly [Point, T]>): void {
    const entries: SpatialEntry<T>[] = [];
    let seq = 0;
    for (const pair of points) {
      if (!Array.isArray(pair) || pair.length !== 2) {
        throw new TypeError("build entries must be [point, value] pairs");
      }
      const point = validatePoint(pair[0], this.dimensions);
      assertDefined(pair[1], "value");
      entries.push({
        point,
        value: pair[1],
        seq: seq++,
        active: true,
      });
    }
    this.entries = entries;
    this._size = entries.length;
    this._nextSeq = seq;
    this.onClear();
    this.touch();
  }

  /** O(n): exact closed-box scan over active entries in insertion order. */
  protected scanBounds(bounds: Bounds): T[] {
    const found: SpatialEntry<T>[] = [];
    for (const entry of this.entries) {
      if (entry.active && pointInBounds(entry.point, bounds)) {
        found.push(entry);
      }
    }
    return found.map((entry) => entry.value);
  }

  /** O(n log k): up to `k` nearest active entries from a linear scan. */
  protected scanNearest(point: Point, k: number): DistanceCandidate<T>[] {
    const collector = new NearestCollector<T>(k);
    for (const entry of this.entries) {
      if (entry.active) {
        collector.add(
          entry.value,
          this.distance(point, entry.point),
          entry.seq,
        );
      }
    }
    return collector.results();
  }

  /** O(n log n): every active entry within `radius` from a linear scan. */
  protected scanRange(point: Point, radius: number): DistanceCandidate<T>[] {
    const candidates: DistanceCandidate<T>[] = [];
    for (const entry of this.entries) {
      if (!entry.active) {
        continue;
      }
      const distance = this.distance(point, entry.point);
      if (distance <= radius) {
        candidates.push({ value: entry.value, distance, seq: entry.seq });
      }
    }
    return this.sortedCandidates(candidates);
  }

  /** O(k log k): deterministic result ordering shared by every query hook. */
  protected sortedCandidates(
    candidates: readonly DistanceCandidate<T>[],
  ): DistanceCandidate<T>[] {
    return sortCandidates(candidates);
  }
}
