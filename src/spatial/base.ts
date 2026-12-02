import { assertDefined, ContainerBase } from "../core/index.ts";
import type { Bounds, NearestResult, Point } from "../core/index.ts";

import {
  euclideanDistance,
  euclideanDistanceSquared,
  NearestCollector,
  pointInBounds,
  resolvePointOptions,
  sortCandidates,
  validateBounds,
  validatePoint,
  validateRadius,
  withinRadius,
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

/** Tombstone budget before the shared entry list is compacted in place. */
const COMPACTION_THRESHOLD = 32;

/** O(d): exact-coordinate key; `pointsEqual` and `Number#toString` make this a faithful map key. */
function pointKey(point: Point): string {
  return point.join(",");
}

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
  /** Live entries keyed by exact coordinates, so deletion does not scan every entry. */
  private _byPoint = new Map<string, SpatialEntry<T>[]>();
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
    const key = pointKey(copy);
    const bucket = this._byPoint.get(key);
    if (bucket === undefined) {
      this._byPoint.set(key, [entry]);
    } else {
      bucket.push(entry);
    }
    this._size++;
    this.onInsert(entry);
    this.touch();
  }

  /**
   * O(d + m): removes the first active entry at `point` and, when supplied, with `value`, where `m`
   * is the number of entries at those coordinates. A coordinate lookup replaces the former full
   * scan, so delete no longer costs O(n).
   */
  delete(point: Point, value?: T): boolean {
    const target = validatePoint(point, this.dimensions);
    const key = pointKey(target);
    const bucket = this._byPoint.get(key);
    if (bucket === undefined) {
      return false;
    }
    for (let index = 0; index < bucket.length; index++) {
      const entry = bucket[index] as SpatialEntry<T>;
      if (value !== undefined && entry.value !== value) {
        continue;
      }
      entry.active = false;
      bucket.splice(index, 1);
      if (bucket.length === 0) {
        this._byPoint.delete(key);
      }
      this._size--;
      this.onDelete(entry);
      this.compactEntries();
      this.touch();
      return true;
    }
    return false;
  }

  /** O(1): discards all entries and resets structure-specific state. */
  override clear(): void {
    this.entries = [];
    this._byPoint = new Map();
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

  /**
   * O(n) when it runs, O(1) amortized per delete: physically drops tombstoned entries once they
   * number at least 32 and at least the live count, so each O(n) pass is paid for by that many
   * deletions. The live entry objects are unchanged, so structure-specific references stay valid;
   * this only keeps the shared entry list (used by scans, serialization, and rebuilds) within
   * twice the live size.
   */
  protected compactEntries(): void {
    const inactive = this.entries.length - this._size;
    // Amortized O(1) per delete: compact only after tombstones outnumber live entries, so the
    // filtering cost is charged to at least as many deletions.
    if (inactive < COMPACTION_THRESHOLD || inactive < this._size) {
      return;
    }
    this.entries = this.entries.filter((entry) => entry.active);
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
    this._byPoint = new Map();
    for (const entry of entries) {
      const key = pointKey(entry.point);
      const bucket = this._byPoint.get(key);
      if (bucket === undefined) {
        this._byPoint.set(key, [entry]);
      } else {
        bucket.push(entry);
      }
    }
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

  /**
   * O(n log k + k log k): up to `k` nearest active entries from a linear scan through a bounded
   * max-heap; O(n) for a constant k.
   */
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
      if (withinRadius(distance, radius)) {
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
