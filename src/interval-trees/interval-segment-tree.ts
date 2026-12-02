import {
  parseSerialized,
  readArray,
  readNumberValue,
} from "../core/index.ts";
import { IntervalIndexBase } from "./base.ts";
import type {
  Interval,
  IntervalEntry,
  IntervalSegmentTreeOptions,
} from "./types.ts";
import {
  readIntervalEntries,
  validateFinite,
  validateInterval,
} from "./validation.ts";

function resolveCoordinates(
  options: IntervalSegmentTreeOptions | Iterable<number>,
): number[] {
  if (options === null || typeof options !== "object") {
    throw new TypeError("coordinates are required");
  }
  const source =
    typeof (options as { [Symbol.iterator]?: unknown })[Symbol.iterator] ===
      "function" && !("coordinates" in options)
      ? (options as Iterable<number>)
      : (options as IntervalSegmentTreeOptions).coordinates;
  if (source === undefined) {
    throw new TypeError("coordinates are required");
  }
  const values: number[] = [];
  for (const value of source) {
    values.push(validateFinite(value, "coordinate"));
  }
  values.sort((a, b) => a - b);
  const unique: number[] = [];
  for (const value of values) {
    if (unique.length === 0 || unique[unique.length - 1] !== value) {
      unique.push(value);
    }
  }
  if (unique.length === 0) {
    throw new RangeError("at least one coordinate is required");
  }
  return unique;
}

/**
 * Classic interval segment tree over a fixed set of elementary intervals.
 *
 * Coordinates supplied at construction define the cells `[c[i], c[i+1])`. An inserted closed
 * interval must have both endpoints among the coordinates; it is stored at the `O(log n)` canonical
 * nodes covering its elementary cells, and a degenerate `lo === hi` point interval is kept in a
 * per-coordinate bucket. Stabbing walks one root-to-leaf path (plus the adjacent path when the query
 * lands exactly on a coordinate, so intervals ending there are reported) and reports `O(log n + k)`
 * results.
 */
export class IntervalSegmentTree<T> extends IntervalIndexBase<T> {
  private readonly _coordinates: number[];
  private readonly _coordinateIndex: Map<number, number>;
  private _tree: IntervalEntry<T>[][] = [];
  private _points: IntervalEntry<T>[][] = [];

  /** O(n log n): sorts and deduplicates `coordinates` and builds empty canonical nodes. */
  constructor(options: IntervalSegmentTreeOptions | Iterable<number>) {
    super();
    this._coordinates = resolveCoordinates(options);
    this._coordinateIndex = new Map();
    for (let index = 0; index < this._coordinates.length; index++) {
      this._coordinateIndex.set(this._coordinates[index] as number, index);
    }
    this.resetStructure();
  }

  /** O(n log n): rebuilds from serialized entries and their recorded coordinates. */
  static deserialize<T>(
    json: unknown,
    options?: IntervalSegmentTreeOptions | Iterable<number>,
  ): IntervalSegmentTree<T> {
    const record = parseSerialized(json, "IntervalSegmentTree");
    const rawCoordinates = readArray(record, "coordinates");
    const coordinates = rawCoordinates.map((value, index) =>
      readNumberValue(value, `coordinates[${index}]`),
    );
    if (options === undefined) {
      return IntervalSegmentTree.fromPayload<T>(json, coordinates);
    }
    const tree = new IntervalSegmentTree<T>(options);
    for (const entry of readIntervalEntries<T>(
      json,
      "IntervalSegmentTree",
    )) {
      tree.insert(entry.interval, entry.value);
    }
    return tree;
  }

  private static fromPayload<T>(
    json: unknown,
    coordinates: number[],
  ): IntervalSegmentTree<T> {
    const tree = new IntervalSegmentTree<T>(coordinates);
    for (const entry of readIntervalEntries<T>(
      json,
      "IntervalSegmentTree",
    )) {
      tree.insert(entry.interval, entry.value);
    }
    return tree;
  }

  protected override get serializationType(): string {
    return "IntervalSegmentTree";
  }

  protected override serializationPayload(): Record<string, unknown> {
    return { coordinates: [...this._coordinates] };
  }

  protected override validateInsertion(interval: Interval): void {
    if (!this._coordinateIndex.has(interval.lo)) {
      throw new RangeError(
        `interval.lo ${interval.lo} is not one of the fixed coordinates`,
      );
    }
    if (!this._coordinateIndex.has(interval.hi)) {
      throw new RangeError(
        `interval.hi ${interval.hi} is not one of the fixed coordinates`,
      );
    }
  }

  protected override onInsert(entry: IntervalEntry<T>): void {
    const loIndex = this._coordinateIndex.get(entry.interval.lo) as number;
    const hiIndex = this._coordinateIndex.get(entry.interval.hi) as number;
    if (loIndex === hiIndex) {
      (this._points[loIndex] as IntervalEntry<T>[]).push(entry);
      return;
    }
    if (this._tree.length > 0) {
      this.addCanonical(1, 0, this.cellCount() - 1, loIndex, hiIndex - 1, entry);
    }
  }

  protected override onDelete(entry: IntervalEntry<T>): void {
    // Remove the entry from its canonical nodes immediately so stabbing does not slow down as
    // deleted intervals accumulate.
    const loIndex = this._coordinateIndex.get(entry.interval.lo);
    const hiIndex = this._coordinateIndex.get(entry.interval.hi);
    if (loIndex === undefined || hiIndex === undefined) {
      return;
    }
    if (loIndex === hiIndex) {
      const bucket = this._points[loIndex] as IntervalEntry<T>[];
      const index = bucket.indexOf(entry);
      if (index >= 0) {
        bucket.splice(index, 1);
      }
      return;
    }
    if (this._tree.length > 0) {
      this.removeCanonical(1, 0, this.cellCount() - 1, loIndex, hiIndex - 1, entry);
    }
  }

  protected override onClear(): void {
    this.resetStructure();
  }

  override stab(point: number): T[] {
    const query = validateFinite(point, "point");
    const coordinates = this._coordinates;
    const last = coordinates.length - 1;
    if (query < (coordinates[0] as number) || query > (coordinates[last] as number)) {
      return [];
    }
    let index = this.upperBound(query) - 1;
    if (index < 0) {
      return [];
    }
    const found = new Map<number, IntervalEntry<T>>();
    const cells = this.cellCount();
    if (cells > 0) {
      const leaf = Math.min(index, cells - 1);
      this.collectPath(1, 0, cells - 1, leaf, found);
      if (index > 0 && coordinates[index] === query) {
        const leftLeaf = Math.min(index - 1, cells - 1);
        this.collectPath(1, 0, cells - 1, leftLeaf, found);
      }
    }
    if (coordinates[index] === query) {
      for (const entry of this._points[index] ?? []) {
        if (entry.active) {
          found.set(entry.seq, entry);
        }
      }
    }
    return [...found.values()]
      .sort((a, b) => a.seq - b.seq)
      .map((entry) => entry.value);
  }

  override overlap(interval: Interval): T[] {
    const query = validateInterval(interval);
    return this.collect((entry) =>
      entry.interval.lo <= query.hi && query.lo <= entry.interval.hi,
    );
  }

  override enclosing(point: number): T[] {
    const query = validateFinite(point, "point");
    return this.collect(
      (entry) => entry.interval.lo < query && query < entry.interval.hi,
    );
  }

  protected override validateStructure(): true | string {
    for (let index = 1; index < this._coordinates.length; index++) {
      if (
        (this._coordinates[index - 1] as number) >=
        (this._coordinates[index] as number)
      ) {
        return "coordinates are not strictly increasing";
      }
    }
    if (this._points.length !== this._coordinates.length) {
      return "point buckets do not match the coordinate list";
    }
    const cells = this.cellCount();
    if (
      (cells === 0 && this._tree.length !== 0) ||
      (cells > 0 && this._tree.length !== 4 * cells + 4)
    ) {
      return "canonical tree has the wrong size";
    }

    const expected = new Map<number, Set<string>>();
    for (const entry of this.entries) {
      if (!entry.active) {
        continue;
      }
      const loIndex = this._coordinateIndex.get(entry.interval.lo);
      const hiIndex = this._coordinateIndex.get(entry.interval.hi);
      if (loIndex === undefined || hiIndex === undefined) {
        return "an active interval endpoint is not a coordinate";
      }
      if (loIndex === hiIndex) {
        expected.set(entry.seq, new Set([`p:${loIndex}`]));
      } else {
        expected.set(
          entry.seq,
          new Set(
            this.canonicalNodes(loIndex, hiIndex - 1).map(
              (node) => `n:${node}`,
            ),
          ),
        );
      }
    }

    const actual = new Map<number, Set<string>>();
    const record = (seq: number, key: string): true | string => {
      let keys = actual.get(seq);
      if (keys === undefined) {
        keys = new Set();
        actual.set(seq, keys);
      }
      if (keys.has(key)) {
        return "an interval is stored more than once in the same node";
      }
      keys.add(key);
      return true;
    };
    for (let node = 1; node < this._tree.length; node++) {
      for (const entry of this._tree[node] as IntervalEntry<T>[]) {
        if (!entry.active) {
          continue;
        }
        const result = record(entry.seq, `n:${node}`);
        if (result !== true) {
          return result;
        }
      }
    }
    for (let index = 0; index < this._points.length; index++) {
      for (const entry of this._points[index] as IntervalEntry<T>[]) {
        if (!entry.active) {
          continue;
        }
        const result = record(entry.seq, `p:${index}`);
        if (result !== true) {
          return result;
        }
      }
    }

    if (actual.size !== expected.size) {
      return "active intervals are not stored at their canonical nodes";
    }
    for (const [seq, expectedKeys] of expected) {
      const actualKeys = actual.get(seq);
      if (actualKeys === undefined || actualKeys.size !== expectedKeys.size) {
        return "an interval is stored at the wrong canonical nodes";
      }
      for (const key of expectedKeys) {
        if (!actualKeys.has(key)) {
          return "an interval is stored at the wrong canonical node";
        }
      }
    }
    return true;
  }

  private cellCount(): number {
    return Math.max(0, this._coordinates.length - 1);
  }

  private resetStructure(): void {
    const cells = this.cellCount();
    this._tree = cells > 0 ? Array.from({ length: 4 * cells + 4 }, () => [] as IntervalEntry<T>[]) : [];
    this._points = Array.from(
      { length: this._coordinates.length },
      () => [] as IntervalEntry<T>[],
    );
  }

  private upperBound(value: number): number {
    let lo = 0;
    let hi = this._coordinates.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if ((this._coordinates[mid] as number) <= value) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return lo;
  }

  private removeCanonical(
    node: number,
    left: number,
    right: number,
    queryLeft: number,
    queryRight: number,
    entry: IntervalEntry<T>,
  ): void {
    if (queryLeft <= left && right <= queryRight) {
      const bucket = this._tree[node] as IntervalEntry<T>[];
      const index = bucket.indexOf(entry);
      if (index >= 0) {
        bucket.splice(index, 1);
      }
      return;
    }
    const mid = (left + right) >> 1;
    if (queryLeft <= mid) {
      this.removeCanonical(node * 2, left, mid, queryLeft, queryRight, entry);
    }
    if (queryRight > mid) {
      this.removeCanonical(
        node * 2 + 1,
        mid + 1,
        right,
        queryLeft,
        queryRight,
        entry,
      );
    }
  }

  private addCanonical(
    node: number,
    left: number,
    right: number,
    queryLeft: number,
    queryRight: number,
    entry: IntervalEntry<T>,
  ): void {
    if (queryLeft <= left && right <= queryRight) {
      (this._tree[node] as IntervalEntry<T>[]).push(entry);
      return;
    }
    const mid = (left + right) >> 1;
    if (queryLeft <= mid) {
      this.addCanonical(node * 2, left, mid, queryLeft, queryRight, entry);
    }
    if (queryRight > mid) {
      this.addCanonical(
        node * 2 + 1,
        mid + 1,
        right,
        queryLeft,
        queryRight,
        entry,
      );
    }
  }

  private canonicalNodes(
    queryLeft: number,
    queryRight: number,
  ): number[] {
    const nodes: number[] = [];
    const cells = this.cellCount();
    if (cells === 0) {
      return nodes;
    }
    const visit = (
      node: number,
      left: number,
      right: number,
    ): void => {
      if (queryLeft <= left && right <= queryRight) {
        nodes.push(node);
        return;
      }
      const mid = (left + right) >> 1;
      if (queryLeft <= mid) {
        visit(node * 2, left, mid);
      }
      if (queryRight > mid) {
        visit(node * 2 + 1, mid + 1, right);
      }
    };
    visit(1, 0, cells - 1);
    return nodes;
  }

  private collectPath(
    node: number,
    left: number,
    right: number,
    leaf: number,
    found: Map<number, IntervalEntry<T>>,
  ): void {
    for (const entry of this._tree[node] as IntervalEntry<T>[]) {
      if (entry.active) {
        found.set(entry.seq, entry);
      }
    }
    if (left === right) {
      return;
    }
    const mid = (left + right) >> 1;
    if (leaf <= mid) {
      this.collectPath(node * 2, left, mid, leaf, found);
    } else {
      this.collectPath(node * 2 + 1, mid + 1, right, leaf, found);
    }
  }
}
