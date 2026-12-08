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
 * lands exactly on a coordinate, so intervals ending there are reported) and reports `O(log m + k)`
 * results. Deletion swap-removes the entry from each canonical node through its recorded slots.
 */
export class IntervalSegmentTree<T> extends IntervalIndexBase<T> {
  private readonly _coordinates: number[];
  private readonly _coordinateIndex: Map<number, number>;
  private _tree: IntervalEntry<T>[][] = [];
  private _points: IntervalEntry<T>[][] = [];
  /**
   * Position of every live entry in each list that holds it, keyed by list (`node` for canonical
   * nodes, `-1 - index` for point buckets). Deletion swaps the last list element into the freed
   * slot, so removing an interval costs O(1) per canonical node instead of a list scan.
   */
  private _slots = new Map<IntervalEntry<T>, Map<number, number>>();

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

  /**
   * O(m log m + n log m): rebuilds from serialized entries and their recorded coordinates (or the
   * coordinates in `options`). A payload whose entries do not lie on the coordinates, or that has no
   * coordinates, is malformed and throws TypeError.
   */
  static deserialize<T>(
    json: unknown,
    options?: IntervalSegmentTreeOptions | Iterable<number>,
  ): IntervalSegmentTree<T> {
    const record = parseSerialized(json, "IntervalSegmentTree");
    const rawCoordinates = readArray(record, "coordinates");
    const coordinates = rawCoordinates.map((value, index) =>
      readNumberValue(value, `coordinates[${index}]`),
    );
    const entries = readIntervalEntries<T>(record, "IntervalSegmentTree");
    let tree: IntervalSegmentTree<T>;
    try {
      tree = new IntervalSegmentTree<T>(options ?? coordinates);
      for (const entry of entries) {
        tree.insert(entry.interval, entry.value);
      }
    } catch (error) {
      if (error instanceof RangeError) {
        throw new TypeError(`malformed IntervalSegmentTree payload: ${error.message}`);
      }
      throw error;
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
    this._slots.set(entry, new Map());
    if (loIndex === hiIndex) {
      this.place(-1 - loIndex, entry);
      return;
    }
    if (this._tree.length > 0) {
      this.addCanonical(1, 0, this.cellCount() - 1, loIndex, hiIndex - 1, entry);
    }
  }

  /** O(log m) expected: removes the entry from its canonical nodes (or point bucket) by slot. */
  protected override onDelete(entry: IntervalEntry<T>): void {
    const slots = this._slots.get(entry);
    if (slots === undefined) {
      return;
    }
    for (const list of [...slots.keys()]) {
      this.displace(list, entry);
    }
    this._slots.delete(entry);
  }

  protected override onClear(): void {
    this.resetStructure();
  }

  /** O(1): the canonical node list (`list > 0`) or point bucket (`list < 0`). */
  private listAt(list: number): IntervalEntry<T>[] {
    return (list > 0 ? this._tree[list] : this._points[-1 - list]) as IntervalEntry<T>[];
  }

  /** O(1) expected: appends `entry` to a list and records its slot. */
  private place(list: number, entry: IntervalEntry<T>): void {
    const target = this.listAt(list);
    (this._slots.get(entry) as Map<number, number>).set(list, target.length);
    target.push(entry);
  }

  /** O(1) expected: swap-removes `entry` from a list, updating the moved entry's slot. */
  private displace(list: number, entry: IntervalEntry<T>): void {
    const target = this.listAt(list);
    const slots = this._slots.get(entry) as Map<number, number>;
    const position = slots.get(list) as number;
    const last = target.pop() as IntervalEntry<T>;
    if (last !== entry) {
      target[position] = last;
      (this._slots.get(last) as Map<number, number>).set(list, position);
    }
    slots.delete(list);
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
    const slotted = (list: number, position: number, entry: IntervalEntry<T>): boolean =>
      this._slots.get(entry)?.get(list) === position;
    let stored = 0;
    for (let node = 1; node < this._tree.length; node++) {
      const bucket = this._tree[node] as IntervalEntry<T>[];
      for (let position = 0; position < bucket.length; position++) {
        const entry = bucket[position] as IntervalEntry<T>;
        if (!entry.active) {
          return "a canonical node holds a deleted interval";
        }
        if (!slotted(node, position, entry)) {
          return "a canonical node slot is stale";
        }
        const result = record(entry.seq, `n:${node}`);
        if (result !== true) {
          return result;
        }
        stored++;
      }
    }
    for (let index = 0; index < this._points.length; index++) {
      const bucket = this._points[index] as IntervalEntry<T>[];
      for (let position = 0; position < bucket.length; position++) {
        const entry = bucket[position] as IntervalEntry<T>;
        if (!entry.active) {
          return "a point bucket holds a deleted interval";
        }
        if (!slotted(-1 - index, position, entry)) {
          return "a point bucket slot is stale";
        }
        const result = record(entry.seq, `p:${index}`);
        if (result !== true) {
          return result;
        }
        stored++;
      }
    }
    let slotCount = 0;
    for (const [entry, slots] of this._slots) {
      if (!entry.active) {
        return "the slot index holds a deleted interval";
      }
      slotCount += slots.size;
    }
    if (this._slots.size !== this._size || slotCount !== stored) {
      return "the slot index does not match the stored intervals";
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
    this._slots = new Map();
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

  private addCanonical(
    node: number,
    left: number,
    right: number,
    queryLeft: number,
    queryRight: number,
    entry: IntervalEntry<T>,
  ): void {
    if (queryLeft <= left && right <= queryRight) {
      this.place(node, entry);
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
