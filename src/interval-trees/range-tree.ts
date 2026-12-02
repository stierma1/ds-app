import {
  assertDefined,
  ContainerBase,
  parseSerialized,
  readArray,
  readValue,
  serializeRecord,
} from "../core/index.ts";
import type { RangeTree as RangeTreeContract, RangeTreePoint } from "./types.ts";
import { validateFinite } from "./validation.ts";

interface RangeEntry<T> {
  key: number;
  value: T;
  seq: number;
  active: boolean;
}

/** O(1) per call: ascending key, then insertion order. */
function byKey<T>(a: RangeEntry<T>, b: RangeEntry<T>): number {
  return a.key - b.key || a.seq - b.seq;
}

/**
 * One-dimensional range tree. Keys are kept in a sorted array with their insertion sequence, so a
 * closed `range(lo, hi)` query is a binary search followed by a linear report. Insertions and
 * deletions update the sorted view immediately, so queries never rebuild it.
 */
export class RangeTree<T>
  extends ContainerBase<T>
  implements RangeTreeContract<T>
{
  private entries: RangeEntry<T>[] = [];
  private sorted: RangeEntry<T>[] = [];
  private nextSeq = 0;

  /** O(n log n): optionally builds from `[key, value]` pairs. */
  constructor(points?: Iterable<RangeTreePoint<T>>) {
    super();
    if (points !== undefined) {
      this.build(points);
    }
  }

  /** O(n log n): replaces the contents from `[key, value]` pairs and sorts the view. */
  build(points: Iterable<RangeTreePoint<T>>): void {
    const entries: RangeEntry<T>[] = [];
    let seq = 0;
    for (const point of points) {
      if (!Array.isArray(point) || point.length !== 2) {
        throw new TypeError("build entries must be [key, value] pairs");
      }
      const key = validateFinite(point[0], "key");
      assertDefined(point[1], "value");
      entries.push({ key, value: point[1], seq: seq++, active: true });
    }
    this.entries = entries;
    this._size = entries.length;
    this.nextSeq = seq;
    this.sorted = entries.slice().sort(byKey);
    this.touch();
  }

  /** O(n): inserts into the sorted view in place; queries never rebuild. */
  insert(key: number, value: T): void {
    const resolved = validateFinite(key, "key");
    assertDefined(value, "value");
    const entry: RangeEntry<T> = {
      key: resolved,
      value,
      seq: this.nextSeq++,
      active: true,
    };
    this.entries.push(entry);
    this.sorted.splice(this.lowerBoundEntry(entry), 0, entry);
    this._size++;
    this.touch();
  }

  /**
   * O(log n + m + n): finds the first active entry with `key` (and, when supplied, `value`) in the
   * sorted view, where `m` is the number of entries sharing `key`, then splices it out. Tombstones in
   * the insertion-order list are compacted once they outnumber the live entries, so storage stays
   * proportional to `size`.
   */
  delete(key: number, value?: T): boolean {
    const resolved = validateFinite(key, "key");
    for (
      let index = this.lowerBound(resolved);
      index < this.sorted.length;
      index++
    ) {
      const entry = this.sorted[index] as RangeEntry<T>;
      if (entry.key !== resolved) {
        break;
      }
      if (value !== undefined && entry.value !== value) {
        continue;
      }
      entry.active = false;
      this._size--;
      this.sorted.splice(index, 1);
      this.compactEntries();
      this.touch();
      return true;
    }
    return false;
  }

  /** Amortized O(1): drops tombstones once they outnumber the live entries. */
  private compactEntries(): void {
    const inactive = this.entries.length - this._size;
    if (inactive < 32 || inactive < this._size) {
      return;
    }
    this.entries = this.entries.filter((entry) => entry.active);
  }

  /** O(1): discards every key. */
  override clear(): void {
    this.entries = [];
    this.sorted = [];
    this._size = 0;
    this.nextSeq = 0;
    this.touch();
  }

  /** O(log n + k): active values inside the closed range `[lo, hi]`. */
  range(lo: number, hi: number): T[] {
    const min = validateFinite(lo, "lo");
    const max = validateFinite(hi, "hi");
    if (min > max) {
      throw new RangeError("lo must not exceed hi");
    }
    const start = this.lowerBound(min);
    const values: T[] = [];
    for (let index = start; index < this.sorted.length; index++) {
      const entry = this.sorted[index] as RangeEntry<T>;
      if (entry.key > max) {
        break;
      }
      values.push(entry.value);
    }
    return values;
  }

  /** O(n): active values in ascending key order, ties in insertion order. */
  override toArray(): T[] {
    return this.sorted.map((entry) => entry.value);
  }

  /** O(n) to snapshot, O(1) per step; mutating the tree invalidates the iterator. */
  override [Symbol.iterator](): IterableIterator<T> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(n): validates keys, values, the size counter, and the sorted order. */
  override validate(): true | string {
    let active = 0;
    for (const entry of this.entries) {
      if (entry.value === undefined) {
        return "an entry has an undefined value";
      }
      try {
        validateFinite(entry.key, "stored key");
      } catch (error) {
        return error instanceof Error ? error.message : "invalid stored key";
      }
      if (entry.active) {
        active++;
      }
    }
    if (active !== this._size) {
      return `size is ${this._size} but ${active} entries are active`;
    }
    const expected = this.entries.filter((entry) => entry.active).sort(byKey);
    if (expected.length !== this.sorted.length) {
      return "sorted view does not match the active entries";
    }
    for (let index = 0; index < expected.length; index++) {
      const left = expected[index] as RangeEntry<T>;
      const right = this.sorted[index] as RangeEntry<T>;
      if (
        left.key !== right.key ||
        left.seq !== right.seq ||
        left.value !== right.value
      ) {
        return "sorted view is stale or misordered";
      }
    }
    return true;
  }

  /** O(n): serializes active entries in insertion order. */
  serialize(): string {
    const entries: Array<[number, T]> = [];
    for (const entry of this.entries) {
      if (entry.active) {
        entries.push([entry.key, entry.value]);
      }
    }
    return serializeRecord("RangeTree", { entries });
  }

  /** O(n log n): validates a serialized range tree and rebuilds it. */
  static deserialize<T>(json: unknown): RangeTree<T> {
    const record = parseSerialized(json, "RangeTree");
    const raw = readArray(record, "entries");
    const points: RangeTreePoint<T>[] = [];
    for (let index = 0; index < raw.length; index++) {
      const pair = raw[index];
      if (!Array.isArray(pair) || pair.length !== 2) {
        throw new TypeError(`entries[${index}] must be a [key, value] pair`);
      }
      points.push([
        validateFinite(pair[0] as number, `entries[${index}][0]`),
        readValue<T>(pair[1], `entries[${index}][1]`),
      ]);
    }
    const tree = new RangeTree<T>();
    tree.build(points);
    return tree;
  }

  private lowerBoundEntry(target: RangeEntry<T>): number {
    let lo = 0;
    let hi = this.sorted.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (byKey(this.sorted[mid] as RangeEntry<T>, target) < 0) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return lo;
  }

  private lowerBound(key: number): number {
    let lo = 0;
    let hi = this.sorted.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if ((this.sorted[mid] as RangeEntry<T>).key < key) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return lo;
  }
}
