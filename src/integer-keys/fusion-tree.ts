import { assertDefined, parseSerialized, UnsupportedError } from "../core/index.ts";
import {
  assertIntegerKey,
  IntegerMapBase,
  isValidIntegerKey,
  readIntegerEntries,
  readSerializedBits,
} from "./common.ts";
import type { IntegerOptions } from "./types.ts";

function lowerBound(keys: readonly number[], value: number): number {
  let low = 0;
  let high = keys.length;
  while (low < high) {
    const middle = (low + high) >>> 1;
    if ((keys[middle] as number) < value) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  return low;
}

function upperBound(keys: readonly number[], value: number): number {
  let low = 0;
  let high = keys.length;
  while (low < high) {
    const middle = (low + high) >>> 1;
    if ((keys[middle] as number) <= value) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  return low;
}

/**
 * Static fusion-tree reference over `[0, 2^bits)`. A real fusion tree packs
 * `w^(1/5)` keys into a node and compares a whole node in a constant number of
 * word operations; JavaScript has no portable parallel word comparison, so this
 * teaching implementation stores the sorted keys in a compact packed directory
 * and answers queries with binary search. It is immutable: `set` and `delete`
 * throw `UnsupportedError`. Build it from sorted or unsorted entries with
 * `fromEntries`, `fromSortedEntries`, `build`, or `fromKeys`.
 */
export class FusionTree<V = number>
  extends IntegerMapBase<V> {
  private _keys: number[] = [];

  private constructor(options: IntegerOptions) {
    super(options);
  }

  /** O(n log n): builds from arbitrary entries; a duplicate key keeps its last value. */
  static fromEntries<V>(
    entries: Iterable<readonly [number, V]>,
    options: IntegerOptions,
  ): FusionTree<V> {
    const tree = new FusionTree<V>(options);
    const values = new Map<number, V>();
    for (const entry of entries) {
      if (!Array.isArray(entry) || entry.length !== 2) {
        throw new TypeError("each entry must be a [key, value] pair");
      }
      const key = entry[0];
      const value = entry[1];
      assertIntegerKey(key, tree.bits);
      assertDefined(value, "value");
      values.set(key === 0 ? 0 : key, value);
    }
    const sorted = [...values.keys()].sort((a, b) => a - b);
    tree._keys = sorted;
    for (const key of sorted) {
      tree._values.set(key, values.get(key) as V);
    }
    tree._size = sorted.length;
    return tree;
  }

  /** O(n): builds from entries already sorted by strictly increasing key. */
  static fromSortedEntries<V>(
    entries: Iterable<readonly [number, V]>,
    options: IntegerOptions,
  ): FusionTree<V> {
    const tree = new FusionTree<V>(options);
    let previous = -1;
    for (const entry of entries) {
      if (!Array.isArray(entry) || entry.length !== 2) {
        throw new TypeError("each entry must be a [key, value] pair");
      }
      const key = entry[0];
      const value = entry[1];
      assertIntegerKey(key, tree.bits);
      assertDefined(value, "value");
      if (key <= previous) {
        throw new RangeError("entries must be sorted and strictly increasing");
      }
      previous = key;
      const normalized = key === 0 ? 0 : key;
      tree._keys.push(normalized);
      tree._values.set(normalized, value);
    }
    tree._size = tree._keys.length;
    return tree;
  }

  /** Alias for {@link fromEntries}. */
  static build<V>(
    entries: Iterable<readonly [number, V]>,
    options: IntegerOptions,
  ): FusionTree<V> {
    return FusionTree.fromEntries(entries, options);
  }

  /** O(n log n): builds a map whose values equal their integer keys. */
  static fromKeys(keys: Iterable<number>, options: IntegerOptions): FusionTree<number> {
    return FusionTree.fromEntries(
      [...keys].map((key): [number, number] => [key, key]),
      options,
    );
  }

  /** O(n): restores a serialized tree from its sorted entries. */
  static deserialize<V>(json: unknown): FusionTree<V> {
    const record = parseSerialized(json, "FusionTree");
    const bits = readSerializedBits(record);
    const entries = readIntegerEntries<V>(record, bits);
    return FusionTree.fromSortedEntries(entries, { bits });
  }

  protected override get serializationType(): string {
    return "FusionTree";
  }

  /** Fusion trees are static; every mutation throws `UnsupportedError`. */
  override set(key: number, value: V): this {
    void key;
    void value;
    throw new UnsupportedError("FusionTree is static and does not support set");
  }

  /** Fusion trees are static; every mutation throws `UnsupportedError`. */
  override delete(key: number): boolean {
    void key;
    throw new UnsupportedError("FusionTree is static and does not support delete");
  }

  protected override insertKey(key: number): void {
    void key;
    throw new UnsupportedError("FusionTree is static and does not support insertion");
  }

  protected override deleteKey(key: number): boolean {
    void key;
    throw new UnsupportedError("FusionTree is static and does not support deletion");
  }

  protected override minKey(): number | undefined {
    return this._keys.length === 0 ? undefined : this._keys[0];
  }

  protected override maxKey(): number | undefined {
    return this._keys.length === 0
      ? undefined
      : this._keys[this._keys.length - 1];
  }

  protected override predecessorKey(key: number): number | undefined {
    const position = lowerBound(this._keys, key);
    return position === 0 ? undefined : this._keys[position - 1];
  }

  protected override successorKey(key: number): number | undefined {
    const position = upperBound(this._keys, key);
    return position === this._keys.length ? undefined : this._keys[position];
  }

  /** O(log n + k): one binary search, then a contiguous slice of the directory. */
  protected override rangeKeys(
    lo: number | undefined,
    loInclusive: boolean,
    hi: number | undefined,
    hiInclusive: boolean,
  ): number[] {
    const start = lo === undefined
      ? 0
      : loInclusive
        ? lowerBound(this._keys, lo)
        : upperBound(this._keys, lo);
    const end = hi === undefined
      ? this._keys.length
      : hiInclusive
        ? upperBound(this._keys, hi)
        : lowerBound(this._keys, hi);
    return start < end ? this._keys.slice(start, end) : [];
  }

  protected override collectKeys(limit: number): number[] {
    return this._keys.slice(0, limit);
  }

  protected override clearStructure(): void {
    this._keys = [];
  }

  protected override validateStructure(): true | string {
    if (this._keys.length !== this._values.size) {
      return "fusion tree key count does not match the value map";
    }
    for (let index = 0; index < this._keys.length; index++) {
      const key = this._keys[index] as number;
      if (!isValidIntegerKey(key, this._bits)) {
        return "fusion tree contains an out-of-range key";
      }
      if (index > 0 && key <= (this._keys[index - 1] as number)) {
        return "fusion tree keys are not strictly increasing";
      }
    }
    return true;
  }
}
