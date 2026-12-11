import {
  assertDefined,
  assertInteger,
  ContainerBase,
  readArray,
  readInteger,
  readNumberValue,
  readValue,
  resolveRandomSource,
  serializeRecord,
  UnsupportedError,
} from "../core/index.ts";
import type { RangeOptions } from "../core/index.ts";
import type { IntegerMap, IntegerOptions } from "./types.ts";

export const MIN_BITS = 1;
export const MAX_BITS = 32;

/** Fixed numeric order used by every integer-key structure. */
export function compareIntegerKeys(a: number, b: number): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

/** O(1): 2^bits, the exclusive upper bound on keys. */
export function universeFor(bits: number): number {
  return 2 ** bits;
}

/**
 * O(1): validates the `bits` constructor option. A non-integer bits is a
 * `TypeError`; a value outside `[1, 32]` is a `RangeError`. The optional `rng`
 * is validated too, but is not retained by the structure.
 */
export function resolveIntegerOptions(options: IntegerOptions | undefined): {
  bits: number;
  universe: number;
} {
  if (options === undefined || options === null || typeof options !== "object") {
    throw new TypeError("IntegerOptions are required");
  }
  const bits = options.bits;
  assertInteger(bits, "bits");
  if (bits < MIN_BITS || bits > MAX_BITS) {
    throw new RangeError(`bits must be in [${MIN_BITS}, ${MAX_BITS}]`);
  }
  if (options.rng !== undefined) {
    resolveRandomSource(options.rng);
  }
  return { bits, universe: universeFor(bits) };
}

/** O(1): true when `key` is an integer in the structure's universe. */
export function isValidIntegerKey(key: unknown, bits: number): key is number {
  return (
    typeof key === "number" &&
    Number.isInteger(key) &&
    key >= 0 &&
    key < universeFor(bits)
  );
}

/** O(1): throws `RangeError` unless `key` is an integer in `[0, 2^bits)`. */
export function assertIntegerKey(
  key: number,
  bits: number,
  name = "key",
): void {
  if (!isValidIntegerKey(key, bits)) {
    throw new RangeError(
      `${name} must be an integer in [0, 2^${bits})`,
    );
  }
}

/** O(1): parses a range endpoint option, rejecting unknown labels. */
function readRangeBound(
  options: RangeOptions<number>,
  key: "lo" | "hi",
): boolean {
  const value = options[key];
  if (value === undefined || value === "inclusive") {
    return true;
  }
  if (value === "exclusive") {
    return false;
  }
  throw new TypeError(`${key} must be "inclusive" or "exclusive"`);
}

/** O(1): reads and range-checks the serialized `bits` field as malformed input. */
export function readSerializedBits(record: Record<string, unknown>): number {
  const bits = readInteger(record, "bits");
  if (bits < MIN_BITS || bits > MAX_BITS) {
    throw new TypeError(`bits must be in [${MIN_BITS}, ${MAX_BITS}]`);
  }
  return bits;
}

/**
 * O(n): reads the sorted `entries` payload of a serialized integer map. Keys
 * must be in range and strictly increasing; malformed input, including an
 * `undefined` value, throws `TypeError`.
 */
export function readIntegerEntries<V>(
  record: Record<string, unknown>,
  bits: number,
): Array<[number, V]> {
  const raw = readArray(record, "entries");
  const entries: Array<[number, V]> = [];
  let previous = -1;
  for (let index = 0; index < raw.length; index++) {
    const item = raw[index];
    if (!Array.isArray(item) || item.length !== 2) {
      throw new TypeError(`entries[${index}] must be a [key, value] pair`);
    }
    const key = readNumberValue(item[0], `entries[${index}][0]`);
    if (!isValidIntegerKey(key, bits)) {
      throw new TypeError(
        `entries[${index}] key must be an integer in [0, 2^${bits})`,
      );
    }
    if (key <= previous) {
      throw new TypeError("entries must be sorted and strictly increasing");
    }
    previous = key;
    entries.push([key, readValue<V>(item[1], `entries[${index}][1]`)]);
  }
  return entries;
}

/** O(n): restores sorted entries into a freshly constructed map. */
export function restoreIntegerEntries<V>(
  map: IntegerMap<V>,
  entries: ReadonlyArray<readonly [number, V]>,
): void {
  for (const [key, value] of entries) {
    map.set(key, value);
  }
}

/**
 * Shared `IntegerMap` machinery: key validation, the values map, ordered
 * iteration, range construction, serialization, and invariant checking. Each
 * concrete structure supplies the key-only primitives `insertKey`,
 * `deleteKey`, `minKey`, `maxKey`, `predecessorKey`, `successorKey`,
 * `collectKeys`, `clearStructure`, and `validateStructure`.
 */
export abstract class IntegerMapBase<V>
  extends ContainerBase<[number, V]>
  implements IntegerMap<V> {
  /** O(1): numeric order, exposed for conformance with `OrderedMap`. */
  readonly compare = compareIntegerKeys;
  protected readonly _bits: number;
  protected readonly _universe: number;
  protected readonly _values = new Map<number, V>();

  constructor(options: IntegerOptions) {
    super();
    const resolved = resolveIntegerOptions(options);
    this._bits = resolved.bits;
    this._universe = resolved.universe;
  }

  /** O(1): the word size fixed at construction. */
  get bits(): number {
    return this._bits;
  }

  /** O(1): exclusive upper bound `2^bits`. */
  get universe(): number {
    return this._universe;
  }

  protected abstract insertKey(key: number): void;
  protected abstract deleteKey(key: number): boolean;
  protected abstract minKey(): number | undefined;
  protected abstract maxKey(): number | undefined;
  protected abstract predecessorKey(key: number): number | undefined;
  protected abstract successorKey(key: number): number | undefined;
  /** At most `limit` keys in ascending order. */
  protected abstract collectKeys(limit: number): number[];
  protected abstract clearStructure(): void;
  protected abstract validateStructure(): true | string;
  protected abstract get serializationType(): string;

  /** Validates the key and replaces or adds an entry; adding costs the structure's insert. */
  set(key: number, value: V): this {
    assertIntegerKey(key, this._bits);
    assertDefined(value, "value");
    if (key === 0) {
      key = 0; // normalize -0 so stored keys are never negative zero
    }
    if (this._values.has(key)) {
      this._values.set(key, value);
      this.touch();
      return this;
    }
    this.insertKey(key);
    this._values.set(key, value);
    this._size++;
    this.touch();
    return this;
  }

  /** O(1): validates the key; returns the value or `undefined`. */
  get(key: number): V | undefined {
    assertIntegerKey(key, this._bits);
    return this._values.get(key);
  }

  /** O(1): validates the key. */
  has(key: number): boolean {
    assertIntegerKey(key, this._bits);
    return this._values.has(key);
  }

  /** Validates the key; costs the structure's delete when the key is present. */
  delete(key: number): boolean {
    assertIntegerKey(key, this._bits);
    if (!this._values.has(key)) {
      return false;
    }
    if (!this.deleteKey(key)) {
      return false;
    }
    this._values.delete(key);
    this._size--;
    this.touch();
    return true;
  }

  /** O(1): the smallest entry. */
  min(): [number, V] | undefined {
    const key = this.minKey();
    return key === undefined
      ? undefined
      : [key, this._values.get(key) as V];
  }

  /** O(1): the largest entry. */
  max(): [number, V] | undefined {
    const key = this.maxKey();
    return key === undefined
      ? undefined
      : [key, this._values.get(key) as V];
  }

  /** The structure's predecessor bound: the largest entry strictly below `key`. */
  predecessor(key: number): [number, V] | undefined {
    assertIntegerKey(key, this._bits);
    const found = this.predecessorKey(key);
    return found === undefined
      ? undefined
      : [found, this._values.get(found) as V];
  }

  /** The structure's successor bound: the smallest entry strictly above `key`. */
  successor(key: number): [number, V] | undefined {
    assertIntegerKey(key, this._bits);
    const found = this.successorKey(key);
    return found === undefined
      ? undefined
      : [found, this._values.get(found) as V];
  }

  /** Always throws `UnsupportedError` in this part. */
  at(index: number): [number, V] | undefined {
    void index;
    throw new UnsupportedError("integer-key maps do not support order statistics");
  }

  /** Always throws `UnsupportedError` in this part. */
  indexOf(key: number): number {
    void key;
    throw new UnsupportedError("integer-key maps do not support order statistics");
  }

  /**
   * O(k) successor steps plus one search: entries with keys inside the
   * requested range, ascending (`O(k log log U)` for vEB and the tries). The
   * result is a snapshot iterator over the `k` matching entries.
   */
  range(
    lo?: number,
    hi?: number,
    options: RangeOptions<number> = {},
  ): IterableIterator<[number, V]> {
    if (lo !== undefined) {
      assertIntegerKey(lo, this._bits, "lo");
    }
    if (hi !== undefined) {
      assertIntegerKey(hi, this._bits, "hi");
    }
    const loInclusive = readRangeBound(options, "lo");
    const hiInclusive = readRangeBound(options, "hi");
    const keys = this.rangeKeys(lo, loInclusive, hi, hiInclusive);
    const entries: Array<[number, V]> = new Array(keys.length);
    for (let index = 0; index < keys.length; index++) {
      const key = keys[index] as number;
      entries[index] = [key, this._values.get(key) as V];
    }
    return this.snapshotIterator(entries);
  }

  /**
   * Keys in the range, ascending: one search for the first key, then one
   * `successorKey` step per reported key. Structures with a cheaper
   * contiguous layout override this.
   */
  protected rangeKeys(
    lo: number | undefined,
    loInclusive: boolean,
    hi: number | undefined,
    hiInclusive: boolean,
  ): number[] {
    const keys: number[] = [];
    let key: number | undefined;
    if (lo === undefined) {
      key = this.minKey();
    } else if (loInclusive && this._values.has(lo)) {
      key = lo;
    } else {
      key = this.successorKey(lo);
    }
    while (
      key !== undefined &&
      (hi === undefined || (hiInclusive ? key <= hi : key < hi))
    ) {
      keys.push(key);
      key = this.successorKey(key);
    }
    return keys;
  }

  /** O(n): keys in ascending order. */
  keys(): IterableIterator<number> {
    return this.snapshotIterator(this.toArray().map(([key]) => key));
  }

  /** O(n): values in ascending key order. */
  values(): IterableIterator<V> {
    return this.snapshotIterator(this.toArray().map(([, value]) => value));
  }

  /** O(n): entries in ascending key order. */
  entries(): IterableIterator<[number, V]> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(n): sorted snapshot of every entry. */
  override toArray(): Array<[number, V]> {
    const keys = this.collectKeys(this._size);
    const entries: Array<[number, V]> = new Array(keys.length);
    for (let index = 0; index < keys.length; index++) {
      const key = keys[index] as number;
      entries[index] = [key, this._values.get(key) as V];
    }
    return entries;
  }

  /** O(n): snapshot iterator; later mutations throw on the next step. */
  override [Symbol.iterator](): IterableIterator<[number, V]> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(n): removes every entry. */
  override clear(): void {
    if (this._size === 0) {
      this.clearStructure();
      return;
    }
    this.clearStructure();
    this._values.clear();
    this._size = 0;
    this.touch();
  }

  /**
   * O(n): checks size and value-map agreement, key ordering, endpoint caches,
   * and the structure-specific invariants.
   */
  override validate(): true | string {
    if (!Number.isInteger(this._size) || this._size < 0) {
      return "size is not a non-negative integer";
    }
    const structure = this.validateStructure();
    if (structure !== true) {
      return structure;
    }
    if (this._values.size !== this._size) {
      return "value map size does not match the structure size";
    }
    const keys = this.collectKeys(this._size + 1);
    if (keys.length !== this._size) {
      return "structure does not contain the recorded number of keys";
    }
    for (let index = 0; index < keys.length; index++) {
      const key = keys[index] as number;
      if (!isValidIntegerKey(key, this._bits)) {
        return `key ${String(key)} is outside the universe`;
      }
      if (index > 0 && key <= (keys[index - 1] as number)) {
        return "keys are not strictly increasing";
      }
      if (!this._values.has(key)) {
        return `key ${key} has no value`;
      }
    }
    const min = this.minKey();
    const max = this.maxKey();
    if (this._size === 0) {
      if (min !== undefined || max !== undefined) {
        return "empty structure reports an endpoint";
      }
      return true;
    }
    if (min !== keys[0]) {
      return "cached minimum does not match the first key";
    }
    if (max !== keys[keys.length - 1]) {
      return "cached maximum does not match the last key";
    }
    return true;
  }

  /** O(n): stable JSON payload with the sorted entries. */
  override serialize(): string {
    return serializeRecord(this.serializationType, {
      bits: this._bits,
      entries: this.toArray(),
    });
  }
}

