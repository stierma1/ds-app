import { BTree } from "../b-trees/index.ts";
import {
  assertDefined,
  assertInteger,
  ContainerBase,
  parseSerialized,
  readArray,
  readOptionalInteger,
  readValue,
  serializeRecord,
} from "../core/index.ts";
import type { Comparator, RangeOptions } from "../core/index.ts";
import { LcpTree } from "./lcp-tree.ts";
import type {
  StringBTreeOptions,
  StringCollation,
  StringDictionary,
} from "./types.ts";

function assertKey(key: unknown, name = "key"): asserts key is string {
  if (typeof key !== "string") {
    throw new TypeError(`${name} must be a string`);
  }
}

function readCollation(record: Record<string, unknown>): StringCollation {
  const value = record.collation;
  if (value === undefined) {
    return "codeunit";
  }
  if (value === "codeunit" || value === "codepoint") {
    return value;
  }
  throw new TypeError('collation must be "codeunit" or "codepoint"');
}

const DEFAULT_BLOCK_SIZE = 32;

/**
 * String B-tree over the Part 14 B-tree: each node is one simulated block, so
 * `blockSize` is both the maximum number of entries per node and the transfer
 * block size `B`. A companion {@link LcpTree} supplies `longestPrefix`,
 * `prefixRange`, and LCP queries; the primary B-tree supplies the ordered-map
 * surface and the transfer counts.
 *
 * Logical reads and writes are the B-tree's page visits and updates, matching
 * the Part 34 transfer vocabulary (`reads`, `writes`, `blockTransfers`).
 */
export class StringBTree<V = string>
  extends ContainerBase<[string, V]>
  implements StringDictionary<V>
{
  readonly compare: Comparator<string>;
  readonly collation: StringCollation;
  readonly blockSize: number;
  private readonly _tree: BTree<string, V>;
  private readonly _lcp: LcpTree<V>;

  constructor(options: StringBTreeOptions = {}) {
    super();
    const blockSize = options.blockSize ?? DEFAULT_BLOCK_SIZE;
    assertInteger(blockSize, "blockSize");
    if (blockSize < 2) {
      throw new RangeError("blockSize must be at least 2");
    }
    this.blockSize = blockSize;
    this._lcp = new LcpTree<V>({ collation: options.collation });
    this.collation = this._lcp.collation;
    this.compare = this._lcp.compare;
    this._tree = new BTree<string, V>({
      order: blockSize + 1,
      compare: this.compare,
    });
  }

  /** O(1): number of stored entries. */
  override get size(): number {
    return this._tree.size;
  }

  /** O(1): true when empty. */
  override isEmpty(): boolean {
    return this._tree.isEmpty();
  }

  /** O(1): B-tree height in edges, or -1 when empty. */
  get height(): number {
    return this._tree.height;
  }

  /** O(1): simulated page reads since construction or the last reset. */
  get reads(): number {
    return this._tree.reads;
  }

  /** O(1): simulated page writes since construction or the last reset. */
  get writes(): number {
    return this._tree.writes;
  }

  /** O(1): simulated reads plus writes. */
  get blockTransfers(): number {
    return this._tree.blockTransfers;
  }

  /** Alias for {@link blockTransfers}. */
  get transfers(): number {
    return this._tree.blockTransfers;
  }

  /** O(1): page-traffic snapshot from the underlying B-tree. */
  get pageStats(): {
    readonly reads: number;
    readonly writes: number;
    readonly blockTransfers: number;
  } {
    return this._tree.pageStats;
  }

  /** Diagnostic counter: collation units inspected by the prefix index. */
  get characterComparisons(): number {
    return this._lcp.characterComparisons;
  }

  /** O(1): zeroes the B-tree transfer counters. */
  resetCounters(): void {
    this._tree.resetPageCounters();
  }

  /** O(1): zeroes the B-tree transfer counters. */
  resetPageCounters(): void {
    this._tree.resetPageCounters();
  }

  /** O(1): zeroes the prefix-index character-comparison counter. */
  resetComparisonCounter(): void {
    this._lcp.resetComparisonCounter();
  }

  /** O(L + log_B n): the value under `key`, or `undefined`. */
  get(key: string): V | undefined {
    assertKey(key);
    return this._tree.get(key);
  }

  /** O(L + log_B n): membership test. */
  has(key: string): boolean {
    assertKey(key);
    return this._tree.has(key);
  }

  /**
   * O(L + log_B n): replaces or inserts an entry. Omitting `value` stores the
   * key itself, matching `LcpTree`.
   */
  set(key: string, value: V): this;
  set(key: string): this;
  set(key: string, value?: V): this {
    assertKey(key);
    if (arguments.length < 2) {
      this._tree.set(key, key as unknown as V);
      this._lcp.set(key);
    } else {
      assertDefined(value as V, "value");
      this._tree.set(key, value as V);
      this._lcp.set(key, value as V);
    }
    this.touch();
    return this;
  }

  /** O(L + log_B n): removes a key and reports whether it was present. */
  delete(key: string): boolean {
    assertKey(key);
    const removed = this._tree.delete(key);
    const removedFromIndex = this._lcp.delete(key);
    if (removed !== removedFromIndex) {
      throw new Error("StringBTree indexes diverged");
    }
    if (removed) {
      this.touch();
    }
    return removed;
  }

  /** O(1): removes every entry. */
  override clear(): void {
    this._tree.clear();
    this._lcp.clear();
    this.touch();
  }

  /** O(log_B n): smallest entry, or `undefined`. */
  min(): [string, V] | undefined {
    return this._tree.min();
  }

  /** O(log_B n): largest entry, or `undefined`. */
  max(): [string, V] | undefined {
    return this._tree.max();
  }

  /** O(L + log_B n): greatest entry strictly below `key`. */
  predecessor(key: string): [string, V] | undefined {
    assertKey(key);
    return this._tree.predecessor(key);
  }

  /** O(L + log_B n): smallest entry strictly above `key`. */
  successor(key: string): [string, V] | undefined {
    assertKey(key);
    return this._tree.successor(key);
  }

  /** O(log n): entry at an ascending zero-based index, or `undefined`. */
  at(index: number): [string, V] | undefined {
    return this._tree.at(index);
  }

  /** O(L + log_B n): ascending rank of `key`, or -1 when absent. */
  indexOf(key: string): number {
    assertKey(key);
    return this._tree.indexOf(key);
  }

  range(
    lo?: string,
    hi?: string,
    options: RangeOptions<string> = {},
  ): IterableIterator<[string, V]> {
    if (lo !== undefined) {
      assertKey(lo, "lo");
    }
    if (hi !== undefined) {
      assertKey(hi, "hi");
    }
    return this._tree.range(lo, hi, options);
  }

  /** O(L + log_B n): entries whose keys start with `prefix`, in order. */
  prefixRange(prefix: string): IterableIterator<[string, V]> {
    assertKey(prefix, "prefix");
    return this._lcp.prefixRange(prefix);
  }

  /** O(L + log_B n): longest stored key that is a prefix of `key`. */
  longestPrefix(key: string): [string, V] | undefined {
    assertKey(key);
    return this._lcp.longestPrefix(key);
  }

  /** O(log n): LCP of two stored keys; throws `RangeError` if either is absent. */
  lcp(a: string, b: string): number {
    assertKey(a, "a");
    assertKey(b, "b");
    return this._lcp.lcp(a, b);
  }

  override [Symbol.iterator](): IterableIterator<[string, V]> {
    return this._tree[Symbol.iterator]();
  }

  override toArray(): Array<[string, V]> {
    return this._tree.toArray();
  }

  keys(): IterableIterator<string> {
    return this._tree.keys();
  }

  values(): IterableIterator<V> {
    return this._tree.values();
  }

  entries(): IterableIterator<[string, V]> {
    return this._tree.entries();
  }

  override validate(): true | string {
    const treeCheck = this._tree.validate();
    if (treeCheck !== true) {
      return `B-tree: ${treeCheck}`;
    }
    const indexCheck = this._lcp.validate();
    if (indexCheck !== true) {
      return `prefix index: ${indexCheck}`;
    }
    if (this._tree.size !== this._lcp.size) {
      return "B-tree and prefix index sizes differ";
    }
    const entries = this._tree.toArray();
    const indexed = this._lcp.toArray();
    for (let position = 0; position < entries.length; position++) {
      const entry = entries[position] as [string, V];
      const other = indexed[position] as [string, V];
      if (this.compare(entry[0], other[0]) !== 0) {
        return `B-tree and prefix index keys differ at position ${position}`;
      }
      if (!Object.is(entry[1], other[1])) {
        return `B-tree and prefix index values differ for "${entry[0]}"`;
      }
    }
    return true;
  }

  override serialize(): string {
    const entries = this._tree.toArray();
    for (const entry of entries) {
      if (entry[1] === undefined) {
        throw new TypeError("Cannot serialize an undefined value");
      }
    }
    return serializeRecord("StringBTree", {
      collation: this.collation,
      blockSize: this.blockSize,
      entries,
    });
  }

  /** O(n): rebuilds a String B-tree from a serialized payload. */
  static deserialize<V = string>(
    json: unknown,
    options: StringBTreeOptions = {},
  ): StringBTree<V> {
    const record = parseSerialized(json, "StringBTree");
    const payloadCollation = readCollation(record);
    const collation = options.collation ?? payloadCollation;
    const payloadBlockSize =
      readOptionalInteger(record, "blockSize") ?? DEFAULT_BLOCK_SIZE;
    if (payloadBlockSize < 2) {
      throw new TypeError("blockSize must be at least 2");
    }
    const blockSize = options.blockSize ?? payloadBlockSize;
    const tree = new StringBTree<V>({ collation, blockSize });
    const raw = readArray(record, "entries");
    let previous: string | undefined;
    for (let index = 0; index < raw.length; index++) {
      const item = raw[index];
      if (!Array.isArray(item) || item.length !== 2) {
        throw new TypeError(`entries[${index}] must be a [key, value] pair`);
      }
      if (typeof item[0] !== "string") {
        throw new TypeError(`entries[${index}][0] must be a string`);
      }
      const key = item[0];
      if (previous !== undefined && tree.compare(previous, key) >= 0) {
        throw new TypeError("entries must be sorted and strictly increasing");
      }
      previous = key;
      const value = readValue<V>(item[1], `entries[${index}][1]`);
      tree.set(key, value);
    }
    const check = tree.validate();
    if (check !== true) {
      throw new TypeError(`Invalid StringBTree payload: ${check}`);
    }
    return tree;
  }
}
