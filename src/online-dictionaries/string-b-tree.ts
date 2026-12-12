import {
  assertDefined,
  assertInteger,
  ConcurrentModificationError,
  ContainerBase,
  parseSerialized,
  readArray,
  readOptionalInteger,
  readValue,
  serializeRecord,
} from "../core/index.ts";
import type { Comparator, RangeOptions } from "../core/index.ts";
import type { Collator, KeyUnits } from "./collation.ts";
import { resolveCollator } from "./collation.ts";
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

function readBound(options: RangeOptions<string>, key: "lo" | "hi"): boolean {
  const value = options[key];
  if (value === undefined || value === "inclusive") {
    return true;
  }
  if (value === "exclusive") {
    return false;
  }
  throw new TypeError(`${key} must be "inclusive" or "exclusive"`);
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
 * One B-tree node, i.e. one simulated block. Entries are kept in parallel
 * arrays; `gaps[i]` is the LCP of `keys[i]` with its global in-order
 * predecessor (0 for the smallest key), and `minGap` is the minimum gap over
 * the whole subtree.
 */
interface BNode<V> {
  keys: string[];
  units: KeyUnits[];
  values: V[];
  gaps: number[];
  /** Empty for a leaf; otherwise `keys.length + 1` children. */
  children: BNode<V>[];
  /** Entries in this subtree. */
  count: number;
  /** Minimum gap over this subtree; `Infinity` for an empty node. */
  minGap: number;
}

/** A reference to one stored entry. */
interface EntryRef<V> {
  node: BNode<V>;
  index: number;
}

/** One level of a root-to-node path: the child index taken, or the key index where found. */
interface Step<V> {
  node: BNode<V>;
  index: number;
}

interface SearchResult<V> {
  found: boolean;
  /** Root-to-leaf path; the last step is the found entry or the insertion slot. */
  path: Step<V>[];
  /**
   * When absent: the query's in-order predecessor. When found: the in-order
   * predecessor of the found node's subtree (the left separator).
   */
  lo: EntryRef<V> | null;
  /** Mirror of `lo` for the successor side. */
  hi: EntryRef<V> | null;
  /** Exact LCP of the query with `lo` when absent. */
  loLcp: number;
  /** Exact LCP of the query with `hi` when absent. */
  hiLcp: number;
  /** Number of stored keys strictly smaller than the query. */
  rank: number;
}

/** Iterator frame: emit `node.keys[next]` once `node.children[next]` is done. */
interface Frame<V> {
  node: BNode<V>;
  next: number;
}

function newNode<V>(): BNode<V> {
  return {
    keys: [],
    units: [],
    values: [],
    gaps: [],
    children: [],
    count: 0,
    minGap: Infinity,
  };
}

function isLeaf<V>(node: BNode<V>): boolean {
  return node.children.length === 0;
}

/** O(B): recomputes the cached count and minimum gap from the node's own arrays and children. */
function refresh<V>(node: BNode<V>): void {
  let count = node.keys.length;
  let minimum = Infinity;
  for (const gap of node.gaps) {
    if (gap < minimum) {
      minimum = gap;
    }
  }
  for (const child of node.children) {
    count += child.count;
    if (child.minGap < minimum) {
      minimum = child.minGap;
    }
  }
  node.count = count;
  node.minGap = minimum;
}

/** Moves entries `[start, end)` of `from` into `to` at `at`, removing them from `from`. */
function spliceEntries<V>(
  from: BNode<V>,
  start: number,
  deleteCount: number,
): { keys: string[]; units: KeyUnits[]; values: V[]; gaps: number[] } {
  return {
    keys: from.keys.splice(start, deleteCount),
    units: from.units.splice(start, deleteCount),
    values: from.values.splice(start, deleteCount),
    gaps: from.gaps.splice(start, deleteCount),
  };
}

function insertEntry<V>(
  node: BNode<V>,
  index: number,
  key: string,
  units: KeyUnits,
  value: V,
  gap: number,
): void {
  node.keys.splice(index, 0, key);
  node.units.splice(index, 0, units);
  node.values.splice(index, 0, value);
  node.gaps.splice(index, 0, gap);
}

function copyEntry<V>(
  to: BNode<V>,
  toIndex: number,
  from: BNode<V>,
  fromIndex: number,
): void {
  to.keys[toIndex] = from.keys[fromIndex] as string;
  to.units[toIndex] = from.units[fromIndex] as KeyUnits;
  to.values[toIndex] = from.values[fromIndex] as V;
  to.gaps[toIndex] = from.gaps[fromIndex] as number;
}

/**
 * String B-tree: each node is one simulated block of at most `blockSize`
 * entries, so `blockSize` is also the transfer block size `B`. Every entry
 * stores the LCP with its global in-order predecessor and every node the
 * minimum of those LCPs over its subtree. A search keeps its lower and upper
 * bounds with their exact LCPs against the query; the LCP of any node key with
 * a bound is a range minimum over the node's own gaps and child minima, so the
 * in-node binary search only inspects characters past the longest prefix
 * already matched. Searches cost O(L + log n) character comparisons and one
 * page read per level.
 *
 * Page accounting is per node: `reads` counts node visits (including sibling
 * inspections during deletion repairs and iterator descents) and `writes`
 * counts distinct nodes created or modified by a mutation, including
 * ancestors whose cached counts change.
 *
 * A companion {@link LcpTree} answers `longestPrefix`, `prefixRange`, and
 * `lcp`; it does not contribute to the page counters.
 */
export class StringBTree<V = string>
  extends ContainerBase<[string, V]>
  implements StringDictionary<V>
{
  readonly compare: Comparator<string>;
  readonly collation: StringCollation;
  readonly blockSize: number;
  private readonly _collator: Collator;
  private readonly _minKeys: number;
  private readonly _lcp: LcpTree<V>;
  private _root: BNode<V> | null = null;
  private _height = -1;
  private _reads = 0;
  private _writes = 0;
  private _comparisons = 0;

  constructor(options: StringBTreeOptions = {}) {
    super();
    const blockSize = options.blockSize ?? DEFAULT_BLOCK_SIZE;
    assertInteger(blockSize, "blockSize");
    if (blockSize < 2) {
      throw new RangeError("blockSize must be at least 2");
    }
    this.blockSize = blockSize;
    this._minKeys = Math.floor(blockSize / 2);
    this._lcp = new LcpTree<V>({ collation: options.collation });
    this._collator = resolveCollator(options.collation);
    this.collation = this._lcp.collation;
    this.compare = this._lcp.compare;
  }

  /** O(1): B-tree height in edges, or -1 when empty. */
  get height(): number {
    return this._height;
  }

  /** O(1): simulated page reads since construction or the last reset. */
  get reads(): number {
    return this._reads;
  }

  /** O(1): simulated page writes since construction or the last reset. */
  get writes(): number {
    return this._writes;
  }

  /** O(1): simulated reads plus writes. */
  get blockTransfers(): number {
    return this._reads + this._writes;
  }

  /** Alias for {@link blockTransfers}. */
  get transfers(): number {
    return this.blockTransfers;
  }

  /** O(1): page-traffic snapshot. */
  get pageStats(): {
    readonly reads: number;
    readonly writes: number;
    readonly blockTransfers: number;
  } {
    return {
      reads: this._reads,
      writes: this._writes,
      blockTransfers: this._reads + this._writes,
    };
  }

  /**
   * Diagnostic counter: collation units inspected by B-tree searches plus
   * those inspected by the companion prefix index.
   */
  get characterComparisons(): number {
    return this._comparisons + this._lcp.characterComparisons;
  }

  /** O(1): zeroes the transfer counters. */
  resetCounters(): void {
    this._reads = 0;
    this._writes = 0;
  }

  /** O(1): zeroes the transfer counters. */
  resetPageCounters(): void {
    this.resetCounters();
  }

  /** O(1): zeroes the character-comparison counters. */
  resetComparisonCounter(): void {
    this._comparisons = 0;
    this._lcp.resetComparisonCounter();
  }

  /**
   * O(L + log n) character comparisons, O(log_B n) reads: root-to-leaf search.
   *
   * Within a node the binary search keeps local bounds `l` and `h`; the key
   * at `l` (or the inherited lower separator) and the key at `h` (or the
   * inherited upper separator) bracket every candidate. For a probe `mid`:
   *
   * - `lcp(keys[mid], lower)` is the minimum gap over `(lower, keys[mid]]`,
   *   i.e. over `gaps[l+1..mid]` and `children[l+1..mid]`;
   * - `lcp(keys[mid], upper)` is the minimum over `(keys[mid], upper]`, i.e.
   *   `gaps[mid+1..h]` (the upper separator's own gap when `h` is past the
   *   node) and `children[mid+1..h]`.
   *
   * Comparing that against the query's LCP with the bound that matches more
   * decides the probe without characters unless they tie, and a tie starts the
   * character comparison at the matched length. The larger matched length
   * never decreases.
   */
  private search(query: KeyUnits): SearchResult<V> {
    const path: Step<V>[] = [];
    let lo: EntryRef<V> | null = null;
    let hi: EntryRef<V> | null = null;
    let loLcp = 0;
    let hiLcp = 0;
    let hiGap = 0;
    let rank = 0;
    let node = this._root;
    while (node !== null) {
      this._reads++;
      const n = node.keys.length;
      const leaf = isLeaf(node);
      let l = -1;
      let h = n;
      let nodeLoLcp = loLcp;
      let nodeHiLcp = hiLcp;
      while (h - l > 1) {
        const mid = (l + h) >> 1;
        const hasLo = l >= 0 || lo !== null;
        const hasHi = h < n || hi !== null;
        let comparison: number;
        let matched: number;
        if (hasLo && (!hasHi || nodeLoLcp >= nodeHiLcp)) {
          let bound = Infinity;
          for (let index = l + 1; index <= mid; index++) {
            const gap = node.gaps[index] as number;
            if (gap < bound) {
              bound = gap;
            }
            if (!leaf) {
              const child = (node.children[index] as BNode<V>).minGap;
              if (child < bound) {
                bound = child;
              }
            }
          }
          if (bound > nodeLoLcp) {
            comparison = -1;
            matched = nodeLoLcp;
          } else if (bound < nodeLoLcp) {
            comparison = 1;
            matched = bound;
          } else {
            const result = this._collator.compareFrom(
              node.units[mid] as KeyUnits,
              query,
              nodeLoLcp,
            );
            this._comparisons += result.lcp + 1;
            comparison = result.comparison;
            matched = nodeLoLcp + result.lcp;
          }
        } else if (hasHi) {
          let bound = h < n ? (node.gaps[h] as number) : hiGap;
          for (let index = mid + 1; index <= h; index++) {
            if (index < h) {
              const gap = node.gaps[index] as number;
              if (gap < bound) {
                bound = gap;
              }
            }
            if (!leaf) {
              const child = (node.children[index] as BNode<V>).minGap;
              if (child < bound) {
                bound = child;
              }
            }
          }
          if (bound > nodeHiLcp) {
            comparison = 1;
            matched = nodeHiLcp;
          } else if (bound < nodeHiLcp) {
            comparison = -1;
            matched = bound;
          } else {
            const result = this._collator.compareFrom(
              node.units[mid] as KeyUnits,
              query,
              nodeHiLcp,
            );
            this._comparisons += result.lcp + 1;
            comparison = result.comparison;
            matched = nodeHiLcp + result.lcp;
          }
        } else {
          const result = this._collator.compareFrom(
            node.units[mid] as KeyUnits,
            query,
            0,
          );
          this._comparisons += result.lcp + 1;
          comparison = result.comparison;
          matched = result.lcp;
        }
        if (comparison === 0) {
          rank += mid;
          for (let index = 0; index <= mid && !leaf; index++) {
            rank += (node.children[index] as BNode<V>).count;
          }
          path.push({ node, index: mid });
          return { found: true, path, lo, hi, loLcp, hiLcp, rank };
        }
        if (comparison < 0) {
          l = mid;
          nodeLoLcp = matched;
        } else {
          h = mid;
          nodeHiLcp = matched;
        }
      }
      rank += l + 1;
      for (let index = 0; index <= l && !leaf; index++) {
        rank += (node.children[index] as BNode<V>).count;
      }
      if (l >= 0) {
        lo = { node, index: l };
      }
      if (h < n) {
        hi = { node, index: h };
        hiGap = node.gaps[h] as number;
      }
      loLcp = nodeLoLcp;
      hiLcp = nodeHiLcp;
      path.push({ node, index: h });
      node = leaf ? null : (node.children[h] as BNode<V>);
    }
    return { found: false, path, lo, hi, loLcp, hiLcp, rank };
  }

  /** O(log_B n) reads: the largest entry in a subtree. */
  private maxEntry(node: BNode<V>): EntryRef<V> {
    let current = node;
    this._reads++;
    while (!isLeaf(current)) {
      current = current.children[current.children.length - 1] as BNode<V>;
      this._reads++;
    }
    return { node: current, index: current.keys.length - 1 };
  }

  /** O(log_B n) reads: the smallest entry in a subtree. */
  private minEntry(node: BNode<V>): EntryRef<V> {
    let current = node;
    this._reads++;
    while (!isLeaf(current)) {
      current = current.children[0] as BNode<V>;
      this._reads++;
    }
    return { node: current, index: 0 };
  }

  /** In-order predecessor of a found entry. */
  private predecessorOfFound(result: SearchResult<V>): EntryRef<V> | null {
    const step = result.path[result.path.length - 1] as Step<V>;
    if (!isLeaf(step.node)) {
      return this.maxEntry(step.node.children[step.index] as BNode<V>);
    }
    return step.index > 0 ? { node: step.node, index: step.index - 1 } : result.lo;
  }

  /** In-order successor of a found entry. */
  private successorOfFound(result: SearchResult<V>): EntryRef<V> | null {
    const step = result.path[result.path.length - 1] as Step<V>;
    if (!isLeaf(step.node)) {
      return this.minEntry(step.node.children[step.index + 1] as BNode<V>);
    }
    return step.index + 1 < step.node.keys.length
      ? { node: step.node, index: step.index + 1 }
      : result.hi;
  }

  private entry(ref: EntryRef<V> | null): [string, V] | undefined {
    return ref === null
      ? undefined
      : [ref.node.keys[ref.index] as string, ref.node.values[ref.index] as V];
  }

  /** O(L + log n) comparisons, O(log_B n) reads: the value under `key`, or `undefined`. */
  get(key: string): V | undefined {
    assertKey(key);
    const result = this.search(this._collator.units(key));
    if (!result.found) {
      return undefined;
    }
    const step = result.path[result.path.length - 1] as Step<V>;
    return step.node.values[step.index];
  }

  /** O(L + log n) comparisons, O(log_B n) reads: membership test. */
  has(key: string): boolean {
    assertKey(key);
    return this.search(this._collator.units(key)).found;
  }

  /**
   * O(L + log n) comparisons, O(log_B n) transfers: replaces or inserts an
   * entry. Omitting `value` stores the key itself, matching `LcpTree`.
   */
  set(key: string, value: V): this;
  set(key: string): this;
  set(key: string, value?: V): this {
    assertKey(key);
    let stored: V;
    if (arguments.length < 2) {
      stored = key as unknown as V;
    } else {
      assertDefined(value as V, "value");
      stored = value as V;
    }
    this.insert(key, stored);
    this._lcp.set(key, stored);
    this.touch();
    return this;
  }

  private insert(key: string, value: V): void {
    const units = this._collator.units(key);
    if (this._root === null) {
      const root = newNode<V>();
      insertEntry(root, 0, key, units, value, 0);
      refresh(root);
      this._root = root;
      this._height = 0;
      this._size = 1;
      this._writes++;
      return;
    }
    const result = this.search(units);
    const last = result.path[result.path.length - 1] as Step<V>;
    if (result.found) {
      last.node.values[last.index] = value;
      this._writes++;
      return;
    }
    // The unsuccessful search ends between the in-order neighbours with exact
    // LCPs; `hi` lies on the path, so the refresh below covers its node.
    const gap = result.lo === null ? 0 : result.loLcp;
    if (result.hi !== null) {
      result.hi.node.gaps[result.hi.index] = result.hiLcp;
    }
    insertEntry(last.node, last.index, key, units, value, gap);
    this._size++;
    const dirty = new Set<BNode<V>>();
    for (let level = result.path.length - 1; level >= 0; level--) {
      const node = (result.path[level] as Step<V>).node;
      dirty.add(node);
      if (node.keys.length > this.blockSize) {
        const right = this.split(node, level, result.path);
        dirty.add(right);
        dirty.add(this._root as BNode<V>);
      }
      refresh(node);
    }
    refresh(this._root as BNode<V>);
    this._writes += dirty.size;
  }

  /**
   * O(B): splits an overflowing node, promoting its median into the parent
   * (or a new root). Gaps move with their keys because in-order order is
   * unchanged.
   */
  private split(node: BNode<V>, level: number, path: Step<V>[]): BNode<V> {
    const middle = this._minKeys;
    const right = newNode<V>();
    const moved = spliceEntries(node, middle + 1, node.keys.length - middle - 1);
    right.keys = moved.keys;
    right.units = moved.units;
    right.values = moved.values;
    right.gaps = moved.gaps;
    if (!isLeaf(node)) {
      right.children = node.children.splice(middle + 1);
    }
    const median = spliceEntries(node, middle, 1);
    refresh(node);
    refresh(right);
    if (level === 0) {
      const root = newNode<V>();
      root.keys = median.keys;
      root.units = median.units;
      root.values = median.values;
      root.gaps = median.gaps;
      root.children = [node, right];
      refresh(root);
      this._root = root;
      this._height++;
    } else {
      const parentStep = path[level - 1] as Step<V>;
      const parent = parentStep.node;
      insertEntry(
        parent,
        parentStep.index,
        median.keys[0] as string,
        median.units[0] as KeyUnits,
        median.values[0] as V,
        median.gaps[0] as number,
      );
      parent.children.splice(parentStep.index + 1, 0, right);
    }
    return right;
  }

  /** O(L + log n) comparisons, O(log_B n) transfers: removes a key and reports whether it was present. */
  delete(key: string): boolean {
    assertKey(key);
    const removed = this.remove(this._collator.units(key));
    const removedFromIndex = this._lcp.delete(key);
    if (removed !== removedFromIndex) {
      throw new Error("StringBTree indexes diverged");
    }
    if (removed) {
      this.touch();
    }
    return removed;
  }

  private remove(units: KeyUnits): boolean {
    if (this._root === null) {
      return false;
    }
    const result = this.search(units);
    if (!result.found) {
      return false;
    }
    const path = result.path;
    const step = path[path.length - 1] as Step<V>;
    const node = step.node;
    const index = step.index;
    const hasPredecessor = result.rank > 0;
    const gap = node.gaps[index] as number;
    const dirty = new Set<BNode<V>>();
    if (isLeaf(node)) {
      // lcp(predecessor, successor) = min(gap(x), gap(successor)).
      const successor =
        index + 1 < node.keys.length ? { node, index: index + 1 } : result.hi;
      if (successor !== null) {
        const old = successor.node.gaps[successor.index] as number;
        successor.node.gaps[successor.index] = hasPredecessor
          ? Math.min(gap, old)
          : 0;
        dirty.add(successor.node);
      }
      spliceEntries(node, index, 1);
    } else {
      // Replace with the in-order successor, the first key of the right subtree.
      step.index = index + 1;
      let current = node.children[index + 1] as BNode<V>;
      for (;;) {
        this._reads++;
        if (isLeaf(current)) {
          path.push({ node: current, index: 0 });
          break;
        }
        path.push({ node: current, index: 0 });
        current = current.children[0] as BNode<V>;
      }
      copyEntry(node, index, current, 0);
      node.gaps[index] = hasPredecessor
        ? Math.min(gap, current.gaps[0] as number)
        : 0;
      spliceEntries(current, 0, 1);
    }
    this._size--;
    for (let level = path.length - 1; level >= 1; level--) {
      const child = (path[level] as Step<V>).node;
      dirty.add(child);
      if (child.keys.length >= this._minKeys) {
        refresh(child);
        continue;
      }
      const parentStep = path[level - 1] as Step<V>;
      this.repair(parentStep.node, parentStep.index, dirty);
    }
    const root = this._root as BNode<V>;
    dirty.add(root);
    refresh(root);
    if (root.keys.length === 0) {
      if (isLeaf(root)) {
        this._root = null;
        this._height = -1;
      } else {
        this._root = root.children[0] as BNode<V>;
        this._height--;
      }
    }
    this._writes += dirty.size;
    return true;
  }

  /** O(B): fixes an underflowing child by borrowing from or merging with a sibling. */
  private repair(parent: BNode<V>, childIndex: number, dirty: Set<BNode<V>>): void {
    const child = parent.children[childIndex] as BNode<V>;
    const left =
      childIndex > 0 ? (parent.children[childIndex - 1] as BNode<V>) : null;
    const right =
      childIndex + 1 < parent.children.length
        ? (parent.children[childIndex + 1] as BNode<V>)
        : null;
    if (left !== null) {
      this._reads++;
    }
    if (left !== null && left.keys.length > this._minKeys) {
      // Rotate right: separator down to the child, left's last entry up.
      const separator = childIndex - 1;
      insertEntry(
        child,
        0,
        parent.keys[separator] as string,
        parent.units[separator] as KeyUnits,
        parent.values[separator] as V,
        parent.gaps[separator] as number,
      );
      const last = left.keys.length - 1;
      copyEntry(parent, separator, left, last);
      spliceEntries(left, last, 1);
      if (!isLeaf(left)) {
        child.children.unshift(left.children.pop() as BNode<V>);
      }
      refresh(left);
      refresh(child);
      dirty.add(left);
      dirty.add(child);
      return;
    }
    if (right !== null) {
      this._reads++;
    }
    if (right !== null && right.keys.length > this._minKeys) {
      // Rotate left: separator down to the child, right's first entry up.
      const separator = childIndex;
      insertEntry(
        child,
        child.keys.length,
        parent.keys[separator] as string,
        parent.units[separator] as KeyUnits,
        parent.values[separator] as V,
        parent.gaps[separator] as number,
      );
      copyEntry(parent, separator, right, 0);
      spliceEntries(right, 0, 1);
      if (!isLeaf(right)) {
        child.children.push(right.children.shift() as BNode<V>);
      }
      refresh(right);
      refresh(child);
      dirty.add(right);
      dirty.add(child);
      return;
    }
    const [target, source, separator] =
      left !== null
        ? [left, child, childIndex - 1]
        : [child, right as BNode<V>, childIndex];
    const moved = spliceEntries(parent, separator, 1);
    parent.children.splice(separator + 1, 1);
    target.keys.push(moved.keys[0] as string, ...source.keys);
    target.units.push(moved.units[0] as KeyUnits, ...source.units);
    target.values.push(moved.values[0] as V, ...source.values);
    target.gaps.push(moved.gaps[0] as number, ...source.gaps);
    target.children.push(...source.children);
    refresh(target);
    dirty.add(target);
    dirty.delete(source);
  }

  /** O(1): removes every entry. */
  override clear(): void {
    if (this._root !== null) {
      this._writes++;
    }
    this._root = null;
    this._height = -1;
    this._size = 0;
    this._lcp.clear();
    this.touch();
  }

  /** O(log_B n) reads: smallest entry, or `undefined`. */
  min(): [string, V] | undefined {
    return this._root === null ? undefined : this.entry(this.minEntry(this._root));
  }

  /** O(log_B n) reads: largest entry, or `undefined`. */
  max(): [string, V] | undefined {
    return this._root === null ? undefined : this.entry(this.maxEntry(this._root));
  }

  /** O(L + log n) comparisons, O(log_B n) reads: greatest entry strictly below `key`. */
  predecessor(key: string): [string, V] | undefined {
    assertKey(key);
    const result = this.search(this._collator.units(key));
    return this.entry(result.found ? this.predecessorOfFound(result) : result.lo);
  }

  /** O(L + log n) comparisons, O(log_B n) reads: smallest entry strictly above `key`. */
  successor(key: string): [string, V] | undefined {
    assertKey(key);
    const result = this.search(this._collator.units(key));
    return this.entry(result.found ? this.successorOfFound(result) : result.hi);
  }

  /** O(B log_B n) time, O(log_B n) reads: entry at an ascending zero-based index. */
  at(index: number): [string, V] | undefined {
    assertInteger(index, "index");
    if (index < 0 || index >= this._size) {
      return undefined;
    }
    const frames = this.framesAt(index);
    const top = frames[frames.length - 1] as Frame<V>;
    return [top.node.keys[top.next] as string, top.node.values[top.next] as V];
  }

  /** O(L + log n) comparisons, O(log_B n) reads: ascending rank of `key`, or -1. */
  indexOf(key: string): number {
    assertKey(key);
    const result = this.search(this._collator.units(key));
    return result.found ? result.rank : -1;
  }

  /**
   * O(log_B n) reads: iterator frames positioned so the next emitted entry has
   * ascending rank `rank` (`0 <= rank < size`).
   */
  private framesAt(rank: number): Frame<V>[] {
    const frames: Frame<V>[] = [];
    let node = this._root as BNode<V>;
    let remaining = rank;
    for (;;) {
      this._reads++;
      if (isLeaf(node)) {
        frames.push({ node, next: remaining });
        return frames;
      }
      let descended = false;
      for (let index = 0; index <= node.keys.length; index++) {
        const child = node.children[index] as BNode<V>;
        if (remaining < child.count) {
          frames.push({ node, next: index });
          node = child;
          descended = true;
          break;
        }
        remaining -= child.count;
        if (remaining === 0 && index < node.keys.length) {
          frames.push({ node, next: index });
          return frames;
        }
        remaining--;
      }
      if (!descended) {
        throw new Error("StringBTree counts are inconsistent");
      }
    }
  }

  /**
   * O(L + log n) comparisons and O(log_B n) reads to position, then O(1)
   * amortized per entry with one read per node entered.
   */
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
    const loInclusive = readBound(options, "lo");
    const hiInclusive = readBound(options, "hi");
    const version = this._version;
    let start = 0;
    if (lo !== undefined && this._root !== null) {
      const result = this.search(this._collator.units(lo));
      start = result.found && !loInclusive ? result.rank + 1 : result.rank;
    }
    let end = this._size;
    if (hi !== undefined && this._root !== null) {
      const result = this.search(this._collator.units(hi));
      end = result.found && hiInclusive ? result.rank + 1 : result.rank;
    }
    const count = Math.max(0, end - start);
    const frames = count === 0 ? [] : this.framesAt(start);
    return this.iterate(frames, count, version);
  }

  private *iterate(
    frames: Frame<V>[],
    count: number,
    version: number,
  ): IterableIterator<[string, V]> {
    let remaining = count;
    for (;;) {
      if (this._version !== version) {
        throw new ConcurrentModificationError();
      }
      if (remaining === 0) {
        return;
      }
      const top = frames[frames.length - 1] as Frame<V>;
      if (top.next >= top.node.keys.length) {
        frames.pop();
        continue;
      }
      const entry: [string, V] = [
        top.node.keys[top.next] as string,
        top.node.values[top.next] as V,
      ];
      top.next++;
      remaining--;
      if (!isLeaf(top.node) && remaining > 0) {
        let child = top.node.children[top.next] as BNode<V>;
        for (;;) {
          this._reads++;
          frames.push({ node: child, next: 0 });
          if (isLeaf(child)) {
            break;
          }
          child = child.children[0] as BNode<V>;
        }
      }
      yield entry;
    }
  }

  /** O(L + log n + T): entries whose keys start with `prefix`, in order (prefix index). */
  prefixRange(prefix: string): IterableIterator<[string, V]> {
    assertKey(prefix, "prefix");
    return this._lcp.prefixRange(prefix);
  }

  /** Longest stored key that is a prefix of `key` (prefix index; see the class notes). */
  longestPrefix(key: string): [string, V] | undefined {
    assertKey(key);
    return this._lcp.longestPrefix(key);
  }

  /** O(L + log n): LCP of two stored keys; throws `RangeError` if either is absent. */
  lcp(a: string, b: string): number {
    assertKey(a, "a");
    assertKey(b, "b");
    return this._lcp.lcp(a, b);
  }

  override [Symbol.iterator](): IterableIterator<[string, V]> {
    return this.range();
  }

  override toArray(): Array<[string, V]> {
    return [...this.range()];
  }

  keys(): IterableIterator<string> {
    const iterator = this.range();
    return (function* (): IterableIterator<string> {
      for (const [key] of iterator) {
        yield key;
      }
    })();
  }

  values(): IterableIterator<V> {
    const iterator = this.range();
    return (function* (): IterableIterator<V> {
      for (const [, value] of iterator) {
        yield value;
      }
    })();
  }

  entries(): IterableIterator<[string, V]> {
    return this.range();
  }

  override validate(): true | string {
    const treeCheck = this.validateTree();
    if (treeCheck !== true) {
      return `B-tree: ${treeCheck}`;
    }
    const indexCheck = this._lcp.validate();
    if (indexCheck !== true) {
      return `prefix index: ${indexCheck}`;
    }
    if (this._size !== this._lcp.size) {
      return "B-tree and prefix index sizes differ";
    }
    const saved = this._reads;
    const entries = this.toArray();
    this._reads = saved;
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

  /** Structural check: fanout limits, uniform leaf depth, order, gaps, counts, minima. */
  private validateTree(): true | string {
    if (this._root === null) {
      if (this._size !== 0) {
        return "non-empty size with empty root";
      }
      return this._height === -1 ? true : "empty tree has a height";
    }
    let previous: KeyUnits | null = null;
    let leafDepth = -1;
    const visit = (node: BNode<V>, depth: number, isRoot: boolean): true | string => {
      const n = node.keys.length;
      if (
        node.units.length !== n ||
        node.values.length !== n ||
        node.gaps.length !== n
      ) {
        return "node arrays have different lengths";
      }
      if (n > this.blockSize) {
        return `node holds ${n} entries, more than blockSize ${this.blockSize}`;
      }
      if (n < (isRoot ? 1 : this._minKeys)) {
        return `node holds ${n} entries, fewer than the minimum`;
      }
      const leaf = isLeaf(node);
      if (!leaf && node.children.length !== n + 1) {
        return "internal node child count is not entries + 1";
      }
      if (leaf) {
        if (leafDepth === -1) {
          leafDepth = depth;
        } else if (leafDepth !== depth) {
          return "leaves are not all at the same depth";
        }
      }
      for (let index = 0; index <= n; index++) {
        if (!leaf) {
          const check = visit(node.children[index] as BNode<V>, depth + 1, false);
          if (check !== true) {
            return check;
          }
        }
        if (index === n) {
          break;
        }
        const key = node.keys[index] as string;
        const units = node.units[index] as KeyUnits;
        if (this._collator.compareUnits(units, this._collator.units(key)) !== 0) {
          return `cached units for "${key}" are stale`;
        }
        const expected =
          previous === null ? 0 : this._collator.lcp(previous, units);
        if (previous !== null && this._collator.compareUnits(previous, units) >= 0) {
          return "keys are not strictly increasing";
        }
        if (node.gaps[index] !== expected) {
          return `stored LCP for "${key}" is ${node.gaps[index]}, expected ${expected}`;
        }
        previous = units;
      }
      let count = n;
      let minimum = Infinity;
      for (const gap of node.gaps) {
        minimum = Math.min(minimum, gap);
      }
      for (const child of node.children) {
        count += child.count;
        minimum = Math.min(minimum, child.minGap);
      }
      if (node.count !== count) {
        return `stored count is ${node.count}, expected ${count}`;
      }
      if (node.minGap !== minimum) {
        return `stored minimum LCP is ${node.minGap}, expected ${minimum}`;
      }
      return true;
    };
    const check = visit(this._root, 0, true);
    if (check !== true) {
      return check;
    }
    if (leafDepth !== this._height) {
      return `height is ${this._height}, expected ${leafDepth}`;
    }
    if (this._root.count !== this._size) {
      return "size does not match the entry count";
    }
    return true;
  }

  override serialize(): string {
    const entries = this.toArray();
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

  /** O(n (L + log n)): rebuilds a String B-tree from a serialized payload; malformed input throws `TypeError`. */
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
    tree.resetCounters();
    tree.resetComparisonCounter();
    return tree;
  }
}
