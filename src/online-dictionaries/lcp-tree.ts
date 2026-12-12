import {
  assertDefined,
  assertInteger,
  ConcurrentModificationError,
  ContainerBase,
  parseSerialized,
  readArray,
  readValue,
  serializeRecord,
} from "../core/index.ts";
import type { Comparator, RangeOptions } from "../core/index.ts";
import type { Collator, ComparisonFrom, KeyUnits } from "./collation.ts";
import { resolveCollator } from "./collation.ts";
import type { StringCollation, StringDictionary, StringDictionaryOptions } from "./types.ts";

const FIRST_KEY_GAP = 0;

class LcpNode<V> {
  key: string;
  units: KeyUnits;
  value: V;
  left: LcpNode<V> | null = null;
  right: LcpNode<V> | null = null;
  parent: LcpNode<V> | null = null;
  height = 0;
  size = 1;
  /** LCP with the global in-order predecessor, in collation units. */
  gap = FIRST_KEY_GAP;
  /** Minimum `gap` over this subtree. */
  minGap = FIRST_KEY_GAP;

  constructor(key: string, units: KeyUnits, value: V, gap: number) {
    this.key = key;
    this.units = units;
    this.value = value;
    this.gap = gap;
    this.minGap = gap;
  }
}

interface LocateResult<V> {
  found: LcpNode<V> | null;
  /** Greatest stored key strictly smaller than the query. */
  lo: LcpNode<V> | null;
  /** Smallest stored key strictly greater than the query. */
  hi: LcpNode<V> | null;
  /** Every visited node, ending at the found node or the insertion parent. */
  path: LcpNode<V>[];
  parent: LcpNode<V> | null;
  /** -1 to insert left of `parent`, +1 to insert right, 0 when empty or found. */
  side: number;
  /** Exact LCP of the query with `lo` (meaningful when the key is absent). */
  loLcp: number;
  /** Exact LCP of the query with `hi` (meaningful when the key is absent). */
  hiLcp: number;
}

function heightOf<V>(node: LcpNode<V> | null): number {
  return node === null ? -1 : node.height;
}

function sizeOf<V>(node: LcpNode<V> | null): number {
  return node === null ? 0 : node.size;
}

function updateNode<V>(node: LcpNode<V>): void {
  node.height = 1 + Math.max(heightOf(node.left), heightOf(node.right));
  node.size = 1 + sizeOf(node.left) + sizeOf(node.right);
  let minimum = node.gap;
  if (node.left !== null && node.left.minGap < minimum) {
    minimum = node.left.minGap;
  }
  if (node.right !== null && node.right.minGap < minimum) {
    minimum = node.right.minGap;
  }
  node.minGap = minimum;
}

function rotateLeft<V>(x: LcpNode<V>): LcpNode<V> {
  const y = x.right as LcpNode<V>;
  x.right = y.left;
  if (y.left !== null) {
    y.left.parent = x;
  }
  y.parent = x.parent;
  y.left = x;
  x.parent = y;
  updateNode(x);
  updateNode(y);
  return y;
}

function rotateRight<V>(x: LcpNode<V>): LcpNode<V> {
  const y = x.left as LcpNode<V>;
  x.left = y.right;
  if (y.right !== null) {
    y.right.parent = x;
  }
  y.parent = x.parent;
  y.right = x;
  x.parent = y;
  updateNode(x);
  updateNode(y);
  return y;
}

function minNode<V>(node: LcpNode<V> | null): LcpNode<V> | null {
  let current = node;
  while (current !== null && current.left !== null) {
    current = current.left;
  }
  return current;
}

function maxNode<V>(node: LcpNode<V> | null): LcpNode<V> | null {
  let current = node;
  while (current !== null && current.right !== null) {
    current = current.right;
  }
  return current;
}

function successorNode<V>(node: LcpNode<V> | null): LcpNode<V> | null {
  if (node === null) {
    return null;
  }
  if (node.right !== null) {
    return minNode(node.right);
  }
  let current = node;
  while (current.parent !== null && current === current.parent.right) {
    current = current.parent;
  }
  return current.parent;
}

function predecessorNode<V>(node: LcpNode<V> | null): LcpNode<V> | null {
  if (node === null) {
    return null;
  }
  if (node.left !== null) {
    return maxNode(node.left);
  }
  let current = node;
  while (current.parent !== null && current === current.parent.left) {
    current = current.parent;
  }
  return current.parent;
}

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

/**
 * AVL tree over string keys augmented with the LCP between each key and its
 * in-order predecessor. The subtree minimum of those gaps answers the LCP of
 * any two stored keys with one order-statistic range-minimum query.
 *
 * Searches carry the LCP with the current lower and upper bounds, so a search
 * only examines characters that have not already matched a bound: `get`,
 * `set`, `delete`, and the prefix queries cost `O(L + log n)` character
 * comparisons for a key of length `L`.
 */
export class LcpTree<V = string>
  extends ContainerBase<[string, V]>
  implements StringDictionary<V>
{
  readonly compare: Comparator<string>;
  readonly collation: StringCollation;
  private readonly _collator: Collator;
  private _root: LcpNode<V> | null = null;
  private _comparisons = 0;

  constructor(options: StringDictionaryOptions = {}) {
    super();
    this._collator = resolveCollator(options.collation);
    this.collation = this._collator.collation;
    this.compare = (a: string, b: string): number => this._collator.compare(a, b);
  }

  /** Diagnostic counter: collation units inspected by searches since construction. */
  get characterComparisons(): number {
    return this._comparisons;
  }

  /** O(1): zeroes the diagnostic character-comparison counter. */
  resetComparisonCounter(): void {
    this._comparisons = 0;
  }

  /** O(1): current tree height in edges, or -1 when empty. */
  get height(): number {
    return heightOf(this._root);
  }

  private compareFrom(
    a: KeyUnits,
    b: KeyUnits,
    start: number,
  ): ComparisonFrom {
    const result = this._collator.compareFrom(a, b, start);
    this._comparisons += result.lcp + 1;
    return result;
  }

  /**
   * Root-to-leaf search that never rescans a matched prefix. Every node on the
   * search path lies strictly between its search bounds `lo` and `hi`, and its
   * LCP with them is available in O(1) from the augmentation:
   *
   * - `lcp(node, lo)` is the minimum gap over `(lo, node]`, which is the left
   *   subtree of `node` plus `node` itself;
   * - `lcp(node, hi)` is the minimum gap over `(node, hi]`, which is the right
   *   subtree of `node` plus `hi` itself.
   *
   * Comparing those against the query's LCP with the bound that matches more
   * (`m`) decides the node without touching characters unless the two are
   * equal, in which case the comparison starts at `m`. The larger matched
   * length never decreases, so a search inspects O(L + depth) units.
   */
  private locate(query: KeyUnits): LocateResult<V> {
    let current = this._root;
    let lo: LcpNode<V> | null = null;
    let hi: LcpNode<V> | null = null;
    let loLcp = 0;
    let hiLcp = 0;
    const path: LcpNode<V>[] = [];
    let side = 0;
    while (current !== null) {
      path.push(current);
      let comparison: number;
      let matched: number;
      const useLo = lo !== null && (hi === null || loLcp >= hiLcp);
      if (useLo) {
        // lcp(current, lo): gaps over the left subtree and current itself.
        let nodeLcp = current.gap;
        if (current.left !== null && current.left.minGap < nodeLcp) {
          nodeLcp = current.left.minGap;
        }
        if (nodeLcp > loLcp) {
          // current agrees with lo past the query's mismatch: query > current.
          comparison = -1;
          matched = loLcp;
        } else if (nodeLcp < loLcp) {
          // current leaves lo earlier, upwards, where the query still follows lo.
          comparison = 1;
          matched = nodeLcp;
        } else {
          const result = this.compareFrom(current.units, query, loLcp);
          comparison = result.comparison;
          matched = loLcp + result.lcp;
        }
      } else if (hi !== null) {
        // lcp(current, hi): gaps over the right subtree and hi itself.
        let nodeLcp = hi.gap;
        if (current.right !== null && current.right.minGap < nodeLcp) {
          nodeLcp = current.right.minGap;
        }
        if (nodeLcp > hiLcp) {
          comparison = 1;
          matched = hiLcp;
        } else if (nodeLcp < hiLcp) {
          comparison = -1;
          matched = nodeLcp;
        } else {
          const result = this.compareFrom(current.units, query, hiLcp);
          comparison = result.comparison;
          matched = hiLcp + result.lcp;
        }
      } else {
        const result = this.compareFrom(current.units, query, 0);
        comparison = result.comparison;
        matched = result.lcp;
      }
      if (comparison === 0) {
        return {
          found: current,
          lo: predecessorNode(current),
          hi: successorNode(current),
          path,
          parent: current,
          side: 0,
          loLcp,
          hiLcp,
        };
      }
      if (comparison < 0) {
        lo = current;
        loLcp = matched;
        side = 1;
        current = current.right;
      } else {
        hi = current;
        hiLcp = matched;
        side = -1;
        current = current.left;
      }
    }
    return {
      found: null,
      lo,
      hi,
      path,
      parent: path.length === 0 ? null : (path[path.length - 1] as LcpNode<V>),
      side: path.length === 0 ? 0 : side,
      loLcp,
      hiLcp,
    };
  }

  private attach(node: LcpNode<V>, parent: LcpNode<V> | null, side: number): void {
    node.parent = parent;
    if (parent === null) {
      this._root = node;
    } else if (side < 0) {
      parent.left = node;
    } else {
      parent.right = node;
    }
  }

  private rebalance(node: LcpNode<V>): LcpNode<V> {
    updateNode(node);
    const balance = heightOf(node.left) - heightOf(node.right);
    if (balance > 1) {
      const left = node.left as LcpNode<V>;
      if (heightOf(left.left) < heightOf(left.right)) {
        node.left = rotateLeft(left);
        node.left.parent = node;
      }
      return rotateRight(node);
    }
    if (balance < -1) {
      const right = node.right as LcpNode<V>;
      if (heightOf(right.right) < heightOf(right.left)) {
        node.right = rotateRight(right);
        node.right.parent = node;
      }
      return rotateLeft(node);
    }
    return node;
  }

  private rebalancePathFrom(path: LcpNode<V>[], startIndex: number): void {
    for (let index = startIndex; index >= 0; index--) {
      const node = path[index] as LcpNode<V>;
      const parent = node.parent;
      const updated = this.rebalance(node);
      updated.parent = parent;
      if (parent === null) {
        this._root = updated;
      } else if (parent.left === node) {
        parent.left = updated;
      } else {
        parent.right = updated;
      }
    }
  }

  private refreshUp(node: LcpNode<V> | null): void {
    let current = node;
    while (current !== null) {
      updateNode(current);
      current = current.parent;
    }
  }

  private rankOf(node: LcpNode<V>): number {
    let rank = sizeOf(node.left);
    let current = node;
    while (current.parent !== null) {
      if (current === current.parent.right) {
        rank += sizeOf(current.parent.left) + 1;
      }
      current = current.parent;
    }
    return rank;
  }

  private minGapBetween(
    node: LcpNode<V> | null,
    start: number,
    end: number,
  ): number {
    if (node === null || start >= end) {
      return Infinity;
    }
    if (start === 0 && end === node.size) {
      return node.minGap;
    }
    const leftSize = sizeOf(node.left);
    if (end <= leftSize) {
      return this.minGapBetween(node.left, start, end);
    }
    if (start > leftSize) {
      return this.minGapBetween(
        node.right,
        start - leftSize - 1,
        end - leftSize - 1,
      );
    }
    let minimum = node.gap;
    const leftMin = this.minGapBetween(node.left, start, leftSize);
    if (leftMin < minimum) {
      minimum = leftMin;
    }
    const rightMin = this.minGapBetween(
      node.right,
      0,
      end - leftSize - 1,
    );
    if (rightMin < minimum) {
      minimum = rightMin;
    }
    return minimum;
  }

  /** O(L + log n): the value under `key`, or `undefined`. */
  get(key: string): V | undefined {
    assertKey(key);
    return this.locate(this._collator.units(key)).found?.value;
  }

  /** O(L + log n): membership test. */
  has(key: string): boolean {
    assertKey(key);
    return this.locate(this._collator.units(key)).found !== null;
  }

  /**
   * O(L + log n): replaces or inserts an entry. Omitting `value` stores the
   * key itself, which is useful for a `LcpTree<string>` used as a set.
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
    const units = this._collator.units(key);
    const located = this.locate(units);
    if (located.found !== null) {
      located.found.value = stored;
      this.touch();
      return this;
    }
    // An unsuccessful search ends between the query's in-order neighbours,
    // and its bound LCPs are exact, so no extra string scan is needed.
    const gap = located.lo === null ? FIRST_KEY_GAP : located.loLcp;
    const node = new LcpNode(key, units, stored, gap);
    if (located.hi !== null) {
      located.hi.gap = located.hiLcp;
    }
    this.attach(node, located.parent, located.side);
    this.rebalancePathFrom(located.path, located.path.length - 1);
    if (located.hi !== null) {
      this.refreshUp(located.hi);
    }
    this._size++;
    this.touch();
    return this;
  }

  /** O(L + log n): removes a key and reports whether it was present. */
  delete(key: string): boolean {
    assertKey(key);
    const located = this.locate(this._collator.units(key));
    const target = located.found;
    if (target === null) {
      return false;
    }
    const lo = located.lo;
    const hi = located.hi;
    if (target.left !== null && target.right !== null) {
      const successorPath: LcpNode<V>[] = [];
      let successor = target.right;
      while (successor.left !== null) {
        successorPath.push(successor);
        successor = successor.left;
      }
      successorPath.push(successor);
      target.key = successor.key;
      target.units = successor.units;
      target.value = successor.value;
      // lcp(lo, successor) = min(lcp(lo, target), lcp(target, successor)).
      target.gap =
        lo === null ? FIRST_KEY_GAP : Math.min(target.gap, successor.gap);
      const parent = successor.parent as LcpNode<V>;
      const child = successor.right;
      if (parent.left === successor) {
        parent.left = child;
      } else {
        parent.right = child;
      }
      if (child !== null) {
        child.parent = parent;
      }
      const path = located.path.concat(successorPath);
      this._size--;
      this.touch();
      this.rebalancePathFrom(path, path.length - 2);
      return true;
    }
    const parent = target.parent;
    const child = target.left ?? target.right;
    if (parent === null) {
      this._root = child;
    } else if (parent.left === target) {
      parent.left = child;
    } else {
      parent.right = child;
    }
    if (child !== null) {
      child.parent = parent;
    }
    if (hi !== null) {
      hi.gap = lo === null ? FIRST_KEY_GAP : Math.min(target.gap, hi.gap);
    }
    this._size--;
    this.touch();
    this.rebalancePathFrom(located.path, located.path.length - 2);
    if (hi !== null) {
      this.refreshUp(hi);
    }
    return true;
  }

  /** O(1): removes every entry. */
  override clear(): void {
    this._root = null;
    this._size = 0;
    this.touch();
  }

  /** O(log n): smallest entry, or `undefined`. */
  min(): [string, V] | undefined {
    const node = minNode(this._root);
    return node === null ? undefined : [node.key, node.value];
  }

  /** O(log n): largest entry, or `undefined`. */
  max(): [string, V] | undefined {
    const node = maxNode(this._root);
    return node === null ? undefined : [node.key, node.value];
  }

  /** O(L + log n): greatest entry strictly below `key`. */
  predecessor(key: string): [string, V] | undefined {
    assertKey(key);
    const node = this.locate(this._collator.units(key)).lo;
    return node === null ? undefined : [node.key, node.value];
  }

  /** O(L + log n): smallest entry strictly above `key`. */
  successor(key: string): [string, V] | undefined {
    assertKey(key);
    const node = this.locate(this._collator.units(key)).hi;
    return node === null ? undefined : [node.key, node.value];
  }

  /** O(log n): entry at an ascending zero-based index, or `undefined`. */
  at(index: number): [string, V] | undefined {
    assertInteger(index, "index");
    if (index < 0 || index >= this._size) {
      return undefined;
    }
    let current = this._root;
    let remaining = index;
    while (current !== null) {
      const leftSize = sizeOf(current.left);
      if (remaining < leftSize) {
        current = current.left;
      } else if (remaining === leftSize) {
        return [current.key, current.value];
      } else {
        remaining -= leftSize + 1;
        current = current.right;
      }
    }
    return undefined;
  }

  /** O(L + log n): ascending rank of `key`, or -1 when absent. */
  indexOf(key: string): number {
    assertKey(key);
    const found = this.locate(this._collator.units(key)).found;
    return found === null ? -1 : this.rankOf(found);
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
    const loInclusive = readBound(options, "lo");
    const hiInclusive = readBound(options, "hi");
    const version = this._version;
    let start: LcpNode<V> | null;
    if (lo === undefined) {
      start = minNode(this._root);
    } else {
      const located = this.locate(this._collator.units(lo));
      start =
        located.found === null
          ? located.hi
          : loInclusive
            ? located.found
            : successorNode(located.found);
    }
    let stop: LcpNode<V> | null = null;
    if (hi !== undefined) {
      const located = this.locate(this._collator.units(hi));
      if (located.found !== null) {
        stop = hiInclusive ? successorNode(located.found) : located.found;
      } else {
        stop = located.hi;
      }
    }
    if (
      start !== null &&
      stop !== null &&
      this._collator.compareUnits(start.units, stop.units) >= 0
    ) {
      start = null;
    }
    return this.iterate(start, stop, version);
  }

  private *iterate(
    start: LcpNode<V> | null,
    stop: LcpNode<V> | null,
    version: number,
  ): IterableIterator<[string, V]> {
    let current = start;
    while (current !== null && current !== stop) {
      if (this._version !== version) {
        throw new ConcurrentModificationError();
      }
      yield [current.key, current.value];
      current = successorNode(current);
    }
  }

  /** O(L + log n): entries whose keys start with `prefix`, in ascending order. */
  prefixRange(prefix: string): IterableIterator<[string, V]> {
    assertKey(prefix, "prefix");
    const units = this._collator.units(prefix);
    const version = this._version;
    const located = this.locate(units);
    const start = located.found ?? located.hi;
    return this.iteratePrefix(start, units, version);
  }

  private *iteratePrefix(
    start: LcpNode<V> | null,
    prefix: KeyUnits,
    version: number,
  ): IterableIterator<[string, V]> {
    let current = start;
    while (
      current !== null &&
      this._collator.startsWith(current.units, prefix)
    ) {
      if (this._version !== version) {
        throw new ConcurrentModificationError();
      }
      yield [current.key, current.value];
      current = successorNode(current);
    }
  }

  /** O(L + log n): longest stored key that is a prefix of `key`. */
  longestPrefix(key: string): [string, V] | undefined {
    assertKey(key);
    let query: KeyUnits = this._collator.units(key);
    while (true) {
      const located = this.locate(query);
      if (located.found !== null) {
        return [located.found.key, located.found.value];
      }
      const candidate = located.lo;
      if (candidate === null) {
        return undefined;
      }
      if (this._collator.length(candidate.units) <= located.loLcp) {
        return [candidate.key, candidate.value];
      }
      if (located.loLcp === 0) {
        const empty = this.locate(this._collator.units("")).found;
        return empty === null ? undefined : [empty.key, empty.value];
      }
      query = query.slice(0, located.loLcp);
    }
  }

  /**
   * O(L + log n): LCP of two stored keys; throws `RangeError` if either is
   * absent. Locating the keys costs O(L + log n); the LCP itself is one
   * O(log n) range-minimum query over the stored gaps, with no string scan.
   */
  lcp(a: string, b: string): number {
    assertKey(a, "a");
    assertKey(b, "b");
    const unitsA = this._collator.units(a);
    const unitsB = this._collator.units(b);
    const locatedA = this.locate(unitsA);
    if (locatedA.found === null) {
      throw new RangeError(`key "${a}" is not stored`);
    }
    const locatedB = this.locate(unitsB);
    if (locatedB.found === null) {
      throw new RangeError(`key "${b}" is not stored`);
    }
    if (this._collator.compareUnits(unitsA, unitsB) === 0) {
      return this._collator.length(unitsA);
    }
    const rankA = this.rankOf(locatedA.found);
    const rankB = this.rankOf(locatedB.found);
    const lo = Math.min(rankA, rankB);
    const hi = Math.max(rankA, rankB);
    const result = this.minGapBetween(this._root, lo + 1, hi + 1);
    return result === Infinity ? 0 : result;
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
    if (this._root === null) {
      return this._size === 0 ? true : "non-empty size with empty root";
    }
    if (this._root.parent !== null) {
      return "root has a parent";
    }
    const stack: LcpNode<V>[] = [];
    let current: LcpNode<V> | null = this._root;
    let previous: LcpNode<V> | null = null;
    let count = 0;
    while (current !== null || stack.length > 0) {
      while (current !== null) {
        stack.push(current);
        current = current.left;
      }
      current = stack.pop() as LcpNode<V>;
      count++;
      if (previous === null) {
        if (current.gap !== FIRST_KEY_GAP) {
          return "first key has a non-zero LCP";
        }
      } else {
        if (
          this._collator.compareUnits(previous.units, current.units) >= 0
        ) {
          return "keys are not strictly increasing";
        }
        const expected = this._collator.lcp(previous.units, current.units);
        if (current.gap !== expected) {
          return `stored LCP for "${current.key}" is ${current.gap}, expected ${expected}`;
        }
      }
      previous = current;
      current = current.right;
    }
    if (count !== this._size) {
      return "size does not match the node count";
    }
    return this.validateStructure(this._root, null);
  }

  private validateStructure(
    node: LcpNode<V> | null,
    parent: LcpNode<V> | null,
  ): true | string {
    if (node === null) {
      return true;
    }
    if (node.parent !== parent) {
      return "parent link mismatch";
    }
    const leftHeight = heightOf(node.left);
    const rightHeight = heightOf(node.right);
    const expectedHeight = 1 + Math.max(leftHeight, rightHeight);
    if (node.height !== expectedHeight) {
      return `stored height for "${node.key}" is ${node.height}, expected ${expectedHeight}`;
    }
    const expectedSize = 1 + sizeOf(node.left) + sizeOf(node.right);
    if (node.size !== expectedSize) {
      return `stored size for "${node.key}" is ${node.size}, expected ${expectedSize}`;
    }
    let expectedGap = node.gap;
    if (node.left !== null && node.left.minGap < expectedGap) {
      expectedGap = node.left.minGap;
    }
    if (node.right !== null && node.right.minGap < expectedGap) {
      expectedGap = node.right.minGap;
    }
    if (node.minGap !== expectedGap) {
      return `stored minimum LCP for "${node.key}" is ${node.minGap}, expected ${expectedGap}`;
    }
    if (Math.abs(leftHeight - rightHeight) > 1) {
      return `node "${node.key}" is not AVL balanced`;
    }
    const left = this.validateStructure(node.left, node);
    if (left !== true) {
      return left;
    }
    return this.validateStructure(node.right, node);
  }

  override serialize(): string {
    const entries = this.toArray();
    for (const entry of entries) {
      if (entry[1] === undefined) {
        throw new TypeError("Cannot serialize an undefined value");
      }
    }
    return serializeRecord("LcpTree", {
      collation: this.collation,
      entries,
    });
  }

  /** O(n): rebuilds a tree from a serialized payload; malformed input throws `TypeError`. */
  static deserialize<V = string>(
    json: unknown,
    options: StringDictionaryOptions = {},
  ): LcpTree<V> {
    const record = parseSerialized(json, "LcpTree");
    const payloadCollation = readCollation(record);
    const collation = options.collation ?? payloadCollation;
    const raw = readArray(record, "entries");
    const tree = new LcpTree<V>({ collation });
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
      throw new TypeError(`Invalid LcpTree payload: ${check}`);
    }
    return tree;
  }
}
