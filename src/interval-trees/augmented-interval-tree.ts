import { SeededRandom } from "../core/index.ts";
import { compareIntervalEntry, readIntervalEntries } from "./validation.ts";
import { IntervalIndexBase } from "./base.ts";
import type { Interval, IntervalEntry, IntervalTreeOptions } from "./types.ts";
import { validateFinite, validateInterval } from "./validation.ts";

/** One treap node keyed by `(lo, seq)` and augmented with the subtree endpoint bounds. */
class AugmentedNode<T> {
  readonly entry: IntervalEntry<T>;
  readonly priority: number;
  left: AugmentedNode<T> | null = null;
  right: AugmentedNode<T> | null = null;
  minLo: number;
  maxHi: number;

  constructor(entry: IntervalEntry<T>, priority: number) {
    this.entry = entry;
    this.priority = priority;
    this.minLo = entry.interval.lo;
    this.maxHi = entry.interval.hi;
  }
}

/** O(1): refreshes the subtree `lo`/`hi` bounds. */
function updateAugmented<T>(node: AugmentedNode<T>): void {
  let minLo = node.entry.interval.lo;
  let maxHi = node.entry.interval.hi;
  if (node.left !== null) {
    minLo = Math.min(minLo, node.left.minLo);
    maxHi = Math.max(maxHi, node.left.maxHi);
  }
  if (node.right !== null) {
    minLo = Math.min(minLo, node.right.minLo);
    maxHi = Math.max(maxHi, node.right.maxHi);
  }
  node.minLo = minLo;
  node.maxHi = maxHi;
}

/** O(1): promotes `node.right`, keeping treap and augmentation invariants. */
function rotateLeft<T>(node: AugmentedNode<T>): AugmentedNode<T> {
  const next = node.right as AugmentedNode<T>;
  node.right = next.left;
  next.left = node;
  updateAugmented(node);
  updateAugmented(next);
  return next;
}

/** O(1): promotes `node.left`, keeping treap and augmentation invariants. */
function rotateRight<T>(node: AugmentedNode<T>): AugmentedNode<T> {
  const next = node.left as AugmentedNode<T>;
  node.left = next.right;
  next.right = node;
  updateAugmented(node);
  updateAugmented(next);
  return next;
}

/** O(log n) expected: treap insertion by `(lo, seq)` with max-heap priorities. */
function insertAugmented<T>(
  root: AugmentedNode<T> | null,
  entry: IntervalEntry<T>,
  priority: number,
): AugmentedNode<T> {
  if (root === null) {
    return new AugmentedNode(entry, priority);
  }
  if (compareIntervalEntry(entry, root.entry) < 0) {
    root.left = insertAugmented(root.left, entry, priority);
    if ((root.left.priority as number) > root.priority) {
      return rotateRight(root);
    }
  } else {
    root.right = insertAugmented(root.right, entry, priority);
    if ((root.right.priority as number) > root.priority) {
      return rotateLeft(root);
    }
  }
  updateAugmented(root);
  return root;
}

/** O(log n) expected: merges two treaps where every key in `left` precedes every key in `right`. */
function mergeAugmented<T>(
  left: AugmentedNode<T> | null,
  right: AugmentedNode<T> | null,
): AugmentedNode<T> | null {
  if (left === null) {
    return right;
  }
  if (right === null) {
    return left;
  }
  if (left.priority >= right.priority) {
    left.right = mergeAugmented(left.right, right);
    updateAugmented(left);
    return left;
  }
  right.left = mergeAugmented(left, right.left);
  updateAugmented(right);
  return right;
}

/** O(log n) expected: removes the node holding `target` by `(lo, seq)` key. */
function removeAugmented<T>(
  root: AugmentedNode<T> | null,
  target: IntervalEntry<T>,
): AugmentedNode<T> | null {
  if (root === null) {
    return null;
  }
  const order = compareIntervalEntry(target, root.entry);
  if (order === 0) {
    return mergeAugmented(root.left, root.right);
  }
  if (order < 0) {
    root.left = removeAugmented(root.left, target);
  } else {
    root.right = removeAugmented(root.right, target);
  }
  updateAugmented(root);
  return root;
}

/**
 * Dynamic augmented interval tree keyed by `lo`, with the maximum `hi` and minimum `lo` cached in
 * every subtree. It stores one interval per treap node, so insertion and deletion are `O(log n)`
 * expected and queries prune by the subtree endpoint bounds. `AugmentedIntervalTree` is the simple,
 * fully dynamic reference implementation of Part 17.
 */
export class AugmentedIntervalTree<T> extends IntervalIndexBase<T> {
  private _root: AugmentedNode<T> | null = null;
  private readonly _random: SeededRandom;

  /** O(1); `seed` makes the treap layout reproducible. */
  constructor(options: IntervalTreeOptions = {}) {
    super();
    this._random = new SeededRandom(options.seed);
  }

  /** O(n log n) expected: validates a serialized treap and rebuilds it. */
  static deserialize<T>(
    json: unknown,
    options: IntervalTreeOptions = {},
  ): AugmentedIntervalTree<T> {
    const tree = new AugmentedIntervalTree<T>(options);
    for (const entry of readIntervalEntries<T>(
      json,
      "AugmentedIntervalTree",
    )) {
      tree.insert(entry.interval, entry.value);
    }
    return tree;
  }

  protected override get serializationType(): string {
    return "AugmentedIntervalTree";
  }

  protected override onInsert(entry: IntervalEntry<T>): void {
    this._root = insertAugmented(
      this._root,
      entry,
      this._random.next(),
    );
  }

  protected override onDelete(entry: IntervalEntry<T>): void {
    this._root = removeAugmented(this._root, entry);
  }

  protected override onClear(): void {
    this._root = null;
  }

  override stab(point: number): T[] {
    const query = validateFinite(point, "point");
    const found: IntervalEntry<T>[] = [];
    this.collectStab(this._root, query, found);
    found.sort((a, b) => a.seq - b.seq);
    return found.map((entry) => entry.value);
  }

  override overlap(interval: Interval): T[] {
    const query = validateInterval(interval);
    const found: IntervalEntry<T>[] = [];
    this.collectOverlap(this._root, query, found);
    found.sort((a, b) => a.seq - b.seq);
    return found.map((entry) => entry.value);
  }

  override enclosing(point: number): T[] {
    const query = validateFinite(point, "point");
    const found: IntervalEntry<T>[] = [];
    this.collectEnclosing(this._root, query, found);
    found.sort((a, b) => a.seq - b.seq);
    return found.map((entry) => entry.value);
  }

  protected override validateStructure(): true | string {
    if (this._size === 0) {
      return this._root === null ? true : "augmented tree root is not empty";
    }
    if (this._root === null) {
      return "augmented tree root is missing";
    }
    const inspection = this.inspectNode(this._root);
    if (typeof inspection === "string") {
      return inspection;
    }
    if (inspection.count !== this._size) {
      return `augmented tree has ${inspection.count} nodes but size is ${this._size}`;
    }
    return true;
  }

  private collectStab(
    node: AugmentedNode<T> | null,
    point: number,
    found: IntervalEntry<T>[],
  ): void {
    if (node === null || node.maxHi < point || node.minLo > point) {
      return;
    }
    if (
      node.entry.interval.lo <= point &&
      point <= node.entry.interval.hi
    ) {
      found.push(node.entry);
    }
    this.collectStab(node.left, point, found);
    this.collectStab(node.right, point, found);
  }

  private collectOverlap(
    node: AugmentedNode<T> | null,
    query: Interval,
    found: IntervalEntry<T>[],
  ): void {
    if (node === null || node.maxHi < query.lo || node.minLo > query.hi) {
      return;
    }
    if (
      node.entry.interval.lo <= query.hi &&
      query.lo <= node.entry.interval.hi
    ) {
      found.push(node.entry);
    }
    this.collectOverlap(node.left, query, found);
    this.collectOverlap(node.right, query, found);
  }

  private collectEnclosing(
    node: AugmentedNode<T> | null,
    point: number,
    found: IntervalEntry<T>[],
  ): void {
    if (node === null || node.maxHi <= point || node.minLo >= point) {
      return;
    }
    if (
      node.entry.interval.lo < point &&
      point < node.entry.interval.hi
    ) {
      found.push(node.entry);
    }
    this.collectEnclosing(node.left, point, found);
    this.collectEnclosing(node.right, point, found);
  }

  private inspectNode(
    node: AugmentedNode<T>,
  ):
    | {
        count: number;
        minEntry: IntervalEntry<T>;
        maxEntry: IntervalEntry<T>;
        minLo: number;
        maxHi: number;
      }
    | string {
    if (!node.entry.active) {
      return "augmented tree contains an inactive interval";
    }
    let count = 1;
    let minEntry = node.entry;
    let maxEntry = node.entry;
    let minLo = node.entry.interval.lo;
    let maxHi = node.entry.interval.hi;

    if (node.left !== null) {
      if (node.left.priority > node.priority) {
        return "augmented tree violates heap order";
      }
      const left = this.inspectNode(node.left);
      if (typeof left === "string") {
        return left;
      }
      if (compareIntervalEntry(left.maxEntry, node.entry) >= 0) {
        return "augmented tree violates search order";
      }
      count += left.count;
      minEntry = left.minEntry;
      minLo = Math.min(minLo, left.minLo);
      maxHi = Math.max(maxHi, left.maxHi);
    }

    if (node.right !== null) {
      if (node.right.priority > node.priority) {
        return "augmented tree violates heap order";
      }
      const right = this.inspectNode(node.right);
      if (typeof right === "string") {
        return right;
      }
      if (compareIntervalEntry(right.minEntry, node.entry) <= 0) {
        return "augmented tree violates search order";
      }
      count += right.count;
      maxEntry = right.maxEntry;
      minLo = Math.min(minLo, right.minLo);
      maxHi = Math.max(maxHi, right.maxHi);
    }

    if (node.minLo !== minLo || node.maxHi !== maxHi) {
      return "augmented tree has a stale subtree bound";
    }
    return { count, minEntry, maxEntry, minLo, maxHi };
  }
}
