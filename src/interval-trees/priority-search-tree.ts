import {
  assertDefined,
  ContainerBase,
  parseSerialized,
  readArray,
  readValue,
  SeededRandom,
  serializeRecord,
} from "../core/index.ts";
import type {
  PrioritySearchEntry,
  PrioritySearchTree as PrioritySearchTreeContract,
  PrioritySearchTreeOptions,
} from "./types.ts";
import { validateFinite } from "./validation.ts";

/** O(1): the better (smaller `y`, then earlier insertion) of two entries. */
function betterEntry<T>(
  a: PrioritySearchEntry<T>,
  b: PrioritySearchEntry<T>,
): PrioritySearchEntry<T> {
  return a.y < b.y || (a.y === b.y && a.seq <= b.seq) ? a : b;
}

/** O(1): orders entries by the composite treap key `(x, seq)`. */
function compareKey<T>(
  a: PrioritySearchEntry<T>,
  b: PrioritySearchEntry<T>,
): number {
  return a.x < b.x ? -1 : a.x > b.x ? 1 : a.seq - b.seq;
}

/**
 * One treap node. The search key is the composite `(x, seq)`, so points sharing an `x` occupy
 * separate nodes and the random priority keeps the tree balanced for any input order. `entry` caches
 * the minimum-`y` entry of the whole subtree, which makes the cached entries heap-ordered on `y`.
 */
class PriorityNode<T> {
  readonly point: PrioritySearchEntry<T>;
  readonly priority: number;
  entry: PrioritySearchEntry<T>;
  left: PriorityNode<T> | null = null;
  right: PriorityNode<T> | null = null;
  minX: number;
  maxX: number;
  minY: number;

  constructor(point: PrioritySearchEntry<T>, priority: number) {
    this.point = point;
    this.priority = priority;
    this.entry = point;
    this.minX = point.x;
    this.maxX = point.x;
    this.minY = point.y;
  }
}

/** O(1): refreshes the cached minimum entry and subtree coordinate bounds. */
function updatePriorityNode<T>(node: PriorityNode<T>): void {
  let entry = node.point;
  let minX = node.point.x;
  let maxX = node.point.x;
  if (node.left !== null) {
    entry = betterEntry(node.left.entry, entry);
    minX = node.left.minX;
  }
  if (node.right !== null) {
    entry = betterEntry(entry, node.right.entry);
    maxX = node.right.maxX;
  }
  node.entry = entry;
  node.minX = minX;
  node.maxX = maxX;
  node.minY = entry.y;
}

/** O(1): promotes `node.right`. */
function rotatePriorityLeft<T>(node: PriorityNode<T>): PriorityNode<T> {
  const next = node.right as PriorityNode<T>;
  node.right = next.left;
  next.left = node;
  updatePriorityNode(node);
  updatePriorityNode(next);
  return next;
}

/** O(1): promotes `node.left`. */
function rotatePriorityRight<T>(node: PriorityNode<T>): PriorityNode<T> {
  const next = node.left as PriorityNode<T>;
  node.left = next.right;
  next.right = node;
  updatePriorityNode(node);
  updatePriorityNode(next);
  return next;
}

/** O(log n) expected: treap insertion by the composite key `(x, seq)`. */
function insertPriorityNode<T>(
  root: PriorityNode<T> | null,
  node: PriorityNode<T>,
): PriorityNode<T> {
  if (root === null) {
    return node;
  }
  if (compareKey(node.point, root.point) < 0) {
    root.left = insertPriorityNode(root.left, node);
    if ((root.left as PriorityNode<T>).priority > root.priority) {
      return rotatePriorityRight(root);
    }
  } else {
    root.right = insertPriorityNode(root.right, node);
    if ((root.right as PriorityNode<T>).priority > root.priority) {
      return rotatePriorityLeft(root);
    }
  }
  updatePriorityNode(root);
  return root;
}

/** O(log n) expected: joins two treaps whose keys are ordered (`left` before `right`). */
function mergePriorityNodes<T>(
  left: PriorityNode<T> | null,
  right: PriorityNode<T> | null,
): PriorityNode<T> | null {
  if (left === null) {
    return right;
  }
  if (right === null) {
    return left;
  }
  if (left.priority >= right.priority) {
    left.right = mergePriorityNodes(left.right, right);
    updatePriorityNode(left);
    return left;
  }
  right.left = mergePriorityNodes(left, right.left);
  updatePriorityNode(right);
  return right;
}

/** O(log n) expected: removes the node holding `target`, found by its `(x, seq)` key. */
function removePriorityNode<T>(
  root: PriorityNode<T> | null,
  target: PrioritySearchEntry<T>,
): PriorityNode<T> | null {
  if (root === null) {
    return null;
  }
  const order = compareKey(target, root.point);
  if (order === 0) {
    return mergePriorityNodes(root.left, root.right);
  }
  if (order < 0) {
    root.left = removePriorityNode(root.left, target);
  } else {
    root.right = removePriorityNode(root.right, target);
  }
  updatePriorityNode(root);
  return root;
}

/** O(1): exact `(x, y)` key for the deletion index; `-0` and `0` share a key. */
function pointKey(x: number, y: number): string {
  return `${x}:${y}`;
}

/**
 * Priority search tree over points `(x, y)`, implemented as a treap keyed by `(x, seq)`. Every node
 * caches the minimum-`y` entry of its subtree, so the cached entries are heap-ordered on `y` and a
 * three-sided query prunes any subtree that lies outside the `x` window or entirely above `yMax`.
 * Random treap priorities keep the depth `O(log n)` expected for sorted, reversed, duplicate, or
 * equal-`x` input. This is not McCreight's leaf-oriented structure: a query visits `O(log n + k)`
 * nodes when matches cluster in `x` and up to `O(k log n)` when they are spread thinly.
 *
 * Duplicate points are allowed and `delete(x, y)` removes the earliest matching insertion.
 */
export class PrioritySearchTree<T>
  extends ContainerBase<[number, number, T]>
  implements PrioritySearchTreeContract<T>
{
  private _root: PriorityNode<T> | null = null;
  /** Insertion-order list for iteration and serialization; tombstones are compacted. */
  private _entries: PrioritySearchEntry<T>[] = [];
  /** Live entries per exact `(x, y)` point, in insertion order, for `delete`. */
  private _byPoint = new Map<string, PrioritySearchEntry<T>[]>();
  private _nextSeq = 0;
  private readonly _random: SeededRandom;

  /** O(1); `seed` makes the treap layout reproducible. */
  constructor(options: PrioritySearchTreeOptions = {}) {
    super();
    this._random = new SeededRandom(options.seed);
  }

  /** O(n log n) expected: validates a serialized tree and rebuilds it. */
  static deserialize<T>(
    json: unknown,
    options: PrioritySearchTreeOptions = {},
  ): PrioritySearchTree<T> {
    const tree = new PrioritySearchTree<T>(options);
    const record = parseSerialized(json, "PrioritySearchTree");
    const raw = readArray(record, "entries");
    for (let index = 0; index < raw.length; index++) {
      const item = raw[index];
      if (!Array.isArray(item) || item.length !== 3) {
        throw new TypeError(`entries[${index}] must be an [x, y, value] triple`);
      }
      const x = validateFinite(item[0] as number, `entries[${index}][0]`);
      const y = validateFinite(item[1] as number, `entries[${index}][1]`);
      const value = readValue<T>(item[2], `entries[${index}][2]`);
      tree.insert(x, y, value);
    }
    return tree;
  }

  /** O(log n) expected: stores one point/value triple. */
  insert(x: number, y: number, value: T): void {
    const px = validateFinite(x, "x");
    const py = validateFinite(y, "y");
    assertDefined(value, "value");
    const entry: PrioritySearchEntry<T> = {
      x: px,
      y: py,
      value,
      seq: this._nextSeq++,
      active: true,
    };
    this._root = insertPriorityNode(
      this._root,
      new PriorityNode(entry, this._random.next()),
    );
    this._entries.push(entry);
    const key = pointKey(px, py);
    const bucket = this._byPoint.get(key);
    if (bucket === undefined) {
      this._byPoint.set(key, [entry]);
    } else {
      bucket.push(entry);
    }
    this._size++;
    this.touch();
  }

  /**
   * O(log n) expected plus O(m) for `m` identical `(x, y)` points: removes the earliest active
   * insertion of the point. Returns `false` when no such point is stored.
   */
  delete(x: number, y: number): boolean {
    const px = validateFinite(x, "x");
    const py = validateFinite(y, "y");
    const key = pointKey(px, py);
    const bucket = this._byPoint.get(key);
    if (bucket === undefined) {
      return false;
    }
    const entry = bucket[0] as PrioritySearchEntry<T>;
    this._root = removePriorityNode(this._root, entry);
    bucket.shift();
    if (bucket.length === 0) {
      this._byPoint.delete(key);
    }
    entry.active = false;
    this._size--;
    this.compactEntries();
    this.touch();
    return true;
  }

  /** O(1): discards every point. */
  override clear(): void {
    this._entries = [];
    this._byPoint = new Map();
    this._root = null;
    this._size = 0;
    this._nextSeq = 0;
    this.touch();
  }

  /** Values with `xMin <= x <= xMax` and `y <= yMax`, in insertion order. See the class notes. */
  query3Sided(xMin: number, xMax: number, yMax: number): T[] {
    const minX = validateFinite(xMin, "xMin");
    const maxX = validateFinite(xMax, "xMax");
    const maxY = validateFinite(yMax, "yMax");
    if (minX > maxX) {
      throw new RangeError("xMin must not exceed xMax");
    }
    const found: PrioritySearchEntry<T>[] = [];
    this.collect(this._root, minX, maxX, maxY, found);
    found.sort((a, b) => a.seq - b.seq);
    return found.map((entry) => entry.value);
  }

  /** O(n): active triples in insertion order. */
  override toArray(): Array<[number, number, T]> {
    const triples: Array<[number, number, T]> = [];
    for (const entry of this._entries) {
      if (entry.active) {
        triples.push([entry.x, entry.y, entry.value]);
      }
    }
    return triples;
  }

  /** O(n) to snapshot, O(1) per step; mutating the tree invalidates the iterator. */
  override [Symbol.iterator](): IterableIterator<[number, number, T]> {
    return this.snapshotIterator(this.toArray());
  }

  /**
   * O(n): validates coordinates, values, the size counter, the deletion index, treap order and
   * priorities, the cached minimum entries (heap order on `y`), and the subtree `x` bounds.
   */
  override validate(): true | string {
    let active = 0;
    for (const entry of this._entries) {
      if (entry.value === undefined) {
        return "an entry has an undefined value";
      }
      try {
        validateFinite(entry.x, "stored x");
        validateFinite(entry.y, "stored y");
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
    let indexed = 0;
    for (const [key, bucket] of this._byPoint) {
      for (let index = 0; index < bucket.length; index++) {
        const entry = bucket[index] as PrioritySearchEntry<T>;
        if (!entry.active || pointKey(entry.x, entry.y) !== key) {
          return "the deletion index holds a stale point";
        }
        if (index > 0 && (bucket[index - 1] as PrioritySearchEntry<T>).seq > entry.seq) {
          return "the deletion index is out of insertion order";
        }
      }
      indexed += bucket.length;
    }
    if (indexed !== this._size) {
      return `the deletion index holds ${indexed} points but size is ${this._size}`;
    }
    if (this._size === 0) {
      return this._root === null ? true : "priority tree root is not empty";
    }
    if (this._root === null) {
      return "priority tree root is missing";
    }
    const inspection = this.inspectNode(this._root);
    if (typeof inspection === "string") {
      return inspection;
    }
    return inspection.count === this._size
      ? true
      : `priority tree has ${inspection.count} nodes but size is ${this._size}`;
  }

  /** O(n): serializes active triples in insertion order. */
  serialize(): string {
    const entries: Array<[number, number, T]> = [];
    for (const entry of this._entries) {
      if (entry.active) {
        entries.push([entry.x, entry.y, entry.value]);
      }
    }
    return serializeRecord("PrioritySearchTree", { entries });
  }

  /** Amortized O(1): drops tombstones once they outnumber the live entries. */
  private compactEntries(): void {
    const inactive = this._entries.length - this._size;
    if (inactive < 32 || inactive < this._size) {
      return;
    }
    this._entries = this._entries.filter((entry) => entry.active);
  }

  private collect(
    node: PriorityNode<T> | null,
    xMin: number,
    xMax: number,
    yMax: number,
    found: PrioritySearchEntry<T>[],
  ): void {
    while (node !== null) {
      if (node.maxX < xMin || node.minX > xMax || node.minY > yMax) {
        return;
      }
      const point = node.point;
      if (point.x >= xMin && point.x <= xMax && point.y <= yMax) {
        found.push(point);
      }
      // Recurse on the left subtree and continue the right one iteratively.
      this.collect(node.left, xMin, xMax, yMax, found);
      node = node.right;
    }
  }

  private inspectNode(
    node: PriorityNode<T>,
  ):
    | {
        count: number;
        first: PrioritySearchEntry<T>;
        last: PrioritySearchEntry<T>;
        best: PrioritySearchEntry<T>;
        minX: number;
        maxX: number;
      }
    | string {
    const point = node.point;
    if (!point.active) {
      return "priority tree contains an inactive point";
    }
    let count = 1;
    let first = point;
    let last = point;
    let best = point;
    let minX = point.x;
    let maxX = point.x;

    if (node.left !== null) {
      if (node.left.priority > node.priority) {
        return "priority tree violates treap heap order";
      }
      const left = this.inspectNode(node.left);
      if (typeof left === "string") {
        return left;
      }
      if (compareKey(left.last, point) >= 0) {
        return "priority tree violates search order";
      }
      count += left.count;
      first = left.first;
      best = betterEntry(left.best, best);
      minX = Math.min(minX, left.minX);
      maxX = Math.max(maxX, left.maxX);
    }

    if (node.right !== null) {
      if (node.right.priority > node.priority) {
        return "priority tree violates treap heap order";
      }
      const right = this.inspectNode(node.right);
      if (typeof right === "string") {
        return right;
      }
      if (compareKey(right.first, point) <= 0) {
        return "priority tree violates search order";
      }
      count += right.count;
      last = right.last;
      best = betterEntry(best, right.best);
      minX = Math.min(minX, right.minX);
      maxX = Math.max(maxX, right.maxX);
    }

    if (node.entry !== best || node.minY !== best.y) {
      return "priority tree has a stale subtree minimum";
    }
    if (node.minX !== minX || node.maxX !== maxX) {
      return "priority tree has a stale subtree bound";
    }
    return { count, first, last, best, minX, maxX };
  }
}
