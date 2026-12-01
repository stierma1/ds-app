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

/** One treap node keyed by `(x, seq)` with subtree coordinate bounds. */
class PriorityNode<T> {
  readonly entry: PrioritySearchEntry<T>;
  readonly priority: number;
  left: PriorityNode<T> | null = null;
  right: PriorityNode<T> | null = null;
  minX: number;
  maxX: number;
  minY: number;

  constructor(entry: PrioritySearchEntry<T>, priority: number) {
    this.entry = entry;
    this.priority = priority;
    this.minX = entry.x;
    this.maxX = entry.x;
    this.minY = entry.y;
  }
}

/** O(1): compares two entries by `x`, then insertion order. */
function comparePoint<T>(
  a: PrioritySearchEntry<T>,
  b: PrioritySearchEntry<T>,
): number {
  return a.x - b.x || a.seq - b.seq;
}

/** O(1): refreshes the subtree bounds. */
function updatePriorityNode<T>(node: PriorityNode<T>): void {
  let minX = node.entry.x;
  let maxX = node.entry.x;
  let minY = node.entry.y;
  if (node.left !== null) {
    minX = Math.min(minX, node.left.minX);
    maxX = Math.max(maxX, node.left.maxX);
    minY = Math.min(minY, node.left.minY);
  }
  if (node.right !== null) {
    minX = Math.min(minX, node.right.minX);
    maxX = Math.max(maxX, node.right.maxX);
    minY = Math.min(minY, node.right.minY);
  }
  node.minX = minX;
  node.maxX = maxX;
  node.minY = minY;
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

/** O(log n) expected: treap insertion by `(x, seq)` with max-heap priorities. */
function insertPriorityNode<T>(
  root: PriorityNode<T> | null,
  entry: PrioritySearchEntry<T>,
  priority: number,
): PriorityNode<T> {
  if (root === null) {
    return new PriorityNode(entry, priority);
  }
  if (comparePoint(entry, root.entry) < 0) {
    root.left = insertPriorityNode(root.left, entry, priority);
    if ((root.left as PriorityNode<T>).priority > root.priority) {
      return rotatePriorityRight(root);
    }
  } else {
    root.right = insertPriorityNode(root.right, entry, priority);
    if ((root.right as PriorityNode<T>).priority > root.priority) {
      return rotatePriorityLeft(root);
    }
  }
  updatePriorityNode(root);
  return root;
}

/** O(log n) expected: merges two treaps whose keys are ordered. */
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

/** O(log n) expected: removes `target` by key. */
function removePriorityNode<T>(
  root: PriorityNode<T> | null,
  target: PrioritySearchEntry<T>,
): PriorityNode<T> | null {
  if (root === null) {
    return null;
  }
  const order = comparePoint(target, root.entry);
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

/**
 * McCreight priority search tree over points `(x, y)`. A treap keeps `x` search order while every
 * subtree caches the minimum `y`, so a three-sided query descends only the boundary paths and
 * reports `O(log n + k)` results. Duplicate points are allowed and `delete(x, y)` removes the first
 * matching insertion.
 */
export class PrioritySearchTree<T>
  extends ContainerBase<[number, number, T]>
  implements PrioritySearchTreeContract<T>
{
  private _root: PriorityNode<T> | null = null;
  private _entries: PrioritySearchEntry<T>[] = [];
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
    this._entries.push(entry);
    this._size++;
    this._root = insertPriorityNode(this._root, entry, this._random.next());
    this.touch();
  }

  /** O(log n) expected plus O(n) lookup: removes the first active `(x, y)` point. */
  delete(x: number, y: number): boolean {
    const px = validateFinite(x, "x");
    const py = validateFinite(y, "y");
    for (const entry of this._entries) {
      if (!entry.active || entry.x !== px || entry.y !== py) {
        continue;
      }
      entry.active = false;
      this._size--;
      this._root = removePriorityNode(this._root, entry);
      this.touch();
      return true;
    }
    return false;
  }

  /** O(1): discards every point. */
  override clear(): void {
    this._entries = [];
    this._root = null;
    this._size = 0;
    this._nextSeq = 0;
    this.touch();
  }

  /** O(log n + k): values with `xMin <= x <= xMax` and `y <= yMax`, in insertion order. */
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

  /** O(n): validates coordinates, values, size, search order, and subtree bounds. */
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

  private collect(
    node: PriorityNode<T> | null,
    xMin: number,
    xMax: number,
    yMax: number,
    found: PrioritySearchEntry<T>[],
  ): void {
    if (
      node === null ||
      node.maxX < xMin ||
      node.minX > xMax ||
      node.minY > yMax
    ) {
      return;
    }
    const entry = node.entry;
    if (entry.x >= xMin && entry.x <= xMax && entry.y <= yMax) {
      found.push(entry);
    }
    this.collect(node.left, xMin, xMax, yMax, found);
    this.collect(node.right, xMin, xMax, yMax, found);
  }

  private inspectNode(
    node: PriorityNode<T>,
  ):
    | {
        count: number;
        minEntry: PrioritySearchEntry<T>;
        maxEntry: PrioritySearchEntry<T>;
        minX: number;
        maxX: number;
        minY: number;
      }
    | string {
    if (!node.entry.active) {
      return "priority tree contains an inactive point";
    }
    let count = 1;
    let minEntry = node.entry;
    let maxEntry = node.entry;
    let minX = node.entry.x;
    let maxX = node.entry.x;
    let minY = node.entry.y;

    if (node.left !== null) {
      if (node.left.priority > node.priority) {
        return "priority tree violates heap order";
      }
      const left = this.inspectNode(node.left);
      if (typeof left === "string") {
        return left;
      }
      if (comparePoint(left.maxEntry, node.entry) >= 0) {
        return "priority tree violates search order";
      }
      count += left.count;
      minEntry = left.minEntry;
      minX = Math.min(minX, left.minX);
      maxX = Math.max(maxX, left.maxX);
      minY = Math.min(minY, left.minY);
    }

    if (node.right !== null) {
      if (node.right.priority > node.priority) {
        return "priority tree violates heap order";
      }
      const right = this.inspectNode(node.right);
      if (typeof right === "string") {
        return right;
      }
      if (comparePoint(right.minEntry, node.entry) <= 0) {
        return "priority tree violates search order";
      }
      count += right.count;
      maxEntry = right.maxEntry;
      minX = Math.min(minX, right.minX);
      maxX = Math.max(maxX, right.maxX);
      minY = Math.min(minY, right.minY);
    }

    if (
      node.minX !== minX ||
      node.maxX !== maxX ||
      node.minY !== minY
    ) {
      return "priority tree has a stale subtree bound";
    }
    return { count, minEntry, maxEntry, minX, maxX, minY };
  }
}
