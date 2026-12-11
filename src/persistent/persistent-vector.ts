import {
  assertDefined,
  assertInteger,
  parseSerialized,
  readArray,
  readValue,
  serializeRecord,
  UnsupportedError,
} from "../core/index.ts";
import type { PersistentVector as PersistentVectorContract } from "./types.ts";

const BRANCH_BITS = 5;
const BRANCH_MASK = 31;
const BRANCH_WIDTH = 32;

/** Internal trie node. `array` holds values at level 0 and child nodes above. */
class VectorNode<T> {
  readonly array: (VectorNode<T> | T | null)[];

  constructor(array: (VectorNode<T> | T | null)[] = []) {
    this.array = array;
  }
}

/** O(depth): builds a path of single-child nodes ending at `node`. */
function newPath<T>(level: number, node: VectorNode<T>): VectorNode<T> {
  if (level === 0) {
    return node;
  }
  return new VectorNode<T>([newPath(level - BRANCH_BITS, node)]);
}

/** O(depth): appends a leaf under the rightmost path of `parent`. */
function pushTail<T>(
  count: number,
  level: number,
  parent: VectorNode<T>,
  tailNode: VectorNode<T>,
): VectorNode<T> {
  const subindex = ((count - 1) >>> level) & BRANCH_MASK;
  const array = parent.array.slice();
  if (level === BRANCH_BITS) {
    array[subindex] = tailNode;
  } else {
    const child = array[subindex];
    array[subindex] =
      child instanceof VectorNode
        ? pushTail(count, level - BRANCH_BITS, child, tailNode)
        : newPath(level - BRANCH_BITS, tailNode);
  }
  return new VectorNode<T>(array);
}

/** O(depth): removes the rightmost leaf, returning null when `node` becomes empty. */
function popTail<T>(
  count: number,
  level: number,
  node: VectorNode<T>,
): VectorNode<T> | null {
  const subindex = ((count - 2) >>> level) & BRANCH_MASK;
  if (level > BRANCH_BITS) {
    const child = node.array[subindex] as VectorNode<T>;
    const newChild = popTail(count, level - BRANCH_BITS, child);
    if (newChild === null && subindex === 0) {
      return null;
    }
    const array = node.array.slice();
    array[subindex] = newChild;
    return new VectorNode<T>(array);
  }
  if (subindex === 0) {
    return null;
  }
  const array = node.array.slice();
  array[subindex] = null;
  return new VectorNode<T>(array);
}

/** O(n): collects every leaf array under `node`, rejecting holes before a child. */
function collectLeaves<T>(
  node: VectorNode<T>,
  level: number,
  leaves: T[][],
): true | string {
  if (level === 0) {
    for (const value of node.array) {
      if (value === undefined) {
        return "leaf contains an undefined value";
      }
    }
    leaves.push(node.array as T[]);
    return true;
  }
  let sawHole = false;
  for (const child of node.array) {
    if (child === null || child === undefined) {
      sawHole = true;
      continue;
    }
    if (!(child instanceof VectorNode)) {
      return "internal node contains a non-node child";
    }
    if (sawHole) {
      return "internal node has a child after a hole";
    }
    const status = collectLeaves(child, level - BRANCH_BITS, leaves);
    if (status !== true) {
      return status;
    }
  }
  return true;
}

/**
 * Persistent bitmapped vector (Clojure-style 32-ary trie with a tail buffer).
 * `get` and `set` descend the trie in O(log_32 n); `push` and `pop` copy only
 * the right spine and the tail, so old versions stay reachable and unchanged.
 */
export class PersistentVector<T> implements PersistentVectorContract<T> {
  private readonly _count: number;
  private readonly _shift: number;
  private readonly _root: VectorNode<T>;
  private readonly _tail: T[];

  private constructor(
    count: number,
    shift: number,
    root: VectorNode<T>,
    tail: T[],
  ) {
    this._count = count;
    this._shift = shift;
    this._root = root;
    this._tail = tail;
  }

  /** O(1): the empty vector. */
  static empty<T>(): PersistentVector<T> {
    return new PersistentVector<T>(0, BRANCH_BITS, new VectorNode<T>(), []);
  }

  /** O(n log n): pushes values in iteration order. */
  static from<T>(values: Iterable<T>): PersistentVector<T> {
    let vector = PersistentVector.empty<T>();
    for (const value of values) {
      vector = vector.push(value);
    }
    return vector;
  }

  /** O(size of json log n): restores a vector serialized by {@link serialize}. */
  static deserialize<T>(json: unknown): PersistentVector<T> {
    const record = parseSerialized(json, "PersistentVector");
    const values = readArray(record, "values");
    let vector = PersistentVector.empty<T>();
    for (let index = 0; index < values.length; index++) {
      vector = vector.push(readValue<T>(values[index], `values[${index}]`));
    }
    return vector;
  }

  /** O(1). */
  get size(): number {
    return this._count;
  }

  /** O(1). */
  isEmpty(): boolean {
    return this._count === 0;
  }

  /** O(1): first index stored in the tail buffer. */
  private tailOffset(): number {
    return this._count - this._tail.length;
  }

  /** O(log_32 n): the leaf array holding `index`. */
  private arrayFor(index: number): (VectorNode<T> | T | null)[] {
    if (index >= this.tailOffset()) {
      return this._tail;
    }
    let node: VectorNode<T> = this._root;
    for (let level = this._shift; level > 0; level -= BRANCH_BITS) {
      node = node.array[(index >>> level) & BRANCH_MASK] as VectorNode<T>;
    }
    return node.array;
  }

  /** O(log_32 n): the value at `index`, or undefined when out of range. */
  get(index: number): T | undefined {
    assertInteger(index, "index");
    if (index < 0 || index >= this._count) {
      return undefined;
    }
    return this.arrayFor(index)[index & BRANCH_MASK] as T;
  }

  /** O(log_32 n): a new vector with `index` replaced; throws RangeError when out of range. */
  set(index: number, value: T): PersistentVector<T> {
    assertInteger(index, "index");
    assertDefined(value, "value");
    if (index < 0 || index >= this._count) {
      throw new RangeError("index is out of range");
    }
    if (index >= this.tailOffset()) {
      const tail = this._tail.slice();
      tail[index & BRANCH_MASK] = value;
      return new PersistentVector<T>(
        this._count,
        this._shift,
        this._root,
        tail,
      );
    }
    return new PersistentVector<T>(
      this._count,
      this._shift,
      this.setNode(this._root, this._shift, index, value),
      this._tail,
    );
  }

  /** O(log_32 n): copies the root-to-leaf path, replacing one slot. */
  private setNode(
    node: VectorNode<T>,
    level: number,
    index: number,
    value: T,
  ): VectorNode<T> {
    const array = node.array.slice();
    const subindex = (index >>> level) & BRANCH_MASK;
    if (level === 0) {
      array[subindex] = value;
      return new VectorNode<T>(array);
    }
    array[subindex] = this.setNode(
      array[subindex] as VectorNode<T>,
      level - BRANCH_BITS,
      index,
      value,
    );
    return new VectorNode<T>(array);
  }

  /** O(log_32 n): returns a new vector with `value` at the end. */
  push(value: T): PersistentVector<T> {
    assertDefined(value, "value");
    if (this._count - this.tailOffset() < BRANCH_WIDTH) {
      const tail = this._tail.slice();
      tail.push(value);
      return new PersistentVector<T>(
        this._count + 1,
        this._shift,
        this._root,
        tail,
      );
    }
    const tailNode = new VectorNode<T>(this._tail.slice());
    let root: VectorNode<T>;
    let shift = this._shift;
    if ((this._count >>> BRANCH_BITS) > (1 << this._shift)) {
      root = new VectorNode<T>();
      root.array[0] = this._root;
      root.array[1] = newPath(this._shift, tailNode);
      shift += BRANCH_BITS;
    } else {
      root = pushTail(this._count, this._shift, this._root, tailNode);
    }
    return new PersistentVector<T>(this._count + 1, shift, root, [value]);
  }

  /** O(log_32 n): returns a new vector without its last value; empty stays itself. */
  pop(): PersistentVector<T> {
    if (this._count === 0) {
      return this;
    }
    if (this._count === 1) {
      return PersistentVector.empty<T>();
    }
    if (this._tail.length > 1) {
      return new PersistentVector<T>(
        this._count - 1,
        this._shift,
        this._root,
        this._tail.slice(0, -1),
      );
    }
    const tail = this.arrayFor(this._count - 2) as T[];
    let root = popTail(this._count, this._shift, this._root);
    let shift = this._shift;
    if (root === null) {
      root = new VectorNode<T>();
    }
    if (
      shift > BRANCH_BITS &&
      (root.array[1] === null || root.array[1] === undefined)
    ) {
      root = root.array[0] as VectorNode<T>;
      shift -= BRANCH_BITS;
    }
    return new PersistentVector<T>(this._count - 1, shift, root, tail);
  }

  /** O(n): index order, copying each trie leaf and then the tail. */
  toArray(): T[] {
    const values: T[] = [];
    const tailOffset = this.tailOffset();
    for (let index = 0; index < tailOffset; index += BRANCH_WIDTH) {
      const leaf = this.arrayFor(index) as T[];
      for (let slot = 0; slot < BRANCH_WIDTH; slot++) {
        values.push(leaf[slot] as T);
      }
    }
    for (const value of this._tail) {
      values.push(value);
    }
    return values;
  }

  /** O(n) snapshot; the vector is immutable. */
  [Symbol.iterator](): IterableIterator<T> {
    return this.toArray()[Symbol.iterator]();
  }

  /**
   * O(n): checks the tail length, every trie leaf, full leaves, the tree/tail
   * boundary, and the cached count.
   */
  validate(): true | string {
    if (!Number.isSafeInteger(this._count) || this._count < 0) {
      return "count is not a non-negative integer";
    }
    if (this._count === 0) {
      if (this._tail.length !== 0) {
        return "empty vector has a tail";
      }
      const leaves: T[][] = [];
      const status = collectLeaves(this._root, this._shift, leaves);
      if (status !== true) {
        return status;
      }
      return leaves.length === 0 ? true : "empty vector has tree leaves";
    }
    const expectedTail = ((this._count - 1) % BRANCH_WIDTH) + 1;
    if (this._tail.length !== expectedTail) {
      return `tail length ${this._tail.length} does not match ${expectedTail}`;
    }
    for (const value of this._tail) {
      if (value === undefined) {
        return "tail contains an undefined value";
      }
    }
    const tailOffset = this._count - this._tail.length;
    const leaves: T[][] = [];
    const status = collectLeaves(this._root, this._shift, leaves);
    if (status !== true) {
      return status;
    }
    let treeCount = 0;
    for (const leaf of leaves) {
      if (leaf.length !== BRANCH_WIDTH) {
        return "tree contains a non-full leaf";
      }
      treeCount += leaf.length;
    }
    if (treeCount !== tailOffset) {
      return `tree holds ${treeCount} values but the tail starts at ${tailOffset}`;
    }
    return true;
  }

  /** O(n): `{ type, version, values }` in index order. */
  serialize(): string {
    return serializeRecord("PersistentVector", { values: this.toArray() });
  }

  /** O(1): immutable structures have no mutable clear. */
  clear(): void {
    throw new UnsupportedError("PersistentVector is immutable");
  }
}
