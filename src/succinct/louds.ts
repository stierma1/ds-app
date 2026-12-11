import {
  assertInRange,
  assertInteger,
  parseSerialized,
  readArray,
  readInteger,
  serializeRecord,
  UnsupportedError,
} from "../core/index.ts";
import { RankSelectBitVector } from "./bit-vector.ts";
import { rebuildFromPayload } from "./payload.ts";
import {
  inputFromChildren,
  inputFromGeneralTree,
  inputFromParentArray,
} from "./tree-input.ts";
import type { TreeInput } from "./tree-input.ts";
import type { GeneralTree } from "../trees/types.ts";
import type { SuccinctTree } from "./types.ts";

/**
 * Succinct ordinal tree in level-order unary degree sequence (LOUDS) form. For each
 * node in level order the encoding writes `degree(v)` one bits followed by one zero,
 * so the whole tree takes 2n bits and `parent`, `firstChild`, `nextSibling`, and
 * `degree` are O(1) rank/select queries. Node handles are level-order indices.
 * `subtreeSize` and `lca` are not supported by this encoding.
 */
export class LoudsTree implements SuccinctTree {
  private readonly _size: number;
  private readonly _bits: RankSelectBitVector;

  private constructor(size: number, bits: RankSelectBitVector) {
    this._size = size;
    this._bits = bits;
  }

  /** O(n): builds the tree from a validated parent array (`-1` marks the root). */
  static fromParentArray(parents: ArrayLike<number>): LoudsTree {
    return LoudsTree.fromInput(inputFromParentArray(parents));
  }

  /** O(n): builds the tree from an adjacency list of children. */
  static fromChildren(lists: readonly (readonly number[])[]): LoudsTree {
    return LoudsTree.fromInput(inputFromChildren(lists));
  }

  /** O(n): builds the tree from a Part 2 `GeneralTree`. */
  static fromGeneralTree(tree: GeneralTree<unknown>): LoudsTree {
    return LoudsTree.fromInput(inputFromGeneralTree(tree));
  }

  /** O(n): rebuilds from a serialized LOUDS bit sequence. */
  static fromBits(bits: ArrayLike<number> | Iterable<number>): LoudsTree {
    const vector = RankSelectBitVector.fromBits(bits);
    if (vector.zeros !== vector.ones + 1 && !(vector.zeros === 0 && vector.ones === 0)) {
      throw new RangeError("LOUDS bits must contain one more zero than one");
    }
    const tree = new LoudsTree(vector.zeros, vector);
    const status = tree.validate();
    if (status !== true) {
      throw new RangeError(status);
    }
    return tree;
  }

  /** O(1): number of nodes. */
  get size(): number {
    return this._size;
  }

  /** O(1): the root handle. */
  get root(): number {
    return 0;
  }

  /** O(1): the LOUDS bits plus the rank/select directory. */
  get bitSize(): number {
    return this._bits.bitSize;
  }

  /** O(1): parent of `v`, or `undefined` for the root. */
  parent(v: number): number | undefined {
    assertInteger(v, "v");
    assertInRange(v, 0, this._size - 1, "v");
    if (v === 0) {
      return undefined;
    }
    const one = this._bits.select(v - 1, 1) as number;
    return this._bits.rank(one, 0);
  }

  /** O(1): first child of `v`, or `undefined`. */
  firstChild(v: number): number | undefined {
    assertInteger(v, "v");
    assertInRange(v, 0, this._size - 1, "v");
    if (this.degree(v) === 0) {
      return undefined;
    }
    const start = v === 0
      ? 0
      : (this._bits.select(v - 1, 0) as number) + 1;
    return this._bits.rank(start, 1) + 1;
  }

  /**
   * O(1): next sibling of `v`, or `undefined`. Siblings occupy consecutive one bits of
   * their parent's unary code, so `v + 1` is a sibling exactly when the bit after `v`'s
   * one bit is also a one.
   */
  nextSibling(v: number): number | undefined {
    assertInteger(v, "v");
    assertInRange(v, 0, this._size - 1, "v");
    if (v === 0) {
      return undefined;
    }
    const one = this._bits.select(v - 1, 1) as number;
    return one + 1 < this._bits.length && this._bits.get(one + 1) === 1
      ? v + 1
      : undefined;
  }

  /** O(1): number of children of `v`. */
  degree(v: number): number {
    assertInteger(v, "v");
    assertInRange(v, 0, this._size - 1, "v");
    const zero = this._bits.select(v, 0) as number;
    const start = v === 0
      ? 0
      : (this._bits.select(v - 1, 0) as number) + 1;
    return zero - start;
  }

  /** O(depth(v)): depth by walking parent pointers. */
  depth(v: number): number {
    assertInteger(v, "v");
    assertInRange(v, 0, this._size - 1, "v");
    let depth = 0;
    let current: number | undefined = v;
    while (current !== 0) {
      current = this.parent(current as number);
      depth++;
    }
    return depth;
  }

  /** Not supported: LOUDS has no subtree-size directory. */
  subtreeSize(v: number): number {
    assertInteger(v, "v");
    throw new UnsupportedError("LoudsTree does not support subtreeSize");
  }

  /** Not supported: LOUDS has no range-minimum directory. */
  lca(a: number, b: number): number {
    assertInteger(a, "a");
    assertInteger(b, "b");
    throw new UnsupportedError("LoudsTree does not support lca");
  }

  /** O(n): checks the bit vector, degree sum, and parent/child ranges. */
  validate(): true | string {
    const status = this._bits.validate();
    if (status !== true) {
      return `bit vector: ${status}`;
    }
    if (this._size === 0) {
      return this._bits.length === 0 ? true : "empty tree has bits";
    }
    if (this._bits.length !== Math.max(0, this._size * 2 - 1)) {
      return "LOUDS length does not match the node count";
    }
    if (this._bits.zeros !== this._size) {
      return "LOUDS must contain one zero per node";
    }
    if (this._bits.ones !== Math.max(0, this._size - 1)) {
      return "LOUDS must contain one one per edge";
    }
    let edges = 0;
    for (let node = 0; node < this._size; node++) {
      const degree = this.degree(node);
      edges += degree;
      if (node > 0) {
        const parent = this.parent(node) as number;
        if (parent >= node) {
          return `node ${node} has a parent later in level order`;
        }
        const first = this.firstChild(parent) as number;
        if (node < first || node >= first + this.degree(parent)) {
          return `node ${node} is outside its parent's child range`;
        }
      }
    }
    if (edges !== this._size - 1) {
      return "degree sum does not match the node count";
    }
    return true;
  }

  /** O(n): parent pointers in level order (`-1` for the root). */
  toParentArray(): number[] {
    const parents = new Array<number>(this._size);
    for (let node = 0; node < this._size; node++) {
      parents[node] = node === 0 ? -1 : (this.parent(node) as number);
    }
    return parents;
  }

  /** O(n): serializes the LOUDS bits. */
  serialize(): string {
    return serializeRecord("LoudsTree", {
      bits: this._bits.toArray(),
    });
  }

  /** O(n): rebuilds the tree; an invalid LOUDS payload throws `TypeError`. */
  static deserialize(json: unknown): LoudsTree {
    const record = parseSerialized(json, "LoudsTree");
    const raw = readArray(record, "bits");
    const bits = new Array<number>(raw.length);
    for (let index = 0; index < raw.length; index++) {
      bits[index] = readInteger({ bits: raw[index] }, "bits");
    }
    return rebuildFromPayload(() => LoudsTree.fromBits(bits));
  }

  private static fromInput(input: TreeInput): LoudsTree {
    if (input.size === 0 || input.root < 0) {
      return new LoudsTree(
        0,
        RankSelectBitVector.fromBits([]),
      );
    }
    const order: number[] = [input.root];
    for (let cursor = 0; cursor < order.length; cursor++) {
      const node = order[cursor] as number;
      for (const child of input.children[node] as number[]) {
        order.push(child);
      }
    }
    if (order.length !== input.size) {
      throw new RangeError("tree is not connected to its root");
    }
    const bits: number[] = [];
    for (let index = 0; index < order.length; index++) {
      const degree = (input.children[order[index] as number] as number[]).length;
      for (let child = 0; child < degree; child++) {
        bits.push(1);
      }
      bits.push(0);
    }
    return new LoudsTree(
      input.size,
      RankSelectBitVector.fromBits(bits),
    );
  }
}
