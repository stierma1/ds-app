import {
  assertInRange,
  assertInteger,
  parseSerialized,
  readArray,
  readInteger,
  serializeRecord,
} from "../core/index.ts";
import { RankSelectBitVector } from "./bit-vector.ts";
import {
  inputFromChildren,
  inputFromGeneralTree,
  inputFromParentArray,
} from "./tree-input.ts";
import type { TreeInput } from "./tree-input.ts";
import type { GeneralTree } from "../trees/types.ts";
import type { SuccinctTree } from "./types.ts";

const BLOCK_SHIFT = 8;
const BLOCK_SIZE = 1 << BLOCK_SHIFT;
const BLOCK_MASK = BLOCK_SIZE - 1;
const POSITIVE_INFINITY = 0x7fff_ffff;
const NEGATIVE_INFINITY = -0x8000_0000;

/**
 * Succinct ordinal tree encoded as balanced parentheses: a depth-first walk writes
 * `(` on entry and `)` on exit, so node `v` is the `v`-th opening parenthesis in
 * preorder. A rank/select bit vector answers `depth` and node lookups in O(1); a
 * block min/max directory with a segment tree answers matching-parenthesis and
 * range-minimum queries in O(log n) (the documented "simple" variant).
 *
 * Space is 2n bits for the parentheses plus O((n / 256) log n) bits of directory,
 * reported by {@link bitSize}. `degree` walks the child chain and is O(deg(v)).
 */
export class BalancedParenthesesTree implements SuccinctTree {
  private readonly _size: number;
  private readonly _bits: RankSelectBitVector;
  private readonly _blockCount: number;
  private readonly _blockPrefix: Int32Array;
  private readonly _blockMin: Int32Array;
  private readonly _blockMax: Int32Array;
  private readonly _treePow: number;
  private readonly _treeMin: Int32Array;
  private readonly _treeMax: Int32Array;

  private constructor(bits: ArrayLike<number> | Iterable<number>) {
    this._bits = RankSelectBitVector.fromBits(bits);
    if (this._bits.length % 2 !== 0) {
      throw new RangeError("balanced parentheses must have even length");
    }
    this._size = this._bits.length / 2;
    const positions = this._bits.length + 1;
    this._blockCount = Math.ceil(positions / BLOCK_SIZE);
    this._blockPrefix = new Int32Array(this._blockCount);
    this._blockMin = new Int32Array(this._blockCount);
    this._blockMax = new Int32Array(this._blockCount);
    let excess = 0;
    for (let position = 0; position < positions; position++) {
      const block = position >>> BLOCK_SHIFT;
      if ((position & BLOCK_MASK) === 0) {
        this._blockPrefix[block] = excess;
        this._blockMin[block] = excess;
        this._blockMax[block] = excess;
      }
      if (excess < (this._blockMin[block] as number)) {
        this._blockMin[block] = excess;
      }
      if (excess > (this._blockMax[block] as number)) {
        this._blockMax[block] = excess;
      }
      if (position < this._bits.length) {
        excess += this._bits.get(position) === 1 ? 1 : -1;
      }
    }
    let pow = 1;
    while (pow < this._blockCount) {
      pow <<= 1;
    }
    this._treePow = pow;
    this._treeMin = new Int32Array(pow * 2).fill(POSITIVE_INFINITY);
    this._treeMax = new Int32Array(pow * 2).fill(NEGATIVE_INFINITY);
    for (let block = 0; block < this._blockCount; block++) {
      this._treeMin[pow + block] = this._blockMin[block] as number;
      this._treeMax[pow + block] = this._blockMax[block] as number;
    }
    for (let node = pow - 1; node >= 1; node--) {
      this._treeMin[node] = Math.min(
        this._treeMin[node * 2] as number,
        this._treeMin[node * 2 + 1] as number,
      );
      this._treeMax[node] = Math.max(
        this._treeMax[node * 2] as number,
        this._treeMax[node * 2 + 1] as number,
      );
    }
  }

  /** O(n): builds the tree from a validated parent array (`-1` marks the root). */
  static fromParentArray(parents: ArrayLike<number>): BalancedParenthesesTree {
    return BalancedParenthesesTree.fromInput(inputFromParentArray(parents));
  }

  /** O(n): builds the tree from an adjacency list of children. */
  static fromChildren(
    children: readonly (readonly number[])[],
  ): BalancedParenthesesTree {
    return BalancedParenthesesTree.fromInput(inputFromChildren(children));
  }

  /** O(n): builds the tree from a Part 2 `GeneralTree`. */
  static fromGeneralTree(tree: GeneralTree<unknown>): BalancedParenthesesTree {
    return BalancedParenthesesTree.fromInput(inputFromGeneralTree(tree));
  }

  /** O(n): builds directly from a balanced-parentheses bit sequence. */
  static fromBits(bits: ArrayLike<number> | Iterable<number>): BalancedParenthesesTree {
    const tree = new BalancedParenthesesTree(bits);
    if (tree._bits.ones !== tree._size || tree._bits.zeros !== tree._size) {
      throw new RangeError("parentheses are not balanced");
    }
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

  /** O(1): the root handle (0, or 0 for the empty tree). */
  get root(): number {
    return 0;
  }

  /** O(1): parentheses plus the rank/select and min/max directories. */
  get bitSize(): number {
    return (
      this._bits.bitSize +
      this._blockPrefix.length * 32 +
      this._blockMin.length * 32 +
      this._blockMax.length * 32 +
      this._treeMin.length * 32 +
      this._treeMax.length * 32
    );
  }

  /** O(1): parent of `v`, or `undefined` for the root. */
  parent(v: number): number | undefined {
    const open = this.openOf(v);
    if (open === 0) {
      return undefined;
    }
    const parentOpen = this.findPreviousExcess(
      open,
      this.excessAt(open) - 1,
    );
    return parentOpen < 0 ? undefined : this.nodeAtOpen(parentOpen);
  }

  /** O(1): first child of `v`, or `undefined`. */
  firstChild(v: number): number | undefined {
    const open = this.openOf(v);
    const position = open + 1;
    if (position < this._bits.length && this._bits.get(position) === 1) {
      return this.nodeAtOpen(position);
    }
    return undefined;
  }

  /** O(1): next sibling of `v`, or `undefined`. */
  nextSibling(v: number): number | undefined {
    const open = this.openOf(v);
    const close = this.findClose(open);
    if (close < 0) {
      return undefined;
    }
    const position = close + 1;
    if (position < this._bits.length && this._bits.get(position) === 1) {
      return this.nodeAtOpen(position);
    }
    return undefined;
  }

  /** O(deg(v)): number of children by walking the sibling chain. */
  degree(v: number): number {
    let count = 0;
    let child = this.firstChild(v);
    while (child !== undefined) {
      count++;
      child = this.nextSibling(child);
    }
    return count;
  }

  /** O(1): depth of `v` from the prefix excess at its opening parenthesis. */
  depth(v: number): number {
    const open = this.openOf(v);
    return 2 * this._bits.rank(open, 1) - open;
  }

  /** O(log n): number of nodes in the subtree rooted at `v`. */
  subtreeSize(v: number): number {
    const open = this.openOf(v);
    const close = this.findClose(open);
    if (close < 0) {
      throw new RangeError("node has no matching close parenthesis");
    }
    return ((close - open + 1) >> 1);
  }

  /** O(log n): lowest common ancestor of `a` and `b`. */
  lca(a: number, b: number): number {
    if (a === b) {
      this.openOf(a);
      return a;
    }
    let openA = this.openOf(a);
    let openB = this.openOf(b);
    if (openA > openB) {
      const swap = openA;
      openA = openB;
      openB = swap;
    }
    const position = this.rangeMinimumPosition(openA + 1, openB);
    let node: number;
    if (this._bits.get(position) === 1) {
      node = this.nodeAtOpen(position);
    } else {
      const matching = this.findOpen(position);
      node = matching < 0 ? 0 : this.nodeAtOpen(matching);
    }
    const ancestor = this.parent(node);
    return ancestor === undefined ? node : ancestor;
  }

  /** O(n): validates the parentheses, the rank/select vector, and every directory. */
  validate(): true | string {
    const length = this._bits.length;
    if (length !== this._size * 2) {
      return "parentheses length does not match the node count";
    }
    const bitsStatus = this._bits.validate();
    if (bitsStatus !== true) {
      return `bit vector: ${bitsStatus}`;
    }
    if (this._bits.ones !== this._size || this._bits.zeros !== this._size) {
      return "parentheses are not balanced";
    }
    let excess = 0;
    for (let position = 0; position < length; position++) {
      if (excess < 0) {
        return "parentheses have a negative prefix excess";
      }
      excess += this._bits.get(position) === 1 ? 1 : -1;
    }
    if (excess !== 0) {
      return "parentheses are unbalanced";
    }
    const blockCount = Math.ceil((length + 1) / BLOCK_SIZE);
    if (this._blockCount !== blockCount) {
      return "block directory has the wrong length";
    }
    const prefix = new Int32Array(blockCount);
    const minima = new Int32Array(blockCount);
    const maxima = new Int32Array(blockCount);
    let running = 0;
    for (let position = 0; position <= length; position++) {
      const block = position >>> BLOCK_SHIFT;
      if ((position & BLOCK_MASK) === 0) {
        prefix[block] = running;
        minima[block] = running;
        maxima[block] = running;
      }
      if (running < (minima[block] as number)) {
        minima[block] = running;
      }
      if (running > (maxima[block] as number)) {
        maxima[block] = running;
      }
      if (position < length) {
        running += this._bits.get(position) === 1 ? 1 : -1;
      }
    }
    for (let block = 0; block < blockCount; block++) {
      if ((this._blockPrefix[block] as number) !== (prefix[block] as number)) {
        return "a block prefix is stale";
      }
      if ((this._blockMin[block] as number) !== (minima[block] as number)) {
        return "a block minimum is stale";
      }
      if ((this._blockMax[block] as number) !== (maxima[block] as number)) {
        return "a block maximum is stale";
      }
    }
    let pow = 1;
    while (pow < blockCount) {
      pow <<= 1;
    }
    if (this._treePow !== pow) {
      return "the min-max segment tree has the wrong size";
    }
    for (let block = 0; block < blockCount; block++) {
      if ((this._treeMin[pow + block] as number) !== (minima[block] as number)) {
        return "a min-max leaf is stale";
      }
      if ((this._treeMax[pow + block] as number) !== (maxima[block] as number)) {
        return "a max-min leaf is stale";
      }
    }
    for (let block = blockCount; block < pow; block++) {
      if (
        (this._treeMin[pow + block] as number) !== POSITIVE_INFINITY ||
        (this._treeMax[pow + block] as number) !== NEGATIVE_INFINITY
      ) {
        return "a padding min-max leaf is stale";
      }
    }
    for (let node = pow - 1; node >= 1; node--) {
      const expectedMin = Math.min(
        this._treeMin[node * 2] as number,
        this._treeMin[node * 2 + 1] as number,
      );
      if ((this._treeMin[node] as number) !== expectedMin) {
        return "a min-max tree minimum is stale";
      }
      const expectedMax = Math.max(
        this._treeMax[node * 2] as number,
        this._treeMax[node * 2 + 1] as number,
      );
      if ((this._treeMax[node] as number) !== expectedMax) {
        return "a min-max tree maximum is stale";
      }
    }
    for (let node = 0; node < this._size; node++) {
      const open = this._bits.select(node, 1) as number;
      const close = this.findClose(open);
      if (close < open || close >= length) {
        return `node ${node} has no matching close parenthesis`;
      }
    }
    return true;
  }

  /** O(n): serializes the parentheses. */
  serialize(): string {
    return serializeRecord("BalancedParenthesesTree", {
      bits: this._bits.toArray(),
    });
  }

  /** O(n): rebuilds the tree from a serialized parentheses sequence. */
  static deserialize(json: unknown): BalancedParenthesesTree {
    const record = parseSerialized(json, "BalancedParenthesesTree");
    const raw = readArray(record, "bits");
    const bits = new Array<number>(raw.length);
    for (let index = 0; index < raw.length; index++) {
      bits[index] = readInteger({ bits: raw[index] }, "bits");
    }
    return BalancedParenthesesTree.fromBits(bits);
  }

  private static fromInput(input: TreeInput): BalancedParenthesesTree {
    if (input.size === 0 || input.root < 0) {
      return new BalancedParenthesesTree([]);
    }
    const bits: number[] = [];
    const stack: Array<{ node: number; exit: boolean }> = [
      { node: input.root, exit: false },
    ];
    while (stack.length > 0) {
      const event = stack.pop() as { node: number; exit: boolean };
      if (event.exit) {
        bits.push(0);
        continue;
      }
      bits.push(1);
      stack.push({ node: event.node, exit: true });
      const children = input.children[event.node] as number[];
      for (let index = children.length - 1; index >= 0; index--) {
        stack.push({ node: children[index] as number, exit: false });
      }
    }
    return new BalancedParenthesesTree(bits);
  }

  private openOf(v: number): number {
    assertInteger(v, "v");
    assertInRange(v, 0, this._size - 1, "v");
    return this._bits.select(v, 1) as number;
  }

  private nodeAtOpen(position: number): number {
    return this._bits.rank(position, 1);
  }

  private excessAt(position: number): number {
    return 2 * this._bits.rank(position, 1) - position;
  }

  private findClose(open: number): number {
    const target = this.excessAt(open);
    const block = open >>> BLOCK_SHIFT;
    const limit = this._bits.length + 1;
    const blockEnd = Math.min((block + 1) << BLOCK_SHIFT, limit);
    for (let position = open + 1; position < blockEnd; position++) {
      if (this.excessAt(position) === target) {
        return position - 1;
      }
    }
    let next = this.firstBlockWithMinAtMost(block + 1, target);
    while (next >= 0) {
      const start = next << BLOCK_SHIFT;
      const end = Math.min(start + BLOCK_SIZE, limit);
      for (let position = start; position < end; position++) {
        if (this.excessAt(position) === target) {
          return position - 1;
        }
      }
      next = this.firstBlockWithMinAtMost(next + 1, target);
    }
    return -1;
  }

  private findOpen(close: number): number {
    return this.findPreviousExcess(close, this.excessAt(close) - 1);
  }

  private findPreviousExcess(before: number, target: number): number {
    const block = before >>> BLOCK_SHIFT;
    const start = block << BLOCK_SHIFT;
    for (let position = before - 1; position >= start; position--) {
      if (this.excessAt(position) === target) {
        return position;
      }
    }
    let previous = this.lastBlockWithMaxAtLeast(block - 1, target);
    while (previous >= 0) {
      const begin = previous << BLOCK_SHIFT;
      const end = Math.min(begin + BLOCK_SIZE, this._bits.length + 1);
      for (let position = end - 1; position >= begin; position--) {
        if (this.excessAt(position) === target) {
          return position;
        }
      }
      previous = this.lastBlockWithMaxAtLeast(previous - 1, target);
    }
    return -1;
  }

  private rangeMinimumPosition(low: number, high: number): number {
    let best = this.excessAt(low);
    let bestPosition = low;
    const lowBlock = low >>> BLOCK_SHIFT;
    const highBlock = high >>> BLOCK_SHIFT;
    if (lowBlock === highBlock) {
      for (let position = low + 1; position <= high; position++) {
        const value = this.excessAt(position);
        if (value < best) {
          best = value;
          bestPosition = position;
        }
      }
      return bestPosition;
    }
    const lowEnd = Math.min((lowBlock + 1) << BLOCK_SHIFT, this._bits.length + 1);
    for (let position = low + 1; position < lowEnd; position++) {
      const value = this.excessAt(position);
      if (value < best) {
        best = value;
        bestPosition = position;
      }
    }
    const highStart = highBlock << BLOCK_SHIFT;
    for (let position = highStart; position <= high; position++) {
      const value = this.excessAt(position);
      if (value < best) {
        best = value;
        bestPosition = position;
      }
    }
    if (lowBlock + 1 <= highBlock - 1) {
      const minimum = this.rangeMinimumBlocks(lowBlock + 1, highBlock - 1);
      if (minimum < best) {
        const block = this.firstBlockWithMinAtMost(lowBlock + 1, minimum);
        if (block >= 0 && block < highBlock) {
          const start = block << BLOCK_SHIFT;
          const end = Math.min(start + BLOCK_SIZE, this._bits.length + 1);
          for (let position = start; position < end; position++) {
            const value = this.excessAt(position);
            if (value < best) {
              best = value;
              bestPosition = position;
            }
          }
        }
      }
    }
    return bestPosition;
  }

  private firstBlockWithMinAtMost(start: number, target: number): number {
    if (start >= this._blockCount) {
      return -1;
    }
    return this.searchFirstMin(1, 0, this._treePow, start, target);
  }

  private searchFirstMin(
    node: number,
    left: number,
    right: number,
    queryLeft: number,
    target: number,
  ): number {
    if (right <= queryLeft || (this._treeMin[node] as number) > target) {
      return -1;
    }
    if (right - left === 1) {
      return left < this._blockCount ? left : -1;
    }
    const middle = (left + right) >>> 1;
    const found = this.searchFirstMin(
      node * 2,
      left,
      middle,
      queryLeft,
      target,
    );
    if (found >= 0) {
      return found;
    }
    return this.searchFirstMin(node * 2 + 1, middle, right, queryLeft, target);
  }

  private lastBlockWithMaxAtLeast(end: number, target: number): number {
    if (end < 0) {
      return -1;
    }
    return this.searchLastMax(1, 0, this._treePow, end + 1, target);
  }

  private searchLastMax(
    node: number,
    left: number,
    right: number,
    queryEnd: number,
    target: number,
  ): number {
    if (
      left >= queryEnd ||
      (this._treeMax[node] as number) < target ||
      (this._treeMin[node] as number) > target
    ) {
      return -1;
    }
    if (right - left === 1) {
      return left < this._blockCount ? left : -1;
    }
    const middle = (left + right) >>> 1;
    const found = this.searchLastMax(
      node * 2 + 1,
      middle,
      right,
      queryEnd,
      target,
    );
    if (found >= 0) {
      return found;
    }
    return this.searchLastMax(node * 2, left, middle, queryEnd, target);
  }

  private rangeMinimumBlocks(low: number, high: number): number {
    let result = POSITIVE_INFINITY;
    let left = low + this._treePow;
    let right = high + this._treePow + 1;
    while (left < right) {
      if ((left & 1) === 1) {
        result = Math.min(result, this._treeMin[left] as number);
        left++;
      }
      if ((right & 1) === 1) {
        right--;
        result = Math.min(result, this._treeMin[right] as number);
      }
      left >>>= 1;
      right >>>= 1;
    }
    return result;
  }
}
