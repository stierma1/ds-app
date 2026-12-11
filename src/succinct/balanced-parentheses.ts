import {
  assertInRange,
  assertInteger,
  parseSerialized,
  readArray,
  readInteger,
  serializeRecord,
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

/** Excess positions per directory block. */
const BLOCK_SHIFT = 10;
const BLOCK_SIZE = 1 << BLOCK_SHIFT;
const POSITIVE_INFINITY = 0x7fff_ffff;

/**
 * Per-byte excess tables for scanning eight parentheses at a time (bit `j` of the byte
 * is the parenthesis at offset `j`; 1 is `(`, 0 is `)`):
 * - `BYTE_DELTA[x]`: total excess change over the byte;
 * - `BYTE_FORWARD_MIN[x]`: minimum excess change after 1..8 parentheses;
 * - `BYTE_BACKWARD_MIN[x]`: minimum of `E[start + j] - E[start + 8]` for `j` in 0..7.
 */
const BYTE_DELTA = new Int8Array(256);
const BYTE_FORWARD_MIN = new Int8Array(256);
const BYTE_BACKWARD_MIN = new Int8Array(256);
for (let byte = 0; byte < 256; byte++) {
  let excess = 0;
  let minimum = 8;
  const prefix: number[] = [0];
  for (let bit = 0; bit < 8; bit++) {
    excess += (byte >>> bit) & 1 ? 1 : -1;
    prefix.push(excess);
    minimum = Math.min(minimum, excess);
  }
  BYTE_DELTA[byte] = excess;
  BYTE_FORWARD_MIN[byte] = minimum;
  let backward = 8;
  for (let offset = 0; offset < 8; offset++) {
    backward = Math.min(backward, (prefix[offset] as number) - excess);
  }
  BYTE_BACKWARD_MIN[byte] = backward;
}

/**
 * Succinct ordinal tree encoded as balanced parentheses: a depth-first walk writes
 * `(` (bit 1) on entry and `)` (bit 0) on exit, so node `v` is the `v`-th opening
 * parenthesis in preorder. A rank/select bit vector answers `depth` and node lookups;
 * a min-only range min-max directory (the minimum excess of each 1024-position block,
 * in a segment tree) plus byte-at-a-time in-block scans answers matching-parenthesis
 * and range-minimum queries in O(log n). This is the documented "simple" variant.
 *
 * - `depth`, `firstChild` are O(1); `parent`, `nextSibling`, `subtreeSize`, `lca` are
 *   O(log n); `degree` walks the child chain and is O(deg(v) log n).
 * - Space is `2n + o(n)` bits: the parentheses, the bit vector's directories, and
 *   at most four 32-bit minima per 1024 positions, reported by {@link bitSize}.
 */
export class BalancedParenthesesTree implements SuccinctTree {
  private readonly _size: number;
  private readonly _bits: RankSelectBitVector;
  private readonly _blockCount: number;
  private readonly _treePow: number;
  private readonly _treeMin: Int32Array;

  private constructor(bits: ArrayLike<number> | Iterable<number>) {
    this._bits = RankSelectBitVector.fromBits(bits);
    if (this._bits.length % 2 !== 0) {
      throw new RangeError("balanced parentheses must have even length");
    }
    this._size = this._bits.length / 2;
    const directory = this.buildDirectory();
    this._blockCount = directory.blockCount;
    this._treePow = directory.pow;
    this._treeMin = directory.tree;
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

  /** O(1): the root handle, always 0 (the empty tree has no valid handles). */
  get root(): number {
    return 0;
  }

  /** O(1): parentheses plus the rank/select directory and the block-minimum tree. */
  get bitSize(): number {
    return this._bits.bitSize + this._treeMin.length * 32;
  }

  /** O(log n): parent of `v`, or `undefined` for the root. */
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
    if (position < this._bits.length && this.bitAt(position) === 1) {
      return this.nodeAtOpen(position);
    }
    return undefined;
  }

  /** O(log n): next sibling of `v`, or `undefined`. */
  nextSibling(v: number): number | undefined {
    const open = this.openOf(v);
    const close = this.findClose(open);
    if (close < 0) {
      return undefined;
    }
    const position = close + 1;
    if (position < this._bits.length && this.bitAt(position) === 1) {
      return this.nodeAtOpen(position);
    }
    return undefined;
  }

  /** O(deg(v) log n): number of children by walking the sibling chain. */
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
    return this.excessAt(this.openOf(v));
  }

  /** O(log n): number of nodes in the subtree rooted at `v`. */
  subtreeSize(v: number): number {
    const open = this.openOf(v);
    const close = this.findClose(open);
    if (close < 0) {
      throw new Error("node has no matching close parenthesis");
    }
    return (close - open + 1) >> 1;
  }

  /**
   * O(log n): lowest common ancestor of `a` and `b`. With `open(a) < open(b)`, every
   * minimum of the excess over `(open(a), open(b)]` sits at the opening parenthesis of
   * a child of the answer, so the answer is that child's parent.
   */
  lca(a: number, b: number): number {
    let openA = this.openOf(a);
    let openB = this.openOf(b);
    if (openA === openB) {
      return a;
    }
    if (openA > openB) {
      const swap = openA;
      openA = openB;
      openB = swap;
    }
    const position = this.rangeMinimumPosition(openA + 1, openB);
    const node = this.bitAt(position) === 1
      ? this.nodeAtOpen(position)
      : this.nodeAtOpen(this.findOpen(position));
    const ancestor = this.parent(node);
    return ancestor === undefined ? node : ancestor;
  }

  /**
   * O(n): validates the bit vector, checks that the parentheses form exactly one tree
   * (non-negative excess everywhere, zero only before the first and after the last
   * parenthesis), and recomputes the block-minimum directory.
   */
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
      if (excess === 0 && position > 0) {
        return "parentheses encode a forest, not a single tree";
      }
      excess += this.bitAt(position) === 1 ? 1 : -1;
    }
    if (excess !== 0) {
      return "parentheses are unbalanced";
    }
    const expected = this.buildDirectory();
    if (this._blockCount !== expected.blockCount) {
      return "block directory has the wrong length";
    }
    if (this._treePow !== expected.pow || this._treeMin.length !== expected.tree.length) {
      return "the block-minimum tree has the wrong size";
    }
    for (let node = 1; node < expected.tree.length; node++) {
      if ((this._treeMin[node] as number) !== (expected.tree[node] as number)) {
        return node >= expected.pow
          ? "a block minimum is stale"
          : "a block-minimum tree node is stale";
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

  /** O(n): rebuilds the tree; an invalid parentheses payload throws `TypeError`. */
  static deserialize(json: unknown): BalancedParenthesesTree {
    const record = parseSerialized(json, "BalancedParenthesesTree");
    const raw = readArray(record, "bits");
    const bits = new Array<number>(raw.length);
    for (let index = 0; index < raw.length; index++) {
      bits[index] = readInteger({ bits: raw[index] }, "bits");
    }
    return rebuildFromPayload(() => BalancedParenthesesTree.fromBits(bits));
  }

  private static fromInput(input: TreeInput): BalancedParenthesesTree {
    if (input.size === 0 || input.root < 0) {
      return new BalancedParenthesesTree([]);
    }
    const bits = new Uint8Array(input.size * 2);
    let cursor = 0;
    const stack: Array<{ node: number; exit: boolean }> = [
      { node: input.root, exit: false },
    ];
    while (stack.length > 0) {
      const event = stack.pop() as { node: number; exit: boolean };
      if (event.exit) {
        cursor++;
        continue;
      }
      bits[cursor++] = 1;
      stack.push({ node: event.node, exit: true });
      const children = input.children[event.node] as number[];
      for (let index = children.length - 1; index >= 0; index--) {
        stack.push({ node: children[index] as number, exit: false });
      }
    }
    return new BalancedParenthesesTree(bits);
  }

  /** O(n): block minima of the excess and a power-of-two segment tree over them. */
  private buildDirectory(): { blockCount: number; pow: number; tree: Int32Array } {
    const positions = this._bits.length + 1;
    const blockCount = Math.ceil(positions / BLOCK_SIZE);
    let pow = 1;
    while (pow < blockCount) {
      pow *= 2;
    }
    const tree = new Int32Array(pow * 2).fill(POSITIVE_INFINITY);
    let excess = 0;
    let minimum = POSITIVE_INFINITY;
    for (let position = 0; position < positions; position++) {
      if (excess < minimum) {
        minimum = excess;
      }
      if (position + 1 === positions || ((position + 1) & (BLOCK_SIZE - 1)) === 0) {
        tree[pow + (position >>> BLOCK_SHIFT)] = minimum;
        minimum = POSITIVE_INFINITY;
      }
      if (position < this._bits.length) {
        excess += this.bitAt(position) === 1 ? 1 : -1;
      }
    }
    for (let node = pow - 1; node >= 1; node--) {
      tree[node] = Math.min(tree[node * 2] as number, tree[node * 2 + 1] as number);
    }
    return { blockCount, pow, tree };
  }

  private openOf(v: number): number {
    assertInteger(v, "v");
    assertInRange(v, 0, this._size - 1, "v");
    return this._bits.select(v, 1) as number;
  }

  private nodeAtOpen(position: number): number {
    return this._bits.rank(position, 1);
  }

  /** Excess before `position`: opens minus closes in `[0, position)`. */
  private excessAt(position: number): number {
    return 2 * this._bits.rank(position, 1) - position;
  }

  private bitAt(position: number): number {
    return (this._bits.word(position >>> 5) >>> (position & 31)) & 1;
  }

  /** Eight parentheses starting at a byte-aligned position (`position + 8 <= length`). */
  private byteAt(position: number): number {
    return (this._bits.word(position >>> 5) >>> (position & 31)) & 0xff;
  }

  /**
   * First position `q` in `[start, limit)` with `E[q] <= target`, given `E[start] =
   * excess`, or -1. Skips whole bytes whose minimum stays above `target`.
   */
  private scanForward(start: number, limit: number, excess: number, target: number): number {
    const length = this._bits.length;
    let position = start;
    let current = excess;
    while (position < limit) {
      if (current <= target) {
        return position;
      }
      if (position >= length) {
        return -1;
      }
      if ((position & 7) === 0 && position + 8 < limit) {
        const byte = this.byteAt(position);
        if (current + (BYTE_FORWARD_MIN[byte] as number) > target) {
          current += BYTE_DELTA[byte] as number;
          position += 8;
          continue;
        }
      }
      current += this.bitAt(position) === 1 ? 1 : -1;
      position++;
    }
    return -1;
  }

  /**
   * Last position `q` in `[floor, start]` with `E[q] <= target`, scanning down from
   * `start` with `E[start] = excess`, or -1.
   */
  private scanBackward(start: number, floor: number, excess: number, target: number): number {
    let position = start;
    let current = excess;
    while (position >= floor) {
      if (current <= target) {
        return position;
      }
      if (position === 0) {
        return -1;
      }
      if ((position & 7) === 0 && position - 8 >= floor) {
        const byte = this.byteAt(position - 8);
        if (current + (BYTE_BACKWARD_MIN[byte] as number) > target) {
          current -= BYTE_DELTA[byte] as number;
          position -= 8;
          continue;
        }
      }
      current -= this.bitAt(position - 1) === 1 ? 1 : -1;
      position--;
    }
    return -1;
  }

  /** Matching `)` of the `(` at `open`, or -1. O(log n). */
  private findClose(open: number): number {
    const target = this.excessAt(open);
    const limit = this._bits.length + 1;
    const start = open + 1;
    const block = start >>> BLOCK_SHIFT;
    const blockEnd = Math.min((block + 1) << BLOCK_SHIFT, limit);
    const found = this.scanForward(start, blockEnd, target + 1, target);
    if (found >= 0) {
      return found - 1;
    }
    const next = this.firstBlockWithMinAtMost(block + 1, target);
    if (next < 0) {
      return -1;
    }
    const nextStart = next << BLOCK_SHIFT;
    const position = this.scanForward(
      nextStart,
      Math.min(nextStart + BLOCK_SIZE, limit),
      this.excessAt(nextStart),
      target,
    );
    return position < 0 ? -1 : position - 1;
  }

  /** Matching `(` of the `)` at `close`. O(log n). */
  private findOpen(close: number): number {
    return this.findPreviousExcess(close, this.excessAt(close) - 1);
  }

  /**
   * Last position `q < before` with `E[q] = target`, given that every position in
   * `(q, before]` has excess above `target`; -1 when none exists. O(log n).
   */
  private findPreviousExcess(before: number, target: number): number {
    if (before <= 0) {
      return -1;
    }
    const start = before - 1;
    const block = start >>> BLOCK_SHIFT;
    const found = this.scanBackward(
      start,
      block << BLOCK_SHIFT,
      this.excessAt(start),
      target,
    );
    if (found >= 0) {
      return found;
    }
    const previous = this.lastBlockWithMinAtMost(block - 1, target);
    if (previous < 0) {
      return -1;
    }
    const begin = previous << BLOCK_SHIFT;
    const last = Math.min(begin + BLOCK_SIZE, this._bits.length + 1) - 1;
    return this.scanBackward(last, begin, this.excessAt(last), target);
  }

  /** A position of the minimum excess in `[low, high]`. O(log n). */
  private rangeMinimumPosition(low: number, high: number): number {
    const lowBlock = low >>> BLOCK_SHIFT;
    const highBlock = high >>> BLOCK_SHIFT;
    if (lowBlock === highBlock) {
      return this.scanMinimum(low, high + 1, this.excessAt(low))[0];
    }
    let [bestPosition, best] = this.scanMinimum(
      low,
      (lowBlock + 1) << BLOCK_SHIFT,
      this.excessAt(low),
    );
    const highStart = highBlock << BLOCK_SHIFT;
    const [highPosition, highValue] = this.scanMinimum(
      highStart,
      high + 1,
      this.excessAt(highStart),
    );
    if (highValue < best) {
      best = highValue;
      bestPosition = highPosition;
    }
    if (lowBlock + 1 <= highBlock - 1) {
      const minimum = this.rangeMinimumBlocks(lowBlock + 1, highBlock - 1);
      if (minimum < best) {
        const block = this.firstBlockWithMinAtMost(lowBlock + 1, minimum);
        const start = block << BLOCK_SHIFT;
        bestPosition = this.scanForward(
          start,
          start + BLOCK_SIZE,
          this.excessAt(start),
          minimum,
        );
      }
    }
    return bestPosition;
  }

  /** First position of the minimum excess in `[start, limit)`, with `E[start] = excess`. */
  private scanMinimum(start: number, limit: number, excess: number): [number, number] {
    let best = excess;
    let bestPosition = start;
    let position = start;
    let current = excess;
    while (position + 1 < limit) {
      if ((position & 7) === 0 && position + 8 < limit) {
        const byte = this.byteAt(position);
        if (current + (BYTE_FORWARD_MIN[byte] as number) >= best) {
          current += BYTE_DELTA[byte] as number;
          position += 8;
          continue;
        }
      }
      current += this.bitAt(position) === 1 ? 1 : -1;
      position++;
      if (current < best) {
        best = current;
        bestPosition = position;
      }
    }
    return [bestPosition, best];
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
    const found = this.searchFirstMin(node * 2, left, middle, queryLeft, target);
    if (found >= 0) {
      return found;
    }
    return this.searchFirstMin(node * 2 + 1, middle, right, queryLeft, target);
  }

  private lastBlockWithMinAtMost(end: number, target: number): number {
    if (end < 0) {
      return -1;
    }
    return this.searchLastMin(1, 0, this._treePow, end + 1, target);
  }

  private searchLastMin(
    node: number,
    left: number,
    right: number,
    queryEnd: number,
    target: number,
  ): number {
    if (left >= queryEnd || (this._treeMin[node] as number) > target) {
      return -1;
    }
    if (right - left === 1) {
      return left < this._blockCount ? left : -1;
    }
    const middle = (left + right) >>> 1;
    const found = this.searchLastMin(node * 2 + 1, middle, right, queryEnd, target);
    if (found >= 0) {
      return found;
    }
    return this.searchLastMin(node * 2, left, middle, queryEnd, target);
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
