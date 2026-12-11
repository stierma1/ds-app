import {
  assertInRange,
  assertInteger,
  parseSerialized,
  readArray,
  readInteger,
  serializeRecord,
} from "../core/index.ts";
import { RankSelectBitVector } from "./bit-vector.ts";
import { resolveSequence } from "./wavelet-common.ts";
import type { WaveletIndex } from "./types.ts";

const EMPTY_BITS = RankSelectBitVector.fromBits([]);

interface WaveletNode {
  lo: number;
  hi: number;
  count: number;
  bits: RankSelectBitVector;
  left: number;
  right: number;
}

/**
 * Pointer-free wavelet tree over `[0, alphabetSize)`. Each internal node stores one
 * rank/select bit vector that partitions its symbols into the left half (bit 0) and
 * the right half (bit 1); leaves are single symbols. Every query follows one root-to-
 * leaf path, so `access`, `rank`, `select`, `quantile`, and `rangeCount` are
 * O(log σ). Empty branches are pruned.
 */
export class WaveletTree implements WaveletIndex {
  private readonly _length: number;
  private readonly _alphabetSize: number;
  private readonly _nodes: WaveletNode[];
  private readonly _bits: number;

  private constructor(
    length: number,
    alphabetSize: number,
    nodes: WaveletNode[],
  ) {
    this._length = length;
    this._alphabetSize = alphabetSize;
    this._nodes = nodes;
    let bits = 0;
    for (const node of nodes) {
      if (node.bits.length > 0) {
        bits += node.bits.bitSize;
      }
    }
    this._bits = bits;
  }

  /** O(n log σ): builds the tree from `sequence` over `[0, alphabetSize)`. */
  static fromSequence(
    sequence: ArrayLike<number> | Iterable<number>,
    alphabetSize: number,
  ): WaveletTree {
    const values = resolveSequence(sequence, alphabetSize);
    const nodes: WaveletNode[] = [];
    buildNode(nodes, values, 0, alphabetSize);
    return new WaveletTree(values.length, alphabetSize, nodes);
  }

  /** O(1): sequence length. */
  get length(): number {
    return this._length;
  }

  /** O(1): symbol universe size. */
  get alphabetSize(): number {
    return this._alphabetSize;
  }

  /** O(1): every node's bit vector and directory. */
  get bitSize(): number {
    return this._bits;
  }

  /** O(log σ): symbol at position `i`. */
  access(i: number): number {
    assertInteger(i);
    assertInRange(i, 0, this._length - 1);
    let nodeIndex = 0;
    let position = i;
    while (true) {
      const node = this._nodes[nodeIndex] as WaveletNode;
      if (node.hi - node.lo <= 1) {
        return node.lo;
      }
      const bit = node.bits.get(position);
      position = node.bits.rank(position, bit);
      nodeIndex = bit === 0 ? node.left : node.right;
    }
  }

  /** O(log σ): occurrences of `symbol` in `sequence[0, i)`. */
  rank(symbol: number, i: number): number {
    assertInteger(symbol, "symbol");
    assertInteger(i);
    assertInRange(i, 0, this._length);
    if (symbol < 0 || symbol >= this._alphabetSize) {
      return 0;
    }
    let nodeIndex = 0;
    let position = i;
    while (nodeIndex >= 0) {
      const node = this._nodes[nodeIndex] as WaveletNode;
      if (node.hi - node.lo <= 1) {
        return position;
      }
      const middle = (node.lo + node.hi) >>> 1;
      const bit = symbol < middle ? 0 : 1;
      position = node.bits.rank(position, bit);
      nodeIndex = bit === 0 ? node.left : node.right;
    }
    return 0;
  }

  /** O(log σ): position of the `k`-th occurrence (0-based) of `symbol`, or `undefined`. */
  select(symbol: number, k: number): number | undefined {
    assertInteger(symbol, "symbol");
    assertInteger(k, "k");
    if (k < 0) {
      throw new RangeError("k must not be negative");
    }
    if (symbol < 0 || symbol >= this._alphabetSize) {
      return undefined;
    }
    const parentIndices: number[] = [];
    const sides: number[] = [];
    let nodeIndex = 0;
    while (nodeIndex >= 0) {
      const node = this._nodes[nodeIndex] as WaveletNode;
      if (node.hi - node.lo <= 1) {
        break;
      }
      const middle = (node.lo + node.hi) >>> 1;
      const bit = symbol < middle ? 0 : 1;
      parentIndices.push(nodeIndex);
      sides.push(bit);
      nodeIndex = bit === 0 ? node.left : node.right;
    }
    if (nodeIndex < 0) {
      return undefined;
    }
    if (k >= (this._nodes[nodeIndex] as WaveletNode).count) {
      return undefined;
    }
    let position = k;
    for (let index = parentIndices.length - 1; index >= 0; index--) {
      const parent = this._nodes[parentIndices[index] as number] as WaveletNode;
      const side = sides[index] as number;
      const selected = parent.bits.select(position, side as 0 | 1);
      if (selected === undefined) {
        return undefined;
      }
      position = selected;
    }
    return position;
  }

  /** O(log σ): the 0-based `k`-th smallest symbol in `sequence[lo, hi)`. */
  quantile(lo: number, hi: number, k: number): number {
    assertInteger(lo, "lo");
    assertInteger(hi, "hi");
    assertInteger(k, "k");
    if (lo < 0 || hi > this._length || lo >= hi) {
      throw new RangeError("range must satisfy 0 <= lo < hi <= length");
    }
    if (k < 0 || k >= hi - lo) {
      throw new RangeError("k is out of range");
    }
    let nodeIndex = 0;
    let low = lo;
    let high = hi;
    while (true) {
      const node = this._nodes[nodeIndex] as WaveletNode;
      if (node.hi - node.lo <= 1) {
        return node.lo;
      }
      const lowOnes = node.bits.rank(low, 1);
      const highOnes = node.bits.rank(high, 1);
      const lowZeros = low - lowOnes;
      const highZeros = high - highOnes;
      const zeroCount = highZeros - lowZeros;
      if (k < zeroCount) {
        low = lowZeros;
        high = highZeros;
        nodeIndex = node.left;
      } else {
        k -= zeroCount;
        low = lowOnes;
        high = highOnes;
        nodeIndex = node.right;
      }
    }
  }

  /** O(log σ): symbols in the closed range `[minSymbol, maxSymbol]` inside `[lo, hi)`. */
  rangeCount(
    lo: number,
    hi: number,
    minSymbol: number,
    maxSymbol: number,
  ): number {
    assertInteger(lo, "lo");
    assertInteger(hi, "hi");
    assertInteger(minSymbol, "minSymbol");
    assertInteger(maxSymbol, "maxSymbol");
    if (lo < 0 || hi > this._length || lo > hi) {
      throw new RangeError("range must satisfy 0 <= lo <= hi <= length");
    }
    if (minSymbol > maxSymbol) {
      return 0;
    }
    if (maxSymbol < 0 || minSymbol >= this._alphabetSize) {
      return 0;
    }
    const lowSymbol = Math.max(0, minSymbol);
    const highSymbol = Math.min(this._alphabetSize - 1, maxSymbol);
    return this.lessThan(highSymbol + 1, lo, hi, 0) -
      this.lessThan(lowSymbol, lo, hi, 0);
  }

  /** O(n log σ): a fresh copy of the sequence. */
  toArray(): number[] {
    const result = new Array<number>(this._length);
    for (let index = 0; index < this._length; index++) {
      result[index] = this.access(index);
    }
    return result;
  }

  /** O(1): serializes the source sequence for reconstruction. */
  serialize(): string {
    return serializeRecord("WaveletTree", {
      alphabetSize: this._alphabetSize,
      values: this.toArray(),
    });
  }

  /** O(n log σ): rebuilds the tree. */
  static deserialize(json: unknown): WaveletTree {
    const record = parseSerialized(json, "WaveletTree");
    const alphabetSize = readInteger(record, "alphabetSize");
    const raw = readArray(record, "values");
    const values = new Array<number>(raw.length);
    for (let index = 0; index < raw.length; index++) {
      values[index] = readInteger({ values: raw[index] }, "values");
    }
    return WaveletTree.fromSequence(values, alphabetSize);
  }

  /** O(n log σ): checks node ranges, counts, and bit-vector directories. */
  validate(): true | string {
    if (this._nodes.length === 0) {
      return "wavelet tree has no root";
    }
    const root = this._nodes[0] as WaveletNode;
    if (root.lo !== 0 || root.hi !== this._alphabetSize) {
      return "root range does not match the alphabet";
    }
    if (root.count !== this._length) {
      return "root count does not match the length";
    }
    for (let index = 0; index < this._nodes.length; index++) {
      const node = this._nodes[index] as WaveletNode;
      if (node.count < 0) {
        return "a node count is negative";
      }
      if (node.hi - node.lo <= 1) {
        continue;
      }
      const status = node.bits.validate();
      if (status !== true) {
        return `node ${index}: ${status}`;
      }
      if (node.bits.length !== node.count) {
        return `node ${index} has the wrong bit-vector length`;
      }
      const middle = (node.lo + node.hi) >>> 1;
      const leftCount = node.left < 0
        ? 0
        : (this._nodes[node.left] as WaveletNode).count;
      const rightCount = node.right < 0
        ? 0
        : (this._nodes[node.right] as WaveletNode).count;
      if (leftCount + rightCount !== node.count) {
        return `node ${index} child counts do not add up`;
      }
      if (node.bits.zeros !== leftCount) {
        return `node ${index} zero count does not match its left child`;
      }
      if (node.bits.ones !== rightCount) {
        return `node ${index} one count does not match its right child`;
      }
      if (node.left >= 0) {
        const left = this._nodes[node.left] as WaveletNode;
        if (left.lo !== node.lo || left.hi !== middle) {
          return `node ${index} has a misplaced left child`;
        }
      }
      if (node.right >= 0) {
        const right = this._nodes[node.right] as WaveletNode;
        if (right.lo !== middle || right.hi !== node.hi) {
          return `node ${index} has a misplaced right child`;
        }
      }
    }
    return true;
  }

  private lessThan(
    value: number,
    lo: number,
    hi: number,
    nodeIndex: number,
  ): number {
    if (nodeIndex < 0) {
      return 0;
    }
    const node = this._nodes[nodeIndex] as WaveletNode;
    if (value <= node.lo) {
      return 0;
    }
    if (value >= node.hi) {
      return hi - lo;
    }
    if (node.hi - node.lo <= 1) {
      return 0;
    }
    const lowOnes = node.bits.rank(lo, 1);
    const highOnes = node.bits.rank(hi, 1);
    const lowZeros = lo - lowOnes;
    const highZeros = hi - highOnes;
    const middle = (node.lo + node.hi) >>> 1;
    if (value <= middle) {
      return this.lessThan(value, lowZeros, highZeros, node.left);
    }
    let count = highZeros - lowZeros;
    if (node.right >= 0) {
      count += this.lessThan(value, lowOnes, highOnes, node.right);
    }
    return count;
  }
}

function buildNode(
  nodes: WaveletNode[],
  values: Int32Array,
  lo: number,
  hi: number,
): number {
  const index = nodes.length;
  const node: WaveletNode = {
    lo,
    hi,
    count: values.length,
    bits: EMPTY_BITS,
    left: -1,
    right: -1,
  };
  nodes.push(node);
  if (hi - lo <= 1 || values.length === 0) {
    return index;
  }
  const middle = (lo + hi) >>> 1;
  const marks = new Uint8Array(values.length);
  const leftValues = new Int32Array(values.length);
  let leftCount = 0;
  let rightCount = 0;
  for (let cursor = 0; cursor < values.length; cursor++) {
    const value = values[cursor] as number;
    if (value < middle) {
      marks[cursor] = 0;
      leftValues[leftCount++] = value;
    } else {
      marks[cursor] = 1;
      rightCount++;
    }
  }
  const rightValues = new Int32Array(rightCount);
  let rightCursor = 0;
  for (let cursor = 0; cursor < values.length; cursor++) {
    if (marks[cursor] === 1) {
      rightValues[rightCursor++] = values[cursor] as number;
    }
  }
  node.bits = RankSelectBitVector.fromBits(marks);
  node.left = leftCount === 0
    ? -1
    : buildNode(nodes, leftValues.subarray(0, leftCount), lo, middle);
  node.right = rightCount === 0
    ? -1
    : buildNode(nodes, rightValues, middle, hi);
  return index;
}
