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
import { levelCount, resolveSequence } from "./wavelet-common.ts";
import type { WaveletIndex } from "./types.ts";

/** Midpoint split of the symbol range `[lo, hi)`; safe for bounds up to 2^32. */
function middleOf(lo: number, hi: number): number {
  return Math.floor((lo + hi) / 2);
}

/**
 * Pointer-free (levelwise) wavelet tree over `[0, alphabetSize)`. The tree splits
 * each symbol range `[lo, hi)` at its midpoint: bit 0 sends a symbol to the left half
 * and bit 1 to the right half; ranges of one symbol are leaves. Instead of one bit
 * vector per node, the nodes of each depth are concatenated left to right into a
 * single rank/select bit vector of length `n`, so a node is an interval of its level
 * and its children's intervals follow from two `rank` calls. Positions that already
 * reached a shallower leaf (when σ is not a power of two) carry a 0 bit.
 *
 * - `access`, `rank`, `select`, `quantile`, and `rangeCount` follow one root-to-leaf
 *   path and are O(log σ);
 * - space is `n ⌈log σ⌉` bits plus the bit-vector directories, `n log σ + o(n log σ)`,
 *   with no per-node or per-symbol storage.
 */
export class WaveletTree implements WaveletIndex {
  private readonly _length: number;
  private readonly _alphabetSize: number;
  private readonly _levels: RankSelectBitVector[];
  private readonly _bits: number;

  private constructor(
    length: number,
    alphabetSize: number,
    levels: RankSelectBitVector[],
  ) {
    this._length = length;
    this._alphabetSize = alphabetSize;
    this._levels = levels;
    let bits = 0;
    for (const level of levels) {
      bits += level.bitSize;
    }
    this._bits = bits;
  }

  /** O(n log σ): builds the tree from `sequence` over `[0, alphabetSize)`. */
  static fromSequence(
    sequence: ArrayLike<number> | Iterable<number>,
    alphabetSize: number,
  ): WaveletTree {
    const values = resolveSequence(sequence, alphabetSize);
    const length = values.length;
    const levelTotal = levelCount(alphabetSize);
    const levels: RankSelectBitVector[] = [];
    let current = values;
    // Non-empty node intervals of the current depth, as [start, end, lo, hi] runs.
    let nodes: number[] = length === 0 ? [] : [0, length, 0, alphabetSize];
    for (let level = 0; level < levelTotal; level++) {
      const marks = new Uint8Array(length);
      const next = new Uint32Array(length);
      const nextNodes: number[] = [];
      for (let cursor = 0; cursor < nodes.length; cursor += 4) {
        const start = nodes[cursor] as number;
        const end = nodes[cursor + 1] as number;
        const lo = nodes[cursor + 2] as number;
        const hi = nodes[cursor + 3] as number;
        if (hi - lo <= 1) {
          next.set(current.subarray(start, end), start);
          nextNodes.push(start, end, lo, hi);
          continue;
        }
        const middle = middleOf(lo, hi);
        let left = start;
        for (let index = start; index < end; index++) {
          if ((current[index] as number) < middle) {
            next[left++] = current[index] as number;
          }
        }
        let right = left;
        for (let index = start; index < end; index++) {
          const value = current[index] as number;
          if (value >= middle) {
            marks[index] = 1;
            next[right++] = value;
          }
        }
        if (left > start) {
          nextNodes.push(start, left, lo, middle);
        }
        if (end > left) {
          nextNodes.push(left, end, middle, hi);
        }
      }
      levels.push(RankSelectBitVector.fromBits(marks));
      current = next;
      nodes = nextNodes;
    }
    return new WaveletTree(length, alphabetSize, levels);
  }

  /** O(1): sequence length. */
  get length(): number {
    return this._length;
  }

  /** O(1): symbol universe size. */
  get alphabetSize(): number {
    return this._alphabetSize;
  }

  /** O(1): every level's bit vector and directory. */
  get bitSize(): number {
    return this._bits;
  }

  /** O(log σ): symbol at position `i`. */
  access(i: number): number {
    assertInteger(i);
    assertInRange(i, 0, this._length - 1);
    let start = 0;
    let end = this._length;
    let position = i;
    let lo = 0;
    let hi = this._alphabetSize;
    for (let level = 0; hi - lo > 1; level++) {
      const bits = this._levels[level] as RankSelectBitVector;
      const startOnes = bits.rank(start, 1);
      const nodeZeros = end - start - (bits.rank(end, 1) - startOnes);
      const before = bits.rank(position, 1) - startOnes;
      const middle = middleOf(lo, hi);
      if (bits.get(position) === 0) {
        position = start + (position - start - before);
        end = start + nodeZeros;
        hi = middle;
      } else {
        position = start + nodeZeros + before;
        start += nodeZeros;
        lo = middle;
      }
    }
    return lo;
  }

  /** O(log σ): occurrences of `symbol` in `sequence[0, i)`. */
  rank(symbol: number, i: number): number {
    assertInteger(symbol, "symbol");
    assertInteger(i);
    assertInRange(i, 0, this._length);
    if (symbol < 0 || symbol >= this._alphabetSize) {
      return 0;
    }
    let start = 0;
    let end = this._length;
    let position = i;
    let lo = 0;
    let hi = this._alphabetSize;
    for (let level = 0; hi - lo > 1 && end > start; level++) {
      const bits = this._levels[level] as RankSelectBitVector;
      const startOnes = bits.rank(start, 1);
      const nodeZeros = end - start - (bits.rank(end, 1) - startOnes);
      const before = bits.rank(position, 1) - startOnes;
      const middle = middleOf(lo, hi);
      if (symbol < middle) {
        position = start + (position - start - before);
        end = start + nodeZeros;
        hi = middle;
      } else {
        position = start + nodeZeros + before;
        start += nodeZeros;
        lo = middle;
      }
    }
    return position - start;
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
    const starts: number[] = [];
    const sides: Array<0 | 1> = [];
    let start = 0;
    let end = this._length;
    let lo = 0;
    let hi = this._alphabetSize;
    for (let level = 0; hi - lo > 1 && end > start; level++) {
      const bits = this._levels[level] as RankSelectBitVector;
      const startOnes = bits.rank(start, 1);
      const nodeZeros = end - start - (bits.rank(end, 1) - startOnes);
      const middle = middleOf(lo, hi);
      starts.push(start);
      if (symbol < middle) {
        sides.push(0);
        end = start + nodeZeros;
        hi = middle;
      } else {
        sides.push(1);
        start += nodeZeros;
        lo = middle;
      }
    }
    if (k >= end - start) {
      return undefined;
    }
    let offset = k;
    for (let level = sides.length - 1; level >= 0; level--) {
      const bits = this._levels[level] as RankSelectBitVector;
      const nodeStart = starts[level] as number;
      const side = sides[level] as 0 | 1;
      const absolute = bits.select(bits.rank(nodeStart, side) + offset, side) as number;
      offset = absolute - nodeStart;
    }
    return offset;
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
    let start = 0;
    let end = this._length;
    let low = lo;
    let high = hi;
    let symbolLo = 0;
    let symbolHi = this._alphabetSize;
    for (let level = 0; symbolHi - symbolLo > 1; level++) {
      const bits = this._levels[level] as RankSelectBitVector;
      const startOnes = bits.rank(start, 1);
      const nodeZeros = end - start - (bits.rank(end, 1) - startOnes);
      const lowOnes = bits.rank(low, 1) - startOnes;
      const highOnes = bits.rank(high, 1) - startOnes;
      const lowZeros = low - start - lowOnes;
      const highZeros = high - start - highOnes;
      const zeroCount = highZeros - lowZeros;
      const middle = middleOf(symbolLo, symbolHi);
      if (k < zeroCount) {
        low = start + lowZeros;
        high = start + highZeros;
        end = start + nodeZeros;
        symbolHi = middle;
      } else {
        k -= zeroCount;
        low = start + nodeZeros + lowOnes;
        high = start + nodeZeros + highOnes;
        start += nodeZeros;
        symbolLo = middle;
      }
    }
    return symbolLo;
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
    return this.lessThan(highSymbol + 1, lo, hi) -
      this.lessThan(lowSymbol, lo, hi);
  }

  /** O(n log σ): a fresh copy of the sequence. */
  toArray(): number[] {
    const result = new Array<number>(this._length);
    for (let index = 0; index < this._length; index++) {
      result[index] = this.access(index);
    }
    return result;
  }

  /** O(n log σ): serializes the source sequence for reconstruction. */
  serialize(): string {
    return serializeRecord("WaveletTree", {
      alphabetSize: this._alphabetSize,
      values: this.toArray(),
    });
  }

  /** O(n log σ): rebuilds the tree; an invalid payload throws `TypeError`. */
  static deserialize(json: unknown): WaveletTree {
    const record = parseSerialized(json, "WaveletTree");
    const alphabetSize = readInteger(record, "alphabetSize");
    const raw = readArray(record, "values");
    const values = new Array<number>(raw.length);
    for (let index = 0; index < raw.length; index++) {
      values[index] = readInteger({ values: raw[index] }, "values");
    }
    return rebuildFromPayload(() => WaveletTree.fromSequence(values, alphabetSize));
  }

  /**
   * O(n log σ): checks every level's directory and length, and walks the node
   * intervals level by level to check that positions inside leaves carry 0 bits.
   */
  validate(): true | string {
    if (this._levels.length !== levelCount(this._alphabetSize)) {
      return "wavelet tree has the wrong number of levels";
    }
    let nodes: number[] = this._length === 0
      ? []
      : [0, this._length, 0, this._alphabetSize];
    for (let level = 0; level < this._levels.length; level++) {
      const bits = this._levels[level] as RankSelectBitVector;
      const status = bits.validate();
      if (status !== true) {
        return `level ${level}: ${status}`;
      }
      if (bits.length !== this._length) {
        return `level ${level} has the wrong bit-vector length`;
      }
      const nextNodes: number[] = [];
      for (let cursor = 0; cursor < nodes.length; cursor += 4) {
        const start = nodes[cursor] as number;
        const end = nodes[cursor + 1] as number;
        const lo = nodes[cursor + 2] as number;
        const hi = nodes[cursor + 3] as number;
        const ones = bits.rank(end, 1) - bits.rank(start, 1);
        if (hi - lo <= 1) {
          if (ones !== 0) {
            return `level ${level} has set bits inside leaf ${lo}`;
          }
          nextNodes.push(start, end, lo, hi);
          continue;
        }
        const middle = middleOf(lo, hi);
        const split = end - ones;
        if (split > start) {
          nextNodes.push(start, split, lo, middle);
        }
        if (end > split) {
          nextNodes.push(split, end, middle, hi);
        }
      }
      nodes = nextNodes;
    }
    return true;
  }

  /** O(log σ): symbols smaller than `value` in `sequence[lo, hi)`. */
  private lessThan(value: number, lo: number, hi: number): number {
    let start = 0;
    let end = this._length;
    let low = lo;
    let high = hi;
    let symbolLo = 0;
    let symbolHi = this._alphabetSize;
    let count = 0;
    for (let level = 0; high > low; level++) {
      if (value <= symbolLo) {
        return count;
      }
      if (value >= symbolHi) {
        return count + (high - low);
      }
      const bits = this._levels[level] as RankSelectBitVector;
      const startOnes = bits.rank(start, 1);
      const nodeZeros = end - start - (bits.rank(end, 1) - startOnes);
      const lowOnes = bits.rank(low, 1) - startOnes;
      const highOnes = bits.rank(high, 1) - startOnes;
      const lowZeros = low - start - lowOnes;
      const highZeros = high - start - highOnes;
      const middle = middleOf(symbolLo, symbolHi);
      if (value <= middle) {
        low = start + lowZeros;
        high = start + highZeros;
        end = start + nodeZeros;
        symbolHi = middle;
      } else {
        count += highZeros - lowZeros;
        low = start + nodeZeros + lowOnes;
        high = start + nodeZeros + highOnes;
        start += nodeZeros;
        symbolLo = middle;
      }
    }
    return count;
  }
}
