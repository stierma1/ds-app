import {
  assertInRange,
  assertInteger,
  parseSerialized,
  readArray,
  readInteger,
  serializeRecord,
} from "../core/index.ts";
import { RankSelectBitVector } from "./bit-vector.ts";
import { levelCount, resolveSequence } from "./wavelet-common.ts";
import type { WaveletIndex } from "./types.ts";


function reversedBits(value: number, levels: number): number {
  let result = 0;
  for (let bit = 0; bit < levels; bit++) {
    result = (result << 1) | ((value >>> bit) & 1);
  }
  return result >>> 0;
}

function matrixStarts(
  values: Int32Array,
  alphabetSize: number,
  levels: number,
): { starts: Uint32Array; freq: Uint32Array } {
  const freq = new Uint32Array(alphabetSize);
  for (let index = 0; index < values.length; index++) {
    freq[values[index] as number] = (freq[values[index] as number] as number) + 1;
  }
  return {
    starts: matrixStartsFromFrequencies(freq, alphabetSize, levels),
    freq,
  };
}

function matrixStartsFromFrequencies(
  freq: Uint32Array,
  alphabetSize: number,
  levels: number,
): Uint32Array {
  const order = new Array<number>(alphabetSize);
  for (let symbol = 0; symbol < alphabetSize; symbol++) {
    order[symbol] = symbol;
  }
  order.sort((left, right) =>
    reversedBits(left, levels) - reversedBits(right, levels));
  const starts = new Uint32Array(alphabetSize);
  let running = 0;
  for (const symbol of order) {
    starts[symbol] = running;
    running += freq[symbol] as number;
  }
  return starts;
}

/**
 * Wavelet matrix: an array of `log σ` rank/select bit vectors whose levels are stored
 * contiguously. Queries map a position through each level in O(1), so `access`,
 * `rank`, `select`, `quantile`, and `rangeCount` are all O(log σ); the contiguous
 * layout avoids per-node object overhead and is the preferred form for large
 * alphabets.
 */
export class WaveletMatrix implements WaveletIndex {
  private readonly _length: number;
  private readonly _alphabetSize: number;
  private readonly _levels: RankSelectBitVector[];
  private readonly _zeros: Uint32Array;
  private readonly _starts: Uint32Array;
  private readonly _freq: Uint32Array;
  private readonly _bits: number;

  private constructor(
    length: number,
    alphabetSize: number,
    levels: RankSelectBitVector[],
    zeros: Uint32Array,
    starts: Uint32Array,
    freq: Uint32Array,
  ) {
    this._length = length;
    this._alphabetSize = alphabetSize;
    this._levels = levels;
    this._zeros = zeros;
    this._starts = starts;
    this._freq = freq;
    let bits = 0;
    for (const level of levels) {
      bits += level.bitSize;
    }
    bits += zeros.length * 32 + starts.length * 32 + freq.length * 32;
    this._bits = bits;
  }

  /** O(n log σ): builds the matrix from `sequence` over `[0, alphabetSize)`. */
  static fromSequence(
    sequence: ArrayLike<number> | Iterable<number>,
    alphabetSize: number,
  ): WaveletMatrix {
    const original = resolveSequence(sequence, alphabetSize);
    const length = original.length;
    const levels = levelCount(alphabetSize);
    const bits: RankSelectBitVector[] = [];
    const zeros = new Uint32Array(levels);
    let current = original;
    for (let level = 0; level < levels; level++) {
      const shift = levels - 1 - level;
      const marks = new Uint8Array(length);
      let zeroCount = 0;
      for (let index = 0; index < length; index++) {
        const mark = ((current[index] as number) >>> shift) & 1;
        marks[index] = mark;
        if (mark === 0) {
          zeroCount++;
        }
      }
      const bitVector = RankSelectBitVector.fromBits(marks);
      const next = new Int32Array(length);
      let left = 0;
      let right = zeroCount;
      for (let index = 0; index < length; index++) {
        const value = current[index] as number;
        if ((value >>> shift) & 1) {
          next[right++] = value;
        } else {
          next[left++] = value;
        }
      }
      bits.push(bitVector);
      zeros[level] = zeroCount;
      current = next;
    }
    const { starts, freq } = matrixStarts(original, alphabetSize, levels);
    return new WaveletMatrix(
      length,
      alphabetSize,
      bits,
      zeros,
      starts,
      freq,
    );
  }

  /** O(1): sequence length. */
  get length(): number {
    return this._length;
  }

  /** O(1): symbol universe size. */
  get alphabetSize(): number {
    return this._alphabetSize;
  }

  /** O(1): every level's bit vector plus the level directories. */
  get bitSize(): number {
    return this._bits;
  }

  /** O(log σ): symbol at position `i`. */
  access(i: number): number {
    assertInteger(i);
    assertInRange(i, 0, this._length - 1);
    let position = i;
    let value = 0;
    for (let level = 0; level < this._levels.length; level++) {
      const bitVector = this._levels[level] as RankSelectBitVector;
      const bit = bitVector.get(position);
      value = (value << 1) | bit;
      const ones = bitVector.rank(position, 1);
      position = bit === 1
        ? (this._zeros[level] as number) + ones
        : position - ones;
    }
    return value;
  }

  /** O(log σ): occurrences of `symbol` in `sequence[0, i)`. */
  rank(symbol: number, i: number): number {
    assertInteger(symbol, "symbol");
    assertInteger(i);
    assertInRange(i, 0, this._length);
    if (symbol < 0 || symbol >= this._alphabetSize) {
      return 0;
    }
    let low = 0;
    let high = i;
    for (let level = 0; level < this._levels.length; level++) {
      const bitVector = this._levels[level] as RankSelectBitVector;
      const target = (symbol >>> (this._levels.length - 1 - level)) & 1;
      const lowOnes = bitVector.rank(low, 1);
      const highOnes = bitVector.rank(high, 1);
      const lowZeros = low - lowOnes;
      const highZeros = high - highOnes;
      if (target === 0) {
        low = lowZeros;
        high = highZeros;
      } else {
        low = (this._zeros[level] as number) + lowOnes;
        high = (this._zeros[level] as number) + highOnes;
      }
    }
    return high - low;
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
    const count = this._freq[symbol] as number;
    if (k >= count) {
      return undefined;
    }
    let position = (this._starts[symbol] as number) + k;
    for (let level = this._levels.length - 1; level >= 0; level--) {
      const bitVector = this._levels[level] as RankSelectBitVector;
      const zeroCount = this._zeros[level] as number;
      position = position < zeroCount
        ? (bitVector.select(position, 0) as number)
        : (bitVector.select(position - zeroCount, 1) as number);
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
    let low = lo;
    let high = hi;
    let value = 0;
    for (let level = 0; level < this._levels.length; level++) {
      const bitVector = this._levels[level] as RankSelectBitVector;
      const lowOnes = bitVector.rank(low, 1);
      const highOnes = bitVector.rank(high, 1);
      const lowZeros = low - lowOnes;
      const highZeros = high - highOnes;
      const zeroCount = highZeros - lowZeros;
      if (k < zeroCount) {
        value <<= 1;
        low = lowZeros;
        high = highZeros;
      } else {
        k -= zeroCount;
        value = (value << 1) | 1;
        low = (this._zeros[level] as number) + lowOnes;
        high = (this._zeros[level] as number) + highOnes;
      }
    }
    return value;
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

  /** O(1): serializes the source sequence for reconstruction. */
  serialize(): string {
    return serializeRecord("WaveletMatrix", {
      alphabetSize: this._alphabetSize,
      values: this.toArray(),
    });
  }

  /** O(n log σ): rebuilds the matrix. */
  static deserialize(json: unknown): WaveletMatrix {
    const record = parseSerialized(json, "WaveletMatrix");
    const alphabetSize = readInteger(record, "alphabetSize");
    const raw = readArray(record, "values");
    const values = new Array<number>(raw.length);
    for (let index = 0; index < raw.length; index++) {
      values[index] = readInteger({ values: raw[index] }, "values");
    }
    return WaveletMatrix.fromSequence(values, alphabetSize);
  }

  /** O(n log σ): checks every level directory and each symbol's rank/select pair. */
  validate(): true | string {
    if (this._levels.length !== levelCount(this._alphabetSize)) {
      return "wavelet matrix has the wrong number of levels";
    }
    if (this._zeros.length !== this._levels.length) {
      return "zero directory has the wrong length";
    }
    if (this._starts.length !== this._alphabetSize) {
      return "symbol start directory has the wrong length";
    }
    if (this._freq.length !== this._alphabetSize) {
      return "symbol frequency directory has the wrong length";
    }
    for (let level = 0; level < this._levels.length; level++) {
      const bitVector = this._levels[level] as RankSelectBitVector;
      const status = bitVector.validate();
      if (status !== true) {
        return `level ${level}: ${status}`;
      }
      if (bitVector.length !== this._length) {
        return `level ${level} has the wrong bit-vector length`;
      }
      if ((this._zeros[level] as number) !== this._length - bitVector.ones) {
        return `level ${level} has a stale zero count`;
      }
    }
    const expected = matrixStartsFromFrequencies(
      this._freq,
      this._alphabetSize,
      this._levels.length,
    );
    let seen = 0;
    for (let symbol = 0; symbol < this._alphabetSize; symbol++) {
      const frequency = this._freq[symbol] as number;
      seen += frequency;
      if ((this._starts[symbol] as number) !== (expected[symbol] as number)) {
        return `symbol ${symbol} has a stale start position`;
      }
      if (this.rank(symbol, this._length) !== frequency) {
        return `symbol ${symbol} has a stale frequency`;
      }
      if (frequency > 0) {
        const position = this.select(symbol, 0) as number;
        if (position >= this._length || this.access(position) !== symbol) {
          return `symbol ${symbol} does not round-trip through select/access`;
        }
      } else if (this.select(symbol, 0) !== undefined) {
        return `absent symbol ${symbol} has a selected position`;
      }
    }
    if (seen !== this._length) {
      return "symbol frequencies do not add up to the length";
    }
    return true;
  }

  private lessThan(value: number, lo: number, hi: number): number {
    if (value <= 0) {
      return 0;
    }
    if (value >= this._alphabetSize) {
      return hi - lo;
    }
    let low = lo;
    let high = hi;
    let count = 0;
    for (let level = 0; level < this._levels.length; level++) {
      const bitVector = this._levels[level] as RankSelectBitVector;
      const target = (value >>> (this._levels.length - 1 - level)) & 1;
      const lowOnes = bitVector.rank(low, 1);
      const highOnes = bitVector.rank(high, 1);
      const lowZeros = low - lowOnes;
      const highZeros = high - highOnes;
      if (target === 0) {
        low = lowZeros;
        high = highZeros;
      } else {
        count += highZeros - lowZeros;
        low = (this._zeros[level] as number) + lowOnes;
        high = (this._zeros[level] as number) + highOnes;
      }
    }
    return count;
  }
}
