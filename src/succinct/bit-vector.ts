import {
  assertInRange,
  assertInteger,
  parseSerialized,
  readArray,
  readInteger,
  serializeRecord,
} from "../core/index.ts";
import { maskForBits, popcount32, selectBitInWord } from "./bits.ts";
import type { BitVector } from "./types.ts";

const WORD_BITS = 32;
const BLOCK_BITS = 64;
const SUPER_BITS = 512;
/** One sampled select position per this many occurrences. */
const SELECT_SAMPLE = 512;

function isArrayLike(value: unknown): value is ArrayLike<number> {
  return (
    value !== null &&
    typeof value === "object" &&
    typeof (value as { length?: unknown }).length === "number"
  );
}

function buildSamples(
  words: Uint32Array,
  length: number,
  count: number,
  bit: 0 | 1,
): Uint32Array {
  if (count === 0) {
    return new Uint32Array(0);
  }
  const samples = new Uint32Array(Math.ceil(count / SELECT_SAMPLE));
  const lastRemainder = length & (WORD_BITS - 1);
  let found = 0;
  for (let wordIndex = 0; wordIndex < words.length && found < count; wordIndex++) {
    let word = bit === 1 ? words[wordIndex] as number : ~(words[wordIndex] as number);
    if (wordIndex === words.length - 1 && lastRemainder !== 0) {
      word &= maskForBits(lastRemainder);
    }
    word >>>= 0;
    while (word !== 0) {
      if (found % SELECT_SAMPLE === 0) {
        const lowest = word & -word;
        samples[found / SELECT_SAMPLE] =
          wordIndex * WORD_BITS + (31 - Math.clz32(lowest));
      }
      found++;
      word = (word & (word - 1)) >>> 0;
    }
  }
  return samples;
}

/**
 * Static bit vector over packed 32-bit words with a two-level rank directory
 * (512-bit superblocks, 64-bit blocks) and a sampled select directory. `rank` is
 * O(1); `select` starts at the nearest of every 512th sampled occurrence and scans a
 * bounded neighbourhood, so it is O(1) in the bit-vector model. `bitSize` includes
 * the packed bits and every auxiliary directory.
 */
export class RankSelectBitVector implements BitVector {
  private readonly _length: number;
  private readonly _words: Uint32Array;
  private readonly _ones: number;
  private readonly _zeros: number;
  private readonly _superRank: Uint32Array;
  private readonly _blockRank: Uint16Array;
  private readonly _oneSamples: Uint32Array;
  private readonly _zeroSamples: Uint32Array;

  private constructor(words: Uint32Array, length: number) {
    this._length = length;
    this._words = words;
    const wordCount = words.length;
    const superCount = Math.ceil(length / SUPER_BITS);
    const blockCount = Math.ceil(length / BLOCK_BITS);
    this._superRank = new Uint32Array(superCount + 1);
    this._blockRank = new Uint16Array(blockCount);
    let total = 0;
    for (let wordIndex = 0; wordIndex < wordCount; wordIndex++) {
      if ((wordIndex & 15) === 0) {
        this._superRank[wordIndex >>> 4] = total;
      }
      if ((wordIndex & 1) === 0) {
        this._blockRank[wordIndex >>> 1] =
          total - (this._superRank[wordIndex >>> 4] as number);
      }
      total += popcount32(words[wordIndex] as number);
    }
    this._superRank[superCount] = total;
    this._ones = total;
    this._zeros = length - total;
    this._oneSamples = buildSamples(words, length, this._ones, 1);
    this._zeroSamples = buildSamples(words, length, this._zeros, 0);
  }

  /** O(n): builds a vector from 0/1 values. */
  static fromBits(bits: ArrayLike<number> | Iterable<number>): RankSelectBitVector {
    let length: number;
    let read: (index: number) => number;
    if (isArrayLike(bits)) {
      length = bits.length;
      read = (index) => bits[index] as number;
    } else {
      const values = Array.from(bits);
      length = values.length;
      read = (index) => values[index] as number;
    }
    const words = new Uint32Array(Math.ceil(length / WORD_BITS));
    for (let index = 0; index < length; index++) {
      const bit = read(index);
      if (bit !== 0 && bit !== 1) {
        throw new TypeError("bit vector values must be 0 or 1");
      }
      if (bit === 1) {
        words[index >>> 5] = (words[index >>> 5] as number) |
          (1 << (index & 31));
      }
    }
    return new RankSelectBitVector(words, length);
  }

  /** O(n): builds a vector from packed little-endian words; `length` is the bit count. */
  static fromWords(words: ArrayLike<number>, length: number): RankSelectBitVector {
    assertInteger(length, "length");
    if (length < 0) {
      throw new RangeError("length must not be negative");
    }
    const wordCount = Math.ceil(length / WORD_BITS);
    if (words.length < wordCount) {
      throw new RangeError("not enough words for the requested length");
    }
    const copy = new Uint32Array(wordCount);
    for (let index = 0; index < wordCount; index++) {
      const word = words[index] as number;
      if (typeof word !== "number" || !Number.isFinite(word)) {
        throw new TypeError("words must be finite numbers");
      }
      copy[index] = word >>> 0;
    }
    const remainder = length & (WORD_BITS - 1);
    if (remainder !== 0 && wordCount > 0) {
      copy[wordCount - 1] = (copy[wordCount - 1] as number) &
        maskForBits(remainder);
    }
    return new RankSelectBitVector(copy, length);
  }

  /** O(1): number of bits. */
  get length(): number {
    return this._length;
  }

  /** O(1): number of one bits. */
  get ones(): number {
    return this._ones;
  }

  /** O(1): number of zero bits. */
  get zeros(): number {
    return this._zeros;
  }

  /** O(1): packed bits plus rank and select directories. */
  get bitSize(): number {
    return (
      this._words.length * WORD_BITS +
      this._superRank.length * 32 +
      this._blockRank.length * 16 +
      this._oneSamples.length * 32 +
      this._zeroSamples.length * 32
    );
  }

  /** O(1): the bit at `index`. */
  get(index: number): 0 | 1 {
    assertInteger(index);
    assertInRange(index, 0, this._length - 1);
    return ((this._words[index >>> 5] as number) >>> (index & 31)) & 1
      ? 1
      : 0;
  }

  /** O(1): ones in `[0, index)` for `bit = 1`, zeros for `bit = 0`. */
  rank(index: number, bit: 0 | 1 = 1): number {
    assertInteger(index);
    assertInRange(index, 0, this._length);
    const ones = this.rankOnes(index);
    return bit === 1 ? ones : index - ones;
  }

  /**
   * O(1): position of the `k`-th occurrence of `bit`, counted from zero, or
   * `undefined` when fewer than `k + 1` occurrences exist.
   */
  select(k: number, bit: 0 | 1 = 1): number | undefined {
    assertInteger(k, "k");
    if (k < 0) {
      throw new RangeError("k must not be negative");
    }
    const count = bit === 1 ? this._ones : this._zeros;
    if (k >= count) {
      return undefined;
    }
    const samples = bit === 1 ? this._oneSamples : this._zeroSamples;
    const sampleIndex = Math.floor(k / SELECT_SAMPLE);
    let remaining = k - sampleIndex * SELECT_SAMPLE;
    let position = samples[sampleIndex] as number;
    let wordIndex = position >>> 5;
    let word = this.readWordBits(wordIndex, bit) & (
      (0xffff_ffff << (position & 31)) >>> 0
    );
    word >>>= 0;
    let base = wordIndex * WORD_BITS;
    while (true) {
      if (word !== 0) {
        const here = popcount32(word);
        if (remaining < here) {
          return base + selectBitInWord(word, remaining);
        }
        remaining -= here;
      }
      wordIndex++;
      base += WORD_BITS;
      if (wordIndex >= this._words.length) {
        return undefined;
      }
      word = this.readWordBits(wordIndex, bit);
    }
  }

  /** O(n): expands the vector to a fresh 0/1 array. */
  toArray(): Array<0 | 1> {
    const result = new Array<0 | 1>(this._length);
    for (let index = 0; index < this._length; index++) {
      result[index] = this.get(index);
    }
    return result;
  }

  /** O(n): serializes the packed words and the logical length. */
  serialize(): string {
    return serializeRecord("RankSelectBitVector", {
      length: this._length,
      words: Array.from(this._words),
    });
  }

  /** O(n): rebuilds and validates the directories. */
  static deserialize(json: unknown): RankSelectBitVector {
    const record = parseSerialized(json, "RankSelectBitVector");
    const length = readInteger(record, "length");
    const raw = readArray(record, "words");
    const words = new Array<number>(raw.length);
    for (let index = 0; index < raw.length; index++) {
      words[index] = readInteger({ words: raw[index] }, "words");
    }
    return RankSelectBitVector.fromWords(words, length);
  }

  /** O(n): recomputes every directory and the bit counts. */
  validate(): true | string {
    const expectedWords = Math.ceil(this._length / WORD_BITS);
    if (this._words.length !== expectedWords) {
      return "word count does not match the length";
    }
    const remainder = this._length & (WORD_BITS - 1);
    if (remainder !== 0 && this._words.length > 0) {
      const last = this._words[this._words.length - 1] as number;
      if (((last & ~maskForBits(remainder)) >>> 0) !== 0) {
        return "unused bits in the last word are set";
      }
    }
    let total = 0;
    for (let index = 0; index < this._words.length; index++) {
      total += popcount32(this._words[index] as number);
    }
    if (total !== this._ones) {
      return "one count does not match the words";
    }
    if (this._length - total !== this._zeros) {
      return "zero count does not match the length";
    }
    const superCount = Math.ceil(this._length / SUPER_BITS);
    if (this._superRank.length !== superCount + 1) {
      return "superblock directory has the wrong length";
    }
    const blockCount = Math.ceil(this._length / BLOCK_BITS);
    if (this._blockRank.length !== blockCount) {
      return "block directory has the wrong length";
    }
    let running = 0;
    for (let wordIndex = 0; wordIndex < this._words.length; wordIndex++) {
      if ((wordIndex & 15) === 0) {
        if ((this._superRank[wordIndex >>> 4] as number) !== running) {
          return "a superblock rank is stale";
        }
      }
      if ((wordIndex & 1) === 0) {
        const relative =
          running - (this._superRank[wordIndex >>> 4] as number);
        if ((this._blockRank[wordIndex >>> 1] as number) !== relative) {
          return "a block rank is stale";
        }
      }
      running += popcount32(this._words[wordIndex] as number);
    }
    if ((this._superRank[superCount] as number) !== running) {
      return "the trailing superblock rank is stale";
    }
    const oneSamples = buildSamples(this._words, this._length, this._ones, 1);
    if (!sameSamples(oneSamples, this._oneSamples)) {
      return "the one-bit select directory is stale";
    }
    const zeroSamples = buildSamples(this._words, this._length, this._zeros, 0);
    if (!sameSamples(zeroSamples, this._zeroSamples)) {
      return "the zero-bit select directory is stale";
    }
    return true;
  }

  private rankOnes(index: number): number {
    if (index <= 0) {
      return 0;
    }
    if (index >= this._length) {
      return this._ones;
    }
    const superIndex = index >>> 9;
    const blockIndex = index >>> 6;
    const wordIndex = index >>> 5;
    let count = (this._superRank[superIndex] as number) +
      (this._blockRank[blockIndex] as number);
    for (
      let word = blockIndex << 1;
      word < wordIndex;
      word++
    ) {
      count += popcount32(this._words[word] as number);
    }
    const remainder = index & 31;
    if (remainder !== 0) {
      count += popcount32(
        (this._words[wordIndex] as number) & maskForBits(remainder),
      );
    }
    return count;
  }

  private readWordBits(wordIndex: number, bit: 0 | 1): number {
    const word = this._words[wordIndex] as number;
    let value = bit === 1 ? word : ~word;
    const remainder = this._length & (WORD_BITS - 1);
    if (wordIndex === this._words.length - 1 && remainder !== 0) {
      value &= maskForBits(remainder);
    }
    return value >>> 0;
  }
}

function sameSamples(left: Uint32Array, right: Uint32Array): boolean {
  if (left.length !== right.length) {
    return false;
  }
  for (let index = 0; index < left.length; index++) {
    if ((left[index] as number) !== (right[index] as number)) {
      return false;
    }
  }
  return true;
}
