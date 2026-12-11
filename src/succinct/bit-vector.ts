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
/** Words per rank block: 256-bit blocks with 16-bit counts relative to the superblock. */
const BLOCK_WORDS = 8;
const BLOCK_SHIFT = 8;
/** 65536-bit superblocks with absolute 32-bit counts; relative block counts stay below 2^16. */
const SUPER_SHIFT = 16;
/** One sampled select position per this many occurrences of each bit value. */
const SELECT_SAMPLE = 8192;
/** Largest supported length: positions and counts are stored in 32-bit directories. */
const MAX_LENGTH = 0xffff_ffff;

function isArrayLike(value: unknown): value is ArrayLike<number> {
  return (
    value !== null &&
    typeof value === "object" &&
    typeof (value as { length?: unknown }).length === "number"
  );
}

function assertBit(bit: unknown): asserts bit is 0 | 1 {
  if (bit !== 0 && bit !== 1) {
    throw new TypeError("bit must be 0 or 1");
  }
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
    const here = popcount32(word);
    const next = Math.ceil(found / SELECT_SAMPLE) * SELECT_SAMPLE;
    if (next < found + here) {
      samples[next / SELECT_SAMPLE] = wordIndex * WORD_BITS +
        selectBitInWord(word, next - found);
    }
    found += here;
  }
  return samples;
}

/**
 * Static bit vector over packed 32-bit words with a two-level rank directory
 * (65536-bit superblocks with absolute counts, 256-bit blocks with 16-bit counts
 * relative to their superblock) and a sampled select directory (the position of every
 * 8192nd occurrence of each bit value).
 *
 * - `rank` is O(1): two directory reads plus at most eight word popcounts.
 * - `select` is O(log n) worst case: the samples bracket the answer and a binary
 *   search over the rank blocks between them finds its block, which is then scanned
 *   in at most eight words. When the occurrences are dense (the bracket spans O(1)
 *   blocks) it is O(1).
 * - `bitSize` is `n + o(n)`: the packed bits plus about 7% of directories (16 bits per
 *   256-bit block, 32 bits per superblock and per 8192 sampled occurrences).
 *
 * Lengths are limited to `2^32 - 1` bits so that every directory entry fits in 32 bits.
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
    const directory = buildRankDirectory(words, length);
    this._superRank = directory.superRank;
    this._blockRank = directory.blockRank;
    this._ones = directory.ones;
    this._zeros = length - directory.ones;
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
    if (length > MAX_LENGTH) {
      throw new RangeError("bit vectors hold at most 2^32 - 1 bits");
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

  /**
   * O(n): builds a vector from packed little-endian words; `length` is the bit count.
   * Each word is reduced modulo 2^32 and bits past `length` are ignored.
   */
  static fromWords(words: ArrayLike<number>, length: number): RankSelectBitVector {
    assertInteger(length, "length");
    if (length < 0) {
      throw new RangeError("length must not be negative");
    }
    if (length > MAX_LENGTH) {
      throw new RangeError("bit vectors hold at most 2^32 - 1 bits");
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

  /**
   * O(1): the packed word holding bits `[32 * wordIndex, 32 * wordIndex + 32)`, least
   * significant bit first. Bits past `length` in the last word are zero.
   */
  word(wordIndex: number): number {
    assertInteger(wordIndex, "wordIndex");
    assertInRange(wordIndex, 0, this._words.length - 1, "wordIndex");
    return this._words[wordIndex] as number;
  }

  /** O(1): ones in `[0, index)` for `bit = 1`, zeros for `bit = 0`. */
  rank(index: number, bit: 0 | 1 = 1): number {
    assertInteger(index);
    assertInRange(index, 0, this._length);
    assertBit(bit);
    const ones = this.rankOnes(index);
    return bit === 1 ? ones : index - ones;
  }

  /**
   * O(log n) worst case, O(1) on dense occurrences: position of the `k`-th occurrence
   * of `bit`, counted from zero, or `undefined` when fewer than `k + 1` occurrences
   * exist.
   */
  select(k: number, bit: 0 | 1 = 1): number | undefined {
    assertInteger(k, "k");
    assertBit(bit);
    if (k < 0) {
      throw new RangeError("k must not be negative");
    }
    const count = bit === 1 ? this._ones : this._zeros;
    if (k >= count) {
      return undefined;
    }
    const samples = bit === 1 ? this._oneSamples : this._zeroSamples;
    const sampleIndex = Math.floor(k / SELECT_SAMPLE);
    const lowPosition = samples[sampleIndex] as number;
    const highPosition = sampleIndex + 1 < samples.length
      ? samples[sampleIndex + 1] as number
      : this._length - 1;
    // Last block whose preceding count is at most k; the answer lies inside it.
    let low = lowPosition >>> BLOCK_SHIFT;
    let high = highPosition >>> BLOCK_SHIFT;
    while (low < high) {
      const middle = (low + high + 1) >>> 1;
      if (this.blockStartRank(middle, bit) <= k) {
        low = middle;
      } else {
        high = middle - 1;
      }
    }
    let remaining = k - this.blockStartRank(low, bit);
    const firstWord = low * BLOCK_WORDS;
    const lastWord = Math.min(firstWord + BLOCK_WORDS, this._words.length);
    for (let wordIndex = firstWord; wordIndex < lastWord; wordIndex++) {
      const word = this.readWordBits(wordIndex, bit);
      const here = popcount32(word);
      if (remaining < here) {
        return wordIndex * WORD_BITS + selectBitInWord(word, remaining);
      }
      remaining -= here;
    }
    throw new Error("select directory is inconsistent with the bits");
  }

  /** O(n): expands the vector to a fresh 0/1 array. */
  toArray(): Array<0 | 1> {
    const result = new Array<0 | 1>(this._length);
    for (let index = 0; index < this._length; index++) {
      result[index] = ((this._words[index >>> 5] as number) >>> (index & 31)) & 1
        ? 1
        : 0;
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

  /**
   * O(n): rebuilds and validates the directories. The payload must hold exactly
   * `ceil(length / 32)` words, each in `[0, 2^32)`, with no bits set past `length`;
   * anything else throws `TypeError`.
   */
  static deserialize(json: unknown): RankSelectBitVector {
    const record = parseSerialized(json, "RankSelectBitVector");
    const length = readInteger(record, "length");
    if (length < 0 || length > MAX_LENGTH) {
      throw new TypeError("length is out of range");
    }
    const raw = readArray(record, "words");
    const wordCount = Math.ceil(length / WORD_BITS);
    if (raw.length !== wordCount) {
      throw new TypeError("word count does not match the length");
    }
    const words = new Uint32Array(wordCount);
    for (let index = 0; index < wordCount; index++) {
      const word = readInteger({ words: raw[index] }, "words");
      if (word < 0 || word > 0xffff_ffff) {
        throw new TypeError("words must be unsigned 32-bit integers");
      }
      words[index] = word;
    }
    const remainder = length & (WORD_BITS - 1);
    if (
      remainder !== 0 &&
      (((words[wordCount - 1] as number) & ~maskForBits(remainder)) >>> 0) !== 0
    ) {
      throw new TypeError("bits past the length are set");
    }
    return new RankSelectBitVector(words, length);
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
    const expected = buildRankDirectory(this._words, this._length);
    if (expected.ones !== this._ones) {
      return "one count does not match the words";
    }
    if (this._length - expected.ones !== this._zeros) {
      return "zero count does not match the length";
    }
    if (this._superRank.length !== expected.superRank.length) {
      return "superblock directory has the wrong length";
    }
    if (this._blockRank.length !== expected.blockRank.length) {
      return "block directory has the wrong length";
    }
    if (!sameEntries(expected.superRank, this._superRank)) {
      return "a superblock rank is stale";
    }
    if (!sameEntries(expected.blockRank, this._blockRank)) {
      return "a block rank is stale";
    }
    const oneSamples = buildSamples(this._words, this._length, this._ones, 1);
    if (!sameEntries(oneSamples, this._oneSamples)) {
      return "the one-bit select directory is stale";
    }
    const zeroSamples = buildSamples(this._words, this._length, this._zeros, 0);
    if (!sameEntries(zeroSamples, this._zeroSamples)) {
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
    const blockIndex = index >>> BLOCK_SHIFT;
    const wordIndex = index >>> 5;
    let count = (this._superRank[index >>> SUPER_SHIFT] as number) +
      (this._blockRank[blockIndex] as number);
    for (let word = blockIndex * BLOCK_WORDS; word < wordIndex; word++) {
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

  /** Occurrences of `bit` before the first position of rank block `block`. */
  private blockStartRank(block: number, bit: 0 | 1): number {
    const ones = (this._superRank[block >>> (SUPER_SHIFT - BLOCK_SHIFT)] as number) +
      (this._blockRank[block] as number);
    return bit === 1 ? ones : block * (1 << BLOCK_SHIFT) - ones;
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

function buildRankDirectory(
  words: Uint32Array,
  length: number,
): { superRank: Uint32Array; blockRank: Uint16Array; ones: number } {
  const superCount = Math.ceil(length / (1 << SUPER_SHIFT));
  const blockCount = Math.ceil(length / (1 << BLOCK_SHIFT));
  const superRank = new Uint32Array(superCount + 1);
  const blockRank = new Uint16Array(blockCount);
  const wordsPerSuper = 1 << (SUPER_SHIFT - 5);
  let total = 0;
  let superStart = 0;
  for (let wordIndex = 0; wordIndex < words.length; wordIndex++) {
    if (wordIndex % wordsPerSuper === 0) {
      superStart = total;
      superRank[wordIndex / wordsPerSuper] = total;
    }
    if (wordIndex % BLOCK_WORDS === 0) {
      blockRank[wordIndex / BLOCK_WORDS] = total - superStart;
    }
    total += popcount32(words[wordIndex] as number);
  }
  superRank[superCount] = total;
  return { superRank, blockRank, ones: total };
}

function sameEntries(
  left: ArrayLike<number>,
  right: ArrayLike<number>,
): boolean {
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
