import {
  assertInRange,
  assertInteger,
  ContainerBase,
  serializeRecord,
} from "../core/index.ts";
import type { StringIndex } from "../core/index.ts";
import { buildSuffixArraySais, kasaiLcp } from "./algorithms.ts";
import { assertSuffixPattern, assertSuffixText, resolveSuffixOptions } from "./options.ts";
import type { ResolvedSuffixOptions } from "./options.ts";
import type {
  BurrowsWheelerTransform,
  CommonSubstring,
  SuffixIndex,
  SuffixOptions,
} from "./types.ts";

/**
 * Shared immutable-text index plumbing: code-unit encoding, the suffix array, the Kasai LCP array,
 * a sparse-table RMQ for O(1) `lcp(i, j)`, binary-search pattern queries, the BWT, and the common
 * `SuffixIndex` surface. Subclasses build the suffix-order array and call `loadSuffixArray`.
 */
export abstract class SuffixBase
  extends ContainerBase<number>
  implements SuffixIndex
{
  protected readonly options: ResolvedSuffixOptions;
  protected _text = "";
  protected codes: Int32Array = new Int32Array(1);
  protected charToCode: Int32Array = new Int32Array(0x10000);
  protected suffixArrayValues: Int32Array = new Int32Array(0);
  protected lcpValues: Int32Array = new Int32Array(0);
  protected rankValues: Int32Array = new Int32Array(0);
  private rmqTable: Int32Array[] = [];
  private rmqLogs: Int32Array = new Int32Array(0);
  private rmqReady = false;

  protected constructor(options?: SuffixOptions) {
    super();
    this.options = resolveSuffixOptions(options);
  }

  /** The indexed text. */
  get text(): string {
    return this._text;
  }

  /** O(1): number of code units in the indexed text. */
  get textLength(): number {
    return this._text.length;
  }

  /** Serialized `type` tag used by `serialize` and the static `deserialize` factories. */
  protected abstract get serializationType(): string;

  /** Rebuilds the structure for the current `_text`. Called by `initialize` and `clear`. */
  protected abstract rebuild(): void;

  /**
   * O(n) text validation and encoding plus the subclass rebuild cost. The RMQ sparse table is not
   * built here; it is created lazily by the first `lcp` query or `validate()` call.
   */
  protected initialize(text: string): void {
    assertSuffixText(text, this.options);
    this._text = text;
    this.encodeText();
    this.rebuild();
  }

  /** O(1): extra serialized fields contributed by a subclass. */
  protected serializationPayload(): Record<string, unknown> {
    return {};
  }

  /** O(n): encodes the text together with the configured options; the structures rebuild on load. */
  serialize(): string {
    return serializeRecord(this.serializationType, {
      text: this._text,
      options: {
        alphabet: this.options.alphabet,
        terminator: this.options.terminator,
      },
      ...this.serializationPayload(),
    });
  }

  /**
   * O(n): stores a suffix array over `_text`, derives ranks and the Kasai LCP array, and resets the
   * sparse-table RMQ, which is built lazily on the first `lcp` query or `validate` call.
   */
  protected loadSuffixArray(suffixArray: Int32Array): void {
    const n = this._text.length;
    this.suffixArrayValues = suffixArray;
    this._size = n;
    this.rankValues = new Int32Array(n);
    for (let index = 0; index < n; index++) {
      this.rankValues[suffixArray[index] as number] = index;
    }
    this.lcpValues = kasaiLcp(this.codes, suffixArray);
    this.rmqTable = [];
    this.rmqLogs = new Int32Array(0);
    this.rmqReady = false;
  }

  /** O(n): suffix start positions in suffix-array order. */
  override toArray(): number[] {
    return Array.from(this.suffixArrayValues);
  }

  /** O(n): snapshot iterator over suffix starts in suffix-array order. */
  override [Symbol.iterator](): IterableIterator<number> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(n): fresh copy of the suffix array. */
  suffixArray(): Int32Array {
    return this.suffixArrayValues.slice();
  }

  /** O(n): fresh copy of the Kasai LCP array; `lcpArray()[0]` is zero. */
  lcpArray(): Int32Array {
    return this.lcpValues.slice();
  }

  /** O(m log n): true when the text contains at least one occurrence of `pattern`. */
  contains(pattern: string): boolean {
    return this.lowerBound(pattern) < this.upperBound(pattern);
  }

  /** O(m log n): number of occurrences of `pattern` without materializing them. */
  count(pattern: string): number {
    return this.upperBound(pattern) - this.lowerBound(pattern);
  }

  /** O(m log n + k log k): occurrence start positions in ascending order. */
  search(pattern: string): number[] {
    const lower = this.lowerBound(pattern);
    const upper = this.upperBound(pattern);
    const positions: number[] = [];
    for (let index = lower; index < upper; index++) {
      positions.push(this.suffixArrayValues[index] as number);
    }
    positions.sort((left, right) => left - right);
    return positions;
  }

  /**
   * O(n): leftmost longest repeated substring. Ties in length resolve to the earliest start
   * position; a text with no repeated substring returns `{ start: 0, length: 0 }`.
   */
  longestRepeatedSubstring(): { start: number; length: number } {
    const n = this._text.length;
    if (n < 2) {
      return { start: 0, length: 0 };
    }
    let longest = 0;
    for (let index = 1; index < n; index++) {
      const candidate = this.lcpValues[index] as number;
      if (candidate > longest) {
        longest = candidate;
      }
    }
    if (longest === 0) {
      return { start: 0, length: 0 };
    }
    let start = Number.POSITIVE_INFINITY;
    for (let index = 1; index < n; index++) {
      if (this.lcpValues[index] === longest) {
        const left = this.suffixArrayValues[index - 1] as number;
        const right = this.suffixArrayValues[index] as number;
        start = Math.min(start, left, right);
      }
    }
    return { start, length: longest };
  }

  /** O(1): longest common prefix of the suffixes starting at `i` and `j`. */
  lcp(i: number, j: number): number {
    assertInteger(i, "i");
    assertInteger(j, "j");
    const n = this._text.length;
    if (n === 0) {
      throw new RangeError("i is out of range");
    }
    assertInRange(i, 0, n - 1, "i");
    assertInRange(j, 0, n - 1, "j");
    if (i === j) {
      return n - i;
    }
    this.ensureRmq();
    const leftRank = this.rankValues[i] as number;
    const rightRank = this.rankValues[j] as number;
    const lower = Math.min(leftRank, rightRank);
    const upper = Math.max(leftRank, rightRank);
    return this.rangeMinimum(lower + 1, upper);
  }

  /**
   * O(n + m) when the other index exposes its text; otherwise a containment-based binary search
   * over this text. Returns the earliest pair on ties, or `{ startA: 0, startB: 0, length: 0 }`.
   */
  longestCommonSubstring(other: StringIndex): CommonSubstring {
    const otherText = (other as { text?: unknown }).text;
    if (typeof otherText === "string") {
      return this.generalizedLongestCommonSubstring(otherText);
    }
    return this.searchedLongestCommonSubstring(other);
  }

  /**
   * O(n): Burrows-Wheeler last column of the text plus its terminator, together with the row of
   * the suffix that starts at position zero. `last.length === textLength + 1`. The terminator takes
   * its normal lexicographic position, so it need not be the smallest character in the text.
   */
  bwt(): BurrowsWheelerTransform {
    const n = this._text.length;
    const terminator = this.options.terminator;
    const terminatorCode = terminator.charCodeAt(0);
    const present = new Uint8Array(0x10000);
    for (let index = 0; index < n; index++) {
      present[this._text.charCodeAt(index)] = 1;
    }
    present[terminatorCode] = 1;
    const rankOf = new Int32Array(0x10000);
    let rank = 0;
    for (let code = 0; code < 0x10000; code++) {
      if (present[code] === 1) {
        rank++;
        rankOf[code] = rank;
      }
    }

    const length = n + 1;
    const codes = new Int32Array(length + 1);
    for (let index = 0; index < n; index++) {
      codes[index] = rankOf[this._text.charCodeAt(index)] as number;
    }
    codes[n] = rankOf[terminatorCode] as number;
    codes[length] = 0;
    const full = buildSuffixArraySais(codes);
    const suffixOrder = full.subarray(1);
    const rows = new Int32Array(length);
    for (let row = 0; row < length; row++) {
      rows[suffixOrder[row] as number] = row;
    }

    const chars: string[] = new Array(length);
    for (let row = 0; row < length; row++) {
      const start = suffixOrder[row] as number;
      const previous = start === 0 ? length - 1 : start - 1;
      chars[row] =
        previous === n ? terminator : (this._text[previous] as string);
    }
    return {
      last: chars.join(""),
      primaryIndex: rows[0] as number,
    };
  }

  /**
   * O(n log n): checks the suffix permutation, suffix order and Kasai LCP consistency in O(n),
   * then verifies the O(n log n)-entry sparse table used by `lcp(i, j)`.
   */
  override validate(): true | string {
    const n = this._text.length;
    if (this._size !== n) {
      return `size ${this._size} does not match text length ${n}`;
    }
    if (this.suffixArrayValues.length !== n) {
      return `suffix array length ${this.suffixArrayValues.length} does not match text length ${n}`;
    }
    const seen = new Uint8Array(n);
    for (let index = 0; index < n; index++) {
      const start = this.suffixArrayValues[index] as number;
      if (!Number.isInteger(start) || start < 0 || start >= n) {
        return `suffix array entry ${index} is out of range`;
      }
      if (seen[start] === 1) {
        return `suffix array repeats start ${start}`;
      }
      seen[start] = 1;
    }
    if (this.lcpValues.length !== n) {
      return `LCP length ${this.lcpValues.length} does not match text length ${n}`;
    }
    if (this.rankValues.length !== n) {
      return `rank length ${this.rankValues.length} does not match text length ${n}`;
    }
    for (let index = 0; index < n; index++) {
      if (this.rankValues[this.suffixArrayValues[index] as number] !== index) {
        return `rank for suffix ${this.suffixArrayValues[index] as number} is inconsistent`;
      }
    }
    if (n > 0 && this.lcpValues[0] !== 0) {
      return "LCP[0] must be zero";
    }
    for (let index = 1; index < n; index++) {
      const previous = this.suffixArrayValues[index - 1] as number;
      const current = this.suffixArrayValues[index] as number;
      const shared = this.lcpValues[index] as number;
      const previousRemaining = n - previous;
      const currentRemaining = n - current;
      if (shared < 0 || shared > previousRemaining || shared > currentRemaining) {
        return `LCP[${index}] is out of range`;
      }
      if (shared === previousRemaining || shared === currentRemaining) {
        if (shared === currentRemaining && shared < previousRemaining) {
          return `suffixes at ${previous} and ${current} are misordered`;
        }
      } else if (
        (this.codes[previous + shared] as number) >=
        (this.codes[current + shared] as number)
      ) {
        if (this.codes[previous + shared] === this.codes[current + shared]) {
          return `LCP[${index}] is inconsistent`;
        }
        return `suffixes at ${previous} and ${current} are misordered`;
      }
    }
    const expected = kasaiLcp(this.codes, this.suffixArrayValues);
    for (let index = 0; index < n; index++) {
      if (this.lcpValues[index] !== expected[index]) {
        return `LCP[${index}] is inconsistent`;
      }
    }
    this.ensureRmq();
    return this.validateRmq();
  }

  /** O(n log n): checks the LCP sparse table entry by entry. */
  private validateRmq(): true | string {
    const n = this.lcpValues.length;
    if (this.rmqLogs.length !== n + 1) {
      return "RMQ log table has the wrong length";
    }
    const expectedLogs = new Int32Array(n + 1);
    if (this.rmqLogs[0] !== 0) {
      return "RMQ log entry 0 is inconsistent";
    }
    if (n > 0 && this.rmqLogs[1] !== 0) {
      return "RMQ log entry 1 is inconsistent";
    }
    for (let index = 2; index <= n; index++) {
      expectedLogs[index] = (expectedLogs[index >> 1] as number) + 1;
      if (this.rmqLogs[index] !== expectedLogs[index]) {
        return `RMQ log entry ${index} is inconsistent`;
      }
    }
    if (n === 0) {
      return this.rmqTable.length === 0 ? true : "RMQ table should be empty";
    }
    const levels = (expectedLogs[n] as number) + 1;
    if (this.rmqTable.length !== levels) {
      return "RMQ table has the wrong number of levels";
    }
    const first = this.rmqTable[0] as Int32Array;
    if (first.length !== n) {
      return "RMQ level 0 has the wrong length";
    }
    for (let index = 0; index < n; index++) {
      if (first[index] !== this.lcpValues[index]) {
        return "RMQ level 0 does not match the LCP array";
      }
    }
    for (let level = 1; level < levels; level++) {
      const previous = this.rmqTable[level - 1] as Int32Array;
      const current = this.rmqTable[level] as Int32Array;
      if (current.length !== n) {
        return `RMQ level ${level} has the wrong length`;
      }
      const half = 1 << (level - 1);
      const span = 1 << level;
      for (let index = 0; index + span <= n; index++) {
        const expected = Math.min(
          previous[index] as number,
          previous[index + half] as number,
        );
        if (current[index] !== expected) {
          return `RMQ level ${level} entry ${index} is inconsistent`;
        }
      }
      for (let index = Math.max(0, n - span + 1); index < n; index++) {
        if (current[index] !== 0) {
          return `RMQ level ${level} entry ${index} is inconsistent`;
        }
      }
    }
    return true;
  }

  /** O(n): resets the index to an empty text. */
  override clear(): void {
    this._text = "";
    this.encodeText();
    this.rebuild();
    this.touch();
  }

  /** O(n): maps each distinct code unit to a positive rank and appends the sentinel zero. */
  private encodeText(): void {
    const n = this._text.length;
    this.codes = new Int32Array(n + 1);
    this.charToCode = new Int32Array(0x10000);
    const seen = new Uint8Array(0x10000);
    for (let index = 0; index < n; index++) {
      seen[this._text.charCodeAt(index)] = 1;
    }
    let rank = 0;
    for (let code = 0; code < 0x10000; code++) {
      if (seen[code] === 1) {
        rank++;
        this.charToCode[code] = rank;
      }
    }
    for (let index = 0; index < n; index++) {
      this.codes[index] = this.charToCode[this._text.charCodeAt(index)] as number;
    }
    this.codes[n] = 0;
  }

  /** O(n log n) time and space: builds the sparse table over the LCP array on first use. */
  private ensureRmq(): void {
    if (this.rmqReady) {
      return;
    }
    const n = this.lcpValues.length;
    const logs = new Int32Array(n + 1);
    for (let index = 2; index <= n; index++) {
      logs[index] = (logs[index >> 1] as number) + 1;
    }
    this.rmqLogs = logs;
    const table: Int32Array[] = [];
    if (n > 0) {
      table.push(this.lcpValues.slice());
      const levels = (logs[n] as number) + 1;
      for (let level = 1; level < levels; level++) {
        const previous = table[level - 1] as Int32Array;
        const current = new Int32Array(n);
        const half = 1 << (level - 1);
        const span = 1 << level;
        for (let index = 0; index + span <= n; index++) {
          current[index] = Math.min(
            previous[index] as number,
            previous[index + half] as number,
          );
        }
        table.push(current);
      }
    }
    this.rmqTable = table;
    this.rmqReady = true;
  }

  /** O(1): minimum LCP over the inclusive rank range. */
  private rangeMinimum(left: number, right: number): number {
    const length = right - left + 1;
    const level = this.rmqLogs[length] as number;
    const block = 1 << level;
    const first = (this.rmqTable[level] as Int32Array)[left] as number;
    const second = (this.rmqTable[level] as Int32Array)[right - block + 1] as number;
    return Math.min(first, second);
  }

  /** O(m log n): first suffix-array row whose suffix is not less than `pattern`. */
  private lowerBound(pattern: string): number {
    this.assertPattern(pattern);
    let low = 0;
    let high = this.suffixArrayValues.length;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (
        this.compareSuffixToPattern(this.suffixArrayValues[middle] as number, pattern) <
        0
      ) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }
    return low;
  }

  /** O(m log n): first suffix-array row whose suffix is greater than `pattern`. */
  private upperBound(pattern: string): number {
    this.assertPattern(pattern);
    let low = 0;
    let high = this.suffixArrayValues.length;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (
        this.compareSuffixToPattern(this.suffixArrayValues[middle] as number, pattern) <=
        0
      ) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }
    return low;
  }

  protected assertPattern(pattern: string): void {
    assertSuffixPattern(pattern, this.options);
    if (pattern.length === 0) {
      throw new RangeError("pattern must not be empty");
    }
  }

  /** O(m): lexicographic comparison of the suffix at `start` with `pattern`. */
  private compareSuffixToPattern(start: number, pattern: string): number {
    const n = this._text.length;
    const limit = Math.min(pattern.length, n - start);
    for (let index = 0; index < limit; index++) {
      const difference =
        this._text.charCodeAt(start + index) - pattern.charCodeAt(index);
      if (difference !== 0) {
        return difference < 0 ? -1 : 1;
      }
    }
    if (limit < pattern.length) {
      return -1;
    }
    return 0;
  }

  /** O(n + m): generalized suffix array over both texts. */
  private generalizedLongestCommonSubstring(otherText: string): CommonSubstring {
    const firstLength = this._text.length;
    const secondLength = otherText.length;
    if (firstLength === 0 || secondLength === 0) {
      return { startA: 0, startB: 0, length: 0 };
    }
    const secondStart = firstLength + 1;
    const total = firstLength + 1 + secondLength + 1;
    const combined = new Int32Array(total);
    for (let index = 0; index < firstLength; index++) {
      combined[index] = this._text.charCodeAt(index) + 2;
    }
    combined[firstLength] = 1;
    for (let index = 0; index < secondLength; index++) {
      combined[secondStart + index] = otherText.charCodeAt(index) + 2;
    }
    combined[total - 1] = 0;
    const combinedSa = buildSuffixArraySais(combined);
    const combinedLcp = kasaiLcp(combined, combinedSa);
    const combinedRank = new Int32Array(total);
    for (let row = 0; row < total; row++) {
      combinedRank[combinedSa[row] as number] = row;
    }

    let bestLength = 0;
    let bestStartA = 0;
    const consider = (row: number, length: number): void => {
      const index = combinedSa[row] as number;
      if (index >= firstLength) {
        return;
      }
      if (
        length > bestLength ||
        (length === bestLength && index < bestStartA)
      ) {
        bestLength = length;
        bestStartA = index;
      }
    };

    let lastB = -1;
    let nearest = Number.POSITIVE_INFINITY;
    for (let row = 0; row < total; row++) {
      const index = combinedSa[row] as number;
      if (index >= secondStart) {
        lastB = row;
        nearest = Number.POSITIVE_INFINITY;
        continue;
      }
      if (row > 0) {
        nearest = Math.min(nearest, combinedLcp[row] as number);
      }
      if (index < firstLength) {
        consider(row, lastB >= 0 ? nearest : 0);
      }
    }

    lastB = -1;
    nearest = Number.POSITIVE_INFINITY;
    for (let row = total - 1; row >= 0; row--) {
      const index = combinedSa[row] as number;
      if (index >= secondStart) {
        lastB = row;
        nearest = Number.POSITIVE_INFINITY;
        continue;
      }
      if (row + 1 < total) {
        nearest = Math.min(nearest, combinedLcp[row + 1] as number);
      }
      if (index < firstLength) {
        consider(row, lastB >= 0 ? nearest : 0);
      }
    }

    if (bestLength === 0) {
      return { startA: 0, startB: 0, length: 0 };
    }

    const anchor = combinedRank[bestStartA] as number;
    let left = anchor;
    let right = anchor;
    while (left > 0 && (combinedLcp[left] as number) >= bestLength) {
      left--;
    }
    while (
      right + 1 < total &&
      (combinedLcp[right + 1] as number) >= bestLength
    ) {
      right++;
    }
    let bestStartB = -1;
    for (let row = left; row <= right; row++) {
      const index = combinedSa[row] as number;
      if (index >= secondStart) {
        const position = index - secondStart;
        if (bestStartB < 0 || position < bestStartB) {
          bestStartB = position;
        }
      }
    }
    if (bestStartB < 0) {
      return { startA: 0, startB: 0, length: 0 };
    }
    return { startA: bestStartA, startB: bestStartB, length: bestLength };
  }

  /** O(n log n · contains) fallback for a `StringIndex` that does not expose its text. */
  private searchedLongestCommonSubstring(other: StringIndex): CommonSubstring {
    const contains = (pattern: string): boolean => {
      try {
        return other.contains(pattern);
      } catch (error) {
        if (error instanceof RangeError) {
          return false;
        }
        throw error;
      }
    };
    const search = (pattern: string): number[] => {
      try {
        return other.search(pattern);
      } catch (error) {
        if (error instanceof RangeError) {
          return [];
        }
        throw error;
      }
    };
    const text = this._text;
    let bestLength = 0;
    let bestStartA = 0;
    let bestStartB = 0;
    for (let start = 0; start < text.length; start++) {
      let low = 0;
      let high = text.length - start;
      while (low < high) {
        const middle = (low + high + 1) >> 1;
        if (contains(text.slice(start, start + middle))) {
          low = middle;
        } else {
          high = middle - 1;
        }
      }
      if (low === 0) {
        continue;
      }
      const positions = search(text.slice(start, start + low));
      let startB = Number.POSITIVE_INFINITY;
      for (const position of positions) {
        if (position < startB) {
          startB = position;
        }
      }
      if (startB === Number.POSITIVE_INFINITY) {
        startB = 0;
      }
      if (
        low > bestLength ||
        (low === bestLength &&
          (start < bestStartA || (start === bestStartA && startB < bestStartB)))
      ) {
        bestLength = low;
        bestStartA = start;
        bestStartB = startB;
      }
    }
    return { startA: bestStartA, startB: bestStartB, length: bestLength };
  }
}
