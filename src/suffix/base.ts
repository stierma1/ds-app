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
   * O(n): validates the text, encodes it into positive ranks plus a unique smallest sentinel, and
   * asks the subclass to rebuild its index.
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
   * O(n): stores a suffix array over `_text`, derives ranks, the Kasai LCP array, and the RMQ
   * preprocessing used by `lcp`.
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
    this.buildRmq();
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

  /** O(1): true when the text contains at least one occurrence of `pattern`. */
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
   * the suffix that starts at position zero. `last.length === textLength + 1`.
   */
  bwt(): BurrowsWheelerTransform {
    const n = this._text.length;
    if (n === 0) {
      return { last: this.options.terminator, primaryIndex: 0 };
    }
    const chars: string[] = new Array(n + 1);
    for (let row = 0; row <= n; row++) {
      const start = row === 0 ? n : (this.suffixArrayValues[row - 1] as number);
      const previous = start === 0 ? n : start - 1;
      chars[row] = previous === n ? this.options.terminator : (this._text[previous] as string);
    }
    return {
      last: chars.join(""),
      primaryIndex: (this.rankValues[0] as number) + 1,
    };
  }

  /** O(n): checks the suffix permutation, suffix order, and Kasai LCP consistency. */
  override validate(): true | string {
    const n = this._text.length;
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
    for (let index = 1; index < n; index++) {
      const previous = this.suffixArrayValues[index - 1] as number;
      const current = this.suffixArrayValues[index] as number;
      if (this.compareSuffixStarts(previous, current) >= 0) {
        return `suffixes at ${previous} and ${current} are misordered`;
      }
    }
    if (this.lcpValues.length !== n) {
      return `LCP length ${this.lcpValues.length} does not match text length ${n}`;
    }
    if (n > 0 && this.lcpValues[0] !== 0) {
      return "LCP[0] must be zero";
    }
    const expected = kasaiLcp(this.codes, this.suffixArrayValues);
    for (let index = 0; index < n; index++) {
      if (this.lcpValues[index] !== expected[index]) {
        return `LCP[${index}] is inconsistent`;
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

  /** O(n): builds the sparse table over the LCP array. */
  private buildRmq(): void {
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

  /** O(m): first suffix-array row whose suffix is not less than `pattern`. */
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

  /** O(m): first suffix-array row whose suffix is greater than `pattern`. */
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

  /** O(n): direct suffix comparison used by `validate`. */
  private compareSuffixStarts(left: number, right: number): number {
    const n = this._text.length;
    let leftIndex = left;
    let rightIndex = right;
    while (leftIndex < n && rightIndex < n) {
      const difference =
        (this.codes[leftIndex] as number) - (this.codes[rightIndex] as number);
      if (difference !== 0) {
        return difference < 0 ? -1 : 1;
      }
      leftIndex++;
      rightIndex++;
    }
    if (leftIndex === n && rightIndex === n) {
      return 0;
    }
    return leftIndex === n ? -1 : 1;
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

    let bestLength = 0;
    let bestStartA = 0;
    let bestStartB = 0;
    const secondEnd = secondStart + secondLength;
    for (let row = 1; row < total; row++) {
      const left = combinedSa[row - 1] as number;
      const right = combinedSa[row] as number;
      const length = combinedLcp[row] as number;
      const leftIsA = left < firstLength;
      const rightIsA = right < firstLength;
      const leftIsB = left >= secondStart && left < secondEnd;
      const rightIsB = right >= secondStart && right < secondEnd;
      let startA = -1;
      let startB = -1;
      if (leftIsA && rightIsB) {
        startA = left;
        startB = right - secondStart;
      } else if (rightIsA && leftIsB) {
        startA = right;
        startB = left - secondStart;
      } else {
        continue;
      }
      if (
        length > bestLength ||
        (length === bestLength &&
          (startA < bestStartA ||
            (startA === bestStartA && startB < bestStartB)))
      ) {
        bestLength = length;
        bestStartA = startA;
        bestStartB = startB;
      }
    }
    return { startA: bestStartA, startB: bestStartB, length: bestLength };
  }

  /** O(n log n · contains) fallback for a `StringIndex` that does not expose its text. */
  private searchedLongestCommonSubstring(other: StringIndex): CommonSubstring {
    const text = this._text;
    let bestLength = 0;
    let bestStartA = 0;
    let bestStartB = 0;
    for (let start = 0; start < text.length; start++) {
      let low = 0;
      let high = text.length - start;
      while (low < high) {
        const middle = (low + high + 1) >> 1;
        if (other.contains(text.slice(start, start + middle))) {
          low = middle;
        } else {
          high = middle - 1;
        }
      }
      if (low === 0) {
        continue;
      }
      const positions = other.search(text.slice(start, start + low));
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
