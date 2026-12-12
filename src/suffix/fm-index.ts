import { WaveletTree } from "../succinct/index.ts";
import { buildSuffixArraySais } from "./algorithms.ts";
import { SuffixBase } from "./base.ts";
import { mergeSuffixOptions } from "./options.ts";
import { asPayloadError, readSuffixPayload } from "./serialization.ts";
import type { BurrowsWheelerTransform, SuffixOptions } from "./types.ts";

/** Rows between adjacent sampled suffix-array positions; see `FMIndex.locate`. */
const SAMPLE_RATE = 32;

interface BwtLayout {
  /** Sorted suffix starts of the text plus its terminator; length is `textLength + 1`. */
  suffixOrder: Int32Array;
  /** Code unit to BWT symbol in lexicographic order; `-1` for absent code units. */
  symbolOf: Int32Array;
  /** BWT symbol to its one-code-unit character. */
  symbolChars: string[];
  /** Number of distinct BWT symbols, including the terminator. */
  alphabetSize: number;
  terminatorCode: number;
}

/**
 * FM-index over a fixed text: a Burrows-Wheeler transform stored in a Part 26 wavelet tree plus
 * a cumulative symbol table and sampled suffix-array positions. Pattern counting walks the pattern
 * right to left through `C` and wavelet `rank`, so it never scans the text. Reporting locates each
 * matched row with the backward LF mapping, walking at most `SAMPLE_RATE` steps to a sampled
 * suffix-array position. The inherited suffix array and Kasai LCP array back the rest of the
 * `SuffixIndex` contract (`suffixArray`, `lcpArray`, `lcp`, longest repeat and common substring).
 */
export class FMIndex extends SuffixBase {
  private alphabetSize = 0;
  private cumulative: Int32Array = new Int32Array(0);
  private wavelet!: WaveletTree;
  private sampleValues: Int32Array = new Int32Array(0);
  private sampleRate = 1;
  private primaryIndex = 0;
  private terminatorCode = 0;
  private symbolOf: Int32Array = new Int32Array(0x10000).fill(-1);
  private symbolChars: string[] = [];

  constructor(text: string, options?: SuffixOptions) {
    super(options);
    this.initialize(text);
  }

  protected override get serializationType(): string {
    return "FMIndex";
  }

  /** O(n log σ): SA-IS over the text, then the BWT wavelet tree and its directories. */
  protected override rebuild(): void {
    const full = buildSuffixArraySais(this.codes);
    // The shared contract stores the suffix array over the text plus the internal smallest
    // sentinel, which is independent of the human-facing terminator used by the BWT.
    this.loadSuffixArray(full.slice(1));
    this.buildIndex();
  }

  /** O(m log σ): true when the text contains at least one occurrence of `pattern`. */
  override contains(pattern: string): boolean {
    this.assertPattern(pattern);
    return this.searchInterval(pattern) !== null;
  }

  /** O(m log σ): number of occurrences without locating them. */
  override count(pattern: string): number {
    this.assertPattern(pattern);
    const interval = this.searchInterval(pattern);
    return interval === null ? 0 : interval.right - interval.left;
  }

  /** O(m log σ + k log k): occurrence starts in ascending order. */
  override search(pattern: string): number[] {
    this.assertPattern(pattern);
    const interval = this.searchInterval(pattern);
    if (interval === null) {
      return [];
    }
    const positions: number[] = [];
    for (let row = interval.left; row < interval.right; row++) {
      positions.push(this.locate(row));
    }
    positions.sort((left, right) => left - right);
    return positions;
  }

  /** O(n log σ): the stored BWT and the row of suffix zero. */
  override bwt(): BurrowsWheelerTransform {
    const length = this._text.length + 1;
    const chars = new Array<string>(length);
    for (let row = 0; row < length; row++) {
      chars[row] = this.symbolChars[this.wavelet.access(row)] as string;
    }
    return { last: chars.join(""), primaryIndex: this.primaryIndex };
  }

  /** O(n log σ): checks the shared suffix/LCP invariants and the BWT, cumulative, and sample data. */
  override validate(): true | string {
    const shared = super.validate();
    if (shared !== true) {
      return shared;
    }
    const length = this._text.length + 1;
    if (this.wavelet.length !== length) {
      return "FM-index BWT length is inconsistent";
    }
    if (this.wavelet.alphabetSize !== this.alphabetSize) {
      return "FM-index alphabet size is inconsistent";
    }
    if (this.cumulative.length !== this.alphabetSize) {
      return "FM-index cumulative table has the wrong length";
    }
    if (this.sampleValues.length !== length) {
      return "FM-index sample table has the wrong length";
    }
    const waveletStatus = this.wavelet.validate();
    if (waveletStatus !== true) {
      return `FM-index wavelet tree: ${waveletStatus}`;
    }

    const layout = this.buildLayout();
    if (layout.terminatorCode !== this.terminatorCode) {
      return "FM-index terminator is inconsistent";
    }
    if (layout.alphabetSize !== this.alphabetSize) {
      return "FM-index alphabet size is inconsistent";
    }
    for (let code = 0; code < 0x10000; code++) {
      if (layout.symbolOf[code] !== this.symbolOf[code]) {
        return "FM-index symbol table is inconsistent";
      }
    }
    for (let symbol = 0; symbol < this.alphabetSize; symbol++) {
      if (layout.symbolChars[symbol] !== this.symbolChars[symbol]) {
        return "FM-index symbol dictionary is inconsistent";
      }
    }

    const text = this._text;
    const n = text.length;
    const counts = new Int32Array(this.alphabetSize);
    let primary = -1;
    for (let row = 0; row < length; row++) {
      const start = layout.suffixOrder[row] as number;
      if (start === 0) {
        primary = row;
      }
      const previous = start === 0 ? length - 1 : start - 1;
      const code = previous === n ? this.terminatorCode : text.charCodeAt(previous);
      const symbol = layout.symbolOf[code] as number;
      if (this.wavelet.access(row) !== symbol) {
        return `FM-index BWT entry ${row} is inconsistent`;
      }
      counts[symbol] = (counts[symbol] as number) + 1;
      const expectedSample = start % this.sampleRate === 0 ? start : -1;
      if (this.sampleValues[row] !== expectedSample) {
        return `FM-index sample at row ${row} is inconsistent`;
      }
    }

    let running = 0;
    for (let symbol = 0; symbol < this.alphabetSize; symbol++) {
      if (this.cumulative[symbol] !== running) {
        return `FM-index cumulative table entry ${symbol} is inconsistent`;
      }
      running += counts[symbol] as number;
    }
    if (running !== length) {
      return "FM-index cumulative table does not cover the BWT";
    }
    if (primary !== this.primaryIndex) {
      return "FM-index primary index is inconsistent";
    }
    if (this.locate(this.primaryIndex) !== 0) {
      return "FM-index primary index does not locate suffix zero";
    }
    return true;
  }

  static deserialize(json: unknown, options?: SuffixOptions): FMIndex {
    const payload = readSuffixPayload(json, "FMIndex");
    try {
      return new FMIndex(
        payload.text,
        mergeSuffixOptions(payload.options, options),
      );
    } catch (error) {
      throw asPayloadError(error);
    }
  }

  /** O(n log σ): builds the BWT wavelet tree, cumulative table, samples, and primary row. */
  private buildIndex(): void {
    const layout = this.buildLayout();
    const text = this._text;
    const n = text.length;
    const length = n + 1;
    const symbols = new Uint32Array(length);
    const counts = new Int32Array(layout.alphabetSize);
    let primaryIndex = 0;
    for (let row = 0; row < length; row++) {
      const start = layout.suffixOrder[row] as number;
      if (start === 0) {
        primaryIndex = row;
      }
      const previous = start === 0 ? length - 1 : start - 1;
      const code = previous === n ? layout.terminatorCode : text.charCodeAt(previous);
      const symbol = layout.symbolOf[code] as number;
      symbols[row] = symbol;
      counts[symbol] = (counts[symbol] as number) + 1;
    }

    const cumulative = new Int32Array(layout.alphabetSize);
    let running = 0;
    for (let symbol = 0; symbol < layout.alphabetSize; symbol++) {
      cumulative[symbol] = running;
      running += counts[symbol] as number;
    }

    const sampleRate = Math.min(SAMPLE_RATE, length);
    const sampleValues = new Int32Array(length).fill(-1);
    for (let row = 0; row < length; row++) {
      const start = layout.suffixOrder[row] as number;
      if (start % sampleRate === 0) {
        sampleValues[row] = start;
      }
    }

    this.alphabetSize = layout.alphabetSize;
    this.cumulative = cumulative;
    this.wavelet = WaveletTree.fromSequence(symbols, layout.alphabetSize);
    this.sampleValues = sampleValues;
    this.sampleRate = sampleRate;
    this.primaryIndex = primaryIndex;
    this.terminatorCode = layout.terminatorCode;
    this.symbolOf = layout.symbolOf;
    this.symbolChars = layout.symbolChars;
  }

  /**
   * O(n): ranks the text characters and the terminator by code unit, then suffix-sorts the text
   * together with the terminator and a trailing sentinel. The BWT row order is the order of those
   * suffixes; the trailing sentinel row is dropped.
   */
  private buildLayout(): BwtLayout {
    const text = this._text;
    const n = text.length;
    const terminatorCode = this.options.terminator.charCodeAt(0);
    const present = new Uint8Array(0x10000);
    for (let index = 0; index < n; index++) {
      present[text.charCodeAt(index)] = 1;
    }
    present[terminatorCode] = 1;

    const symbolOf = new Int32Array(0x10000).fill(-1);
    const symbolChars: string[] = [];
    let alphabetSize = 0;
    for (let code = 0; code < 0x10000; code++) {
      if (present[code] === 1) {
        symbolOf[code] = alphabetSize;
        symbolChars[alphabetSize] = String.fromCharCode(code);
        alphabetSize++;
      }
    }

    const length = n + 1;
    const codes = new Int32Array(length + 1);
    for (let index = 0; index < n; index++) {
      codes[index] = (symbolOf[text.charCodeAt(index)] as number) + 1;
    }
    codes[n] = (symbolOf[terminatorCode] as number) + 1;
    codes[length] = 0;
    const full = buildSuffixArraySais(codes);
    return {
      suffixOrder: full.subarray(1),
      symbolOf,
      symbolChars,
      alphabetSize,
      terminatorCode,
    };
  }

  /**
   * O(m log σ): backward search. Returns the half-open suffix-array row interval matching the
   * pattern, or `null` when some pattern character is absent or is the terminator.
   */
  private searchInterval(
    pattern: string,
  ): { left: number; right: number } | null {
    const length = this._text.length + 1;
    let left = 0;
    let right = length;
    for (let position = pattern.length - 1; position >= 0; position--) {
      const code = pattern.charCodeAt(position);
      if (code === this.terminatorCode) {
        return null;
      }
      const symbol = this.symbolOf[code] as number;
      if (symbol < 0) {
        return null;
      }
      const base = this.cumulative[symbol] as number;
      left = base + this.wavelet.rank(symbol, left);
      right = base + this.wavelet.rank(symbol, right);
      if (left >= right) {
        return null;
      }
    }
    return { left, right };
  }

  /** O(log σ + SAMPLE_RATE): maps a BWT row to its suffix start through the LF mapping. */
  private locate(row: number): number {
    const length = this._text.length + 1;
    let current = row;
    let steps = 0;
    let sampled = this.sampleValues[current] as number;
    while (sampled < 0) {
      const symbol = this.wavelet.access(current);
      current =
        (this.cumulative[symbol] as number) + this.wavelet.rank(symbol, current);
      steps++;
      if (steps > length) {
        throw new Error("FM-index locate did not reach a sampled position");
      }
      sampled = this.sampleValues[current] as number;
    }
    return (sampled + steps) % length;
  }
}
