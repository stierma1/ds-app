import type { StringIndex } from "../core/index.ts";

/** Character universe accepted by a suffix index. */
export type SuffixAlphabet = "binary" | "ascii" | "unicode";

/** Construction options shared by every suffix structure. */
export interface SuffixOptions {
  /**
   * Human-facing terminator used by `bwt()` and as the name of the unique sentinel that ends every
   * suffix; defaults to `"\0"`. Internally the text is encoded as positive ranks plus a sentinel
   * `0`, so this option never affects suffix order. It must be one code unit and must not occur in
   * the text; the BWT places it at its normal lexicographic position.
   */
  terminator?: string;
  /** Reject text and patterns outside the selected alphabet; defaults to `unicode`. */
  alphabet?: SuffixAlphabet;
}

/** Construction options for {@link SuffixArray}. */
export interface SuffixArrayOptions extends SuffixOptions {
  /** Suffix-array construction algorithm; defaults to `sais`. */
  algorithm?: "doubling" | "sais";
}

/** Offset of the longest common substring between two texts. */
export interface CommonSubstring {
  startA: number;
  startB: number;
  length: number;
}

/** Burrows-Wheeler last column, including the terminator, and the suffix-0 row. */
export interface BurrowsWheelerTransform {
  last: string;
  primaryIndex: number;
}

/**
 * Index over a fixed text for substring search and string analysis. Extends the shared
 * `StringIndex` contract with suffix-specific queries. The indexed `text` is exposed for
 * cross-index operations such as {@link SuffixIndex.longestCommonSubstring}.
 */
export interface SuffixIndex extends StringIndex {
  readonly text: string;
  longestCommonSubstring(other: StringIndex): CommonSubstring;
  lcp(i: number, j: number): number;
  bwt(): BurrowsWheelerTransform;
}
