/**
 * Character universe accepted by a pattern matcher. `binary` accepts only `0`
 * and `1`, `ascii` accepts code units up to `0x7f`, and `unicode` (the default)
 * accepts every JavaScript string.
 */
export type MatcherAlphabet = "binary" | "ascii" | "unicode";

/** Construction options shared by every single-pattern matcher. */
export interface MatcherOptions {
  /** Reject text and patterns outside the selected alphabet; defaults to `unicode`. */
  alphabet?: MatcherAlphabet;
  /** When `false`, symbols are case-folded one code point at a time; defaults to `true`. */
  caseSensitive?: boolean;
  /** When `false`, `search` reports the leftmost non-overlapping set; defaults to `true`. */
  overlapping?: boolean;
}

/**
 * A preprocessed single-pattern exact matcher. Positions are code-unit offsets
 * unless `alphabet: "unicode"` selects code-point offsets. An empty pattern
 * throws `RangeError` at construction.
 */
export interface PatternMatcher {
  readonly pattern: string;
  /** First occurrence at or after `from`, or `-1` when there is none. */
  first(text: string, from?: number): number;
  /** Ascending occurrence start positions, overlapping unless configured otherwise. */
  search(text: string, from?: number): number[];
  /** Number of occurrences that `search` would report. */
  count(text: string, from?: number): number;
  /** Lazy occurrence iterator; stops the scan as soon as the consumer stops. */
  matches(text: string, from?: number): IterableIterator<number>;
  /** Recomputes the matcher tables and compares them with the stored ones. */
  validate(): true | string;
}
