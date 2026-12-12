import type { MatcherAlphabet, MatcherOptions } from "./types.ts";

const ALPHABETS: readonly MatcherAlphabet[] = ["binary", "ascii", "unicode"];

/** Resolved, always-present matcher options. */
export interface ResolvedMatcherOptions {
  readonly alphabet: MatcherAlphabet;
  readonly caseSensitive: boolean;
  readonly overlapping: boolean;
}

/** Preprocessed pattern shared by every matcher. */
export interface PreparedPattern {
  readonly units: readonly string[];
  readonly keys: readonly string[];
  readonly symbols: Int32Array;
  readonly index: ReadonlyMap<string, number>;
  readonly alphabetSize: number;
}

/** Text encoded against one prepared pattern's alphabet. */
export interface PreparedText {
  readonly symbols: Int32Array;
  readonly length: number;
}

/**
 * O(1): validates an optional options object and fills in the defaults
 * (`unicode`, case sensitive, overlapping).
 */
export function resolveMatcherOptions(
  options?: MatcherOptions,
): ResolvedMatcherOptions {
  if (options === undefined) {
    return { alphabet: "unicode", caseSensitive: true, overlapping: true };
  }
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("matcher options must be an object");
  }
  const alphabet = options.alphabet ?? "unicode";
  if (!ALPHABETS.includes(alphabet)) {
    throw new TypeError(`alphabet must be one of ${ALPHABETS.join(", ")}`);
  }
  const caseSensitive = options.caseSensitive ?? true;
  if (typeof caseSensitive !== "boolean") {
    throw new TypeError("caseSensitive must be a boolean");
  }
  const overlapping = options.overlapping ?? true;
  if (typeof overlapping !== "boolean") {
    throw new TypeError("overlapping must be a boolean");
  }
  return { alphabet, caseSensitive, overlapping };
}

/**
 * O(1): case-folds one Unicode code point. Folding is length-preserving: when
 * `toLowerCase()` would change the UTF-16 length (for example `"İ"`), the
 * original code point is kept. This matches the rule used by the trie modules,
 * so match offsets stay aligned across the library.
 */
export function foldSymbol(char: string, caseSensitive: boolean): string {
  if (caseSensitive) {
    return char;
  }
  const folded = char.toLowerCase();
  return folded.length === char.length ? folded : char;
}

/**
 * O(L): validates that every code unit in `text` belongs to `alphabet`. The
 * empty string always passes. Throws `RangeError` naming the offending
 * position.
 */
export function assertAlphabetText(
  text: string,
  alphabet: MatcherAlphabet,
  name: string,
): void {
  if (alphabet === "unicode") {
    return;
  }
  const limit = alphabet === "binary" ? 2 : 0x80;
  for (let index = 0; index < text.length; index++) {
    const code = text.charCodeAt(index);
    if (alphabet === "binary") {
      if (code !== 0x30 && code !== 0x31) {
        throw new RangeError(`${name} must contain only '0' and '1' at index ${index}`);
      }
    } else if (code >= limit) {
      throw new RangeError(`${name} must be ASCII at index ${index}`);
    }
  }
}

/**
 * O(L): splits a string into the units the matcher compares. Code-point mode
 * keeps surrogate pairs together; the other alphabets use code units.
 */
export function splitUnits(
  text: string,
  alphabet: MatcherAlphabet,
): string[] {
  if (alphabet === "unicode") {
    return Array.from(text);
  }
  const units: string[] = new Array(text.length);
  for (let index = 0; index < text.length; index++) {
    units[index] = text.charAt(index);
  }
  return units;
}

/** O(L): folds an array of units one code point at a time. */
export function foldUnits(
  units: readonly string[],
  caseSensitive: boolean,
): string[] {
  const keys: string[] = new Array(units.length);
  for (let index = 0; index < units.length; index++) {
    keys[index] = foldSymbol(units[index] as string, caseSensitive);
  }
  return keys;
}

/**
 * O(m): validates the pattern, splits it into units, and interns its symbols so
 * every algorithm can compare small integers instead of strings.
 */
export function preparePattern(
  pattern: string,
  options: ResolvedMatcherOptions,
): PreparedPattern {
  if (typeof pattern !== "string") {
    throw new TypeError("pattern must be a string");
  }
  assertAlphabetText(pattern, options.alphabet, "pattern");
  if (pattern.length === 0) {
    throw new RangeError("pattern must not be empty");
  }
  const units = splitUnits(pattern, options.alphabet);
  const keys = foldUnits(units, options.caseSensitive);
  const index = new Map<string, number>();
  const symbols = new Int32Array(units.length);
  for (let position = 0; position < keys.length; position++) {
    const key = keys[position] as string;
    let symbol = index.get(key);
    if (symbol === undefined) {
      symbol = index.size;
      index.set(key, symbol);
    }
    symbols[position] = symbol;
  }
  return {
    units,
    keys,
    symbols,
    index,
    alphabetSize: index.size,
  };
}

/**
 * O(n): validates the text and encodes each symbol against the pattern's
 * alphabet. Symbols that cannot occur in the pattern become `-1`.
 */
export function prepareText(
  text: string,
  pattern: PreparedPattern,
  options: ResolvedMatcherOptions,
): PreparedText {
  if (typeof text !== "string") {
    throw new TypeError("text must be a string");
  }
  assertAlphabetText(text, options.alphabet, "text");
  const units = splitUnits(text, options.alphabet);
  const symbols = new Int32Array(units.length);
  for (let position = 0; position < units.length; position++) {
    const key = foldSymbol(units[position] as string, options.caseSensitive);
    symbols[position] = pattern.index.get(key) ?? -1;
  }
  return { symbols, length: units.length };
}

/**
 * O(n): validates text and returns folded keys without reference to any one
 * pattern. Used by `RabinKarp.multi` to hash many patterns in one scan.
 */
export function prepareTextKeys(
  text: string,
  options: ResolvedMatcherOptions,
  name = "text",
): string[] {
  if (typeof text !== "string") {
    throw new TypeError(`${name} must be a string`);
  }
  assertAlphabetText(text, options.alphabet, name);
  return foldUnits(splitUnits(text, options.alphabet), options.caseSensitive);
}

/** O(m): validates and folds a pattern into keys for `RabinKarp.multi`. */
export function preparePatternKeys(
  pattern: string,
  options: ResolvedMatcherOptions,
): string[] {
  if (typeof pattern !== "string") {
    throw new TypeError("pattern must be a string");
  }
  assertAlphabetText(pattern, options.alphabet, "pattern");
  if (pattern.length === 0) {
    throw new RangeError("pattern must not be empty");
  }
  return foldUnits(splitUnits(pattern, options.alphabet), options.caseSensitive);
}

/**
 * O(1): validates an optional `from` offset. Missing means zero; negative or
 * non-integer offsets throw.
 */
export function normalizeFrom(from?: number): number {
  if (from === undefined) {
    return 0;
  }
  if (typeof from !== "number" || !Number.isInteger(from)) {
    throw new TypeError("from must be an integer");
  }
  if (from < 0) {
    throw new RangeError("from must not be negative");
  }
  return from;
}
