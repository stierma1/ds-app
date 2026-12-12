import type { MatcherAlphabet, MatcherOptions } from "./types.ts";

const ALPHABETS: readonly MatcherAlphabet[] = ["binary", "ascii", "unicode"];

/** Resolved, always-present matcher options. */
export interface ResolvedMatcherOptions {
  readonly alphabet: MatcherAlphabet;
  readonly caseSensitive: boolean;
  readonly overlapping: boolean;
}

/**
 * Interned pattern alphabet. `other` maps every folded code point that occurs
 * in a pattern to its small-integer symbol; `ascii` caches the lookup for raw
 * code units below `0x80` so the hot loops avoid the map for ASCII text.
 * Space is O(σ) for the pattern alphabet plus a constant 128-entry cache.
 */
export class SymbolTable {
  readonly caseSensitive: boolean;
  readonly ascii: Int32Array = new Int32Array(0x80).fill(-1);
  readonly other: Map<number, number> = new Map();

  constructor(caseSensitive: boolean) {
    this.caseSensitive = caseSensitive;
  }

  /** O(1): number of distinct symbols. */
  get size(): number {
    return this.other.size;
  }

  /** O(1) expected: symbol for an already folded code point, adding it if new. */
  intern(folded: number): number {
    let symbol = this.other.get(folded);
    if (symbol === undefined) {
      symbol = this.other.size;
      this.other.set(folded, symbol);
      if (folded < 0x80) {
        this.ascii[folded] = symbol;
        if (!this.caseSensitive && folded >= 0x61 && folded <= 0x7a) {
          this.ascii[folded - 0x20] = symbol;
        }
      }
    }
    return symbol;
  }

  /** O(1) expected: symbol of a raw (unfolded) code point, or `-1`. */
  lookup(code: number): number {
    if (code < 0x80) {
      return this.ascii[code] as number;
    }
    return this.other.get(foldCode(code, this.caseSensitive)) ?? -1;
  }
}

/** Preprocessed pattern shared by every matcher. */
export interface PreparedPattern {
  readonly units: readonly string[];
  /** Folded code point (code unit outside Unicode mode) of each unit. */
  readonly keys: readonly number[];
  readonly symbols: Int32Array;
  readonly index: SymbolTable;
  readonly alphabetSize: number;
}

/**
 * Lazy symbol view of a text. Nothing proportional to the text is allocated:
 * code-unit alphabets, and Unicode texts without surrogates, read
 * `charCodeAt` directly. A Unicode text containing surrogates is decoded
 * forward into a ring of `window` symbols, so callers may read any index in
 * `[hi - window + 1, ...)` where `hi` is the largest index read so far. Every
 * matcher reads inside a sliding window of at most `m + 1` symbols whose start
 * never moves backwards, so `window = m + 1` suffices.
 */
export class TextView {
  /** Number of symbols (code points in Unicode mode). */
  readonly length: number;
  private readonly text: string;
  private readonly table: SymbolTable;
  private readonly ascii: Int32Array;
  private readonly ring: Int32Array | null;
  private decoded = 0;
  private unit = 0;

  constructor(
    text: string,
    table: SymbolTable,
    alphabet: MatcherAlphabet,
    window: number,
  ) {
    this.text = text;
    this.table = table;
    this.ascii = table.ascii;
    let length = text.length;
    let surrogates = false;
    if (alphabet === "unicode") {
      for (let index = 0; index < text.length; index++) {
        const code = text.charCodeAt(index);
        if (code >= 0xd800 && code <= 0xdfff) {
          surrogates = true;
          if (code <= 0xdbff && index + 1 < text.length) {
            const next = text.charCodeAt(index + 1);
            if (next >= 0xdc00 && next <= 0xdfff) {
              length--;
              index++;
            }
          }
        }
      }
    }
    this.length = length;
    this.ring = surrogates ? new Int32Array(Math.max(1, Math.min(window, length))) : null;
  }

  /** O(1) amortized: symbol at `index` (`-1` when it is not in the pattern). */
  at(index: number): number {
    if (this.ring === null) {
      const code = this.text.charCodeAt(index);
      return code < 0x80 ? (this.ascii[code] as number) : this.table.lookup(code);
    }
    return this.decodeAt(index);
  }

  /** O(1) amortized: ring-buffer read for Unicode texts with surrogates. */
  private decodeAt(index: number): number {
    const ring = this.ring as Int32Array;
    const capacity = ring.length;
    if (index < this.decoded) {
      if (index < this.decoded - capacity) {
        throw new Error("text view read outside its window");
      }
      return ring[index % capacity] as number;
    }
    const text = this.text;
    while (this.decoded <= index) {
      const code = text.codePointAt(this.unit) as number;
      this.unit += code > 0xffff ? 2 : 1;
      ring[this.decoded % capacity] = this.table.lookup(code);
      this.decoded++;
    }
    return ring[index % capacity] as number;
  }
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
 * O(1): case-folds one code point. Folding is length-preserving: when
 * `toLowerCase()` would change the UTF-16 length (for example `"İ"`), the
 * original code point is kept. This matches the rule used by the trie modules,
 * so match offsets stay aligned across the library.
 */
export function foldCode(code: number, caseSensitive: boolean): number {
  if (caseSensitive) {
    return code;
  }
  if (code < 0x80) {
    return code >= 0x41 && code <= 0x5a ? code + 0x20 : code;
  }
  const char = String.fromCodePoint(code);
  const folded = char.toLowerCase();
  return folded.length === char.length ? (folded.codePointAt(0) as number) : code;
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

/**
 * O(m): validates the pattern, splits it into units, and interns its folded
 * symbols into `table` (a fresh one by default) so every algorithm compares
 * small integers instead of strings.
 */
export function preparePattern(
  pattern: string,
  options: ResolvedMatcherOptions,
  table: SymbolTable = new SymbolTable(options.caseSensitive),
): PreparedPattern {
  if (typeof pattern !== "string") {
    throw new TypeError("pattern must be a string");
  }
  assertAlphabetText(pattern, options.alphabet, "pattern");
  if (pattern.length === 0) {
    throw new RangeError("pattern must not be empty");
  }
  const units = splitUnits(pattern, options.alphabet);
  const keys: number[] = new Array(units.length);
  const symbols = new Int32Array(units.length);
  for (let position = 0; position < units.length; position++) {
    const unit = units[position] as string;
    const code = options.alphabet === "unicode"
      ? (unit.codePointAt(0) as number)
      : unit.charCodeAt(0);
    const key = foldCode(code, options.caseSensitive);
    keys[position] = key;
    symbols[position] = table.intern(key);
  }
  return {
    units,
    keys,
    symbols,
    index: table,
    alphabetSize: table.size,
  };
}

/**
 * O(n) time, O(window) extra space: validates the text and returns a lazy
 * symbol view against `table` (see `TextView`).
 */
export function prepareText(
  text: string,
  table: SymbolTable,
  options: ResolvedMatcherOptions,
  window: number,
): TextView {
  if (typeof text !== "string") {
    throw new TypeError("text must be a string");
  }
  assertAlphabetText(text, options.alphabet, "text");
  return new TextView(text, table, options.alphabet, window);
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
