import type { TrieAlphabet, TrieOptions } from "./types.ts";

const ALPHABETS: readonly TrieAlphabet[] = ["binary", "ascii", "unicode"];

/** Resolved, always-present trie options. */
export interface ResolvedTrieOptions {
  readonly alphabet: TrieAlphabet;
  readonly caseSensitive: boolean;
}

/**
 * O(1): validates an optional options object and fills in the defaults (`unicode`, case
 * sensitive). Throws `TypeError` for unknown alphabets or non-boolean flags.
 */
export function resolveTrieOptions(options?: TrieOptions): ResolvedTrieOptions {
  if (options === undefined) {
    return { alphabet: "unicode", caseSensitive: true };
  }
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("trie options must be an object");
  }
  const alphabet = options.alphabet ?? "unicode";
  if (!ALPHABETS.includes(alphabet)) {
    throw new TypeError(`alphabet must be one of ${ALPHABETS.join(", ")}`);
  }
  const caseSensitive = options.caseSensitive ?? true;
  if (typeof caseSensitive !== "boolean") {
    throw new TypeError("caseSensitive must be a boolean");
  }
  return { alphabet, caseSensitive };
}

/**
 * O(L): validates that every code unit in `text` belongs to `alphabet`. The empty string always
 * passes. Throws `RangeError` naming the offending position.
 */
export function assertAlphabet(
  text: string,
  alphabet: TrieAlphabet,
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
 * O(1): case-folds one Unicode code point. Folding is length-preserving: when `toLowerCase()`
 * would change the UTF-16 length (for example `"İ"`), the original code point is kept. Every trie
 * and Aho-Corasick use this same rule, so their canonical strings and match offsets agree.
 */
export function foldSymbol(char: string, caseSensitive: boolean): string {
  if (caseSensitive) {
    return char;
  }
  const folded = char.toLowerCase();
  return folded.length === char.length ? folded : char;
}

/**
 * O(L): case-folds a whole string one code point at a time. Unlike `toLowerCase()`, this is not
 * context sensitive, so a Greek capital sigma always folds to `σ` and a prefix folds to a prefix of
 * the folded key.
 */
export function foldTrieKey(key: string): string {
  let folded = "";
  for (const char of key) {
    folded += foldSymbol(char, false);
  }
  return folded;
}

/**
 * O(L): checks the argument type, applies case folding when requested, and validates the
 * alphabet. The returned string is the canonical key stored by every trie.
 */
export function normalizeTrieKey(
  key: string,
  options: ResolvedTrieOptions,
  name = "key",
): string {
  if (typeof key !== "string") {
    throw new TypeError(`${name} must be a string`);
  }
  const normalized = options.caseSensitive ? key : foldTrieKey(key);
  assertAlphabet(normalized, options.alphabet, name);
  return normalized;
}

/**
 * O(1): merges serialized normalization options with explicit overrides. Only defined override
 * fields win, so `{ alphabet: undefined }` cannot erase the alphabet stored in the payload.
 */
export function mergeTrieOptions(
  serialized: TrieOptions,
  overrides?: TrieOptions,
): TrieOptions {
  if (overrides === undefined) {
    return { ...serialized };
  }
  if (overrides === null || typeof overrides !== "object" || Array.isArray(overrides)) {
    throw new TypeError("trie options must be an object");
  }
  const merged: TrieOptions = { ...serialized };
  if (overrides.alphabet !== undefined) {
    merged.alphabet = overrides.alphabet;
  }
  if (overrides.caseSensitive !== undefined) {
    merged.caseSensitive = overrides.caseSensitive;
  }
  return merged;
}
