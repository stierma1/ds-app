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
  const normalized = options.caseSensitive ? key : key.toLowerCase();
  assertAlphabet(normalized, options.alphabet, name);
  return normalized;
}

/**
 * O(1): case-folds one code unit without changing the text length. Used by Aho-Corasick so match
 * offsets stay aligned with the original text even when a whole-string `toLowerCase()` would
 * expand a character.
 */
export function foldCodeUnit(char: string, caseSensitive: boolean): string {
  if (caseSensitive) {
    return char;
  }
  const folded = char.toLowerCase();
  return folded.length === 0 ? char : folded;
}
