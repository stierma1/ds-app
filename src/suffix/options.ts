import type { SuffixAlphabet, SuffixOptions } from "./types.ts";

const ALPHABETS: readonly SuffixAlphabet[] = ["binary", "ascii", "unicode"];

/** Resolved, always-present suffix options. */
export interface ResolvedSuffixOptions {
  readonly alphabet: SuffixAlphabet;
  readonly terminator: string;
}

/**
 * O(1): validates optional suffix options and fills in the defaults (`unicode`, `"\0"`).
 * Throws `TypeError` when the options value is not an object, the alphabet is unknown, or the
 * terminator is not a string; throws `RangeError` when the terminator is not exactly one code unit.
 */
export function resolveSuffixOptions(options?: SuffixOptions): ResolvedSuffixOptions {
  if (options === undefined) {
    return { alphabet: "unicode", terminator: "\0" };
  }
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("suffix options must be an object");
  }
  const alphabet = options.alphabet ?? "unicode";
  if (!ALPHABETS.includes(alphabet)) {
    throw new TypeError(`alphabet must be one of ${ALPHABETS.join(", ")}`);
  }
  const terminator = options.terminator ?? "\0";
  if (typeof terminator !== "string") {
    throw new TypeError("terminator must be a string");
  }
  if (terminator.length !== 1) {
    throw new RangeError("terminator must be exactly one code unit");
  }
  return { alphabet, terminator };
}

/**
 * O(1): merges serialized suffix options with explicit overrides. Only defined override fields win,
 * so `{ alphabet: undefined }` cannot erase the options stored in the payload. Throws `TypeError`
 * when an override value is not an object.
 */
export function mergeSuffixOptions(
  serialized: SuffixOptions,
  overrides?: SuffixOptions,
): SuffixOptions {
  if (overrides === undefined) {
    return { ...serialized };
  }
  if (overrides === null || typeof overrides !== "object" || Array.isArray(overrides)) {
    throw new TypeError("suffix options must be an object");
  }
  const merged: SuffixOptions = { ...serialized };
  if (overrides.alphabet !== undefined) {
    merged.alphabet = overrides.alphabet;
  }
  if (overrides.terminator !== undefined) {
    merged.terminator = overrides.terminator;
  }
  return merged;
}

/**
 * O(n): rejects text outside the configured alphabet and text that already contains the
 * terminator, which must stay unique so every suffix ends at its own leaf.
 */
export function assertSuffixText(
  text: string,
  options: ResolvedSuffixOptions,
  name = "text",
): void {
  if (typeof text !== "string") {
    throw new TypeError(`${name} must be a string`);
  }
  assertAlphabet(text, options.alphabet, name);
  if (text.includes(options.terminator)) {
    throw new RangeError(`${name} must not contain the terminator`);
  }
}

/** O(m): validates a pattern argument against the configured alphabet. */
export function assertSuffixPattern(
  pattern: string,
  options: ResolvedSuffixOptions,
  name = "pattern",
): void {
  if (typeof pattern !== "string") {
    throw new TypeError(`${name} must be a string`);
  }
  assertAlphabet(pattern, options.alphabet, name);
}

/** O(m): checks every code unit against the alphabet and names the offending position. */
export function assertAlphabet(
  text: string,
  alphabet: SuffixAlphabet,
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
