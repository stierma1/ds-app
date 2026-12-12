import { normalizeFrom } from "./options.ts";

/** O(n): code-unit view of a string for the exported table builders. */
function codeUnits(value: string): Int32Array {
  const units = new Int32Array(value.length);
  for (let index = 0; index < value.length; index++) {
    units[index] = value.charCodeAt(index);
  }
  return units;
}

/**
 * O(n): Knuth-Morris-Pratt failure function over code units. `table[i]` is the
 * length of the longest proper prefix of `pattern[0..i]` that is also a suffix.
 * An empty pattern yields an empty table.
 */
export function failureFunction(pattern: string): Int32Array {
  if (typeof pattern !== "string") {
    throw new TypeError("pattern must be a string");
  }
  return failureTable(codeUnits(pattern));
}

/** O(n): failure table over an already encoded symbol array. */
export function failureTable(pattern: Int32Array): Int32Array {
  const length = pattern.length;
  const table = new Int32Array(length);
  let matched = 0;
  for (let index = 1; index < length; index++) {
    const symbol = pattern[index];
    while (matched > 0 && pattern[matched] !== symbol) {
      matched = table[matched - 1] as number;
    }
    if (pattern[matched] === symbol) {
      matched++;
    }
    table[index] = matched;
  }
  return table;
}

/**
 * O(n): Z array over code units. `z[i]` is the length of the longest common
 * prefix of `s` and `s.slice(i)`. `z[0]` is left as zero.
 */
export function zArray(s: string): Int32Array {
  if (typeof s !== "string") {
    throw new TypeError("s must be a string");
  }
  return zArrayOfSymbols(codeUnits(s));
}

/** O(n): Z array over an already encoded symbol array. */
export function zArrayOfSymbols(symbols: Int32Array): Int32Array {
  const n = symbols.length;
  const z = new Int32Array(n);
  let left = 0;
  let right = 0;
  for (let index = 1; index < n; index++) {
    if (index <= right) {
      const previous = z[index - left] as number;
      const remaining = right - index + 1;
      z[index] = previous < remaining ? previous : remaining;
    }
    let size = z[index] as number;
    while (index + size < n && symbols[size] === symbols[index + size]) {
      size++;
    }
    z[index] = size;
    if (index + size - 1 > right) {
      left = index;
      right = index + size - 1;
    }
  }
  return z;
}

/**
 * Longest pattern handed to the engine's `String.prototype.indexOf`. Engines
 * such as V8 fall back to Boyer-Moore variants that are O(n·m) on periodic
 * inputs, so only patterns of bounded length use the native search (O(n)
 * with a constant factor of at most this many comparisons per text unit).
 */
const NATIVE_PATTERN_LIMIT = 32;

/**
 * O(n + m) time, O(m) extra space: first occurrence of `pattern` in `text` at
 * or after `from`, or `-1`. Matching is case sensitive and positions are
 * code-unit offsets. Short patterns use the native search; longer ones use a
 * Knuth-Morris-Pratt scan over code units so the worst case stays linear.
 */
export function indexOf(text: string, pattern: string, from?: number): number {
  if (typeof text !== "string") {
    throw new TypeError("text must be a string");
  }
  if (typeof pattern !== "string") {
    throw new TypeError("pattern must be a string");
  }
  if (pattern.length === 0) {
    throw new RangeError("pattern must not be empty");
  }
  const start = normalizeFrom(from);
  const length = pattern.length;
  if (start + length > text.length) {
    return -1;
  }
  if (length <= NATIVE_PATTERN_LIMIT) {
    return text.indexOf(pattern, start);
  }
  const units = codeUnits(pattern);
  const failure = failureTable(units);
  let matched = 0;
  for (let index = start; index < text.length; index++) {
    const unit = text.charCodeAt(index);
    while (matched > 0 && units[matched] !== unit) {
      matched = failure[matched - 1] as number;
    }
    if (units[matched] === unit) {
      matched++;
    }
    if (matched === length) {
      return index - length + 1;
    }
  }
  return -1;
}
