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
 * O(n + m): first occurrence of `pattern` in `text` at or after `from`, or
 * `-1`. Matching is case sensitive and positions are code-unit offsets.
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
  if (start > text.length) {
    return -1;
  }
  return text.indexOf(pattern, start);
}
