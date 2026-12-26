/**
 * O(|a| · |b|): Levenshtein edit distance with unit insertion, deletion, and substitution costs.
 * Common prefix and suffix characters are trimmed first.
 */
export function levenshtein(a: string, b: string): number {
  if (typeof a !== "string" || typeof b !== "string") {
    throw new TypeError("levenshtein arguments must be strings");
  }
  if (a === b) {
    return 0;
  }
  let aStart = 0;
  let bStart = 0;
  let aEnd = a.length;
  let bEnd = b.length;
  while (aStart < aEnd && bStart < bEnd && a[aStart] === b[bStart]) {
    aStart++;
    bStart++;
  }
  while (aEnd > aStart && bEnd > bStart && a[aEnd - 1] === b[bEnd - 1]) {
    aEnd--;
    bEnd--;
  }
  const aLength = aEnd - aStart;
  const bLength = bEnd - bStart;
  if (aLength === 0) {
    return bLength;
  }
  if (bLength === 0) {
    return aLength;
  }
  const short = aLength <= bLength ? a : b;
  const long = aLength <= bLength ? b : a;
  const shortStart = aLength <= bLength ? aStart : bStart;
  const longStart = aLength <= bLength ? bStart : aStart;
  const shortLength = Math.min(aLength, bLength);
  const longLength = Math.max(aLength, bLength);
  let previous = new Uint32Array(longLength + 1);
  let current = new Uint32Array(longLength + 1);
  for (let index = 0; index <= longLength; index++) {
    previous[index] = index;
  }
  for (let i = 0; i < shortLength; i++) {
    current[0] = i + 1;
    const shortCode = short.charCodeAt(shortStart + i);
    for (let j = 0; j < longLength; j++) {
      const substitution = (previous[j] as number) +
        (shortCode === long.charCodeAt(longStart + j) ? 0 : 1);
      const insertion = (current[j] as number) + 1;
      const deletion = (previous[j + 1] as number) + 1;
      current[j + 1] = Math.min(substitution, insertion, deletion);
    }
    const swap = previous;
    previous = current;
    current = swap;
  }
  return previous[longLength] as number;
}

/** Alias for {@link levenshtein}. */
export const editDistance = levenshtein;

/** Alias for {@link levenshtein}. */
export const levenshteinDistance = levenshtein;

/**
 * Encodes a string as a fixed-dimensional metric point: slot `0` holds the code-point length and
 * slots `1..length` hold Unicode code points, padded with zeroes to `dimensions`.
 */
export function encodeWordVector(term: string, dimensions: number): number[] {
  const characters = Array.from(term);
  if (characters.length + 1 > dimensions) {
    throw new RangeError("word does not fit in the requested dimensions");
  }
  const point = new Array<number>(dimensions).fill(0);
  point[0] = characters.length;
  for (let index = 0; index < characters.length; index++) {
    point[index + 1] = (characters[index] as string).codePointAt(0) as number;
  }
  return point;
}

/** Levenshtein distance between two vectors produced by {@link encodeWordVector}. */
export function vectorLevenshtein(
  left: readonly number[],
  right: readonly number[],
): number {
  const leftLength = left[0] as number;
  const rightLength = right[0] as number;
  if (leftLength === 0) {
    return rightLength;
  }
  if (rightLength === 0) {
    return leftLength;
  }
  const shortFirst = leftLength <= rightLength;
  const short = shortFirst ? left : right;
  const long = shortFirst ? right : left;
  const shortLength = shortFirst ? leftLength : rightLength;
  const longLength = shortFirst ? rightLength : leftLength;
  let previous = new Uint32Array(longLength + 1);
  let current = new Uint32Array(longLength + 1);
  for (let index = 0; index <= longLength; index++) {
    previous[index] = index;
  }
  for (let i = 0; i < shortLength; i++) {
    current[0] = i + 1;
    const shortCode = short[i + 1] as number;
    for (let j = 0; j < longLength; j++) {
      const substitution = (previous[j] as number) +
        (shortCode === long[j + 1] ? 0 : 1);
      const insertion = (current[j] as number) + 1;
      const deletion = (previous[j + 1] as number) + 1;
      current[j + 1] = Math.min(substitution, insertion, deletion);
    }
    const swap = previous;
    previous = current;
    current = swap;
  }
  return previous[longLength] as number;
}
