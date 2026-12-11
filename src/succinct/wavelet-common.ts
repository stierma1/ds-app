import { assertInteger } from "../core/index.ts";

/** Largest supported alphabet: symbols are unsigned 32-bit integers. */
export const MAX_ALPHABET_SIZE = 0x1_0000_0000;

function isArrayLike(value: unknown): value is ArrayLike<number> {
  return (
    value !== null &&
    typeof value === "object" &&
    typeof (value as { length?: unknown }).length === "number"
  );
}

/** O(1): checks `alphabetSize` is an integer in `[1, 2^32]`. */
export function assertAlphabetSize(alphabetSize: number): void {
  assertInteger(alphabetSize, "alphabetSize");
  if (alphabetSize <= 0) {
    throw new RangeError("alphabetSize must be positive");
  }
  if (alphabetSize > MAX_ALPHABET_SIZE) {
    throw new RangeError("alphabetSize must be at most 2^32");
  }
}

/**
 * O(n): validates every symbol (an integer in `[0, alphabetSize)`) before copying it,
 * so out-of-range or fractional input is rejected rather than truncated.
 */
export function resolveSequence(
  sequence: ArrayLike<number> | Iterable<number>,
  alphabetSize: number,
): Uint32Array {
  assertAlphabetSize(alphabetSize);
  const source: ArrayLike<number> = isArrayLike(sequence)
    ? sequence
    : Array.from(sequence);
  const values = new Uint32Array(source.length);
  for (let index = 0; index < source.length; index++) {
    const value = source[index] as number;
    assertInteger(value, `sequence[${index}]`);
    if (value < 0 || value >= alphabetSize) {
      throw new RangeError("symbol is outside [0, alphabetSize)");
    }
    values[index] = value;
  }
  return values;
}

/** O(1): number of bits needed to distinguish symbols in `[0, alphabetSize)`. */
export function levelCount(alphabetSize: number): number {
  return alphabetSize <= 1 ? 0 : 32 - Math.clz32(alphabetSize - 1);
}
