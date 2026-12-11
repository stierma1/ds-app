import { assertInteger } from "../core/index.ts";

function isArrayLike(value: unknown): value is ArrayLike<number> {
  return (
    value !== null &&
    typeof value === "object" &&
    typeof (value as { length?: unknown }).length === "number"
  );
}

/** O(n): validates and copies the input symbols. */
export function resolveSequence(
  sequence: ArrayLike<number> | Iterable<number>,
  alphabetSize: number,
): Int32Array {
  assertInteger(alphabetSize, "alphabetSize");
  if (alphabetSize <= 0) {
    throw new RangeError("alphabetSize must be positive");
  }
  const length = isArrayLike(sequence) ? sequence.length : undefined;
  const values = new Int32Array(length ?? 0);
  let index = 0;
  if (isArrayLike(sequence)) {
    for (; index < sequence.length; index++) {
      values[index] = sequence[index] as number;
    }
  } else {
    const collected: number[] = [];
    for (const value of sequence) {
      collected.push(value);
    }
    const expanded = new Int32Array(collected.length);
    for (let cursor = 0; cursor < collected.length; cursor++) {
      expanded[cursor] = collected[cursor] as number;
    }
    for (let cursor = 0; cursor < expanded.length; cursor++) {
      const value = expanded[cursor] as number;
      assertInteger(value, `sequence[${cursor}]`);
      if (value < 0 || value >= alphabetSize) {
        throw new RangeError("symbol is outside [0, alphabetSize)");
      }
    }
    return expanded;
  }
  for (let cursor = 0; cursor < values.length; cursor++) {
    const value = values[cursor] as number;
    assertInteger(value, `sequence[${cursor}]`);
    if (value < 0 || value >= alphabetSize) {
      throw new RangeError("symbol is outside [0, alphabetSize)");
    }
  }
  return values;
}

/** O(1): number of bits needed to distinguish symbols in `[0, alphabetSize)`. */
export function levelCount(alphabetSize: number): number {
  return alphabetSize <= 1 ? 0 : 32 - Math.clz32(alphabetSize - 1);
}
