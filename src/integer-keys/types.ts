import type {
  OrderedMap,
  PriorityQueue,
  RandomSource,
} from "../core/index.ts";

/**
 * Constructor options shared by every structure in this module. `bits` is the
 * word size `w` of the fixed universe `U = 2^bits`; it must be an integer in
 * `[1, 32]`. `rng` seeds the hashed layouts of the x-fast and y-fast tries
 * (a number is normalized to a `SeededRandom`, an object with `next()` is used
 * as-is).
 */
export interface IntegerOptions {
  bits: number;
  rng?: RandomSource | number;
}

/**
 * Ordered map over integer keys in `[0, 2^bits)`. The comparator is fixed to
 * numeric order and operations on a non-integer or out-of-universe key throw
 * `RangeError`. `at` and `indexOf` are not supported by any implementation in
 * this part and throw `UnsupportedError`.
 */
export interface IntegerMap<V = number> extends OrderedMap<number, V> {
  readonly bits: number;
  readonly universe: number;
}

/**
 * Priority queue over integer keys in `[0, 2^bits)`. `decreaseKey` moves one
 * occurrence of `oldKey` to the strictly smaller key `newKey` and returns
 * `false` when `oldKey` is absent or `newKey` is not smaller. Duplicate keys are
 * allowed and popped in ascending order.
 */
export interface IntegerPriorityQueue extends PriorityQueue<number> {
  readonly bits: number;
  readonly universe: number;
  decreaseKey(oldKey: number, newKey: number): boolean;
}

/** Static ordered map with the same integer-key semantics as {@link IntegerMap}. */
export type StaticIntegerMap<V = number> = IntegerMap<V>;
