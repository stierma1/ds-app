import type {
  FrequentItem,
  FrequentItemset,
  FrequentItemsetOptions,
} from "./types.ts";

/** O(1): normalizes an item value, folding `-0` into `0` and validating its type. */
export function normalizeFrequentItem(
  value: unknown,
  name = "item",
): FrequentItem {
  if (typeof value === "string") {
    return value;
  }
  if (typeof value === "number" && Number.isFinite(value)) {
    return Object.is(value, -0) ? 0 : value;
  }
  throw new TypeError(`${name} must be a string or a finite number`);
}

/**
 * O(1): canonical item order used for sorting itemsets and assigning dense item ids. Numbers come
 * before strings; numbers compare numerically and strings compare by UTF-16 code units.
 */
export function compareFrequentItems(a: FrequentItem, b: FrequentItem): number {
  if (typeof a === "number" && typeof b === "number") {
    if (a < b) {
      return -1;
    }
    if (a > b) {
      return 1;
    }
    return 0;
  }
  if (typeof a === "number") {
    return -1;
  }
  if (typeof b === "number") {
    return 1;
  }
  if (a < b) {
    return -1;
  }
  if (a > b) {
    return 1;
  }
  return 0;
}

/** O(1): canonical key that distinguishes numeric and string items. */
export function frequentItemKey(item: FrequentItem): string {
  return `${typeof item === "number" ? "n" : "s"}:${String(item)}`;
}

/** O(1): serializable key for an itemset of canonical item ids. */
export function itemsetKey(items: readonly number[]): string {
  return items.join(",");
}

export interface NormalizedTransactions {
  readonly transactions: FrequentItem[][];
  readonly transactionCount: number;
}

/**
 * O(total item occurrences): materializes and validates transactions. Each transaction becomes a
 * sorted, duplicate-free array of normalized items. Empty transactions are kept because they count
 * toward the support denominator.
 */
export function normalizeTransactions(
  transactions: Iterable<Iterable<FrequentItem>>,
  name = "transactions",
): NormalizedTransactions {
  if (
    transactions === null ||
    typeof transactions !== "object" ||
    typeof (transactions as Iterable<unknown>)[Symbol.iterator] !== "function" ||
    typeof transactions === "string"
  ) {
    throw new TypeError(`${name} must be an iterable of transactions`);
  }
  const normalized: FrequentItem[][] = [];
  let transactionCount = 0;
  for (const transaction of transactions) {
    if (
      transaction === null ||
      typeof transaction !== "object" ||
      typeof (transaction as Iterable<unknown>)[Symbol.iterator] !== "function" ||
      typeof transaction === "string"
    ) {
      throw new TypeError(
        `${name}[${transactionCount}] must be an iterable of items`,
      );
    }
    const seen = new Set<FrequentItem>();
    for (const raw of transaction) {
      const item = normalizeFrequentItem(raw, `${name}[${transactionCount}] item`);
      seen.add(item);
    }
    const items = [...seen].sort(compareFrequentItems);
    normalized.push(items);
    transactionCount++;
  }
  return { transactions: normalized, transactionCount };
}

export interface ResolvedFrequentOptions {
  readonly minCount: number;
  readonly minSupport: number;
  readonly maxLength: number;
}

/**
 * O(1): resolves `minSupport`, `minCount`, and `maxLength` for a collection of `transactionCount`
 * transactions. `minCount` overrides `minSupport`; otherwise the effective count is
 * `max(1, ceil(minSupport * transactionCount))`.
 */
export function resolveFrequentOptions(
  options: FrequentItemsetOptions | undefined,
  transactionCount: number,
): ResolvedFrequentOptions {
  if (options !== undefined) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
  }
  const minSupport = options?.minSupport ?? 0.1;
  if (
    typeof minSupport !== "number" ||
    !Number.isFinite(minSupport) ||
    minSupport <= 0 ||
    minSupport > 1
  ) {
    throw new RangeError("minSupport must be a finite number in (0, 1]");
  }
  let minCount: number;
  if (options?.minCount !== undefined) {
    const value = options.minCount;
    if (typeof value !== "number" || !Number.isInteger(value)) {
      throw new TypeError("minCount must be an integer");
    }
    if (value < 1) {
      throw new RangeError("minCount must be at least 1");
    }
    minCount = value;
  } else {
    minCount = Math.max(
      1,
      Math.ceil(minSupport * transactionCount - 1e-9),
    );
  }
  const maxLength = options?.maxLength ?? Number.POSITIVE_INFINITY;
  if (
    typeof maxLength !== "number" ||
    (maxLength !== Number.POSITIVE_INFINITY &&
      (!Number.isInteger(maxLength) || maxLength < 1))
  ) {
    throw new RangeError("maxLength must be a positive integer or Infinity");
  }
  return { minCount, minSupport, maxLength };
}

export interface NormalizedPointList {
  readonly points: number[][];
  readonly dimensions: number;
  readonly count: number;
}

/** O(n·d): validates a point iterable and returns defensive copies plus the common dimension. */
export function normalizePointList(
  points: Iterable<readonly number[]>,
  name = "points",
): NormalizedPointList {
  if (
    points === null ||
    typeof points !== "object" ||
    typeof (points as Iterable<unknown>)[Symbol.iterator] !== "function" ||
    typeof points === "string"
  ) {
    throw new TypeError(`${name} must be an iterable of points`);
  }
  const result: number[][] = [];
  let dimensions = -1;
  let index = 0;
  for (const point of points) {
    if (!Array.isArray(point)) {
      throw new TypeError(`${name}[${index}] must be an array of finite numbers`);
    }
    if (dimensions === -1) {
      dimensions = point.length;
      if (dimensions < 1) {
        throw new RangeError(`${name}[${index}] must have at least one dimension`);
      }
    } else if (point.length !== dimensions) {
      throw new RangeError(
        `${name}[${index}] must have ${dimensions} dimensions`,
      );
    }
    const copy = new Array<number>(dimensions);
    for (let axis = 0; axis < dimensions; axis++) {
      const coordinate = point[axis];
      if (typeof coordinate !== "number" || !Number.isFinite(coordinate)) {
        throw new TypeError(
          `${name}[${index}][${axis}] must be a finite number`,
        );
      }
      copy[axis] = Object.is(coordinate, -0) ? 0 : coordinate;
    }
    result.push(copy);
    index++;
  }
  return {
    points: result,
    dimensions: dimensions === -1 ? 0 : dimensions,
    count: result.length,
  };
}

/** O(1): validates a non-negative finite number. */
export function nonNegativeNumber(
  value: unknown,
  name: string,
  fallback: number,
): number {
  const resolved = value === undefined ? fallback : value;
  if (typeof resolved !== "number" || !Number.isFinite(resolved)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  if (resolved < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return resolved;
}

/** O(1): validates a positive integer. */
export function positiveInteger(
  value: unknown,
  name: string,
  fallback: number,
): number {
  const resolved = value === undefined ? fallback : value;
  if (typeof resolved !== "number" || !Number.isInteger(resolved)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (resolved < 1) {
    throw new RangeError(`${name} must be at least 1`);
  }
  return resolved;
}

/** O(1): validates a positive finite number. */
export function positiveNumber(
  value: unknown,
  name: string,
  fallback: number,
): number {
  const resolved = value === undefined ? fallback : value;
  if (typeof resolved !== "number" || !Number.isFinite(resolved)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  if (resolved <= 0) {
    throw new RangeError(`${name} must be positive`);
  }
  return resolved;
}

/** O(k): copies an internal-id itemset back to canonical items and computes its support. */
export function materializeItemset(
  items: readonly FrequentItem[],
  count: number,
  transactionCount: number,
): FrequentItemset {
  return {
    items: [...items],
    count,
    support: transactionCount === 0 ? 0 : count / transactionCount,
  };
}

/** O(1): comparator for deterministic result ordering (size, then canonical items lexicographically). */
export function compareItemsets(a: FrequentItemset, b: FrequentItemset): number {
  if (a.items.length !== b.items.length) {
    return a.items.length - b.items.length;
  }
  for (let index = 0; index < a.items.length; index++) {
    const order = compareFrequentItems(
      a.items[index] as FrequentItem,
      b.items[index] as FrequentItem,
    );
    if (order !== 0) {
      return order;
    }
  }
  return 0;
}
