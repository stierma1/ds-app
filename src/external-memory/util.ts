import { assertDefined } from "../core/index.ts";
import type { BlockStore, ExternalOptions } from "./types.ts";

/** O(1): throws TypeError unless `value` is a usable {@link BlockStore}. */
export function assertBlockStore(value: unknown): asserts value is BlockStore {
  if (value === null || typeof value !== "object") {
    throw new TypeError("store must be a BlockStore");
  }
  const store = value as Partial<BlockStore>;
  if (!Number.isInteger(store.blockSize) || (store.blockSize as number) < 1) {
    throw new TypeError("store.blockSize must be a positive integer");
  }
  if (
    !Number.isInteger(store.memorySize) ||
    (store.memorySize as number) < (store.blockSize as number)
  ) {
    throw new TypeError("store.memorySize must be an integer at least store.blockSize");
  }
  for (const method of ["allocate", "read", "write", "free"] as const) {
    if (typeof store[method] !== "function") {
      throw new TypeError(`store.${method} must be a function`);
    }
  }
  if ((store.memorySize as number) < 2 * (store.blockSize as number)) {
    throw new RangeError("store.memorySize must be at least 2 * store.blockSize (M >= 2B)");
  }
}

/**
 * O(1): accepts either an `ExternalOptions` object or a bare `BlockStore` and
 * returns a validated option object.
 */
export function resolveExternalOptions(
  options: ExternalOptions | BlockStore | undefined,
): ExternalOptions {
  if (options === undefined || options === null) {
    throw new TypeError("ExternalOptions with a store are required");
  }
  const candidate = options as ExternalOptions;
  const store =
    candidate.store !== undefined &&
    candidate.store !== null &&
    typeof candidate.store === "object"
      ? candidate.store
      : (options as BlockStore);
  assertBlockStore(store);
  return { store };
}

/** O(1): finite-number guard shared by the external interval structures. */
export function validateFinite(value: number, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return value;
}

/** O(1): validates a closed interval with finite endpoints and `lo <= hi`. */
export function validateBounds(lo: number, hi: number): void {
  validateFinite(lo, "lo");
  validateFinite(hi, "hi");
  if (lo > hi) {
    throw new RangeError("lo must be at most hi");
  }
}

/** O(1): rejects `undefined`, which the library reserves for "absent". */
export function validateExternalValue<T>(value: T): T {
  assertDefined(value, "value");
  return value;
}
