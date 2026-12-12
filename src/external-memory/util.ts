import { assertDefined } from "../core/index.ts";
import type { BlockStore, ExternalOptions } from "./types.ts";

const EMPTY = new ArrayBuffer(0);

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

/**
 * Simulated transfer counter for structures whose payload lives in JavaScript
 * arrays. It owns one scratch block and performs real `read`/`write` calls, so
 * the store's `reads` and `writes` counters stay the single source of truth.
 */
export class TransferCounter {
  private readonly _store: BlockStore;
  private _scratch: number | undefined;

  constructor(store: BlockStore) {
    this._store = store;
  }

  /** O(blocks): records `blocks` reads. */
  read(blocks = 1): void {
    const scratch = this._block();
    for (let index = 0; index < blocks; index++) {
      this._store.read(scratch);
    }
  }

  /** O(blocks): records `blocks` writes. */
  write(blocks = 1): void {
    const scratch = this._block();
    for (let index = 0; index < blocks; index++) {
      this._store.write(scratch, EMPTY);
    }
  }

  private _block(): number {
    if (this._scratch === undefined) {
      this._scratch = this._store.allocate();
    }
    return this._scratch;
  }
}
