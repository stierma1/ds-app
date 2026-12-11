import { assertInteger } from "../core/index.ts";
import type { SimulatedBlockModelOptions } from "./types.ts";

/** Number of independent address spaces the model distinguishes. */
const REGIONS = 16;

/**
 * Ideal-cache bookkeeping helper. It does not store data; callers report the
 * array position they touch and the model counts one transfer whenever that
 * position falls in a block that is not in the simulated cache. Transfers are
 * therefore independent of the JavaScript engine's real cache, so tests and
 * benchmarks can vary `B` and `M` and watch the counts scale.
 */
export class SimulatedBlockModel {
  private readonly _blockSize: number;
  private readonly _cacheSize: number;
  private readonly _cacheBlocks: number;
  private _cache = new Map<number, true>();
  private _transfers = 0;

  constructor(options: SimulatedBlockModelOptions) {
    if (options === undefined || options === null || typeof options !== "object") {
      throw new TypeError("SimulatedBlockModelOptions are required");
    }
    assertInteger(options.blockSize, "blockSize");
    if (options.blockSize < 1) {
      throw new RangeError("blockSize must be at least 1");
    }
    const cacheSize = options.cacheSize ?? options.blockSize * 4;
    assertInteger(cacheSize, "cacheSize");
    if (cacheSize < options.blockSize) {
      throw new RangeError("cacheSize must be at least blockSize");
    }
    this._blockSize = options.blockSize;
    this._cacheSize = cacheSize;
    this._cacheBlocks = Math.max(1, Math.floor(cacheSize / options.blockSize));
  }

  /** O(1): block size `B` in elements. */
  get blockSize(): number {
    return this._blockSize;
  }

  /** O(1): cache size `M` in elements. */
  get cacheSize(): number {
    return this._cacheSize;
  }

  /** O(1): number of whole blocks that fit in the cache, `floor(M / B)`. */
  get cacheBlocks(): number {
    return this._cacheBlocks;
  }

  /** O(1): block loads since construction or the last `reset()`. */
  get transfers(): number {
    return this._transfers;
  }

  /** O(1): clears the simulated cache and the transfer counter. */
  reset(): void {
    this._cache.clear();
    this._transfers = 0;
  }

  /**
   * O(1) expected: reports a touch of `index` and returns `true` when it caused
   * a transfer (a block miss). A hit refreshes the block's recency and returns
   * `false`. `region` (an integer in `[0, 16)`, default `0`) names a separate
   * address space, so structures made of several arrays (a packed array and
   * its index, or the input, buffers, and output of a sort) never share a
   * block.
   */
  access(index: number, region = 0): boolean {
    assertInteger(index, "index");
    if (index < 0) {
      throw new RangeError("index must be non-negative");
    }
    assertInteger(region, "region");
    if (region < 0 || region >= REGIONS) {
      throw new RangeError(`region must be in [0, ${REGIONS})`);
    }
    const block = Math.floor(index / this._blockSize) * REGIONS + region;
    if (this._cache.has(block)) {
      this._cache.delete(block);
      this._cache.set(block, true);
      return false;
    }
    this._transfers++;
    this._cache.set(block, true);
    if (this._cache.size > this._cacheBlocks) {
      const oldest = this._cache.keys().next();
      if (!oldest.done) {
        this._cache.delete(oldest.value);
      }
    }
    return true;
  }
}
