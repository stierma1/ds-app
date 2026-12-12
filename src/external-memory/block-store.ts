import { assertInteger } from "../core/index.ts";
import type { BlockStore, MemoryBlockStoreOptions } from "./types.ts";

/**
 * In-memory {@link BlockStore} that counts block transfers. It simulates a
 * device whose blocks hold `blockSize` elements; the store itself is agnostic
 * about the element encoding, so a block buffer is `blockSize` bytes and callers
 * may write any payload that fits.
 *
 * `allocate` and `free` change only the block directory and are not transfers.
 * A successful `read` increments `reads`; a successful `write` increments
 * `writes`.
 */
export class MemoryBlockStore implements BlockStore {
  readonly blockSize: number;
  readonly memorySize: number;
  private readonly _blockBytes: number;
  private readonly _blocks = new Map<number, ArrayBuffer>();
  private _nextBlock = 0;
  private _reads = 0;
  private _writes = 0;

  constructor(options: MemoryBlockStoreOptions) {
    if (options === undefined || options === null || typeof options !== "object") {
      throw new TypeError("MemoryBlockStoreOptions are required");
    }
    assertInteger(options.blockSize, "blockSize");
    if (options.blockSize < 1) {
      throw new RangeError("blockSize must be at least 1");
    }
    const memorySize = options.memorySize ?? options.blockSize * 64;
    assertInteger(memorySize, "memorySize");
    if (memorySize < options.blockSize) {
      throw new RangeError("memorySize must be at least one block");
    }
    this.blockSize = options.blockSize;
    this.memorySize = memorySize;
    this._blockBytes = this.blockSize;
  }

  /** Number of allocated blocks. */
  get pageCount(): number {
    return this._blocks.size;
  }

  /** Successful block reads since construction or the last reset. */
  get reads(): number {
    return this._reads;
  }

  /** Successful block writes since construction or the last reset. */
  get writes(): number {
    return this._writes;
  }

  /** Total block transfers, `reads + writes`. */
  get blockTransfers(): number {
    return this._reads + this._writes;
  }

  /** O(1): reserves a zero-filled block and returns its id. */
  allocate(): number {
    const block = this._nextBlock++;
    this._blocks.set(block, new ArrayBuffer(this._blockBytes));
    return block;
  }

  /** O(1): reads a block and counts one transfer. Returns a fresh copy. */
  read(block: number): ArrayBuffer {
    const data = this._blocks.get(block);
    if (data === undefined) {
      throw new RangeError(`block ${block} is not allocated`);
    }
    this._reads++;
    return data.slice(0);
  }

  /** O(1): writes a block and counts one transfer. */
  write(block: number, data: ArrayBuffer): void {
    if (!(data instanceof ArrayBuffer)) {
      throw new TypeError("data must be an ArrayBuffer");
    }
    if (data.byteLength > this._blockBytes) {
      throw new RangeError("data exceeds the block size");
    }
    if (!this._blocks.has(block)) {
      throw new RangeError(`block ${block} is not allocated`);
    }
    const page = new ArrayBuffer(this._blockBytes);
    new Uint8Array(page).set(new Uint8Array(data));
    this._blocks.set(block, page);
    this._writes++;
  }

  /** O(1): removes a block from the directory. */
  free(block: number): void {
    if (!this._blocks.delete(block)) {
      throw new RangeError(`block ${block} is not allocated`);
    }
  }

  /** O(1): zeroes both transfer counters without touching stored blocks. */
  resetCounters(): void {
    this._reads = 0;
    this._writes = 0;
  }
}
