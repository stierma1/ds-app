import { assertInteger } from "../core/index.ts";
import type { BlockStore, MemoryBlockStoreOptions } from "./types.ts";

/**
 * In-memory {@link BlockStore} that counts block transfers. A block holds `B`
 * encoded elements; the structures in this module enforce the element count,
 * so the store accepts any payload up to `maxBlockBytes` bytes (unbounded by
 * default, because element encodings vary in size).
 *
 * `allocate` and `free` change only the block directory and are not transfers;
 * freed block ids are reused by later allocations. A successful `read`
 * increments `reads`; a successful `write` increments `writes`. `peek` reads
 * without counting and is meant for inspection (`validate()` uses it).
 */
export class MemoryBlockStore implements BlockStore {
  readonly blockSize: number;
  readonly memorySize: number;
  /** Largest accepted payload in bytes; `Infinity` unless configured. */
  readonly maxBlockBytes: number;
  private readonly _blocks = new Map<number, ArrayBuffer>();
  private readonly _freeIds: number[] = [];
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
    if (memorySize < 2 * options.blockSize) {
      throw new RangeError("memorySize must be at least two blocks (M >= 2B)");
    }
    const maxBlockBytes = options.maxBlockBytes ?? Number.POSITIVE_INFINITY;
    if (
      typeof maxBlockBytes !== "number" ||
      Number.isNaN(maxBlockBytes) ||
      (maxBlockBytes !== Number.POSITIVE_INFINITY && !Number.isInteger(maxBlockBytes))
    ) {
      throw new TypeError("maxBlockBytes must be an integer or Infinity");
    }
    if (maxBlockBytes < 1) {
      throw new RangeError("maxBlockBytes must be positive");
    }
    this.blockSize = options.blockSize;
    this.memorySize = memorySize;
    this.maxBlockBytes = maxBlockBytes;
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

  /** O(1): reserves an empty block (reusing a freed id when one exists) and returns its id. */
  allocate(): number {
    const block = this._freeIds.length > 0 ? (this._freeIds.pop() as number) : this._nextBlock++;
    this._blocks.set(block, new ArrayBuffer(0));
    return block;
  }

  /** O(payload): reads a block and counts one transfer. Returns a fresh copy. */
  read(block: number): ArrayBuffer {
    const data = this._blocks.get(block);
    if (data === undefined) {
      throw new RangeError(`block ${block} is not allocated`);
    }
    this._reads++;
    return data.slice(0);
  }

  /** O(payload): reads a block without counting a transfer (inspection only). */
  peek(block: number): ArrayBuffer {
    const data = this._blocks.get(block);
    if (data === undefined) {
      throw new RangeError(`block ${block} is not allocated`);
    }
    return data.slice(0);
  }

  /** O(payload): stores a copy of `data` and counts one transfer. */
  write(block: number, data: ArrayBuffer): void {
    if (!(data instanceof ArrayBuffer)) {
      throw new TypeError("data must be an ArrayBuffer");
    }
    if (data.byteLength > this.maxBlockBytes) {
      throw new RangeError("data exceeds the block size");
    }
    if (!this._blocks.has(block)) {
      throw new RangeError(`block ${block} is not allocated`);
    }
    this._blocks.set(block, data.slice(0));
    this._writes++;
  }

  /** O(1): removes a block from the directory; its id may be reused. */
  free(block: number): void {
    if (!this._blocks.delete(block)) {
      throw new RangeError(`block ${block} is not allocated`);
    }
    this._freeIds.push(block);
  }

  /** O(1): zeroes both transfer counters without touching stored blocks. */
  resetCounters(): void {
    this._reads = 0;
    this._writes = 0;
  }
}
