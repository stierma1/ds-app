/**
 * Block-transfer simulation for the B-tree family. On disk, a B-tree node is one page: a search
 * reads one page per level and a split or merge writes every page it changes. The classes in this
 * module model that traffic without touching a file system, so tests and benchmarks can assert
 * I/O bounds alongside time.
 */

/** Options for {@link MemoryBlockStore}. */
export interface BlockStoreOptions {
  /** Page size in bytes. Defaults to 4096. */
  blockSize?: number;
  /** Simulated memory budget in bytes. Recorded for compatibility with external-memory plans. */
  memorySize?: number;
  /** Artificial latency in milliseconds added to each asynchronous transfer. Defaults to 0. */
  latency?: number;
}

/**
 * A block-oriented store. `reads` and `writes` count completed transfers; `blockTransfers` is their
 * sum. Implementations may back the blocks with memory, a file, or a remote service.
 */
export interface BlockStore {
  readonly blockSize: number;
  readonly memorySize: number;
  readonly pageCount: number;
  readonly reads: number;
  readonly writes: number;
  readonly blockTransfers: number;
  allocate(): number;
  read(block: number): ArrayBuffer;
  write(block: number, data: ArrayBuffer): void;
  free(block: number): void;
  resetCounters(): void;
}

/** A {@link BlockStore} that exposes Promise-returning reads and writes. */
export interface AsyncBlockStore extends BlockStore {
  readAsync(block: number): Promise<ArrayBuffer>;
  writeAsync(block: number, data: ArrayBuffer): Promise<void>;
}

/**
 * In-memory block store used to simulate disk pages and count block transfers. Every successful
 * `read` increments `reads`; every `write` increments `writes`. `allocate` and `free` only change
 * the page directory, so they do not count as data transfers.
 */
export class MemoryBlockStore implements AsyncBlockStore {
  readonly blockSize: number;
  readonly memorySize: number;
  private readonly _latency: number;
  private readonly _blocks = new Map<number, ArrayBuffer>();
  private _nextBlock = 0;
  private _reads = 0;
  private _writes = 0;

  constructor(options: BlockStoreOptions = {}) {
    const blockSize = options.blockSize ?? 4096;
    const memorySize = options.memorySize ?? blockSize * 1024;
    const latency = options.latency ?? 0;
    if (!Number.isInteger(blockSize) || blockSize <= 0) {
      throw new RangeError("blockSize must be a positive integer");
    }
    if (!Number.isInteger(memorySize) || memorySize < blockSize) {
      throw new RangeError("memorySize must be at least one block");
    }
    if (typeof latency !== "number" || !Number.isFinite(latency) || latency < 0) {
      throw new RangeError("latency must be a non-negative finite number");
    }
    this.blockSize = blockSize;
    this.memorySize = memorySize;
    this._latency = latency;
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

  /** Total block transfers (reads plus writes). */
  get blockTransfers(): number {
    return this._reads + this._writes;
  }

  /** O(1): reserves a zero-filled block and returns its id. */
  allocate(): number {
    const block = this._nextBlock++;
    this._blocks.set(block, new ArrayBuffer(this.blockSize));
    return block;
  }

  /** O(1): reads a block and counts one transfer. */
  read(block: number): ArrayBuffer {
    const data = this._blocks.get(block);
    if (data === undefined) {
      throw new RangeError(`block ${block} is not allocated`);
    }
    this._reads++;
    return data;
  }

  /** O(blockSize): writes a block and counts one transfer. */
  write(block: number, data: ArrayBuffer): void {
    if (!(data instanceof ArrayBuffer)) {
      throw new TypeError("data must be an ArrayBuffer");
    }
    if (data.byteLength > this.blockSize) {
      throw new RangeError("data exceeds the block size");
    }
    if (!this._blocks.has(block)) {
      throw new RangeError(`block ${block} is not allocated`);
    }
    const page = new ArrayBuffer(this.blockSize);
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

  /** O(1): zeroes the transfer counters without touching stored pages. */
  resetCounters(): void {
    this._reads = 0;
    this._writes = 0;
  }

  /** Promise-returning read; simulates disk latency when `latency` is non-zero. */
  async readAsync(block: number): Promise<ArrayBuffer> {
    await this.delay();
    return this.read(block);
  }

  /** Promise-returning write; simulates disk latency when `latency` is non-zero. */
  async writeAsync(block: number, data: ArrayBuffer): Promise<void> {
    await this.delay();
    this.write(block, data);
  }

  private async delay(): Promise<void> {
    if (this._latency > 0) {
      await new Promise<void>((resolve) => {
        setTimeout(resolve, this._latency);
      });
    }
  }
}

export { MemoryBlockStore as MemoryPageStore };
export { MemoryBlockStore as DiskPageStore };

/** Mutable page-traffic counters shared by the B-tree implementations. */
export class PageCounter {
  reads = 0;
  writes = 0;

  /** Total page transfers (reads plus writes). */
  get blockTransfers(): number {
    return this.reads + this.writes;
  }

  /** O(1): zeroes both counters. */
  reset(): void {
    this.reads = 0;
    this.writes = 0;
  }
}
