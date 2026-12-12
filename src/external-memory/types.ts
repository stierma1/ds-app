import type { Comparator } from "../core/index.ts";

/**
 * A block-oriented device in the I/O model. `blockSize` is the block size `B` in
 * elements and `memorySize` is the internal-memory capacity `M` in elements
 * (structures require `M >= 2B`); every `read` and `write` is one block
 * transfer and increments the matching counter. Blocks are addressed by the
 * integers returned from `allocate`. A store must accept a payload encoding up
 * to `B` elements.
 */
export interface BlockStore {
  /** Block size `B`, in elements. */
  readonly blockSize: number;
  /** Internal-memory size `M`, in elements. */
  readonly memorySize: number;
  /** Successful reads since construction or the last `resetCounters()`. */
  readonly reads: number;
  /** Successful writes since construction or the last `resetCounters()`. */
  readonly writes: number;
  allocate(): number;
  read(block: number): ArrayBuffer;
  write(block: number, data: ArrayBuffer): void;
  free(block: number): void;
  /**
   * Optional non-counting read used by `validate()` so inspection leaves the
   * transfer counters unchanged. Stores without it are read with `read`.
   */
  peek?(block: number): ArrayBuffer;
}

/** Construction options for {@link MemoryBlockStore}. */
export interface MemoryBlockStoreOptions {
  /** Block size `B`, in elements. Must be a positive integer. */
  blockSize: number;
  /** Internal-memory size `M`, in elements; at least `2 * blockSize`, default 64 blocks. */
  memorySize?: number;
  /** Largest accepted block payload in bytes; defaults to `Infinity`. */
  maxBlockBytes?: number;
}

/** Options shared by every structure in the external-memory module. */
export interface ExternalOptions {
  store: BlockStore;
}

/**
 * Bulk-updatable ordered dictionary. Inserts, deletes, and queries are
 * buffered at the root and pushed toward the leaves when a buffer fills, so
 * `query` and `rangeQuery` return promises that resolve, with the state as of
 * the call, once the query reaches the leaves (at the latest at the automatic
 * flush scheduled for the current batch). `flush()` empties every buffer
 * synchronously.
 */
export interface BufferTree<K, V = K> {
  readonly size: number;
  readonly compare: Comparator<K>;
  insert(key: K, value: V): void;
  delete(key: K): void;
  query(key: K): Promise<V | undefined>;
  rangeQuery(lo: K, hi: K): Promise<Array<[K, V]>>;
  flush(): void;
  validate(): true | string;
}

/** External priority queue with duplicate support, ordered by a comparator. */
export interface ExternalPriorityQueue<T> {
  readonly size: number;
  readonly compare: Comparator<T>;
  push(value: T): void;
  pop(): T | undefined;
  peek(): T | undefined;
  validate(): true | string;
}

/**
 * External interval index. `stab(p)` reports the values of every closed
 * interval `[lo, hi]` containing `p`, in insertion order.
 */
export interface ExternalIntervalIndex<T> {
  readonly size: number;
  insert(lo: number, hi: number, value: T): void;
  delete(lo: number, hi: number, value?: T): boolean;
  stab(point: number): T[];
  validate(): true | string;
}

/**
 * External three-sided priority-search index. Entries are points `(x, y)`;
 * `query3Sided` reports the values with `xMin <= x <= xMax` and `y <= yMax` in
 * insertion order. Duplicate points are allowed and `delete` retires the
 * earliest matching insertion.
 */
export interface ExternalPrioritySearchTree<T> {
  readonly size: number;
  insert(x: number, y: number, value: T): void;
  delete(x: number, y: number): boolean;
  query3Sided(xMin: number, xMax: number, yMax: number): T[];
  validate(): true | string;
}
