import type { Comparator, OrderedMap, RangeOptions } from "../core/index.ts";
import type { PromiseBTree } from "./async.ts";

/**
 * Construction options shared by the B-tree family. A concrete tree may fix `order`; a 2-3-4
 * tree always uses order 4 and rejects any other value.
 */
export interface BTreeOptions<K> {
  order?: number;
  compare?: Comparator<K>;
}

/**
 * Simulated page-traffic counters. Each B-tree node is one page, so a point lookup reads one page
 * per level and a structural update writes the pages it changes.
 */
export interface BTreePageStats {
  readonly pageReads: number;
  readonly pageWrites: number;
  readonly reads: number;
  readonly writes: number;
  readonly blockTransfers: number;
  readonly pageStats: {
    readonly reads: number;
    readonly writes: number;
    readonly blockTransfers: number;
  };
  resetPageCounters(): void;
}

/**
 * Block-oriented ordered dictionary. An implementation keeps between `minFill` and `order`
 * children per internal node (the root may hold fewer), stores at most `order - 1` keys per node,
 * keeps every leaf at the same depth, and reports that depth through `height`. `BStarTree`'s
 * `minFill` is a nominal two-thirds target; its enforced minimum is the ordinary half-full bound.
 *
 * `bulkLoad` replaces the current contents with sorted entries in linear time and throws
 * `RangeError` when the input is not sorted by key ascending.
 */
export interface BTree<K, V = K> extends OrderedMap<K, V>, BTreePageStats {
  readonly compare: Comparator<K>;
  readonly order: number;
  readonly height: number;
  readonly minFill: number;
  bulkLoad(entries: Iterable<[K, V]>): void;
  asPromise(): PromiseBTree<K, V>;
  getAsync(key: K): Promise<V | undefined>;
  hasAsync(key: K): Promise<boolean>;
  setAsync(key: K, value: V): Promise<this>;
  deleteAsync(key: K): Promise<boolean>;
  minAsync(): Promise<[K, V] | undefined>;
  maxAsync(): Promise<[K, V] | undefined>;
  predecessorAsync(key: K): Promise<[K, V] | undefined>;
  successorAsync(key: K): Promise<[K, V] | undefined>;
  atAsync(index: number): Promise<[K, V] | undefined>;
  indexOfAsync(key: K): Promise<number>;
  rangeAsync(
    lo?: K,
    hi?: K,
    options?: RangeOptions<K>,
  ): Promise<Array<[K, V]>>;
  keysAsync(): Promise<K[]>;
  valuesAsync(): Promise<V[]>;
  entriesAsync(): Promise<Array<[K, V]>>;
  toArrayAsync(): Promise<Array<[K, V]>>;
  clearAsync(): Promise<void>;
  bulkLoadAsync(entries: Iterable<[K, V]>): Promise<void>;
  validateAsync(): Promise<true | string>;
  serializeAsync(): Promise<string>;
}
