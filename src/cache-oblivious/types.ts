import type {
  Comparator,
  OrderedMap,
  PriorityQueue,
} from "../core/index.ts";
import type { SimulatedBlockModel } from "./block-model.ts";

/**
 * Read-only ordered dictionary built once from sorted input. The van Emde Boas
 * layout puts every root-to-leaf path in `O(log_B n)` blocks for every block
 * size `B`; mutation is not supported and throws `UnsupportedError`.
 */
export interface StaticSearchTree<K, V = K> {
  readonly size: number;
  readonly compare: Comparator<K>;
  get(key: K): V | undefined;
  predecessor(key: K): [K, V] | undefined;
  successor(key: K): [K, V] | undefined;
  range(lo?: K, hi?: K): IterableIterator<[K, V]>;
  validate(): true | string;
}

/**
 * Sorted array with gaps. Elements stay in order while a binary hierarchy of
 * density windows decides where to spread an update; `scan` skips gaps and
 * yields values in order. `undefined` is not a valid element.
 */
export interface PackedMemoryArray<T> {
  readonly size: number;
  readonly capacity: number;
  readonly compare: Comparator<T>;
  insert(value: T): void;
  delete(value: T): boolean;
  scan(lo?: T, hi?: T): IterableIterator<T>;
  validate(): true | string;
}

/**
 * Options for {@link PackedMemoryArray}. `capacity` is the initial slot count,
 * rounded up to a power of two of at least four; the array grows and shrinks as
 * elements arrive (the first insertion re-sizes it to the density thresholds).
 * An optional {@link SimulatedBlockModel} counts the element slots that
 * operations touch.
 */
export interface PackedMemoryArrayOptions {
  capacity?: number;
  blockModel?: SimulatedBlockModel;
}

/**
 * Options for {@link SimulatedBlockModel}. `blockSize` is `B` in elements and
 * `cacheSize` is `M` in elements (default `4 * blockSize`). The model only
 * counts memory transfers, it does not own the data.
 */
export interface SimulatedBlockModelOptions {
  blockSize: number;
  cacheSize?: number;
}

/**
 * Options for {@link VebLayoutTree}. A shared {@link SimulatedBlockModel}
 * records one transfer per block miss as the search visits layout positions.
 */
export interface VebLayoutTreeOptions<K, V = K> {
  compare?: Comparator<K>;
  blockModel?: SimulatedBlockModel;
}

/**
 * Options for {@link CacheObliviousBTree}. The packed-memory array starts at
 * `capacity` slots (rounded up to a power of two of at least four), and an
 * optional block model records the transfers of the packed array (region 0)
 * and the van Emde Boas index (region 1).
 */
export interface CacheObliviousBTreeOptions {
  capacity?: number;
  blockModel?: SimulatedBlockModel;
}

/**
 * Options for {@link funnelSort}. An optional {@link SimulatedBlockModel}
 * counts the transfers of the working array, the funnel buffers, and the merge
 * output.
 */
export interface FunnelSortOptions {
  blockModel?: SimulatedBlockModel;
}

/**
 * Public contracts collected for the module barrel. `CacheObliviousBTree`
 * implements the shared `OrderedMap` contract and `FunnelHeap` the shared
 * `PriorityQueue` contract.
 */
export type CacheObliviousMap<K, V = K> = OrderedMap<K, V>;
export type FunnelPriorityQueue<T> = PriorityQueue<T>;
