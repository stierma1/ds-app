import type { Comparator, Container } from "../core/index.ts";

/**
 * Immutable cons list (`PersistentList`). `push` prepends, so the head is the
 * most recently pushed value and iteration yields newest-first. Every update
 * returns a new list that shares the untouched tail with the receiver.
 */
export interface PersistentList<T> extends Container<T> {
  push(value: T): PersistentList<T>;
  pop(): PersistentList<T>;
  peek(): T | undefined;
  /** O(i) positional read from the head; undefined past the end. */
  get(index: number): T | undefined;
}

/**
 * Immutable bitmapped vector. Indexed reads and updates descend a 32-ary trie
 * in O(log_32 n); `push`/`pop` copy only the right spine and the tail buffer.
 */
export interface PersistentVector<T> extends Container<T> {
  get(index: number): T | undefined;
  set(index: number, value: T): PersistentVector<T>;
  push(value: T): PersistentVector<T>;
  pop(): PersistentVector<T>;
}

/**
 * Immutable double-ended queue (Okasaki's real-time deque). Every push, pop,
 * and endpoint read is O(1) worst case, including on old versions.
 */
export interface PersistentDeque<T> extends Container<T> {
  pushFront(value: T): PersistentDeque<T>;
  pushBack(value: T): PersistentDeque<T>;
  popFront(): PersistentDeque<T>;
  popBack(): PersistentDeque<T>;
  front(): T | undefined;
  back(): T | undefined;
}

/**
 * Immutable ordered map (path-copied AVL tree). `set` and `delete` return a
 * new map that shares every untouched subtree with the receiver; every
 * operation is O(log n) worst case.
 */
export interface PersistentMap<K, V = K> extends Container<[K, V]> {
  readonly compare: Comparator<K>;
  get(key: K): V | undefined;
  has(key: K): boolean;
  set(key: K, value: V): PersistentMap<K, V>;
  delete(key: K): PersistentMap<K, V>;
  min(): [K, V] | undefined;
  max(): [K, V] | undefined;
  range(lo?: K, hi?: K): IterableIterator<[K, V]>;
  keys(): IterableIterator<K>;
  values(): IterableIterator<V>;
  entries(): IterableIterator<[K, V]>;
}

/** Version handle returned by a `VersionedMap`; creation order is the total order. */
export type VersionId = number;

/**
 * Versioned ordered map: one object holds every version, each addressed by a
 * `VersionId` and stored as a path-copied AVL root. Old versions stay readable and, for fully
 * persistent implementations, updatable as the parent of a new version.
 */
export interface VersionedMap<K, V = K> {
  readonly compare: Comparator<K>;
  readonly latest: VersionId;
  readonly versionCount: number;
  get(key: K, version?: VersionId): V | undefined;
  set(key: K, value: V, from?: VersionId): VersionId;
  delete(key: K, from?: VersionId): VersionId;
  size(version?: VersionId): number;
  entries(version?: VersionId): IterableIterator<[K, V]>;
  validate(): true | string;
}

/** Node-copying map that accepts updates only from the latest version. */
export interface PartiallyPersistentMap<K, V = K> extends VersionedMap<K, V> {}

/** Node-copying map that accepts updates from any live version. */
export interface FullyPersistentMap<K, V = K> extends VersionedMap<K, V> {}
