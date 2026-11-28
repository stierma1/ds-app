import type { Comparator, RangeOptions } from "../core/index.ts";
import type { BTree } from "./types.ts";

/**
 * Promise-only view over a B-tree. Every operation returns a Promise, which models the
 * asynchronous round trip to a block device. Size, order, height, and the transfer counters stay
 * synchronous because they are cached metadata.
 *
 * `PromiseBTree` owns no elements of its own: it delegates to the wrapped tree, so both views see
 * the same contents and counters.
 */
export class PromiseBTree<K, V = K> {
  private readonly tree: BTree<K, V>;

  constructor(tree: BTree<K, V>) {
    this.tree = tree;
  }

  /** O(1): number of entries. */
  get size(): number {
    return this.tree.size;
  }

  /** O(1): true when no entries are stored. */
  isEmpty(): boolean {
    return this.tree.isEmpty();
  }

  /** O(1): configured maximum children per internal node. */
  get order(): number {
    return this.tree.order;
  }

  /** O(1): configured minimum children per internal node. */
  get minFill(): number {
    return this.tree.minFill;
  }

  /** O(1): number of edges from root to leaf. */
  get height(): number {
    return this.tree.height;
  }

  /** O(1): key comparator. */
  get compare(): Comparator<K> {
    return this.tree.compare;
  }

  /** O(1): simulated page reads. */
  get pageReads(): number {
    return this.tree.pageReads;
  }

  /** O(1): simulated page writes. */
  get pageWrites(): number {
    return this.tree.pageWrites;
  }

  /** O(1): simulated block transfers. */
  get blockTransfers(): number {
    return this.tree.blockTransfers;
  }

  /** O(1): zeroes the transfer counters. */
  resetPageCounters(): void {
    this.tree.resetPageCounters();
  }

  /** Promise API: value for `key`, or undefined when absent. */
  async get(key: K): Promise<V | undefined> {
    return this.defer(() => this.tree.get(key));
  }

  /** Promise API: membership test. */
  async has(key: K): Promise<boolean> {
    return this.defer(() => this.tree.has(key));
  }

  /** Promise API: replaces or inserts an entry. */
  async set(key: K, value: V): Promise<this> {
    await this.defer(() => this.tree.set(key, value));
    return this;
  }

  /** Promise API: removes an entry. */
  async delete(key: K): Promise<boolean> {
    return this.defer(() => this.tree.delete(key));
  }

  /** Promise API: the first entry. */
  async min(): Promise<[K, V] | undefined> {
    return this.defer(() => this.tree.min());
  }

  /** Promise API: the last entry. */
  async max(): Promise<[K, V] | undefined> {
    return this.defer(() => this.tree.max());
  }

  /** Promise API: largest entry strictly below `key`. */
  async predecessor(key: K): Promise<[K, V] | undefined> {
    return this.defer(() => this.tree.predecessor(key));
  }

  /** Promise API: smallest entry strictly above `key`. */
  async successor(key: K): Promise<[K, V] | undefined> {
    return this.defer(() => this.tree.successor(key));
  }

  /** Promise API: select by rank. */
  async at(index: number): Promise<[K, V] | undefined> {
    return this.defer(() => this.tree.at(index));
  }

  /** Promise API: rank of a key. */
  async indexOf(key: K): Promise<number> {
    return this.defer(() => this.tree.indexOf(key));
  }

  /** Promise API: materializes a range. */
  async range(
    lo?: K,
    hi?: K,
    options?: RangeOptions<K>,
  ): Promise<Array<[K, V]>> {
    return this.defer(() => [...this.tree.range(lo, hi, options)]);
  }

  /** Promise API: materializes every key. */
  async keys(): Promise<K[]> {
    return this.defer(() => [...this.tree.keys()]);
  }

  /** Promise API: materializes every value. */
  async values(): Promise<V[]> {
    return this.defer(() => [...this.tree.values()]);
  }

  /** Promise API: materializes every entry. */
  async entries(): Promise<Array<[K, V]>> {
    return this.defer(() => [...this.tree.entries()]);
  }

  /** Promise API: materializes the in-order snapshot. */
  async toArray(): Promise<Array<[K, V]>> {
    return this.defer(() => this.tree.toArray());
  }

  /** Promise API: removes every entry. */
  async clear(): Promise<void> {
    await this.defer(() => this.tree.clear());
  }

  /** Promise API: replaces the contents from sorted entries. */
  async bulkLoad(entries: Iterable<[K, V]>): Promise<void> {
    await this.defer(() => this.tree.bulkLoad(entries));
  }

  /** Promise API: invariant check. */
  async validate(): Promise<true | string> {
    return this.defer(() => this.tree.validate());
  }

  /** Promise API: stable JSON representation. */
  async serialize(): Promise<string> {
    return this.defer(() => this.tree.serialize());
  }

  private async defer<U>(operation: () => U): Promise<U> {
    await Promise.resolve();
    return operation();
  }
}

export { PromiseBTree as AsyncBTree };
