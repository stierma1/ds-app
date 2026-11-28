import {
  assertInteger,
  ContainerBase,
} from "../core/index.ts";
import type { Comparator, RangeOptions } from "../core/index.ts";
import { PageCounter } from "./disk.ts";
import { PromiseBTree } from "./async.ts";

/**
 * Shared base for the B-tree family. It centralizes the simulated page-traffic counters and the
 * Promise API, so every variant reports the same block-transfer statistics and can be driven
 * asynchronously without duplicating wrapper code.
 *
 * Each node is treated as one disk page: `pageReads` counts node visits and `pageWrites` counts
 * logical pages written on the mutation path (`height + 1` for set/delete; one for clear and every
 * page for bulk load). `blockTransfers` is their sum.
 */
export abstract class BTreeBase<K, V> extends ContainerBase<[K, V]> {
  protected readonly _pages = new PageCounter();

  /** Successful page reads since construction or the last reset. */
  get pageReads(): number {
    return this._pages.reads;
  }

  /** Page writes since construction or the last reset. */
  get pageWrites(): number {
    return this._pages.writes;
  }

  /** Total simulated block transfers (reads plus writes). */
  get blockTransfers(): number {
    return this._pages.blockTransfers;
  }

  /** Alias for `pageReads`, matching the `BlockStore` vocabulary. */
  get reads(): number {
    return this._pages.reads;
  }

  /** Alias for `pageWrites`, matching the `BlockStore` vocabulary. */
  get writes(): number {
    return this._pages.writes;
  }

  /** O(1): page-traffic snapshot. */
  get pageStats(): {
    readonly reads: number;
    readonly writes: number;
    readonly blockTransfers: number;
  } {
    return {
      reads: this._pages.reads,
      writes: this._pages.writes,
      blockTransfers: this._pages.blockTransfers,
    };
  }

  /** O(1): zeroes the simulated page counters. */
  resetPageCounters(): void {
    this._pages.reset();
  }

  /** @internal O(1): records one or more page reads. */
  protected recordPageRead(count = 1): void {
    if (count > 0) {
      this._pages.reads += count;
    }
  }

  /** @internal O(1): records one or more page writes. */
  protected recordPageWrite(count = 1): void {
    if (count > 0) {
      this._pages.writes += count;
    }
  }

  /** @internal O(n): counts nodes in a subtree, treating each node as one page. */
  protected countPageNodes(root: unknown): number {
    if (root === null || root === undefined) {
      return 0;
    }
    let count = 1;
    const children = (root as { children?: unknown[] }).children;
    if (Array.isArray(children)) {
      for (const child of children) {
        count += this.countPageNodes(child);
      }
    }
    return count;
  }

  abstract readonly compare: Comparator<K>;
  abstract readonly order: number;
  abstract readonly height: number;
  abstract readonly minFill: number;

  abstract set(key: K, value: V): this;
  abstract get(key: K): V | undefined;
  abstract has(key: K): boolean;
  abstract delete(key: K): boolean;
  abstract min(): [K, V] | undefined;
  abstract max(): [K, V] | undefined;
  abstract predecessor(key: K): [K, V] | undefined;
  abstract successor(key: K): [K, V] | undefined;
  abstract at(index: number): [K, V] | undefined;
  abstract indexOf(key: K): number;
  abstract range(
    lo?: K,
    hi?: K,
    options?: RangeOptions<K>,
  ): IterableIterator<[K, V]>;
  abstract keys(): IterableIterator<K>;
  abstract values(): IterableIterator<V>;
  abstract entries(): IterableIterator<[K, V]>;
  abstract bulkLoad(entries: Iterable<[K, V]>): void;

  /** O(1): a Promise-only view over this tree. */
  asPromise(): PromiseBTree<K, V> {
    return new PromiseBTree(this);
  }

  /** Promise API: the value for `key`, or undefined when absent. */
  async getAsync(key: K): Promise<V | undefined> {
    return this.defer(() => this.get(key));
  }

  /** Promise API: membership test. */
  async hasAsync(key: K): Promise<boolean> {
    return this.defer(() => this.has(key));
  }

  /** Promise API: replaces or inserts an entry. */
  async setAsync(key: K, value: V): Promise<this> {
    return this.defer(() => this.set(key, value));
  }

  /** Promise API: removes an entry. */
  async deleteAsync(key: K): Promise<boolean> {
    return this.defer(() => this.delete(key));
  }

  /** Promise API: the first entry. */
  async minAsync(): Promise<[K, V] | undefined> {
    return this.defer(() => this.min());
  }

  /** Promise API: the last entry. */
  async maxAsync(): Promise<[K, V] | undefined> {
    return this.defer(() => this.max());
  }

  /** Promise API: largest entry strictly below `key`. */
  async predecessorAsync(key: K): Promise<[K, V] | undefined> {
    return this.defer(() => this.predecessor(key));
  }

  /** Promise API: smallest entry strictly above `key`. */
  async successorAsync(key: K): Promise<[K, V] | undefined> {
    return this.defer(() => this.successor(key));
  }

  /** Promise API: select by rank. */
  async atAsync(index: number): Promise<[K, V] | undefined> {
    assertInteger(index);
    return this.defer(() => this.at(index));
  }

  /** Promise API: rank of a key. */
  async indexOfAsync(key: K): Promise<number> {
    return this.defer(() => this.indexOf(key));
  }

  /** Promise API: materializes a range. */
  async rangeAsync(
    lo?: K,
    hi?: K,
    options?: RangeOptions<K>,
  ): Promise<Array<[K, V]>> {
    return this.defer(() => [...this.range(lo, hi, options)]);
  }

  /** Promise API: materializes every key. */
  async keysAsync(): Promise<K[]> {
    return this.defer(() => [...this.keys()]);
  }

  /** Promise API: materializes every value. */
  async valuesAsync(): Promise<V[]> {
    return this.defer(() => [...this.values()]);
  }

  /** Promise API: materializes every entry. */
  async entriesAsync(): Promise<Array<[K, V]>> {
    return this.defer(() => [...this.entries()]);
  }

  /** Promise API: materializes the in-order snapshot. */
  async toArrayAsync(): Promise<Array<[K, V]>> {
    return this.defer(() => this.toArray());
  }

  /** Promise API: removes every entry. */
  async clearAsync(): Promise<void> {
    await this.defer(() => this.clear());
  }

  /** Promise API: replaces the contents from sorted entries. */
  async bulkLoadAsync(entries: Iterable<[K, V]>): Promise<void> {
    await this.defer(() => this.bulkLoad(entries));
  }

  /** Promise API: invariant check. */
  async validateAsync(): Promise<true | string> {
    return this.defer(() => this.validate());
  }

  /** Promise API: stable JSON representation. */
  async serializeAsync(): Promise<string> {
    return this.defer(() => this.serialize());
  }

  /** O(1): defers an operation by one microtask, modelling an asynchronous disk round trip. */
  protected async defer<U>(operation: () => U): Promise<U> {
    await Promise.resolve();
    return operation();
  }
}
