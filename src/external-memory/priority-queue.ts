import { resolveComparator } from "../core/index.ts";
import type { Comparator } from "../core/index.ts";
import { BufferTree } from "./buffer-tree.ts";
import { assertEncodable } from "./codec.ts";
import { resolveExternalOptions } from "./util.ts";
import type {
  BlockStore,
  ExternalOptions,
  ExternalPriorityQueue as ExternalPriorityQueueContract,
} from "./types.ts";

/** A queued element and its push serial (the stability tie-break). */
type QueueKey<T> = [T, number];

/**
 * External priority queue (Arge's buffer-tree priority queue). Elements live in
 * a {@link BufferTree} keyed by `(value, serial)`, except for an in-memory
 * *min-buffer* of at most `max(B, floor(M / 4))` elements that are no larger
 * than anything in the tree.
 *
 * - `push(x)` goes to the min-buffer when `x` is smaller than the min-buffer's
 *   largest element (evicting that largest element into the tree when the
 *   min-buffer is full); otherwise it is buffered in the tree.
 * - `pop()` and `peek()` serve the min-buffer. When it is empty, the buffers on
 *   the tree's leftmost path are emptied and the smallest `max(B, M / 4)`
 *   elements are moved from the leftmost leaves into the min-buffer.
 *
 * A refill costs `O((M / B) log_{M/B}(n / B))` transfers and yields `Θ(M)`
 * elements, so both operations cost `O((1 / B) log_{M/B}(n / B))` amortized
 * transfers. Equal values pop in push order. Values must be encodable (see
 * `codec.ts`); a value that passed through the store comes back as a
 * structural copy.
 */
export class ExternalPriorityQueue<T>
  implements ExternalPriorityQueueContract<T>
{
  readonly compare: Comparator<T>;
  private readonly _tree: BufferTree<QueueKey<T>, null>;
  private readonly _order: (left: QueueKey<T>, right: QueueKey<T>) => number;
  private readonly _minCapacity: number;
  /** Min-buffer sorted in descending order, so the minimum is at the end. */
  private _min: Array<QueueKey<T>> = [];
  private _count = 0;
  private _nextSerial = 0;

  constructor(compare: Comparator<T>, options: ExternalOptions | BlockStore);
  constructor(options: ExternalOptions & { compare?: Comparator<T> });
  constructor(
    compareOrOptions: Comparator<T> | (ExternalOptions & { compare?: Comparator<T> }),
    options?: ExternalOptions | BlockStore,
  ) {
    const fromOptions = typeof compareOrOptions === "function" ? undefined : compareOrOptions;
    this.compare = resolveComparator(
      typeof compareOrOptions === "function" ? compareOrOptions : fromOptions?.compare,
    );
    const resolved = resolveExternalOptions(fromOptions ?? options);
    const compare = this.compare;
    this._order = (left, right) => compare(left[0], right[0]) || left[1] - right[1];
    this._tree = new BufferTree<QueueKey<T>, null>(this._order, resolved);
    this._minCapacity = Math.max(resolved.store.blockSize, Math.floor(resolved.store.memorySize / 4));
  }

  /** O(1): number of queued elements, buffered or not. */
  get size(): number {
    return this._count;
  }

  /** O((1 / B) log_{M/B}(n / B)) amortized transfers: queues a value. */
  push(value: T): void {
    assertEncodable(value, "value");
    const key: QueueKey<T> = [value, this._nextSerial];
    const min = this._min;
    if (min.length > 0 && this._order(key, min[0] as QueueKey<T>) < 0) {
      let low = 0;
      let high = min.length;
      while (low < high) {
        const middle = (low + high) >> 1;
        if (this._order(min[middle] as QueueKey<T>, key) > 0) {
          low = middle + 1;
        } else {
          high = middle;
        }
      }
      min.splice(low, 0, key);
      if (min.length > this._minCapacity) {
        const evicted = min.shift() as QueueKey<T>;
        this._tree.insert(evicted, null);
      }
    } else {
      this._tree.insert(key, null);
    }
    this._nextSerial++;
    this._count++;
  }

  /** O((1 / B) log_{M/B}(n / B)) amortized transfers: removes and returns the minimum. */
  pop(): T | undefined {
    if (this._min.length === 0 && !this._refill()) {
      return undefined;
    }
    this._count--;
    return (this._min.pop() as QueueKey<T>)[0];
  }

  /** O((1 / B) log_{M/B}(n / B)) amortized transfers: the minimum without removing it. */
  peek(): T | undefined {
    if (this._min.length === 0 && !this._refill()) {
      return undefined;
    }
    return (this._min[this._min.length - 1] as QueueKey<T>)[0];
  }

  /**
   * Flushes the tree and checks it, the min-buffer order, that every
   * min-buffer element is no larger than the tree minimum, and the count.
   */
  validate(): true | string {
    const result = this._tree.validate();
    if (result !== true) {
      return result;
    }
    for (let index = 1; index < this._min.length; index++) {
      if (this._order(this._min[index - 1] as QueueKey<T>, this._min[index] as QueueKey<T>) <= 0) {
        return "the min-buffer is out of order";
      }
    }
    const treeSize = this._tree._appliedSize;
    if (this._min.length > 0 && treeSize > 0) {
      const smallest = this._tree._peekMinimum();
      if (smallest !== undefined && this._order(this._min[0] as QueueKey<T>, smallest[0]) > 0) {
        return "a min-buffer element is larger than the tree minimum";
      }
    }
    if (treeSize + this._min.length !== this._count) {
      return `queue size is ${this._count} but ${treeSize + this._min.length} elements are stored`;
    }
    return true;
  }

  private _refill(): boolean {
    if (this._count === 0) {
      return false;
    }
    const taken = this._tree._takeSmallest(this._minCapacity);
    taken.reverse();
    this._min = taken.map((entry) => entry[0]);
    return this._min.length > 0;
  }
}
