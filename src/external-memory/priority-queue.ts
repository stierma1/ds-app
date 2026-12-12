import { assertDefined, resolveComparator } from "../core/index.ts";
import type { Comparator } from "../core/index.ts";
import { BufferTree } from "./buffer-tree.ts";
import { resolveExternalOptions } from "./util.ts";
import type {
  BlockStore,
  ExternalOptions,
  ExternalPriorityQueue as ExternalPriorityQueueContract,
} from "./types.ts";

interface QueueEntry<T> {
  readonly value: T;
  readonly serial: number;
}

/**
 * External priority queue built on a buffer tree. Entries are ordered by the
 * supplied comparator; equal values break ties by insertion order, so
 * duplicates are stable. The buffer tree absorbs pushes in batches and `pop`
 * empties only the buffers needed to expose the minimum.
 */
export class ExternalPriorityQueue<T>
  implements ExternalPriorityQueueContract<T>
{
  readonly compare: Comparator<T>;
  private readonly _tree: BufferTree<QueueEntry<T>, T>;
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
    this._tree = new BufferTree<QueueEntry<T>, T>(
      (left, right) =>
        compare(left.value, right.value) || left.serial - right.serial,
      resolved,
    );
  }

  /** O(1): number of live pushes, including those still buffered. */
  get size(): number {
    return this._count;
  }

  /** O(1): buffers a value. */
  push(value: T): void {
    assertDefined(value, "value");
    const entry: QueueEntry<T> = { value, serial: this._nextSerial++ };
    this._tree.insert(entry, value);
    this._count++;
  }

  /** O((1 / B) log_{M/B}(n / B)) amortized: removes and returns the minimum. */
  pop(): T | undefined {
    const minimum = this._tree.takeMinimum();
    if (minimum === undefined) {
      return undefined;
    }
    this._count--;
    return minimum[1];
  }

  /** O((1 / B) log_{M/B}(n / B)) amortized: the current minimum without removing it. */
  peek(): T | undefined {
    return this._tree.minimum()?.[1];
  }

  /** O(n): flushes and checks both the buffer tree and the live count. */
  validate(): true | string {
    const result = this._tree.validate();
    if (result !== true) {
      return result;
    }
    const treeSize = this._tree.size;
    if (treeSize !== this._count) {
      return `queue size is ${this._count} but the buffer tree holds ${treeSize}`;
    }
    return true;
  }
}
