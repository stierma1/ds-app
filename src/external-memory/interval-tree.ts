import { assertDefined } from "../core/index.ts";
import { BlockBTree } from "./block-btree.ts";
import type { BlockTreeEntry } from "./block-btree.ts";
import {
  resolveExternalOptions,
  validateBounds,
  validateFinite,
} from "./util.ts";
import type {
  BlockStore,
  ExternalIntervalIndex,
  ExternalOptions,
} from "./types.ts";

interface IntervalRecord<T> extends BlockTreeEntry {
  readonly lo: number;
  readonly hi: number;
  readonly value: T;
}

function compareInterval<T>(left: IntervalRecord<T>, right: IntervalRecord<T>): number {
  return left.lo - right.lo || left.seq - right.seq;
}

/**
 * External interval tree over a blocked, augmented B-tree. Intervals are stored
 * at leaves ordered by `(lo, seq)`; every node caches the smallest `lo`, the
 * largest `lo`, and the largest `hi` in its subtree. A stabbing query descends
 * only into blocks whose `lo` interval and `hi` bound can contain the point, so
 * it visits `O(log_B n + k / B)` blocks.
 *
 * Closed endpoints are included and results follow insertion order.
 */
export class ExternalIntervalTree<T> implements ExternalIntervalIndex<T> {
  private readonly _tree: BlockBTree<IntervalRecord<T>>;
  private _nextSeq = 0;

  constructor(options: ExternalOptions | BlockStore) {
    this._tree = new BlockBTree<IntervalRecord<T>>(
      resolveExternalOptions(options).store,
      compareInterval,
      (entry) => {
        if (entry.value === undefined) {
          return "an interval has an undefined value";
        }
        if (entry.hi < entry.lo) {
          return "an interval ends before it starts";
        }
        return undefined;
      },
    );
  }

  /** O(1): number of stored intervals. */
  get size(): number {
    return this._tree.size;
  }

  /** O(log_B n) amortized: inserts a closed interval and its value. */
  insert(lo: number, hi: number, value: T): void {
    validateBounds(lo, hi);
    assertDefined(value, "value");
    this._tree.insert({
      key: lo,
      aux: hi,
      lo,
      hi,
      value,
      seq: this._nextSeq++,
    });
  }

  /** O(log_B n) amortized: removes the earliest matching interval/value pair. */
  delete(lo: number, hi: number, value?: T): boolean {
    validateBounds(lo, hi);
    const removed = this._tree.deleteFirst(
      lo,
      (entry) =>
        entry.hi === hi && (value === undefined || Object.is(entry.value, value)),
    );
    return removed !== undefined;
  }

  /** O(log_B n + k / B): values whose closed interval contains `point`, in insertion order. */
  stab(point: number): T[] {
    validateFinite(point, "point");
    const found = this._tree.collect(
      (entry) => entry.lo <= point && point <= entry.hi,
      (node) => node.minKey <= point && node.maxAux >= point,
    );
    found.sort((left, right) => left.seq - right.seq);
    return found.map((entry) => entry.value);
  }

  /** O(n): checks the blocked tree, endpoint ordering, and values. */
  validate(): true | string {
    return this._tree.validate();
  }
}
