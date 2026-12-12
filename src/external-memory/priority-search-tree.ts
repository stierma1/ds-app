import { assertDefined } from "../core/index.ts";
import { BlockBTree } from "./block-btree.ts";
import type { BlockTreeEntry } from "./block-btree.ts";
import { resolveExternalOptions, validateFinite } from "./util.ts";
import type {
  BlockStore,
  ExternalOptions,
  ExternalPrioritySearchTree as ExternalPrioritySearchTreeContract,
} from "./types.ts";

interface PointRecord<T> extends BlockTreeEntry {
  readonly x: number;
  readonly y: number;
  readonly value: T;
}

function comparePoint<T>(left: PointRecord<T>, right: PointRecord<T>): number {
  return left.x - right.x || left.seq - right.seq;
}

/**
 * External three-sided priority-search tree. Points are stored in a blocked
 * B-tree ordered by `(x, seq)` and every node caches its `x` interval and the
 * minimum `y` in its subtree. A query `xMin <= x <= xMax, y <= yMax` prunes
 * blocks outside the `x` window or with every `y` above `yMax`, so it visits
 * `O(log_B n + k / B)` blocks.
 *
 * Duplicate points are allowed, `delete` retires the earliest matching
 * insertion, and results follow insertion order.
 */
export class ExternalPrioritySearchTree<T>
  implements ExternalPrioritySearchTreeContract<T>
{
  private readonly _tree: BlockBTree<PointRecord<T>>;
  private _nextSeq = 0;

  constructor(options: ExternalOptions | BlockStore) {
    this._tree = new BlockBTree<PointRecord<T>>(
      resolveExternalOptions(options).store,
      comparePoint,
      (entry) => (entry.value === undefined ? "a point has an undefined value" : undefined),
    );
  }

  /** O(1): number of stored points. */
  get size(): number {
    return this._tree.size;
  }

  /** O(log_B n) amortized: inserts a point and its value. */
  insert(x: number, y: number, value: T): void {
    validateFinite(x, "x");
    validateFinite(y, "y");
    assertDefined(value, "value");
    this._tree.insert({
      key: x,
      aux: y,
      x,
      y,
      value,
      seq: this._nextSeq++,
    });
  }

  /** O(log_B n) amortized: removes the earliest point with these coordinates. */
  delete(x: number, y: number): boolean {
    validateFinite(x, "x");
    validateFinite(y, "y");
    return this._tree.deleteFirst(x, (entry) => entry.y === y) !== undefined;
  }

  /** O(log_B n + k / B): values in the closed three-sided query window, in insertion order. */
  query3Sided(xMin: number, xMax: number, yMax: number): T[] {
    validateFinite(xMin, "xMin");
    validateFinite(xMax, "xMax");
    validateFinite(yMax, "yMax");
    if (xMin > xMax) {
      return [];
    }
    const found = this._tree.collect(
      (entry) => entry.x >= xMin && entry.x <= xMax && entry.y <= yMax,
      (node) =>
        node.maxKey >= xMin &&
        node.minKey <= xMax &&
        node.minAux <= yMax,
    );
    found.sort((left, right) => left.seq - right.seq);
    return found.map((entry) => entry.value);
  }

  /** O(n): checks the blocked tree, coordinates, and values. */
  validate(): true | string {
    return this._tree.validate();
  }
}
