import { IntervalIndexBase } from "./base.ts";
import type { Interval, IntervalEntry, IntervalTreeOptions } from "./types.ts";
import {
  readIntervalEntries,
  validateFinite,
  validateInterval,
} from "./validation.ts";

/** One centered interval tree node: a center plus the intervals spanning it, sorted both ways. */
class CenteredNode<T> {
  readonly center: number;
  readonly byLo: IntervalEntry<T>[];
  readonly byHi: IntervalEntry<T>[];
  minLo: number;
  maxHi: number;
  left: CenteredNode<T> | null = null;
  right: CenteredNode<T> | null = null;

  constructor(
    center: number,
    byLo: IntervalEntry<T>[],
    byHi: IntervalEntry<T>[],
  ) {
    this.center = center;
    this.byLo = byLo;
    this.byHi = byHi;
    this.minLo = center;
    this.maxHi = center;
  }
}

/**
 * O(n log n): balances a centered interval tree over the endpoints of `entries`. The entries are
 * sorted once by `lo` and once by `hi`; every level then finds its median endpoint by merging the two
 * sorted orders and partitions both orders stably in O(n), so no level re-sorts.
 */
function buildCentered<T>(
  entries: IntervalEntry<T>[],
): CenteredNode<T> | null {
  return buildCenteredSorted(
    entries.slice().sort(byLo),
    entries.slice().sort(byHi),
  );
}

/**
 * O(n) per call plus its recursion: `sortedByLo` is ascending `(lo, seq)` and `sortedByHi` is
 * descending `hi`, then ascending `seq`; both hold the same entries.
 */
function buildCenteredSorted<T>(
  sortedByLo: IntervalEntry<T>[],
  sortedByHi: IntervalEntry<T>[],
): CenteredNode<T> | null {
  const count = sortedByLo.length;
  if (count === 0) {
    return null;
  }
  const center = medianEndpoint(sortedByLo, sortedByHi);

  const leftByLo: IntervalEntry<T>[] = [];
  const rightByLo: IntervalEntry<T>[] = [];
  const centerByLo: IntervalEntry<T>[] = [];
  for (const entry of sortedByLo) {
    const side = sideOf(entry, center);
    (side < 0 ? leftByLo : side > 0 ? rightByLo : centerByLo).push(entry);
  }
  const leftByHi: IntervalEntry<T>[] = [];
  const rightByHi: IntervalEntry<T>[] = [];
  const centerByHi: IntervalEntry<T>[] = [];
  for (const entry of sortedByHi) {
    const side = sideOf(entry, center);
    (side < 0 ? leftByHi : side > 0 ? rightByHi : centerByHi).push(entry);
  }

  const node = new CenteredNode<T>(center, centerByLo, centerByHi);
  node.left = buildCenteredSorted(leftByLo, leftByHi);
  node.right = buildCenteredSorted(rightByLo, rightByHi);

  // The center list is sorted both ways, so its extreme endpoints are its first elements.
  let minLo = Math.min(center, (centerByLo[0] as IntervalEntry<T>).interval.lo);
  let maxHi = Math.max(center, (centerByHi[0] as IntervalEntry<T>).interval.hi);
  if (node.left !== null) {
    minLo = Math.min(minLo, node.left.minLo);
    maxHi = Math.max(maxHi, node.left.maxHi);
  }
  if (node.right !== null) {
    minLo = Math.min(minLo, node.right.minLo);
    maxHi = Math.max(maxHi, node.right.maxHi);
  }
  node.minLo = minLo;
  node.maxHi = maxHi;
  return node;
}

/** O(1): -1 when the interval ends before `center`, 1 when it starts after it, else 0. */
function sideOf<T>(entry: IntervalEntry<T>, center: number): number {
  if (entry.interval.hi < center) {
    return -1;
  }
  return entry.interval.lo > center ? 1 : 0;
}

/**
 * O(n): the endpoint at index `n` of the ascending multiset of all `2n` endpoints, found by merging
 * the ascending `lo` values with the `hi` values (read backwards from the descending order). Every
 * side of the split then holds at most half of the intervals, so the tree depth is O(log n).
 */
function medianEndpoint<T>(
  sortedByLo: IntervalEntry<T>[],
  sortedByHi: IntervalEntry<T>[],
): number {
  const count = sortedByLo.length;
  let loIndex = 0;
  let hiIndex = count - 1;
  let current = 0;
  for (let taken = 0; taken <= count; taken++) {
    const lo =
      loIndex < count
        ? (sortedByLo[loIndex] as IntervalEntry<T>).interval.lo
        : Number.POSITIVE_INFINITY;
    const hi =
      hiIndex >= 0
        ? (sortedByHi[hiIndex] as IntervalEntry<T>).interval.hi
        : Number.POSITIVE_INFINITY;
    if (lo <= hi) {
      current = lo;
      loIndex++;
    } else {
      current = hi;
      hiIndex--;
    }
  }
  return current;
}

/** O(1) per call: ascending `lo`, then insertion order. */
function byLo<T>(a: IntervalEntry<T>, b: IntervalEntry<T>): number {
  return a.interval.lo - b.interval.lo || a.seq - b.seq;
}

/** O(1) per call: descending `hi`, then insertion order. */
function byHi<T>(a: IntervalEntry<T>, b: IntervalEntry<T>): number {
  return b.interval.hi - a.interval.hi || a.seq - b.seq;
}

/**
 * Centered interval tree (Edelsbrunner-McCreight). Intervals are stored at the highest node whose
 * center they contain, in a list sorted by `lo` and another sorted by `hi`.
 *
 * Mutations mark the structure dirty; the next query rebuilds a balanced centered tree from the live
 * intervals. After a rebuild, stabbing walks one root-to-leaf path and scans only the matches, so it
 * costs `O(log n + k)`; range overlap uses subtree `lo`/`hi` bounds.
 */
export class IntervalTree<T> extends IntervalIndexBase<T> {
  private _root: CenteredNode<T> | null = null;
  private _dirty = false;

  /** O(1); accepts a seed for interface compatibility with the augmented variant. */
  constructor(_options: IntervalTreeOptions = {}) {
    super();
  }

  /** O(n log n): validates a serialized centered interval tree and rebuilds it. */
  static deserialize<T>(
    json: unknown,
    options: IntervalTreeOptions = {},
  ): IntervalTree<T> {
    const tree = new IntervalTree<T>(options);
    for (const entry of readIntervalEntries<T>(json, "IntervalTree")) {
      tree.insert(entry.interval, entry.value);
    }
    return tree;
  }

  protected override get serializationType(): string {
    return "IntervalTree";
  }

  protected override onInsert(_entry: IntervalEntry<T>): void {
    this._dirty = true;
  }

  protected override onDelete(_entry: IntervalEntry<T>): void {
    this._dirty = true;
  }

  protected override onClear(): void {
    this._root = null;
    this._dirty = false;
  }

  override stab(point: number): T[] {
    const query = validateFinite(point, "point");
    this.ensureBuilt();
    const found: IntervalEntry<T>[] = [];
    let node = this._root;
    while (node !== null) {
      if (query < node.center) {
        for (const entry of node.byLo) {
          if (entry.interval.lo > query) {
            break;
          }
          found.push(entry);
        }
        node = node.left;
      } else if (query > node.center) {
        for (const entry of node.byHi) {
          if (entry.interval.hi < query) {
            break;
          }
          found.push(entry);
        }
        node = node.right;
      } else {
        for (const entry of node.byLo) {
          found.push(entry);
        }
        break;
      }
    }
    found.sort((a, b) => a.seq - b.seq);
    return found.map((entry) => entry.value);
  }

  override overlap(interval: Interval): T[] {
    const query = validateInterval(interval);
    this.ensureBuilt();
    const found: IntervalEntry<T>[] = [];
    this.collectOverlap(this._root, query, found);
    found.sort((a, b) => a.seq - b.seq);
    return found.map((entry) => entry.value);
  }

  override enclosing(point: number): T[] {
    const query = validateFinite(point, "point");
    this.ensureBuilt();
    const found: IntervalEntry<T>[] = [];
    let node = this._root;
    while (node !== null) {
      if (query < node.center) {
        for (const entry of node.byLo) {
          if (entry.interval.lo >= query) {
            break;
          }
          found.push(entry);
        }
        node = node.left;
      } else if (query > node.center) {
        for (const entry of node.byHi) {
          if (entry.interval.hi <= query) {
            break;
          }
          found.push(entry);
        }
        node = node.right;
      } else {
        for (const entry of node.byLo) {
          if (
            entry.interval.lo < query &&
            query < entry.interval.hi
          ) {
            found.push(entry);
          }
        }
        break;
      }
    }
    found.sort((a, b) => a.seq - b.seq);
    return found.map((entry) => entry.value);
  }

  protected override validateStructure(): true | string {
    if (this._dirty) {
      return true;
    }
    if (this._size === 0) {
      return this._root === null ? true : "centered tree root is not empty";
    }
    if (this._root === null) {
      return "centered tree root is missing";
    }
    const seen = new Set<IntervalEntry<T>>();
    const inspection = this.inspectNode(this._root, seen);
    if (inspection !== true) {
      return inspection;
    }
    return seen.size === this._size
      ? true
      : `centered tree holds ${seen.size} intervals but size is ${this._size}`;
  }

  private ensureBuilt(): void {
    if (!this._dirty && (this._root !== null || this._size === 0)) {
      return;
    }
    this._root = buildCentered(this.activeEntries());
    this._dirty = false;
  }

  private collectOverlap(
    node: CenteredNode<T> | null,
    query: Interval,
    found: IntervalEntry<T>[],
  ): void {
    if (node === null || node.maxHi < query.lo || node.minLo > query.hi) {
      return;
    }
    // Every interval at a node contains its center, so the side of the query relative to the center
    // determines an early-stopping prefix of one sorted list instead of a full-list scan.
    if (query.hi < node.center) {
      for (const entry of node.byLo) {
        if (entry.interval.lo > query.hi) {
          break;
        }
        found.push(entry);
      }
    } else if (query.lo > node.center) {
      for (const entry of node.byHi) {
        if (entry.interval.hi < query.lo) {
          break;
        }
        found.push(entry);
      }
    } else {
      for (const entry of node.byLo) {
        found.push(entry);
      }
    }
    this.collectOverlap(node.left, query, found);
    this.collectOverlap(node.right, query, found);
  }

  private inspectNode(
    node: CenteredNode<T>,
    seen: Set<IntervalEntry<T>>,
  ): true | string {
    if (node.byLo.length !== node.byHi.length) {
      return "centered tree byLo and byHi lists differ in length";
    }
    for (let index = 1; index < node.byLo.length; index++) {
      if (byLo(node.byLo[index - 1] as IntervalEntry<T>, node.byLo[index] as IntervalEntry<T>) > 0) {
        return "centered tree byLo list is not sorted";
      }
    }
    for (let index = 1; index < node.byHi.length; index++) {
      if (byHi(node.byHi[index - 1] as IntervalEntry<T>, node.byHi[index] as IntervalEntry<T>) > 0) {
        return "centered tree byHi list is not sorted";
      }
    }
    if (node.byLo.length === 0) {
      return "centered tree node has no intervals";
    }
    let minLo = node.center;
    let maxHi = node.center;
    for (const entry of node.byLo) {
      if (!entry.active) {
        return "centered tree contains an inactive interval";
      }
      if (seen.has(entry)) {
        return "centered tree stores an interval twice";
      }
      seen.add(entry);
      if (
        entry.interval.lo > node.center ||
        entry.interval.hi < node.center
      ) {
        return "centered tree interval does not contain its center";
      }
      minLo = Math.min(minLo, entry.interval.lo);
      maxHi = Math.max(maxHi, entry.interval.hi);
    }
    // Every byLo entry was distinct, so byHi matches it iff it removes each of them exactly once.
    const unmatched = new Set(node.byLo);
    for (const entry of node.byHi) {
      if (!unmatched.delete(entry)) {
        return "centered tree byHi list does not match its byLo list";
      }
    }
    if (node.left !== null) {
      if (node.left.maxHi >= node.center) {
        return "centered tree left subtree crosses the center";
      }
      const left = this.inspectNode(node.left, seen);
      if (left !== true) {
        return left;
      }
      minLo = Math.min(minLo, node.left.minLo);
      maxHi = Math.max(maxHi, node.left.maxHi);
    }
    if (node.right !== null) {
      if (node.right.minLo <= node.center) {
        return "centered tree right subtree crosses the center";
      }
      const right = this.inspectNode(node.right, seen);
      if (right !== true) {
        return right;
      }
      minLo = Math.min(minLo, node.right.minLo);
      maxHi = Math.max(maxHi, node.right.maxHi);
    }
    if (node.minLo !== minLo || node.maxHi !== maxHi) {
      return "centered tree has a stale subtree bound";
    }
    return true;
  }
}

/** Descriptive alias for the centered implementation. */
export { IntervalTree as CenteredIntervalTree };
