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

/** O(n log n): balances a centered interval tree over the endpoints of `entries`. */
function buildCentered<T>(
  entries: IntervalEntry<T>[],
): CenteredNode<T> | null {
  if (entries.length === 0) {
    return null;
  }
  const endpoints: number[] = [];
  for (const entry of entries) {
    endpoints.push(entry.interval.lo, entry.interval.hi);
  }
  endpoints.sort((a, b) => a - b);
  const center = endpoints[endpoints.length >> 1] as number;

  const leftEntries: IntervalEntry<T>[] = [];
  const rightEntries: IntervalEntry<T>[] = [];
  const centerEntries: IntervalEntry<T>[] = [];
  for (const entry of entries) {
    if (entry.interval.hi < center) {
      leftEntries.push(entry);
    } else if (entry.interval.lo > center) {
      rightEntries.push(entry);
    } else {
      centerEntries.push(entry);
    }
  }

  const node = new CenteredNode<T>(
    center,
    centerEntries.slice().sort(byLo),
    centerEntries.slice().sort(byHi),
  );
  node.left = buildCentered(leftEntries);
  node.right = buildCentered(rightEntries);

  let minLo = center;
  let maxHi = center;
  for (const entry of centerEntries) {
    minLo = Math.min(minLo, entry.interval.lo);
    maxHi = Math.max(maxHi, entry.interval.hi);
  }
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
    return this.inspectNode(this._root);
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

  private inspectNode(node: CenteredNode<T>): true | string {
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
      if (
        entry.interval.lo > node.center ||
        entry.interval.hi < node.center
      ) {
        return "centered tree interval does not contain its center";
      }
      minLo = Math.min(minLo, entry.interval.lo);
      maxHi = Math.max(maxHi, entry.interval.hi);
    }
    if (node.left !== null) {
      if (node.left.maxHi >= node.center) {
        return "centered tree left subtree crosses the center";
      }
      const left = this.inspectNode(node.left);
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
      const right = this.inspectNode(node.right);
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
