import type { Bounds, Point } from "../core/index.ts";
import {
  boxDistance,
  pointInBounds,
  pruneTolerance,
  quickselect,
} from "../spatial/geometry.ts";
import type { DistanceCandidate } from "../spatial/geometry.ts";
import { NearestCollector } from "../spatial/geometry.ts";
import type { SpatialEntry } from "../spatial/types.ts";

import { ApproximateIndexBase } from "./base.ts";
import type { ApproximateCandidates } from "./base.ts";
import {
  boundsContains,
  boundsFarthestDistance,
  boundsIntersect,
  compareEntriesOnAxis,
  expandBounds,
  nearestErrorBound,
  shouldPrune,
  validateEpsilon,
} from "./geometry.ts";
import {
  readApproximateEntries,
  readStructuralOption,
} from "./serialization.ts";
import type { ApproximateOptions } from "./types.ts";

/**
 * One kd-tree node with the tight bounding box of its subtree. A leaf holds a bucket of
 * 1..`leafSize` entries in insertion order and no children; an internal node holds no entries,
 * splits on `axis` at `split` (every left coordinate is `<= split`, every right one `>= split`)
 * and has two non-empty children.
 */
class AkdNode<T> {
  /** Leaf bucket in insertion order, or `null` for an internal node. */
  entries: SpatialEntry<T>[] | null = null;
  axis = 0;
  split = 0;
  left: AkdNode<T> | null = null;
  right: AkdNode<T> | null = null;
  min: number[];
  max: number[];
  count: number;

  constructor(min: number[], max: number[], count: number) {
    this.min = min;
    this.max = max;
    this.count = count;
  }
}

/**
 * O(n log n) worst case: median-split build. A range of at most `leafSize` entries becomes one
 * leaf bucket; a larger range is split at its median on `depth % d` (introselect, linear worst
 * case), so both halves are non-empty and the depth is at most `ceil(log2(n / leafSize))`. Each
 * half of a split holds at least `ceil(leafSize / 2)` entries, so there are at most
 * `n / ceil(leafSize / 2)` leaves and fewer than twice that many nodes.
 */
function buildAkdNode<T>(
  entries: SpatialEntry<T>[],
  depth: number,
  dimensions: number,
  leafSize: number,
): AkdNode<T> {
  if (entries.length <= leafSize) {
    entries.sort((a, b) => a.seq - b.seq);
    const first = (entries[0] as SpatialEntry<T>).point;
    const min = [...first];
    const max = [...first];
    for (let index = 1; index < entries.length; index++) {
      const point = (entries[index] as SpatialEntry<T>).point;
      for (let axis = 0; axis < dimensions; axis++) {
        const coordinate = point[axis] as number;
        if (coordinate < (min[axis] as number)) {
          min[axis] = coordinate;
        }
        if (coordinate > (max[axis] as number)) {
          max[axis] = coordinate;
        }
      }
    }
    const leaf = new AkdNode<T>(min, max, entries.length);
    leaf.entries = entries;
    return leaf;
  }
  const axis = depth % dimensions;
  const median = entries.length >> 1;
  quickselect(entries, median, (a, b) => compareEntriesOnAxis(a, b, axis));
  const split = (entries[median] as SpatialEntry<T>).point[axis] as number;
  const left = buildAkdNode(entries.slice(0, median), depth + 1, dimensions, leafSize);
  const right = buildAkdNode(entries.slice(median), depth + 1, dimensions, leafSize);
  const min = new Array<number>(dimensions);
  const max = new Array<number>(dimensions);
  for (let dimension = 0; dimension < dimensions; dimension++) {
    min[dimension] = Math.min(
      left.min[dimension] as number,
      right.min[dimension] as number,
    );
    max[dimension] = Math.max(
      left.max[dimension] as number,
      right.max[dimension] as number,
    );
  }
  const node = new AkdNode<T>(min, max, left.count + right.count);
  node.axis = axis;
  node.split = split;
  node.left = left;
  node.right = right;
  return node;
}

/** O(subtree): appends every active entry below `node`; used once a box is wholly inside the query. */
function collectSubtree<T>(node: AkdNode<T>, found: SpatialEntry<T>[]): void {
  if (node.entries !== null) {
    for (const entry of node.entries) {
      if (entry.active) {
        found.push(entry);
      }
    }
    return;
  }
  collectSubtree(node.left as AkdNode<T>, found);
  collectSubtree(node.right as AkdNode<T>, found);
}

/** O(d): exact equality of two stored boxes. */
function sameBox(
  min: readonly number[],
  max: readonly number[],
  bounds: Bounds,
): boolean {
  for (let axis = 0; axis < min.length; axis++) {
    if (
      (min[axis] as number) !== (bounds.min[axis] as number) ||
      (max[axis] as number) !== (bounds.max[axis] as number)
    ) {
      return false;
    }
  }
  return true;
}

/**
 * Approximate kd-tree. A median-split tree over `depth % d` with a tight bounding box at every
 * node and buckets of at most `leafSize` entries (default 8) at the leaves; nearest search prunes a subtree when its box distance exceeds the current worst distance
 * divided by `1 + epsilon`. Unlike the BBD-tree this variant has no cell-aspect-ratio guarantee,
 * so its worst case is linear, but it is simple, balanced, and very fast in practice.
 *
 * The exact mode (`epsilon = 0`) prunes only on the current worst distance, so it behaves as an
 * ordinary exact kd-tree. Mutations are recorded and the tree is rebuilt before the next query.
 */
export class ApproximateKdTree<T> extends ApproximateIndexBase<T> {
  private _root: AkdNode<T> | null = null;
  private _dirty = false;

  /** O(1); requires `dimensions` and `epsilon`, plus optional metric and leaf size. */
  constructor(options: ApproximateOptions) {
    super(options, "ApproximateKdTree");
  }

  /** O(n log n) expected: validates a serialized approximate kd-tree and rebuilds it. */
  static deserialize<T>(
    json: unknown,
    options?: Partial<ApproximateOptions>,
  ): ApproximateKdTree<T> {
    const payload = readApproximateEntries<T>(json, "ApproximateKdTree");
    if (
      options?.dimensions !== undefined &&
      options.dimensions !== payload.dimensions
    ) {
      throw new TypeError("dimensions do not match the serialized value");
    }
    const epsilon = options?.epsilon ?? payload.epsilon;
    if (options?.epsilon !== undefined && options.epsilon !== payload.epsilon) {
      throw new TypeError("epsilon does not match the serialized value");
    }
    validateEpsilon(epsilon);
    const storedLeafSize = readStructuralOption(payload.record, "leafSize");
    if (
      options?.leafSize !== undefined &&
      storedLeafSize !== undefined &&
      options.leafSize !== storedLeafSize
    ) {
      throw new TypeError("leafSize does not match the serialized value");
    }
    const tree = new ApproximateKdTree<T>({
      dimensions: payload.dimensions,
      epsilon,
      metric: options?.metric,
      leafSize: options?.leafSize ?? storedLeafSize,
    });
    tree.build(payload.entries);
    return tree;
  }

  protected override get serializationType(): string {
    return "ApproximateKdTree";
  }

  protected override serializationExtras(): Record<string, unknown> {
    return { leafSize: this.leafSize };
  }

  /** O(n log n) expected: replaces the contents with a balanced median-split tree. */
  build(points: Iterable<readonly [Point, T]>): void {
    this.load(points);
    this.rebuild();
  }

  protected override get dirty(): boolean {
    return this._dirty;
  }

  protected override onInsert(_entry: SpatialEntry<T>): void {
    this._dirty = true;
  }

  protected override onDelete(_entry: SpatialEntry<T>): void {
    if (this._size === 0) {
      this._root = null;
      this._dirty = false;
      return;
    }
    this._dirty = true;
  }

  protected override onClear(): void {
    this._root = null;
    this._dirty = false;
  }

  protected override searchApproximate(bounds: Bounds, epsilon: number): T[] {
    this.ensureBuilt();
    if (this._root === null) {
      return [];
    }
    const target = expandBounds(bounds, epsilon, this.dimensions);
    const found: SpatialEntry<T>[] = [];
    const walk = (node: AkdNode<T> | null): void => {
      if (node === null) {
        return;
      }
      const bbox: Bounds = { min: node.min, max: node.max };
      // Prune on the exact box, report on the widened one (Arya-Mount approximate range search):
      // only boxes that meet the exact query and cross the widened boundary are opened.
      if (!boundsIntersect(bbox, bounds)) {
        return;
      }
      if (boundsContains(target, bbox)) {
        collectSubtree(node, found);
        return;
      }
      if (node.entries !== null) {
        for (const entry of node.entries) {
          if (entry.active && pointInBounds(entry.point, target)) {
            found.push(entry);
          }
        }
        return;
      }
      walk(node.left);
      walk(node.right);
    };
    walk(this._root);
    found.sort((a, b) => a.seq - b.seq);
    return found.map((entry) => entry.value);
  }

  protected override nearestApproximate(
    point: Point,
    k: number,
    epsilon: number,
  ): ApproximateCandidates<T> {
    if (!this.euclidean) {
      return { candidates: this.scanNearest(point, k), errorBound: 1 };
    }
    this.ensureBuilt();
    if (this._root === null) {
      return { candidates: [], errorBound: 1 };
    }
    const collector = new NearestCollector<T>(k);
    let minPruned = Number.POSITIVE_INFINITY;

    const visit = (node: AkdNode<T> | null): void => {
      if (node === null) {
        return;
      }
      const lower = boxDistance(point, { min: node.min, max: node.max });
      if (shouldPrune(lower, collector.threshold, epsilon)) {
        if (lower < minPruned) {
          minPruned = lower;
        }
        return;
      }
      if (node.entries !== null) {
        for (const entry of node.entries) {
          if (entry.active) {
            collector.add(entry.value, this.distance(point, entry.point), entry.seq);
          }
        }
        return;
      }
      const leftLower =
        node.left === null
          ? Number.POSITIVE_INFINITY
          : boxDistance(point, { min: node.left.min, max: node.left.max });
      const rightLower =
        node.right === null
          ? Number.POSITIVE_INFINITY
          : boxDistance(point, { min: node.right.min, max: node.right.max });
      if (leftLower <= rightLower) {
        visit(node.left);
        visit(node.right);
      } else {
        visit(node.right);
        visit(node.left);
      }
    };

    visit(this._root);
    const candidates = collector.results();
    const best =
      candidates.length === 0
        ? Number.POSITIVE_INFINITY
        : (candidates[candidates.length - 1] as DistanceCandidate<T>).distance;
    return { candidates, errorBound: nearestErrorBound(best, minPruned, epsilon) };
  }

  protected override annulusExact(
    center: Point,
    inner: number,
    outer: number,
  ): T[] {
    if (!this.euclidean) {
      return this.filterAnnulus(center, inner, outer);
    }
    this.ensureBuilt();
    if (this._root === null) {
      return [];
    }
    const found: SpatialEntry<T>[] = [];
    const walk = (node: AkdNode<T> | null): void => {
      if (node === null) {
        return;
      }
      const bbox: Bounds = { min: node.min, max: node.max };
      const lower = boxDistance(center, bbox);
      if (lower > outer + pruneTolerance(lower, outer)) {
        return;
      }
      const upper = boundsFarthestDistance(center, bbox);
      if (upper < inner - pruneTolerance(upper, inner)) {
        return;
      }
      if (node.entries !== null) {
        for (const entry of node.entries) {
          if (!entry.active) {
            continue;
          }
          const distance = this.distance(center, entry.point);
          if (distance >= inner && distance <= outer) {
            found.push(entry);
          }
        }
        return;
      }
      walk(node.left);
      walk(node.right);
    };
    walk(this._root);
    found.sort((a, b) => a.seq - b.seq);
    return found.map((entry) => entry.value);
  }

  protected override validateStructure(): true | string {
    if (this._size === 0) {
      return this._root === null ? true : "kd-tree root is not empty";
    }
    if (this._root === null) {
      return "kd-tree root is missing";
    }
    const count = this.inspectNode(this._root, 0);
    if (typeof count === "string") {
      return count;
    }
    if (count !== this._size) {
      return `kd-tree stores ${count} entries but size is ${this._size}`;
    }
    return true;
  }

  private filterAnnulus(center: Point, inner: number, outer: number): T[] {
    const found: SpatialEntry<T>[] = [];
    for (const entry of this.entries) {
      if (!entry.active) {
        continue;
      }
      const distance = this.distance(center, entry.point);
      if (distance >= inner && distance <= outer) {
        found.push(entry);
      }
    }
    found.sort((a, b) => a.seq - b.seq);
    return found.map((entry) => entry.value);
  }

  private ensureBuilt(): void {
    if (this._dirty) {
      this.rebuild();
    }
  }

  private rebuild(): void {
    this.compact();
    const active = this.activeEntries();
    if (active.length === 0) {
      this._root = null;
      this._dirty = false;
      return;
    }
    this._root = buildAkdNode(active, 0, this.dimensions, this.leafSize);
    this._dirty = false;
  }

  /**
   * O(subtree · d): checks bucket sizes (a leaf holds 1..`leafSize` active entries in insertion
   * order; an internal node holds more than `leafSize` and has two children), the split plane on
   * `depth % d`, the subtree counts, and that every stored box is the tight box of its entries.
   */
  private inspectNode(
    node: AkdNode<T>,
    depth: number,
  ): number | string {
    const dimensions = this.dimensions;
    if (node.entries !== null) {
      const bucket = node.entries;
      if (node.left !== null || node.right !== null) {
        return "kd-tree leaf has children";
      }
      if (bucket.length === 0) {
        return "kd-tree leaf is empty";
      }
      if (bucket.length > this.leafSize) {
        return `kd-tree leaf holds ${bucket.length} entries but leafSize is ${this.leafSize}`;
      }
      const first = (bucket[0] as SpatialEntry<T>).point;
      const min = [...first];
      const max = [...first];
      let previous = -1;
      for (const entry of bucket) {
        if (!entry.active) {
          return "kd-tree contains an inactive entry";
        }
        if (entry.seq <= previous) {
          return "kd-tree leaf bucket is not in insertion order";
        }
        previous = entry.seq;
        for (let axis = 0; axis < dimensions; axis++) {
          min[axis] = Math.min(min[axis] as number, entry.point[axis] as number);
          max[axis] = Math.max(max[axis] as number, entry.point[axis] as number);
        }
      }
      if (node.count !== bucket.length) {
        return "kd-tree node count is wrong";
      }
      if (!sameBox(min, max, { min: node.min, max: node.max })) {
        return "kd-tree node box does not match its subtree";
      }
      return bucket.length;
    }

    const left = node.left;
    const right = node.right;
    if (left === null || right === null) {
      return "kd-tree internal node is missing a child";
    }
    if (node.axis !== depth % dimensions) {
      return "kd-tree node splits on the wrong axis";
    }
    const leftCount = this.inspectNode(left, depth + 1);
    if (typeof leftCount === "string") {
      return leftCount;
    }
    const rightCount = this.inspectNode(right, depth + 1);
    if (typeof rightCount === "string") {
      return rightCount;
    }
    if ((left.max[node.axis] as number) > node.split) {
      return "kd-tree left subtree crosses its split plane";
    }
    if ((right.min[node.axis] as number) < node.split) {
      return "kd-tree right subtree crosses its split plane";
    }
    const count = leftCount + rightCount;
    if (node.count !== count) {
      return "kd-tree node count is wrong";
    }
    if (count <= this.leafSize) {
      return `kd-tree splits ${count} entries, which fit in one leaf of ${this.leafSize}`;
    }
    const min = new Array<number>(dimensions);
    const max = new Array<number>(dimensions);
    for (let axis = 0; axis < dimensions; axis++) {
      min[axis] = Math.min(left.min[axis] as number, right.min[axis] as number);
      max[axis] = Math.max(left.max[axis] as number, right.max[axis] as number);
    }
    if (!sameBox(min, max, { min: node.min, max: node.max })) {
      return "kd-tree node box does not match its subtree";
    }
    return count;
  }
}
