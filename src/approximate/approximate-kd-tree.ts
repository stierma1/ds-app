import { readOptionalInteger } from "../core/index.ts";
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
  boundsFarthestDistance,
  boundsIntersect,
  compareEntriesOnAxis,
  expandBounds,
  nearestErrorBound,
  shouldPrune,
  validateEpsilon,
} from "./geometry.ts";
import { readApproximateEntries } from "./serialization.ts";
import type { ApproximateOptions } from "./types.ts";

/** One kd-tree node: an entry, two subtrees, and the tight bounding box of the subtree. */
class AkdNode<T> {
  readonly entry: SpatialEntry<T>;
  left: AkdNode<T> | null = null;
  right: AkdNode<T> | null = null;
  min: number[];
  max: number[];
  count = 1;

  constructor(entry: SpatialEntry<T>) {
    this.entry = entry;
    this.min = [...entry.point];
    this.max = [...entry.point];
  }
}

/** O(n log n) expected: median-split build that stores a tight box at every node. */
function buildAkdNode<T>(
  entries: SpatialEntry<T>[],
  depth: number,
  dimensions: number,
): AkdNode<T> | null {
  if (entries.length === 0) {
    return null;
  }
  const axis = depth % dimensions;
  const median = entries.length >> 1;
  quickselect(entries, median, (a, b) =>
    compareEntriesOnAxis(a, b, axis),
  );
  const node = new AkdNode<T>(entries[median] as SpatialEntry<T>);
  node.left = buildAkdNode(entries.slice(0, median), depth + 1, dimensions);
  node.right = buildAkdNode(
    entries.slice(median + 1),
    depth + 1,
    dimensions,
  );

  node.count = 1 + (node.left?.count ?? 0) + (node.right?.count ?? 0);
  for (let dimension = 0; dimension < dimensions; dimension++) {
    let min = node.entry.point[dimension] as number;
    let max = min;
    if (node.left !== null) {
      min = Math.min(min, node.left.min[dimension] as number);
      max = Math.max(max, node.left.max[dimension] as number);
    }
    if (node.right !== null) {
      min = Math.min(min, node.right.min[dimension] as number);
      max = Math.max(max, node.right.max[dimension] as number);
    }
    node.min[dimension] = min;
    node.max[dimension] = max;
  }
  return node;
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
 * node; nearest search prunes a subtree when its box distance exceeds the current worst distance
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
    const storedLeafSize = readOptionalInteger(payload.record, "leafSize");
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
      leafSize: options?.leafSize ?? storedLeafSize ?? 8,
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
      if (!boundsIntersect(bbox, target)) {
        return;
      }
      if (node.entry.active && pointInBounds(node.entry.point, target)) {
        found.push(node.entry);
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
      if (node.entry.active) {
        collector.add(
          node.entry.value,
          this.distance(point, node.entry.point),
          node.entry.seq,
        );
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
      if (node.entry.active) {
        const distance = this.distance(center, node.entry.point);
        if (distance >= inner && distance <= outer) {
          found.push(node.entry);
        }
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
    const active = this.activeEntries();
    if (active.length === 0) {
      this._root = null;
      this._dirty = false;
      return;
    }
    this._root = buildAkdNode(active, 0, this.dimensions);
    this._dirty = false;
  }

  private inspectNode(
    node: AkdNode<T>,
    depth: number,
  ): number | string {
    const axis = depth % this.dimensions;
    const entry = node.entry;
    if (!entry.active) {
      return "kd-tree contains an inactive entry";
    }
    let min = [...entry.point];
    let max = [...entry.point];
    let count = 1;

    if (node.left !== null) {
      const left = this.inspectNode(node.left, depth + 1);
      if (typeof left === "string") {
        return left;
      }
      if (
        (node.left.max[axis] as number) >
        (entry.point[axis] as number)
      ) {
        return "kd-tree left subtree crosses its split plane";
      }
      count += left;
      for (let dimension = 0; dimension < this.dimensions; dimension++) {
        min[dimension] = Math.min(
          min[dimension] as number,
          node.left.min[dimension] as number,
        );
        max[dimension] = Math.max(
          max[dimension] as number,
          node.left.max[dimension] as number,
        );
      }
    }

    if (node.right !== null) {
      const right = this.inspectNode(node.right, depth + 1);
      if (typeof right === "string") {
        return right;
      }
      if (
        (node.right.min[axis] as number) <
        (entry.point[axis] as number)
      ) {
        return "kd-tree right subtree crosses its split plane";
      }
      count += right;
      for (let dimension = 0; dimension < this.dimensions; dimension++) {
        min[dimension] = Math.min(
          min[dimension] as number,
          node.right.min[dimension] as number,
        );
        max[dimension] = Math.max(
          max[dimension] as number,
          node.right.max[dimension] as number,
        );
      }
    }

    if (node.count !== count) {
      return "kd-tree node count is wrong";
    }
    if (!sameBox(min, max, { min: node.min, max: node.max })) {
      return "kd-tree node box does not match its subtree";
    }
    return count;
  }
}
