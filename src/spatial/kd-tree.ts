import type { Bounds, Point } from "../core/index.ts";

import { PointIndexBase } from "./base.ts";
import {
  pointInBounds,
  quickselect,
  NearestCollector,
} from "./geometry.ts";
import type { DistanceCandidate } from "./geometry.ts";
import { readSpatialEntries } from "./serialization.ts";
import type { PointIndexOptions, SpatialEntry } from "./types.ts";

/** One kd-tree node: a point/value entry plus the two split subtrees. */
class KdNode<T> {
  entry: SpatialEntry<T>;
  left: KdNode<T> | null = null;
  right: KdNode<T> | null = null;

  constructor(entry: SpatialEntry<T>) {
    this.entry = entry;
  }
}

/** O(1): compare two entries on one coordinate, falling back to insertion order for ties. */
function compareAxis<T>(
  a: SpatialEntry<T>,
  b: SpatialEntry<T>,
  axis: number,
): number {
  return (
    (a.point[axis] as number) - (b.point[axis] as number) || a.seq - b.seq
  );
}

/** O(n log n) expected: median-split kd-tree construction. */
function buildKd<T>(
  entries: SpatialEntry<T>[],
  depth: number,
  dimensions: number,
): KdNode<T> | null {
  if (entries.length === 0) {
    return null;
  }
  const axis = depth % dimensions;
  const median = entries.length >> 1;
  quickselect(entries, median, (a, b) => compareAxis(a, b, axis));
  const node = new KdNode(entries[median] as SpatialEntry<T>);
  node.left = buildKd(entries.slice(0, median), depth + 1, dimensions);
  node.right = buildKd(
    entries.slice(median + 1),
    depth + 1,
    dimensions,
  );
  return node;
}

/** O(h): BST insertion under the coordinate of `depth % dimensions`. */
function insertKd<T>(
  root: KdNode<T> | null,
  entry: SpatialEntry<T>,
  depth: number,
  dimensions: number,
): KdNode<T> {
  if (root === null) {
    return new KdNode(entry);
  }
  const axis = depth % dimensions;
  if (compareAxis(entry, root.entry, axis) < 0) {
    root.left = insertKd(root.left, entry, depth + 1, dimensions);
  } else {
    root.right = insertKd(root.right, entry, depth + 1, dimensions);
  }
  return root;
}

/**
 * Dynamic kd-tree over points in `d` dimensions. Every node splits on one coordinate at
 * `depth % d`; the tree is built by median selection, and incremental insertions trigger a
 * balanced rebuild as the tree doubles. Deleted rows are tombstoned and the tree is rebuilt once
 * tombstones dominate, so queries never observe stale results.
 *
 * Orthogonal range queries follow the split planes and report every point inside the closed box.
 * Nearest-neighbour and radius queries use squared Euclidean lower bounds when the default metric
 * is active; with a custom metric they fall back to an exact linear scan so pruning can never
 * discard a valid result.
 */
export class KdTree<T> extends PointIndexBase<T> {
  private _root: KdNode<T> | null = null;
  private _tombstones = 0;
  private _nextRebuild = 64;

  /** O(1); requires `dimensions` and accepts an optional metric and leaf size. */
  constructor(options: PointIndexOptions) {
    super(options);
  }

  /**
   * O(n log n) expected: validates a serialized kd-tree, then rebuilds it balanced. The metric is
   * a function and is not serialized; pass it through `options` when it is not Euclidean.
   */
  static deserialize<T>(
    json: unknown,
    options?: PointIndexOptions,
  ): KdTree<T> {
    const payload = readSpatialEntries<T>(json, "KdTree");
    const dimensions = options?.dimensions ?? payload.dimensions;
    if (
      options?.dimensions !== undefined &&
      options.dimensions !== payload.dimensions
    ) {
      throw new TypeError("dimensions do not match the serialized value");
    }
    const tree = new KdTree<T>({ ...(options ?? {}), dimensions });
    tree.build(payload.entries);
    return tree;
  }

  /** O(n log n) expected: replaces the contents with a balanced tree over `points`. */
  build(points: Iterable<readonly [Point, T]>): void {
    this.load(points);
    this.rebuildTree();
  }

  protected override get serializationType(): string {
    return "KdTree";
  }

  /** O(h) plus periodic O(n log n) rebuilds. */
  protected override onInsert(entry: SpatialEntry<T>): void {
    this._root = insertKd(this._root, entry, 0, this.dimensions);
    if (this._size >= this._nextRebuild) {
      this.rebuildTree();
    }
  }

  /** O(1), with a rebuild once tombstones dominate. */
  protected override onDelete(_entry: SpatialEntry<T>): void {
    this._tombstones++;
    if (this._size === 0) {
      this.entries = [];
      this._nextSeq = 0;
      this._tombstones = 0;
      this._nextRebuild = 64;
      this._root = null;
      return;
    }
    if (this._tombstones >= 64 && this._tombstones * 2 >= this._size) {
      this.rebuildTree();
    }
  }

  protected override onClear(): void {
    this._root = null;
    this._tombstones = 0;
    this._nextRebuild = 64;
  }

  protected override searchBounds(bounds: Bounds): T[] {
    const found: SpatialEntry<T>[] = [];
    this.searchNode(this._root, bounds, 0, found);
    found.sort((a, b) => a.seq - b.seq);
    return found.map((entry) => entry.value);
  }

  protected override nearestCandidates(
    point: Point,
    k: number,
  ): DistanceCandidate<T>[] {
    if (!this.euclidean) {
      return this.linearNearest(point, k);
    }
    const collector = new NearestCollector<T>(k);
    this.nearestNode(this._root, point, 0, collector);
    return collector.results();
  }

  protected override rangeCandidates(
    point: Point,
    radius: number,
  ): DistanceCandidate<T>[] {
    if (!this.euclidean) {
      return this.linearRange(point, radius);
    }
    const candidates: DistanceCandidate<T>[] = [];
    this.rangeNode(this._root, point, radius, 0, candidates);
    return this.sortedCandidates(candidates);
  }

  protected override validateStructure(): true | string {
    if (this._size === 0) {
      return this._root === null ? true : "kd-tree root is not empty";
    }
    if (this._root === null) {
      return "kd-tree root is missing";
    }
    const inspection = this.inspectNode(this._root, 0);
    if (typeof inspection === "string") {
      return inspection;
    }
    if (inspection.active !== this._size) {
      return `kd-tree has ${inspection.active} active nodes but size is ${this._size}`;
    }
    return true;
  }

  /** O(n log n) amortized over the insertion sequence: rebuilds from live entries. */
  private rebuildTree(): void {
    this._root = buildKd(
      this.activeEntries(),
      0,
      this.dimensions,
    );
    this._tombstones = 0;
    this._nextRebuild = Math.max(64, Math.ceil((this._size || 1) * 1.5));
  }

  private searchNode(
    node: KdNode<T> | null,
    bounds: Bounds,
    depth: number,
    found: SpatialEntry<T>[],
  ): void {
    if (node === null) {
      return;
    }
    const entry = node.entry;
    if (entry.active && pointInBounds(entry.point, bounds)) {
      found.push(entry);
    }
    const axis = depth % this.dimensions;
    const coordinate = entry.point[axis] as number;
    if ((bounds.min[axis] as number) <= coordinate) {
      this.searchNode(node.left, bounds, depth + 1, found);
    }
    if ((bounds.max[axis] as number) >= coordinate) {
      this.searchNode(node.right, bounds, depth + 1, found);
    }
  }

  private nearestNode(
    node: KdNode<T> | null,
    point: Point,
    depth: number,
    collector: NearestCollector<T>,
  ): void {
    if (node === null) {
      return;
    }
    const entry = node.entry;
    if (entry.active) {
      collector.add(
        entry.value,
        this.distance(point, entry.point),
        entry.seq,
      );
    }
    const axis = depth % this.dimensions;
    const difference = (point[axis] as number) - (entry.point[axis] as number);
    const near = difference < 0 ? node.left : node.right;
    const far = difference < 0 ? node.right : node.left;
    this.nearestNode(near, point, depth + 1, collector);
    const threshold = collector.threshold;
    if (
      !Number.isFinite(threshold) ||
      difference * difference <= threshold * threshold
    ) {
      this.nearestNode(far, point, depth + 1, collector);
    }
  }

  private rangeNode(
    node: KdNode<T> | null,
    point: Point,
    radius: number,
    depth: number,
    found: DistanceCandidate<T>[],
  ): void {
    if (node === null) {
      return;
    }
    const entry = node.entry;
    if (entry.active) {
      const distance = this.distance(point, entry.point);
      if (distance <= radius) {
        found.push({ value: entry.value, distance, seq: entry.seq });
      }
    }
    const axis = depth % this.dimensions;
    const difference = (point[axis] as number) - (entry.point[axis] as number);
    if (difference <= radius) {
      this.rangeNode(node.left, point, radius, depth + 1, found);
    }
    if (difference >= -radius) {
      this.rangeNode(node.right, point, radius, depth + 1, found);
    }
  }

  private linearNearest(point: Point, k: number): DistanceCandidate<T>[] {
    const candidates: DistanceCandidate<T>[] = [];
    for (const entry of this.entries) {
      if (entry.active) {
        candidates.push({
          value: entry.value,
          distance: this.distance(point, entry.point),
          seq: entry.seq,
        });
      }
    }
    return this.sortedCandidates(candidates).slice(0, k);
  }

  private linearRange(
    point: Point,
    radius: number,
  ): DistanceCandidate<T>[] {
    const candidates: DistanceCandidate<T>[] = [];
    for (const entry of this.entries) {
      if (!entry.active) {
        continue;
      }
      const distance = this.distance(point, entry.point);
      if (distance <= radius) {
        candidates.push({ value: entry.value, distance, seq: entry.seq });
      }
    }
    return this.sortedCandidates(candidates);
  }

  private inspectNode(
    node: KdNode<T>,
    depth: number,
  ): { min: number[]; max: number[]; active: number } | string {
    const axis = depth % this.dimensions;
    const min = [...node.entry.point];
    const max = [...node.entry.point];
    let active = node.entry.active ? 1 : 0;

    if (node.left !== null) {
      const left = this.inspectNode(node.left, depth + 1);
      if (typeof left === "string") {
        return left;
      }
      if ((left.max[axis] as number) > (node.entry.point[axis] as number)) {
        return "kd-tree left subtree crosses its split plane";
      }
      for (let index = 0; index < this.dimensions; index++) {
        min[index] = Math.min(
          min[index] as number,
          left.min[index] as number,
        );
        max[index] = Math.max(
          max[index] as number,
          left.max[index] as number,
        );
      }
      active += left.active;
    }

    if (node.right !== null) {
      const right = this.inspectNode(node.right, depth + 1);
      if (typeof right === "string") {
        return right;
      }
      if ((right.min[axis] as number) < (node.entry.point[axis] as number)) {
        return "kd-tree right subtree crosses its split plane";
      }
      for (let index = 0; index < this.dimensions; index++) {
        min[index] = Math.min(
          min[index] as number,
          right.min[index] as number,
        );
        max[index] = Math.max(
          max[index] as number,
          right.max[index] as number,
        );
      }
      active += right.active;
    }

    return { min, max, active };
  }
}
