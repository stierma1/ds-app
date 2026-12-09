import type { Bounds, Point } from "../core/index.ts";

import { PointIndexBase } from "./base.ts";
import {
  NearestCollector,
  lowerBound,
  pruneTolerance,
  shellLowerBound,
  sortCandidates,
  withinRadius,
} from "./geometry.ts";
import type { DistanceCandidate } from "./geometry.ts";
import { ballDepthLimit, splitByDistance } from "./ball-split.ts";
import { readSpatialEntries } from "./serialization.ts";
import type { PointIndexOptions, SpatialEntry } from "./types.ts";

/** One vantage-point node: the pivot, its split radius, and the inside/outside subtrees. */
class VpNode<T> {
  readonly entry: SpatialEntry<T>;
  radius: number;
  /** Entries whose distance from the vantage equals `radius` but cannot be separated. */
  readonly bucket: SpatialEntry<T>[] = [];
  left: VpNode<T> | null = null;
  right: VpNode<T> | null = null;

  constructor(entry: SpatialEntry<T>, radius: number) {
    this.entry = entry;
    this.radius = radius;
  }
}

/**
 * O(n log n) worst case: recursively partitions by distance to the first entry. Each node
 * introselects the lower-median distance (O(m) worst case for m entries), and depth is capped by
 * `ballDepthLimit`, so adversarial inputs also build in O(n log n) and recurse only O(log n) deep.
 */
function buildVp<T>(
  entries: readonly SpatialEntry<T>[],
  distance: (a: Point, b: Point) => number,
  depth: number,
  limit: number,
): VpNode<T> | null {
  if (entries.length === 0) {
    return null;
  }
  const vantage = entries[0] as SpatialEntry<T>;
  const split = splitByDistance(
    vantage.point,
    entries.slice(1),
    distance,
    depth,
    limit,
  );
  const node = new VpNode(vantage, split.radius);
  for (const entry of split.bucket) {
    node.bucket.push(entry);
  }
  node.left = buildVp(split.inside, distance, depth + 1, limit);
  node.right = buildVp(split.outside, distance, depth + 1, limit);
  return node;
}

/**
 * Vantage-point tree. A node stores a pivot and the median distance to the remaining points; the
 * inside subtree holds points no farther than that radius and the outside subtree holds the rest.
 * Triangle-inequality bounds prune both nearest-neighbour and metric-radius queries for any true
 * metric. Orthogonal box queries are exact linear scans because a vantage-point tree is not an
 * orthogonal index.
 *
 * Mutations mark the tree stale and the next distance query rebuilds it; this keeps the exact
 * metric invariants simple while all public operations remain deterministic.
 */
export class VantagePointTree<T> extends PointIndexBase<T> {
  private _root: VpNode<T> | null = null;
  private _dirty = true;

  /** O(1); requires `dimensions` and accepts the shared point-index options. */
  constructor(options: PointIndexOptions) {
    super(options);
  }

  /**
   * O(n log n) worst case: validates a serialized vantage-point tree and rebuilds it. The metric is
   * a function and is not serialized.
   */
  static deserialize<T>(
    json: unknown,
    options?: PointIndexOptions,
  ): VantagePointTree<T> {
    const payload = readSpatialEntries<T>(json, "VantagePointTree");
    const dimensions = options?.dimensions ?? payload.dimensions;
    if (
      options?.dimensions !== undefined &&
      options.dimensions !== payload.dimensions
    ) {
      throw new TypeError("dimensions do not match the serialized value");
    }
    const tree = new VantagePointTree<T>({ ...(options ?? {}), dimensions });
    tree.build(payload.entries);
    return tree;
  }

  /** O(n log n) worst case: replaces the contents and rebuilds the vantage-point tree. */
  build(points: Iterable<readonly [Point, T]>): void {
    this.load(points);
    this.rebuildTree();
  }

  protected override get serializationType(): string {
    return "VantagePointTree";
  }

  protected override onInsert(_entry: SpatialEntry<T>): void {
    this._dirty = true;
  }

  protected override onDelete(_entry: SpatialEntry<T>): void {
    this._dirty = true;
  }

  protected override onClear(): void {
    this._root = null;
    this._dirty = true;
  }

  protected override searchBounds(bounds: Bounds): T[] {
    const found: SpatialEntry<T>[] = [];
    for (const entry of this.entries) {
      if (!entry.active) {
        continue;
      }
      let inside = true;
      for (let index = 0; index < this.dimensions; index++) {
        if (
          (entry.point[index] as number) < (bounds.min[index] as number) ||
          (entry.point[index] as number) > (bounds.max[index] as number)
        ) {
          inside = false;
          break;
        }
      }
      if (inside) {
        found.push(entry);
      }
    }
    found.sort((a, b) => a.seq - b.seq);
    return found.map((entry) => entry.value);
  }

  protected override nearestCandidates(
    point: Point,
    k: number,
  ): DistanceCandidate<T>[] {
    this.ensureBuilt();
    const collector = new NearestCollector<T>(k);
    this.nearestNode(this._root, point, collector);
    return collector.results();
  }

  protected override rangeCandidates(
    point: Point,
    radius: number,
  ): DistanceCandidate<T>[] {
    this.ensureBuilt();
    const candidates: DistanceCandidate<T>[] = [];
    this.rangeNode(this._root, point, radius, candidates);
    return sortCandidates(candidates);
  }

  protected override validateStructure(): true | string {
    if (this._dirty) {
      return true;
    }
    if (this._size === 0) {
      return this._root === null ? true : "vantage-point tree is not empty";
    }
    if (this._root === null) {
      return "vantage-point tree root is missing";
    }
    const inspection = this.inspectNode(this._root);
    if (typeof inspection === "string") {
      return inspection;
    }
    if (inspection.count !== this._size) {
      return `vantage-point tree has ${inspection.count} nodes but size is ${this._size}`;
    }
    const stored: SpatialEntry<T>[] = [];
    const stack: VpNode<T>[] = [this._root];
    while (stack.length > 0) {
      const node = stack.pop() as VpNode<T>;
      stored.push(node.entry, ...node.bucket);
      if (node.left !== null) {
        stack.push(node.left);
      }
      if (node.right !== null) {
        stack.push(node.right);
      }
    }
    return this.checkStoredEntries(stored, "vantage-point tree");
  }

  private ensureBuilt(): void {
    if (!this._dirty) {
      return;
    }
    this.rebuildTree();
  }

  private rebuildTree(): void {
    const entries = this.activeEntries();
    this._root = buildVp(
      entries,
      (a, b) => this.distance(a, b),
      0,
      ballDepthLimit(entries.length),
    );
    this._dirty = false;
  }

  private nearestNode(
    node: VpNode<T> | null,
    point: Point,
    collector: NearestCollector<T>,
  ): void {
    if (node === null) {
      return;
    }
    const distance = this.distance(point, node.entry.point);
    collector.add(node.entry.value, distance, node.entry.seq);
    for (const entry of node.bucket) {
      if (entry.active) {
        collector.add(
          entry.value,
          this.distance(point, entry.point),
          entry.seq,
        );
      }
    }
    // Visit the side that contains the query first: it usually tightens the threshold enough to
    // prune the other side. A side is skipped only when its triangle-inequality lower bound exceeds
    // the k-th distance by more than the rounding slack; overflowed distances never prune.
    if (distance <= node.radius) {
      this.nearestNode(node.left, point, collector);
      const threshold = collector.threshold;
      const slack = pruneTolerance(distance, node.radius, threshold);
      if (!(shellLowerBound(distance, node.radius) > threshold + slack)) {
        this.nearestNode(node.right, point, collector);
      }
    } else {
      this.nearestNode(node.right, point, collector);
      const threshold = collector.threshold;
      const slack = pruneTolerance(distance, node.radius, threshold);
      if (!(lowerBound(distance, node.radius) > threshold + slack)) {
        this.nearestNode(node.left, point, collector);
      }
    }
  }

  private rangeNode(
    node: VpNode<T> | null,
    point: Point,
    radius: number,
    found: DistanceCandidate<T>[],
  ): void {
    if (node === null) {
      return;
    }
    const distance = this.distance(point, node.entry.point);
    if (withinRadius(distance, radius)) {
      found.push({
        value: node.entry.value,
        distance,
        seq: node.entry.seq,
      });
    }
    for (const entry of node.bucket) {
      if (!entry.active) {
        continue;
      }
      const bucketDistance = this.distance(point, entry.point);
      if (withinRadius(bucketDistance, radius)) {
        found.push({
          value: entry.value,
          distance: bucketDistance,
          seq: entry.seq,
        });
      }
    }
    const slack = pruneTolerance(distance, node.radius, radius);
    if (lowerBound(distance, node.radius) <= radius + slack) {
      this.rangeNode(node.left, point, radius, found);
    }
    if (shellLowerBound(distance, node.radius) <= radius + slack) {
      this.rangeNode(node.right, point, radius, found);
    }
  }

  private inspectNode(node: VpNode<T>): { count: number } | string {
    if (Number.isNaN(node.radius) || node.radius < 0) {
      return "vantage-point radius is not a non-negative number";
    }
    if (!node.entry.active) {
      return "vantage-point tree contains an inactive entry";
    }
    let count = 1;
    for (const entry of node.bucket) {
      if (!entry.active) {
        return "vantage-point bucket contains an inactive entry";
      }
      const distance = this.distance(node.entry.point, entry.point);
      if (distance > node.radius + pruneTolerance(distance, node.radius)) {
        return "vantage-point bucket entry lies outside its vantage radius";
      }
      count++;
    }
    if (node.bucket.length > 0 && (node.left !== null || node.right !== null)) {
      return "vantage-point node has both a bucket and children";
    }
    if (node.left !== null) {
      const violation = this.checkSide(
        node.left,
        node.entry.point,
        node.radius,
        true,
      );
      if (violation !== true) {
        return violation;
      }
      const inside = this.inspectNode(node.left);
      if (typeof inside === "string") {
        return inside;
      }
      count += inside.count;
    }
    if (node.right !== null) {
      const violation = this.checkSide(
        node.right,
        node.entry.point,
        node.radius,
        false,
      );
      if (violation !== true) {
        return violation;
      }
      const outside = this.inspectNode(node.right);
      if (typeof outside === "string") {
        return outside;
      }
      count += outside.count;
    }
    return { count };
  }

  private checkSide(
    node: VpNode<T>,
    vantage: Point,
    radius: number,
    inside: boolean,
  ): true | string {
    for (const entry of [node.entry, ...node.bucket]) {
      const distance = this.distance(vantage, entry.point);
      if (inside ? distance > radius : distance <= radius) {
        return inside
          ? "vantage-point inside subtree crosses its radius"
          : "vantage-point outside subtree crosses its radius";
      }
    }
    if (node.left !== null) {
      const violation = this.checkSide(
        node.left,
        vantage,
        radius,
        inside,
      );
      if (violation !== true) {
        return violation;
      }
    }
    if (node.right !== null) {
      const violation = this.checkSide(
        node.right,
        vantage,
        radius,
        inside,
      );
      if (violation !== true) {
        return violation;
      }
    }
    return true;
  }
}
