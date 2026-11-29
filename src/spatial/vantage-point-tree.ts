import type { Bounds, Point } from "../core/index.ts";

import { PointIndexBase } from "./base.ts";
import { NearestCollector, sortCandidates } from "./geometry.ts";
import type { DistanceCandidate } from "./geometry.ts";
import { readSpatialEntries } from "./serialization.ts";
import type { PointIndexOptions, SpatialEntry } from "./types.ts";

/** One vantage-point node: the pivot, its split radius, and the inside/outside subtrees. */
class VpNode<T> {
  readonly entry: SpatialEntry<T>;
  readonly radius: number;
  left: VpNode<T> | null = null;
  right: VpNode<T> | null = null;

  constructor(entry: SpatialEntry<T>, radius: number) {
    this.entry = entry;
    this.radius = radius;
  }
}

/** O(n log n) expected: recursively partitions by distance to the first entry. */
function buildVp<T>(
  entries: SpatialEntry<T>[],
  distance: (a: Point, b: Point) => number,
): VpNode<T> | null {
  if (entries.length === 0) {
    return null;
  }
  const vantage = entries[0] as SpatialEntry<T>;
  if (entries.length === 1) {
    return new VpNode(vantage, 0);
  }
  const items = entries.slice(1).map((entry) => ({
    entry,
    distance: distance(vantage.point, entry.point),
  }));
  items.sort(
    (a, b) => a.distance - b.distance || a.entry.seq - b.entry.seq,
  );
  const median = items.length >> 1;
  const radius = (items[median] as { distance: number }).distance;
  const inside: SpatialEntry<T>[] = [];
  const outside: SpatialEntry<T>[] = [];
  for (const item of items) {
    if (item.distance <= radius) {
      inside.push(item.entry);
    } else {
      outside.push(item.entry);
    }
  }
  const node = new VpNode(vantage, radius);
  node.left = buildVp(inside, distance);
  node.right = buildVp(outside, distance);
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
   * O(n log n) expected: validates a serialized vantage-point tree and rebuilds it. The metric is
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

  /** O(n log n) expected: replaces the contents and rebuilds the vantage-point tree. */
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
    return true;
  }

  private ensureBuilt(): void {
    if (!this._dirty) {
      return;
    }
    this.rebuildTree();
  }

  private rebuildTree(): void {
    this._root = buildVp(
      this.activeEntries(),
      (a, b) => this.distance(a, b),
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
    const threshold = collector.threshold;
    if (distance - threshold <= node.radius) {
      this.nearestNode(node.left, point, collector);
    }
    if (distance + threshold >= node.radius) {
      this.nearestNode(node.right, point, collector);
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
    if (distance <= radius) {
      found.push({
        value: node.entry.value,
        distance,
        seq: node.entry.seq,
      });
    }
    if (distance - radius <= node.radius) {
      this.rangeNode(node.left, point, radius, found);
    }
    if (distance + radius >= node.radius) {
      this.rangeNode(node.right, point, radius, found);
    }
  }

  private inspectNode(node: VpNode<T>): { count: number } | string {
    if (!Number.isFinite(node.radius) || node.radius < 0) {
      return "vantage-point radius is not a finite non-negative number";
    }
    if (!node.entry.active) {
      return "vantage-point tree contains an inactive entry";
    }
    let count = 1;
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
    const distance = this.distance(vantage, node.entry.point);
    if (inside ? distance > radius : distance <= radius) {
      return inside
        ? "vantage-point inside subtree crosses its radius"
        : "vantage-point outside subtree crosses its radius";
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
