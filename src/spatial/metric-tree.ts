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

/**
 * One node of the balanced metric tree: a pivot, a split radius, and at most two children. Child
 * key `0` holds points at distance `<= radius` from the pivot; key `1` holds points farther than
 * `radius`. A leaf may instead keep a `bucket` of entries, all within `radius` of the pivot: either
 * every one is equidistant (duplicates or a cocircular set, which no distance split separates) or
 * the depth limit was reached on adversarial input.
 *
 * `children` is internal (the class is not exported); its keys are split sides, not raw pivot
 * distances as in a Burkhard-Keller tree.
 */
class MetricNode<T> {
  readonly entry: SpatialEntry<T>;
  radius = 0;
  readonly bucket: SpatialEntry<T>[] = [];
  readonly children = new Map<number, MetricNode<T>>();

  constructor(entry: SpatialEntry<T>) {
    this.entry = entry;
  }
}

/**
 * O(n log n) expected: builds a balanced metric tree. Each level quickselects the pivot's
 * lower-median distance (O(m) expected for m entries), so continuous data yields a balanced tree
 * instead of a root with `n` children. Depth is capped by `ballDepthLimit`, so even adversarial
 * inputs build in O(n log n) and recurse only O(log n) deep.
 */
function buildMetric<T>(
  entries: readonly SpatialEntry<T>[],
  distance: (a: Point, b: Point) => number,
  depth: number,
  limit: number,
): MetricNode<T> | null {
  if (entries.length === 0) {
    return null;
  }
  const node = new MetricNode(entries[0] as SpatialEntry<T>);
  const split = splitByDistance(
    node.entry.point,
    entries.slice(1),
    distance,
    depth,
    limit,
  );
  node.radius = split.radius;
  for (const entry of split.bucket) {
    node.bucket.push(entry);
  }
  const insideNode = buildMetric(split.inside, distance, depth + 1, limit);
  if (insideNode !== null) {
    node.children.set(0, insideNode);
  }
  const outsideNode = buildMetric(split.outside, distance, depth + 1, limit);
  if (outsideNode !== null) {
    node.children.set(1, outsideNode);
  }
  return node;
}

/**
 * Balanced metric tree. Each node stores a pivot and a median split radius; the inside child holds
 * points at distance at most that radius and the outside child holds the rest. Triangle-inequality
 * bounds prune exact radius queries and k-nearest-neighbour searches for any true metric, including
 * discrete distances such as Levenshtein distance over point encodings. It is not a
 * Burkhard-Keller tree (children are not keyed by exact distance), so no `BKTree` alias is exported.
 *
 * Mutations mark the tree stale and the next distance query rebuilds it. Orthogonal box queries
 * are exact linear scans; nearest and radius results are sorted by distance and insertion order.
 */
export class MetricTree<T> extends PointIndexBase<T> {
  private _root: MetricNode<T> | null = null;
  private _dirty = true;

  /** O(1); requires `dimensions` and accepts the shared point-index options. */
  constructor(options: PointIndexOptions) {
    super(options);
  }

  /**
   * O(n log n) expected: validates a serialized metric tree and rebuilds it. The metric is a
   * function and is not serialized.
   */
  static deserialize<T>(
    json: unknown,
    options?: PointIndexOptions,
  ): MetricTree<T> {
    const payload = readSpatialEntries<T>(json, "MetricTree");
    const dimensions = options?.dimensions ?? payload.dimensions;
    if (
      options?.dimensions !== undefined &&
      options.dimensions !== payload.dimensions
    ) {
      throw new TypeError("dimensions do not match the serialized value");
    }
    const tree = new MetricTree<T>({ ...(options ?? {}), dimensions });
    tree.build(payload.entries);
    return tree;
  }

  /** O(n log n) expected: replaces the contents and rebuilds the metric tree. */
  build(points: Iterable<readonly [Point, T]>): void {
    this.load(points);
    this.rebuildTree();
  }

  protected override get serializationType(): string {
    return "MetricTree";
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
    if (this._root === null) {
      return [];
    }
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
      return this._root === null ? true : "metric tree is not empty";
    }
    if (this._root === null) {
      return "metric tree root is missing";
    }
    const inspection = this.inspectNode(this._root);
    if (typeof inspection === "string") {
      return inspection;
    }
    if (inspection.count !== this._size) {
      return `metric tree has ${inspection.count} nodes but size is ${this._size}`;
    }
    const stored: SpatialEntry<T>[] = [];
    const stack: MetricNode<T>[] = [this._root];
    while (stack.length > 0) {
      const node = stack.pop() as MetricNode<T>;
      stored.push(node.entry, ...node.bucket);
      for (const child of node.children.values()) {
        stack.push(child);
      }
    }
    return this.checkStoredEntries(stored, "metric tree");
  }

  private ensureBuilt(): void {
    if (!this._dirty) {
      return;
    }
    this.rebuildTree();
  }

  private rebuildTree(): void {
    const entries = this.activeEntries();
    this._root = buildMetric(
      entries,
      (a, b) => this.distance(a, b),
      0,
      ballDepthLimit(entries.length),
    );
    this._dirty = false;
  }

  private nearestNode(
    node: MetricNode<T> | null,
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
    const insideChild = node.children.get(0);
    const outsideChild = node.children.get(1);
    // Visit the side that contains the query first. A side is skipped only when its
    // triangle-inequality lower bound exceeds the k-th distance by more than the rounding slack;
    // overflowed distances never prune.
    if (distance <= node.radius) {
      this.nearestNode(insideChild ?? null, point, collector);
      const threshold = collector.threshold;
      const slack = pruneTolerance(distance, node.radius, threshold);
      if (!(shellLowerBound(distance, node.radius) > threshold + slack)) {
        this.nearestNode(outsideChild ?? null, point, collector);
      }
    } else {
      this.nearestNode(outsideChild ?? null, point, collector);
      const threshold = collector.threshold;
      const slack = pruneTolerance(distance, node.radius, threshold);
      if (!(lowerBound(distance, node.radius) > threshold + slack)) {
        this.nearestNode(insideChild ?? null, point, collector);
      }
    }
  }

  private rangeNode(
    node: MetricNode<T> | null,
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
    const insideChild = node.children.get(0);
    if (
      insideChild !== undefined &&
      lowerBound(distance, node.radius) <= radius + slack
    ) {
      this.rangeNode(insideChild, point, radius, found);
    }
    const outsideChild = node.children.get(1);
    if (
      outsideChild !== undefined &&
      shellLowerBound(distance, node.radius) <= radius + slack
    ) {
      this.rangeNode(outsideChild, point, radius, found);
    }
  }

  private inspectNode(
    node: MetricNode<T>,
  ): { count: number } | string {
    if (!node.entry.active) {
      return "metric tree contains an inactive entry";
    }
    if (Number.isNaN(node.radius) || node.radius < 0) {
      return "metric tree radius is not a non-negative number";
    }
    let count = 1;
    for (const entry of node.bucket) {
      if (!entry.active) {
        return "metric tree bucket contains an inactive entry";
      }
      const distance = this.distance(node.entry.point, entry.point);
      if (distance > node.radius + pruneTolerance(distance, node.radius)) {
        return "metric tree bucket entry lies outside its pivot radius";
      }
      count++;
    }
    if (node.bucket.length > 0 && node.children.size > 0) {
      return "metric tree node has both a bucket and children";
    }
    for (const [key, child] of node.children) {
      if (key !== 0 && key !== 1) {
        return "metric tree child key is not a split side";
      }
      const violation = this.checkSide(
        child,
        node.entry.point,
        node.radius,
        key === 0,
      );
      if (violation !== true) {
        return violation;
      }
      const subtree = this.inspectNode(child);
      if (typeof subtree === "string") {
        return subtree;
      }
      count += subtree.count;
    }
    return { count };
  }

  private checkSide(
    node: MetricNode<T>,
    pivot: Point,
    radius: number,
    inside: boolean,
  ): true | string {
    const distance = this.distance(pivot, node.entry.point);
    if (inside) {
      if (distance > radius + pruneTolerance(distance, radius)) {
        return "metric tree inside subtree crosses its split radius";
      }
    } else if (distance <= radius) {
      return "metric tree outside subtree crosses its split radius";
    }
    for (const entry of node.bucket) {
      const bucketDistance = this.distance(pivot, entry.point);
      if (inside) {
        if (bucketDistance > radius + pruneTolerance(bucketDistance, radius)) {
          return "metric tree inside bucket crosses its split radius";
        }
      } else if (bucketDistance <= radius) {
        return "metric tree outside bucket crosses its split radius";
      }
    }
    for (const child of node.children.values()) {
      const violation = this.checkSide(child, pivot, radius, inside);
      if (violation !== true) {
        return violation;
      }
    }
    return true;
  }
}
