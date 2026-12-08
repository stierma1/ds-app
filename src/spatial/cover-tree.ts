import type { Bounds, Point } from "../core/index.ts";

import { PointIndexBase } from "./base.ts";
import {
  boxDistance,
  NearestCollector,
  pointInBounds,
  pointsEqual,
  lowerBound,
  pruneTolerance,
  sortCandidates,
  validatePoint,
  withinRadius,
} from "./geometry.ts";
import type { DistanceCandidate } from "./geometry.ts";
import { readSpatialEntries } from "./serialization.ts";
import type { Metric, PointIndexOptions, SpatialEntry } from "./types.ts";

/** One cover-tree node: a center entry, a level, a cover radius, children, and duplicate bucket. */
class CoverNode<T> {
  entry: SpatialEntry<T>;
  level: number;
  radius = 0;
  children: CoverNode<T>[] = [];
  bucket: SpatialEntry<T>[] = [];

  constructor(entry: SpatialEntry<T>, level: number) {
    this.entry = entry;
    this.level = level;
  }
}

/** O(1): the cover distance at a level. Levels below the double exponent floor cover nothing. */
function coverDistance(level: number): number {
  if (level < -1074) {
    return 0;
  }
  return 2 ** level;
}

/**
 * O(h): grows the radius of every node on the insertion path to cover the new point. The path is
 * exactly the new point's ancestors, so each radius stays the exact maximum distance from its center
 * to any descendant (an ancestor-sum bound such as `d(node, child) + child.radius` would widen with
 * every level and weaken pruning as the tree grows).
 */
function growRadii<T>(
  path: readonly CoverNode<T>[],
  reaches: readonly number[],
): void {
  for (let index = 0; index < path.length; index++) {
    const node = path[index] as CoverNode<T>;
    const reach = reaches[index] as number;
    if (reach > node.radius) {
      node.radius = reach;
    }
  }
}

/**
 * O(h) expected: standard cover-tree insertion. Duplicate coordinates land in the node's bucket;
 * otherwise the insert descends into the nearest child whose cover distance contains the point, or
 * attaches a new child one level lower.
 */
function insertCover<T>(
  root: CoverNode<T> | null,
  entry: SpatialEntry<T>,
  distance: Metric,
): CoverNode<T> {
  if (root === null) {
    return new CoverNode(entry, 0);
  }
  if (pointsEqual(root.entry.point, entry.point)) {
    root.bucket.push(entry);
    return root;
  }

  const rootDistance = distance(root.entry.point, entry.point);
  if (root.children.length === 0 && rootDistance > 0) {
    // A childless root has no level constraint yet: start at the scale of the data, so a universe
    // of tiny (or huge) coordinates does not descend through ~1000 empty cover levels.
    root.level = Math.max(-1074, Math.min(1023, Math.ceil(Math.log2(rootDistance))));
  }
  while (rootDistance > coverDistance(root.level)) {
    root.level++;
  }

  const path: CoverNode<T>[] = [root];
  const reaches: number[] = [rootDistance];
  let node = root;
  while (true) {
    let chosen: CoverNode<T> | null = null;
    let chosenDistance = Number.POSITIVE_INFINITY;
    for (const child of node.children) {
      if (pointsEqual(child.entry.point, entry.point)) {
        child.bucket.push(entry);
        growRadii(path, reaches);
        return root;
      }
      const childDistance = distance(child.entry.point, entry.point);
      if (
        childDistance <= coverDistance(child.level) &&
        childDistance < chosenDistance
      ) {
        chosen = child;
        chosenDistance = childDistance;
      }
    }
    if (chosen !== null) {
      node = chosen;
      path.push(node);
      reaches.push(chosenDistance);
      continue;
    }
    const child = new CoverNode(entry, node.level - 1);
    node.children.push(child);
    break;
  }
  growRadii(path, reaches);
  return root;
}

/**
 * Cover tree over a metric space. Every node stores a center entry and an explicit conservative
 * cover radius, so descendants are guaranteed to lie inside the node's ball. Levels control where
 * new points attach: an insert descends through the nearest child whose `2^level` cover contains the
 * point, otherwise it becomes a child one level lower. Duplicate coordinates share a bucket.
 *
 * Nearest-neighbour and metric-radius queries prune with the triangle-inequality lower bound
 * `d(query, center) - radius`. Orthogonal box queries use the Euclidean ball-box bound or an exact
 * linear scan under a custom metric. Deletions are tombstoned and rebuilt away once they dominate.
 */
export class CoverTree<T> extends PointIndexBase<T> {
  private _root: CoverNode<T> | null = null;
  private _tombstones = 0;

  /** O(1); requires `dimensions` and accepts the shared point-index options. */
  constructor(options: PointIndexOptions) {
    super(options);
  }

  /**
   * O(n·h): validates a serialized cover tree and rebuilds it. The metric is a function and is not
   * serialized; pass it through `options` when it is not Euclidean.
   */
  static deserialize<T>(
    json: unknown,
    options?: PointIndexOptions,
  ): CoverTree<T> {
    const payload = readSpatialEntries<T>(json, "CoverTree");
    const dimensions = options?.dimensions ?? payload.dimensions;
    if (
      options?.dimensions !== undefined &&
      options.dimensions !== payload.dimensions
    ) {
      throw new TypeError("dimensions do not match the serialized value");
    }
    const tree = new CoverTree<T>({ ...(options ?? {}), dimensions });
    tree.build(payload.entries);
    return tree;
  }

  /** O(n·h): replaces the contents and rebuilds the cover tree. */
  build(points: Iterable<readonly [Point, T]>): void {
    this.load(points);
    this.rebuildTree();
  }

  protected override get serializationType(): string {
    return "CoverTree";
  }

  protected override onInsert(entry: SpatialEntry<T>): void {
    this._root = insertCover(
      this._root,
      entry,
      (a, b) => this.distance(a, b),
    );
  }

  protected override onDelete(_entry: SpatialEntry<T>): void {
    this._tombstones++;
    if (this._size === 0) {
      this.entries = [];
      this._nextSeq = 0;
      this._tombstones = 0;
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
  }

  protected override searchBounds(bounds: Bounds): T[] {
    if (!this.euclidean) {
      return this.scanBounds(bounds);
    }
    const found: SpatialEntry<T>[] = [];
    this.searchNode(this._root, bounds, found);
    found.sort((a, b) => a.seq - b.seq);
    return found.map((entry) => entry.value);
  }

  protected override nearestCandidates(
    point: Point,
    k: number,
  ): DistanceCandidate<T>[] {
    const collector = new NearestCollector<T>(k);
    if (this._root !== null) {
      this.nearestNode(
        this._root,
        point,
        this.distance(point, this._root.entry.point),
        collector,
      );
    }
    return collector.results();
  }

  protected override rangeCandidates(
    point: Point,
    radius: number,
  ): DistanceCandidate<T>[] {
    const candidates: DistanceCandidate<T>[] = [];
    if (this._root !== null) {
      this.rangeNode(
        this._root,
        point,
        this.distance(point, this._root.entry.point),
        radius,
        candidates,
      );
    }
    return sortCandidates(candidates);
  }

  protected override validateStructure(): true | string {
    if (this._size === 0) {
      return this._root === null ? true : "cover-tree root is not empty";
    }
    if (this._root === null) {
      return "cover-tree root is missing";
    }
    const inspection = this.inspectNode(this._root, []);
    if (typeof inspection === "string") {
      return inspection;
    }
    if (inspection.active !== this._size) {
      return `cover-tree has ${inspection.active} active entries but size is ${this._size}`;
    }
    return true;
  }

  private rebuildTree(): void {
    this._root = null;
    this._tombstones = 0;
    const distance: Metric = (a, b) => this.distance(a, b);
    for (const entry of this.activeEntries()) {
      this._root = insertCover(this._root, entry, distance);
    }
  }

  private searchNode(
    node: CoverNode<T> | null,
    bounds: Bounds,
    found: SpatialEntry<T>[],
  ): void {
    if (node === null) {
      return;
    }
    if (
      boxDistance(node.entry.point, bounds) >
      node.radius + pruneTolerance(node.radius)
    ) {
      return;
    }
    if (pointInBounds(node.entry.point, bounds)) {
      if (node.entry.active) {
        found.push(node.entry);
      }
      for (const entry of node.bucket) {
        if (entry.active) {
          found.push(entry);
        }
      }
    }
    for (const child of node.children) {
      this.searchNode(child, bounds, found);
    }
  }

  /**
   * Best-first branch and bound. `centerDistance` is the caller's distance from the query to this
   * node's center. A child is skipped only when its lower bound `d(query, center) - radius` exceeds
   * the current k-th distance by more than the operands' rounding slack, so exact ties survive. An
   * overflowed (Infinity) center distance gives no usable bound and never prunes.
   */
  private nearestNode(
    node: CoverNode<T>,
    point: Point,
    centerDistance: number,
    collector: NearestCollector<T>,
  ): void {
    if (node.entry.active) {
      collector.add(node.entry.value, centerDistance, node.entry.seq);
    }
    for (const entry of node.bucket) {
      if (entry.active) {
        collector.add(entry.value, centerDistance, entry.seq);
      }
    }
    if (node.children.length === 0) {
      return;
    }
    const children = node.children
      .map((child) => {
        const distance = this.distance(point, child.entry.point);
        return { child, distance, bound: lowerBound(distance, child.radius) };
      })
      .sort((a, b) => a.bound - b.bound);
    for (const item of children) {
      if (
        collector.full &&
        item.bound >
          collector.threshold +
            pruneTolerance(item.distance, item.child.radius, collector.threshold)
      ) {
        // Children are sorted by lower bound, so every later child is pruned as well.
        break;
      }
      this.nearestNode(item.child, point, item.distance, collector);
    }
  }

  private rangeNode(
    node: CoverNode<T>,
    point: Point,
    centerDistance: number,
    radius: number,
    found: DistanceCandidate<T>[],
  ): void {
    if (withinRadius(centerDistance, radius)) {
      if (node.entry.active) {
        found.push({
          value: node.entry.value,
          distance: centerDistance,
          seq: node.entry.seq,
        });
      }
      for (const entry of node.bucket) {
        if (entry.active) {
          found.push({
            value: entry.value,
            distance: centerDistance,
            seq: entry.seq,
          });
        }
      }
    }
    for (const child of node.children) {
      const childDistance = this.distance(point, child.entry.point);
      if (
        lowerBound(childDistance, child.radius) <=
        radius + pruneTolerance(childDistance, child.radius, radius)
      ) {
        this.rangeNode(child, point, childDistance, radius, found);
      }
    }
  }

  /**
   * O(n·h): checks levels, buckets, and that every descendant lies inside the ball of each
   * ancestor. Radii are exact maxima of the same distance calls, so the check needs no slack.
   */
  private inspectNode(
    node: CoverNode<T>,
    ancestors: CoverNode<T>[],
  ): { active: number } | string {
    if (!Number.isInteger(node.level)) {
      return "cover-tree level is not an integer";
    }
    if (Number.isNaN(node.radius) || node.radius < 0) {
      return "cover-tree radius is not a non-negative number";
    }
    try {
      validatePoint(node.entry.point, this.dimensions, "cover-tree center");
    } catch (error) {
      return error instanceof Error ? error.message : "invalid cover-tree center";
    }
    for (const ancestor of ancestors) {
      if (this.distance(ancestor.entry.point, node.entry.point) > ancestor.radius) {
        return "cover-tree radius does not cover a descendant";
      }
    }

    let active = node.entry.active ? 1 : 0;
    for (const entry of node.bucket) {
      if (!pointsEqual(entry.point, node.entry.point)) {
        return "cover-tree bucket entry is not coincident with its center";
      }
      if (entry.active) {
        active++;
      }
    }

    if (node.children.length === 0 && node.radius !== 0) {
      return "cover-tree leaf has a positive radius";
    }
    ancestors.push(node);
    try {
      for (const child of node.children) {
        if (child.level >= node.level) {
          return "cover-tree child level is not below its parent";
        }
        const inspection = this.inspectNode(child, ancestors);
        if (typeof inspection === "string") {
          return inspection;
        }
        active += inspection.active;
      }
    } finally {
      ancestors.pop();
    }
    return { active };
  }
}
