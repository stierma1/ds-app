import type { Bounds, Point } from "../core/index.ts";

import { PointIndexBase } from "./base.ts";
import {
  boxDistance,
  NearestCollector,
  pointInBounds,
  pruneTolerance,
  quickselect,
  sortCandidates,
  validatePoint,
  withinRadius,
} from "./geometry.ts";
import type { DistanceCandidate } from "./geometry.ts";
import { readSpatialEntries } from "./serialization.ts";
import type { Metric, PointIndexOptions, SpatialEntry } from "./types.ts";

/**
 * One ball-tree node: a center, a covering radius, either children or a leaf bucket, and the
 * number of stored entries (live or tombstoned) in its subtree, used for balance.
 */
class BallNode<T> {
  center: SpatialEntry<T>;
  radius = 0;
  count = 0;
  children: BallNode<T>[] | null = null;
  entries: SpatialEntry<T>[] | null = null;

  constructor(center: SpatialEntry<T>) {
    this.center = center;
  }
}

/**
 * Scapegoat balance factor: a child holding more than this share of its parent is rebuilt, and a
 * build falls back to a median split past it. The loose 0.95 keeps the geometric nearest-pole
 * split on ordinary data (tighter factors force median splits that measurably weaken pruning)
 * while still bounding the height by log_{1/0.95} n ≈ 13.5·log2 n for degenerate inputs.
 */
const BALANCE_ALPHA = 0.95;

/** O(1): relative comparison tolerance for conservative radius checks in `validate()`. */
function tolerance(radius: number): number {
  return pruneTolerance(radius);
}

/** O(n): maximum distance from `center` to a set of entries. */
function maxDistance<T>(
  center: Point,
  entries: readonly SpatialEntry<T>[],
  distance: Metric,
): number {
  let radius = 0;
  for (const entry of entries) {
    const value = distance(center, entry.point);
    if (value > radius) {
      radius = value;
    }
  }
  return radius;
}

/** O(n): recomputes a node's conservative cover radius from its children. */
function refreshRadius<T>(node: BallNode<T>, distance: Metric): void {
  if (node.entries !== null) {
    node.radius = maxDistance(node.center.point, node.entries, distance);
    return;
  }
  let radius = 0;
  for (const child of node.children as BallNode<T>[]) {
    const bound = distance(node.center.point, child.center.point) + child.radius;
    if (bound > radius) {
      radius = bound;
    }
  }
  node.radius = radius;
}

/**
 * O(n log n) expected: metric split around the farthest pair from the first entry. Each entry is
 * keyed by `d(first, x) - d(farthest, x)` and joins the nearer pole; when that leaves one side with
 * more than `BALANCE_ALPHA` of the entries (duplicates, collinear runs, outliers) the entries are
 * divided at the median key instead. Every child therefore holds at most `BALANCE_ALPHA` of its
 * parent, the height is O(log n), and the split still needs only the metric.
 */
function buildBall<T>(
  entries: SpatialEntry<T>[],
  distance: Metric,
  leafSize: number,
): BallNode<T> | null {
  if (entries.length === 0) {
    return null;
  }
  const node = new BallNode(entries[0] as SpatialEntry<T>);
  node.count = entries.length;
  if (entries.length <= leafSize) {
    node.entries = entries;
    node.radius = maxDistance(node.center.point, entries, distance);
    return node;
  }

  let farthest = entries[0] as SpatialEntry<T>;
  let farthestDistance = 0;
  for (let index = 1; index < entries.length; index++) {
    const entry = entries[index] as SpatialEntry<T>;
    const value = distance(node.center.point, entry.point);
    if (value > farthestDistance) {
      farthestDistance = value;
      farthest = entry;
    }
  }

  const keyed = entries.map((entry) => ({
    entry,
    key:
      farthestDistance > 0
        ? distance(node.center.point, entry.point) -
          distance(farthest.point, entry.point)
        : 0,
  }));
  // Natural split: each entry joins the nearer of the two poles. It follows the data's geometry,
  // so it is used whenever it is balanced enough for the scapegoat rule.
  let left: SpatialEntry<T>[] = [];
  let right: SpatialEntry<T>[] = [];
  for (const item of keyed) {
    if (item.key <= 0) {
      left.push(item.entry);
    } else {
      right.push(item.entry);
    }
  }
  if (Math.max(left.length, right.length) > BALANCE_ALPHA * keyed.length) {
    // Lopsided (duplicates, collinear runs, outliers): divide at the median key instead.
    const middle = keyed.length >> 1;
    quickselect(keyed, middle, (a, b) => a.key - b.key || a.entry.seq - b.entry.seq);
    left = keyed.slice(0, middle).map((item) => item.entry);
    right = keyed.slice(middle).map((item) => item.entry);
  }

  node.children = [
    buildBall(left, distance, leafSize),
    buildBall(right, distance, leafSize),
  ].filter((child): child is BallNode<T> => child !== null);
  refreshRadius(node, distance);
  return node;
}

/** O(m): every entry (live or tombstoned) stored in a subtree. */
function collectBall<T>(root: BallNode<T>): SpatialEntry<T>[] {
  const out: SpatialEntry<T>[] = [];
  const stack: BallNode<T>[] = [root];
  while (stack.length > 0) {
    const node = stack.pop() as BallNode<T>;
    if (node.entries !== null) {
      for (const entry of node.entries) {
        out.push(entry);
      }
    } else {
      for (const child of node.children as BallNode<T>[]) {
        stack.push(child);
      }
    }
  }
  out.sort((a, b) => a.seq - b.seq);
  return out;
}

/** O(1): replaces a node's contents with a freshly built subtree, keeping the node object. */
function adopt<T>(node: BallNode<T>, rebuilt: BallNode<T>): void {
  node.center = rebuilt.center;
  node.radius = rebuilt.radius;
  node.count = rebuilt.count;
  node.children = rebuilt.children;
  node.entries = rebuilt.entries;
}

/**
 * O(h) plus amortized O(log n) rebuild work per insert: descends to the nearest leaf (ties go to
 * the child holding fewer entries), splits the leaf when its bucket overflows, then rebuilds the
 * highest ancestor whose larger child holds more than `BALANCE_ALPHA` of its entries. Balanced
 * median splits plus this scapegoat rule keep the height O(log n) for every insertion order,
 * including duplicate and collinear runs.
 */
function insertBall<T>(
  root: BallNode<T> | null,
  entry: SpatialEntry<T>,
  distance: Metric,
  leafSize: number,
): BallNode<T> {
  if (root === null) {
    const node = new BallNode(entry);
    node.entries = [entry];
    node.count = 1;
    return node;
  }

  const path: BallNode<T>[] = [];
  let node = root;
  while (node.entries === null) {
    path.push(node);
    node.count++;
    const children = node.children as BallNode<T>[];
    let best = children[0] as BallNode<T>;
    let bestDistance = distance(entry.point, best.center.point);
    for (let index = 1; index < children.length; index++) {
      const child = children[index] as BallNode<T>;
      const value = distance(entry.point, child.center.point);
      if (value < bestDistance || (value === bestDistance && child.count < best.count)) {
        best = child;
        bestDistance = value;
      }
    }
    node = best;
  }

  (node.entries as SpatialEntry<T>[]).push(entry);
  node.count++;
  if ((node.entries as SpatialEntry<T>[]).length > leafSize) {
    adopt(
      node,
      buildBall(node.entries as SpatialEntry<T>[], distance, leafSize) as BallNode<T>,
    );
  } else {
    refreshRadius(node, distance);
  }

  let rebuiltAt = path.length;
  for (let index = 0; index < path.length; index++) {
    const candidate = path[index] as BallNode<T>;
    let largest = 0;
    for (const child of candidate.children as BallNode<T>[]) {
      largest = Math.max(largest, child.count);
    }
    if (largest > BALANCE_ALPHA * candidate.count) {
      adopt(
        candidate,
        buildBall(collectBall(candidate), distance, leafSize) as BallNode<T>,
      );
      rebuiltAt = index;
      break;
    }
  }
  for (let index = rebuiltAt - 1; index >= 0; index--) {
    refreshRadius(path[index] as BallNode<T>, distance);
  }
  return root;
}

/**
 * Metric ball tree. Leaves hold up to `leafSize` entries inside one enclosing ball; internal
 * nodes store a center point and a conservative radius that covers every descendant. Splits use
 * the farthest pair from the first entry, which works in any metric space.
 *
 * Nearest-neighbour and metric-radius queries use the triangle-inequality lower bound
 * `d(query, center) - radius`. Orthogonal box queries use the Euclidean ball-box lower bound, or an
 * exact linear scan when a custom metric is configured. Deletions are tombstoned and the tree is
 * rebuilt once tombstones dominate, matching the dynamic kd-tree policy.
 */
export class BallTree<T> extends PointIndexBase<T> {
  private _root: BallNode<T> | null = null;
  private _tombstones = 0;

  /** O(1); requires `dimensions` and accepts the shared point-index options. */
  constructor(options: PointIndexOptions) {
    super(options);
  }

  /**
   * O(n log n) expected: validates a serialized ball tree and rebuilds it. The metric is a
   * function and is not serialized; pass it through `options` when it is not Euclidean.
   */
  static deserialize<T>(
    json: unknown,
    options?: PointIndexOptions,
  ): BallTree<T> {
    const payload = readSpatialEntries<T>(json, "BallTree");
    const dimensions = options?.dimensions ?? payload.dimensions;
    if (
      options?.dimensions !== undefined &&
      options.dimensions !== payload.dimensions
    ) {
      throw new TypeError("dimensions do not match the serialized value");
    }
    const tree = new BallTree<T>({ ...(options ?? {}), dimensions });
    tree.build(payload.entries);
    return tree;
  }

  /** O(n log n) expected: replaces the contents and rebuilds the ball tree. */
  build(points: Iterable<readonly [Point, T]>): void {
    this.load(points);
    this.rebuildTree();
  }

  protected override get serializationType(): string {
    return "BallTree";
  }

  protected override onInsert(entry: SpatialEntry<T>): void {
    this._root = insertBall(
      this._root,
      entry,
      (a, b) => this.distance(a, b),
      this.leafSize,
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
    this.nearestNode(this._root, point, collector);
    return collector.results();
  }

  protected override rangeCandidates(
    point: Point,
    radius: number,
  ): DistanceCandidate<T>[] {
    const candidates: DistanceCandidate<T>[] = [];
    this.rangeNode(this._root, point, radius, candidates);
    return sortCandidates(candidates);
  }

  protected override validateStructure(): true | string {
    if (this._size === 0) {
      return this._root === null ? true : "ball-tree root is not empty";
    }
    if (this._root === null) {
      return "ball-tree root is missing";
    }
    const inspection = this.inspectNode(this._root);
    if (typeof inspection === "string") {
      return inspection;
    }
    if (inspection.active !== this._size) {
      return `ball-tree has ${inspection.active} active entries but size is ${this._size}`;
    }
    return true;
  }

  private rebuildTree(): void {
    this._root = buildBall(
      this.activeEntries(),
      (a, b) => this.distance(a, b),
      this.leafSize,
    );
    this._tombstones = 0;
  }

  private searchNode(
    node: BallNode<T> | null,
    bounds: Bounds,
    found: SpatialEntry<T>[],
  ): void {
    if (node === null) {
      return;
    }
    if (
      boxDistance(node.center.point, bounds) >
      node.radius + pruneTolerance(node.radius)
    ) {
      return;
    }
    if (node.entries !== null) {
      for (const entry of node.entries) {
        if (entry.active && pointInBounds(entry.point, bounds)) {
          found.push(entry);
        }
      }
      return;
    }
    for (const child of node.children as BallNode<T>[]) {
      this.searchNode(child, bounds, found);
    }
  }

  private nearestNode(
    node: BallNode<T> | null,
    point: Point,
    collector: NearestCollector<T>,
  ): void {
    if (node === null) {
      return;
    }
    const centerDistance = this.distance(point, node.center.point);
    if (
      collector.full &&
      centerDistance - node.radius >
        collector.threshold +
          pruneTolerance(centerDistance, node.radius, collector.threshold)
    ) {
      return;
    }
    if (node.entries !== null) {
      for (const entry of node.entries) {
        if (entry.active) {
          collector.add(
            entry.value,
            this.distance(point, entry.point),
            entry.seq,
          );
        }
      }
      return;
    }
    const children = (node.children as BallNode<T>[])
      .map((child) => ({
        child,
        bound:
          this.distance(point, child.center.point) - child.radius,
      }))
      .sort((a, b) => a.bound - b.bound);
    for (const item of children) {
      if (
        collector.full &&
        item.bound >
          collector.threshold +
            pruneTolerance(item.bound, collector.threshold)
      ) {
        break;
      }
      this.nearestNode(item.child, point, collector);
    }
  }

  private rangeNode(
    node: BallNode<T> | null,
    point: Point,
    radius: number,
    found: DistanceCandidate<T>[],
  ): void {
    if (node === null) {
      return;
    }
    const centerDistance = this.distance(point, node.center.point);
    if (
      centerDistance - node.radius >
      radius + pruneTolerance(centerDistance, node.radius, radius)
    ) {
      return;
    }
    if (node.entries !== null) {
      for (const entry of node.entries) {
        if (!entry.active) {
          continue;
        }
        const distance = this.distance(point, entry.point);
        if (withinRadius(distance, radius)) {
          found.push({ value: entry.value, distance, seq: entry.seq });
        }
      }
      return;
    }
    for (const child of node.children as BallNode<T>[]) {
      const childDistance = this.distance(point, child.center.point);
      if (
        childDistance - child.radius <=
        radius + pruneTolerance(childDistance, child.radius, radius)
      ) {
        this.rangeNode(child, point, radius, found);
      }
    }
  }

  private inspectNode(node: BallNode<T>): { active: number; total: number } | string {
    if (!Number.isFinite(node.radius) || node.radius < 0) {
      return "ball-tree radius is not a finite non-negative number";
    }
    try {
      validatePoint(node.center.point, this.dimensions, "ball-tree center");
    } catch (error) {
      return error instanceof Error ? error.message : "invalid ball-tree center";
    }
    if (node.entries !== null) {
      if (node.children !== null && node.children.length > 0) {
        return "ball-tree leaf has children";
      }
      if (node.entries.length === 0) {
        return "ball-tree leaf is empty";
      }
      let active = 0;
      for (const entry of node.entries) {
        if (entry.active) {
          active++;
        }
        const distance = this.distance(node.center.point, entry.point);
        if (distance > node.radius + tolerance(node.radius)) {
          return "ball-tree leaf entry lies outside its ball";
        }
      }
      if (node.count !== node.entries.length) {
        return "ball-tree leaf count does not match its bucket";
      }
      return { active, total: node.entries.length };
    }
    if (node.children === null || node.children.length === 0) {
      return "ball-tree internal node has no children";
    }
    let active = 0;
    let total = 0;
    for (const child of node.children) {
      const inspection = this.inspectNode(child);
      if (typeof inspection === "string") {
        return inspection;
      }
      const bound =
        this.distance(node.center.point, child.center.point) + child.radius;
      if (bound > node.radius + tolerance(node.radius)) {
        return "ball-tree radius does not cover a child";
      }
      active += inspection.active;
      total += inspection.total;
    }
    if (node.count !== total) {
      return "ball-tree subtree count is stale";
    }
    return { active, total };
  }
}
