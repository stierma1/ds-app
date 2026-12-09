import type { Bounds, Point } from "../core/index.ts";

import { PointIndexBase } from "./base.ts";
import {
  boxDistance,
  NearestCollector,
  pointInBounds,
  lowerBound,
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

/** O(m): the entry farthest from `origin` (the first one on ties) and its distance. */
function farthestFrom<T>(
  origin: Point,
  entries: readonly SpatialEntry<T>[],
  distance: Metric,
): { entry: SpatialEntry<T>; distance: number; distances: number[] } {
  let best = entries[0] as SpatialEntry<T>;
  let bestDistance = Number.NEGATIVE_INFINITY;
  const distances = new Array<number>(entries.length);
  for (let index = 0; index < entries.length; index++) {
    const entry = entries[index] as SpatialEntry<T>;
    const value = distance(origin, entry.point);
    distances[index] = value;
    if (value > bestDistance) {
      bestDistance = value;
      best = entry;
    }
  }
  return { entry: best, distance: bestDistance, distances };
}

/**
 * O(m log m) expected for m entries: metric split between two far-apart poles. Pole `a` is the
 * entry farthest from the first entry and pole `b` the entry farthest from `a`; each entry is keyed
 * by `d(a, x) - d(b, x)` and joins the nearer pole. When that leaves one side with more than
 * `BALANCE_ALPHA` of the entries (duplicates, collinear runs, outliers) the entries are divided at
 * the median key instead. Every child therefore holds at most `BALANCE_ALPHA` of its parent and the
 * height is O(log n).
 *
 * The center is the entry minimizing `max(d(a, x), d(b, x))`, which lies near the middle of the
 * poles' diameter, and the radius is the exact maximum distance from it to every entry of the
 * subtree. A pole or arbitrary first entry as center would make each ball up to twice as wide and
 * let sibling balls overlap, which is what makes branch-and-bound pruning degrade. Everything needs
 * only the metric.
 */
function buildBall<T>(
  entries: SpatialEntry<T>[],
  distance: Metric,
  leafSize: number,
): BallNode<T> | null {
  if (entries.length === 0) {
    return null;
  }
  if (entries.length <= leafSize) {
    const leaf = new BallNode(entries[0] as SpatialEntry<T>);
    leaf.count = entries.length;
    leaf.entries = entries;
    leaf.radius = maxDistance(leaf.center.point, entries, distance);
    return leaf;
  }

  const poleA = farthestFrom((entries[0] as SpatialEntry<T>).point, entries, distance).entry;
  const fromA = farthestFrom(poleA.point, entries, distance);
  const fromB = farthestFrom(fromA.entry.point, entries, distance);

  let center = entries[0] as SpatialEntry<T>;
  let centerReach = Number.POSITIVE_INFINITY;
  const keyed = entries.map((entry, index) => {
    const a = fromA.distances[index] as number;
    const b = fromB.distances[index] as number;
    const reach = a > b ? a : b;
    if (reach < centerReach) {
      centerReach = reach;
      center = entry;
    }
    return { entry, key: fromA.distance > 0 ? a - b : 0 };
  });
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
    // Lopsided (duplicates, collinear runs, outliers): divide at the median key instead. NaN keys
    // (from overflowed distances) order by insertion sequence alone.
    const middle = keyed.length >> 1;
    quickselect(keyed, middle, (a, b) => a.key - b.key || a.entry.seq - b.entry.seq);
    left = keyed.slice(0, middle).map((item) => item.entry);
    right = keyed.slice(middle).map((item) => item.entry);
  }

  const node = new BallNode(center);
  node.count = entries.length;
  node.children = [
    buildBall(left, distance, leafSize),
    buildBall(right, distance, leafSize),
  ].filter((child): child is BallNode<T> => child !== null);
  node.radius = maxDistance(center.point, entries, distance);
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
 * the child holding fewer entries), growing each radius on the path to cover the new point, splits
 * the leaf when its bucket overflows, then rebuilds the highest ancestor whose larger child holds
 * more than `BALANCE_ALPHA` of its entries. Balanced median splits plus this scapegoat rule keep the
 * height O(log n) for every insertion order, including duplicate and collinear runs. A rebuild only
 * rearranges a subtree's own entries, so the radii already grown above it stay exact covers.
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
  let centerDistance = distance(node.center.point, entry.point);
  while (true) {
    node.count++;
    if (centerDistance > node.radius) {
      node.radius = centerDistance;
    }
    if (node.entries !== null) {
      break;
    }
    path.push(node);
    const children = node.children as BallNode<T>[];
    let best = children[0] as BallNode<T>;
    let bestDistance = distance(best.center.point, entry.point);
    for (let index = 1; index < children.length; index++) {
      const child = children[index] as BallNode<T>;
      const value = distance(child.center.point, entry.point);
      if (value < bestDistance || (value === bestDistance && child.count < best.count)) {
        best = child;
        bestDistance = value;
      }
    }
    node = best;
    centerDistance = bestDistance;
  }

  node.entries.push(entry);
  if (node.entries.length > leafSize) {
    adopt(node, buildBall(node.entries, distance, leafSize) as BallNode<T>);
  }

  for (const candidate of path) {
    let largest = 0;
    for (const child of candidate.children as BallNode<T>[]) {
      largest = Math.max(largest, child.count);
    }
    if (largest > BALANCE_ALPHA * candidate.count) {
      adopt(
        candidate,
        buildBall(collectBall(candidate), distance, leafSize) as BallNode<T>,
      );
      break;
    }
  }
  return root;
}

/**
 * Metric ball tree. Leaves hold up to `leafSize` entries inside one enclosing ball; internal
 * nodes store a central entry and the exact maximum distance from it to every descendant. Splits
 * use two far-apart poles found by farthest-point passes, which works in any metric space; the
 * whole tree is rebuilt each time its size doubles so early centers keep describing the data.
 *
 * Nearest-neighbour and metric-radius queries use the triangle-inequality lower bound
 * `d(query, center) - radius`. Orthogonal box queries use the Euclidean ball-box lower bound, or an
 * exact linear scan when a custom metric is configured. Deletions are tombstoned and the tree is
 * rebuilt once tombstones dominate, matching the dynamic kd-tree policy.
 */
export class BallTree<T> extends PointIndexBase<T> {
  private _root: BallNode<T> | null = null;
  private _tombstones = 0;
  /** Live size at the last full rebuild; a full rebuild runs again once the size doubles. */
  private _builtSize = 0;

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
    if (this._size >= 64 && this._size >= 2 * this._builtSize) {
      // Doubling rebuild, O(log n) amortized per insert: centers chosen early stop describing the
      // data once it has grown, and their radii only widen, so pruning would degrade with n.
      this.rebuildTree();
      return;
    }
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
      this._builtSize = 0;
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
    this._builtSize = 0;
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
        this.distance(point, this._root.center.point),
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
        this.distance(point, this._root.center.point),
        radius,
        candidates,
      );
    }
    return sortCandidates(candidates);
  }

  protected override validateStructure(): true | string {
    if (this._size === 0) {
      return this._root === null ? true : "ball-tree root is not empty";
    }
    if (this._root === null) {
      return "ball-tree root is missing";
    }
    const inspection = this.inspectNode(this._root, []);
    if (typeof inspection === "string") {
      return inspection;
    }
    if (inspection.active !== this._size) {
      return `ball-tree has ${inspection.active} active entries but size is ${this._size}`;
    }
    const stored: SpatialEntry<T>[] = [];
    const stack: BallNode<T>[] = [this._root];
    while (stack.length > 0) {
      const node = stack.pop() as BallNode<T>;
      if (node.entries !== null) {
        stored.push(...node.entries);
      }
      for (const child of node.children ?? []) {
        stack.push(child);
      }
    }
    return this.checkStoredEntries(stored, "ball-tree");
  }

  private rebuildTree(): void {
    const entries = this.activeEntries();
    this._builtSize = entries.length;
    this._root = buildBall(
      entries,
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

  /**
   * Best-first branch and bound. `centerDistance` is the caller's distance from the query to this
   * node's center, so every center distance is computed once. A node is skipped only when its
   * triangle-inequality lower bound `d(query, center) - radius` exceeds the current k-th distance
   * by more than the rounding slack of the operands, so exact ties are never pruned. The bound is
   * written so that an overflowed (Infinity) distance yields NaN or Infinity, never a false prune.
   */
  private nearestNode(
    node: BallNode<T>,
    point: Point,
    centerDistance: number,
    collector: NearestCollector<T>,
  ): void {
    if (node.entries !== null) {
      for (const entry of node.entries) {
        if (entry.active) {
          collector.add(
            entry.value,
            entry === node.center ? centerDistance : this.distance(point, entry.point),
            entry.seq,
          );
        }
      }
      return;
    }
    const children = (node.children as BallNode<T>[])
      .map((child) => {
        const distance = this.distance(point, child.center.point);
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
    node: BallNode<T>,
    point: Point,
    centerDistance: number,
    radius: number,
    found: DistanceCandidate<T>[],
  ): void {
    if (
      lowerBound(centerDistance, node.radius) >
      radius + pruneTolerance(centerDistance, node.radius, radius)
    ) {
      return;
    }
    if (node.entries !== null) {
      for (const entry of node.entries) {
        if (!entry.active) {
          continue;
        }
        const distance =
          entry === node.center ? centerDistance : this.distance(point, entry.point);
        if (withinRadius(distance, radius)) {
          found.push({ value: entry.value, distance, seq: entry.seq });
        }
      }
      return;
    }
    for (const child of node.children as BallNode<T>[]) {
      this.rangeNode(child, point, this.distance(point, child.center.point), radius, found);
    }
  }

  /**
   * O(n·h): checks counts, leaf shape, and that every stored entry lies inside the ball of every
   * ancestor (radii are exact maxima of the same distance calls, so the check needs no slack).
   */
  private inspectNode(
    node: BallNode<T>,
    ancestors: BallNode<T>[],
  ): { active: number; total: number } | string {
    if (Number.isNaN(node.radius) || node.radius < 0) {
      return "ball-tree radius is not a non-negative number";
    }
    try {
      validatePoint(node.center.point, this.dimensions, "ball-tree center");
    } catch (error) {
      return error instanceof Error ? error.message : "invalid ball-tree center";
    }
    ancestors.push(node);
    try {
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
          for (const ancestor of ancestors) {
            if (this.distance(ancestor.center.point, entry.point) > ancestor.radius) {
              return ancestor === node
                ? "ball-tree leaf entry lies outside its ball"
                : "ball-tree radius does not cover a descendant entry";
            }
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
        const inspection = this.inspectNode(child, ancestors);
        if (typeof inspection === "string") {
          return inspection;
        }
        active += inspection.active;
        total += inspection.total;
      }
      if (node.count !== total) {
        return "ball-tree subtree count is stale";
      }
      return { active, total };
    } finally {
      ancestors.pop();
    }
  }
}
