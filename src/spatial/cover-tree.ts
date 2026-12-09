import type { Bounds, Point } from "../core/index.ts";

import { PointIndexBase } from "./base.ts";
import {
  boxDistance,
  NearestCollector,
  pointInBounds,
  lowerBound,
  pruneTolerance,
  sortCandidates,
  validatePoint,
  withinRadius,
} from "./geometry.ts";
import type { DistanceCandidate } from "./geometry.ts";
import { readSpatialEntries } from "./serialization.ts";
import type { PointIndexOptions, SpatialEntry } from "./types.ts";

/**
 * Lowest node level. `2 ** MIN_LEVEL` rounds to 0, so a node at this level covers nothing but its
 * own (distance-0) bucket; every positive double distance needs a parent level of at least -1074.
 */
const MIN_LEVEL = -1075;

/** Highest node level. `2 ** MAX_LEVEL` is Infinity, so it covers even an overflowed distance. */
const MAX_LEVEL = 1024;

/**
 * One cover-tree node in the compressed (explicit-level) representation of Beygelzimer, Kakade,
 * and Langford: a center entry that is present on every level from `level` down, its children
 * (each on a strictly lower level), a back pointer to its parent, the exact maximum distance from
 * its center to any descendant center, and a bucket of entries at distance 0 from the center.
 */
class CoverNode<T> {
  entry: SpatialEntry<T>;
  level: number;
  radius = 0;
  parent: CoverNode<T> | null = null;
  /** Exact distance from the parent's center (0 for the root); prunes children before measuring. */
  parentDistance = 0;
  children: CoverNode<T>[] = [];
  bucket: SpatialEntry<T>[] = [];
  /** Insert-search scratch: the insert stamp at which `stampDistance` was measured. */
  stamp = -1;
  stampDistance = 0;

  constructor(entry: SpatialEntry<T>, level: number) {
    this.entry = entry;
    this.level = level;
  }
}

/** `2^level` for every level in [MIN_LEVEL - 1, MAX_LEVEL + 1], indexed by `level - MIN_LEVEL + 1`. */
const SCALES = (() => {
  const table = new Float64Array(MAX_LEVEL - MIN_LEVEL + 3);
  for (let level = MIN_LEVEL - 1; level <= MAX_LEVEL + 1; level++) {
    table[level - MIN_LEVEL + 1] = 2 ** level;
  }
  return table;
})();

/**
 * O(1): `2^level`, exact for every level in [MIN_LEVEL - 1, MAX_LEVEL + 1] (0 below the subnormal
 * range, Infinity above the double range). A table lookup, because `2 ** level` with a variable
 * exponent is a slow library call on the insert and query hot paths.
 */
function scale(level: number): number {
  return SCALES[level - MIN_LEVEL + 1] as number;
}

/**
 * O(1): the smallest integer level `L` with `distance <= 2^L`, for a positive distance (Infinity
 * maps to MAX_LEVEL). `Math.log2` only seeds the answer; exact power-of-two comparisons settle it,
 * so distances that are exact powers of two land on the closed side of the cover.
 */
function levelAbove(distance: number): number {
  if (distance === Number.POSITIVE_INFINITY) {
    return MAX_LEVEL;
  }
  let level = Math.max(MIN_LEVEL + 1, Math.min(MAX_LEVEL, Math.ceil(Math.log2(distance))));
  while (level < MAX_LEVEL && scale(level) < distance) {
    level++;
  }
  while (level > MIN_LEVEL + 1 && scale(level - 1) >= distance) {
    level--;
  }
  return level;
}

/**
 * O(1): the triangle-inequality lower bound `|a - b|` on `d(q, c)` from `a = d(q, p)` and
 * `b = d(p, c)`. An overflowed (Infinity) operand gives no usable bound, so the result is
 * -Infinity and nothing is pruned; NaN never arises.
 */
function separatedBy(a: number, b: number): number {
  if (a === Number.POSITIVE_INFINITY || b === Number.POSITIVE_INFINITY) {
    return Number.NEGATIVE_INFINITY;
  }
  return Math.abs(a - b);
}

/** One child measured during the insert search. */
interface Measured<T> {
  child: CoverNode<T>;
  distance: number;
}

/**
 * Cover tree over a metric space (Beygelzimer, Kakade, and Langford), stored in the compressed
 * explicit-level form: each distinct center is one node with an integer level `L` and is present
 * on every level from `L` down, so the level-`i` cover set `C_i` is every node with level `>= i`.
 * With base 2 the tree maintains, after every insert and delete:
 *
 * - **nesting:** `C_i ⊆ C_{i-1}`; explicitly, every child's level is strictly below its parent's;
 * - **covering:** a child on level `i` lies within `2^(i+1)` of its parent (which is in `C_{i+1}`);
 * - **separation:** any two nodes of `C_i` are more than `2^i` apart, i.e. two distinct nodes are
 *   farther apart than `2^min(level, level')`.
 *
 * Each node caches its exact distance to its parent, so a query that knows `d(q, parent)` can
 * skip a child whose ball `|d(q, parent) - d(parent, child)| - radius` cannot reach, without
 * evaluating the metric for it (wide nodes are common: a parent may have children on many levels).
 *
 * Entries at distance 0 from a center (exact duplicates) live in that node's bucket. Every node
 * also stores `radius`, the exact maximum distance from its center to any descendant center
 * (always below `2^(L+1)`), which prunes nearest, radius, and box queries more tightly than the
 * cover bound.
 *
 * Insertion places a point `p` under its nearest node `q` among those whose cover ball contains it
 * (`d(p, q) <= 2^level(q)`), on the level just below `ceil(log2 d(p, q))`; that choice satisfies
 * covering and separation against every existing node, and a point outside the root's cover
 * raises the root's level. Deletions tombstone the entry: its node keeps serving as a routing
 * center, so every invariant stays intact, and the tree is rebuilt by reinsertion once tombstones
 * dominate. Orthogonal box queries use the Euclidean ball-box bound or an exact linear scan under a
 * custom metric.
 */
export class CoverTree<T> extends PointIndexBase<T> {
  private _root: CoverNode<T> | null = null;
  private _tombstones = 0;
  private _stamp = 0;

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

  /** O(n·h): replaces the contents and rebuilds the cover tree by insertion. */
  build(points: Iterable<readonly [Point, T]>): void {
    this.load(points);
    this.rebuildTree();
  }

  protected override get serializationType(): string {
    return "CoverTree";
  }

  /** O(h) expected (O(c^O(1)·h) for expansion constant c): see `insertEntry`. */
  protected override onInsert(entry: SpatialEntry<T>): void {
    this.insertEntry(entry);
  }

  /**
   * O(1) tombstone. The node stays as a routing center, so nesting, covering, and separation are
   * untouched; once tombstones reach 64 and half the live count the tree is rebuilt by reinserting
   * the live entries, which re-establishes the invariants over live centers only.
   */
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
    const root = this._root;
    if (root !== null) {
      const rootDistance = this.distance(point, root.entry.point);
      this.offer(root, rootDistance, collector);
      this.nearestNode(root, point, rootDistance, collector);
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

  /**
   * Checks levels, parent links, nesting, covering, exact-radius containment, buckets, and stored
   * entries in O(n·h), then separation with a radius-pruned search per node (the radii are
   * verified first, so that pruning is sound).
   */
  protected override validateStructure(): true | string {
    if (this._size === 0) {
      return this._root === null ? true : "cover-tree root is not empty";
    }
    if (this._root === null) {
      return "cover-tree root is missing";
    }
    if (this._root.parent !== null) {
      return "cover-tree root has a parent";
    }
    const nodes: CoverNode<T>[] = [];
    const inspection = this.inspectNode(this._root, [], nodes);
    if (typeof inspection === "string") {
      return inspection;
    }
    if (inspection.active !== this._size) {
      return `cover-tree has ${inspection.active} active entries but size is ${this._size}`;
    }
    const stored: SpatialEntry<T>[] = [];
    for (const node of nodes) {
      stored.push(node.entry, ...node.bucket);
    }
    const entries = this.checkStoredEntries(stored, "cover-tree");
    if (entries !== true) {
      return entries;
    }
    for (const node of nodes) {
      const separation = this.checkSeparation(node);
      if (separation !== true) {
        return separation;
      }
    }
    return true;
  }

  private rebuildTree(): void {
    this._root = null;
    this._tombstones = 0;
    for (const entry of this.activeEntries()) {
      this.insertEntry(entry);
    }
  }

  /**
   * O(h) expected: inserts one entry. A coincident center takes it into its bucket. Otherwise the
   * root's level is raised until its cover `2^level` contains the point, then a radius-pruned
   * depth-first search finds the nearest node `q` with `d(p, q) <= 2^level(q)`; a subtree is
   * skipped when no descendant can be both inside its own cover (at most `2^(level - 1)` below a
   * level-`level` node) and nearer than the best so far. The point becomes a child of `q` on level
   * `ceil(log2 d(p, q)) - 1`, and the exact radii of `q` and its ancestors (all measured during
   * the search) grow to include it.
   *
   * Why this keeps every invariant: `p`'s level `j` satisfies `2^j < d(p, q) <= 2^(j+1)`, so
   * covering holds and `level(q) >= j + 1` keeps nesting. Any node `r` whose cover contains `p`
   * has `level(r) > j` and `d(p, r) >= d(p, q) > 2^j`; any other node has
   * `d(p, r) > 2^level(r) >= 2^min(j, level(r))`. Existing pairs are unchanged.
   */
  private insertEntry(entry: SpatialEntry<T>): void {
    const point = entry.point;
    const root = this._root;
    if (root === null) {
      this._root = new CoverNode(entry, MIN_LEVEL);
      return;
    }
    const stamp = ++this._stamp;
    const rootDistance = this.distance(root.entry.point, point);
    if (rootDistance === 0) {
      root.bucket.push(entry);
      return;
    }
    if (rootDistance > scale(root.level)) {
      // The root is on every level, so raising it cannot break nesting, covering, or separation.
      root.level = levelAbove(rootDistance);
    }
    root.stamp = stamp;
    root.stampDistance = rootDistance;

    const best = { node: root, distance: rootDistance };
    const duplicate = this.findParent(root, rootDistance, point, stamp, best);
    if (duplicate !== null) {
      duplicate.bucket.push(entry);
      return;
    }
    const parent = best.node;
    const node = new CoverNode(entry, levelAbove(best.distance) - 1);
    node.parent = parent;
    node.parentDistance = best.distance;
    parent.children.push(node);
    for (let ancestor: CoverNode<T> | null = parent; ancestor !== null; ancestor = ancestor.parent) {
      // The search reached `parent` through every ancestor, so each distance is already measured.
      const reach =
        ancestor.stamp === stamp
          ? ancestor.stampDistance
          : this.distance(ancestor.entry.point, point);
      if (reach > ancestor.radius) {
        ancestor.radius = reach;
      }
    }
  }

  /**
   * Depth-first search below `node` for the nearest center whose cover contains `point`, updating
   * `best`. Returns a node at distance 0 (the duplicate's home) as soon as one is seen.
   */
  private findParent(
    node: CoverNode<T>,
    nodeDistance: number,
    point: Point,
    stamp: number,
    best: { node: CoverNode<T>; distance: number },
  ): CoverNode<T> | null {
    const children = node.children;
    if (children.length === 0) {
      return null;
    }
    const measured: Measured<T>[] = [];
    for (const child of children) {
      // Without measuring: `d(p, child) >= |d(p, node) - d(node, child)|`. A child can matter
      // only as a duplicate, a nearer cover, or a subtree holding one (each needing a distance
      // within its cover plus its radius), so a child beyond that slack is skipped.
      const reach = Math.min(best.distance, scale(child.level)) + child.radius;
      if (
        separatedBy(nodeDistance, child.parentDistance) >
        reach + pruneTolerance(nodeDistance, child.parentDistance, reach)
      ) {
        continue;
      }
      const distance = this.distance(child.entry.point, point);
      if (distance === 0) {
        return child;
      }
      child.stamp = stamp;
      child.stampDistance = distance;
      if (distance <= scale(child.level) && distance < best.distance) {
        best.node = child;
        best.distance = distance;
      }
      if (child.children.length > 0) {
        measured.push({ child, distance });
      }
    }
    if (measured.length > 1) {
      measured.sort((a, b) => a.distance - b.distance);
    }
    for (const { child, distance } of measured) {
      const limit = Math.min(best.distance, scale(child.level - 1));
      if (
        lowerBound(distance, child.radius) >
        limit + pruneTolerance(distance, child.radius, limit)
      ) {
        continue;
      }
      const duplicate = this.findParent(child, distance, point, stamp, best);
      if (duplicate !== null) {
        return duplicate;
      }
    }
    return null;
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
    if (node.entry.active && pointInBounds(node.entry.point, bounds)) {
      found.push(node.entry);
    }
    for (const entry of node.bucket) {
      if (entry.active && pointInBounds(entry.point, bounds)) {
        found.push(entry);
      }
    }
    for (const child of node.children) {
      this.searchNode(child, bounds, found);
    }
  }

  /** O(b log k): offers a node's live center entry and bucket, all at `distance`, to `collector`. */
  private offer(node: CoverNode<T>, distance: number, collector: NearestCollector<T>): void {
    if (node.entry.active) {
      collector.add(node.entry.value, distance, node.entry.seq);
    }
    for (const entry of node.bucket) {
      if (entry.active) {
        collector.add(entry.value, distance, entry.seq);
      }
    }
  }

  /**
   * Depth-first branch and bound below `node`, whose own entries the caller has already offered.
   * `centerDistance` is the query's distance to this node's center. A child whose cached parent
   * distance already shows its ball out of reach (`|d(q, node) - d(node, child)| - radius`) is
   * skipped unmeasured; every measured child's entries are offered at once, which tightens the
   * k-th distance before any subtree is entered; the survivors are then visited in order of their
   * lower bound `d(query, child) - radius`. A child is skipped only when its bound exceeds the
   * current k-th distance by more than the operands' rounding slack, so exact ties survive. An
   * overflowed (Infinity) distance gives no usable bound and never prunes.
   */
  private nearestNode(
    node: CoverNode<T>,
    point: Point,
    centerDistance: number,
    collector: NearestCollector<T>,
  ): void {
    if (node.children.length === 0) {
      return;
    }
    const children: Array<{ child: CoverNode<T>; distance: number; bound: number }> = [];
    for (const child of node.children) {
      if (collector.full) {
        const threshold = collector.threshold;
        const cheap = separatedBy(centerDistance, child.parentDistance) - child.radius;
        if (
          cheap >
          threshold + pruneTolerance(Math.max(centerDistance, child.parentDistance), child.radius, threshold)
        ) {
          continue;
        }
      }
      const distance = this.distance(point, child.entry.point);
      this.offer(child, distance, collector);
      if (child.children.length > 0) {
        children.push({ child, distance, bound: lowerBound(distance, child.radius) });
      }
    }
    children.sort((a, b) => a.bound - b.bound);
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
      const cheap = separatedBy(centerDistance, child.parentDistance) - child.radius;
      if (
        cheap >
        radius + pruneTolerance(Math.max(centerDistance, child.parentDistance), child.radius, radius)
      ) {
        continue;
      }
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
   * O(n·h): checks levels, parent links, nesting, covering, buckets, and that every descendant
   * lies inside the ball of each ancestor. Radii are exact maxima of the same distance calls, so
   * the containment check needs no slack. Collects every node into `nodes`.
   */
  private inspectNode(
    node: CoverNode<T>,
    ancestors: CoverNode<T>[],
    nodes: CoverNode<T>[],
  ): { active: number } | string {
    if (
      !Number.isInteger(node.level) ||
      node.level < MIN_LEVEL ||
      node.level > MAX_LEVEL
    ) {
      return "cover-tree level is not an integer in range";
    }
    if (Number.isNaN(node.radius) || node.radius < 0) {
      return "cover-tree radius is not a non-negative number";
    }
    try {
      validatePoint(node.entry.point, this.dimensions, "cover-tree center");
    } catch (error) {
      return error instanceof Error ? error.message : "invalid cover-tree center";
    }
    nodes.push(node);
    const parent = ancestors[ancestors.length - 1];
    if (parent !== undefined) {
      if (node.parent !== parent) {
        return "cover-tree parent link does not match the tree";
      }
      if (node.level >= parent.level) {
        return "cover-tree nesting violated: a child's level is not below its parent's";
      }
      const fromParent = this.distance(parent.entry.point, node.entry.point);
      if (fromParent > scale(node.level + 1)) {
        return "cover-tree covering violated: a child on level L is farther than 2^(L+1) from its parent";
      }
      if (node.parentDistance !== fromParent) {
        return "cover-tree cached parent distance is stale";
      }
    }
    for (const ancestor of ancestors) {
      if (this.distance(ancestor.entry.point, node.entry.point) > ancestor.radius) {
        return "cover-tree radius does not cover a descendant";
      }
    }

    let active = node.entry.active ? 1 : 0;
    for (const entry of node.bucket) {
      try {
        validatePoint(entry.point, this.dimensions, "cover-tree bucket entry");
      } catch (error) {
        return error instanceof Error ? error.message : "invalid cover-tree bucket entry";
      }
      if (this.distance(entry.point, node.entry.point) !== 0) {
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
        const inspection = this.inspectNode(child, ancestors, nodes);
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

  /**
   * Separation for one node `a`: no other node on level `>= level(a)` lies within `2^level(a)`.
   * Descendants of `x` are all below `level(x)`, and lie within `x.radius` of it (already
   * verified), so a subtree is skipped when neither bound allows a violating node.
   */
  private checkSeparation(a: CoverNode<T>): true | string {
    const limit = scale(a.level);
    const stack: CoverNode<T>[] = [this._root as CoverNode<T>];
    while (stack.length > 0) {
      const x = stack.pop() as CoverNode<T>;
      const hasHighDescendants = x.level - 1 >= a.level && x.children.length > 0;
      if (x === a || (x.level < a.level && !hasHighDescendants)) {
        continue;
      }
      const distance = this.distance(a.entry.point, x.entry.point);
      if (x.level >= a.level && distance <= limit) {
        return `cover-tree separation violated: two nodes on level ${a.level} are within 2^${a.level}`;
      }
      if (
        hasHighDescendants &&
        lowerBound(distance, x.radius) <= limit + pruneTolerance(distance, x.radius, limit)
      ) {
        for (const child of x.children) {
          stack.push(child);
        }
      }
    }
    return true;
  }
}
