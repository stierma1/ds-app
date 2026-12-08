import type { Bounds, Point } from "../core/index.ts";
import { QuadtreeBase, requireDimensions } from "./base.ts";
import {
  boxDistance as boundsDistance,
  boxesIntersect,
  childBounds,
  childCount,
  childIndex,
  exceedsPruneBound,
} from "./geometry.ts";
import {
  NearestCollector,
  pointInBounds,
  pointsEqual,
  withinRadius,
} from "../spatial/geometry.ts";
import type { DistanceCandidate } from "../spatial/geometry.ts";
import { readQuadtreePayload, resolveDeserializeOptions } from "./serialization.ts";
import type { SpatialEntry } from "../spatial/types.ts";
import type { QuadtreeOptions } from "./types.ts";

/** Ghost pivots tolerated regardless of size before a rebuild is considered. */
const GHOST_REBUILD_FLOOR = 32;

/** One point-quadtree node: a pivot entry, its duplicate/overflow buckets, and quadrant children. */
export class PointNode<T> {
  readonly bounds: Bounds;
  readonly depth: number;
  entry: SpatialEntry<T>;
  duplicates: SpatialEntry<T>[] = [];
  overflow: SpatialEntry<T>[] = [];
  children: Array<PointNode<T> | null> | null = null;
  parent: PointNode<T> | null = null;

  constructor(bounds: Bounds, depth: number, entry: SpatialEntry<T>) {
    this.bounds = bounds;
    this.depth = depth;
    this.entry = entry;
  }
}

/** Mutable count of ghost pivots (deleted pivots kept only to route their live subtrees). */
interface GhostCounter {
  count: number;
}

/**
 * O(depth): inserts a point below `node`, splitting at the node's own pivot point. A point equal
 * to a ghost pivot revives that node in place, since it splits the cell identically.
 */
function insertPoint<T>(
  node: PointNode<T> | null,
  entry: SpatialEntry<T>,
  bounds: Bounds,
  depth: number,
  dimensions: number,
  maxDepth: number,
  ghosts: GhostCounter,
): PointNode<T> {
  if (node === null) {
    return new PointNode(bounds, depth, entry);
  }
  if (pointsEqual(entry.point, node.entry.point)) {
    if (!node.entry.active) {
      node.entry = entry;
      ghosts.count--;
    } else {
      node.duplicates.push(entry);
    }
    return node;
  }
  if (node.depth >= maxDepth) {
    node.overflow.push(entry);
    return node;
  }
  if (node.children === null) {
    node.children = new Array<PointNode<T> | null>(
      childCount(dimensions),
    ).fill(null);
  }
  const index = childIndex(entry.point, node.entry.point, dimensions);
  const boundsForChild = childBounds(
    node.bounds,
    node.entry.point,
    index,
    dimensions,
  );
  const inserted = insertPoint(
    node.children[index] ?? null,
    entry,
    boundsForChild,
    node.depth + 1,
    dimensions,
    maxDepth,
    ghosts,
  );
  inserted.parent = node;
  node.children[index] = inserted;
  return node;
}

/** O(1): true when at least one quadrant child is present. */
function hasChildren<T>(node: PointNode<T>): boolean {
  if (node.children === null) {
    return false;
  }
  for (const child of node.children) {
    if (child !== null) {
      return true;
    }
  }
  return false;
}

/**
 * O(depth + b): removes an entry identity without rebuilding anything.
 *
 * - A deleted pivot with coincident duplicates is replaced by the earliest duplicate (same split).
 * - A deleted pivot at `maxDepth` (no children) is replaced by its first overflow entry.
 * - A deleted pivot with neither but with live quadrant children stays as an inactive "ghost"
 *   pivot that only routes; it is never reported, is revived by an equal insert, and is dropped as
 *   soon as its subtree empties. The tree rebuilds once ghosts outnumber live entries.
 * - Any node left with no entries and no children is removed, which cascades up through ghosts.
 */
function removePoint<T>(
  node: PointNode<T>,
  target: SpatialEntry<T>,
  dimensions: number,
  maxDepth: number,
  ghosts: GhostCounter,
): PointNode<T> | null {
  if (node.entry === target) {
    const promoted = node.duplicates.shift() ?? node.overflow.shift();
    if (promoted !== undefined) {
      node.entry = promoted;
      return node;
    }
    if (!hasChildren(node)) {
      return null;
    }
    ghosts.count++;
    return node;
  }

  const duplicate = node.duplicates.indexOf(target);
  if (duplicate >= 0) {
    node.duplicates.splice(duplicate, 1);
    return node;
  }
  const overflow = node.overflow.indexOf(target);
  if (overflow >= 0) {
    node.overflow.splice(overflow, 1);
    return node;
  }

  if (node.children !== null && node.depth < maxDepth) {
    const index = childIndex(target.point, node.entry.point, dimensions);
    const child = node.children[index];
    if (child !== null && child !== undefined) {
      const updated = removePoint(
        child,
        target,
        dimensions,
        maxDepth,
        ghosts,
      );
      if (updated !== null) {
        updated.parent = node;
      }
      node.children[index] = updated;
      if (updated === null && !hasChildren(node)) {
        node.children = null;
        if (!node.entry.active) {
          // A ghost whose last live descendant left: drop it (it holds no other entries).
          ghosts.count--;
          return null;
        }
      }
    }
  }
  return node;
}

/** O(n): collects active entries inside a closed box. */
function searchPoint<T>(
  node: PointNode<T>,
  query: Bounds,
  found: SpatialEntry<T>[],
): void {
  if (!boxesIntersect(node.bounds, query)) {
    return;
  }
  if (node.entry.active && pointInBounds(node.entry.point, query)) {
    found.push(node.entry);
  }
  for (const entry of node.duplicates) {
    if (entry.active && pointInBounds(entry.point, query)) {
      found.push(entry);
    }
  }
  for (const entry of node.overflow) {
    if (entry.active && pointInBounds(entry.point, query)) {
      found.push(entry);
    }
  }
  if (node.children !== null) {
    for (const child of node.children) {
      if (child !== null) {
        searchPoint(child, query, found);
      }
    }
  }
}

/** O(1): compares two generated cell bounds. */
function sameBounds(a: Bounds, b: Bounds): boolean {
  for (let axis = 0; axis < a.min.length; axis++) {
    if (
      (a.min[axis] as number) !== (b.min[axis] as number) ||
      (a.max[axis] as number) !== (b.max[axis] as number)
    ) {
      return false;
    }
  }
  return true;
}

/**
 * Point quadtree: each node stores one pivot point and splits its cell at that point into `2^d`
 * quadrant/octant children. The shape therefore depends on insertion order. Exactly coincident
 * points share a duplicate bucket, and points that reach `maxDepth` without separating share the
 * node's overflow bucket instead of splitting forever.
 *
 * Deletion never rebuilds a subtree: a deleted pivot is replaced by a coincident duplicate or (at
 * `maxDepth`) an overflow entry, or else kept as an unreported ghost pivot so its children keep
 * their cells. Ghosts are bounded by `max(32, size)`; exceeding that rebuilds the tree, which is
 * O(n·depth) charged to at least `size` deletions, so delete is O(depth + b) amortized.
 */
export class PointQuadtree<T> extends QuadtreeBase<T> {
  protected root: PointNode<T> | null = null;
  /** Ghost pivots currently in the tree; bounded by `max(32, size)` through periodic rebuilds. */
  private readonly ghosts: GhostCounter = { count: 0 };

  /** O(1); requires a 2D bounded universe. */
  constructor(options: QuadtreeOptions) {
    super(requireDimensions(options, 2, "PointQuadtree"), "PointQuadtree");
  }

  override get depth(): number {
    return this.deepest(this.root);
  }

  /** O(n): validates a serialized point quadtree and rebuilds it in insertion order. */
  static deserialize<T>(
    json: unknown,
    options?: Partial<QuadtreeOptions>,
  ): PointQuadtree<T> {
    const payload = readQuadtreePayload<T>(json, "PointQuadtree");
    const tree = new PointQuadtree<T>(
      resolveDeserializeOptions(payload, options, "PointQuadtree"),
    );
    tree.build(payload.entries);
    return tree;
  }

  protected override get serializationType(): string {
    return "PointQuadtree";
  }

  protected override onInsert(entry: SpatialEntry<T>): void {
    this.root = insertPoint(
      this.root,
      entry,
      this.bounds,
      0,
      this.dimensions,
      this.maxDepth,
      this.ghosts,
    );
    this.root.parent = null;
  }

  protected override onDelete(entry: SpatialEntry<T>): void {
    if (this.root === null) {
      this.rebuild();
      return;
    }
    const root = removePoint(
      this.root,
      entry,
      this.dimensions,
      this.maxDepth,
      this.ghosts,
    );
    if (this._size === 0) {
      this.root = null;
      this.ghosts.count = 0;
    } else if (root === null) {
      this.rebuild();
    } else {
      this.root = root;
      this.root.parent = null;
      if (
        this.ghosts.count > GHOST_REBUILD_FLOOR &&
        this.ghosts.count > this._size
      ) {
        this.rebuild();
      }
    }
  }

  protected override onClear(): void {
    this.root = null;
    this.ghosts.count = 0;
  }

  protected override searchBounds(bounds: Bounds): T[] {
    const found: SpatialEntry<T>[] = [];
    if (this.root !== null) {
      searchPoint(this.root, bounds, found);
    }
    found.sort((a, b) => a.seq - b.seq);
    return found.map((entry) => entry.value);
  }

  protected override nearestCandidates(
    point: Point,
    k: number,
  ): DistanceCandidate<T>[] {
    if (!this.euclidean || this.root === null) {
      return this.scanNearest(point, k);
    }
    const collector = new NearestCollector<T>(k);
    this.nearestNode(
      this.root,
      point,
      collector,
      boundsDistance(point, this.root.bounds),
    );
    return collector.results();
  }

  protected override rangeCandidates(
    point: Point,
    radius: number,
  ): DistanceCandidate<T>[] {
    if (!this.euclidean || this.root === null) {
      return this.scanRange(point, radius);
    }
    const found: DistanceCandidate<T>[] = [];
    this.rangeNode(this.root, point, radius, found);
    return this.sortedCandidates(found);
  }

  protected override validateStructure(): true | string {
    if (this._size === 0) {
      return this.root === null ? true : "point quadtree root is not empty";
    }
    if (this.root === null) {
      return "point quadtree root is missing";
    }
    if (!this.isUniverse(this.root.bounds)) {
      return "point quadtree root cell does not match the universe";
    }
    const census = { ghosts: 0 };
    const unclaimed = this.liveEntrySet();
    const result = this.validateNode(
      this.root,
      null,
      0,
      (1 << this.dimensions) - 1,
      unclaimed,
      census,
    );
    if (typeof result === "string") {
      return result;
    }
    if (result !== this._size || unclaimed.size !== 0) {
      return `point quadtree has ${result} active entries but size is ${this._size}`;
    }
    if (census.ghosts !== this.ghosts.count) {
      return `point quadtree has ${census.ghosts} ghost pivots but counts ${this.ghosts.count}`;
    }
    return true;
  }

  protected override rebuild(): void {
    this.root = null;
    this.ghosts.count = 0;
    for (const entry of this.activeEntries()) {
      this.root = insertPoint(
        this.root,
        entry,
        this.bounds,
        0,
        this.dimensions,
        this.maxDepth,
        this.ghosts,
      );
    }
    if (this.root !== null) {
      this.root.parent = null;
    }
  }

  private deepest(node: PointNode<T> | null): number {
    if (node === null) {
      return 0;
    }
    let deepest = node.depth;
    if (node.children !== null) {
      for (const child of node.children) {
        deepest = Math.max(deepest, this.deepest(child));
      }
    }
    return deepest;
  }

  private nearestNode(
    node: PointNode<T>,
    point: Point,
    collector: NearestCollector<T>,
    boxDistance: number,
  ): void {
    if (collector.full && exceedsPruneBound(boxDistance, collector.threshold)) {
      return;
    }
    if (node.entry.active) {
      collector.add(
        node.entry.value,
        this.distance(point, node.entry.point),
        node.entry.seq,
      );
    }
    for (const entry of node.duplicates) {
      collector.add(entry.value, this.distance(point, entry.point), entry.seq);
    }
    for (const entry of node.overflow) {
      collector.add(entry.value, this.distance(point, entry.point), entry.seq);
    }
    const children = node.children;
    if (children === null) {
      return;
    }
    // Visit children nearest-first; each child's box distance is computed once.
    const order: number[] = [];
    const distances: number[] = [];
    for (let index = 0; index < children.length; index++) {
      const child = children[index];
      distances.push(
        child === null || child === undefined
          ? Number.POSITIVE_INFINITY
          : boundsDistance(point, child.bounds),
      );
      if (child !== null && child !== undefined) {
        order.push(index);
      }
    }
    order.sort(
      (a, b) => (distances[a] as number) - (distances[b] as number) || a - b,
    );
    for (const index of order) {
      this.nearestNode(
        children[index] as PointNode<T>,
        point,
        collector,
        distances[index] as number,
      );
    }
  }

  private rangeNode(
    node: PointNode<T>,
    point: Point,
    radius: number,
    found: DistanceCandidate<T>[],
  ): void {
    if (exceedsPruneBound(boundsDistance(point, node.bounds), radius)) {
      return;
    }
    if (node.entry.active) {
      this.collectWithin(node.entry, point, radius, found);
    }
    for (const entry of node.duplicates) {
      this.collectWithin(entry, point, radius, found);
    }
    for (const entry of node.overflow) {
      this.collectWithin(entry, point, radius, found);
    }
    if (node.children === null) {
      return;
    }
    for (const child of node.children) {
      if (child !== null) {
        this.rangeNode(child, point, radius, found);
      }
    }
  }

  /** O(d): appends `entry` when it lies inside the closed radius. */
  private collectWithin(
    entry: SpatialEntry<T>,
    point: Point,
    radius: number,
    found: DistanceCandidate<T>[],
  ): void {
    const distance = this.distance(point, entry.point);
    if (withinRadius(distance, radius)) {
      found.push({ value: entry.value, distance, seq: entry.seq });
    }
  }

  /**
   * O(subtree): checks one node and returns its live entry count. `closedMax` marks the axes on
   * which this cell's max is the universe's closed max rather than an exclusive split plane, so
   * every stored point is checked against the exact half-open routing rule.
   */
  private validateNode(
    node: PointNode<T>,
    expectedParent: PointNode<T> | null,
    expectedDepth: number,
    closedMax: number,
    unclaimed: Set<SpatialEntry<T>>,
    census: { ghosts: number },
  ): string | number {
    if (node.parent !== expectedParent) {
      return "point quadtree node has a broken parent link";
    }
    if (node.depth !== expectedDepth) {
      return "point quadtree node records the wrong depth";
    }
    if (node.depth > this.maxDepth) {
      return "point quadtree node exceeds maxDepth";
    }
    const ghost = !node.entry.active;
    if (ghost) {
      // A ghost pivot only routes: it must still separate live children and hold nothing else.
      if (!hasChildren(node)) {
        return "point quadtree ghost pivot has no children";
      }
      if (node.duplicates.length > 0 || node.overflow.length > 0) {
        return "point quadtree ghost pivot holds entries";
      }
      census.ghosts++;
    }
    if (!pointInBounds(node.entry.point, node.bounds)) {
      return "point quadtree pivot lies outside its cell";
    }
    if (!this.entryInsideUniverse(node.entry)) {
      return "point quadtree pivot lies outside the universe";
    }
    if (!this.routesInto(node.entry.point, node.bounds, closedMax)) {
      return "point quadtree pivot is stored in a cell it does not route to";
    }
    if (!ghost) {
      const claimed = this.claimEntry(node.entry, unclaimed);
      if (claimed !== true) {
        return claimed;
      }
    }
    let active = ghost ? 0 : 1;
    for (const entry of node.duplicates) {
      if (!entry.active) {
        return "point quadtree duplicate is inactive";
      }
      if (!pointsEqual(entry.point, node.entry.point)) {
        return "point quadtree duplicate has a different point";
      }
      const claimed = this.claimEntry(entry, unclaimed);
      if (claimed !== true) {
        return claimed;
      }
      active++;
    }
    for (const entry of node.overflow) {
      if (!entry.active) {
        return "point quadtree overflow entry is inactive";
      }
      if (!pointInBounds(entry.point, node.bounds)) {
        return "point quadtree overflow entry lies outside its cell";
      }
      if (!this.entryInsideUniverse(entry)) {
        return "point quadtree overflow entry lies outside the universe";
      }
      if (!this.routesInto(entry.point, node.bounds, closedMax)) {
        return "point quadtree overflow entry is stored in a cell it does not route to";
      }
      const claimed = this.claimEntry(entry, unclaimed);
      if (claimed !== true) {
        return claimed;
      }
      active++;
    }
    if (node.depth < this.maxDepth && node.overflow.length > 0) {
      return "point quadtree stores overflow above maxDepth";
    }
    if (node.children === null) {
      return active;
    }
    if (node.depth >= this.maxDepth) {
      return "point quadtree splits at maxDepth";
    }
    const count = childCount(this.dimensions);
    if (node.children.length !== count) {
      return "point quadtree node has the wrong number of children";
    }
    for (let index = 0; index < count; index++) {
      const child = node.children[index];
      if (child === null || child === undefined) {
        continue;
      }
      if (
        !sameBounds(
          child.bounds,
          childBounds(
            node.bounds,
            node.entry.point,
            index,
            this.dimensions,
          ),
        )
      ) {
        return "point quadtree child has the wrong cell bounds";
      }
      const result = this.validateNode(
        child,
        node,
        expectedDepth + 1,
        closedMax & index,
        unclaimed,
        census,
      );
      if (typeof result === "string") {
        return result;
      }
      active += result;
    }
    return active;
  }
}
