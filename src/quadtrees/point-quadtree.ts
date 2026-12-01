import type { Bounds, Point } from "../core/index.ts";
import { QuadtreeBase, requireDimensions } from "./base.ts";
import {
  boxDistanceSquared,
  boxesIntersect,
  childBounds,
  childCount,
  childIndex,
} from "./geometry.ts";
import {
  NearestCollector,
  pointInBounds,
  pointsEqual,
} from "../spatial/geometry.ts";
import type { DistanceCandidate } from "../spatial/geometry.ts";
import { readQuadtreePayload, resolveDeserializeOptions } from "./serialization.ts";
import type { SpatialEntry } from "../spatial/types.ts";
import type { QuadtreeOptions } from "./types.ts";

/** One point-quadtree node: a pivot entry, its duplicate/overflow buckets, and quadrant children. */
export class PointNode<T> {
  readonly bounds: Bounds;
  readonly depth: number;
  entry: SpatialEntry<T>;
  duplicates: SpatialEntry<T>[] = [];
  overflow: SpatialEntry<T>[] = [];
  children: Array<PointNode<T> | null> | null = null;

  constructor(bounds: Bounds, depth: number, entry: SpatialEntry<T>) {
    this.bounds = bounds;
    this.depth = depth;
    this.entry = entry;
  }
}

/** O(depth): inserts a point below `node`, splitting at the node's own pivot point. */
function insertPoint<T>(
  node: PointNode<T> | null,
  entry: SpatialEntry<T>,
  bounds: Bounds,
  depth: number,
  dimensions: number,
  maxDepth: number,
): PointNode<T> {
  if (node === null) {
    return new PointNode(bounds, depth, entry);
  }
  if (pointsEqual(entry.point, node.entry.point)) {
    node.duplicates.push(entry);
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
  node.children[index] = insertPoint(
    node.children[index] ?? null,
    entry,
    boundsForChild,
    node.depth + 1,
    dimensions,
    maxDepth,
  );
  return node;
}

/** O(n): collects every active entry in a point-quadtree subtree. */
function collectPointEntries<T>(
  node: PointNode<T>,
  out: SpatialEntry<T>[],
): void {
  if (node.entry.active) {
    out.push(node.entry);
  }
  for (const entry of node.duplicates) {
    if (entry.active) {
      out.push(entry);
    }
  }
  for (const entry of node.overflow) {
    if (entry.active) {
      out.push(entry);
    }
  }
  if (node.children !== null) {
    for (const child of node.children) {
      if (child !== null) {
        collectPointEntries(child, out);
      }
    }
  }
}

/** O(k): rebuilds a subtree from a bucket of entries at the same cell depth. */
function rebuildPoint<T>(
  entries: readonly SpatialEntry<T>[],
  bounds: Bounds,
  depth: number,
  dimensions: number,
  maxDepth: number,
): PointNode<T> | null {
  let root: PointNode<T> | null = null;
  for (const entry of entries) {
    root = insertPoint(root, entry, bounds, depth, dimensions, maxDepth);
  }
  return root;
}

/** O(depth): removes an entry identity, rebuilding the pivot's subtree when the pivot leaves. */
function removePoint<T>(
  node: PointNode<T>,
  target: SpatialEntry<T>,
  dimensions: number,
  maxDepth: number,
): PointNode<T> | null {
  if (node.entry === target) {
    const remaining: SpatialEntry<T>[] = [];
    collectPointEntries(node, remaining);
    if (node.entry.active) {
      const index = remaining.indexOf(node.entry);
      if (index >= 0) {
        remaining.splice(index, 1);
      }
    }
    return rebuildPoint(
      remaining,
      node.bounds,
      node.depth,
      dimensions,
      maxDepth,
    );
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
      node.children[index] = removePoint(
        child,
        target,
        dimensions,
        maxDepth,
      );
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
 */
export class PointQuadtree<T> extends QuadtreeBase<T> {
  protected root: PointNode<T> | null = null;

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
    );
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
    );
    if (this._size === 0) {
      this.root = null;
    } else if (root === null) {
      this.rebuild();
    } else {
      this.root = root;
    }
  }

  protected override onClear(): void {
    this.root = null;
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
    this.nearestNode(this.root, point, collector);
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
    const result = this.validateNode(this.root);
    if (typeof result === "string") {
      return result;
    }
    if (result !== this._size) {
      return `point quadtree has ${result} active entries but size is ${this._size}`;
    }
    return true;
  }

  protected override rebuild(): void {
    this.root = null;
    for (const entry of this.activeEntries()) {
      this.root = insertPoint(
        this.root,
        entry,
        this.bounds,
        0,
        this.dimensions,
        this.maxDepth,
      );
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
  ): void {
    if (
      collector.full &&
      boxDistanceSquared(point, node.bounds) > collector.threshold ** 2
    ) {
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
      if (entry.active) {
        collector.add(
          entry.value,
          this.distance(point, entry.point),
          entry.seq,
        );
      }
    }
    for (const entry of node.overflow) {
      if (entry.active) {
        collector.add(
          entry.value,
          this.distance(point, entry.point),
          entry.seq,
        );
      }
    }
    if (node.children === null) {
      return;
    }
    const ordered = node.children
      .filter((child): child is PointNode<T> => child !== null)
      .sort(
        (a, b) =>
          boxDistanceSquared(point, a.bounds) -
          boxDistanceSquared(point, b.bounds),
      );
    for (const child of ordered) {
      if (
        collector.full &&
        boxDistanceSquared(point, child.bounds) > collector.threshold ** 2
      ) {
        continue;
      }
      this.nearestNode(child, point, collector);
    }
  }

  private rangeNode(
    node: PointNode<T>,
    point: Point,
    radius: number,
    found: DistanceCandidate<T>[],
  ): void {
    if (boxDistanceSquared(point, node.bounds) > radius * radius) {
      return;
    }
    const candidates = [
      node.entry,
      ...node.duplicates,
      ...node.overflow,
    ];
    for (const entry of candidates) {
      if (!entry.active) {
        continue;
      }
      const distance = this.distance(point, entry.point);
      if (distance <= radius) {
        found.push({ value: entry.value, distance, seq: entry.seq });
      }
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

  private validateNode(node: PointNode<T>): string | number {
    if (node.depth > this.maxDepth) {
      return "point quadtree node exceeds maxDepth";
    }
    if (!node.entry.active) {
      return "point quadtree pivot is inactive";
    }
    if (!pointInBounds(node.entry.point, node.bounds)) {
      return "point quadtree pivot lies outside its cell";
    }
    if (!this.entryInsideUniverse(node.entry)) {
      return "point quadtree pivot lies outside the universe";
    }
    let active = 1;
    for (const entry of node.duplicates) {
      if (!entry.active) {
        return "point quadtree duplicate is inactive";
      }
      if (!pointsEqual(entry.point, node.entry.point)) {
        return "point quadtree duplicate has a different point";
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
      const result = this.validateNode(child);
      if (typeof result === "string") {
        return result;
      }
      active += result;
    }
    return active;
  }
}
