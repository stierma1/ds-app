import type { Bounds, Point } from "../core/index.ts";
import { QuadtreeBase } from "./base.ts";
import {
  boxDistance as boundsDistance,
  boxesIntersect,
  childBounds,
  childCount,
  childIndex,
  exceedsPruneBound,
  midpoint,
} from "./geometry.ts";
import type { SpatialEntry } from "../spatial/types.ts";
import {
  NearestCollector,
  pointInBounds,
  withinRadius,
} from "../spatial/geometry.ts";
import type { DistanceCandidate } from "../spatial/geometry.ts";
import type { QuadtreeOptions } from "./types.ts";

/** One bucket-quadtree (PR quadtree / octree) node; either a leaf bucket or an internal splitting node. */
export class BucketNode<T> {
  readonly bounds: Bounds;
  readonly depth: number;
  entries: SpatialEntry<T>[] = [];
  children: BucketNode<T>[] | null = null;
  parent: BucketNode<T> | null = null;

  constructor(bounds: Bounds, depth: number) {
    this.bounds = bounds;
    this.depth = depth;
  }
}

/** O(depth): inserts one entry below `node`, splitting an overfull leaf while depth permits. */
function insertBucket<T>(
  node: BucketNode<T>,
  entry: SpatialEntry<T>,
  dimensions: number,
  maxDepth: number,
  leafCapacity: number,
): void {
  if (node.children !== null) {
    const pivot = midpoint(node.bounds);
    const index = childIndex(entry.point, pivot, dimensions);
    insertBucket(
      node.children[index] as BucketNode<T>,
      entry,
      dimensions,
      maxDepth,
      leafCapacity,
    );
    return;
  }

  node.entries.push(entry);
  if (node.entries.length > leafCapacity && node.depth < maxDepth) {
    splitBucket(node, dimensions, maxDepth, leafCapacity);
  }
}

/** O(b·depth): turns an overfull leaf into `2^d` children and redistributes its bucket, splitting again while a child overflows. */
function splitBucket<T>(
  node: BucketNode<T>,
  dimensions: number,
  maxDepth: number,
  leafCapacity: number,
): void {
  const pivot = midpoint(node.bounds);
  const count = childCount(dimensions);
  const children = new Array<BucketNode<T>>(count);
  for (let index = 0; index < count; index++) {
    const child = new BucketNode<T>(
      childBounds(node.bounds, pivot, index, dimensions),
      node.depth + 1,
    );
    child.parent = node;
    children[index] = child;
  }
  const entries = node.entries;
  node.entries = [];
  node.children = children;
  for (const entry of entries) {
    if (!entry.active) {
      continue;
    }
    const index = childIndex(entry.point, pivot, dimensions);
    insertBucket(
      children[index] as BucketNode<T>,
      entry,
      dimensions,
      maxDepth,
      leafCapacity,
    );
  }
}

/** O(depth + b): removes one identity from the tree, merging uniform quadrants when requested. */
function removeBucket<T>(
  node: BucketNode<T>,
  entry: SpatialEntry<T>,
  dimensions: number,
  leafCapacity: number,
  collapse: boolean,
): boolean {
  if (node.children !== null) {
    const pivot = midpoint(node.bounds);
    const index = childIndex(entry.point, pivot, dimensions);
    const removed = removeBucket(
      node.children[index] as BucketNode<T>,
      entry,
      dimensions,
      leafCapacity,
      collapse,
    );
    if (removed && collapse) {
      collapseUniform(node, leafCapacity);
    }
    return removed;
  }

  const index = node.entries.indexOf(entry);
  if (index < 0) {
    return false;
  }
  node.entries.splice(index, 1);
  return true;
}

/** O(2^d + leafCapacity): merges a node whose four/eight children are leaves that fit one bucket. */
function collapseUniform<T>(node: BucketNode<T>, leafCapacity: number): void {
  const children = node.children;
  if (children === null) {
    return;
  }
  let total = 0;
  for (const child of children) {
    if (child.children !== null) {
      return;
    }
    total += child.entries.length;
  }
  if (total > leafCapacity) {
    return;
  }
  const entries: SpatialEntry<T>[] = [];
  for (const child of children) {
    for (const entry of child.entries) {
      entries.push(entry);
    }
  }
  node.entries = entries;
  node.children = null;
}

/** O(visited nodes + scanned entries): collects active entries inside a closed query box. */
function searchBucket<T>(
  node: BucketNode<T>,
  query: Bounds,
  found: SpatialEntry<T>[],
): void {
  if (!boxesIntersect(node.bounds, query)) {
    return;
  }
  if (node.children !== null) {
    for (const child of node.children) {
      searchBucket(child, query, found);
    }
    return;
  }
  for (const entry of node.entries) {
    if (entry.active && pointInBounds(entry.point, query)) {
      found.push(entry);
    }
  }
}

/** O(nodes): deepest occupied level, or zero when the tree has no entries. */
function deepestBucket<T>(node: BucketNode<T> | null): number {
  if (node === null) {
    return 0;
  }
  if (node.children === null) {
    return node.entries.length === 0 ? 0 : node.depth;
  }
  let deepest = 0;
  for (const child of node.children) {
    deepest = Math.max(deepest, deepestBucket(child));
  }
  return deepest;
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
 * PR quadtree / octree core: a bucket leaf tree that splits every cell into `2^d` equal children
 * until `leafCapacity` is respected or `maxDepth` is reached. The optional collapse mode merges
 * siblings back into one leaf after deletions once they hold `leafCapacity` or fewer entries.
 */
export abstract class BucketQuadtreeBase<T> extends QuadtreeBase<T> {
  protected root: BucketNode<T> | null = null;
  private readonly collapseOnDelete: boolean;

  protected constructor(
    options: QuadtreeOptions,
    name: string,
    collapseOnDelete: boolean,
  ) {
    super(options, name);
    this.collapseOnDelete = collapseOnDelete;
  }

  override get depth(): number {
    return deepestBucket(this.root);
  }

  protected override onInsert(entry: SpatialEntry<T>): void {
    if (this.root === null) {
      this.root = new BucketNode(this.bounds, 0);
    }
    insertBucket(
      this.root,
      entry,
      this.dimensions,
      this.maxDepth,
      this.leafCapacity,
    );
  }

  protected override onDelete(entry: SpatialEntry<T>): void {
    if (this.root === null) {
      this.rebuild();
      return;
    }
    const removed = removeBucket(
      this.root,
      entry,
      this.dimensions,
      this.leafCapacity,
      this.collapseOnDelete,
    );
    if (this._size === 0) {
      this.root = null;
      return;
    }
    if (!removed) {
      this.rebuild();
    }
  }

  protected override onClear(): void {
    this.root = null;
  }

  protected override searchBounds(bounds: Bounds): T[] {
    const found: SpatialEntry<T>[] = [];
    if (this.root !== null) {
      searchBucket(this.root, bounds, found);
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
      return this.root === null ? true : "quadtree root is not empty";
    }
    if (this.root === null) {
      return "quadtree root is missing";
    }
    if (!this.isUniverse(this.root.bounds)) {
      return "quadtree root cell does not match the universe";
    }
    const unclaimed = this.liveEntrySet();
    const result = this.validateNode(
      this.root,
      null,
      0,
      (1 << this.dimensions) - 1,
      unclaimed,
    );
    if (typeof result === "string") {
      return result;
    }
    if (result !== this._size || unclaimed.size !== 0) {
      return `quadtree has ${result} active entries but size is ${this._size}`;
    }
    return true;
  }

  protected override rebuild(): void {
    this.root = this._size === 0 ? null : new BucketNode(this.bounds, 0);
    if (this.root === null) {
      return;
    }
    this.root.parent = null;
    for (const entry of this.activeEntries()) {
      insertBucket(
        this.root,
        entry,
        this.dimensions,
        this.maxDepth,
        this.leafCapacity,
      );
    }
  }

  private nearestNode(
    node: BucketNode<T>,
    point: Point,
    collector: NearestCollector<T>,
    boxDistance: number,
  ): void {
    if (collector.full && exceedsPruneBound(boxDistance, collector.threshold)) {
      return;
    }
    if (node.children === null) {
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
    // Visit children nearest-first; each child's box distance is computed once.
    const children = node.children;
    const distances = children.map((child) =>
      boundsDistance(point, child.bounds)
    );
    const order = children.map((_child, index) => index);
    order.sort(
      (a, b) => (distances[a] as number) - (distances[b] as number) || a - b,
    );
    for (const index of order) {
      this.nearestNode(
        children[index] as BucketNode<T>,
        point,
        collector,
        distances[index] as number,
      );
    }
  }

  private rangeNode(
    node: BucketNode<T>,
    point: Point,
    radius: number,
    found: DistanceCandidate<T>[],
  ): void {
    if (exceedsPruneBound(boundsDistance(point, node.bounds), radius)) {
      return;
    }
    if (node.children === null) {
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
    for (const child of node.children) {
      this.rangeNode(child, point, radius, found);
    }
  }

  /**
   * O(subtree): checks one node and returns its live entry count. `closedMax` marks the axes on
   * which this cell's max is the universe's closed max rather than an exclusive split plane, so
   * an entry is checked against the exact half-open routing rule, not just closed containment.
   */
  private validateNode(
    node: BucketNode<T>,
    expectedParent: BucketNode<T> | null,
    expectedDepth: number,
    closedMax: number,
    unclaimed: Set<SpatialEntry<T>>,
  ): string | number {
    if (node.parent !== expectedParent) {
      return "quadtree node has a broken parent link";
    }
    if (node.depth !== expectedDepth) {
      return "quadtree node records the wrong depth";
    }
    if (node.depth > this.maxDepth) {
      return "quadtree node exceeds maxDepth";
    }
    if (node.children !== null) {
      if (node.entries.length !== 0) {
        return "quadtree internal node holds entries";
      }
      if (node.depth >= this.maxDepth) {
        return "quadtree node splits at maxDepth";
      }
      const count = childCount(this.dimensions);
      if (node.children.length !== count) {
        return "quadtree node has the wrong number of children";
      }
      const pivot = midpoint(node.bounds);
      let active = 0;
      for (let index = 0; index < count; index++) {
        const child = node.children[index] as BucketNode<T>;
        if (
          !sameBounds(
            child.bounds,
            childBounds(node.bounds, pivot, index, this.dimensions),
          )
        ) {
          return "quadtree child has the wrong cell bounds";
        }
        const result = this.validateNode(
          child,
          node,
          expectedDepth + 1,
          closedMax & index,
          unclaimed,
        );
        if (typeof result === "string") {
          return result;
        }
        active += result;
      }
      if (this.collapseOnDelete && active <= this.leafCapacity) {
        // Splits happen only above capacity and deletions merge back, so every subdivision holds
        // more than one bucket's worth of entries.
        return "quadtree internal node holds no more than leafCapacity entries";
      }
      return active;
    }

    if (
      node.depth < this.maxDepth &&
      node.entries.length > this.leafCapacity
    ) {
      return "quadtree leaf exceeds leafCapacity";
    }
    for (const entry of node.entries) {
      if (!entry.active) {
        return "quadtree leaf contains an inactive entry";
      }
      if (!this.entryInsideUniverse(entry)) {
        return "quadtree entry lies outside the universe";
      }
      if (!pointInBounds(entry.point, node.bounds)) {
        return "quadtree entry lies outside its cell";
      }
      if (!this.routesInto(entry.point, node.bounds, closedMax)) {
        return "quadtree entry is stored in a cell it does not route to";
      }
      const claimed = this.claimEntry(entry, unclaimed);
      if (claimed !== true) {
        return claimed;
      }
    }
    return node.entries.length;
  }
}
