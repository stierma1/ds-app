import { readOptionalInteger } from "../core/index.ts";
import type { Bounds, Point } from "../core/index.ts";
import {
  boxDistance,
  pointInBounds,
  pruneTolerance,
  quickselect,
} from "../spatial/geometry.ts";
import type { DistanceCandidate } from "../spatial/geometry.ts";
import { NearestCollector } from "../spatial/geometry.ts";
import type { SpatialEntry } from "../spatial/types.ts";

import { ApproximateIndexBase } from "./base.ts";
import type { ApproximateCandidates } from "./base.ts";
import {
  boundsContains,
  boundsFarthestDistance,
  boundsHaveExtent,
  boundsIntersect,
  boundsOfEntries,
  compareEntriesOnAxis,
  expandBounds,
  longestAxis,
  nearestErrorBound,
  shouldPrune,
  validateEpsilon,
} from "./geometry.ts";
import { readApproximateEntries } from "./serialization.ts";
import type { ApproximateOptions } from "./types.ts";

/** One box-decomposition node: an outer cell, its tight inner box, and either children or a bucket. */
class BbdNode<T> {
  readonly outer: Bounds;
  readonly inner: Bounds;
  readonly axis: number;
  readonly split: number;
  readonly entries: SpatialEntry<T>[] | null;
  left: BbdNode<T> | null = null;
  right: BbdNode<T> | null = null;
  count = 0;

  constructor(
    outer: Bounds,
    inner: Bounds,
    axis: number,
    split: number,
    entries: SpatialEntry<T>[] | null,
  ) {
    this.outer = outer;
    this.inner = inner;
    this.axis = axis;
    this.split = split;
    this.entries = entries;
  }
}

/** O(n) expected: half-space copy of a cell, clamped to the split coordinate. */
function leftHalf(outer: Bounds, axis: number, split: number): Bounds {
  const min = [...outer.min];
  const max = [...outer.max];
  max[axis] = Math.min(max[axis] as number, split);
  return { min, max };
}

/** O(n) expected: half-space copy of a cell, clamped to the split coordinate. */
function rightHalf(outer: Bounds, axis: number, split: number): Bounds {
  const min = [...outer.min];
  const max = [...outer.max];
  min[axis] = Math.max(min[axis] as number, split);
  return { min, max };
}

/**
 * O(n log n) expected: box-decomposition build. A node splits its cell on the widest axis at the
 * midpoint of its tight inner box; when that midpoint cannot separate the entries (duplicates or a
 * degenerate distribution), the build falls back to a median split so neither child is empty.
 */
function buildBbdNode<T>(
  entries: SpatialEntry<T>[],
  outer: Bounds,
  depth: number,
  dimensions: number,
  leafSize: number,
  maxDepth: number,
): BbdNode<T> {
  const inner = boundsOfEntries(entries, dimensions);
  if (
    entries.length <= leafSize ||
    depth >= maxDepth ||
    !boundsHaveExtent(inner)
  ) {
    const node = new BbdNode<T>(outer, inner, -1, 0, entries);
    node.count = entries.length;
    return node;
  }

  const axis = longestAxis(inner);
  const lower = inner.min[axis] as number;
  const upper = inner.max[axis] as number;
  let split = lower / 2 + upper / 2;
  const leftEntries: SpatialEntry<T>[] = [];
  const rightEntries: SpatialEntry<T>[] = [];
  for (const entry of entries) {
    if ((entry.point[axis] as number) <= split) {
      leftEntries.push(entry);
    } else {
      rightEntries.push(entry);
    }
  }

  let leftPart = leftEntries;
  let rightPart = rightEntries;
  if (leftPart.length === 0 || rightPart.length === 0) {
    const median = entries.length >> 1;
    quickselect(entries, median, (a, b) =>
      compareEntriesOnAxis(a, b, axis),
    );
    split = (entries[median] as SpatialEntry<T>).point[axis] as number;
    leftPart = entries.slice(0, median);
    rightPart = entries.slice(median);
  }

  const node = new BbdNode<T>(outer, inner, axis, split, null);
  node.left = buildBbdNode(
    leftPart,
    leftHalf(outer, axis, split),
    depth + 1,
    dimensions,
    leafSize,
    maxDepth,
  );
  node.right = buildBbdNode(
    rightPart,
    rightHalf(outer, axis, split),
    depth + 1,
    dimensions,
    leafSize,
    maxDepth,
  );
  node.count = node.left.count + node.right.count;
  return node;
}

/** O(n): appends every active entry in a subtree. */
function collectSubtree<T>(node: BbdNode<T>, out: SpatialEntry<T>[]): void {
  if (node.entries !== null) {
    for (const entry of node.entries) {
      if (entry.active) {
        out.push(entry);
      }
    }
    return;
  }
  if (node.left !== null) {
    collectSubtree(node.left, out);
  }
  if (node.right !== null) {
    collectSubtree(node.right, out);
  }
}

/** O(d): true when both corners are finite and ordered. */
function validBox(bounds: Bounds): boolean {
  for (let axis = 0; axis < bounds.min.length; axis++) {
    const min = bounds.min[axis] as number;
    const max = bounds.max[axis] as number;
    if (!Number.isFinite(min) || !Number.isFinite(max) || min > max) {
      return false;
    }
  }
  return true;
}

/** O(d): exact box equality, used to detect corrupted stored bounding data. */
function sameBox(a: Bounds, b: Bounds): boolean {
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

function unionBox(a: Bounds, b: Bounds): Bounds {
  const min = new Array<number>(a.min.length);
  const max = new Array<number>(a.max.length);
  for (let axis = 0; axis < a.min.length; axis++) {
    min[axis] = Math.min(a.min[axis] as number, b.min[axis] as number);
    max[axis] = Math.max(a.max[axis] as number, b.max[axis] as number);
  }
  return { min, max };
}

/**
 * Box-decomposition tree (BBD-tree) over points in `d` dimensions. Each node owns an outer cell and
 * a tight inner box; the build splits the widest side of the inner box, keeping cell aspect ratios
 * bounded, and stops at a leaf bucket when the entries are few, coincident, or the depth cap is
 * reached.
 *
 * Queries descend only where the inner box meets the query region, and a range query stops early
 * when the outer cell is wholly contained. Nearest-neighbour pruning divides the current worst
 * distance by `1 + epsilon`, so every reported result is within that factor of the true distance;
 * `epsilon = 0` selects the exact mode. Mutations are recorded and the tree is rebuilt before the
 * next query, which keeps the build and validation logic exact at the cost of an amortized rebuild.
 */
export class BBDTree<T> extends ApproximateIndexBase<T> {
  private _root: BbdNode<T> | null = null;
  private _dirty = false;

  /** O(1); requires `dimensions` and `epsilon`, plus optional metric, leaf size, and depth cap. */
  constructor(options: ApproximateOptions) {
    super(options, "BBDTree");
  }

  /** O(n log n) expected: validates a serialized BBD-tree and rebuilds it. */
  static deserialize<T>(
    json: unknown,
    options?: Partial<ApproximateOptions>,
  ): BBDTree<T> {
    return deserializeBbdPayload<T, BBDTree<T>>(
      json,
      "BBDTree",
      options,
      (resolved) => new BBDTree<T>(resolved),
    );
  }

  protected override get serializationType(): string {
    return "BBDTree";
  }

  protected override serializationExtras(): Record<string, unknown> {
    return { leafSize: this.leafSize, maxDepth: this.maxDepth };
  }

  /** O(n log n) expected: replaces the contents with a fresh decomposition. */
  build(points: Iterable<readonly [Point, T]>): void {
    this.load(points);
    this.rebuild();
  }

  protected override get dirty(): boolean {
    return this._dirty;
  }

  protected override onInsert(_entry: SpatialEntry<T>): void {
    this._dirty = true;
  }

  protected override onDelete(_entry: SpatialEntry<T>): void {
    if (this._size === 0) {
      this._root = null;
      this._dirty = false;
      return;
    }
    this._dirty = true;
  }

  protected override onClear(): void {
    this._root = null;
    this._dirty = false;
  }

  protected override searchApproximate(bounds: Bounds, epsilon: number): T[] {
    this.ensureBuilt();
    if (this._root === null) {
      return [];
    }
    const target = expandBounds(bounds, epsilon, this.dimensions);
    const found: SpatialEntry<T>[] = [];
    const walk = (node: BbdNode<T>): void => {
      if (!boundsIntersect(node.inner, target)) {
        return;
      }
      if (node.entries !== null) {
        for (const entry of node.entries) {
          if (entry.active && pointInBounds(entry.point, target)) {
            found.push(entry);
          }
        }
        return;
      }
      if (boundsContains(target, node.outer)) {
        collectSubtree(node, found);
        return;
      }
      if (node.left !== null) {
        walk(node.left);
      }
      if (node.right !== null) {
        walk(node.right);
      }
    };
    walk(this._root);
    found.sort((a, b) => a.seq - b.seq);
    return found.map((entry) => entry.value);
  }

  protected override nearestApproximate(
    point: Point,
    k: number,
    epsilon: number,
  ): ApproximateCandidates<T> {
    if (!this.euclidean) {
      return { candidates: this.scanNearest(point, k), errorBound: 1 };
    }
    this.ensureBuilt();
    if (this._root === null) {
      return { candidates: [], errorBound: 1 };
    }
    const collector = new NearestCollector<T>(k);
    let minPruned = Number.POSITIVE_INFINITY;

    const visit = (node: BbdNode<T>): void => {
      const lower = boxDistance(point, node.inner);
      if (shouldPrune(lower, collector.threshold, epsilon)) {
        if (lower < minPruned) {
          minPruned = lower;
        }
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
      const left = node.left as BbdNode<T>;
      const right = node.right as BbdNode<T>;
      const leftLower = boxDistance(point, left.inner);
      const rightLower = boxDistance(point, right.inner);
      if (leftLower <= rightLower) {
        visit(left);
        visit(right);
      } else {
        visit(right);
        visit(left);
      }
    };

    visit(this._root);
    const candidates = collector.results();
    const best =
      candidates.length === 0
        ? Number.POSITIVE_INFINITY
        : (candidates[candidates.length - 1] as DistanceCandidate<T>).distance;
    return { candidates, errorBound: nearestErrorBound(best, minPruned, epsilon) };
  }

  protected override annulusExact(
    center: Point,
    inner: number,
    outer: number,
  ): T[] {
    if (!this.euclidean) {
      const found: SpatialEntry<T>[] = [];
      for (const entry of this.entries) {
        if (!entry.active) {
          continue;
        }
        const distance = this.distance(center, entry.point);
        if (distance >= inner && distance <= outer) {
          found.push(entry);
        }
      }
      found.sort((a, b) => a.seq - b.seq);
      return found.map((entry) => entry.value);
    }
    this.ensureBuilt();
    if (this._root === null) {
      return [];
    }
    const found: SpatialEntry<T>[] = [];
    const walk = (node: BbdNode<T>): void => {
      const lower = boxDistance(center, node.inner);
      if (lower > outer + pruneTolerance(lower, outer)) {
        return;
      }
      const upper = boundsFarthestDistance(center, node.inner);
      if (upper < inner - pruneTolerance(upper, inner)) {
        return;
      }
      if (node.entries !== null) {
        for (const entry of node.entries) {
          if (!entry.active) {
            continue;
          }
          const distance = this.distance(center, entry.point);
          if (distance >= inner && distance <= outer) {
            found.push(entry);
          }
        }
        return;
      }
      if (node.left !== null) {
        walk(node.left);
      }
      if (node.right !== null) {
        walk(node.right);
      }
    };
    walk(this._root);
    found.sort((a, b) => a.seq - b.seq);
    return found.map((entry) => entry.value);
  }

  protected override validateStructure(): true | string {
    if (this._size === 0) {
      return this._root === null ? true : "BBD-tree root is not empty";
    }
    if (this._root === null) {
      return "BBD-tree root is missing";
    }
    const count = this.inspectNode(this._root, null);
    if (typeof count === "string") {
      return count;
    }
    if (count !== this._size) {
      return `BBD-tree stores ${count} entries but size is ${this._size}`;
    }
    return true;
  }

  private ensureBuilt(): void {
    if (this._dirty) {
      this.rebuild();
    }
  }

  private rebuild(): void {
    const active = this.activeEntries();
    if (active.length === 0) {
      this._root = null;
      this._dirty = false;
      return;
    }
    const outer = boundsOfEntries(active, this.dimensions);
    this._root = buildBbdNode(
      active,
      outer,
      0,
      this.dimensions,
      this.leafSize,
      this.maxDepth,
    );
    this._dirty = false;
  }

  private inspectNode(
    node: BbdNode<T>,
    parentOuter: Bounds | null,
  ): number | string {
    if (!validBox(node.inner) || !validBox(node.outer)) {
      return "BBD-tree node has an invalid bounding box";
    }
    if (!boundsContains(node.outer, node.inner)) {
      return "BBD-tree inner box escapes its outer cell";
    }
    if (parentOuter !== null && !boundsContains(parentOuter, node.outer)) {
      return "BBD-tree cell escapes its parent";
    }

    if (node.entries !== null) {
      if (node.left !== null || node.right !== null) {
        return "BBD-tree leaf has children";
      }
      if (node.entries.length === 0) {
        return "BBD-tree leaf is empty";
      }
      const expected = boundsOfEntries(node.entries, this.dimensions);
      if (!sameBox(expected, node.inner)) {
        return "BBD-tree leaf inner box does not match its entries";
      }
      for (const entry of node.entries) {
        if (!entry.active) {
          return "BBD-tree leaf contains an inactive entry";
        }
        if (!pointInBounds(entry.point, node.inner)) {
          return "BBD-tree entry lies outside its inner box";
        }
      }
      if (node.count !== node.entries.length) {
        return "BBD-tree leaf count is wrong";
      }
      return node.entries.length;
    }

    if (node.left === null || node.right === null) {
      return "BBD-tree internal node is missing a child";
    }
    if (node.axis < 0 || node.axis >= this.dimensions) {
      return "BBD-tree split axis is out of range";
    }
    const split = node.split;
    if (
      split < (node.inner.min[node.axis] as number) ||
      split > (node.inner.max[node.axis] as number)
    ) {
      return "BBD-tree split lies outside the inner box";
    }
    const left = this.inspectNode(node.left, node.outer);
    if (typeof left === "string") {
      return left;
    }
    const right = this.inspectNode(node.right, node.outer);
    if (typeof right === "string") {
      return right;
    }
    const tolerance = 1e-9;
    if (
      (node.left.inner.max[node.axis] as number) >
      split + tolerance
    ) {
      return "BBD-tree left child crosses its split";
    }
    if (
      (node.right.inner.min[node.axis] as number) <
      split - tolerance
    ) {
      return "BBD-tree right child crosses its split";
    }
    if (!sameBox(unionBox(node.left.inner, node.right.inner), node.inner)) {
      return "BBD-tree internal inner box does not match its children";
    }
    if (node.count !== node.left.count + node.right.count) {
      return "BBD-tree node count is wrong";
    }
    return node.count;
  }
}

/** Shared static-deserialize implementation; AnnulusIndex reuses it with its own type tag. */
export function deserializeBbdPayload<T, R extends BBDTree<T>>(
  json: unknown,
  type: string,
  options: Partial<ApproximateOptions> | undefined,
  create: (options: ApproximateOptions) => R,
): R {
  const payload = readApproximateEntries<T>(json, type);
  if (
    options?.dimensions !== undefined &&
    options.dimensions !== payload.dimensions
  ) {
    throw new TypeError("dimensions do not match the serialized value");
  }
  const epsilon = options?.epsilon ?? payload.epsilon;
  if (options?.epsilon !== undefined && options.epsilon !== payload.epsilon) {
    throw new TypeError("epsilon does not match the serialized value");
  }
  validateEpsilon(epsilon);
  const storedLeafSize = readOptionalInteger(payload.record, "leafSize");
  if (
    options?.leafSize !== undefined &&
    storedLeafSize !== undefined &&
    options.leafSize !== storedLeafSize
  ) {
    throw new TypeError("leafSize does not match the serialized value");
  }
  const storedMaxDepth = readOptionalInteger(payload.record, "maxDepth");
  if (
    options?.maxDepth !== undefined &&
    storedMaxDepth !== undefined &&
    options.maxDepth !== storedMaxDepth
  ) {
    throw new TypeError("maxDepth does not match the serialized value");
  }
  const tree = create({
    dimensions: payload.dimensions,
    epsilon,
    metric: options?.metric,
    leafSize: options?.leafSize ?? storedLeafSize ?? 8,
    maxDepth: options?.maxDepth ?? storedMaxDepth ?? 32,
  });
  tree.build(payload.entries);
  return tree;
}
