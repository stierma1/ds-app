import type { Bounds, NearestResult, Point } from "../core/index.ts";

import { PointIndexBase } from "./base.ts";
import {
  pointInBounds,
  quickselect,
  sortCandidates,
  withinRadius,
} from "./geometry.ts";
import type { DistanceCandidate } from "./geometry.ts";
import { readSpatialEntries } from "./serialization.ts";
import type { PointIndexOptions, SpatialEntry } from "./types.ts";

/** One node of a range tree: primary split, subtree bound, and the secondary structure. */
class RangeNode<T> {
  readonly dim: number;
  readonly entry: SpatialEntry<T>;
  left: RangeNode<T> | null = null;
  right: RangeNode<T> | null = null;
  secondary: RangeNode<T> | null = null;
  sorted: SpatialEntry<T>[] | null = null;
  min: number[];
  max: number[];

  constructor(entry: SpatialEntry<T>, dim: number) {
    this.dim = dim;
    this.entry = entry;
    this.min = [...entry.point];
    this.max = [...entry.point];
  }
}

/** O(1): compare two entries on one coordinate, falling back to insertion order for ties. */
function compareAxis<T>(
  a: SpatialEntry<T>,
  b: SpatialEntry<T>,
  axis: number,
): number {
  return (
    (a.point[axis] as number) - (b.point[axis] as number) || a.seq - b.seq
  );
}

/** O(n): merges three already sorted entry runs. */
function mergeSorted<T>(
  left: readonly SpatialEntry<T>[],
  middle: SpatialEntry<T>,
  right: readonly SpatialEntry<T>[],
  axis: number,
): SpatialEntry<T>[] {
  const merged: SpatialEntry<T>[] = [];
  let leftIndex = 0;
  let rightIndex = 0;
  let middleUsed = false;
  while (leftIndex < left.length || rightIndex < right.length || !middleUsed) {
    const leftEntry = left[leftIndex];
    const rightEntry = right[rightIndex];
    if (!middleUsed) {
      if (
        (leftEntry === undefined ||
          compareAxis(middle, leftEntry, axis) <= 0) &&
        (rightEntry === undefined ||
          compareAxis(middle, rightEntry, axis) <= 0)
      ) {
        merged.push(middle);
        middleUsed = true;
        continue;
      }
    }
    if (
      leftEntry !== undefined &&
      (rightEntry === undefined ||
        compareAxis(leftEntry, rightEntry, axis) <= 0)
    ) {
      merged.push(leftEntry);
      leftIndex++;
    } else if (rightEntry !== undefined) {
      merged.push(rightEntry);
      rightIndex++;
    }
  }
  return merged;
}

/** O(n log^{d-1} n): builds the primary tree and every node's secondary structure. */
function buildRange<T>(
  entries: SpatialEntry<T>[],
  dim: number,
  dimensions: number,
): RangeNode<T> | null {
  if (entries.length === 0) {
    return null;
  }
  const median = entries.length >> 1;
  quickselect(entries, median, (a, b) => compareAxis(a, b, dim));
  const entry = entries[median] as SpatialEntry<T>;
  const node = new RangeNode(entry, dim);
  node.left = buildRange(entries.slice(0, median), dim, dimensions);
  node.right = buildRange(
    entries.slice(median + 1),
    dim,
    dimensions,
  );

  if (node.left !== null) {
    for (let index = 0; index < dimensions; index++) {
      node.min[index] = Math.min(
        node.min[index] as number,
        node.left.min[index] as number,
      );
      node.max[index] = Math.max(
        node.max[index] as number,
        node.left.max[index] as number,
      );
    }
  }
  if (node.right !== null) {
    for (let index = 0; index < dimensions; index++) {
      node.min[index] = Math.min(
        node.min[index] as number,
        node.right.min[index] as number,
      );
      node.max[index] = Math.max(
        node.max[index] as number,
        node.right.max[index] as number,
      );
    }
  }

  if (dim === dimensions - 1) {
    // Only reached for d = 1: the primary tree is the whole index. A fully covered subtree is
    // reported by walking it, so no per-node array is stored and space stays O(n).
  } else if (dim === dimensions - 2) {
    // The final dimension only needs a sorted array: a fully covered node binary-searches it,
    // which removes one logarithmic rebuild factor from the construction.
    node.sorted = mergeSorted(
      node.left?.sorted ?? [],
      entry,
      node.right?.sorted ?? [],
      dim + 1,
    );
  } else {
    node.secondary = buildRange(entries, dim + 1, dimensions);
  }
  return node;
}

/** O(log n + k): pushes entries from a last-dimension-sorted list within `[lo, hi]`. */
function pushSortedRange<T>(
  entries: readonly SpatialEntry<T>[],
  lo: number,
  hi: number,
  axis: number,
  out: SpatialEntry<T>[],
): void {
  let start = 0;
  let end = entries.length;
  while (start < end) {
    const mid = (start + end) >> 1;
    if (((entries[mid] as SpatialEntry<T>).point[axis] as number) < lo) {
      start = mid + 1;
    } else {
      end = mid;
    }
  }
  for (let index = start; index < entries.length; index++) {
    const entry = entries[index] as SpatialEntry<T>;
    if ((entry.point[axis] as number) > hi) {
      break;
    }
    out.push(entry);
  }
}

/** O(m): the entries of one tree level's subtree (its primary nodes only). */
function primaryEntries<T>(root: RangeNode<T>): SpatialEntry<T>[] {
  const out: SpatialEntry<T>[] = [];
  reportSubtree(root, out);
  return out;
}

/** O(k): reports every entry of a fully covered 1-D subtree. */
function reportSubtree<T>(node: RangeNode<T>, out: SpatialEntry<T>[]): void {
  const stack: RangeNode<T>[] = [node];
  while (stack.length > 0) {
    const current = stack.pop() as RangeNode<T>;
    out.push(current.entry);
    if (current.left !== null) {
      stack.push(current.left);
    }
    if (current.right !== null) {
      stack.push(current.right);
    }
  }
}

/**
 * O(log^d n + k): canonical-decomposition orthogonal range reporting. Each of the d - 1 tree levels
 * visits O(log n) canonical nodes and the last coordinate is a binary search in a sorted array
 * (no fractional cascading), so the bound is O(log^d n + k) for d ≥ 2 and O(log n + k) for d = 1.
 */
function queryRange<T>(
  node: RangeNode<T> | null,
  bounds: Bounds,
  lastDimension: number,
  out: SpatialEntry<T>[],
): void {
  if (node === null) {
    return;
  }
  const dim = node.dim;
  if (
    (node.max[dim] as number) < (bounds.min[dim] as number) ||
    (node.min[dim] as number) > (bounds.max[dim] as number)
  ) {
    return;
  }
  if (
    (node.min[dim] as number) >= (bounds.min[dim] as number) &&
    (node.max[dim] as number) <= (bounds.max[dim] as number)
  ) {
    if (dim === lastDimension) {
      reportSubtree(node, out);
    } else if (node.secondary !== null) {
      queryRange(node.secondary, bounds, lastDimension, out);
    } else if (node.sorted !== null) {
      pushSortedRange(
        node.sorted,
        bounds.min[lastDimension] as number,
        bounds.max[lastDimension] as number,
        lastDimension,
        out,
      );
    } else {
      // Defensive fallback: a malformed node still reports its own subtree.
      if (pointInBounds(node.entry.point, bounds)) {
        out.push(node.entry);
      }
      queryRange(node.left, bounds, lastDimension, out);
      queryRange(node.right, bounds, lastDimension, out);
    }
    return;
  }
  if (pointInBounds(node.entry.point, bounds)) {
    out.push(node.entry);
  }
  queryRange(node.left, bounds, lastDimension, out);
  queryRange(node.right, bounds, lastDimension, out);
}

/**
 * d-dimensional range tree. The primary tree splits on coordinate `0`. Nodes on coordinates
 * `0 .. d-3` carry a secondary range tree over the next coordinate of their whole subtree; nodes on
 * coordinate `d-2` carry their subtree sorted by the last coordinate instead, which a fully covered
 * node binary-searches. A 1-D index is a plain balanced tree with no auxiliary arrays, so space is
 * O(n log^{d-1} n) for every d.
 *
 * Mutations are applied to the entry set and mark the tree stale; the next range query rebuilds
 * the structure from the live entries. This keeps the update path simple and exact, at the cost of
 * an O(n log^{d-1} n) rebuild after a mutation. Nearest and metric-radius queries use an exact
 * linear scan because a plain range tree is not augmented for distance search.
 */
export class RangeTreeD<T> extends PointIndexBase<T> {
  private _root: RangeNode<T> | null = null;
  private _dirty = true;

  /** O(1); requires `dimensions` and accepts the shared point-index options. */
  constructor(options: PointIndexOptions) {
    super(options);
  }

  /**
   * O(n log^{d-1} n): validates a serialized range tree and rebuilds it. The metric is a function
   * and is not serialized.
   */
  static deserialize<T>(
    json: unknown,
    options?: PointIndexOptions,
  ): RangeTreeD<T> {
    const payload = readSpatialEntries<T>(json, "RangeTreeD");
    const dimensions = options?.dimensions ?? payload.dimensions;
    if (
      options?.dimensions !== undefined &&
      options.dimensions !== payload.dimensions
    ) {
      throw new TypeError("dimensions do not match the serialized value");
    }
    const tree = new RangeTreeD<T>({ ...(options ?? {}), dimensions });
    tree.build(payload.entries);
    return tree;
  }

  /** O(n log^{d-1} n): replaces the contents and rebuilds the range tree. */
  build(points: Iterable<readonly [Point, T]>): void {
    this.load(points);
    this.rebuildTree();
  }

  protected override get serializationType(): string {
    return "RangeTreeD";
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

  /**
   * Supports both Part 15's metric radius form and Part 17's orthogonal box aliases:
   * `range(point, radius)` returns distance results; `range(min, max)` reports box matches.
   */
  override range(point: Point, radius: number): NearestResult<T>[];
  override range(min: Point, max: Point): T[];
  override range(
    first: Point,
    second: number | Point,
  ): NearestResult<T>[] | T[] {
    if (typeof second === "number") {
      return super.range(first, second);
    }
    return this.orthogonalRange(first, second);
  }

  /** O(log^d n + k): closed box query; alias for `search` returning values. */
  orthogonalRange(min: Point, max: Point): T[] {
    return this.search({ min, max });
  }

  protected override searchBounds(bounds: Bounds): T[] {
    this.ensureBuilt();
    const found: SpatialEntry<T>[] = [];
    queryRange(
      this._root,
      bounds,
      this.dimensions - 1,
      found,
    );
    found.sort((a, b) => a.seq - b.seq);
    return found.map((entry) => entry.value);
  }

  /** O(n log k + k log k): the range tree is not augmented for distance, so this is a linear scan. */
  protected override nearestCandidates(
    point: Point,
    k: number,
  ): DistanceCandidate<T>[] {
    return this.scanNearest(point, k);
  }

  protected override rangeCandidates(
    point: Point,
    radius: number,
  ): DistanceCandidate<T>[] {
    const candidates: DistanceCandidate<T>[] = [];
    for (const entry of this.entries) {
      if (!entry.active) {
        continue;
      }
      const distance = this.distance(point, entry.point);
      if (withinRadius(distance, radius)) {
        candidates.push({ value: entry.value, distance, seq: entry.seq });
      }
    }
    return sortCandidates(candidates);
  }

  protected override validateStructure(): true | string {
    if (this._dirty) {
      return true;
    }
    if (this._size === 0) {
      return this._root === null ? true : "range-tree root is not empty";
    }
    if (this._root === null) {
      return "range-tree root is missing";
    }
    const inspection = this.inspectNode(this._root, 0);
    if (typeof inspection === "string") {
      return inspection;
    }
    if (inspection.active !== this._size) {
      return `range-tree has ${inspection.active} active nodes but size is ${this._size}`;
    }
    const stored: SpatialEntry<T>[] = [];
    const stack: RangeNode<T>[] = [this._root];
    while (stack.length > 0) {
      const node = stack.pop() as RangeNode<T>;
      stored.push(node.entry);
      if (node.left !== null) {
        stack.push(node.left);
      }
      if (node.right !== null) {
        stack.push(node.right);
      }
    }
    return this.checkStoredEntries(stored, "range-tree");
  }

  private ensureBuilt(): void {
    if (!this._dirty) {
      return;
    }
    this.rebuildTree();
  }

  private rebuildTree(): void {
    this._root = buildRange(
      this.activeEntries(),
      0,
      this.dimensions,
    );
    this._dirty = false;
  }

  private inspectNode(
    node: RangeNode<T>,
    dim: number,
  ): { count: number; active: number } | string {
    if (node.dim !== dim) {
      return "range-tree node carries the wrong split dimension";
    }
    if (!node.entry.active) {
      return "range-tree contains an inactive entry";
    }
    const min = [...node.entry.point];
    const max = [...node.entry.point];
    let count = 1;
    let active = 1;

    if (node.left !== null) {
      const left = this.inspectNode(node.left, dim);
      if (typeof left === "string") {
        return left;
      }
      if ((node.left.max[dim] as number) > (node.entry.point[dim] as number)) {
        return "range-tree left subtree crosses its split plane";
      }
      for (let index = 0; index < this.dimensions; index++) {
        min[index] = Math.min(min[index] as number, node.left.min[index] as number);
        max[index] = Math.max(max[index] as number, node.left.max[index] as number);
      }
      count += left.count;
      active += left.active;
    }

    if (node.right !== null) {
      const right = this.inspectNode(node.right, dim);
      if (typeof right === "string") {
        return right;
      }
      if ((node.right.min[dim] as number) < (node.entry.point[dim] as number)) {
        return "range-tree right subtree crosses its split plane";
      }
      for (let index = 0; index < this.dimensions; index++) {
        min[index] = Math.min(min[index] as number, node.right.min[index] as number);
        max[index] = Math.max(max[index] as number, node.right.max[index] as number);
      }
      count += right.count;
      active += right.active;
    }

    for (let index = 0; index < this.dimensions; index++) {
      if (node.min[index] !== min[index] || node.max[index] !== max[index]) {
        return "range-tree subtree bounds are stale";
      }
    }

    if (dim < this.dimensions - 2) {
      if (node.secondary === null) {
        return "range-tree node is missing its secondary structure";
      }
      const secondary = this.inspectNode(node.secondary, dim + 1);
      if (typeof secondary === "string") {
        return secondary;
      }
      if (secondary.count !== count) {
        return "range-tree secondary structure has the wrong size";
      }
      // The secondary tree must index exactly this subtree's entries.
      const own = new Set(primaryEntries(node));
      for (const entry of primaryEntries(node.secondary)) {
        if (!own.delete(entry)) {
          return "range-tree secondary structure holds a foreign entry";
        }
      }
    } else if (dim === this.dimensions - 1) {
      // Only the 1-D index has last-coordinate tree nodes; they carry no auxiliary structure.
      if (node.sorted !== null || node.secondary !== null) {
        return "range-tree 1-D node carries an auxiliary structure";
      }
    } else {
      // Nodes on the second-to-last coordinate store their subtree sorted by the last coordinate,
      // which must be exactly the merge of the children's arrays and the node's own entry.
      if (node.sorted === null) {
        return "range-tree node is missing its sorted array";
      }
      if (node.sorted.length !== count) {
        return "range-tree sorted array has the wrong length";
      }
      const expected = mergeSorted(
        node.left?.sorted ?? [],
        node.entry,
        node.right?.sorted ?? [],
        dim + 1,
      );
      for (let index = 0; index < expected.length; index++) {
        if (node.sorted[index] !== expected[index]) {
          return "range-tree sorted array does not match its subtree";
        }
      }
    }

    return { count, active };
  }
}
