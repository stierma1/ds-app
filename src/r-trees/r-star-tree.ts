import {
  assertDefined,
  ContainerBase,
  serializeRecord,
} from "../core/index.ts";
import type { Bounds, NearestResult, Point } from "../core/index.ts";
import {
  boxDistance,
  NearestCollector,
  pruneTolerance,
  sortCandidates,
  validateBounds,
  validatePoint,
  validateRadius,
  withinRadius,
} from "../spatial/geometry.ts";
import type { DistanceCandidate } from "../spatial/geometry.ts";

import {
  boundsArea,
  boundsCenter,
  boundsEqual,
  boundsIntersect,
  boundsIntersectionArea,
  boundsMargin,
  resolveRStarTreeOptions,
  unionBounds,
} from "./geometry.ts";
import type { ResolvedRTreeCapacity } from "./geometry.ts";
import {
  readRStarTreePayload,
  resolveRStarTreeDeserializeOptions,
} from "./serialization.ts";
import type {
  RStarTree as RStarTreeContract,
  RStarTreeOptions,
} from "./types.ts";

/** One logical entry; `active` is false after deletion until the record list is compacted. */
interface RStarRecord<T> {
  bounds: Bounds;
  value: T;
  seq: number;
  active: boolean;
}

/** One R*-tree node. Leaves hold entries; internal nodes hold children at one level below. */
class RStarNode<T> {
  bounds: Bounds;
  readonly leaf: boolean;
  readonly level: number;
  entries: RStarRecord<T>[] = [];
  children: RStarNode<T>[] = [];
  parent: RStarNode<T> | null = null;

  constructor(leaf: boolean, bounds: Bounds, level: number) {
    this.leaf = leaf;
    this.bounds = bounds;
    this.level = level;
  }
}

interface OrderedBounds<U> {
  item: U;
  order: number;
}

/** O(d): a fresh copy of a box, so node bounds never alias stored entries. */
function cloneBounds(bounds: Bounds): Bounds {
  return { min: [...bounds.min], max: [...bounds.max] };
}

/** O(d): smallest box covering every entry or child of `node`, or null when it is empty. */
function nodeBounds<T>(node: RStarNode<T>): Bounds | null {
  if (node.leaf) {
    const entries = node.entries;
    if (entries.length === 0) {
      return null;
    }
    let bounds = cloneBounds((entries[0] as RStarRecord<T>).bounds);
    for (let index = 1; index < entries.length; index++) {
      bounds = unionBounds(bounds, (entries[index] as RStarRecord<T>).bounds);
    }
    return bounds;
  }
  const children = node.children;
  if (children.length === 0) {
    return null;
  }
  let bounds = cloneBounds((children[0] as RStarNode<T>).bounds);
  for (let index = 1; index < children.length; index++) {
    bounds = unionBounds(bounds, (children[index] as RStarNode<T>).bounds);
  }
  return bounds;
}

/** O(1): entries in a leaf or children in an internal node. */
function occupancy<T>(node: RStarNode<T>): number {
  return node.leaf ? node.entries.length : node.children.length;
}

/** O(h): recomputes every MBR on the path from `node` to the root. */
function refreshBoundsUp<T>(node: RStarNode<T> | null): void {
  let current = node;
  while (current !== null) {
    const bounds = nodeBounds(current);
    if (bounds === null) {
      break;
    }
    current.bounds = bounds;
    current = current.parent;
  }
}

/** O(d): squared distance between the centers of two boxes. */
function centerDistanceSquared(a: Bounds, b: Bounds): number {
  let sum = 0;
  for (let axis = 0; axis < a.min.length; axis++) {
    const delta = boundsCenter(a, axis) - boundsCenter(b, axis);
    sum += delta * delta;
  }
  return sum;
}

/** O(B log B): stable axis ordering by lower or upper corner; input index breaks ties. */
function sortByAxis<U>(
  items: readonly U[],
  boundsOf: (item: U) => Bounds,
  axis: number,
  upper: boolean,
): U[] {
  const decorated: OrderedBounds<U>[] = items.map((item, order) => ({
    item,
    order,
  }));
  decorated.sort((a, b) => {
    const aBounds = boundsOf(a.item);
    const bBounds = boundsOf(b.item);
    const aPrimary = (upper ? aBounds.max[axis] : aBounds.min[axis]) as number;
    const bPrimary = (upper ? bBounds.max[axis] : bBounds.min[axis]) as number;
    if (aPrimary !== bPrimary) {
      return aPrimary - bPrimary;
    }
    const aSecondary = (upper ? aBounds.min[axis] : aBounds.max[axis]) as number;
    const bSecondary = (upper ? bBounds.min[axis] : bBounds.max[axis]) as number;
    if (aSecondary !== bSecondary) {
      return aSecondary - bSecondary;
    }
    return a.order - b.order;
  });
  return decorated.map((entry) => entry.item);
}

/** O(B²·d): margins of both groups for every legal distribution along one sorted axis. */
function axisMarginCost<U>(
  ordered: readonly U[],
  boundsOf: (item: U) => Bounds,
  minEntries: number,
): number {
  const total = ordered.length;
  const forward = new Array<Bounds>(total);
  const backward = new Array<Bounds>(total);
  let bounds = cloneBounds(boundsOf(ordered[0] as U));
  forward[0] = bounds;
  for (let index = 1; index < total; index++) {
    bounds = unionBounds(bounds, boundsOf(ordered[index] as U));
    forward[index] = bounds;
  }
  bounds = cloneBounds(boundsOf(ordered[total - 1] as U));
  backward[total - 1] = bounds;
  for (let index = total - 2; index >= 0; index--) {
    bounds = unionBounds(bounds, boundsOf(ordered[index] as U));
    backward[index] = bounds;
  }
  let cost = 0;
  for (let split = minEntries; split <= total - minEntries; split++) {
    cost +=
      boundsMargin(forward[split - 1] as Bounds) +
      boundsMargin(backward[split] as Bounds);
  }
  return cost;
}

/**
 * O(B²·d): R* split-axis selection. For each axis it sorts by lower and upper corner, sums the
 * group margins over every legal split, and returns the axis with the smallest total.
 */
function chooseSplitAxis<U>(
  items: readonly U[],
  boundsOf: (item: U) => Bounds,
  dimensions: number,
  minEntries: number,
): number {
  let bestAxis = 0;
  let bestCost = Number.POSITIVE_INFINITY;
  for (let axis = 0; axis < dimensions; axis++) {
    let cost = 0;
    for (const upper of [false, true]) {
      const ordered = sortByAxis(items, boundsOf, axis, upper);
      cost += axisMarginCost(ordered, boundsOf, minEntries);
    }
    if (cost < bestCost) {
      bestCost = cost;
      bestAxis = axis;
    }
  }
  return bestAxis;
}

/**
 * O(B²·d): partitions `items` with the R* split. The axis with the smallest total margin is fixed,
 * then the distribution minimizing group overlap, then group area, then margin is chosen from both
 * lower- and upper-corner orderings. Both groups always respect `minEntries`.
 */
function partitionRStar<U>(
  items: readonly U[],
  boundsOf: (item: U) => Bounds,
  dimensions: number,
  minEntries: number,
): [U[], U[]] {
  const axis = chooseSplitAxis(items, boundsOf, dimensions, minEntries);
  const total = items.length;
  let bestGroup: [U[], U[] | null] = [[...items], null];
  let bestOverlap = Number.POSITIVE_INFINITY;
  let bestArea = Number.POSITIVE_INFINITY;
  let bestMargin = Number.POSITIVE_INFINITY;

  for (const upper of [false, true]) {
    const ordered = sortByAxis(items, boundsOf, axis, upper);
    const forward = new Array<Bounds>(total);
    const backward = new Array<Bounds>(total);
    let bounds = cloneBounds(boundsOf(ordered[0] as U));
    forward[0] = bounds;
    for (let index = 1; index < total; index++) {
      bounds = unionBounds(bounds, boundsOf(ordered[index] as U));
      forward[index] = bounds;
    }
    bounds = cloneBounds(boundsOf(ordered[total - 1] as U));
    backward[total - 1] = bounds;
    for (let index = total - 2; index >= 0; index--) {
      bounds = unionBounds(bounds, boundsOf(ordered[index] as U));
      backward[index] = bounds;
    }

    for (let split = minEntries; split <= total - minEntries; split++) {
      const first = forward[split - 1] as Bounds;
      const second = backward[split] as Bounds;
      const overlap = boundsIntersectionArea(first, second);
      const area = boundsArea(first) + boundsArea(second);
      const margin = boundsMargin(first) + boundsMargin(second);
      if (
        overlap < bestOverlap ||
        (overlap === bestOverlap &&
          (area < bestArea ||
            (area === bestArea && margin < bestMargin)))
      ) {
        bestOverlap = overlap;
        bestArea = area;
        bestMargin = margin;
        bestGroup = [
          ordered.slice(0, split),
          ordered.slice(split),
        ];
      }
    }
  }

  if (bestGroup[1] === null) {
    const split = minEntries;
    return [
      items.slice(0, split),
      items.slice(split),
    ];
  }
  return [bestGroup[0], bestGroup[1]];
}

/** O(B²·d): splits an overfull node with the R* split and updates both MBRs and parent links. */
function splitNodeRStar<T>(
  node: RStarNode<T>,
  options: ResolvedRTreeCapacity,
): RStarNode<T> {
  const sibling = new RStarNode<T>(
    node.leaf,
    cloneBounds(node.bounds),
    node.level,
  );
  sibling.parent = node.parent;

  if (node.leaf) {
    const [first, second] = partitionRStar(
      node.entries,
      (entry) => entry.bounds,
      options.dimensions,
      options.minEntries,
    );
    node.entries = first;
    sibling.entries = second;
    node.children = [];
    sibling.children = [];
  } else {
    const [first, second] = partitionRStar(
      node.children,
      (child) => child.bounds,
      options.dimensions,
      options.minEntries,
    );
    node.children = first;
    sibling.children = second;
    node.entries = [];
    sibling.entries = [];
    for (const child of first) {
      child.parent = node;
    }
    for (const child of second) {
      child.parent = sibling;
    }
  }

  const firstBounds = nodeBounds(node);
  const secondBounds = nodeBounds(sibling);
  if (firstBounds !== null) {
    node.bounds = firstBounds;
  }
  if (secondBounds !== null) {
    sibling.bounds = secondBounds;
  }
  return sibling;
}

/**
 * O(B²·d): R* choose-subtree. At the leaf-parent level it minimizes overlap enlargement, then area
 * enlargement, area, and occupancy. Above that it minimizes area enlargement with the same ties.
 */
function chooseSubtree<T>(
  node: RStarNode<T>,
  bounds: Bounds,
  options: ResolvedRTreeCapacity,
): RStarNode<T> {
  const children = node.children;
  const leafParent = node.level === 1;
  let best = 0;
  let bestOverlap = Number.POSITIVE_INFINITY;
  let bestEnlargement = Number.POSITIVE_INFINITY;
  let bestArea = Number.POSITIVE_INFINITY;
  let bestOccupancy = Number.POSITIVE_INFINITY;

  for (let index = 0; index < children.length; index++) {
    const child = children[index] as RStarNode<T>;
    const union = unionBounds(child.bounds, bounds);
    const enlargement = boundsArea(union) - boundsArea(child.bounds);
    const area = boundsArea(child.bounds);
    const count = occupancy(child);
    let overlap = 0;
    if (leafParent) {
      for (let sibling = 0; sibling < children.length; sibling++) {
        if (sibling === index) {
          continue;
        }
        const other = children[sibling] as RStarNode<T>;
        overlap +=
          boundsIntersectionArea(union, other.bounds) -
          boundsIntersectionArea(child.bounds, other.bounds);
      }
    }

    let better: boolean;
    if (leafParent) {
      if (overlap !== bestOverlap) {
        better = overlap < bestOverlap;
      } else if (enlargement !== bestEnlargement) {
        better = enlargement < bestEnlargement;
      } else if (area !== bestArea) {
        better = area < bestArea;
      } else {
        better = count < bestOccupancy;
      }
    } else if (enlargement !== bestEnlargement) {
      better = enlargement < bestEnlargement;
    } else if (area !== bestArea) {
      better = area < bestArea;
    } else {
      better = count < bestOccupancy;
    }

    if (better) {
      best = index;
      bestOverlap = overlap;
      bestEnlargement = enlargement;
      bestArea = area;
      bestOccupancy = count;
    }
  }
  return children[best] as RStarNode<T>;
}

/** O(m log m): balanced integer partition, e.g. 10 into 3 parts is [4, 3, 3]. */
function distribute(total: number, parts: number): number[] {
  const sizes = new Array<number>(parts);
  const base = Math.floor(total / parts);
  const extra = total % parts;
  for (let index = 0; index < parts; index++) {
    sizes[index] = base + (index < extra ? 1 : 0);
  }
  return sizes;
}

/** O(n log n): Sort-Tile-Recursive ordering by box center, then lower corner and sequence. */
function strOrder<T>(
  records: RStarRecord<T>[],
  dimensions: number,
  maxEntries: number,
): RStarRecord<T>[] {
  const leafCount = Math.ceil(records.length / maxEntries);
  if (leafCount <= 1) {
    return records;
  }

  const tile = (
    items: RStarRecord<T>[],
    axis: number,
    remainingDimensions: number,
    leaves: number,
  ): void => {
    if (remainingDimensions <= 1) {
      items.sort(
        (a, b) =>
          boundsCenter(a.bounds, axis) - boundsCenter(b.bounds, axis) ||
          (a.bounds.min[axis] as number) - (b.bounds.min[axis] as number) ||
          a.seq - b.seq,
      );
      return;
    }
    items.sort(
      (a, b) =>
        boundsCenter(a.bounds, axis) - boundsCenter(b.bounds, axis) ||
        (a.bounds.min[axis] as number) - (b.bounds.min[axis] as number) ||
        a.seq - b.seq,
    );
    const slices = Math.min(
      items.length,
      Math.max(2, Math.ceil(leaves ** (1 / remainingDimensions))),
    );
    if (slices <= 1) {
      tile(items, axis + 1, remainingDimensions - 1, leaves);
      return;
    }
    const sizes = distribute(items.length, slices);
    let start = 0;
    for (const size of sizes) {
      const segment = items.slice(start, start + size);
      const segmentLeaves = Math.max(
        1,
        Math.round((leaves * size) / items.length),
      );
      tile(segment, axis + 1, remainingDimensions - 1, segmentLeaves);
      for (let index = 0; index < segment.length; index++) {
        items[start + index] = segment[index] as RStarRecord<T>;
      }
      start += size;
    }
  };

  tile(records, 0, dimensions, leafCount);
  return records;
}

/** O(n log n): STR bulk load into leaves, then balanced parent levels up to the root. */
function buildPackedTree<T>(
  records: RStarRecord<T>[],
  options: ResolvedRTreeCapacity,
): RStarNode<T> | null {
  if (records.length === 0) {
    return null;
  }
  if (records.length <= options.maxEntries) {
    const leaf = new RStarNode<T>(
      true,
      cloneBounds((records[0] as RStarRecord<T>).bounds),
      0,
    );
    leaf.entries = records.slice();
    const bounds = nodeBounds(leaf);
    if (bounds !== null) {
      leaf.bounds = bounds;
    }
    return leaf;
  }

  const ordered = strOrder(records.slice(), options.dimensions, options.maxEntries);
  const leafCount = Math.ceil(ordered.length / options.maxEntries);
  const leafSizes = distribute(ordered.length, leafCount);
  const leaves: RStarNode<T>[] = [];
  let start = 0;
  for (const size of leafSizes) {
    const leaf = new RStarNode<T>(
      true,
      cloneBounds((ordered[start] as RStarRecord<T>).bounds),
      0,
    );
    leaf.entries = ordered.slice(start, start + size);
    const bounds = nodeBounds(leaf);
    if (bounds !== null) {
      leaf.bounds = bounds;
    }
    leaves.push(leaf);
    start += size;
  }

  let level = leaves;
  while (level.length > 1) {
    const parentCount = Math.ceil(level.length / options.maxEntries);
    const parentSizes = distribute(level.length, parentCount);
    const parents: RStarNode<T>[] = [];
    let offset = 0;
    for (const size of parentSizes) {
      const children = level.slice(offset, offset + size);
      const parent = new RStarNode<T>(
        false,
        cloneBounds((children[0] as RStarNode<T>).bounds),
        (children[0] as RStarNode<T>).level + 1,
      );
      parent.children = children;
      for (const child of children) {
        child.parent = parent;
      }
      const bounds = nodeBounds(parent);
      if (bounds !== null) {
        parent.bounds = bounds;
      }
      parents.push(parent);
      offset += size;
    }
    level = parents;
  }
  return level[0] as RStarNode<T>;
}

/** O(h·B): finds the earliest matching record under `node`, or null. */
function findRecord<T>(
  node: RStarNode<T>,
  target: Bounds,
  value: T | undefined,
): RStarRecord<T> | null {
  if (!boundsIntersect(node.bounds, target)) {
    return null;
  }
  if (node.leaf) {
    let best: RStarRecord<T> | null = null;
    for (const entry of node.entries) {
      if (
        entry.active &&
        boundsEqual(entry.bounds, target) &&
        (value === undefined || entry.value === value) &&
        (best === null || entry.seq < best.seq)
      ) {
        best = entry;
      }
    }
    return best;
  }
  let best: RStarRecord<T> | null = null;
  for (const child of node.children) {
    if (!boundsIntersect(child.bounds, target)) {
      continue;
    }
    const candidate = findRecord(child, target, value);
    if (candidate !== null && (best === null || candidate.seq < best.seq)) {
      best = candidate;
    }
  }
  return best;
}

/** O(h·B): physically removes `record` and returns the leaf that held it. */
function removeRecordFromTree<T>(
  node: RStarNode<T>,
  record: RStarRecord<T>,
): RStarNode<T> | null {
  if (node.leaf) {
    const index = node.entries.indexOf(record);
    if (index < 0) {
      return null;
    }
    node.entries.splice(index, 1);
    return node;
  }
  for (const child of node.children) {
    if (!boundsIntersect(child.bounds, record.bounds)) {
      continue;
    }
    const leaf = removeRecordFromTree(child, record);
    if (leaf !== null) {
      return leaf;
    }
  }
  return null;
}

/** O(n): gathers every active record in a detached subtree for reinsertion. */
function collectSubtree<T>(
  node: RStarNode<T>,
  out: RStarRecord<T>[],
): void {
  if (node.leaf) {
    for (const entry of node.entries) {
      if (entry.active) {
        out.push(entry);
      }
    }
    return;
  }
  for (const child of node.children) {
    collectSubtree(child, out);
  }
}

/**
 * R*-tree over axis-aligned boxes in `d` dimensions. Insertion selects a subtree by least overlap
 * enlargement at the leaf-parent level and least area enlargement above it; an overflowing node
 * first reinserts its most distant entries, then falls back to the R* split that minimizes group
 * margins, overlap, and area. Deletion condenses underfull nodes exactly like `RTree`, and queries
 * prune by bounding-box distance. `validate()` checks occupancy, subtree containment, equal leaf
 * depth, and node levels.
 */
export class RStarTree<T>
  extends ContainerBase<T>
  implements RStarTreeContract<T>
{
  readonly dimensions: number;
  readonly maxEntries: number;
  readonly minEntries: number;

  /** Shared entry list in insertion order; active records are the logical contents. */
  protected entries: RStarRecord<T>[] = [];
  protected root: RStarNode<T> | null = null;
  private readonly options: ResolvedRTreeCapacity;
  private _nextSeq = 0;
  private _reinsertions = 0;

  /** O(1): resolves and validates node capacities. R* uses a fixed 30% reinsertion fraction. */
  constructor(options: RStarTreeOptions) {
    super();
    this.options = resolveRStarTreeOptions(options, this.constructor.name);
    this.dimensions = this.options.dimensions;
    this.maxEntries = this.options.maxEntries;
    this.minEntries = this.options.minEntries;
  }

  /** O(n log n): validates a serialized tree and rebuilds it by insertion. */
  static deserialize<T>(
    json: unknown,
    options?: Partial<RStarTreeOptions>,
  ): RStarTree<T> {
    const payload = readRStarTreePayload<T>(json, "RStarTree");
    const resolved = resolveRStarTreeDeserializeOptions(
      payload,
      options,
      "RStarTree",
    );
    const tree = new RStarTree<T>(resolved);
    for (const [bounds, value] of payload.entries) {
      tree.insert(bounds, value);
    }
    return tree;
  }

  /** O(1) for an empty tree, otherwise O(h): number of node levels. */
  get height(): number {
    if (this.root === null) {
      return 0;
    }
    let height = 0;
    let node: RStarNode<T> | null = this.root;
    while (node !== null) {
      height++;
      node = node.leaf ? null : (node.children[0] as RStarNode<T>);
    }
    return height;
  }

  /** O(h·B + splits): inserts one box/value pair with R* overflow handling. */
  insert(bounds: Bounds, value: T): void {
    const box = validateBounds(bounds, this.dimensions);
    assertDefined(value, "value");
    const record: RStarRecord<T> = {
      bounds: box,
      value,
      seq: this._nextSeq++,
      active: true,
    };
    this.entries.push(record);
    this._size++;
    this.insertRecord(record, new Set());
    this.touch();
  }

  /**
   * O(h·B·d): removes the earliest entry with exactly `bounds` (and `value` when supplied).
   * Underfull nodes are dissolved and their entries reinserted, preserving the occupancy
   * invariant.
   */
  delete(bounds: Bounds, value?: T): boolean {
    const target = validateBounds(bounds, this.dimensions);
    if (this.root === null || this._size === 0) {
      return false;
    }
    const record = findRecord(this.root, target, value);
    if (record === null) {
      return false;
    }
    const leaf = removeRecordFromTree(this.root, record);
    record.active = false;
    this._size--;
    if (this._size === 0) {
      this.root = null;
      this.entries = [];
      this._nextSeq = 0;
      this.touch();
      return true;
    }
    if (leaf === null) {
      this.rebuildFromActive();
    } else {
      this.condense(leaf);
    }
    this.compactRecords();
    this.touch();
    return true;
  }

  /** O(n): discards every entry. */
  override clear(): void {
    this.root = null;
    this.entries = [];
    this._size = 0;
    this._nextSeq = 0;
    this.touch();
  }

  /** O(n): active values in insertion order. */
  override toArray(): T[] {
    const values: T[] = [];
    for (const record of this.entries) {
      if (record.active) {
        values.push(record.value);
      }
    }
    return values;
  }

  /** O(n) to snapshot, O(1) per step; a mutation invalidates live iterators. */
  override [Symbol.iterator](): IterableIterator<T> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(n log n): replaces the contents with a Sort-Tile-Recursive packed tree. */
  bulkLoad(entries: Iterable<readonly [Bounds, T]>): void {
    const checked: Array<[Bounds, T]> = [];
    for (const pair of entries) {
      if (!Array.isArray(pair) || pair.length !== 2) {
        throw new TypeError("bulkLoad entries must be [bounds, value] pairs");
      }
      const bounds = validateBounds(pair[0], this.dimensions);
      assertDefined(pair[1], "value");
      checked.push([bounds, pair[1]]);
    }
    this.replaceContents(checked);
    this.touch();
  }

  /** Alias for `bulkLoad`, matching the shared spatial-index build surface. */
  build(entries: Iterable<readonly [Bounds, T]>): void {
    this.bulkLoad(entries);
  }

  /** O(n·k): values whose boxes intersect the closed query box, in insertion order. */
  search(bounds: Bounds): T[] {
    const query = validateBounds(bounds, this.dimensions);
    const found: RStarRecord<T>[] = [];
    if (this.root !== null) {
      this.searchNode(this.root, query, found);
    }
    found.sort((a, b) => a.seq - b.seq);
    return found.map((record) => record.value);
  }

  /** Up to `k` entries nearest to `point`, measured to each entry's box. */
  nearest(point: Point, k = 1): NearestResult<T>[] {
    const query = validatePoint(point, this.dimensions);
    if (typeof k !== "number" || !Number.isInteger(k)) {
      throw new TypeError("k must be an integer");
    }
    if (k < 0) {
      throw new RangeError("k must be non-negative");
    }
    if (k === 0 || this.root === null || this._size === 0) {
      return [];
    }
    const collector = new NearestCollector<T>(k);
    this.nearestNode(this.root, query, collector);
    return collector.results().map((candidate) => ({
      value: candidate.value,
      distance: candidate.distance,
    }));
  }

  /** Every entry whose box is within the closed Euclidean radius of `point`. */
  range(point: Point, radius: number): NearestResult<T>[] {
    const query = validatePoint(point, this.dimensions);
    const limit = validateRadius(radius);
    if (this.root === null || this._size === 0) {
      return [];
    }
    const found: DistanceCandidate<T>[] = [];
    this.rangeNode(this.root, query, limit, found);
    return sortCandidates(found).map((candidate) => ({
      value: candidate.value,
      distance: candidate.distance,
    }));
  }

  /** O(n): serializes the capacity options and active boxes in insertion order. */
  override serialize(): string {
    const entries: Array<[Bounds, T]> = [];
    for (const record of this.entries) {
      if (!record.active) {
        continue;
      }
      if (record.value === undefined) {
        throw new TypeError("Cannot serialize an undefined value");
      }
      entries.push([cloneBounds(record.bounds), record.value]);
    }
    return serializeRecord("RStarTree", {
      dimensions: this.dimensions,
      maxEntries: this.maxEntries,
      minEntries: this.minEntries,
      entries,
    });
  }

  /** O(n): checks records, occupancy, subtree containment, node levels, and equal leaf depth. */
  override validate(): true | string {
    let active = 0;
    for (const record of this.entries) {
      if (record.value === undefined) {
        return "an entry has an undefined value";
      }
      try {
        validateBounds(record.bounds, this.dimensions);
      } catch (error) {
        return error instanceof Error
          ? error.message
          : "an entry has invalid bounds";
      }
      if (record.active) {
        active++;
      }
    }
    if (active !== this._size) {
      return `size is ${this._size} but ${active} entries are active`;
    }
    if (this._size === 0) {
      return this.root === null ? true : "r*-tree root is not empty";
    }
    if (this.root === null) {
      return "r*-tree root is missing";
    }

    const seen = new Set<RStarRecord<T>>();
    const inspection = this.validateNode(this.root, null, 0, seen);
    if (typeof inspection === "string") {
      return inspection;
    }
    if (inspection.count !== this._size) {
      return `r*-tree has ${inspection.count} records but size is ${this._size}`;
    }
    for (const record of this.entries) {
      if (record.active && !seen.has(record)) {
        return "an active entry is missing from the tree";
      }
    }
    return true;
  }

  /** O(1): inserts one existing record, splitting or reinserting to restore the invariants. */
  private insertRecord(
    record: RStarRecord<T>,
    reinserted: Set<RStarNode<T>>,
  ): void {
    if (this.root === null) {
      const leaf = new RStarNode<T>(true, cloneBounds(record.bounds), 0);
      leaf.entries.push(record);
      this.root = leaf;
      return;
    }
    const leaf = this.descend(record.bounds, 0);
    leaf.entries.push(record);
    refreshBoundsUp(leaf);
    this.fixOverflow(leaf, reinserted);
  }

  /** O(h·B): descends from the root to the first node at `level` using R* choose-subtree. */
  private descend(bounds: Bounds, level: number): RStarNode<T> {
    let node = this.root as RStarNode<T>;
    while (node.level > level) {
      node = chooseSubtree(node, bounds, this.options);
    }
    return node;
  }

  /** O(h·B + reinserted·h + splits): repairs an overfull node. */
  private fixOverflow(
    node: RStarNode<T>,
    reinserted: Set<RStarNode<T>>,
  ): void {
    while (occupancy(node) > this.options.maxEntries) {
      if (node.parent !== null && !reinserted.has(node)) {
        reinserted.add(node);
        this.reinsertEntries(node, reinserted);
        continue;
      }

      const sibling = splitNodeRStar(node, this.options);
      const parent = node.parent;
      if (parent === null) {
        const newRoot = new RStarNode<T>(
          false,
          unionBounds(node.bounds, sibling.bounds),
          node.level + 1,
        );
        newRoot.children = [node, sibling];
        node.parent = newRoot;
        sibling.parent = newRoot;
        this.root = newRoot;
        return;
      }
      const index = parent.children.indexOf(node);
      if (index < 0) {
        parent.children.push(sibling);
      } else {
        parent.children.splice(index + 1, 0, sibling);
      }
      sibling.parent = parent;
      refreshBoundsUp(parent);
      node = parent;
    }
  }

  /** O(B log B + p·h): removes the farthest 30% of a node and reinserts them at its level. */
  private reinsertEntries(
    node: RStarNode<T>,
    reinserted: Set<RStarNode<T>>,
  ): void {
    const items: Array<RStarRecord<T> | RStarNode<T>> = node.leaf
      ? [...node.entries]
      : [...node.children];
    const count = Math.min(
      items.length,
      Math.max(1, Math.round(this.options.maxEntries * 0.3)),
    );
    const decorated = items.map((item, order) => ({
      item,
      order,
      distance: centerDistanceSquared(
        item.bounds,
        node.bounds,
      ),
    }));
    decorated.sort(
      (a, b) => b.distance - a.distance || a.order - b.order,
    );
    const removed = decorated.slice(0, count).map((entry) => entry.item);
    const removedOrders = new Set(
      decorated.slice(0, count).map((entry) => entry.order),
    );
    const remaining = items.filter(
      (_item, order) => !removedOrders.has(order),
    );

    if (node.leaf) {
      node.entries = remaining as RStarRecord<T>[];
    } else {
      node.children = remaining as RStarNode<T>[];
      for (const child of node.children) {
        child.parent = node;
      }
      for (const item of removed) {
        (item as RStarNode<T>).parent = null;
      }
    }
    refreshBoundsUp(node);
    this._reinsertions++;

    for (const item of removed) {
      if (node.leaf) {
        const record = item as RStarRecord<T>;
        const target = this.descend(record.bounds, 0);
        target.entries.push(record);
        refreshBoundsUp(target);
        this.fixOverflow(target, reinserted);
      } else {
        const child = item as RStarNode<T>;
        const target = this.descend(child.bounds, node.level);
        target.children.push(child);
        child.parent = target;
        refreshBoundsUp(target);
        this.fixOverflow(target, reinserted);
      }
    }
  }

  /** O(n): replaces the records and packs a fresh tree. */
  private replaceContents(entries: Array<[Bounds, T]>): void {
    this.entries = entries.map(([bounds, value], seq) => ({
      bounds,
      value,
      seq,
      active: true,
    }));
    this._size = this.entries.length;
    this._nextSeq = this.entries.length;
    this.root = buildPackedTree(this.entries, this.options);
  }

  /** O(n log n): rebuilds from the active records after an unexpected structure mismatch. */
  private rebuildFromActive(): void {
    const active = this.entries.filter((record) => record.active);
    let nextSeq = 0;
    for (const record of active) {
      if (record.seq >= nextSeq) {
        nextSeq = record.seq + 1;
      }
    }
    this.entries = active;
    this._size = active.length;
    this._nextSeq = nextSeq;
    this.root = buildPackedTree(active, this.options);
  }

  /**
   * O(h + orphaned·h): walks from a leaf to the root, removes underfull nodes, and reinserts
   * their records. Root collapse keeps the height minimal.
   */
  private condense(leaf: RStarNode<T>): void {
    const orphans: RStarRecord<T>[] = [];
    let node: RStarNode<T> | null = leaf;
    while (node !== null && node.parent !== null) {
      const parent: RStarNode<T> = node.parent;
      const count = occupancy(node);
      if (count === 0 || count < this.minEntries) {
        const index = parent.children.indexOf(node);
        if (index >= 0) {
          parent.children.splice(index, 1);
        }
        collectSubtree(node, orphans);
        node.parent = null;
      } else {
        const bounds = nodeBounds(node);
        if (bounds !== null) {
          node.bounds = bounds;
        }
      }
      node = parent;
    }

    if (this.root !== null) {
      while (!this.root.leaf && this.root.children.length === 1) {
        const child = this.root.children[0] as RStarNode<T>;
        this.root = child;
        child.parent = null;
      }
      if (
        (this.root.leaf && this.root.entries.length === 0) ||
        (!this.root.leaf && this.root.children.length === 0)
      ) {
        this.root = null;
      } else {
        const bounds = nodeBounds(this.root);
        if (bounds !== null) {
          this.root.bounds = bounds;
        }
      }
    }

    for (const record of orphans) {
      if (record.active) {
        this.insertRecord(record, new Set());
      }
    }
  }

  /** O(n) when it runs, amortized O(1) per delete: drops inactive records once they dominate. */
  private compactRecords(): void {
    const inactive = this.entries.length - this._size;
    if (inactive >= 64 && inactive >= this._size) {
      this.entries = this.entries.filter((record) => record.active);
    }
  }

  private searchNode(
    node: RStarNode<T>,
    query: Bounds,
    found: RStarRecord<T>[],
  ): void {
    if (!boundsIntersect(node.bounds, query)) {
      return;
    }
    if (node.leaf) {
      for (const entry of node.entries) {
        if (entry.active && boundsIntersect(entry.bounds, query)) {
          found.push(entry);
        }
      }
      return;
    }
    for (const child of node.children) {
      this.searchNode(child, query, found);
    }
  }

  private nearestNode(
    node: RStarNode<T>,
    point: Point,
    collector: NearestCollector<T>,
  ): void {
    const nodeDistance = boxDistance(point, node.bounds);
    if (
      collector.full &&
      nodeDistance >
        collector.threshold +
          pruneTolerance(nodeDistance, collector.threshold)
    ) {
      return;
    }
    if (node.leaf) {
      for (const entry of node.entries) {
        if (!entry.active) {
          continue;
        }
        collector.add(
          entry.value,
          boxDistance(point, entry.bounds),
          entry.seq,
        );
      }
      return;
    }

    const order = node.children.map((child, index) => ({
      child,
      index,
      distance: boxDistance(point, child.bounds),
    }));
    order.sort((a, b) => a.distance - b.distance || a.index - b.index);
    for (const item of order) {
      this.nearestNode(item.child, point, collector);
    }
  }

  private rangeNode(
    node: RStarNode<T>,
    point: Point,
    radius: number,
    found: DistanceCandidate<T>[],
  ): void {
    const nodeDistance = boxDistance(point, node.bounds);
    if (
      nodeDistance > radius &&
      nodeDistance - radius > pruneTolerance(nodeDistance, radius)
    ) {
      return;
    }
    if (node.leaf) {
      for (const entry of node.entries) {
        if (!entry.active) {
          continue;
        }
        const distance = boxDistance(point, entry.bounds);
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

  private validateNode(
    node: RStarNode<T>,
    parent: RStarNode<T> | null,
    depth: number,
    seen: Set<RStarRecord<T>>,
  ): { count: number; leafDepth: number } | string {
    if (node.parent !== parent) {
      return "r*-tree node has a broken parent link";
    }
    if (node.leaf) {
      if (node.level !== 0) {
        return "r*-tree leaf has a nonzero level";
      }
    } else if (parent !== null && node.level !== parent.level - 1) {
      return "r*-tree node level is inconsistent";
    }
    try {
      validateBounds(node.bounds, this.dimensions);
    } catch {
      return "r*-tree node has invalid bounds";
    }

    if (node.leaf) {
      if (node.children.length !== 0) {
        return "r*-tree leaf has children";
      }
      if (node.entries.length === 0) {
        return "r*-tree leaf is empty";
      }
      if (node.entries.length > this.maxEntries) {
        return "r*-tree leaf exceeds maxEntries";
      }
      if (parent !== null && node.entries.length < this.minEntries) {
        return "r*-tree leaf is underfull";
      }
      let bounds: Bounds | null = null;
      for (const entry of node.entries) {
        if (!entry.active) {
          return "r*-tree leaf contains an inactive entry";
        }
        if (seen.has(entry)) {
          return "r*-tree stores an entry more than once";
        }
        seen.add(entry);
        try {
          validateBounds(entry.bounds, this.dimensions);
        } catch {
          return "r*-tree entry has invalid bounds";
        }
        bounds =
          bounds === null
            ? cloneBounds(entry.bounds)
            : unionBounds(bounds, entry.bounds);
      }
      if (bounds === null || !boundsEqual(bounds, node.bounds)) {
        return "r*-tree leaf bounds do not cover exactly its entries";
      }
      return { count: node.entries.length, leafDepth: depth };
    }

    if (node.entries.length !== 0) {
      return "r*-tree internal node holds entries";
    }
    if (node.children.length === 0) {
      return "r*-tree internal node has no children";
    }
    if (node.children.length > this.maxEntries) {
      return "r*-tree internal node exceeds maxEntries";
    }
    if (parent !== null && node.children.length < this.minEntries) {
      return "r*-tree internal node is underfull";
    }

    let bounds: Bounds | null = null;
    let count = 0;
    let leafDepth: number | null = null;
    for (const child of node.children) {
      if (child.level !== node.level - 1) {
        return "r*-tree node level is inconsistent";
      }
      const result = this.validateNode(child, node, depth + 1, seen);
      if (typeof result === "string") {
        return result;
      }
      if (leafDepth === null) {
        leafDepth = result.leafDepth;
      } else if (leafDepth !== result.leafDepth) {
        return "r*-tree leaves are at different depths";
      }
      count += result.count;
      bounds =
        bounds === null
          ? cloneBounds(child.bounds)
          : unionBounds(bounds, child.bounds);
    }
    if (bounds === null || !boundsEqual(bounds, node.bounds)) {
      return "r*-tree internal bounds do not cover exactly its children";
    }
    return { count, leafDepth: leafDepth ?? depth };
  }
}
