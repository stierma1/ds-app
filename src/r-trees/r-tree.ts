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
  boundsEnlargement,
  boundsEqual,
  boundsIntersect,
  resolveRTreeOptions,
  splitMinimum,
  strGroups,
} from "./geometry.ts";
import type { ResolvedRTreeOptions } from "./geometry.ts";
import {
  readRTreePayload,
  resolveRTreeDeserializeOptions,
} from "./serialization.ts";
import { partitionRStar } from "./r-star-tree.ts";
import type {
  RTree as RTreeContract,
  RTreeOptions,
  RTreeSplit,
} from "./types.ts";

/** One logical entry; `active` is false after deletion until the record list is compacted. */
interface RTreeRecord<T> {
  bounds: Bounds;
  value: T;
  seq: number;
  active: boolean;
}

/** One R-tree node. Leaves hold entries; internal nodes hold children. */
class RTreeNode<T> {
  bounds: Bounds;
  leaf: boolean;
  entries: RTreeRecord<T>[] = [];
  children: RTreeNode<T>[] = [];
  parent: RTreeNode<T> | null = null;

  constructor(leaf: boolean, bounds: Bounds) {
    this.leaf = leaf;
    this.bounds = bounds;
  }
}

/** O(d): a fresh copy of a box, so node bounds never alias stored entries. */
function cloneBounds(bounds: Bounds): Bounds {
  return { min: [...bounds.min], max: [...bounds.max] };
}

/** O(d): smallest box covering every entry or child of `node`, or null when it is empty. */
function nodeBounds<T>(node: RTreeNode<T>): Bounds | null {
  if (node.leaf) {
    const entries = node.entries;
    if (entries.length === 0) {
      return null;
    }
    let bounds = cloneBounds((entries[0] as RTreeRecord<T>).bounds);
    for (let index = 1; index < entries.length; index++) {
      bounds = unionOf(bounds, (entries[index] as RTreeRecord<T>).bounds);
    }
    return bounds;
  }
  const children = node.children;
  if (children.length === 0) {
    return null;
  }
  let bounds = cloneBounds((children[0] as RTreeNode<T>).bounds);
  for (let index = 1; index < children.length; index++) {
    bounds = unionOf(bounds, (children[index] as RTreeNode<T>).bounds);
  }
  return bounds;
}

/** O(d): local union helper; `geometry.unionBounds` is not imported to keep this file focused. */
function unionOf(a: Bounds, b: Bounds): Bounds {
  const min = new Array<number>(a.min.length);
  const max = new Array<number>(a.min.length);
  for (let axis = 0; axis < a.min.length; axis++) {
    const aMin = a.min[axis] as number;
    const aMax = a.max[axis] as number;
    const bMin = b.min[axis] as number;
    const bMax = b.max[axis] as number;
    min[axis] = aMin < bMin ? aMin : bMin;
    max[axis] = aMax > bMax ? aMax : bMax;
  }
  return { min, max };
}

/** O(1): entries in a leaf or children in an internal node. */
function occupancy<T>(node: RTreeNode<T>): number {
  return node.leaf ? node.entries.length : node.children.length;
}

/** O(h): recomputes every MBR on the path from `node` to the root. */
function refreshBoundsUp<T>(node: RTreeNode<T> | null): void {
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

/** O(1): deterministic tie-break for choosing a split group. */
function groupIsSmaller<T>(
  groups: readonly [T[], T[]],
  index: number,
): boolean {
  if (groups[index].length !== groups[1 - index].length) {
    return groups[index].length < groups[1 - index].length;
  }
  return index === 0;
}

/**
 * O(m^2): Guttman's quadratic seed pair, maximizing the dead space
 * `area(union(a, b)) - area(a) - area(b)`.
 */
function chooseQuadraticSeeds<U>(
  items: readonly U[],
  boundsOf: (item: U) => Bounds,
): [number, number] {
  let first = 0;
  let second = 1;
  let worst = Number.NEGATIVE_INFINITY;
  for (let left = 0; left < items.length; left++) {
    const a = boundsOf(items[left] as U);
    const areaA = boundsArea(a);
    for (let right = left + 1; right < items.length; right++) {
      const b = boundsOf(items[right] as U);
      const dead =
        boundsArea(unionOf(a, b)) - areaA - boundsArea(b);
      if (dead > worst) {
        worst = dead;
        first = left;
        second = right;
      }
    }
  }
  return [first, second];
}

/**
 * O(m·d): Guttman's linear seed pair. On each axis it finds the entry with the highest low
 * side and the entry with the lowest high side, normalizes their separation by the axis span,
 * and keeps the axis with the greatest separation.
 */
function chooseLinearSeeds<U>(
  items: readonly U[],
  boundsOf: (item: U) => Bounds,
): [number, number] {
  const dimensions = boundsOf(items[0] as U).min.length;
  let bestAxis = 0;
  let bestSeparation = Number.NEGATIVE_INFINITY;
  let bestLow = 0;
  let bestHigh = 1;

  for (let axis = 0; axis < dimensions; axis++) {
    let highestLow = Number.NEGATIVE_INFINITY;
    let lowestHigh = Number.POSITIVE_INFINITY;
    let lowestLow = Number.POSITIVE_INFINITY;
    let highestHigh = Number.NEGATIVE_INFINITY;
    let lowIndex = 0;
    let highIndex = 0;

    for (let index = 0; index < items.length; index++) {
      const bounds = boundsOf(items[index] as U);
      const min = bounds.min[axis] as number;
      const max = bounds.max[axis] as number;
      if (min > highestLow) {
        highestLow = min;
        lowIndex = index;
      }
      if (max < lowestHigh) {
        lowestHigh = max;
        highIndex = index;
      }
      if (min < lowestLow) {
        lowestLow = min;
      }
      if (max > highestHigh) {
        highestHigh = max;
      }
    }

    const span = highestHigh - lowestLow;
    const separation =
      span > 0 ? (highestLow - lowestHigh) / span : 0;
    if (separation > bestSeparation) {
      bestSeparation = separation;
      bestAxis = axis;
      bestLow = lowIndex;
      bestHigh = highIndex;
    }
  }

  if (bestLow === bestHigh) {
    // Degenerate (coincident or nested) input: use distinct entries on the chosen axis.
    let lowIndex = -1;
    let highIndex = -1;
    let lowest = Number.POSITIVE_INFINITY;
    let highest = Number.NEGATIVE_INFINITY;
    for (let index = 0; index < items.length; index++) {
      const bounds = boundsOf(items[index] as U);
      const min = bounds.min[bestAxis] as number;
      const max = bounds.max[bestAxis] as number;
      if (min < lowest) {
        lowest = min;
        lowIndex = index;
      }
      if (max > highest) {
        highest = max;
        highIndex = index;
      }
    }
    if (lowIndex >= 0 && highIndex >= 0 && lowIndex !== highIndex) {
      return [lowIndex, highIndex];
    }
    return [0, 1];
  }
  return [bestLow, bestHigh];
}

/**
 * O(m^2·d): partitions `items` into two non-empty groups that each satisfy `minEntries`.
 * Seeds come from the chosen heuristic; the remaining entries are assigned in decreasing order
 * of `|enlargement(groupA) - enlargement(groupB)|`, which is Guttman's PickNext rule. Ties go to
 * the group needing less enlargement, then the smaller area, then the smaller group.
 */
function partitionItems<U>(
  items: readonly U[],
  boundsOf: (item: U) => Bounds,
  minEntries: number,
  split: RTreeSplit,
): [U[], U[]] {
  if (split === "rstar") {
    return partitionRStar(
      items,
      boundsOf,
      boundsOf(items[0] as U).min.length,
      minEntries,
    );
  }
  const seeds =
    split === "linear"
      ? chooseLinearSeeds(items, boundsOf)
      : chooseQuadraticSeeds(items, boundsOf);
  const groups: [U[], U[]] = [
    [items[seeds[0]] as U],
    [items[seeds[1]] as U],
  ];
  const groupBounds: [Bounds, Bounds] = [
    cloneBounds(boundsOf(items[seeds[0]] as U)),
    cloneBounds(boundsOf(items[seeds[1]] as U)),
  ];
  const remaining: U[] = [];
  for (let index = 0; index < items.length; index++) {
    if (index !== seeds[0] && index !== seeds[1]) {
      remaining.push(items[index] as U);
    }
  }

  while (remaining.length > 0) {
    const slots = remaining.length;
    const needA = Math.max(0, minEntries - groups[0].length);
    const needB = Math.max(0, minEntries - groups[1].length);
    if (needA > 0 && needA === slots) {
      for (const item of remaining) {
        groups[0].push(item);
      }
      break;
    }
    if (needB > 0 && needB === slots) {
      for (const item of remaining) {
        groups[1].push(item);
      }
      break;
    }

    let chosen = 0;
    let bestDifference = Number.NEGATIVE_INFINITY;
    let chosenEnlargementA = 0;
    let chosenEnlargementB = 0;
    for (let index = 0; index < remaining.length; index++) {
      const bounds = boundsOf(remaining[index] as U);
      const enlargementA = boundsEnlargement(groupBounds[0], bounds);
      const enlargementB = boundsEnlargement(groupBounds[1], bounds);
      const difference = Math.abs(enlargementA - enlargementB);
      if (difference > bestDifference) {
        bestDifference = difference;
        chosen = index;
        chosenEnlargementA = enlargementA;
        chosenEnlargementB = enlargementB;
      }
    }

    const item = remaining.splice(chosen, 1)[0] as U;
    const bounds = boundsOf(item);
    let target: 0 | 1;
    if (chosenEnlargementA < chosenEnlargementB) {
      target = 0;
    } else if (chosenEnlargementB < chosenEnlargementA) {
      target = 1;
    } else {
      const areaA = boundsArea(groupBounds[0]);
      const areaB = boundsArea(groupBounds[1]);
      if (areaA < areaB) {
        target = 0;
      } else if (areaB < areaA) {
        target = 1;
      } else {
        target = groupIsSmaller(groups, 1) ? 1 : 0;
      }
    }
    groups[target].push(item);
    groupBounds[target] = unionOf(groupBounds[target], bounds);
  }

  return groups;
}

/**
 * O(m^2·d): splits an overfull node. The node keeps the first group and the returned sibling
 * receives the second; parent links and MBRs are updated for both.
 */
function splitNode<T>(
  node: RTreeNode<T>,
  options: ResolvedRTreeOptions,
): RTreeNode<T> {
  const sibling = new RTreeNode<T>(node.leaf, cloneBounds(node.bounds));
  sibling.parent = node.parent;

  if (node.leaf) {
    const [first, second] = partitionItems(
      node.entries,
      (entry) => entry.bounds,
      splitMinimum(options.maxEntries, options.minEntries),
      options.split,
    );
    node.entries = first;
    sibling.entries = second;
    node.children = [];
    sibling.children = [];
  } else {
    const [first, second] = partitionItems(
      node.children,
      (child) => child.bounds,
      splitMinimum(options.maxEntries, options.minEntries),
      options.split,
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
 * O(h·B + splits): inserts one existing record. The caller owns the record and has already
 * accounted for it in `size`; this routine never changes the record list or size counter.
 */
function insertRecord<T>(
  root: RTreeNode<T> | null,
  record: RTreeRecord<T>,
  options: ResolvedRTreeOptions,
): RTreeNode<T> {
  if (root === null) {
    const node = new RTreeNode<T>(true, cloneBounds(record.bounds));
    node.entries.push(record);
    return node;
  }
  const leaf = chooseNode(root, record.bounds, nodeLevel(root), 0);
  leaf.entries.push(record);
  return splitUpward(root, leaf, options);
}

/**
 * O(h·B + splits): reinserts a detached subtree whose leaves are `level` levels below it, as a
 * child of a node one level above it (Guttman's CondenseTree), so leaf depth stays uniform. A tree
 * too short to hold the subtree at its level receives the subtree's records instead.
 */
function insertSubtree<T>(
  root: RTreeNode<T> | null,
  subtree: RTreeNode<T>,
  level: number,
  options: ResolvedRTreeOptions,
): RTreeNode<T> | null {
  subtree.parent = null;
  if (root === null) {
    return subtree;
  }
  const rootLevel = nodeLevel(root);
  if (rootLevel <= level) {
    const records: RTreeRecord<T>[] = [];
    collectSubtree(subtree, records);
    let next: RTreeNode<T> = root;
    for (const record of records) {
      next = insertRecord(next, record, options);
    }
    return next;
  }
  const parent = chooseNode(root, subtree.bounds, rootLevel, level + 1);
  parent.children.push(subtree);
  subtree.parent = parent;
  return splitUpward(root, parent, options);
}

/** O(h): number of levels below `node` (zero for a leaf). */
function nodeLevel<T>(node: RTreeNode<T>): number {
  let level = 0;
  let current = node;
  while (!current.leaf) {
    current = current.children[0] as RTreeNode<T>;
    level++;
  }
  return level;
}

/**
 * O((rootLevel − level)·B·d): descends from `root` (at `rootLevel`) to a node at `level` by least
 * MBR enlargement, breaking ties by smaller area and then occupancy.
 */
function chooseNode<T>(
  root: RTreeNode<T>,
  bounds: Bounds,
  rootLevel: number,
  level: number,
): RTreeNode<T> {
  let node = root;
  for (let current = rootLevel; current > level; current--) {
    let best = 0;
    let bestEnlargement = Number.POSITIVE_INFINITY;
    let bestArea = Number.POSITIVE_INFINITY;
    let bestOccupancy = Number.POSITIVE_INFINITY;
    for (let index = 0; index < node.children.length; index++) {
      const child = node.children[index] as RTreeNode<T>;
      const enlargement = boundsEnlargement(child.bounds, bounds);
      const area = boundsArea(child.bounds);
      const count = occupancy(child);
      if (
        enlargement < bestEnlargement ||
        (enlargement === bestEnlargement && area < bestArea) ||
        (enlargement === bestEnlargement &&
          area === bestArea &&
          count < bestOccupancy)
      ) {
        best = index;
        bestEnlargement = enlargement;
        bestArea = area;
        bestOccupancy = count;
      }
    }
    node = node.children[best] as RTreeNode<T>;
  }
  return node;
}

/**
 * O(h·B + splits): refreshes the MBRs above a node that just gained an item and splits overfull
 * nodes up to the root. Returns the (possibly new) root.
 */
function splitUpward<T>(
  root: RTreeNode<T>,
  node: RTreeNode<T>,
  options: ResolvedRTreeOptions,
): RTreeNode<T> {
  refreshBoundsUp(node);
  let current: RTreeNode<T> = node;
  while (occupancy(current) > options.maxEntries) {
    const sibling = splitNode(current, options);
    const parent = current.parent;
    if (parent === null) {
      const newRoot = new RTreeNode<T>(
        false,
        unionOf(current.bounds, sibling.bounds),
      );
      newRoot.children = [current, sibling];
      current.parent = newRoot;
      sibling.parent = newRoot;
      return newRoot;
    }
    const index = parent.children.indexOf(current);
    if (index < 0) {
      parent.children.push(sibling);
    } else {
      parent.children.splice(index + 1, 0, sibling);
    }
    sibling.parent = parent;
    refreshBoundsUp(parent);
    current = parent;
  }
  return root;
}

/**
 * O(n log n): Sort-Tile-Recursive bulk load. Records are tiled into leaves with `strGroups`, and
 * every parent level tiles the level below it the same way, up to a single root.
 */
function buildPackedTree<T>(
  records: RTreeRecord<T>[],
  options: ResolvedRTreeOptions,
): RTreeNode<T> | null {
  if (records.length === 0) {
    return null;
  }
  let level: RTreeNode<T>[] = strGroups(
    records,
    options.dimensions,
    options.maxEntries,
    (record) => record.bounds,
    (record) => record.seq,
  ).map((group) => {
    const leaf = new RTreeNode<T>(true, cloneBounds((group[0] as RTreeRecord<T>).bounds));
    leaf.entries = group;
    leaf.bounds = nodeBounds(leaf) as Bounds;
    return leaf;
  });

  while (level.length > 1) {
    const position = new Map<RTreeNode<T>, number>();
    level.forEach((node, index) => position.set(node, index));
    level = strGroups(
      level,
      options.dimensions,
      options.maxEntries,
      (node) => node.bounds,
      (node) => position.get(node) as number,
    ).map((children) => {
      const parent = new RTreeNode<T>(false, cloneBounds((children[0] as RTreeNode<T>).bounds));
      parent.children = children;
      for (const child of children) {
        child.parent = parent;
      }
      parent.bounds = nodeBounds(parent) as Bounds;
      return parent;
    });
  }
  return level[0] as RTreeNode<T>;
}

/** O(h·B): finds the earliest matching record under `node`, or null. */
function findRecord<T>(
  node: RTreeNode<T>,
  target: Bounds,
  value: T | undefined,
): RTreeRecord<T> | null {
  if (!boundsIntersect(node.bounds, target)) {
    return null;
  }
  if (node.leaf) {
    let best: RTreeRecord<T> | null = null;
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
  let best: RTreeRecord<T> | null = null;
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
  node: RTreeNode<T>,
  record: RTreeRecord<T>,
): RTreeNode<T> | null {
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
  node: RTreeNode<T>,
  out: RTreeRecord<T>[],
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
 * Generic R-tree over axis-aligned boxes in `d` dimensions. Insertion chooses the child needing
 * the least MBR enlargement and splits overfull nodes with the configured heuristic; deletion
 * removes the entry, dissolves underfull nodes, and reinserts their orphaned entries. Queries
 * prune by bounding-box distance, so boxes exactly on a query boundary are never discarded.
 *
 * Logical entries are stored once regardless of box overlap. Iteration yields active values in
 * insertion order, and `validate()` checks occupancy, subtree containment, and equal leaf depth.
 */
export class RTree<T> extends ContainerBase<T> implements RTreeContract<T> {
  readonly dimensions: number;
  readonly maxEntries: number;
  readonly minEntries: number;
  readonly split: RTreeSplit;

  /** Shared entry list in insertion order; active records are the logical contents. */
  protected entries: RTreeRecord<T>[] = [];
  protected root: RTreeNode<T> | null = null;
  private readonly options: ResolvedRTreeOptions;
  private _nextSeq = 0;

  /** O(1): resolves and validates node capacities and the split heuristic. */
  constructor(options: RTreeOptions) {
    super();
    this.options = resolveRTreeOptions(options, this.constructor.name);
    this.dimensions = this.options.dimensions;
    this.maxEntries = this.options.maxEntries;
    this.minEntries = this.options.minEntries;
    this.split = this.options.split;
  }

  /** O(n log n): validates a serialized tree and rebuilds it by insertion. */
  static deserialize<T>(
    json: unknown,
    options?: Partial<RTreeOptions>,
  ): RTree<T> {
    const payload = readRTreePayload<T>(json, "RTree");
    const resolved = resolveRTreeDeserializeOptions(
      payload,
      options,
      "RTree",
    );
    const tree = new RTree<T>(resolved);
    for (const [bounds, value] of payload.entries) {
      tree.insert(bounds, value);
    }
    return tree;
  }

  /** O(h): number of node levels; zero when empty and one for a root leaf. */
  get height(): number {
    if (this.root === null) {
      return 0;
    }
    let height = 0;
    let node: RTreeNode<T> | null = this.root;
    while (node !== null) {
      height++;
      node = node.leaf ? null : (node.children[0] as RTreeNode<T>);
    }
    return height;
  }

  /** O(h·B + splits): inserts one box/value pair, splitting overfull nodes. */
  insert(bounds: Bounds, value: T): void {
    const box = validateBounds(bounds, this.dimensions);
    assertDefined(value, "value");
    const record: RTreeRecord<T> = {
      bounds: box,
      value,
      seq: this._nextSeq++,
      active: true,
    };
    this.entries.push(record);
    this._size++;
    this.root = insertRecord(this.root, record, this.options);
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

  /** O(h + k log k) typical: values whose boxes intersect the closed query box, in insertion order. */
  search(bounds: Bounds): T[] {
    const query = validateBounds(bounds, this.dimensions);
    const found: RTreeRecord<T>[] = [];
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
    return serializeRecord("RTree", {
      dimensions: this.dimensions,
      maxEntries: this.maxEntries,
      minEntries: this.minEntries,
      split: this.split,
      entries,
    });
  }

  /** O(n): checks records, occupancy, subtree containment, and equal leaf depth. */
  override validate(): true | string {
    let active = 0;
    let previousSeq = -1;
    for (const record of this.entries) {
      if (
        !Number.isInteger(record.seq) ||
        record.seq <= previousSeq ||
        record.seq >= this._nextSeq
      ) {
        return "entries are not in strictly increasing insertion order";
      }
      previousSeq = record.seq;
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
      return this.root === null ? true : "r-tree root is not empty";
    }
    if (this.root === null) {
      return "r-tree root is missing";
    }

    const seen = new Set<RTreeRecord<T>>();
    const inspection = this.validateNode(this.root, null, 0, seen);
    if (typeof inspection === "string") {
      return inspection;
    }
    if (inspection.count !== this._size) {
      return `r-tree has ${inspection.count} records but size is ${this._size}`;
    }
    for (const record of this.entries) {
      if (record.active && !seen.has(record)) {
        return "an active entry is missing from the tree";
      }
    }
    return true;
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
   * O(h·(m·h·B + splits)): walks from a leaf to the root and detaches every underfull node. As in
   * Guttman's CondenseTree, the entries of a detached leaf are reinserted as records and the
   * children of a detached internal node are reinserted as whole subtrees at their own level, so
   * one deletion reinserts fewer than `m` items per level instead of every record below. A unary
   * root collapses afterwards, keeping the height minimal.
   */
  private condense(leaf: RTreeNode<T>): void {
    const orphanRecords: RTreeRecord<T>[] = [];
    const orphanNodes: Array<{ node: RTreeNode<T>; level: number }> = [];
    let node: RTreeNode<T> | null = leaf;
    let level = 0;
    while (node !== null && node.parent !== null) {
      const parent: RTreeNode<T> = node.parent;
      const count = occupancy(node);
      if (count === 0 || count < this.minEntries) {
        const index = parent.children.indexOf(node);
        if (index >= 0) {
          parent.children.splice(index, 1);
        }
        if (node.leaf) {
          for (const entry of node.entries) {
            if (entry.active) {
              orphanRecords.push(entry);
            }
          }
        } else {
          for (const child of node.children) {
            orphanNodes.push({ node: child, level: level - 1 });
          }
        }
        node.parent = null;
      } else {
        const bounds = nodeBounds(node);
        if (bounds !== null) {
          node.bounds = bounds;
        }
      }
      node = parent;
      level++;
    }

    if (this.root !== null) {
      while (
        !this.root.leaf &&
        this.root.children.length === 1
      ) {
        const child = this.root.children[0] as RTreeNode<T>;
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

    // Highest subtrees first, so lower orphans can land beneath them.
    for (let index = orphanNodes.length - 1; index >= 0; index--) {
      const orphan = orphanNodes[index] as { node: RTreeNode<T>; level: number };
      this.root = insertSubtree(this.root, orphan.node, orphan.level, this.options);
    }
    for (const record of orphanRecords) {
      this.root = insertRecord(this.root, record, this.options);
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
    node: RTreeNode<T>,
    query: Bounds,
    found: RTreeRecord<T>[],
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
    node: RTreeNode<T>,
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
    order.sort(
      (a, b) => a.distance - b.distance || a.index - b.index,
    );
    for (const item of order) {
      this.nearestNode(item.child, point, collector);
    }
  }

  private rangeNode(
    node: RTreeNode<T>,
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
    node: RTreeNode<T>,
    parent: RTreeNode<T> | null,
    depth: number,
    seen: Set<RTreeRecord<T>>,
  ): { count: number; leafDepth: number } | string {
    if (node.parent !== parent) {
      return "r-tree node has a broken parent link";
    }
    try {
      validateBounds(node.bounds, this.dimensions);
    } catch {
      return "r-tree node has invalid bounds";
    }

    if (node.leaf) {
      if (node.children.length !== 0) {
        return "r-tree leaf has children";
      }
      if (node.entries.length === 0) {
        return "r-tree leaf is empty";
      }
      if (node.entries.length > this.maxEntries) {
        return "r-tree leaf exceeds maxEntries";
      }
      if (parent !== null && node.entries.length < this.minEntries) {
        return "r-tree leaf is underfull";
      }
      let bounds: Bounds | null = null;
      for (const entry of node.entries) {
        if (!entry.active) {
          return "r-tree leaf contains an inactive entry";
        }
        if (seen.has(entry)) {
          return "r-tree stores an entry more than once";
        }
        seen.add(entry);
        try {
          validateBounds(entry.bounds, this.dimensions);
        } catch {
          return "r-tree entry has invalid bounds";
        }
        bounds =
          bounds === null
            ? cloneBounds(entry.bounds)
            : unionOf(bounds, entry.bounds);
      }
      if (bounds === null || !boundsEqual(bounds, node.bounds)) {
        return "r-tree leaf bounds do not cover exactly its entries";
      }
      return { count: node.entries.length, leafDepth: depth };
    }

    if (node.entries.length !== 0) {
      return "r-tree internal node holds entries";
    }
    if (node.children.length === 0) {
      return "r-tree internal node has no children";
    }
    if (node.children.length > this.maxEntries) {
      return "r-tree internal node exceeds maxEntries";
    }
    if (parent !== null && node.children.length < this.minEntries) {
      return "r-tree internal node is underfull";
    }

    let bounds: Bounds | null = null;
    let count = 0;
    let leafDepth: number | null = null;
    for (const child of node.children) {
      const result = this.validateNode(child, node, depth + 1, seen);
      if (typeof result === "string") {
        return result;
      }
      if (leafDepth === null) {
        leafDepth = result.leafDepth;
      } else if (leafDepth !== result.leafDepth) {
        return "r-tree leaves are at different depths";
      }
      count += result.count;
      bounds =
        bounds === null
          ? cloneBounds(child.bounds)
          : unionOf(bounds, child.bounds);
    }
    if (bounds === null || !boundsEqual(bounds, node.bounds)) {
      return "r-tree internal bounds do not cover exactly its children";
    }
    return { count, leafDepth: leafDepth ?? depth };
  }
}
