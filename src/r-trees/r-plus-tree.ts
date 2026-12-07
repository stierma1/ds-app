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
  boundsIntersectionArea,
  boundsMargin,
  resolveRPlusTreeOptions,
  unionBounds,
} from "./geometry.ts";
import type { ResolvedRTreeCapacity } from "./geometry.ts";
import {
  readRPlusTreePayload,
  resolveRPlusTreeDeserializeOptions,
} from "./serialization.ts";
import type {
  RPlusTree as RPlusTreeContract,
  RPlusTreeOptions,
} from "./types.ts";

/** One logical entry; every physical copy in the tree references the same record object. */
interface RPlusRecord<T> {
  bounds: Bounds;
  value: T;
  seq: number;
  active: boolean;
}

/** One R+-tree node. Leaves hold records; internal nodes hold children. */
class RPlusNode<T> {
  bounds: Bounds;
  leaf: boolean;
  entries: RPlusRecord<T>[] = [];
  children: RPlusNode<T>[] = [];
  parent: RPlusNode<T> | null = null;

  constructor(leaf: boolean, bounds: Bounds) {
    this.leaf = leaf;
    this.bounds = bounds;
  }
}

/** O(d): a fresh copy of a box so node bounds never alias a stored entry. */
function cloneBounds(bounds: Bounds): Bounds {
  return { min: [...bounds.min], max: [...bounds.max] };
}

/** O(1): entries in a leaf or children in an internal node. */
function occupancy<T>(node: RPlusNode<T>): number {
  return node.leaf ? node.entries.length : node.children.length;
}

/** O(d·n): exact MBR of a node's entries or children, or null when it is empty. */
function nodeBounds<T>(node: RPlusNode<T>): Bounds | null {
  const items: ReadonlyArray<Bounds> = node.leaf
    ? node.entries.map((entry) => entry.bounds)
    : node.children.map((child) => child.bounds);
  if (items.length === 0) {
    return null;
  }
  let bounds = cloneBounds(items[0] as Bounds);
  for (let index = 1; index < items.length; index++) {
    bounds = unionBounds(bounds, items[index] as Bounds);
  }
  return bounds;
}

/** One decorated item while choosing an R+-tree split. */
interface SplitItem<U> {
  item: U;
  index: number;
  low: number;
  high: number;
  center: number;
}

/** A candidate partition and the score used to choose among them. */
interface SplitCandidate<U> {
  first: U[];
  second: U[];
  overlap: number;
  area: number;
  margin: number;
  imbalance: number;
  axis: number;
  mode: number;
  position: number;
}

/** O(1): true when `candidate` is a better R+-tree split than `best`. */
function betterSplit<U>(
  candidate: SplitCandidate<U>,
  best: SplitCandidate<U> | null,
): boolean {
  if (best === null) {
    return true;
  }
  if (candidate.overlap !== best.overlap) {
    return candidate.overlap < best.overlap;
  }
  if (candidate.area !== best.area) {
    return candidate.area < best.area;
  }
  if (candidate.margin !== best.margin) {
    return candidate.margin < best.margin;
  }
  if (candidate.imbalance !== best.imbalance) {
    return candidate.imbalance < best.imbalance;
  }
  if (candidate.axis !== best.axis) {
    return candidate.axis < best.axis;
  }
  if (candidate.mode !== best.mode) {
    return candidate.mode < best.mode;
  }
  return candidate.position < best.position;
}

/** O(m): MBR of one split group. */
function groupBounds<U>(
  items: readonly U[],
  boundsOf: (item: U) => Bounds,
): Bounds {
  let bounds = cloneBounds(boundsOf(items[0] as U));
  for (let index = 1; index < items.length; index++) {
    bounds = unionBounds(bounds, boundsOf(items[index] as U));
  }
  return bounds;
}

/**
 * O(m²·d²): partitions an overfull node into two non-empty groups that each respect `minEntries`.
 * Every axis is considered in lower-corner, upper-corner, and center order; the candidate with the
 * least overlap between the two group MBRs wins, with total area, perimeter, balance, axis, and
 * position as deterministic tie-breakers. Overlap is unavoidable for coincident or nested boxes,
 * so it is minimized rather than treated as an error.
 */
function partitionItems<U>(
  items: readonly U[],
  boundsOf: (item: U) => Bounds,
  minEntries: number,
  maxEntries: number,
): [U[], U[]] {
  const dimensions = boundsOf(items[0] as U).min.length;
  const firstPosition = Math.max(minEntries, items.length - maxEntries);
  const lastPosition = Math.min(maxEntries, items.length - minEntries);
  let best: SplitCandidate<U> | null = null;

  for (let axis = 0; axis < dimensions; axis++) {
    const decorated: SplitItem<U>[] = items.map((item, index) => {
      const bounds = boundsOf(item);
      const low = bounds.min[axis] as number;
      const high = bounds.max[axis] as number;
      return { item, index, low, high, center: (low + high) / 2 };
    });

    for (let mode = 0; mode < 3; mode++) {
      decorated.sort((a, b) => {
        const aValue = mode === 0 ? a.low : mode === 1 ? a.high : a.center;
        const bValue = mode === 0 ? b.low : mode === 1 ? b.high : b.center;
        return aValue - bValue || a.index - b.index;
      });

      for (
        let position = firstPosition;
        position <= lastPosition;
        position++
      ) {
        const firstItems = decorated.slice(0, position).map((entry) => entry.item);
        const secondItems = decorated
          .slice(position)
          .map((entry) => entry.item);
        const firstBounds = groupBounds(firstItems, boundsOf);
        const secondBounds = groupBounds(secondItems, boundsOf);
        const candidate: SplitCandidate<U> = {
          first: firstItems,
          second: secondItems,
          overlap: boundsIntersectionArea(firstBounds, secondBounds),
          area: boundsArea(firstBounds) + boundsArea(secondBounds),
          margin: boundsMargin(firstBounds) + boundsMargin(secondBounds),
          imbalance: Math.abs(position - (items.length - position)),
          axis,
          mode,
          position,
        };
        if (betterSplit(candidate, best)) {
          best = candidate;
        }
      }
    }
  }

  if (best === null) {
    // Defensive fallback; option validation guarantees at least one feasible split.
    const half = Math.max(1, Math.floor(items.length / 2));
    return [items.slice(0, half), items.slice(half)];
  }
  return [best.first, best.second];
}

/** O(m²·d²): splits an overfull node and returns the new sibling. */
function splitNode<T>(
  node: RPlusNode<T>,
  options: ResolvedRTreeCapacity,
): RPlusNode<T> {
  const sibling = new RPlusNode<T>(node.leaf, cloneBounds(node.bounds));
  sibling.parent = node.parent;

  if (node.leaf) {
    const [first, second] = partitionItems(
      node.entries,
      (entry) => entry.bounds,
      options.minEntries,
      options.maxEntries,
    );
    node.entries = first;
    sibling.entries = second;
    node.children = [];
    sibling.children = [];
  } else {
    const [first, second] = partitionItems(
      node.children,
      (child) => child.bounds,
      options.minEntries,
      options.maxEntries,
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

/** O(h·B + splits): inserts a copy of `record` below `node` and returns a split sibling, if any. */
function insertIntoSubtree<T>(
  node: RPlusNode<T>,
  record: RPlusRecord<T>,
  options: ResolvedRTreeCapacity,
): RPlusNode<T> | null {
  if (node.leaf) {
    if (!node.entries.includes(record)) {
      node.entries.push(record);
    }
    const bounds = nodeBounds(node);
    if (bounds !== null) {
      node.bounds = bounds;
    }
    if (node.entries.length <= options.maxEntries) {
      return null;
    }
    return splitNode(node, options);
  }

  const intersecting: RPlusNode<T>[] = [];
  for (const child of node.children) {
    if (intersects(child.bounds, record.bounds)) {
      intersecting.push(child);
    }
  }

  const childrenAreLeaves = node.children[0]?.leaf === true;
  let targets: RPlusNode<T>[];
  if (childrenAreLeaves && intersecting.length > 1) {
    // Duplicate across the overlapping leaves. Above the leaf level insert along one path so a
    // record that spans many ancestor MBRs cannot multiply exponentially as the tree grows.
    targets = intersecting;
  } else {
    const candidates = intersecting.length > 0 ? intersecting : node.children;
    let best = candidates[0] as RPlusNode<T>;
    let bestEnlargement = Number.POSITIVE_INFINITY;
    let bestArea = Number.POSITIVE_INFINITY;
    let bestOccupancy = Number.POSITIVE_INFINITY;
    for (const child of candidates) {
      const enlargement =
        boundsArea(unionBounds(child.bounds, record.bounds)) -
        boundsArea(child.bounds);
      const area = boundsArea(child.bounds);
      const count = occupancy(child);
      if (
        enlargement < bestEnlargement ||
        (enlargement === bestEnlargement && area < bestArea) ||
        (enlargement === bestEnlargement &&
          area === bestArea &&
          count < bestOccupancy)
      ) {
        best = child;
        bestEnlargement = enlargement;
        bestArea = area;
        bestOccupancy = count;
      }
    }
    targets = [best];
  }

  const additions: Array<{ target: RPlusNode<T>; sibling: RPlusNode<T> }> = [];
  for (const target of targets) {
    const sibling = insertIntoSubtree(target, record, options);
    if (sibling !== null) {
      additions.push({ target, sibling });
    }
  }
  for (const { target, sibling } of additions) {
    const index = node.children.indexOf(target);
    if (index < 0) {
      node.children.push(sibling);
    } else {
      node.children.splice(index + 1, 0, sibling);
    }
  }

  const bounds = nodeBounds(node);
  if (bounds !== null) {
    node.bounds = bounds;
  }
  if (node.children.length <= options.maxEntries) {
    return null;
  }
  return splitNode(node, options);
}

/** O(h + copies): inserts one logical record, duplicating it into every matching leaf. */
function insertRecord<T>(
  root: RPlusNode<T> | null,
  record: RPlusRecord<T>,
  options: ResolvedRTreeCapacity,
): RPlusNode<T> {
  if (root === null) {
    const node = new RPlusNode<T>(true, cloneBounds(record.bounds));
    node.entries.push(record);
    return node;
  }

  const sibling = insertIntoSubtree(root, record, options);
  if (sibling === null) {
    return root;
  }
  const newRoot = new RPlusNode<T>(
    false,
    unionBounds(root.bounds, sibling.bounds),
  );
  newRoot.children = [root, sibling];
  root.parent = newRoot;
  sibling.parent = newRoot;
  return newRoot;
}

/** O(d): closed-box intersection predicate. */
function intersects(a: Bounds, b: Bounds): boolean {
  for (let axis = 0; axis < a.min.length; axis++) {
    if (
      (a.max[axis] as number) < (b.min[axis] as number) ||
      (a.min[axis] as number) > (b.max[axis] as number)
    ) {
      return false;
    }
  }
  return true;
}

/** O(h + copies): removes every physical copy of `record` and reports the touched leaves. */
function removeCopies<T>(
  node: RPlusNode<T>,
  record: RPlusRecord<T>,
  leaves: RPlusNode<T>[],
): void {
  if (node.leaf) {
    let removed = false;
    for (let index = node.entries.length - 1; index >= 0; index--) {
      if (node.entries[index] === record) {
        node.entries.splice(index, 1);
        removed = true;
      }
    }
    if (removed) {
      leaves.push(node);
    }
    return;
  }
  for (const child of node.children) {
    if (intersects(child.bounds, record.bounds)) {
      removeCopies(child, record, leaves);
    }
  }
}

/** O(n): collects the unique logical records in a detached subtree. */
function collectSubtree<T>(
  node: RPlusNode<T>,
  out: Set<RPlusRecord<T>>,
): void {
  if (node.leaf) {
    for (const entry of node.entries) {
      out.add(entry);
    }
    return;
  }
  for (const child of node.children) {
    collectSubtree(child, out);
  }
}

/**
 * O(h·B + orphaned·h): repairs underfull nodes reachable from the affected leaves. Every detached
 * subtree contributes its unique active records to a single orphan set, which is reinserted after
 * all detachments so records are never lost or reinserted twice.
 */
function condense<T>(
  root: RPlusNode<T>,
  leaves: readonly RPlusNode<T>[],
  options: ResolvedRTreeCapacity,
): RPlusNode<T> | null {
  const detached = new Set<RPlusNode<T>>();
  const orphans = new Set<RPlusRecord<T>>();

  for (const leaf of leaves) {
    let node: RPlusNode<T> | null = leaf;
    while (node !== null && node.parent !== null) {
      if (detached.has(node) || detached.has(node.parent)) {
        break;
      }
      const parent: RPlusNode<T> = node.parent;
      if (occupancy(node) < options.minEntries) {
        const index = parent.children.indexOf(node);
        if (index >= 0) {
          parent.children.splice(index, 1);
        }
        collectSubtree(node, orphans);
        node.parent = null;
        detached.add(node);
      } else {
        const bounds = nodeBounds(node);
        if (bounds !== null) {
          node.bounds = bounds;
        }
      }
      node = parent;
    }
  }

  let newRoot: RPlusNode<T> | null = root;
  while (newRoot !== null && !newRoot.leaf && newRoot.children.length === 1) {
    const child = newRoot.children[0] as RPlusNode<T>;
    newRoot = child;
    child.parent = null;
  }
  if (
    newRoot !== null &&
    ((newRoot.leaf && newRoot.entries.length === 0) ||
      (!newRoot.leaf && newRoot.children.length === 0))
  ) {
    newRoot = null;
  }
  if (newRoot !== null) {
    const bounds = nodeBounds(newRoot);
    if (bounds !== null) {
      newRoot.bounds = bounds;
    }
  }

  const pending = [...orphans]
    .filter((record) => record.active)
    .sort((a, b) => a.seq - b.seq);
  for (const record of pending) {
    newRoot = insertRecord(newRoot, record, options);
  }
  return newRoot;
}

/**
 * R+-tree over axis-aligned boxes in `d` dimensions. Insertion descends into every child whose MBR
 * intersects the new box and duplicates the logical entry into each matching leaf; when no child
 * MBR intersects it, the child needing the least MBR enlargement is used. Overfull nodes split at
 * the axis and ordering that minimize overlap between the two new MBRs while respecting
 * `minEntries`. Deletion removes every physical copy, dissolves underfull nodes, and reinserts their
 * orphaned records.
 *
 * Logical entries are stored once in the shared insertion-order list and once per matching leaf.
 * Iteration, `size`, and serialization therefore count each logical entry once. Queries deduplicate
 * physical copies by record identity, and results keep insertion-order ties.
 */
export class RPlusTree<T>
  extends ContainerBase<T>
  implements RPlusTreeContract<T>
{
  readonly dimensions: number;
  readonly maxEntries: number;
  readonly minEntries: number;

  /** Shared logical entries in insertion order; physical node copies reference these records. */
  protected entries: RPlusRecord<T>[] = [];
  protected root: RPlusNode<T> | null = null;
  private readonly options: ResolvedRTreeCapacity;
  private _nextSeq = 0;

  /** O(1): resolves and validates node capacities. */
  constructor(options: RPlusTreeOptions) {
    super();
    this.options = resolveRPlusTreeOptions(options, this.constructor.name);
    this.dimensions = this.options.dimensions;
    this.maxEntries = this.options.maxEntries;
    this.minEntries = this.options.minEntries;
  }

  /** O(n log n): validates a serialized tree and rebuilds it by R+-tree insertion. */
  static deserialize<T>(
    json: unknown,
    options?: Partial<RPlusTreeOptions>,
  ): RPlusTree<T> {
    const payload = readRPlusTreePayload<T>(json, "RPlusTree");
    const resolved = resolveRPlusTreeDeserializeOptions(
      payload,
      options,
      "RPlusTree",
    );
    const tree = new RPlusTree<T>(resolved);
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
    let node: RPlusNode<T> | null = this.root;
    while (node !== null) {
      height++;
      node = node.leaf ? null : (node.children[0] as RPlusNode<T>);
    }
    return height;
  }

  /** O(h·B + splits): inserts one logical box/value pair, duplicating it across matching leaves. */
  insert(bounds: Bounds, value: T): void {
    const box = validateBounds(bounds, this.dimensions);
    assertDefined(value, "value");
    const record: RPlusRecord<T> = {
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
   * O(n + reinserted·h): removes the earliest logical entry with exactly `bounds` (and `value`
   * when supplied), deleting every physical copy before repairing underfull nodes.
   */
  delete(bounds: Bounds, value?: T): boolean {
    const target = validateBounds(bounds, this.dimensions);
    if (this.root === null || this._size === 0) {
      return false;
    }
    let record: RPlusRecord<T> | null = null;
    for (const entry of this.entries) {
      if (
        entry.active &&
        sameBounds(entry.bounds, target) &&
        (value === undefined || entry.value === value)
      ) {
        record = entry;
        break;
      }
    }
    if (record === null) {
      return false;
    }

    const leaves: RPlusNode<T>[] = [];
    removeCopies(this.root, record, leaves);
    record.active = false;
    this._size--;
    if (this._size === 0) {
      this.root = null;
      this.entries = [];
      this._nextSeq = 0;
      this.touch();
      return true;
    }
    if (leaves.length === 0) {
      this.rebuildFromActive();
    } else {
      this.root = condense(this.root, leaves, this.options);
    }
    this.compactRecords();
    this.touch();
    return true;
  }

  /** O(n): discards every logical entry and physical copy. */
  override clear(): void {
    this.root = null;
    this.entries = [];
    this._size = 0;
    this._nextSeq = 0;
    this.touch();
  }

  /** O(n): active values in insertion order, one per logical entry. */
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

  /** O(n·h·B): replaces the contents by inserting logical entries in the given order. */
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

  /** O(n·k): distinct values whose boxes intersect the closed query box, in insertion order. */
  search(bounds: Bounds): T[] {
    const query = validateBounds(bounds, this.dimensions);
    const found = new Set<RPlusRecord<T>>();
    if (this.root !== null) {
      this.searchNode(this.root, query, found);
    }
    return [...found]
      .sort((a, b) => a.seq - b.seq)
      .map((record) => record.value);
  }

  /** Up to `k` distinct entries nearest to `point`, measured to each entry's box. */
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
    this.nearestNode(this.root, query, collector, new Set());
    return collector.results().map((candidate) => ({
      value: candidate.value,
      distance: candidate.distance,
    }));
  }

  /** Every distinct entry whose box is within the closed Euclidean radius of `point`. */
  range(point: Point, radius: number): NearestResult<T>[] {
    const query = validatePoint(point, this.dimensions);
    const limit = validateRadius(radius);
    if (this.root === null || this._size === 0) {
      return [];
    }
    const found: DistanceCandidate<T>[] = [];
    this.rangeNode(this.root, query, limit, found, new Set());
    return sortCandidates(found).map((candidate) => ({
      value: candidate.value,
      distance: candidate.distance,
    }));
  }

  /** O(n): serializes capacities and the logical entries in insertion order. */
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
    return serializeRecord("RPlusTree", {
      dimensions: this.dimensions,
      maxEntries: this.maxEntries,
      minEntries: this.minEntries,
      entries,
    });
  }

  /** O(n): checks records, occupancy, exact MBRs, equal leaf depth, and reachability. */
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
      return this.root === null ? true : "r+-tree root is not empty";
    }
    if (this.root === null) {
      return "r+-tree root is missing";
    }

    const reachable = new Set<RPlusRecord<T>>();
    const inspection = this.validateNode(this.root, null, 0, reachable);
    if (typeof inspection === "string") {
      return inspection;
    }
    if (reachable.size !== this._size) {
      return `r+-tree reaches ${reachable.size} distinct records but size is ${this._size}`;
    }
    for (const record of this.entries) {
      if (record.active && !reachable.has(record)) {
        return "an active entry is missing from the tree";
      }
    }
    return true;
  }

  /** O(n·h·B): replaces the records and rebuilds by insertion. */
  private replaceContents(entries: Array<[Bounds, T]>): void {
    this.entries = entries.map(([bounds, value], seq) => ({
      bounds,
      value,
      seq,
      active: true,
    }));
    this._size = this.entries.length;
    this._nextSeq = this.entries.length;
    this.root = null;
    for (const record of this.entries) {
      this.root = insertRecord(this.root, record, this.options);
    }
  }

  /** O(n·h·B): rebuilds from the active records after an unexpected structure mismatch. */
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
    this.root = null;
    for (const record of this.entries) {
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
    node: RPlusNode<T>,
    query: Bounds,
    found: Set<RPlusRecord<T>>,
  ): void {
    if (!intersects(node.bounds, query)) {
      return;
    }
    if (node.leaf) {
      for (const entry of node.entries) {
        if (entry.active && intersects(entry.bounds, query)) {
          found.add(entry);
        }
      }
      return;
    }
    for (const child of node.children) {
      this.searchNode(child, query, found);
    }
  }

  private nearestNode(
    node: RPlusNode<T>,
    point: Point,
    collector: NearestCollector<T>,
    seen: Set<RPlusRecord<T>>,
  ): void {
    const nodeDistance = boxDistance(point, node.bounds);
    if (
      collector.full &&
      nodeDistance >
        collector.threshold + pruneTolerance(nodeDistance, collector.threshold)
    ) {
      return;
    }
    if (node.leaf) {
      for (const entry of node.entries) {
        if (!entry.active || seen.has(entry)) {
          continue;
        }
        seen.add(entry);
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
      this.nearestNode(item.child, point, collector, seen);
    }
  }

  private rangeNode(
    node: RPlusNode<T>,
    point: Point,
    radius: number,
    found: DistanceCandidate<T>[],
    seen: Set<RPlusRecord<T>>,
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
        if (!entry.active || seen.has(entry)) {
          continue;
        }
        const distance = boxDistance(point, entry.bounds);
        if (withinRadius(distance, radius)) {
          seen.add(entry);
          found.push({ value: entry.value, distance, seq: entry.seq });
        }
      }
      return;
    }
    for (const child of node.children) {
      this.rangeNode(child, point, radius, found, seen);
    }
  }

  private validateNode(
    node: RPlusNode<T>,
    parent: RPlusNode<T> | null,
    depth: number,
    reachable: Set<RPlusRecord<T>>,
  ): { leafDepth: number } | string {
    if (node.parent !== parent) {
      return "r+-tree node has a broken parent link";
    }
    try {
      validateBounds(node.bounds, this.dimensions);
    } catch {
      return "r+-tree node has invalid bounds";
    }

    if (node.leaf) {
      if (node.children.length !== 0) {
        return "r+-tree leaf has children";
      }
      if (node.entries.length === 0) {
        return "r+-tree leaf is empty";
      }
      if (node.entries.length > this.maxEntries) {
        return "r+-tree leaf exceeds maxEntries";
      }
      if (parent !== null && node.entries.length < this.minEntries) {
        return "r+-tree leaf is underfull";
      }
      const local = new Set<RPlusRecord<T>>();
      let bounds: Bounds | null = null;
      for (const entry of node.entries) {
        if (!entry.active) {
          return "r+-tree leaf contains an inactive entry";
        }
        if (local.has(entry)) {
          return "r+-tree leaf stores an entry more than once";
        }
        local.add(entry);
        reachable.add(entry);
        try {
          validateBounds(entry.bounds, this.dimensions);
        } catch {
          return "r+-tree entry has invalid bounds";
        }
        bounds =
          bounds === null
            ? cloneBounds(entry.bounds)
            : unionBounds(bounds, entry.bounds);
      }
      if (bounds === null || !sameBounds(bounds, node.bounds)) {
        return "r+-tree leaf bounds do not cover exactly its entries";
      }
      return { leafDepth: depth };
    }

    if (node.entries.length !== 0) {
      return "r+-tree internal node holds entries";
    }
    if (node.children.length === 0) {
      return "r+-tree internal node has no children";
    }
    if (node.children.length > this.maxEntries) {
      return "r+-tree internal node exceeds maxEntries";
    }
    if (parent !== null && node.children.length < this.minEntries) {
      return "r+-tree internal node is underfull";
    }

    let bounds: Bounds | null = null;
    let leafDepth: number | null = null;
    for (const child of node.children) {
      const result = this.validateNode(child, node, depth + 1, reachable);
      if (typeof result === "string") {
        return result;
      }
      if (leafDepth === null) {
        leafDepth = result.leafDepth;
      } else if (leafDepth !== result.leafDepth) {
        return "r+-tree leaves are at different depths";
      }
      bounds =
        bounds === null
          ? cloneBounds(child.bounds)
          : unionBounds(bounds, child.bounds);
    }
    if (bounds === null || !sameBounds(bounds, node.bounds)) {
      return "r+-tree internal bounds do not cover exactly its children";
    }
    return { leafDepth: leafDepth ?? depth };
  }
}

/** O(d): true when two boxes have identical corners. */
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
