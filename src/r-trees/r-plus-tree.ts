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
  boundsEqual,
  boundsIntersect,
  resolveRPlusTreeOptions,
  strGroups,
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

/**
 * Largest share of a leaf's boxes a leaf cut may copy to both sides. Heavily overlapping boxes can
 * otherwise be sliced over and over, each slice copying the whole cluster, which makes space grow
 * quadratically; a leaf with no cheaper cut stays oversized instead.
 */
const MAX_CUT_DUPLICATION = 0.25;

/** Deletions tolerated between reorganizations, before the proportional threshold applies. */
const MIN_REORGANIZE_DELETIONS = 32;

/** One logical entry; every physical copy in the tree references the same record object. */
interface RPlusRecord<T> {
  bounds: Bounds;
  value: T;
  seq: number;
  active: boolean;
}

/**
 * One R+-tree node. `region` is the closed cell of space the node owns (the root owns all of
 * space, so its region is infinite); sibling regions tile their parent's region without interior
 * overlap. `bounds` is the exact MBR of the node's contents clipped to its region, or null when the
 * node holds nothing; it is what queries prune by.
 */
class RPlusNode<T> {
  region: Bounds;
  bounds: Bounds | null = null;
  leaf: boolean;
  entries: RPlusRecord<T>[] = [];
  children: RPlusNode<T>[] = [];

  constructor(leaf: boolean, region: Bounds) {
    this.leaf = leaf;
    this.region = region;
  }
}

/** O(d): the region covering all of space. */
function universe(dimensions: number): Bounds {
  return {
    min: new Array<number>(dimensions).fill(Number.NEGATIVE_INFINITY),
    max: new Array<number>(dimensions).fill(Number.POSITIVE_INFINITY),
  };
}

/** O(d): the two closed halves of `region` on either side of the plane `x[axis] = cut`. */
function cutRegion(region: Bounds, axis: number, cut: number): [Bounds, Bounds] {
  const leftMax = [...region.max];
  const rightMin = [...region.min];
  leftMax[axis] = cut;
  rightMin[axis] = cut;
  return [
    { min: [...region.min], max: leftMax },
    { min: rightMin, max: [...region.max] },
  ];
}

/** O(d): intersection of a box with a region it intersects. */
function clip(box: Bounds, region: Bounds): Bounds {
  const min = new Array<number>(box.min.length);
  const max = new Array<number>(box.min.length);
  for (let axis = 0; axis < box.min.length; axis++) {
    min[axis] = Math.max(box.min[axis] as number, region.min[axis] as number);
    max[axis] = Math.min(box.max[axis] as number, region.max[axis] as number);
  }
  return { min, max };
}

/** O(B·d): exact clipped MBR of a node's contents, or null when it holds nothing. */
function contentBounds<T>(node: RPlusNode<T>): Bounds | null {
  let bounds: Bounds | null = null;
  if (node.leaf) {
    for (const entry of node.entries) {
      const part = clip(entry.bounds, node.region);
      bounds = bounds === null ? part : unionBounds(bounds, part);
    }
    return bounds;
  }
  for (const child of node.children) {
    if (child.bounds !== null) {
      bounds = bounds === null
        ? { min: [...child.bounds.min], max: [...child.bounds.max] }
        : unionBounds(bounds, child.bounds);
    }
  }
  return bounds;
}

/**
 * O(m·d): true when every box in `boxes` contains one common point. By Helly's theorem for boxes
 * this holds exactly when the largest lower corner is at most the smallest upper corner on every
 * axis. Such a set cannot be separated by any cut, so it is kept as one oversized leaf.
 */
function shareCommonPoint(boxes: readonly Bounds[]): boolean {
  const dimensions = (boxes[0] as Bounds).min.length;
  for (let axis = 0; axis < dimensions; axis++) {
    let largestMin = Number.NEGATIVE_INFINITY;
    let smallestMax = Number.POSITIVE_INFINITY;
    for (const box of boxes) {
      largestMin = Math.max(largestMin, box.min[axis] as number);
      smallestMax = Math.min(smallestMax, box.max[axis] as number);
    }
    if (largestMin > smallestMax) {
      return false;
    }
  }
  return true;
}

/**
 * O(1): a value halfway between `low < high`. The plain `low + (high - low) / 2` overflows when the
 * difference exceeds the largest double (e.g. -1e308 and 1e308), so the halves are summed instead
 * in that case. The result may equal an endpoint only when no double lies strictly between them.
 */
function midpoint(low: number, high: number): number {
  const difference = high - low;
  return Number.isFinite(difference) ? low + difference / 2 : low / 2 + high / 2;
}

/** A candidate cut and its score; smaller scores are better. */
interface Cut {
  axis: number;
  value: number;
  overfull: number;
  duplicates: number;
  imbalance: number;
}

/** O(1): true when `candidate` is a better cut than `best`. */
function betterCut(candidate: Cut, best: Cut | null): boolean {
  if (best === null) {
    return true;
  }
  if (candidate.overfull !== best.overfull) {
    return candidate.overfull < best.overfull;
  }
  if (candidate.duplicates !== best.duplicates) {
    return candidate.duplicates < best.duplicates;
  }
  return candidate.imbalance < best.imbalance;
}

/**
 * O(d·m log m): the best plane separating the boxes of an overfull leaf. Cuts lie strictly between
 * two consecutive distinct box coordinates, so no box merely touches the plane; a box crossing it
 * is copied to both sides. A cut is legal only when both sides lose at least one box and it copies
 * at most `MAX_CUT_DUPLICATION` of the boxes. Preference: both sides fit in `B`, then fewest
 * copies, then balance, then the lower axis and coordinate. Returns null when no cut is legal,
 * always the case when the boxes share a common point; such a leaf stays oversized.
 */
function chooseLeafCut(
  boxes: readonly Bounds[],
  region: Bounds,
  maxEntries: number,
): Cut | null {
  if (shareCommonPoint(boxes)) {
    return null;
  }
  const count = boxes.length;
  const dimensions = region.min.length;
  let best: Cut | null = null;
  for (let axis = 0; axis < dimensions; axis++) {
    const mins = boxes.map((box) => box.min[axis] as number).sort((a, b) => a - b);
    const maxes = boxes.map((box) => box.max[axis] as number).sort((a, b) => a - b);
    const values = [...new Set([...mins, ...maxes])].sort((a, b) => a - b);
    let left = 0;
    let notRight = 0;
    for (let index = 0; index + 1 < values.length; index++) {
      const low = values[index] as number;
      const high = values[index + 1] as number;
      const cut = midpoint(low, high);
      if (!(cut > low && cut < high)) {
        continue;
      }
      if (
        !(cut > (region.min[axis] as number) && cut < (region.max[axis] as number))
      ) {
        continue;
      }
      while (left < count && (mins[left] as number) < cut) {
        left++;
      }
      while (notRight < count && (maxes[notRight] as number) < cut) {
        notRight++;
      }
      const right = count - notRight;
      if (left >= count || right >= count) {
        continue;
      }
      if (left + right - count > Math.floor(count * MAX_CUT_DUPLICATION)) {
        continue;
      }
      const candidate: Cut = {
        axis,
        value: cut,
        overfull: Math.max(left, right) > maxEntries ? 1 : 0,
        duplicates: left + right - count,
        imbalance: Math.abs(left - right),
      };
      if (betterCut(candidate, best)) {
        best = candidate;
      }
    }
  }
  return best;
}

/**
 * O(d·m²): the best plane separating the children of an overfull internal node. Candidate planes
 * are child region boundaries strictly inside the node's region. Children wholly on one side move
 * there; a child crossing the plane is split down to the leaves. Because child regions form a
 * guillotine tiling, a plane crossing no child always exists, and it is preferred.
 */
function chooseInternalCut<T>(node: RPlusNode<T>): Cut | null {
  const children = node.children;
  const dimensions = node.region.min.length;
  let best: Cut | null = null;
  for (let axis = 0; axis < dimensions; axis++) {
    const values = new Set<number>();
    for (const child of children) {
      values.add(child.region.min[axis] as number);
      values.add(child.region.max[axis] as number);
    }
    const low = node.region.min[axis] as number;
    const high = node.region.max[axis] as number;
    for (const cut of [...values].sort((a, b) => a - b)) {
      if (!(cut > low && cut < high)) {
        continue;
      }
      let left = 0;
      let right = 0;
      for (const child of children) {
        if ((child.region.max[axis] as number) <= cut) {
          left++;
        } else if ((child.region.min[axis] as number) >= cut) {
          right++;
        }
      }
      const crossing = children.length - left - right;
      if (left === 0 || right === 0) {
        continue;
      }
      const candidate: Cut = {
        axis,
        value: cut,
        // Fewest crossing children first: a side still over `B` is cut again by the caller, while
        // every crossing child costs a split all the way down to the leaves.
        overfull: 0,
        duplicates: crossing,
        imbalance: Math.abs(left - right),
      };
      if (betterCut(candidate, best)) {
        best = candidate;
      }
    }
  }
  return best;
}

/**
 * O(size of subtree): splits `node` by the plane `x[axis] = cut` into a left and a right node with
 * the two halves of its region. Leaf entries go to every side whose closed half they intersect;
 * internal children wholly on one side move there and crossing children are split recursively
 * (the R+-tree's downward split propagation), so leaves stay at one depth. Pieces of a crossing
 * child are repaired before they are attached, since a smaller piece may now admit a legal cut.
 */
function splitAt<T>(
  node: RPlusNode<T>,
  axis: number,
  cut: number,
  maxEntries: number,
): [RPlusNode<T>, RPlusNode<T>] {
  const [leftRegion, rightRegion] = cutRegion(node.region, axis, cut);
  const left = new RPlusNode<T>(node.leaf, leftRegion);
  const right = new RPlusNode<T>(node.leaf, rightRegion);
  if (node.leaf) {
    for (const entry of node.entries) {
      if ((entry.bounds.min[axis] as number) <= cut) {
        left.entries.push(entry);
      }
      if ((entry.bounds.max[axis] as number) >= cut) {
        right.entries.push(entry);
      }
    }
  } else {
    for (const child of node.children) {
      if ((child.region.max[axis] as number) <= cut) {
        left.children.push(child);
      } else if ((child.region.min[axis] as number) >= cut) {
        right.children.push(child);
      } else {
        const [a, b] = splitAt(child, axis, cut, maxEntries);
        left.children.push(...repairOverflow(a, maxEntries));
        right.children.push(...repairOverflow(b, maxEntries));
      }
    }
  }
  left.bounds = contentBounds(left);
  right.bounds = contentBounds(right);
  return [left, right];
}

/**
 * O(B·d log B) per produced node: repairs an overfull node by cutting it into pieces that each fit
 * in `B`; a leaf with no legal cut stays whole. Returns the replacement nodes.
 */
function repairOverflow<T>(
  node: RPlusNode<T>,
  maxEntries: number,
): RPlusNode<T>[] {
  const count = node.leaf ? node.entries.length : node.children.length;
  if (count <= maxEntries) {
    return [node];
  }
  const cut = node.leaf
    ? chooseLeafCut(
        node.entries.map((entry) => entry.bounds),
        node.region,
        maxEntries,
      )
    : chooseInternalCut(node);
  if (cut === null) {
    return [node];
  }
  const [left, right] = splitAt(node, cut.axis, cut.value, maxEntries);
  return [
    ...repairOverflow(left, maxEntries),
    ...repairOverflow(right, maxEntries),
  ];
}

/** O(d): closed intersection of a box with a (possibly infinite) region. */
function touchesRegion(region: Bounds, box: Bounds): boolean {
  return boundsIntersect(region, box);
}

/**
 * O(h·B + copies): adds a copy of `record` to every leaf under `node` whose region it intersects
 * and repairs overflow on the way back up. Returns the node's replacement list.
 */
function insertInto<T>(
  node: RPlusNode<T>,
  record: RPlusRecord<T>,
  maxEntries: number,
): RPlusNode<T>[] {
  if (node.leaf) {
    if (!node.entries.includes(record)) {
      node.entries.push(record);
    }
  } else {
    const children: RPlusNode<T>[] = [];
    for (const child of node.children) {
      if (touchesRegion(child.region, record.bounds)) {
        children.push(...insertInto(child, record, maxEntries));
      } else {
        children.push(child);
      }
    }
    node.children = children;
  }
  node.bounds = contentBounds(node);
  return repairOverflow(node, maxEntries);
}

/**
 * O(h·B + copies): removes every copy of `record` under `node`, refreshes the MBRs it touched, and
 * returns the node's replacement list. Removing a box from an oversized leaf can make a cheap cut
 * legal again, so the leaf is re-examined exactly as after an insertion.
 */
function removeCopies<T>(
  node: RPlusNode<T>,
  record: RPlusRecord<T>,
  maxEntries: number,
): RPlusNode<T>[] {
  if (node.leaf) {
    const index = node.entries.indexOf(record);
    if (index >= 0) {
      node.entries.splice(index, 1);
    }
  } else {
    const children: RPlusNode<T>[] = [];
    for (const child of node.children) {
      if (touchesRegion(child.region, record.bounds)) {
        children.push(...removeCopies(child, record, maxEntries));
      } else {
        children.push(child);
      }
    }
    node.children = children;
  }
  node.bounds = contentBounds(node);
  return repairOverflow(node, maxEntries);
}

/**
 * O(B²·d) per level: true when `children`' regions tile `box` exactly as a guillotine partition:
 * a single child must equal the box, and otherwise some plane must separate the children into two
 * non-empty groups that tile the two halves.
 */
function tiles<T>(box: Bounds, children: readonly RPlusNode<T>[]): boolean {
  if (children.length === 1) {
    return boundsEqual((children[0] as RPlusNode<T>).region, box);
  }
  for (let axis = 0; axis < box.min.length; axis++) {
    const low = box.min[axis] as number;
    const high = box.max[axis] as number;
    const values = new Set<number>();
    for (const child of children) {
      values.add(child.region.min[axis] as number);
      values.add(child.region.max[axis] as number);
    }
    for (const cut of values) {
      if (!(cut > low && cut < high)) {
        continue;
      }
      const left = children.filter((child) => (child.region.max[axis] as number) <= cut);
      const right = children.filter((child) => (child.region.min[axis] as number) >= cut);
      if (
        left.length > 0 &&
        right.length > 0 &&
        left.length + right.length === children.length
      ) {
        const [leftBox, rightBox] = cutRegion(box, axis, cut);
        return tiles(leftBox, left) && tiles(rightBox, right);
      }
    }
  }
  return false;
}

/**
 * R+-tree (Sellis, Roussopoulos, and Faloutsos) over axis-aligned boxes in `d` dimensions. Every
 * node owns a region of space, and the children of a node tile its region without interior
 * overlap, so sibling MBRs never overlap and a point query follows a single root-to-leaf path. A
 * box is stored in every leaf whose region it intersects. Overfull nodes are cut by an
 * axis-aligned plane chosen to minimize copies; cutting an internal node splits any crossing
 * child down to the leaves, so all leaves stay at one depth. A leaf whose boxes cannot be cut
 * without copying more than a quarter of them (always the case when they share a common point) is
 * kept as one oversized leaf, which bounds the copy blow-up of heavily overlapping data.
 *
 * Deletion removes every copy. As Sellis et al. note, deletion leaves nodes underfull and the tree
 * needs periodic reorganization: once the deletions since the last reorganization reach half of
 * the entries that existed or arrived in that period, the tree is rebuilt from its live entries,
 * which keeps space proportional to `n` and costs O(log n) amortized per deletion.
 *
 * Logical entries are stored once in the shared insertion-order list. Iteration, `size`, and
 * serialization count each logical entry once, and queries deduplicate copies by record identity.
 */
export class RPlusTree<T>
  extends ContainerBase<T>
  implements RPlusTreeContract<T>
{
  readonly dimensions: number;
  readonly maxEntries: number;
  /**
   * Accepted for interface compatibility with the other R-trees. An R+-tree cannot guarantee a
   * minimum fill (disjoint regions may hold few boxes); periodic reorganization bounds space instead.
   */
  readonly minEntries: number;

  /** Shared logical entries in insertion order; physical leaf copies reference these records. */
  protected entries: RPlusRecord<T>[] = [];
  protected root: RPlusNode<T> | null = null;
  private readonly options: ResolvedRTreeCapacity;
  private _nextSeq = 0;
  /** Live entries right after the last reorganization plus insertions since then. */
  private _population = 0;
  /** Deletions since the last reorganization. */
  private _deletions = 0;

  /** O(1): resolves and validates node capacities. */
  constructor(options: RPlusTreeOptions) {
    super();
    this.options = resolveRPlusTreeOptions(options, this.constructor.name);
    this.dimensions = this.options.dimensions;
    this.maxEntries = this.options.maxEntries;
    this.minEntries = this.options.minEntries;
  }

  /** O(n log n) average: validates a serialized tree and rebuilds it by R+-tree insertion. */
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
    tree.bulkLoad(payload.entries);
    return tree;
  }

  /** O(h): number of node levels; zero when empty and one for a root leaf. */
  get height(): number {
    let height = 0;
    let node = this.root;
    while (node !== null) {
      height++;
      node = node.leaf ? null : (node.children[0] as RPlusNode<T>);
    }
    return height;
  }

  /** O(log n) average, O(n) worst: inserts one logical box, copying it into every leaf it meets. */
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
    this._population++;
    this.place(record);
    this.touch();
  }

  /**
   * O(log n + copies) average plus O(log n) amortized reorganization, O(n) worst: removes the
   * earliest logical entry with exactly `bounds` (and `value` when supplied) and every copy of it.
   */
  delete(bounds: Bounds, value?: T): boolean {
    const target = validateBounds(bounds, this.dimensions);
    if (this.root === null) {
      return false;
    }
    const record = this.findRecord(target, value);
    if (record === null) {
      return false;
    }
    this.root = this.growRoot(removeCopies(this.root, record, this.maxEntries));
    record.active = false;
    this._size--;
    this._deletions++;
    if (this._size === 0) {
      this.root = null;
      this.entries = [];
      this._nextSeq = 0;
      this._population = 0;
      this._deletions = 0;
    } else if (
      this._deletions >= MIN_REORGANIZE_DELETIONS &&
      2 * this._deletions >= this._population
    ) {
      this.reorganize();
    }
    this.touch();
    return true;
  }

  /** O(n): discards every logical entry and physical copy. */
  override clear(): void {
    this.root = null;
    this.entries = [];
    this._size = 0;
    this._nextSeq = 0;
    this._population = 0;
    this._deletions = 0;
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

  /**
   * O(n log n) average: validates the whole input first, then replaces the contents by inserting
   * the entries in Sort-Tile-Recursive order (spatially coherent, so cuts settle early). Iteration
   * keeps the caller's order.
   */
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
    this.entries = checked.map(([bounds, value], seq) => ({
      bounds,
      value,
      seq,
      active: true,
    }));
    this._size = this.entries.length;
    this._nextSeq = this.entries.length;
    this.rebuild();
    this.touch();
  }

  /** Alias for `bulkLoad`. */
  build(entries: Iterable<readonly [Bounds, T]>): void {
    this.bulkLoad(entries);
  }

  /** O(log n + c·k) average, O(n) worst: values whose boxes meet the closed query box. */
  search(bounds: Bounds): T[] {
    const query = validateBounds(bounds, this.dimensions);
    const found = new Set<RPlusRecord<T>>();
    const stack: RPlusNode<T>[] = this.root === null ? [] : [this.root];
    while (stack.length > 0) {
      const node = stack.pop() as RPlusNode<T>;
      if (node.bounds === null || !boundsIntersect(node.bounds, query)) {
        continue;
      }
      if (node.leaf) {
        for (const entry of node.entries) {
          if (boundsIntersect(entry.bounds, query)) {
            found.add(entry);
          }
        }
      } else {
        stack.push(...node.children);
      }
    }
    return [...found].sort((a, b) => a.seq - b.seq).map((record) => record.value);
  }

  /** O(log n + c·k log k) average: up to `k` entries nearest to `point` by box distance. */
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

  /** O(log n + c·k log k) average: every entry whose box lies within `radius` of `point`. */
  range(point: Point, radius: number): NearestResult<T>[] {
    const query = validatePoint(point, this.dimensions);
    const limit = validateRadius(radius);
    const found: DistanceCandidate<T>[] = [];
    const seen = new Set<RPlusRecord<T>>();
    const stack: RPlusNode<T>[] = this.root === null ? [] : [this.root];
    while (stack.length > 0) {
      const node = stack.pop() as RPlusNode<T>;
      if (node.bounds === null) {
        continue;
      }
      const distance = boxDistance(query, node.bounds);
      if (distance > limit && distance - limit > pruneTolerance(distance, limit)) {
        continue;
      }
      if (node.leaf) {
        for (const entry of node.entries) {
          if (seen.has(entry)) {
            continue;
          }
          const entryDistance = boxDistance(query, entry.bounds);
          if (withinRadius(entryDistance, limit)) {
            seen.add(entry);
            found.push({ value: entry.value, distance: entryDistance, seq: entry.seq });
          }
        }
      } else {
        stack.push(...node.children);
      }
    }
    return sortCandidates(found).map((candidate) => ({
      value: candidate.value,
      distance: candidate.distance,
    }));
  }

  /** O(n): serializes capacities and logical entries once each in insertion order. */
  override serialize(): string {
    const entries: Array<[Bounds, T]> = [];
    for (const record of this.entries) {
      if (!record.active) {
        continue;
      }
      if (record.value === undefined) {
        throw new TypeError("Cannot serialize an undefined value");
      }
      entries.push([
        { min: [...record.bounds.min], max: [...record.bounds.max] },
        record.value,
      ]);
    }
    return serializeRecord("RPlusTree", {
      dimensions: this.dimensions,
      maxEntries: this.maxEntries,
      minEntries: this.minEntries,
      entries,
    });
  }

  /**
   * O(n·h·B + copies): checks the records and size counter; that the root owns all of space and
   * every node's children tile its region as a guillotine partition (so sibling regions and MBRs
   * never overlap); equal leaf depth; capacities (a leaf may exceed `B` only when its boxes share
   * a common point); exact clipped MBRs; that every leaf copy intersects its leaf's region; and that
   * every active record is stored in every leaf whose region it intersects.
   */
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
        return error instanceof Error ? error.message : "an entry has invalid bounds";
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
    if (!boundsEqual(this.root.region, universe(this.dimensions))) {
      return "r+-tree root region does not cover all of space";
    }

    const reachable = new Set<RPlusRecord<T>>();
    let leafDepth = -1;
    const visit = (node: RPlusNode<T>, depth: number): string | null => {
      const expected = contentBounds(node);
      if (
        (expected === null) !== (node.bounds === null) ||
        (expected !== null && !boundsEqual(expected, node.bounds as Bounds))
      ) {
        return "r+-tree node bounds do not cover exactly its contents";
      }
      if (node.leaf) {
        if (node.children.length !== 0) {
          return "r+-tree leaf has children";
        }
        if (leafDepth < 0) {
          leafDepth = depth;
        } else if (leafDepth !== depth) {
          return "r+-tree leaves are at different depths";
        }
        const local = new Set<RPlusRecord<T>>();
        for (const entry of node.entries) {
          if (!entry.active) {
            return "r+-tree leaf contains an inactive entry";
          }
          if (local.has(entry)) {
            return "r+-tree leaf stores an entry more than once";
          }
          if (!touchesRegion(node.region, entry.bounds)) {
            return "r+-tree leaf stores an entry outside its region";
          }
          local.add(entry);
          reachable.add(entry);
        }
        if (
          node.entries.length > this.maxEntries &&
          chooseLeafCut(
            node.entries.map((entry) => entry.bounds),
            node.region,
            this.maxEntries,
          ) !== null
        ) {
          return "r+-tree leaf exceeds maxEntries although a legal cut exists";
        }
        return null;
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
      if (!tiles(node.region, node.children)) {
        return "r+-tree child regions do not tile their parent without overlap";
      }
      for (const child of node.children) {
        const failure = visit(child, depth + 1);
        if (failure !== null) {
          return failure;
        }
      }
      return null;
    };
    const failure = visit(this.root, 0);
    if (failure !== null) {
      return failure;
    }
    if (reachable.size !== this._size) {
      return `r+-tree reaches ${reachable.size} distinct records but size is ${this._size}`;
    }
    for (const record of this.entries) {
      if (record.active && !this.storedEverywhere(this.root, record)) {
        return "an active entry is missing from a leaf whose region it intersects";
      }
    }
    return true;
  }

  /** O(h·B + copies): inserts the physical copies of one record, growing the root on overflow. */
  private place(record: RPlusRecord<T>): void {
    if (this.root === null) {
      this.root = new RPlusNode<T>(true, universe(this.dimensions));
    }
    this.root = this.growRoot(insertInto(this.root, record, this.maxEntries));
  }

  /** O(B·d log B) per new level: stacks new roots over the pieces a root split produced. */
  private growRoot(pieces: RPlusNode<T>[]): RPlusNode<T> {
    while (pieces.length > 1) {
      const root = new RPlusNode<T>(false, universe(this.dimensions));
      root.children = pieces;
      root.bounds = contentBounds(root);
      pieces = repairOverflow(root, this.maxEntries);
    }
    return pieces[0] as RPlusNode<T>;
  }

  /** O(n log n) average: rebuilds the physical tree from the active records in STR order. */
  private rebuild(): void {
    this.root = null;
    const order = strGroups(
      this.entries,
      this.dimensions,
      this.maxEntries,
      (record) => record.bounds,
      (record) => record.seq,
    ).flat();
    for (const record of order) {
      this.place(record);
    }
    this._population = this._size;
    this._deletions = 0;
  }

  /** O(n log n) average: drops tombstones and rebuilds; runs after Θ(n) deletions. */
  private reorganize(): void {
    this.entries = this.entries.filter((record) => record.active);
    this.rebuild();
  }

  /** O(log n + copies) average: earliest active record with exactly `target` (and `value`). */
  private findRecord(target: Bounds, value: T | undefined): RPlusRecord<T> | null {
    let best: RPlusRecord<T> | null = null;
    const stack: RPlusNode<T>[] = this.root === null ? [] : [this.root];
    while (stack.length > 0) {
      const node = stack.pop() as RPlusNode<T>;
      if (node.bounds === null || !boundsIntersect(node.bounds, target)) {
        continue;
      }
      if (node.leaf) {
        for (const entry of node.entries) {
          if (
            boundsEqual(entry.bounds, target) &&
            (value === undefined || entry.value === value) &&
            (best === null || entry.seq < best.seq)
          ) {
            best = entry;
          }
        }
      } else {
        for (const child of node.children) {
          if (touchesRegion(child.region, target)) {
            stack.push(child);
          }
        }
      }
    }
    return best;
  }

  /** O(h·B + copies): true when every leaf whose region meets the record's box holds it. */
  private storedEverywhere(node: RPlusNode<T>, record: RPlusRecord<T>): boolean {
    if (node.leaf) {
      return node.entries.includes(record);
    }
    for (const child of node.children) {
      if (
        touchesRegion(child.region, record.bounds) &&
        !this.storedEverywhere(child, record)
      ) {
        return false;
      }
    }
    return true;
  }

  private nearestNode(
    node: RPlusNode<T>,
    point: Point,
    collector: NearestCollector<T>,
    seen: Set<RPlusRecord<T>>,
  ): void {
    if (node.bounds === null) {
      return;
    }
    const nodeDistance = boxDistance(point, node.bounds);
    if (
      collector.full &&
      nodeDistance > collector.threshold + pruneTolerance(nodeDistance, collector.threshold)
    ) {
      return;
    }
    if (node.leaf) {
      for (const entry of node.entries) {
        if (seen.has(entry)) {
          continue;
        }
        seen.add(entry);
        collector.add(entry.value, boxDistance(point, entry.bounds), entry.seq);
      }
      return;
    }
    const order = node.children
      .filter((child) => child.bounds !== null)
      .map((child, index) => ({
        child,
        index,
        distance: boxDistance(point, child.bounds as Bounds),
      }));
    order.sort((a, b) => a.distance - b.distance || a.index - b.index);
    for (const item of order) {
      this.nearestNode(item.child, point, collector, seen);
    }
  }
}
