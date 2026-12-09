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
  boundsEqual,
  boundsIntersect,
  boundsIntersectionArea,
  boundsMargin,
  resolveHilbertRTreeOptions,
  splitMinimum,
  unionBounds,
} from "./geometry.ts";
import type { ResolvedRTreeCapacity } from "./geometry.ts";
import {
  readHilbertRTreePayload,
  resolveHilbertRTreeDeserializeOptions,
} from "./serialization.ts";
import type {
  HilbertRTree as HilbertRTreeContract,
  HilbertRTreeOptions,
} from "./types.ts";

/** Grid bits per axis: box centers are quantized to 2^32 cells across the key frame. */
const HILBERT_BITS = 32;
const HILBERT_CELLS = 2 ** HILBERT_BITS;
/**
 * A dynamic insert whose center falls outside the key frame gets a clamped key. Once the clamped
 * inserts since the last rekey reach size / REKEY_DIVISOR, the frame is re-established over the
 * live centers (with slack) and every key recomputed, so each O(n log n) rekey is paid for by
 * Θ(n) inserts: amortized O(log n) per insert.
 */
const REKEY_DIVISOR = 8;

/**
 * Axis-aligned box over which centers are quantized: per axis, finite `lo <= hi`. `lo === hi` is a
 * degenerate axis whose every center maps to cell 0.
 */
interface KeyFrame {
  lo: number[];
  hi: number[];
}

/** One logical entry; `active` is false after deletion until the record list is compacted. */
interface HilbertRecord<T> {
  bounds: Bounds;
  value: T;
  seq: number;
  active: boolean;
  hilbert: bigint;
}

/** One Hilbert R-tree node. Leaves hold entries; internal nodes hold children at one level below. */
class HilbertNode<T> {
  bounds: Bounds;
  readonly leaf: boolean;
  readonly level: number;
  entries: HilbertRecord<T>[] = [];
  children: HilbertNode<T>[] = [];
  parent: HilbertNode<T> | null = null;
  /** Largest Hilbert key in this subtree; drives subtree selection and validation. */
  lhv = 0n;

  constructor(leaf: boolean, bounds: Bounds, level: number) {
    this.leaf = leaf;
    this.bounds = bounds;
    this.level = level;
  }
}

/** O(d): a fresh copy of a box, so node bounds never alias stored entries. */
function cloneBounds(bounds: Bounds): Bounds {
  return { min: [...bounds.min], max: [...bounds.max] };
}

/**
 * O(d): center of a box, `(min + max) / 2`, which is exact for subnormal and degenerate boxes; when
 * the sum overflows the halves are added instead, so the center is finite for any finite box.
 */
function centerOf(bounds: Bounds): number[] {
  const center = new Array<number>(bounds.min.length);
  for (let axis = 0; axis < center.length; axis++) {
    const min = bounds.min[axis] as number;
    const max = bounds.max[axis] as number;
    const sum = min + max;
    center[axis] = Number.isFinite(sum) ? sum / 2 : min * 0.5 + max * 0.5;
  }
  return center;
}

/** O(n·d): tight frame around the centers of `boxes`, or null when there are none. */
function frameOf(boxes: Iterable<Bounds>): KeyFrame | null {
  let frame: KeyFrame | null = null;
  for (const bounds of boxes) {
    const center = centerOf(bounds);
    if (frame === null) {
      frame = { lo: center.slice(), hi: center };
      continue;
    }
    for (let axis = 0; axis < center.length; axis++) {
      const c = center[axis] as number;
      if (c < (frame.lo[axis] as number)) {
        frame.lo[axis] = c;
      }
      if (c > (frame.hi[axis] as number)) {
        frame.hi[axis] = c;
      }
    }
  }
  return frame;
}

/**
 * O(d): grows each axis of `frame` by half its width on both sides (clamped to the finite range),
 * so data that keeps growing in one direction needs only O(log) rekeys per doubling of its extent.
 */
function widenFrame(frame: KeyFrame): KeyFrame {
  const lo = frame.lo.slice();
  const hi = frame.hi.slice();
  for (let axis = 0; axis < lo.length; axis++) {
    const half = (hi[axis] as number) * 0.5 - (lo[axis] as number) * 0.5;
    lo[axis] = Math.max(-Number.MAX_VALUE, (lo[axis] as number) - half);
    hi[axis] = Math.min(Number.MAX_VALUE, (hi[axis] as number) + half);
  }
  return { lo, hi };
}

/** O(d): true when the center lies inside the closed frame. */
function frameContains(frame: KeyFrame, center: readonly number[]): boolean {
  for (let axis = 0; axis < center.length; axis++) {
    const c = center[axis] as number;
    if (c < (frame.lo[axis] as number) || c > (frame.hi[axis] as number)) {
      return false;
    }
  }
  return true;
}

/**
 * O(1): grid cell in [0, 2^32) of coordinate `c` on an axis of the frame spanning [lo, hi]. The
 * map `floor((c − lo) / (hi − lo) · 2^32)` uses only monotone rounded operations (the halved form
 * when `hi − lo` overflows), so keys never invert the order of coordinates; coordinates outside
 * the frame clamp to the boundary cells and a degenerate axis maps to cell 0. Subnormal extents
 * work because subtraction of nearby doubles is exact.
 */
function frameCell(c: number, lo: number, hi: number): number {
  if (!(hi > lo)) {
    return 0;
  }
  const span = hi - lo;
  const ratio = Number.isFinite(span)
    ? (c - lo) / span
    : (c * 0.5 - lo * 0.5) / (hi * 0.5 - lo * 0.5);
  if (!(ratio > 0)) {
    return 0;
  }
  const cell = Math.floor(ratio * HILBERT_CELLS);
  return cell >= HILBERT_CELLS ? HILBERT_CELLS - 1 : cell;
}

/**
 * O(d · p): Hilbert distance of an integer point in a `d`-dimensional grid with `p` bits per axis.
 * The bit transposition follows Skilling's algorithm; all arithmetic uses BigInt so the key is
 * exact for any dimension and never depends on floating-point rounding.
 */
function hilbertDistance(point: readonly bigint[], bits: number): bigint {
  const dimensions = point.length;
  const coordinates = point.slice();
  const highest = 1n << BigInt(bits - 1);

  let q = highest;
  while (q > 1n) {
    const mask = q - 1n;
    for (let axis = 0; axis < dimensions; axis++) {
      if ((coordinates[axis] & q) !== 0n) {
        coordinates[0] ^= mask;
      } else {
        const delta = (coordinates[0] ^ coordinates[axis]) & mask;
        coordinates[0] ^= delta;
        coordinates[axis] ^= delta;
      }
    }
    q >>= 1n;
  }

  for (let axis = 1; axis < dimensions; axis++) {
    coordinates[axis] ^= coordinates[axis - 1];
  }

  let correction = 0n;
  q = highest;
  while (q > 1n) {
    if ((coordinates[dimensions - 1] & q) !== 0n) {
      correction ^= q - 1n;
    }
    q >>= 1n;
  }
  for (let axis = 0; axis < dimensions; axis++) {
    coordinates[axis] ^= correction;
  }

  let distance = 0n;
  for (let bit = bits - 1; bit >= 0; bit--) {
    const shift = BigInt(bit);
    for (let axis = 0; axis < dimensions; axis++) {
      distance = (distance << 1n) | ((coordinates[axis] >> shift) & 1n);
    }
  }
  return distance;
}

/**
 * O(d·b): Hilbert key of a box: the exact Hilbert distance of its center's cell on a 2^32-per-axis
 * grid laid over `frame`, so the curve follows the data's extent rather than the floating-point
 * exponent of the coordinates.
 */
function hilbertKey(bounds: Bounds, frame: KeyFrame): bigint {
  const center = centerOf(bounds);
  const cells = new Array<bigint>(center.length);
  for (let axis = 0; axis < center.length; axis++) {
    cells[axis] = BigInt(
      frameCell(center[axis] as number, frame.lo[axis] as number, frame.hi[axis] as number),
    );
  }
  return hilbertDistance(cells, HILBERT_BITS);
}

/** O(d): smallest box covering every entry or child of `node`, or null when it is empty. */
function nodeBounds<T>(node: HilbertNode<T>): Bounds | null {
  if (node.leaf) {
    const entries = node.entries;
    if (entries.length === 0) {
      return null;
    }
    let bounds = cloneBounds((entries[0] as HilbertRecord<T>).bounds);
    for (let index = 1; index < entries.length; index++) {
      bounds = unionBounds(bounds, (entries[index] as HilbertRecord<T>).bounds);
    }
    return bounds;
  }
  const children = node.children;
  if (children.length === 0) {
    return null;
  }
  let bounds = cloneBounds((children[0] as HilbertNode<T>).bounds);
  for (let index = 1; index < children.length; index++) {
    bounds = unionBounds(bounds, (children[index] as HilbertNode<T>).bounds);
  }
  return bounds;
}

/** O(B): largest Hilbert key under `node`, or null when it is empty. */
function nodeLhv<T>(node: HilbertNode<T>): bigint | null {
  if (node.leaf) {
    if (node.entries.length === 0) {
      return null;
    }
    let largest = (node.entries[0] as HilbertRecord<T>).hilbert;
    for (let index = 1; index < node.entries.length; index++) {
      const value = (node.entries[index] as HilbertRecord<T>).hilbert;
      if (value > largest) {
        largest = value;
      }
    }
    return largest;
  }
  if (node.children.length === 0) {
    return null;
  }
  let largest = (node.children[0] as HilbertNode<T>).lhv;
  for (let index = 1; index < node.children.length; index++) {
    const value = (node.children[index] as HilbertNode<T>).lhv;
    if (value > largest) {
      largest = value;
    }
  }
  return largest;
}

/** O(1): entries in a leaf or children in an internal node. */
function occupancy<T>(node: HilbertNode<T>): number {
  return node.leaf ? node.entries.length : node.children.length;
}

/** O(h): recomputes every MBR and LHV on the path from `node` to the root. */
function refreshUp<T>(node: HilbertNode<T> | null): void {
  let current = node;
  while (current !== null) {
    const bounds = nodeBounds(current);
    if (bounds === null) {
      break;
    }
    const lhv = nodeLhv(current);
    if (lhv === null) {
      break;
    }
    current.bounds = bounds;
    current.lhv = lhv;
    current = current.parent;
  }
}

interface DecoratedItem<U> {
  item: U;
  position: number;
  order: number;
  hilbert: bigint;
}

/**
 * O(B log B + B·d): Hilbert split. Items are ordered by `(hilbert key, tie order, position)` and
 * split at the legal boundary minimizing the total area of the two groups. Ties prefer less group
 * overlap, then a smaller total margin, then a more balanced split. Among the remaining candidates
 * the group containing the just-inserted item is kept smallest, with the later boundary as the
 * final tie-break; this isolates a hot edge so it can absorb future insertions. Both groups
 * receive at least `minEntries` items.
 */
function partitionHilbert<U>(
  items: readonly U[],
  boundsOf: (item: U) => Bounds,
  keyOf: (item: U) => bigint,
  minEntries: number,
  orderOf: (item: U, position: number) => number = (_item, position) =>
    position,
  hotItem?: U,
): [U[], U[]] {
  const total = items.length;
  const decorated: DecoratedItem<U>[] = items.map((item, position) => ({
    item,
    position,
    order: orderOf(item, position),
    hilbert: keyOf(item),
  }));
  decorated.sort((a, b) => {
    if (a.hilbert < b.hilbert) {
      return -1;
    }
    if (a.hilbert > b.hilbert) {
      return 1;
    }
    return a.order - b.order || a.position - b.position;
  });

  const forward = new Array<Bounds>(total);
  const backward = new Array<Bounds>(total);
  let bounds = cloneBounds(boundsOf((decorated[0] as DecoratedItem<U>).item));
  forward[0] = bounds;
  for (let index = 1; index < total; index++) {
    bounds = unionBounds(
      bounds,
      boundsOf((decorated[index] as DecoratedItem<U>).item),
    );
    forward[index] = bounds;
  }
  bounds = cloneBounds(
    boundsOf((decorated[total - 1] as DecoratedItem<U>).item),
  );
  backward[total - 1] = bounds;
  for (let index = total - 2; index >= 0; index--) {
    bounds = unionBounds(
      bounds,
      boundsOf((decorated[index] as DecoratedItem<U>).item),
    );
    backward[index] = bounds;
  }

  let candidates: number[] = [];
  let bestArea = Number.POSITIVE_INFINITY;
  let bestOverlap = Number.POSITIVE_INFINITY;
  let bestMargin = Number.POSITIVE_INFINITY;
  let bestBalance = Number.POSITIVE_INFINITY;
  for (let split = minEntries; split <= total - minEntries; split++) {
    const first = forward[split - 1] as Bounds;
    const second = backward[split] as Bounds;
    const area = boundsArea(first) + boundsArea(second);
    const overlap = boundsIntersectionArea(first, second);
    const margin = boundsMargin(first) + boundsMargin(second);
    const balance = Math.abs(total - 2 * split);
    const better =
      area < bestArea ||
      (area === bestArea &&
        (overlap < bestOverlap ||
          (overlap === bestOverlap &&
            (margin < bestMargin ||
              (margin === bestMargin && balance < bestBalance)))));
    if (better) {
      bestArea = area;
      bestOverlap = overlap;
      bestMargin = margin;
      bestBalance = balance;
      candidates = [split];
    } else if (
      area === bestArea &&
      overlap === bestOverlap &&
      margin === bestMargin &&
      balance === bestBalance
    ) {
      candidates.push(split);
    }
  }

  if (candidates.length === 0) {
    candidates.push(minEntries);
  }

  let bestSplit = candidates[candidates.length - 1] as number;
  if (hotItem !== undefined) {
    const hotPosition = decorated.findIndex((entry) => entry.item === hotItem);
    if (hotPosition >= 0) {
      let bestHotGroup = Number.POSITIVE_INFINITY;
      for (const split of candidates) {
        const hotGroup =
          hotPosition < split ? split : total - split;
        // Prefer the smallest hot group; on a tie keep the later boundary.
        if (hotGroup <= bestHotGroup) {
          bestHotGroup = hotGroup;
          bestSplit = split;
        }
      }
    }
  }

  const ordered = decorated.map((entry) => entry.item);
  return [ordered.slice(0, bestSplit), ordered.slice(bestSplit)];
}

/** O(B log B + B·d): splits an overfull node and updates both MBRs, LHV values, and parent links. */
function splitNodeHilbert<T>(
  node: HilbertNode<T>,
  options: ResolvedRTreeCapacity,
  hotItem?: HilbertRecord<T> | HilbertNode<T>,
): HilbertNode<T> {
  const sibling = new HilbertNode<T>(
    node.leaf,
    cloneBounds(node.bounds),
    node.level,
  );
  sibling.parent = node.parent;

  if (node.leaf) {
    const [first, second] = partitionHilbert(
      node.entries,
      (entry) => entry.bounds,
      (entry) => entry.hilbert,
      splitMinimum(options.maxEntries, options.minEntries),
      (entry) => entry.seq,
      hotItem as HilbertRecord<T> | undefined,
    );
    node.entries = first;
    sibling.entries = second;
    node.children = [];
    sibling.children = [];
  } else {
    const [first, second] = partitionHilbert(
      node.children,
      (child) => child.bounds,
      (child) => child.lhv,
      splitMinimum(options.maxEntries, options.minEntries),
      undefined,
      hotItem as HilbertNode<T> | undefined,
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
  const firstLhv = nodeLhv(node);
  const secondBounds = nodeBounds(sibling);
  const secondLhv = nodeLhv(sibling);
  if (firstBounds !== null) {
    node.bounds = firstBounds;
  }
  if (firstLhv !== null) {
    node.lhv = firstLhv;
  }
  if (secondBounds !== null) {
    sibling.bounds = secondBounds;
  }
  if (secondLhv !== null) {
    sibling.lhv = secondLhv;
  }
  return sibling;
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

/** O(n log n): Hilbert-sorted packed leaves, then balanced parent levels up to the root. */
function buildPackedTree<T>(
  records: HilbertRecord<T>[],
  options: ResolvedRTreeCapacity,
): HilbertNode<T> | null {
  if (records.length === 0) {
    return null;
  }
  if (records.length <= options.maxEntries) {
    const ordered = records.slice().sort((a, b) => {
      if (a.hilbert < b.hilbert) {
        return -1;
      }
      if (a.hilbert > b.hilbert) {
        return 1;
      }
      return a.seq - b.seq;
    });
    const leaf = new HilbertNode<T>(
      true,
      cloneBounds((ordered[0] as HilbertRecord<T>).bounds),
      0,
    );
    leaf.entries = ordered;
    const bounds = nodeBounds(leaf);
    const lhv = nodeLhv(leaf);
    if (bounds !== null) {
      leaf.bounds = bounds;
    }
    if (lhv !== null) {
      leaf.lhv = lhv;
    }
    return leaf;
  }

  const ordered = records.slice().sort((a, b) => {
    if (a.hilbert < b.hilbert) {
      return -1;
    }
    if (a.hilbert > b.hilbert) {
      return 1;
    }
    return a.seq - b.seq;
  });
  const leafCount = Math.ceil(ordered.length / options.maxEntries);
  const leafSizes = distribute(ordered.length, leafCount);
  const leaves: HilbertNode<T>[] = [];
  let start = 0;
  for (const size of leafSizes) {
    const leaf = new HilbertNode<T>(
      true,
      cloneBounds((ordered[start] as HilbertRecord<T>).bounds),
      0,
    );
    leaf.entries = ordered.slice(start, start + size);
    const bounds = nodeBounds(leaf);
    const lhv = nodeLhv(leaf);
    if (bounds !== null) {
      leaf.bounds = bounds;
    }
    if (lhv !== null) {
      leaf.lhv = lhv;
    }
    leaves.push(leaf);
    start += size;
  }

  let level = leaves;
  while (level.length > 1) {
    const parentCount = Math.ceil(level.length / options.maxEntries);
    const parentSizes = distribute(level.length, parentCount);
    const parents: HilbertNode<T>[] = [];
    let offset = 0;
    for (const size of parentSizes) {
      const children = level.slice(offset, offset + size);
      const parent = new HilbertNode<T>(
        false,
        cloneBounds((children[0] as HilbertNode<T>).bounds),
        (children[0] as HilbertNode<T>).level + 1,
      );
      parent.children = children;
      for (const child of children) {
        child.parent = parent;
      }
      const bounds = nodeBounds(parent);
      const lhv = nodeLhv(parent);
      if (bounds !== null) {
        parent.bounds = bounds;
      }
      if (lhv !== null) {
        parent.lhv = lhv;
      }
      parents.push(parent);
      offset += size;
    }
    level = parents;
  }
  return level[0] as HilbertNode<T>;
}

/** O(h·B): finds the earliest matching record under `node`, or null. */
function findRecord<T>(
  node: HilbertNode<T>,
  target: Bounds,
  value: T | undefined,
): HilbertRecord<T> | null {
  if (!boundsIntersect(node.bounds, target)) {
    return null;
  }
  if (node.leaf) {
    let best: HilbertRecord<T> | null = null;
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
  let best: HilbertRecord<T> | null = null;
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
  node: HilbertNode<T>,
  record: HilbertRecord<T>,
): HilbertNode<T> | null {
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
  node: HilbertNode<T>,
  out: HilbertRecord<T>[],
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
 * Hilbert R-tree over axis-aligned boxes in `d` dimensions. Each entry is keyed by the Hilbert
 * distance of its box center on a 2^32-per-axis grid laid over the key frame: the tight extent of
 * the centers after `bulkLoad`/`build`/deserialization, or a widened extent re-established (every
 * key recomputed and the tree repacked) once enough inserts fall outside it. Insertion descends through the smallest LHV (largest Hilbert value)
 * at least as large as the new key, or the largest LHV when none qualifies. Overfull nodes sort by
 * Hilbert key and split at the legal boundary with minimum total area, which keeps spatially close
 * boxes together. Deletion, queries, bulk loading, serialization, and iteration follow the generic
 * `RTree` contract, and `validate()` checks the exact LHV of every subtree in addition to MBRs,
 * occupancy, equal depth, and reachability.
 */
export class HilbertRTree<T>
  extends ContainerBase<T>
  implements HilbertRTreeContract<T>
{
  readonly dimensions: number;
  readonly maxEntries: number;
  readonly minEntries: number;

  /** Shared entry list in insertion order; active records are the logical contents. */
  protected entries: HilbertRecord<T>[] = [];
  protected root: HilbertNode<T> | null = null;
  private readonly options: ResolvedRTreeCapacity;
  private _nextSeq = 0;
  /** Box over which centers are quantized; null exactly when the tree is empty. */
  private frame: KeyFrame | null = null;
  /** Inserts since the last rekey whose centers fell outside `frame` (their keys are clamped). */
  private outside = 0;

  /** O(1): resolves and validates node capacities. */
  constructor(options: HilbertRTreeOptions) {
    super();
    this.options = resolveHilbertRTreeOptions(options, this.constructor.name);
    this.dimensions = this.options.dimensions;
    this.maxEntries = this.options.maxEntries;
    this.minEntries = this.options.minEntries;
  }

  /** O(n log n): validates a serialized tree and rebuilds it by insertion. */
  static deserialize<T>(
    json: unknown,
    options?: Partial<HilbertRTreeOptions>,
  ): HilbertRTree<T> {
    const payload = readHilbertRTreePayload<T>(json, "HilbertRTree");
    const resolved = resolveHilbertRTreeDeserializeOptions(
      payload,
      options,
      "HilbertRTree",
    );
    const tree = new HilbertRTree<T>(resolved);
    // The key frame is derived, not stored: frame the whole payload first so that insertion never
    // rekeys. Payloads from before key frames existed load unchanged.
    tree.frame = frameOf(payload.entries.map(([bounds]) => bounds));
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
    let node: HilbertNode<T> | null = this.root;
    while (node !== null) {
      height++;
      node = node.leaf ? null : (node.children[0] as HilbertNode<T>);
    }
    return height;
  }

  /**
   * O(h·B + splits) amortized: inserts one box/value pair with Hilbert subtree selection. A center
   * outside the key frame gets a clamped key; when such inserts reach size / 8 since the last
   * rekey, the frame is widened over every live center and the tree rekeyed and repacked
   * (O(n log n), amortized O(log n) per insert).
   */
  insert(bounds: Bounds, value: T): void {
    const box = validateBounds(bounds, this.dimensions);
    assertDefined(value, "value");
    let rekey = false;
    if (this.frame === null) {
      this.frame = frameOf([box]);
      this.outside = 0;
    } else if (!frameContains(this.frame, centerOf(box))) {
      this.outside++;
      rekey = this.outside * REKEY_DIVISOR >= this._size + 1;
    }
    const record: HilbertRecord<T> = {
      bounds: box,
      value,
      seq: this._nextSeq++,
      active: true,
      hilbert: 0n,
    };
    this.entries.push(record);
    this._size++;
    if (rekey) {
      this.rekey();
    } else {
      record.hilbert = hilbertKey(box, this.frame as KeyFrame);
      this.insertRecord(record);
    }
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
      this.frame = null;
      this.outside = 0;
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
    this.frame = null;
    this.outside = 0;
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
   * O(n log n): replaces the contents with a Hilbert-sorted packed tree, keyed over the tight
   * extent of the input's box centers.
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
    const found: HilbertRecord<T>[] = [];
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
    return serializeRecord("HilbertRTree", {
      dimensions: this.dimensions,
      maxEntries: this.maxEntries,
      minEntries: this.minEntries,
      entries,
    });
  }

  /** O(n): checks records, occupancy, subtree containment, node levels, and exact LHV values. */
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
    if (!Number.isInteger(this.outside) || this.outside < 0) {
      return "hilbert r-tree out-of-frame insert count is invalid";
    }
    if (this._size === 0) {
      if (this.frame !== null) {
        return "empty hilbert r-tree still has a key frame";
      }
      return this.root === null ? true : "hilbert r-tree root is not empty";
    }
    const frame = this.frame;
    if (
      frame === null ||
      frame.lo.length !== this.dimensions ||
      frame.hi.length !== this.dimensions ||
      frame.lo.some(
        (lo, axis) =>
          !Number.isFinite(lo) ||
          !Number.isFinite(frame.hi[axis]) ||
          lo > (frame.hi[axis] as number),
      )
    ) {
      return "hilbert r-tree key frame is missing or invalid";
    }
    if (this.root === null) {
      return "hilbert r-tree root is missing";
    }

    const seen = new Set<HilbertRecord<T>>();
    const inspection = this.validateNode(this.root, null, 0, seen);
    if (typeof inspection === "string") {
      return inspection;
    }
    if (inspection.count !== this._size) {
      return `hilbert r-tree has ${inspection.count} records but size is ${this._size}`;
    }
    for (const record of this.entries) {
      if (record.active && !seen.has(record)) {
        return "an active entry is missing from the tree";
      }
    }
    return true;
  }

  /** O(h·B): inserts one existing record, splitting overfull nodes up to the root. */
  private insertRecord(record: HilbertRecord<T>): void {
    if (this.root === null) {
      const leaf = new HilbertNode<T>(true, cloneBounds(record.bounds), 0);
      leaf.entries.push(record);
      leaf.lhv = record.hilbert;
      this.root = leaf;
      return;
    }

    const node = this.descendByKey(record.hilbert, 0);
    node.entries.push(record);
    refreshUp(node);
    this.fixOverflow(node, record);
  }

  /**
   * O(h·B): descends from the root to the node at `level` through the child with the smallest LHV
   * at least as large as `key`, or the largest LHV when no child qualifies.
   */
  private descendByKey(key: bigint, level: number): HilbertNode<T> {
    let node = this.root as HilbertNode<T>;
    while (node.level > level) {
      let chosen = -1;
      let chosenLhv: bigint | null = null;
      let largestIndex = 0;
      let largestLhv = (node.children[0] as HilbertNode<T>).lhv;
      for (let index = 0; index < node.children.length; index++) {
        const child = node.children[index] as HilbertNode<T>;
        if (child.lhv >= key) {
          if (chosen < 0 || child.lhv < (chosenLhv as bigint)) {
            chosen = index;
            chosenLhv = child.lhv;
          }
        }
        if (child.lhv > largestLhv) {
          largestLhv = child.lhv;
          largestIndex = index;
        }
      }
      node = node.children[chosen < 0 ? largestIndex : chosen] as HilbertNode<T>;
    }
    return node;
  }

  /** O(h·B + splits): repairs an overfull node by Hilbert splitting and propagation. */
  private fixOverflow(
    node: HilbertNode<T>,
    hotItem: HilbertRecord<T> | HilbertNode<T>,
  ): void {
    let current = node;
    let hot = hotItem;
    while (occupancy(current) > this.options.maxEntries) {
      const sibling = splitNodeHilbert(current, this.options, hot);
      const hotNext: HilbertNode<T> = current.leaf
        ? current.entries.includes(hot as HilbertRecord<T>)
          ? current
          : sibling
        : current.children.includes(hot as HilbertNode<T>)
          ? current
          : sibling;
      const parent = current.parent;
      if (parent === null) {
        const newRoot = new HilbertNode<T>(
          false,
          unionBounds(current.bounds, sibling.bounds),
          current.level + 1,
        );
        newRoot.children = [current, sibling];
        current.parent = newRoot;
        sibling.parent = newRoot;
        newRoot.lhv =
          current.lhv > sibling.lhv ? current.lhv : sibling.lhv;
        this.root = newRoot;
        return;
      }
      const index = parent.children.indexOf(current);
      if (index < 0) {
        parent.children.push(sibling);
      } else {
        parent.children.splice(index + 1, 0, sibling);
      }
      sibling.parent = parent;
      refreshUp(parent);
      current = parent;
      hot = hotNext;
    }
  }

  /** O(n log n): replaces the records, frames their centers, and packs a fresh Hilbert-ordered tree. */
  private replaceContents(entries: Array<[Bounds, T]>): void {
    const frame = frameOf(entries.map(([bounds]) => bounds));
    this.frame = frame;
    this.outside = 0;
    this.entries = entries.map(([bounds, value], seq) => ({
      bounds,
      value,
      seq,
      active: true,
      hilbert: hilbertKey(bounds, frame as KeyFrame),
    }));
    this._size = this.entries.length;
    this._nextSeq = this.entries.length;
    this.root = buildPackedTree(this.entries, this.options);
  }

  /**
   * O(n log n): re-establishes the key frame as the widened extent of every live center,
   * recomputes every key, and repacks the tree. Insertion order is unchanged.
   */
  private rekey(): void {
    const active = this.entries.filter((record) => record.active);
    const frame = widenFrame(frameOf(active.map((record) => record.bounds)) as KeyFrame);
    for (const record of active) {
      record.hilbert = hilbertKey(record.bounds, frame);
    }
    this.frame = frame;
    this.outside = 0;
    this.entries = active;
    this.root = buildPackedTree(active, this.options);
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
   * O(h·(m·h·B + splits)): walks from a leaf to the root and detaches every underfull node. The
   * entries of a detached leaf are reinserted as records and the children of a detached internal
   * node as whole subtrees at their own level, so one deletion reinserts fewer than `m` items per
   * level instead of every record below. A unary root collapses first, keeping the height minimal.
   */
  private condense(leaf: HilbertNode<T>): void {
    const orphans: HilbertRecord<T>[] = [];
    const orphanNodes: HilbertNode<T>[] = [];
    let node: HilbertNode<T> | null = leaf;
    while (node !== null && node.parent !== null) {
      const parent: HilbertNode<T> = node.parent;
      const count = occupancy(node);
      if (count === 0 || count < this.minEntries) {
        const index = parent.children.indexOf(node);
        if (index >= 0) {
          parent.children.splice(index, 1);
        }
        if (node.leaf) {
          for (const entry of node.entries) {
            if (entry.active) {
              orphans.push(entry);
            }
          }
        } else {
          orphanNodes.push(...node.children);
        }
        node.parent = null;
      } else {
        const bounds = nodeBounds(node);
        const lhv = nodeLhv(node);
        if (bounds !== null) {
          node.bounds = bounds;
        }
        if (lhv !== null) {
          node.lhv = lhv;
        }
      }
      node = parent;
    }

    if (this.root !== null) {
      while (!this.root.leaf && this.root.children.length === 1) {
        const child = this.root.children[0] as HilbertNode<T>;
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
        const lhv = nodeLhv(this.root);
        if (bounds !== null) {
          this.root.bounds = bounds;
        }
        if (lhv !== null) {
          this.root.lhv = lhv;
        }
      }
    }

    // Highest subtrees first, so lower orphans can land beneath them.
    for (let index = orphanNodes.length - 1; index >= 0; index--) {
      this.insertSubtree(orphanNodes[index] as HilbertNode<T>);
    }
    for (const record of orphans) {
      this.insertRecord(record);
    }
  }

  /**
   * O(h·B + splits): reinserts a detached subtree under a node one level above it, descending by
   * LHV exactly like a record with the subtree's LHV as its key. A tree too short to hold it
   * receives the subtree's records instead.
   */
  private insertSubtree(subtree: HilbertNode<T>): void {
    subtree.parent = null;
    if (this.root === null) {
      this.root = subtree;
      return;
    }
    if (this.root.level <= subtree.level) {
      const records: HilbertRecord<T>[] = [];
      collectSubtree(subtree, records);
      for (const record of records) {
        this.insertRecord(record);
      }
      return;
    }
    const target = this.descendByKey(subtree.lhv, subtree.level + 1);
    target.children.push(subtree);
    subtree.parent = target;
    refreshUp(target);
    this.fixOverflow(target, subtree);
  }

  /** O(n) when it runs, amortized O(1) per delete: drops inactive records once they dominate. */
  private compactRecords(): void {
    const inactive = this.entries.length - this._size;
    if (inactive >= 64 && inactive >= this._size) {
      this.entries = this.entries.filter((record) => record.active);
    }
  }

  private searchNode(
    node: HilbertNode<T>,
    query: Bounds,
    found: HilbertRecord<T>[],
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
    node: HilbertNode<T>,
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
    node: HilbertNode<T>,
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
    node: HilbertNode<T>,
    parent: HilbertNode<T> | null,
    depth: number,
    seen: Set<HilbertRecord<T>>,
  ): { count: number; leafDepth: number } | string {
    if (node.parent !== parent) {
      return "hilbert r-tree node has a broken parent link";
    }
    if (node.leaf) {
      if (node.level !== 0) {
        return "hilbert r-tree leaf has a nonzero level";
      }
    } else if (parent !== null && node.level !== parent.level - 1) {
      return "hilbert r-tree node level is inconsistent";
    }
    try {
      validateBounds(node.bounds, this.dimensions);
    } catch {
      return "hilbert r-tree node has invalid bounds";
    }
    if (node.lhv < 0n) {
      return "hilbert r-tree node has a negative LHV";
    }

    if (node.leaf) {
      if (node.children.length !== 0) {
        return "hilbert r-tree leaf has children";
      }
      if (node.entries.length === 0) {
        return "hilbert r-tree leaf is empty";
      }
      if (node.entries.length > this.maxEntries) {
        return "hilbert r-tree leaf exceeds maxEntries";
      }
      if (parent !== null && node.entries.length < this.minEntries) {
        return "hilbert r-tree leaf is underfull";
      }
      let bounds: Bounds | null = null;
      let lhv: bigint | null = null;
      for (const entry of node.entries) {
        if (!entry.active) {
          return "hilbert r-tree leaf contains an inactive entry";
        }
        if (seen.has(entry)) {
          return "hilbert r-tree stores an entry more than once";
        }
        seen.add(entry);
        try {
          validateBounds(entry.bounds, this.dimensions);
        } catch {
          return "hilbert r-tree entry has invalid bounds";
        }
        if (entry.hilbert !== hilbertKey(entry.bounds, this.frame as KeyFrame)) {
          return "hilbert r-tree entry has an inconsistent Hilbert key";
        }
        bounds =
          bounds === null
            ? cloneBounds(entry.bounds)
            : unionBounds(bounds, entry.bounds);
        lhv =
          lhv === null || entry.hilbert > lhv
            ? entry.hilbert
            : lhv;
      }
      if (bounds === null || !boundsEqual(bounds, node.bounds)) {
        return "hilbert r-tree leaf bounds do not cover exactly its entries";
      }
      if (lhv === null || lhv !== node.lhv) {
        return "hilbert r-tree leaf LHV is inconsistent";
      }
      return { count: node.entries.length, leafDepth: depth };
    }

    if (node.entries.length !== 0) {
      return "hilbert r-tree internal node holds entries";
    }
    if (node.children.length === 0) {
      return "hilbert r-tree internal node has no children";
    }
    if (node.children.length > this.maxEntries) {
      return "hilbert r-tree internal node exceeds maxEntries";
    }
    if (parent !== null && node.children.length < this.minEntries) {
      return "hilbert r-tree internal node is underfull";
    }

    let bounds: Bounds | null = null;
    let lhv: bigint | null = null;
    let count = 0;
    let leafDepth: number | null = null;
    for (const child of node.children) {
      if (child.level !== node.level - 1) {
        return "hilbert r-tree node level is inconsistent";
      }
      const result = this.validateNode(child, node, depth + 1, seen);
      if (typeof result === "string") {
        return result;
      }
      if (leafDepth === null) {
        leafDepth = result.leafDepth;
      } else if (leafDepth !== result.leafDepth) {
        return "hilbert r-tree leaves are at different depths";
      }
      count += result.count;
      bounds =
        bounds === null
          ? cloneBounds(child.bounds)
          : unionBounds(bounds, child.bounds);
      lhv = lhv === null || child.lhv > lhv ? child.lhv : lhv;
    }
    if (bounds === null || !boundsEqual(bounds, node.bounds)) {
      return "hilbert r-tree internal bounds do not cover exactly its children";
    }
    if (lhv === null || lhv !== node.lhv) {
      return "hilbert r-tree internal LHV is inconsistent";
    }
    return { count, leafDepth: leafDepth ?? depth };
  }
}
