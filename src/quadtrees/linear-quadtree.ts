import type { Bounds, Point } from "../core/index.ts";
import { QuadtreeBase, requireDimensions } from "./base.ts";
import {
  boxDistance as boundsDistance,
  boxesIntersect,
  exceedsPruneBound,
  mortonCellBounds,
  mortonCode,
} from "./geometry.ts";
import {
  NearestCollector,
  pointInBounds,
  withinRadius,
} from "../spatial/geometry.ts";
import type { DistanceCandidate } from "../spatial/geometry.ts";
import { readQuadtreePayload, resolveDeserializeOptions } from "./serialization.ts";
import type { SpatialEntry } from "../spatial/types.ts";
import type { QuadtreeOptions } from "./types.ts";

/** One occupied linear-quadtree leaf, addressed by its Morton code. */
export class LinearCell<T> {
  readonly code: bigint;
  readonly bounds: Bounds;
  readonly entries: SpatialEntry<T>[] = [];

  constructor(code: bigint, bounds: Bounds) {
    this.code = code;
    this.bounds = bounds;
  }
}

/**
 * Binary min-heap of cell indexes keyed by a fixed distance array (ties by index). Built in O(c) by
 * bottom-up heapify; `pop` is O(log c).
 */
class CellHeap {
  private readonly keys: readonly number[];
  private readonly heap: number[];

  constructor(keys: readonly number[]) {
    this.keys = keys;
    this.heap = keys.map((_key, index) => index);
    for (let index = (this.heap.length >> 1) - 1; index >= 0; index--) {
      this.siftDown(index);
    }
  }

  get size(): number {
    return this.heap.length;
  }

  pop(): number {
    const heap = this.heap;
    const top = heap[0] as number;
    const last = heap.pop() as number;
    if (heap.length > 0) {
      heap[0] = last;
      this.siftDown(0);
    }
    return top;
  }

  private less(a: number, b: number): boolean {
    const ka = this.keys[a] as number;
    const kb = this.keys[b] as number;
    return ka < kb || (ka === kb && a < b);
  }

  private siftDown(start: number): void {
    const heap = this.heap;
    let index = start;
    while (true) {
      const left = index * 2 + 1;
      if (left >= heap.length) {
        return;
      }
      const right = left + 1;
      let smallest = left;
      if (right < heap.length && this.less(heap[right] as number, heap[left] as number)) {
        smallest = right;
      }
      if (!this.less(heap[smallest] as number, heap[index] as number)) {
        return;
      }
      const swap = heap[index] as number;
      heap[index] = heap[smallest] as number;
      heap[smallest] = swap;
      index = smallest;
    }
  }
}

/**
 * Linear quadtree: occupied leaves are Morton-coded cells at the fixed `maxDepth` resolution, held
 * in a code-to-bucket map. The ascending code order is materialized lazily (only when
 * `codesInOrder()` asks for it after the cell set changed), so insert and delete stay O(1) average
 * and O(b). There are no child pointers, so the representation is compact and can be written out
 * in code order. Duplicates share a cell bucket, and queries use each cell's decoded box for
 * pruning before an exact point test.
 */
export class LinearQuadtree<T> extends QuadtreeBase<T> {
  private readonly cells = new Map<bigint, LinearCell<T>>();
  private codes: bigint[] = [];
  private codesDirty = false;

  /** O(1); requires a 2D bounded universe. */
  constructor(options: QuadtreeOptions) {
    super(requireDimensions(options, 2, "LinearQuadtree"), "LinearQuadtree");
  }

  override get depth(): number {
    return this.cells.size === 0 ? 0 : this.maxDepth;
  }

  /** O(n): validates a serialized linear quadtree and rebuilds its cell index. */
  static deserialize<T>(
    json: unknown,
    options?: Partial<QuadtreeOptions>,
  ): LinearQuadtree<T> {
    const payload = readQuadtreePayload<T>(json, "LinearQuadtree");
    const tree = new LinearQuadtree<T>(
      resolveDeserializeOptions(payload, options, "LinearQuadtree"),
    );
    tree.build(payload.entries);
    return tree;
  }

  /** O(d·maxDepth): the code of the leaf cell that stores `point`. */
  mortonCode(point: Point): bigint {
    return mortonCode(point, this.bounds, this.maxDepth);
  }

  /**
   * Occupied Morton codes in ascending order: O(c log c) to re-sort after the cell set changed,
   * otherwise O(c) to copy the cached order.
   */
  codesInOrder(): bigint[] {
    this.ensureCodes();
    return this.codes.slice();
  }

  protected override get serializationType(): string {
    return "LinearQuadtree";
  }

  protected override onInsert(entry: SpatialEntry<T>): void {
    this.addEntry(entry);
  }

  protected override onDelete(entry: SpatialEntry<T>): void {
    const code = mortonCode(entry.point, this.bounds, this.maxDepth);
    const cell = this.cells.get(code);
    if (cell === undefined) {
      this.rebuild();
      return;
    }
    const index = cell.entries.indexOf(entry);
    if (index < 0) {
      this.rebuild();
      return;
    }
    cell.entries.splice(index, 1);
    if (cell.entries.length === 0) {
      this.cells.delete(code);
      this.codesDirty = true;
    }
  }

  protected override onClear(): void {
    this.cells.clear();
    this.codes = [];
    this.codesDirty = false;
  }

  protected override searchBounds(bounds: Bounds): T[] {
    const found: SpatialEntry<T>[] = [];
    for (const cell of this.cells.values()) {
      if (!boxesIntersect(cell.bounds, bounds)) {
        continue;
      }
      for (const entry of cell.entries) {
        if (entry.active && pointInBounds(entry.point, bounds)) {
          found.push(entry);
        }
      }
    }
    found.sort((a, b) => a.seq - b.seq);
    return found.map((entry) => entry.value);
  }

  protected override nearestCandidates(
    point: Point,
    k: number,
  ): DistanceCandidate<T>[] {
    if (!this.euclidean || this.cells.size === 0) {
      return this.scanNearest(point, k);
    }
    // Visit cells nearest-first: O(c) to measure every cell and heapify, then one O(log c) pop per
    // visited cell. Map order is insertion order, so a far-to-near insertion history would
    // otherwise defeat pruning and scan every bucket (O(n) instead of O(c + b)). Once the nearest
    // remaining cell can be pruned, so can every later one.
    const cells: LinearCell<T>[] = [];
    const distances: number[] = [];
    for (const cell of this.cells.values()) {
      cells.push(cell);
      distances.push(boundsDistance(point, cell.bounds));
    }
    const heap = new CellHeap(distances);
    const collector = new NearestCollector<T>(k);
    while (heap.size > 0) {
      const index = heap.pop();
      if (
        collector.full &&
        exceedsPruneBound(distances[index] as number, collector.threshold)
      ) {
        break;
      }
      for (const entry of (cells[index] as LinearCell<T>).entries) {
        if (entry.active) {
          collector.add(
            entry.value,
            this.distance(point, entry.point),
            entry.seq,
          );
        }
      }
    }
    return collector.results();
  }

  protected override rangeCandidates(
    point: Point,
    radius: number,
  ): DistanceCandidate<T>[] {
    if (!this.euclidean || this.cells.size === 0) {
      return this.scanRange(point, radius);
    }
    const found: DistanceCandidate<T>[] = [];
    for (const cell of this.cells.values()) {
      if (exceedsPruneBound(boundsDistance(point, cell.bounds), radius)) {
        continue;
      }
      for (const entry of cell.entries) {
        if (!entry.active) {
          continue;
        }
        const distance = this.distance(point, entry.point);
        if (withinRadius(distance, radius)) {
          found.push({ value: entry.value, distance, seq: entry.seq });
        }
      }
    }
    return this.sortedCandidates(found);
  }

  protected override validateStructure(): true | string {
    // Never mutates: a stale (dirty) code cache is checked against a freshly sorted copy instead
    // of being refreshed in place.
    const codes = this.codesDirty ? this.sortedCellCodes() : this.codes;
    if (this._size === 0) {
      return this.cells.size === 0 && codes.length === 0
        ? true
        : "linear quadtree is not empty";
    }
    if (this.cells.size === 0) {
      return "linear quadtree has no cells";
    }
    if (codes.length !== this.cells.size) {
      return "linear quadtree code index length does not match its cells";
    }
    let previous: bigint | null = null;
    let active = 0;
    const unclaimed = this.liveEntrySet();
    for (const code of codes) {
      if (previous !== null && previous >= code) {
        return "linear quadtree codes are not strictly increasing";
      }
      previous = code;
      const cell = this.cells.get(code);
      if (cell === undefined) {
        return "linear quadtree code index references a missing cell";
      }
      if (cell.code !== code) {
        return "linear quadtree cell code does not match its key";
      }
      if (
        !this.sameBounds(
          cell.bounds,
          mortonCellBounds(code, this.bounds, this.maxDepth),
        )
      ) {
        return "linear quadtree cell bounds do not match its code";
      }
      if (cell.entries.length === 0) {
        return "linear quadtree has an empty cell";
      }
      for (const entry of cell.entries) {
        if (!entry.active) {
          return "linear quadtree cell contains an inactive entry";
        }
        if (
          mortonCode(entry.point, this.bounds, this.maxDepth) !== code
        ) {
          return "linear quadtree entry is stored in the wrong cell";
        }
        const claimed = this.claimEntry(entry, unclaimed);
        if (claimed !== true) {
          return claimed;
        }
        active++;
      }
    }
    if (active !== this._size || unclaimed.size !== 0) {
      return `linear quadtree has ${active} active entries but size is ${this._size}`;
    }
    return true;
  }

  protected override rebuild(): void {
    this.cells.clear();
    this.codes = [];
    this.codesDirty = true;
    for (const entry of this.activeEntries()) {
      this.addEntry(entry);
    }
  }

  /** O(c log c) only after the cell set changed; otherwise reuses the cached code order. */
  private ensureCodes(): void {
    if (!this.codesDirty) {
      return;
    }
    this.codes = this.sortedCellCodes();
    this.codesDirty = false;
  }

  /** O(c log c): a fresh ascending copy of the occupied cell codes. */
  private sortedCellCodes(): bigint[] {
    return [...this.cells.keys()].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  }

  private addEntry(entry: SpatialEntry<T>): void {
    const code = mortonCode(entry.point, this.bounds, this.maxDepth);
    let cell = this.cells.get(code);
    if (cell === undefined) {
      cell = new LinearCell(
        code,
        mortonCellBounds(code, this.bounds, this.maxDepth),
      );
      this.cells.set(code, cell);
      this.codesDirty = true;
    }
    cell.entries.push(entry);
  }

  private sameBounds(a: Bounds, b: Bounds): boolean {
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
}
