import type { Bounds, Point } from "../core/index.ts";
import { QuadtreeBase, requireDimensions } from "./base.ts";
import {
  boxDistanceSquared,
  boxesIntersect,
  mortonCellBounds,
  mortonCode,
} from "./geometry.ts";
import {
  NearestCollector,
  pointInBounds,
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

/** O(log c): inserts a code into the sorted code index, ignoring duplicates. */
function insertCode(codes: bigint[], code: bigint): void {
  let lo = 0;
  let hi = codes.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if ((codes[mid] as bigint) < code) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (codes[lo] === code) {
    return;
  }
  codes.splice(lo, 0, code);
}

/** O(log c): removes a code from the sorted code index. */
function removeCode(codes: bigint[], code: bigint): void {
  let lo = 0;
  let hi = codes.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if ((codes[mid] as bigint) < code) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (codes[lo] === code) {
    codes.splice(lo, 1);
  }
}

/**
 * Linear quadtree: occupied leaves are stored as Morton-coded cells in a sorted code index plus a
 * code-to-bucket map. There are no child pointers, so the representation is compact and can be
 * written out in code order. Duplicates share a cell bucket, and queries use each cell's decoded
 * box for pruning before an exact point test.
 */
export class LinearQuadtree<T> extends QuadtreeBase<T> {
  private readonly cells = new Map<bigint, LinearCell<T>>();
  private codes: bigint[] = [];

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

  /** O(1): the code of the leaf cell that stores `point`. */
  mortonCode(point: Point): bigint {
    return mortonCode(point, this.bounds, this.maxDepth);
  }

  /** O(c): occupied Morton codes in ascending order. */
  codesInOrder(): bigint[] {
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
      removeCode(this.codes, code);
    }
  }

  protected override onClear(): void {
    this.cells.clear();
    this.codes = [];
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
    const collector = new NearestCollector<T>(k);
    for (const cell of this.cells.values()) {
      if (
        collector.full &&
        boxDistanceSquared(point, cell.bounds) > collector.threshold ** 2
      ) {
        continue;
      }
      for (const entry of cell.entries) {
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
      if (boxDistanceSquared(point, cell.bounds) > radius * radius) {
        continue;
      }
      for (const entry of cell.entries) {
        if (!entry.active) {
          continue;
        }
        const distance = this.distance(point, entry.point);
        if (distance <= radius) {
          found.push({ value: entry.value, distance, seq: entry.seq });
        }
      }
    }
    return this.sortedCandidates(found);
  }

  protected override validateStructure(): true | string {
    if (this._size === 0) {
      return this.cells.size === 0 && this.codes.length === 0
        ? true
        : "linear quadtree is not empty";
    }
    if (this.cells.size === 0) {
      return "linear quadtree has no cells";
    }
    if (this.codes.length !== this.cells.size) {
      return "linear quadtree code index length does not match its cells";
    }
    let previous: bigint | null = null;
    let active = 0;
    for (const code of this.codes) {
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
        active++;
      }
    }
    if (active !== this._size) {
      return `linear quadtree has ${active} active entries but size is ${this._size}`;
    }
    return true;
  }

  protected override rebuild(): void {
    this.cells.clear();
    this.codes = [];
    for (const entry of this.activeEntries()) {
      this.addEntry(entry);
    }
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
      insertCode(this.codes, code);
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
