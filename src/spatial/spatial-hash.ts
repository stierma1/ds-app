import type { Bounds, Point } from "../core/index.ts";
import { parseSerialized, readNumber } from "../core/index.ts";

import { PointIndexBase } from "./base.ts";
import {
  pointInBounds,
  pruneTolerance,
  withinRadius,
} from "./geometry.ts";
import type { DistanceCandidate } from "./geometry.ts";
import {
  readSpatialEntries,
  serializeSpatialEntries,
} from "./serialization.ts";
import type {
  SpatialEntry,
  SpatialHashOptions,
} from "./types.ts";

/** Upper bound on enumerated cells per query before falling back to a linear scan. */
const MAX_CELL_SCAN = 200_000;

/** O(1): validates the cell edge length. */
function resolveCellSize(value: number | undefined): number {
  if (value === undefined) {
    return 1;
  }
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError("cellSize must be a finite number");
  }
  if (value <= 0) {
    throw new RangeError("cellSize must be positive");
  }
  return value;
}

/**
 * Spatial hash over fixed-size axis-aligned cells. Each point maps to one cell; orthogonal box and
 * Euclidean radius queries enumerate only the intersecting cells and then apply the exact
 * predicate. A cell enumeration that would explode (very small cells or huge query boxes) falls
 * back to an exact linear scan, so results are always complete.
 *
 * Custom metrics do not define a bounding box around a radius query, so radius and nearest queries
 * use exact linear scans in that case. Nearest-neighbour search is linear for every metric because
 * cell distance is not a metric lower bound in arbitrary dimensions.
 */
export class SpatialHash<T> extends PointIndexBase<T> {
  readonly cellSize: number;
  private readonly _cells = new Map<string, SpatialEntry<T>[]>();

  /** O(1); requires `dimensions` and accepts an optional metric and cell size. */
  constructor(options: SpatialHashOptions) {
    super(options);
    this.cellSize = resolveCellSize(options.cellSize);
  }

  /**
   * O(n): validates a serialized spatial hash and reindexes it. The metric is a function and is
   * not serialized; pass it through `options` when it is not Euclidean.
   */
  static deserialize<T>(
    json: unknown,
    options?: SpatialHashOptions,
  ): SpatialHash<T> {
    const record = parseSerialized(json, "SpatialHash");
    const payload = readSpatialEntries<T>(record, "SpatialHash");
    const serializedCellSize = resolveCellSize(readNumber(record, "cellSize"));
    const dimensions = options?.dimensions ?? payload.dimensions;
    if (
      options?.dimensions !== undefined &&
      options.dimensions !== payload.dimensions
    ) {
      throw new TypeError("dimensions do not match the serialized value");
    }
    if (
      options?.cellSize !== undefined &&
      options.cellSize !== serializedCellSize
    ) {
      throw new TypeError("cellSize does not match the serialized value");
    }
    const hash = new SpatialHash<T>({
      ...(options ?? {}),
      dimensions,
      cellSize: serializedCellSize,
    });
    hash.build(payload.entries);
    return hash;
  }

  /** O(n): replaces the contents and reindexes every point. */
  build(points: Iterable<readonly [Point, T]>): void {
    this.load(points);
    for (const entry of this.entries) {
      if (entry.active) {
        this.addEntry(entry);
      }
    }
  }

  protected override get serializationType(): string {
    return "SpatialHash";
  }

  /** O(n): includes the configured cell size in the shared spatial payload. */
  override serialize(): string {
    return serializeSpatialEntries(
      this.serializationType,
      this.dimensions,
      this.activeEntries(),
      { cellSize: this.cellSize },
    );
  }

  protected override onInsert(entry: SpatialEntry<T>): void {
    this.addEntry(entry);
  }

  protected override onDelete(entry: SpatialEntry<T>): void {
    this.removeEntry(entry);
  }

  protected override onClear(): void {
    this._cells.clear();
  }

  protected override searchBounds(bounds: Bounds): T[] {
    const found = this.collectCells(bounds);
    if (found === null) {
      return this.scanBounds(bounds);
    }
    found.sort((a, b) => a.seq - b.seq);
    return found.map((entry) => entry.value);
  }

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
    if (!this.euclidean) {
      return this.scanRange(point, radius);
    }
    const min = new Array<number>(this.dimensions);
    const max = new Array<number>(this.dimensions);
    const pad = pruneTolerance(radius);
    for (let index = 0; index < this.dimensions; index++) {
      const coordinate = point[index] as number;
      // Widen by a rounding slack so a point exactly on the radius boundary is never assigned to
      // a cell just outside the enumerated index range; the exact distance test still filters.
      min[index] = coordinate - radius - pad;
      max[index] = coordinate + radius + pad;
    }
    const found = this.collectCells({ min, max });
    if (found === null) {
      return this.scanRange(point, radius);
    }
    const candidates: DistanceCandidate<T>[] = [];
    for (const entry of found) {
      if (!entry.active) {
        continue;
      }
      const distance = this.distance(point, entry.point);
      if (withinRadius(distance, radius)) {
        candidates.push({ value: entry.value, distance, seq: entry.seq });
      }
    }
    return this.sortedCandidates(candidates);
  }

  protected override validateStructure(): true | string {
    const active = new Set<SpatialEntry<T>>();
    for (const entry of this.entries) {
      if (entry.active) {
        active.add(entry);
      }
    }

    const seen = new Set<SpatialEntry<T>>();
    let count = 0;
    for (const [key, bucket] of this._cells) {
      if (!Array.isArray(bucket) || bucket.length === 0) {
        return "spatial hash contains an empty cell";
      }
      for (const entry of bucket) {
        if (!entry.active) {
          return "spatial hash cell contains an inactive entry";
        }
        if (!active.has(entry)) {
          return "spatial hash cell contains an unknown entry";
        }
        if (seen.has(entry)) {
          return "spatial hash stores an entry more than once";
        }
        seen.add(entry);
        if (this.cellKey(entry.point) !== key) {
          return "spatial hash entry is in the wrong cell";
        }
        count++;
      }
    }
    if (count !== this._size) {
      return `spatial hash has ${count} indexed entries but size is ${this._size}`;
    }
    return true;
  }

  /** O(n): inserts one entry into its cell. */
  private addEntry(entry: SpatialEntry<T>): void {
    const key = this.cellKey(entry.point);
    const bucket = this._cells.get(key);
    if (bucket === undefined) {
      this._cells.set(key, [entry]);
    } else {
      bucket.push(entry);
    }
  }

  /** O(n): removes one entry identity from its cell. */
  private removeEntry(entry: SpatialEntry<T>): void {
    const key = this.cellKey(entry.point);
    const bucket = this._cells.get(key);
    if (bucket === undefined) {
      return;
    }
    const index = bucket.indexOf(entry);
    if (index < 0) {
      return;
    }
    bucket.splice(index, 1);
    if (bucket.length === 0) {
      this._cells.delete(key);
    }
  }

  /** O(d): quantized cell key for a point. */
  private cellKey(point: Point): string {
    let key = "";
    for (let index = 0; index < this.dimensions; index++) {
      if (index > 0) {
        key += ",";
      }
      key += String(Math.floor((point[index] as number) / this.cellSize));
    }
    return key;
  }

  /**
   * O(cells + k): every active entry inside the box, or `null` when the cell enumeration would
   * exceed the scan budget.
   */
  private collectCells(bounds: Bounds): SpatialEntry<T>[] | null {
    const minimums = new Array<number>(this.dimensions);
    const maximums = new Array<number>(this.dimensions);
    let total = 1;
    for (let index = 0; index < this.dimensions; index++) {
      const min = Math.floor((bounds.min[index] as number) / this.cellSize);
      const max = Math.floor((bounds.max[index] as number) / this.cellSize);
      // Above 2^53 successive integers are not representable, so a cell odometer cannot advance
      // and would loop forever. Such queries fall back to the exact linear scan.
      if (
        !Number.isFinite(min) ||
        !Number.isFinite(max) ||
        !Number.isSafeInteger(min) ||
        !Number.isSafeInteger(max)
      ) {
        return null;
      }
      minimums[index] = min;
      maximums[index] = max;
      const span = max - min + 1;
      if (span < 1 || !Number.isSafeInteger(span)) {
        return null;
      }
      total *= span;
      if (total > MAX_CELL_SCAN || !Number.isFinite(total)) {
        return null;
      }
    }
    // Enumerating a cell costs about as much as testing one stored entry, so enumerate only while
    // the box spans no more cells than the scan would touch entries: the query then costs
    // O(min(cells, n) + k). Comparing against the number of occupied cells instead would send a
    // small box near one dense cell to the full O(n) scan.
    if (total > this.entries.length) {
      return null;
    }

    const found: SpatialEntry<T>[] = [];
    const indices = minimums.slice();
    let key = "";
    while (true) {
      key = indices.join(",");
      const bucket = this._cells.get(key);
      if (bucket !== undefined) {
        for (const entry of bucket) {
          if (entry.active && pointInBounds(entry.point, bounds)) {
            found.push(entry);
          }
        }
      }

      let dimension = this.dimensions - 1;
      while (dimension >= 0) {
        indices[dimension] = (indices[dimension] as number) + 1;
        if ((indices[dimension] as number) <= (maximums[dimension] as number)) {
          break;
        }
        indices[dimension] = minimums[dimension] as number;
        dimension--;
      }
      if (dimension < 0) {
        break;
      }
    }
    return found;
  }
}
