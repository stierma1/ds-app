import { buildTrapezoidalMap } from "../../pslg/index.ts";
import type { TrapezoidalMap } from "../../pslg/index.ts";
import {
  normalizePolygon,
  readPoint2D,
  signedRingArea,
} from "./geometry.ts";
import { pointInPolygon } from "./polygon.ts";
import type {
  Point2D,
  PointLocationOptions,
  PointLocationResult,
  Polygon2D,
  PolygonInput,
  PolygonRegion,
} from "./types.ts";

interface IndexedRegion {
  readonly id: string;
  readonly polygon: Polygon2D;
  readonly minX: number;
  readonly minY: number;
  readonly maxX: number;
  readonly maxY: number;
  readonly index: number;
}

interface SegmentOwner {
  readonly regionIndex: number;
  readonly dx: number;
}

function bboxOf(polygon: Polygon2D): {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
} {
  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  for (const point of polygon.outer) {
    minX = Math.min(minX, point[0]);
    minY = Math.min(minY, point[1]);
    maxX = Math.max(maxX, point[0]);
    maxY = Math.max(maxY, point[1]);
  }
  return { minX, minY, maxX, maxY };
}

/**
 * Point-location index over named polygon regions.
 *
 * Construction tries a Part 16 `TrapezoidalMap` over all boundary edges when the polygons form a
 * non-crossing planar subdivision (the common GIS layout). The slab map locates the segments
 * directly below and above a query in O(log n) typical, and the owning region is then verified
 * with an exact point-in-polygon test. When boundaries cross (overlapping regions) or one region
 * is nested inside another, the builder falls back to an axis-aligned bounding-box-filtered linear
 * scan, which is the correct general fallback and costs O(R) for `R` regions.
 */
export class PointLocationIndex {
  private readonly options: PointLocationOptions;
  private readonly regionMap = new Map<string, IndexedRegion>();
  private readonly regions: IndexedRegion[] = [];
  private map: TrapezoidalMap | null = null;
  private segmentOwners: SegmentOwner[] = [];
  private dirty = true;
  private nested = false;
  private _version = 0;

  constructor(
    regions?: Iterable<{ id: string; polygon: PolygonInput }>,
    options: PointLocationOptions = {},
  ) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("PointLocationIndex options must be an object");
    }
    if (
      options.rng !== undefined &&
      (!Number.isInteger(options.rng) || options.rng < 0)
    ) {
      throw new TypeError("rng must be a non-negative integer seed");
    }
    this.options = { ...options };
    if (regions !== undefined) {
      if (
        regions === null ||
        typeof regions !== "object" ||
        typeof (regions as { [Symbol.iterator]?: unknown })[Symbol.iterator] !==
          "function"
      ) {
        throw new TypeError("regions must be an iterable of { id, polygon }");
      }
      for (const region of regions) {
        if (
          region === null ||
          typeof region !== "object" ||
          typeof region.id !== "string" ||
          region.id.length === 0
        ) {
          throw new TypeError("each region needs a non-empty string id");
        }
        this.addRegion(region.id, region.polygon);
      }
    }
  }

  /** O(1): number of regions. */
  get size(): number {
    return this.regions.length;
  }

  /** O(1): mutation counter. */
  get version(): number {
    return this._version;
  }

  /** O(1): true when a region id is registered. */
  hasRegion(id: string): boolean {
    return this.regionMap.has(id);
  }

  /** O(1): normalized polygon of a region, if present. */
  getRegion(id: string): Polygon2D | undefined {
    return this.regionMap.get(id)?.polygon;
  }

  /** O(R): region ids in insertion order. */
  regionIds(): string[] {
    return this.regions.map((region) => region.id);
  }

  /** O(R): region snapshots in insertion order. */
  regionsList(): PolygonRegion[] {
    return this.regions.map((region) => ({
      id: region.id,
      polygon: region.polygon,
    }));
  }

  /** O(n): adds or replaces a named polygon region and invalidates the location structure. */
  addRegion(id: string, polygon: PolygonInput): Polygon2D {
    if (typeof id !== "string" || id.length === 0) {
      throw new TypeError("region id must be a non-empty string");
    }
    const normalized = normalizePolygon(polygon, `region ${id}`);
    const box = bboxOf(normalized);
    const existing = this.regionMap.get(id);
    if (existing !== undefined) {
      this.regions[existing.index] = {
        id,
        polygon: normalized,
        ...box,
        index: existing.index,
      };
    } else {
      const entry: IndexedRegion = {
        id,
        polygon: normalized,
        ...box,
        index: this.regions.length,
      };
      this.regions.push(entry);
      this.regionMap.set(id, entry);
    }
    // Rebuild the map entries for replacements.
    if (existing !== undefined) {
      this.regionMap.set(id, this.regions[existing.index] as IndexedRegion);
    }
    this.invalidate();
    return normalized;
  }

  /** Alias for {@link addRegion}. */
  setRegion(id: string, polygon: PolygonInput): Polygon2D {
    return this.addRegion(id, polygon);
  }

  /** O(1): removes a region; returns false when unknown. */
  removeRegion(id: string): boolean {
    const existing = this.regionMap.get(id);
    if (existing === undefined) {
      return false;
    }
    this.regionMap.delete(id);
    this.regions.splice(existing.index, 1);
    for (let index = existing.index; index < this.regions.length; index++) {
      const entry = this.regions[index] as IndexedRegion;
      const updated: IndexedRegion = { ...entry, index };
      this.regions[index] = updated;
      this.regionMap.set(entry.id, updated);
    }
    this.invalidate();
    return true;
  }

  /** Alias for {@link removeRegion}. */
  deleteRegion(id: string): boolean {
    return this.removeRegion(id);
  }

  /** O(R): clears every region and the derived location map. */
  clear(): void {
    this.regions.length = 0;
    this.regionMap.clear();
    this.map = null;
    this.segmentOwners = [];
    this.dirty = true;
    this._version++;
  }

  /**
   * O(log n + c) typical for a non-crossing subdivision, O(R) fallback: every region containing
   * `point` (interior or boundary), in insertion order.
   */
  locate(point: Point2D): PointLocationResult {
    const query = readPoint2D(point);
    this.ensureBuilt();
    const regions: string[] = [];
    const indices: number[] = [];
    if (this.regions.length === 0) {
      return { regions, indices };
    }
    if (this.map !== null && !this.nested) {
      const location = this.map.locate(query);
      const candidateIndexes = new Set<number>();
      for (const segmentId of [location.below, location.above]) {
        if (segmentId === undefined) continue;
        const owner = this.segmentOwners[segmentId];
        if (owner !== undefined) {
          candidateIndexes.add(owner.regionIndex);
        }
      }
      for (const index of [...candidateIndexes].sort((a, b) => a - b)) {
        const region = this.regions[index] as IndexedRegion;
        if (pointInPolygon(query, region.polygon) >= 0) {
          regions.push(region.id);
          indices.push(index);
        }
      }
      return { regions, indices };
    }
    for (const region of this.regions) {
      if (
        query[0] < region.minX ||
        query[0] > region.maxX ||
        query[1] < region.minY ||
        query[1] > region.maxY
      ) {
        continue;
      }
      if (pointInPolygon(query, region.polygon) >= 0) {
        regions.push(region.id);
        indices.push(region.index);
      }
    }
    return { regions, indices };
  }

  /** O(log n + c) typical: ids of regions containing `point`. */
  regionsAt(point: Point2D): string[] {
    return this.locate(point).regions;
  }

  /** O(log n + c) typical: true when at least one region contains `point`. */
  containsPoint(point: Point2D): boolean {
    return this.locate(point).regions.length > 0;
  }

  /** O(n + R): validates region polygons and, when built, the trapezoidal map. */
  validate(): true | string {
    for (const region of this.regions) {
      if (region.id.length === 0) {
        return "region has an empty id";
      }
      if (signedRingArea(region.polygon.outer) <= 0) {
        return `region ${region.id} outer ring is not counterclockwise`;
      }
      for (const hole of region.polygon.holes) {
        if (signedRingArea(hole) >= 0) {
          return `region ${region.id} has a non-clockwise hole`;
        }
      }
    }
    if (!this.dirty && this.map !== null) {
      const mapCheck = this.map.validate();
      if (mapCheck !== true) {
        return `trapezoidal map: ${mapCheck}`;
      }
    }
    return true;
  }

  private invalidate(): void {
    this.dirty = true;
    this._version++;
  }

  private ensureBuilt(): void {
    if (!this.dirty) return;
    this.dirty = false;
    this.map = null;
    this.segmentOwners = [];
    this.nested = false;
    for (let i = 0; i < this.regions.length; i++) {
      const a = this.regions[i] as IndexedRegion;
      for (let j = 0; j < this.regions.length; j++) {
        if (i === j) continue;
        const b = this.regions[j] as IndexedRegion;
        if (
          a.minX >= b.minX &&
          a.maxX <= b.maxX &&
          a.minY >= b.minY &&
          a.maxY <= b.maxY
        ) {
          this.nested = true;
          break;
        }
      }
      if (this.nested) break;
    }
    const segments: Array<[[number, number], [number, number]]> = [];
    const owners: SegmentOwner[] = [];
    for (const region of this.regions) {
      for (const ring of [region.polygon.outer, ...region.polygon.holes]) {
        for (let index = 0; index < ring.length; index++) {
          const a = ring[index] as Point2D;
          const b = ring[(index + 1) % ring.length] as Point2D;
          if (a[0] === b[0] && a[1] === b[1]) continue;
          segments.push([
            [a[0], a[1]],
            [b[0], b[1]],
          ]);
          owners.push({ regionIndex: region.index, dx: b[0] - a[0] });
        }
      }
    }
    try {
      this.map = buildTrapezoidalMap(
        segments,
        this.options.rng === undefined ? undefined : { rng: this.options.rng },
      );
      this.segmentOwners = owners;
    } catch {
      this.map = null;
      this.segmentOwners = [];
    }
  }
}

/** Alias matching the standalone point-location role. */
export const PointLocator = PointLocationIndex;
export type PointLocator = PointLocationIndex;
