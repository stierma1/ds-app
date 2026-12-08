import { resolveRandomSource } from "../core/index.ts";
import type { Point } from "../core/index.ts";

import {
  coordinateTolerance,
  distanceSquared,
  EPSILON,
  readPoint,
  segmentIntersection,
  sweepSlabOrders,
  yAtX,
} from "./geometry.ts";
import type { XY } from "./geometry.ts";
import type {
  LocationOptions,
  SegmentId,
  TrapezoidalMap,
  TrapezoidalMapLocation,
} from "./types.ts";

interface Segment {
  readonly a: XY;
  readonly b: XY;
  readonly minX: number;
  readonly maxX: number;
  readonly minY: number;
  readonly maxY: number;
  readonly vertical: boolean;
}

interface Slab {
  readonly x0: number;
  readonly x1: number;
  readonly spanning: number[];
  readonly base: number;
}

/** O(n²): throws RangeError when the input has a proper crossing or collinear overlap. */
function assertNonCrossing(segments: readonly Segment[]): void {
  for (let i = 0; i < segments.length; i++) {
    const a = segments[i] as Segment;
    for (let j = i + 1; j < segments.length; j++) {
      const b = segments[j] as Segment;
      const intersection = segmentIntersection(a.a, a.b, b.a, b.b);
      if (intersection.kind === "overlap") {
        throw new RangeError("segments must not overlap");
      }
      if (
        intersection.kind === "point" &&
        intersection.t > EPSILON &&
        intersection.t < 1 - EPSILON &&
        intersection.u > EPSILON &&
        intersection.u < 1 - EPSILON
      ) {
        throw new RangeError("segments must not cross");
      }
    }
  }
}

function makeSegment(a: XY, b: XY): Segment {
  const tolerance = coordinateTolerance(a, b);
  if (distanceSquared(a, b) <= tolerance * tolerance) {
    throw new RangeError("segment must have positive length");
  }
  return {
    a,
    b,
    minX: Math.min(a[0], b[0]),
    maxX: Math.max(a[0], b[0]),
    minY: Math.min(a[1], b[1]),
    maxY: Math.max(a[1], b[1]),
    vertical: a[0] === b[0],
  };
}

/**
 * Vertical-slab point-location structure for a set of non-crossing segments. The sweep-built
 * slabs split the plane at every segment endpoint; each slab keeps its segments in vertical order,
 * so a query uses two binary searches.
 */
class SlabTrapezoidalMap implements TrapezoidalMap {
  readonly segmentCount: number;
  readonly trapezoidCount: number;
  private readonly segments: Segment[];
  private readonly xs: number[];
  private readonly slabs: Slab[] = [];
  private readonly tolerance: number;

  private constructor(segments: Segment[]) {
    this.segments = segments;
    this.segmentCount = segments.length;
    const xs = new Set<number>();
    for (const segment of segments) {
      xs.add(segment.a[0]);
      xs.add(segment.b[0]);
    }
    this.xs = [...xs].sort((a, b) => a - b);
    let magnitude = 0;
    for (const segment of segments) {
      magnitude = Math.max(
        magnitude,
        Math.abs(segment.a[0]),
        Math.abs(segment.a[1]),
        Math.abs(segment.b[0]),
        Math.abs(segment.b[1]),
      );
    }
    this.tolerance = Number.EPSILON * magnitude * 64;
    this.buildSlabs();
    // Id 0 is the single unbounded region outside every slab; slab intervals are numbered 1..S.
    this.trapezoidCount =
      this.slabs.reduce(
        (total, slab) => total + slab.spanning.length + 1,
        0,
      ) + 1;
  }

  static create(input: readonly (readonly [Point, Point])[], options?: LocationOptions): SlabTrapezoidalMap {
    if (!Array.isArray(input)) {
      throw new TypeError("segments must be an array of [point, point] pairs");
    }
    if (options !== undefined && options !== null && typeof options !== "object") {
      throw new TypeError("options must be an object");
    }
    if (options?.rng !== undefined) {
      resolveRandomSource(options.rng);
    }
    const segments: Segment[] = [];
    for (let index = 0; index < input.length; index++) {
      const pair = input[index];
      if (!Array.isArray(pair) || pair.length !== 2) {
        throw new TypeError(`segments[${index}] must be a [point, point] pair`);
      }
      const a = readPoint(pair[0], `segments[${index}][0]`);
      const b = readPoint(pair[1], `segments[${index}][1]`);
      segments.push(makeSegment(a, b));
    }
    assertNonCrossing(segments);
    return new SlabTrapezoidalMap(segments);
  }

  /**
   * O(n²) worst case: splits the plane at every endpoint x and sweeps once from left to right,
   * keeping the spanning segments of the current slab in vertical order (see `sweepSlabOrders`).
   * Stacked long segments put Θ(n) segments in every slab, so the slab table holds O(n²) entries.
   */
  private buildSlabs(): void {
    const orders = sweepSlabOrders(this.segments, this.xs);
    let base = 0;
    for (let index = 0; index < orders.length; index++) {
      const spanning = orders[index] as number[];
      this.slabs.push({
        x0: this.xs[index] as number,
        x1: this.xs[index + 1] as number,
        spanning,
        base,
      });
      base += spanning.length + 1;
    }
  }

  /**
   * O(1): coordinate tolerance for a query. Both terms are about 64 ulps of a coordinate, so the
   * tolerance is a distance; it is never multiplied by another coordinate (that made it grow with
   * the square of the magnitude and swallowed unit-size features translated far from the origin).
   */
  private queryTolerance(point: XY): number {
    return Math.max(
      this.tolerance,
      Number.EPSILON * Math.max(Math.abs(point[0]), Math.abs(point[1])) * 64,
    );
  }

  /** O(log n): the open slab containing `x`, or undefined on a slab boundary or outside all slabs. */
  private findSlab(x: number): Slab | undefined {
    const tolerance = Math.max(this.tolerance, Number.EPSILON * Math.abs(x) * 64);
    let lo = 0;
    let hi = this.xs.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const value = this.xs[mid] as number;
      if (Math.abs(value - x) <= tolerance) {
        return undefined;
      }
      if (value < x) {
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    if (lo <= 0 || lo >= this.xs.length) {
      return undefined;
    }
    return this.slabs[lo - 1];
  }

  /** O(n): direct above/below scan used on slab boundaries and degenerate queries. */
  private scan(point: XY): TrapezoidalMapLocation {
    let above: SegmentId | undefined;
    let below: SegmentId | undefined;
    let aboveY = Number.POSITIVE_INFINITY;
    let belowY = Number.NEGATIVE_INFINITY;
    let belowCount = 0;
    const boundary = this.queryTolerance(point);
    for (let index = 0; index < this.segments.length; index++) {
      const segment = this.segments[index] as Segment;
      if (segment.vertical) {
        if (Math.abs(point[0] - segment.a[0]) > boundary) {
          continue;
        }
        if (segment.maxY < point[1] - boundary) {
          belowCount++;
          if (segment.maxY > belowY) {
            belowY = segment.maxY;
            below = index;
          }
        } else if (segment.minY > point[1] + boundary) {
          if (segment.minY < aboveY) {
            aboveY = segment.minY;
            above = index;
          }
        }
        continue;
      }
      if (
        point[0] < segment.minX - boundary ||
        point[0] > segment.maxX + boundary
      ) {
        continue;
      }
      const y = yAtX(segment.a, segment.b, point[0]);
      if (y < point[1] - boundary) {
        belowCount++;
        if (y > belowY) {
          belowY = y;
          below = index;
        }
      } else if (y > point[1] + boundary) {
        if (y < aboveY) {
          aboveY = y;
          above = index;
        }
      }
    }
    return { above, below, trapezoid: belowCount };
  }

  /** O(log n) inside a slab; O(n) on a slab boundary or within tolerance of a segment (direct scan). */
  locate(point: Point): TrapezoidalMapLocation {
    const query = readPoint(point);
    if (this.segments.length === 0) {
      return { above: undefined, below: undefined, trapezoid: 0 };
    }
    const slab = this.findSlab(query[0]);
    if (slab === undefined) {
      const boundarySlab = this.findBoundarySlab(query[0]);
      if (boundarySlab !== undefined) {
        // Above/below must include segments ending exactly on this x (and vertical segments), so
        // use the direct scan; the trapezoid id still comes from the adjacent slab.
        const location = this.scan(query);
        return {
          above: location.above,
          below: location.below,
          trapezoid: this.slabTrapezoid(boundarySlab, query),
        };
      }
      const location = this.scan(query);
      return {
        above: location.above,
        below: location.below,
        trapezoid: 0,
      };
    }
    return this.locateInSlab(slab, query);
  }

  /** O(log n): locates `query` inside one slab's vertical interval decomposition. */
  private locateInSlab(slab: Slab, query: XY): TrapezoidalMapLocation {
    const spanning = slab.spanning;
    const boundary = this.queryTolerance(query);
    let lo = 0;
    let hi = spanning.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      const segment = this.segments[spanning[mid] as number] as Segment;
      const y = yAtX(segment.a, segment.b, query[0]);
      const difference = y - query[1];
      if (Math.abs(difference) <= boundary) {
        const location = this.scan(query);
        return {
          above: location.above,
          below: location.below,
          trapezoid: this.slabTrapezoid(slab, query),
        };
      }
      if (difference < 0) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return {
      above: lo < spanning.length ? spanning[lo] : undefined,
      below: lo > 0 ? spanning[lo - 1] : undefined,
      trapezoid: slab.base + lo + 1,
    };
  }

  /** O(log n): the 1-based trapezoid id of `query` within `slab`, regardless of boundary hits. */
  private slabTrapezoid(slab: Slab, query: XY): number {
    const spanning = slab.spanning;
    let lo = 0;
    let hi = spanning.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      const segment = this.segments[spanning[mid] as number] as Segment;
      const difference = yAtX(segment.a, segment.b, query[0]) - query[1];
      if (difference < 0) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return slab.base + lo + 1;
  }

  /**
   * O(log n): the slab to use for an `x` that lies exactly on a slab boundary. The right slab is
   * preferred (falling back to the left at the last boundary) so boundary trapezoids use their
   * own ids instead of colliding with the linear-scan fallback count.
   */
  private findBoundarySlab(x: number): Slab | undefined {
    const tolerance = Math.max(this.tolerance, Number.EPSILON * Math.abs(x) * 64);
    let lo = 0;
    let hi = this.xs.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const value = this.xs[mid] as number;
      if (Math.abs(value - x) <= tolerance) {
        if (mid < this.slabs.length) {
          return this.slabs[mid];
        }
        return mid > 0 ? this.slabs[mid - 1] : undefined;
      }
      if (value < x) {
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    return undefined;
  }

  /** O(n²): revalidates the segment set and the per-slab vertical order. */
  validate(): true | string {
    const seen = new Set<string>();
    for (let index = 0; index < this.segments.length; index++) {
      const segment = this.segments[index] as Segment;
      if (!Number.isFinite(segment.a[0]) || !Number.isFinite(segment.a[1])) {
        return `segment ${index} has a non-finite endpoint`;
      }
      if (!Number.isFinite(segment.b[0]) || !Number.isFinite(segment.b[1])) {
        return `segment ${index} has a non-finite endpoint`;
      }
      const key = `${segment.a[0]},${segment.a[1]},${segment.b[0]},${segment.b[1]}`;
      if (seen.has(key)) {
        return `segment ${index} is duplicated`;
      }
      seen.add(key);
    }
    try {
      assertNonCrossing(this.segments);
    } catch (error) {
      return error instanceof Error ? error.message : "segments cross";
    }
    if (this.slabs.length !== Math.max(0, this.xs.length - 1)) {
      return "slab count does not match the endpoint coordinates";
    }
    let expectedBase = 0;
    for (let slabIndex = 0; slabIndex < this.slabs.length; slabIndex++) {
      const slab = this.slabs[slabIndex] as Slab;
      if (slab.x0 !== this.xs[slabIndex] || slab.x1 !== this.xs[slabIndex + 1] || !(slab.x0 < slab.x1)) {
        return `slab ${slabIndex} has corrupted bounds`;
      }
      if (slab.base !== expectedBase) {
        return `slab ${slabIndex} has a corrupted trapezoid base`;
      }
      expectedBase += slab.spanning.length + 1;
      // Membership: exactly the non-vertical segments whose x-range covers the slab.
      const members = new Set<number>(slab.spanning);
      if (members.size !== slab.spanning.length) {
        return `slab ${slabIndex} lists a segment twice`;
      }
      for (let index = 0; index < this.segments.length; index++) {
        const segment = this.segments[index] as Segment;
        const spans = !segment.vertical && segment.minX <= slab.x0 && segment.maxX >= slab.x1;
        if (spans !== members.has(index)) {
          return `slab ${slabIndex} has a corrupted spanning set`;
        }
      }
    }
    if (expectedBase + 1 !== this.trapezoidCount) {
      return "trapezoid count is corrupted";
    }
    for (const slab of this.slabs) {
      const midX = (slab.x0 + slab.x1) / 2;
      for (let index = 1; index < slab.spanning.length; index++) {
        const previous = this.segments[slab.spanning[index - 1] as number] as Segment;
        const current = this.segments[slab.spanning[index] as number] as Segment;
        if (
          yAtX(previous.a, previous.b, midX) >
          yAtX(current.a, current.b, midX)
        ) {
          return "slab segment order is corrupted";
        }
      }
    }
    return true;
  }
}

/** O(n²) validation: builds a slab-based point-location structure over non-crossing segments. */
export function buildTrapezoidalMap(
  segments: Array<[Point, Point]>,
  options?: LocationOptions,
): TrapezoidalMap {
  return SlabTrapezoidalMap.create(segments, options);
}
