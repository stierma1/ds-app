import { resolveRandomSource } from "../core/index.ts";
import type { Point } from "../core/index.ts";

import {
  distanceSquared,
  EPSILON,
  readPoint,
  segmentIntersection,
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
  if (distanceSquared(a, b) <= EPSILON * EPSILON) {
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
  private readonly segments: Segment[];
  private readonly xs: number[];
  private readonly slabs: Slab[] = [];

  private constructor(segments: Segment[]) {
    this.segments = segments;
    this.segmentCount = segments.length;
    const xs = new Set<number>();
    for (const segment of segments) {
      xs.add(segment.a[0]);
      xs.add(segment.b[0]);
    }
    this.xs = [...xs].sort((a, b) => a - b);
    this.buildSlabs();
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

  /** O(n log n): buckets every segment endpoint x and sorts the spanning segments per slab. */
  private buildSlabs(): void {
    let base = 0;
    for (let index = 0; index + 1 < this.xs.length; index++) {
      const x0 = this.xs[index] as number;
      const x1 = this.xs[index + 1] as number;
      const midX = (x0 + x1) / 2;
      const spanning: number[] = [];
      for (let s = 0; s < this.segments.length; s++) {
        const segment = this.segments[s] as Segment;
        if (segment.vertical) {
          continue;
        }
        if (segment.minX <= x0 + EPSILON && segment.maxX >= x1 - EPSILON) {
          spanning.push(s);
        }
      }
      spanning.sort((a, b) => {
        const left = this.segments[a] as Segment;
        const right = this.segments[b] as Segment;
        return yAtX(left.a, left.b, midX) - yAtX(right.a, right.b, midX) || a - b;
      });
      this.slabs.push({ x0, x1, spanning, base });
      base += spanning.length + 1;
    }
  }

  /** O(1): index of the open slab containing `x`, or undefined on a slab boundary. */
  private findSlab(x: number): Slab | undefined {
    let lo = 0;
    let hi = this.xs.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const value = this.xs[mid] as number;
      if (Math.abs(value - x) <= EPSILON) {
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
    const boundary = EPSILON * Math.max(1, Math.abs(point[1]));
    for (let index = 0; index < this.segments.length; index++) {
      const segment = this.segments[index] as Segment;
      if (segment.vertical) {
        if (Math.abs(point[0] - segment.a[0]) > EPSILON) {
          continue;
        }
        if (segment.maxY < point[1] - EPSILON) {
          belowCount++;
          if (segment.maxY > belowY) {
            belowY = segment.maxY;
            below = index;
          }
        } else if (segment.minY > point[1] + EPSILON) {
          if (segment.minY < aboveY) {
            aboveY = segment.minY;
            above = index;
          }
        }
        continue;
      }
      if (
        point[0] < segment.minX - EPSILON ||
        point[0] > segment.maxX + EPSILON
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

  /** O(log n) expected on the built slabs, O(n) on a slab boundary. */
  locate(point: Point): TrapezoidalMapLocation {
    const query = readPoint(point);
    if (this.segments.length === 0) {
      return { above: undefined, below: undefined, trapezoid: 0 };
    }
    const slab = this.findSlab(query[0]);
    if (slab === undefined) {
      return this.scan(query);
    }
    const spanning = slab.spanning;
    const boundary = EPSILON * Math.max(1, Math.abs(query[1]));
    let lo = 0;
    let hi = spanning.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      const segment = this.segments[spanning[mid] as number] as Segment;
      const y = yAtX(segment.a, segment.b, query[0]);
      const difference = y - query[1];
      if (Math.abs(difference) <= boundary) {
        return this.scan(query);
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
      trapezoid: slab.base + lo,
    };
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
