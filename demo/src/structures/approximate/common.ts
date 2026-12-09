/**
 * PHASE 6 — shared UI glue for the `approximate` module (Part 21).
 *
 * `src/approximate/` deliberately exposes no node handles: `ApproximateKdTree._root`,
 * `BBDTree._root` and `EpsilonKernel._kernel` are TypeScript-`private` fields that survive to
 * runtime, so the adapters read them defensively. Everything else here is UI-side: the
 * "last query" memory (the library has no query log), exact brute force used to CHECK the
 * approximation — never to replace it — and 2-D geometry for the kernel hull.
 */
import { euclideanDistance } from "@ds/spatial/index.ts";
import type { StoredEntry } from "../spatial/shared.ts";
import { valueLabel } from "../spatial/spatial-viz.ts";

/* -------------------------------------------------------------------------- */
/* Query memory (per live instance)                                            */
/* -------------------------------------------------------------------------- */

export interface ApproxHit {
  value: unknown;
  distance: number;
  point: number[];
}

export type ApproxQuery =
  | {
      kind: "nearest";
      point: number[];
      k: number;
      epsilon: number;
      hits: ApproxHit[];
      /** Brute-force true nearest over the same live entries; `undefined` when empty. */
      exact: ApproxHit | undefined;
    }
  | {
      kind: "box";
      min: number[];
      max: number[];
      count: number;
      /** ε the search actually ran with; absent on records written before this field existed. */
      epsilon?: number;
      /** Whether `epsilon` came from the query argument or from the construction value. */
      epsilonSource?: "query" | "construction";
    }
  | {
      kind: "annulus";
      center: number[];
      inner: number;
      outer: number;
      hits: ApproxHit[];
    }
  | { kind: "kernel"; candidates: number[][] };

const lastQueries = new WeakMap<object, ApproxQuery>();

export function rememberApprox(instance: object, query: ApproxQuery | undefined): void {
  if (query === undefined) lastQueries.delete(instance);
  else lastQueries.set(instance, query);
}

export function recallApprox(instance: object): ApproxQuery | undefined {
  return lastQueries.get(instance);
}

export function clearApprox(instance: object): void {
  lastQueries.delete(instance);
}

/* -------------------------------------------------------------------------- */
/* Brute force (verification only)                                             */
/* -------------------------------------------------------------------------- */

/** O(n): true nearest entry under Euclidean distance, ties by insertion order. */
export function bruteNearest(
  entries: readonly StoredEntry[],
  point: readonly number[],
): ApproxHit | undefined {
  let best: ApproxHit | undefined;
  for (const entry of entries) {
    const distance = euclideanDistance(point, entry.point);
    if (best === undefined || distance < best.distance) {
      best = { value: entry.value, distance, point: [...entry.point] };
    }
  }
  return best;
}

/** O(n): point coordinates for every live entry, keyed by display label. */
export function pointsByLabel(entries: readonly StoredEntry[]): Map<string, number[]> {
  const map = new Map<string, number[]>();
  for (const entry of entries) map.set(valueLabel(entry.value), entry.point);
  return map;
}

/** `returned / exact` (1 when both are zero). Undefined when the true distance is zero. */
export function distanceRatio(returned: number, exact: number): number | undefined {
  if (exact === 0) return returned === 0 ? 1 : undefined;
  return returned / exact;
}

/* -------------------------------------------------------------------------- */
/* 2-D geometry                                                                */
/* -------------------------------------------------------------------------- */

export interface Rect {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

/** O(d): Euclidean distance from a point to the nearest point of an axis-aligned rect. */
export function distanceToRect(point: readonly number[], rect: Rect): number {
  const dx = point[0] < rect.minX ? rect.minX - point[0] : point[0] > rect.maxX ? point[0] - rect.maxX : 0;
  const dy = point[1] < rect.minY ? rect.minY - point[1] : point[1] > rect.maxY ? point[1] - rect.maxY : 0;
  return Math.hypot(dx, dy);
}

function cross(a: readonly number[], b: readonly number[], c: readonly number[]): number {
  return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

/**
 * O(n log n): convex hull (Andrew's monotone chain, CCW) of 2-D points.
 * The kernel is the exact hull in 2-D, so this is a layout of real kernel points, not a
 * reconstruction of a subset the library did not expose.
 */
export function hull2D(points: readonly (readonly number[])[]): number[][] {
  const unique = new Map<string, number[]>();
  for (const point of points) unique.set(point.join(","), [...point]);
  const sorted = [...unique.values()].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (sorted.length <= 2) return sorted;
  const lower: number[][] = [];
  for (const point of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], point) <= 0) {
      lower.pop();
    }
    lower.push(point);
  }
  const upper: number[][] = [];
  for (let index = sorted.length - 1; index >= 0; index--) {
    const point = sorted[index];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], point) <= 0) {
      upper.pop();
    }
    upper.push(point);
  }
  lower.pop();
  upper.pop();
  return [...lower, ...upper];
}

/** O(h): point-in-convex-polygon by consistent cross-product signs (boundary counts as inside). */
export function pointInPolygon(point: readonly number[], polygon: readonly number[][]): boolean {
  if (polygon.length < 3) return false;
  let positive = false;
  let negative = false;
  for (let index = 0; index < polygon.length; index++) {
    const a = polygon[index];
    const b = polygon[(index + 1) % polygon.length];
    const side = cross(a, b, point);
    if (side > 1e-9) positive = true;
    else if (side < -1e-9) negative = true;
    if (positive && negative) return false;
  }
  return true;
}

/**
 * O(h): true when `point` lies in the hull's covered region. A degenerate hull (one or two
 * distinct points — e.g. a collinear candidate set) covers its point/segment, not a polygon.
 */
export function pointInHull(point: readonly number[], hull: readonly number[][]): boolean {
  if (hull.length === 0) return false;
  if (hull.length === 1) {
    return point[0] === hull[0][0] && point[1] === hull[0][1];
  }
  if (hull.length === 2) {
    const a = hull[0];
    const b = hull[1];
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const lengthSq = dx * dx + dy * dy;
    if (lengthSq === 0) return point[0] === a[0] && point[1] === a[1];
    let t = ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / lengthSq;
    t = Math.max(0, Math.min(1, t));
    return Math.hypot(point[0] - (a[0] + t * dx), point[1] - (a[1] + t * dy)) <= 1e-9;
  }
  return pointInPolygon(point, hull);
}

/** O(n): bounding box of a point list (all-zero box when empty). */
export function boundsOf(points: readonly (readonly number[])[]): Rect {
  if (points.length === 0) return { minX: 0, minY: 0, maxX: 0, maxY: 0 };
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const point of points) {
    minX = Math.min(minX, point[0]);
    minY = Math.min(minY, point[1]);
    maxX = Math.max(maxX, point[0]);
    maxY = Math.max(maxY, point[1]);
  }
  return { minX, minY, maxX, maxY };
}

/* -------------------------------------------------------------------------- */
/* Formatting                                                                  */
/* -------------------------------------------------------------------------- */

/** Compact distance with three significant decimals, no trailing zeros. */
export function fmt(value: number): string {
  if (!Number.isFinite(value)) return String(value);
  return Number(value.toFixed(3)).toString();
}

/** One-line rendering of an `ApproximateResult`. */
export function formatApproxResult(value: unknown): string {
  if (value === undefined) return "no result (index is empty)";
  if (typeof value !== "object" || value === null || !("distance" in value)) return valueLabel(value);
  const result = value as { value: unknown; distance: number; errorBound?: number };
  const bound = result.errorBound === undefined ? "" : ` · bound ≤ ${fmt(result.errorBound)}`;
  return `${valueLabel(result.value)} · d=${fmt(result.distance)}${bound}`;
}

/** One-line rendering of `ApproximateResult[]`. */
export function formatApproxResults(value: unknown): string {
  if (!Array.isArray(value)) return valueLabel(value);
  if (value.length === 0) return "no results";
  return value.map((item) => formatApproxResult(item)).join(" · ");
}
