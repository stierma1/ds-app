/**
 * PHASE 6 — shared adapter plumbing for the spatial point indexes.
 *
 * Everything here is UI-side glue: point parsing for the operation forms, the "last query"
 * memory that the visualizers highlight, and small result formatters. The library itself
 * stores points as `readonly number[]` (see `src/core/spatial.ts`), always length `dimensions`.
 *
 * The adapters in this folder build every index with `dimensions: 2`, so points arrive from the
 * UI as `[x, y]` JSON, `{"x": 4, "y": 6}`, or free text `4, 6`. `parsePoint` accepts all three.
 */
import { euclideanDistance, euclideanDistanceSquared } from "@ds/spatial/index.ts";
import type { ParamDescriptor, StaticMethodDescriptor } from "../../registry/types.ts";
import { labelOf } from "../../viz/index.ts";
import type { Pt } from "./spatial-viz.ts";

/* -------------------------------------------------------------------------- */
/* Point parsing                                                               */
/* -------------------------------------------------------------------------- */

const POINT_HINT = 'a point such as [4.5, 6.1], {"x": 4.5, "y": 6.1} or 4.5, 6.1';

function coordinatesOf(raw: unknown): number[] | null {
  if (Array.isArray(raw)) {
    return raw.every((item) => typeof item === "number") ? (raw as number[]) : null;
  }
  if (typeof raw === "object" && raw !== null) {
    const record = raw as { x?: unknown; y?: unknown };
    if (typeof record.x === "number" && typeof record.y === "number") {
      return [record.x, record.y];
    }
    return null;
  }
  return null;
}

/**
 * Turn one UI value into a point of exactly `dimensions` finite coordinates.
 * Throws a TypeError with the accepted shapes so the form shows a useful message.
 */
export function parsePoint(raw: unknown, dimensions = 2, name = "point"): number[] {
  let coordinates: number[] | null = null;
  if (typeof raw === "string") {
    const text = raw.trim();
    if (text.startsWith("[") || text.startsWith("{")) {
      try {
        coordinates = coordinatesOf(JSON.parse(text) as unknown);
      } catch {
        coordinates = null;
      }
    }
    if (coordinates === null) {
      const parts = text.split(/[,\s]+/).filter((part) => part.length > 0);
      if (parts.length === dimensions && parts.every((part) => Number.isFinite(Number(part)))) {
        coordinates = parts.map(Number);
      }
    }
  } else {
    coordinates = coordinatesOf(raw);
  }

  if (coordinates === null || coordinates.length !== dimensions) {
    throw new TypeError(`${name} must be ${dimensions}-D: ${POINT_HINT}`);
  }
  if (!coordinates.every((value) => Number.isFinite(value))) {
    throw new TypeError(`${name} coordinates must be finite numbers`);
  }
  return [...coordinates];
}

/** Required point parameter: `kind: "string"` plus a parser, because free text is the input. */
export function pointParam(name: string, description: string): ParamDescriptor {
  return {
    name,
    type: "Point (x, y)",
    required: true,
    kind: "string",
    placeholder: "[4.5, 6.1]",
    description,
    parse: (raw) => parsePoint(raw, 2, name),
  };
}

/** Optional point parameter (blank means omitted). */
export function optionalPointParam(name: string, description: string): ParamDescriptor {
  return {
    name,
    type: "Point (x, y)",
    required: false,
    kind: "string",
    placeholder: "(optional)",
    description,
    parse: (raw) => parsePoint(raw, 2, name),
  };
}

export interface NumberParamOptions {
  required?: boolean;
  integer?: boolean;
  defaultValue?: string;
  placeholder?: string;
}

/** Shared numeric parameter descriptor (k, radius, dimensions, ...). */
export function numberParam(
  name: string,
  type: string,
  description: string,
  options: NumberParamOptions = {},
): ParamDescriptor {
  const required = options.required ?? true;
  return {
    name,
    type,
    required,
    kind: options.integer === false ? "number" : "integer",
    default: options.defaultValue,
    placeholder: options.placeholder ?? (required ? "1" : "(optional)"),
    description,
  };
}

/* -------------------------------------------------------------------------- */
/* Entry lists for build()/deserialize()                                       */
/* -------------------------------------------------------------------------- */

export type LabeledPoint = [number[], unknown];

/**
 * Accept `[[ [x, y], value ], ...]`, `[ [x, y], ... ]`, or `[{x, y, value?}, ...]`.
 * Points without an explicit value get the label `P1`, `P2`, ...
 */
export function parseEntries(raw: unknown, dimensions = 2): LabeledPoint[] {
  if (!Array.isArray(raw)) {
    throw new TypeError(
      'points must be a JSON array like [[[1, 2], "A"], [[3, 4], "B"]] or [[1, 2], [3, 4]]',
    );
  }
  return raw.map((item, index) => {
    if (Array.isArray(item) && item.length === 2 && Array.isArray(item[0])) {
      return [parsePoint(item[0], dimensions, `points[${index}][0]`), item[1]];
    }
    if (Array.isArray(item) && item.length === dimensions) {
      return [parsePoint(item, dimensions, `points[${index}]`), `P${index + 1}`];
    }
    if (typeof item === "object" && item !== null) {
      const record = item as { x?: unknown; y?: unknown; value?: unknown };
      const point = parsePoint([record.x, record.y], dimensions, `points[${index}]`);
      return [point, record.value ?? `P${index + 1}`];
    }
    throw new TypeError(`points[${index}] is not a point: ${POINT_HINT}`);
  });
}

/* -------------------------------------------------------------------------- */
/* Last-query memory (per live instance)                                       */
/* -------------------------------------------------------------------------- */

export interface QueryHit {
  value: unknown;
  distance: number;
}

export type SpatialQuery =
  | { kind: "nearest"; point: number[]; k: number; hits: QueryHit[]; visited: Pt[] }
  | { kind: "radius"; point: number[]; radius: number; hits: QueryHit[]; visited: Pt[] }
  | { kind: "box"; min: number[]; max: number[]; hits: QueryHit[]; visited: Pt[] };

const lastQueries = new WeakMap<object, SpatialQuery>();

/** Record (or, with `undefined`, clear) the query the visualizer should highlight. */
export function rememberQuery(instance: object, query: SpatialQuery | undefined): void {
  if (query === undefined) {
    lastQueries.delete(instance);
    return;
  }
  lastQueries.set(instance, query);
}

export function recallQuery(instance: object): SpatialQuery | undefined {
  return lastQueries.get(instance);
}

/** Number of points the last query reported (0 when there is no remembered query). */
export function queryCount(instance: object): number {
  return recallQuery(instance)?.hits.length ?? 0;
}

/** One-line description of the remembered query, for captions. */
export function describeQuery(query: SpatialQuery | undefined): string {
  if (query === undefined) return "no query yet";
  switch (query.kind) {
    case "nearest":
      return `nearest(${formatPoint(query.point)}, k=${query.k}) → ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`;
    case "radius":
      return `range(${formatPoint(query.point)}, r=${trimNumber(query.radius)}) → ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`;
    case "box":
      return `search([${formatPoint(query.min)}, ${formatPoint(query.max)}]) → ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`;
  }
}

/* -------------------------------------------------------------------------- */
/* Formatting                                                                  */
/* -------------------------------------------------------------------------- */

/** Compact number: 4 instead of 4.0, at most two decimals. */
export function trimNumber(value: number): string {
  if (!Number.isFinite(value)) return String(value);
  if (Number.isInteger(value)) return String(value);
  return Number(value.toFixed(2)).toString();
}

/** `(4.5, 6.1)` */
export function formatPoint(point: readonly number[]): string {
  return `(${point.map((value) => trimNumber(value)).join(", ")})`;
}

/** `A d=1.41 · C d=2.24 · F d=3.16` for NearestResult[]; falls back to the values. */
export function formatHits(value: unknown): string {
  if (!Array.isArray(value)) return labelOf(value);
  if (value.length === 0) return "no results";
  const hits = value.map((item) => {
    if (typeof item === "object" && item !== null && "distance" in item) {
      const result = item as { value: unknown; distance: number };
      return `${labelOf(result.value)} d=${trimNumber(result.distance)}`;
    }
    return labelOf(item);
  });
  return `${value.length} result${value.length === 1 ? "" : "s"}: ${hits.join(" · ")}`;
}

/** Keep hit ordering but drop duplicate values (box queries report values, not distances). */
export function hitsFromResults(results: readonly { value: unknown; distance: number }[]): QueryHit[] {
  return results.map((result) => ({ value: result.value, distance: result.distance }));
}

/** Distance from the nearest point of a box to `point` (0 inside) — for box-query captions. */
export function distanceToBox(point: readonly number[], min: readonly number[], max: readonly number[]): number {
  let sum = 0;
  for (let axis = 0; axis < point.length; axis++) {
    const value = point[axis] as number;
    const lo = min[axis] as number;
    const hi = max[axis] as number;
    const delta = value < lo ? lo - value : value > hi ? value - hi : 0;
    sum += delta * delta;
  }
  return Math.sqrt(sum);
}

/* -------------------------------------------------------------------------- */
/* Runtime access to the stored entries                                        */
/* -------------------------------------------------------------------------- */

export interface StoredEntry {
  point: number[];
  value: unknown;
  active: boolean;
}

/**
 * Read the live entry list off a point index. `entries` is `protected` in the library (not
 * `#private`), so it is reachable at runtime; adapters fall back to `toArray()` when a future
 * refactor hides it. No nodes are invented: every drawn point is a stored entry.
 */
export function spatialEntries(instance: object): StoredEntry[] {
  const entries = (instance as { entries?: StoredEntry[] }).entries;
  if (!Array.isArray(entries)) return [];
  return entries.filter((entry) => entry.active !== false);
}

/** Convert a library point to the toolkit's `{x, y}` (extra dimensions are ignored). */
export function toXY(point: readonly number[]): Pt {
  return { x: (point[0] as number) ?? 0, y: (point[1] as number) ?? 0 };
}

/* -------------------------------------------------------------------------- */
/* Shared statics: the module's distance helpers                               */
/* -------------------------------------------------------------------------- */

/**
 * `euclideanDistance` / `euclideanDistanceSquared` are module-level exports of the spatial
 * package, not methods of any index. Presenting them as statics on the spatial pages makes them
 * runnable (and shows that a custom metric must satisfy the metric axioms).
 */
export const distanceStatics: readonly StaticMethodDescriptor[] = [
  {
    name: "euclideanDistance",
    signature: "euclideanDistance(a: Point, b: Point): number",
    doc: "Straight-line distance between two points; the default metric of every point index.",
    params: [
      pointParam("a", "First point."),
      pointParam("b", "Second point."),
    ],
    invoke: (args) => euclideanDistance(args[0] as number[], args[1] as number[]),
    resultKind: "number",
  },
  {
    name: "euclideanDistanceSquared",
    signature: "euclideanDistanceSquared(a: Point, b: Point): number",
    doc: "Squared straight-line distance, which avoids the square root and orders neighbours identically.",
    params: [
      pointParam("a", "First point."),
      pointParam("b", "Second point."),
    ],
    invoke: (args) => euclideanDistanceSquared(args[0] as number[], args[1] as number[]),
    resultKind: "number",
  },
];
