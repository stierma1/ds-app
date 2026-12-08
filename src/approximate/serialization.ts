import {
  parseSerialized,
  readArray,
  readInteger,
  readNumber,
  readOptionalInteger,
  readValue,
  serializeRecord,
} from "../core/index.ts";
import type { Point } from "../core/index.ts";
import { validatePoint } from "../spatial/geometry.ts";
import type { SpatialEntry } from "../spatial/types.ts";

import { validateEpsilon } from "./geometry.ts";

/** Parsed approximate payload: the schema fields plus the raw record for optional extras. */
export interface ApproximatePayload<T> {
  dimensions: number;
  epsilon: number;
  entries: Array<[Point, T]>;
  record: Record<string, unknown>;
}

/**
 * O(n·d): validates every stored value and writes the shared approximate payload
 * `{ type, version, dimensions, epsilon, ...extra, entries }`.
 */
export function serializeApproximateEntries<T>(
  type: string,
  dimensions: number,
  epsilon: number,
  entries: ReadonlyArray<SpatialEntry<T>>,
  extra: Record<string, unknown> = {},
): string {
  const payload: Array<[number[], T]> = [];
  for (const entry of entries) {
    if (entry.value === undefined) {
      throw new TypeError("Cannot serialize an undefined value");
    }
    payload.push([[...entry.point], entry.value]);
  }
  return serializeRecord(type, { dimensions, epsilon, ...extra, entries: payload });
}

/**
 * O(size of json): parses and validates an approximate spatial payload. Every entry must be a
 * `[point, value]` pair whose point matches the recorded dimension; the epsilon must be finite and
 * non-negative.
 */
export function readApproximateEntries<T>(
  json: unknown,
  type: string,
): ApproximatePayload<T> {
  const record = parseSerialized(json, type);
  const dimensions = readInteger(record, "dimensions");
  if (dimensions < 1) {
    throw new TypeError("dimensions must be a positive integer");
  }
  const epsilon = readEpsilon(record);
  const raw = readArray(record, "entries");
  const entries: Array<[Point, T]> = [];
  for (let index = 0; index < raw.length; index++) {
    const pair = raw[index];
    if (!Array.isArray(pair) || pair.length !== 2) {
      throw new TypeError(`entries[${index}] must be a [point, value] pair`);
    }
    const point = readPoint(pair[0], dimensions, `entries[${index}][0]`);
    const value = readValue<T>(pair[1], `entries[${index}][1]`);
    entries.push([point, value]);
  }
  return { dimensions, epsilon, entries, record };
}

/** Parsed epsilon-kernel payload. */
export interface KernelPayload {
  dimensions: number;
  epsilon: number;
  points: Point[];
  record: Record<string, unknown>;
}

/**
 * O(k·d): serializes the kernel's points as `{ type, version, dimensions, epsilon, points }`.
 */
export function serializeKernelPoints(
  type: string,
  dimensions: number,
  epsilon: number,
  points: ReadonlyArray<Point>,
): string {
  const payload = points.map((point) => [...point]);
  return serializeRecord(type, { dimensions, epsilon, points: payload });
}

/**
 * O(size of json): parses and validates a kernel payload. Every point must be finite and match the
 * recorded dimension, and the epsilon must be non-negative.
 */
export function readKernelPoints(json: unknown, type: string): KernelPayload {
  const record = parseSerialized(json, type);
  const dimensions = readInteger(record, "dimensions");
  if (dimensions < 1) {
    throw new TypeError("dimensions must be a positive integer");
  }
  const epsilon = readEpsilon(record);
  const raw = readArray(record, "points");
  const points: Point[] = [];
  const seen = new Set<string>();
  for (let index = 0; index < raw.length; index++) {
    const point = readPoint(raw[index], dimensions, `points[${index}]`);
    const key = point.join(",");
    if (seen.has(key)) {
      throw new TypeError(`points[${index}] duplicates an earlier kernel point`);
    }
    seen.add(key);
    points.push(point);
  }
  return { dimensions, epsilon, points, record };
}

/** O(1): the payload epsilon; a malformed value is reported as `TypeError`. */
function readEpsilon(record: Record<string, unknown>): number {
  const epsilon = readNumber(record, "epsilon");
  try {
    return validateEpsilon(epsilon);
  } catch (error) {
    throw new TypeError(error instanceof Error ? error.message : "invalid epsilon");
  }
}

/** O(d): a payload point; a wrong dimension is malformed input and reported as `TypeError`. */
function readPoint(value: unknown, dimensions: number, name: string): number[] {
  try {
    return validatePoint(value, dimensions, name);
  } catch (error) {
    throw new TypeError(error instanceof Error ? error.message : `invalid ${name}`);
  }
}

/**
 * O(1): an optional structural size (`leafSize`, `maxDepth`); absent yields `undefined`, and a
 * non-integer or a value below one is malformed and throws `TypeError`.
 */
export function readStructuralOption(
  record: Record<string, unknown>,
  key: string,
): number | undefined {
  const value = readOptionalInteger(record, key);
  if (value !== undefined && value < 1) {
    throw new TypeError(`${key} must be at least 1`);
  }
  return value;
}
