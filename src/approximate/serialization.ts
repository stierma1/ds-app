import {
  parseSerialized,
  readArray,
  readInteger,
  readNumber,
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
  const epsilon = validateEpsilon(readNumber(record, "epsilon"), "epsilon");
  const raw = readArray(record, "entries");
  const entries: Array<[Point, T]> = [];
  for (let index = 0; index < raw.length; index++) {
    const pair = raw[index];
    if (!Array.isArray(pair) || pair.length !== 2) {
      throw new TypeError(`entries[${index}] must be a [point, value] pair`);
    }
    const point = validatePoint(pair[0], dimensions, `entries[${index}][0]`);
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
  const epsilon = validateEpsilon(readNumber(record, "epsilon"), "epsilon");
  const raw = readArray(record, "points");
  const points: Point[] = [];
  for (let index = 0; index < raw.length; index++) {
    points.push(validatePoint(raw[index], dimensions, `points[${index}]`));
  }
  return { dimensions, epsilon, points, record };
}
