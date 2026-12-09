import {
  parseSerialized,
  readArray,
  readInteger,
  readValue,
  serializeRecord,
} from "../core/index.ts";
import type { Point } from "../core/index.ts";

import { validatePoint } from "./geometry.ts";
import type { SpatialEntry } from "./types.ts";

/**
 * O(n·d): validates every stored value, then emits the shared `{ type, version, dimensions,
 * entries }` payload. Points are copied so the serialized form cannot alias live entries.
 */
export function serializeSpatialEntries<T>(
  type: string,
  dimensions: number,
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
  return serializeRecord(type, { dimensions, ...extra, entries: payload });
}

/**
 * O(size of json): parses and validates a spatial payload. Every entry must be a `[point, value]`
 * pair whose point matches the recorded dimension and contains only finite coordinates.
 */
export function readSpatialEntries<T>(
  json: unknown,
  type: string,
): { dimensions: number; entries: Array<[Point, T]> } {
  const record = parseSerialized(json, type);
  const dimensions = readInteger(record, "dimensions");
  if (dimensions < 1) {
    throw new TypeError("dimensions must be a positive integer");
  }
  const raw = readArray(record, "entries");
  const entries: Array<[Point, T]> = [];
  for (let index = 0; index < raw.length; index++) {
    const pair = raw[index];
    if (!Array.isArray(pair) || pair.length !== 2) {
      throw new TypeError(`entries[${index}] must be a [point, value] pair`);
    }
    let point: number[];
    try {
      point = validatePoint(pair[0], dimensions, `entries[${index}][0]`);
    } catch (error) {
      // A malformed payload is always a TypeError (common contract), even when the same check on
      // a live argument (wrong dimension) is a RangeError.
      throw new TypeError(error instanceof Error ? error.message : "malformed point");
    }
    const value = readValue<T>(pair[1], `entries[${index}][1]`);
    entries.push([point, value]);
  }
  return { dimensions, entries };
}
