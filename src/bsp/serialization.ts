import {
  parseSerialized,
  readArray,
  readInteger,
  readNumber,
  readString,
  readValue,
  serializeRecord,
} from "../core/index.ts";
import type { Point } from "../core/index.ts";

import {
  MIN_DIMENSIONS,
  normalizePlane,
  normalizePolygon,
  validatePoint,
} from "./geometry.ts";
import type {
  Plane,
  Polygon,
  SplitterStrategy,
} from "./types.ts";

const SPLITTERS: readonly SplitterStrategy[] = [
  "first",
  "random",
  "best",
  "longest",
];

/** Validated serialized contents of a BSP tree. */
export interface BSPPayload<T> {
  dimensions: number;
  epsilon: number;
  splitter: SplitterStrategy;
  entries: Array<[Polygon, T]>;
}

/** O(1): rejects any value that is not a supported splitter strategy. */
export function isSplitterStrategy(
  value: unknown,
): value is SplitterStrategy {
  return (
    typeof value === "string" &&
    (SPLITTERS as readonly string[]).includes(value)
  );
}

/** O(1): serializes one polygon, including its optional caller data. */
function serializePolygon(polygon: Polygon): Record<string, unknown> {
  const record: Record<string, unknown> = {
    vertices: polygon.vertices.map((vertex) => [...vertex]),
    plane: {
      normal: [...polygon.plane.normal],
      offset: polygon.plane.offset,
    },
  };
  if (polygon.data !== undefined) {
    record["data"] = polygon.data;
  }
  return record;
}

/** O(n·v·d): serializes the active logical entries in insertion order. */
export function serializeBSP<T>(
  dimensions: number,
  epsilon: number,
  splitter: SplitterStrategy,
  entries: ReadonlyArray<[Polygon, T]>,
): string {
  const payload: Array<[Record<string, unknown>, T]> = [];
  for (const [polygon, value] of entries) {
    if (value === undefined) {
      throw new TypeError("Cannot serialize an undefined value");
    }
    payload.push([serializePolygon(polygon), value]);
  }
  return serializeRecord("BSPTree", {
    dimensions,
    epsilon,
    splitter,
    entries: payload,
  });
}

/** O(1): validates a serialized plane object without trusting its normalization. */
function readPlane(value: unknown, dimensions: number, name: string): Plane {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError(`${name} must be an object with normal and offset`);
  }
  const record = value as { normal?: unknown; offset?: unknown };
  const normal: Point = validatePoint(
    record.normal,
    dimensions,
    `${name}.normal`,
  );
  if (
    typeof record.offset !== "number" ||
    !Number.isFinite(record.offset)
  ) {
    throw new TypeError(`${name}.offset must be a finite number`);
  }
  return normalizePlane(
    { normal, offset: record.offset },
    dimensions,
    name,
  );
}

/**
 * O(size of json): parses a serialized BSP tree and validates every polygon, including that each
 * vertex lies on its plane under `planarityEpsilon` (the serialized epsilon when omitted) and is
 * not degenerate. Every malformed payload throws `TypeError`, including a point of the wrong
 * dimension (which the shared point validator reports as `RangeError` for caller arguments).
 */
export function readBSPPayload<T>(
  json: unknown,
  planarityEpsilon?: number,
): BSPPayload<T> {
  try {
    return readPayload<T>(json, planarityEpsilon);
  } catch (error) {
    if (error instanceof RangeError) {
      throw new TypeError(error.message);
    }
    throw error;
  }
}

/** O(size of json): the unwrapped body of `readBSPPayload`. */
function readPayload<T>(
  json: unknown,
  planarityEpsilon: number | undefined,
): BSPPayload<T> {
  const record = parseSerialized(json, "BSPTree");
  const dimensions = readInteger(record, "dimensions");
  if (
    dimensions !== 0 &&
    (dimensions < MIN_DIMENSIONS || !Number.isInteger(dimensions))
  ) {
    throw new TypeError(
      `dimensions must be 0 or at least ${MIN_DIMENSIONS}`,
    );
  }
  const epsilon = readNumber(record, "epsilon");
  if (epsilon < 0) {
    throw new TypeError("epsilon must be non-negative");
  }
  const rawSplitter = readString(record, "splitter");
  if (!isSplitterStrategy(rawSplitter)) {
    throw new TypeError("splitter must be first, random, best, or longest");
  }
  const raw = readArray(record, "entries");
  if (dimensions === 0 && raw.length !== 0) {
    throw new TypeError("an empty tree must not contain entries");
  }
  const entries: Array<[Polygon, T]> = [];
  for (let index = 0; index < raw.length; index++) {
    const pair = raw[index];
    if (!Array.isArray(pair) || pair.length !== 2) {
      throw new TypeError(`entries[${index}] must be a [polygon, value] pair`);
    }
    const polygonRecord = pair[0];
    if (
      polygonRecord === null ||
      typeof polygonRecord !== "object" ||
      Array.isArray(polygonRecord)
    ) {
      throw new TypeError(`entries[${index}][0] must be a polygon object`);
    }
    const source = polygonRecord as {
      vertices?: unknown;
      plane?: unknown;
      data?: unknown;
    };
    if (!Array.isArray(source.vertices) || source.vertices.length < 3) {
      throw new TypeError(
        `entries[${index}][0].vertices must contain at least three points`,
      );
    }
    const plane = readPlane(
      source.plane,
      dimensions,
      `entries[${index}][0].plane`,
    );
    const polygon: Polygon = {
      vertices: source.vertices.map((vertex, vertexIndex) =>
        validatePoint(
          vertex,
          dimensions,
          `entries[${index}][0].vertices[${vertexIndex}]`,
        ),
      ),
      plane,
    };
    if (source.data !== undefined) {
      polygon.data = source.data;
    }
    const value = readValue<T>(pair[1], `entries[${index}][1]`);
    entries.push([
      normalizePolygon(
        polygon,
        dimensions,
        `entries[${index}][0]`,
        planarityEpsilon ?? epsilon,
      ),
      value,
    ]);
  }
  return {
    dimensions,
    epsilon,
    splitter: rawSplitter,
    entries,
  };
}
