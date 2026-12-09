import {
  parseSerialized,
  readArray,
  readInteger,
  readValue,
} from "../core/index.ts";
import type { Bounds, Point } from "../core/index.ts";
import {
  pointInBounds,
  validateBounds,
  validatePoint,
} from "../spatial/geometry.ts";

import type { QuadtreeOptions } from "./types.ts";

/** Validated serialized contents shared by every quadtree variant. */
export interface QuadtreePayload<T> {
  dimensions: 2 | 3;
  bounds: Bounds;
  maxDepth: number;
  leafCapacity: number;
  entries: Array<[Point, T]>;
}

/**
 * O(size of json): parses the common quadtree payload. The payload records its universe,
 * subdivision limits, and active entries in insertion order. Malformed input throws before any
 * structure is constructed.
 */
export function readQuadtreePayload<T>(
  json: unknown,
  type: string | readonly string[],
): QuadtreePayload<T> {
  const record = parseSerialized(json, type);
  const dimensions = readInteger(record, "dimensions");
  if (dimensions !== 2 && dimensions !== 3) {
    throw new TypeError("dimensions must be 2 or 3");
  }
  let bounds: Bounds;
  try {
    bounds = validateBounds(record["bounds"], dimensions);
  } catch (error) {
    if (error instanceof TypeError) {
      throw error;
    }
    const detail = error instanceof Error ? `: ${error.message}` : "";
    throw new TypeError(`serialized bounds are invalid${detail}`);
  }
  const maxDepth = readInteger(record, "maxDepth");
  if (maxDepth < 0 || maxDepth > 30) {
    throw new TypeError("maxDepth must be between 0 and 30");
  }
  const leafCapacity = readInteger(record, "leafCapacity");
  if (leafCapacity < 1) {
    throw new TypeError("leafCapacity must be at least 1");
  }
  const raw = readArray(record, "entries");
  const entries: Array<[Point, T]> = [];
  for (let index = 0; index < raw.length; index++) {
    const pair = raw[index];
    if (!Array.isArray(pair) || pair.length !== 2) {
      throw new TypeError(`entries[${index}] must be a [point, value] pair`);
    }
    let point: Point;
    try {
      point = validatePoint(
        pair[0],
        dimensions,
        `entries[${index}][0]`,
      );
    } catch (error) {
      if (error instanceof TypeError) {
        throw error;
      }
      const detail = error instanceof Error ? `: ${error.message}` : "";
      throw new TypeError(
        `entries[${index}][0] is not a valid point${detail}`,
      );
    }
    if (!pointInBounds(point, bounds)) {
      throw new TypeError(
        `entries[${index}][0] must lie inside the serialized universe`,
      );
    }
    const value = readValue<T>(pair[1], `entries[${index}][1]`);
    entries.push([point, value]);
  }
  return {
    dimensions: dimensions as 2 | 3,
    bounds,
    maxDepth,
    leafCapacity,
    entries,
  };
}

/**
 * O(1): merges caller-supplied deserialization options over a payload. A conflicting dimension
 * throws; the remaining fields fall back to the serialized values.
 */
export function resolveDeserializeOptions(
  payload: QuadtreePayload<unknown>,
  options: Partial<QuadtreeOptions> | undefined,
  name: string,
): QuadtreeOptions {
  if (
    options?.dimensions !== undefined &&
    options.dimensions !== payload.dimensions
  ) {
    throw new TypeError("dimensions do not match the serialized value");
  }
  return {
    dimensions: payload.dimensions,
    bounds: options?.bounds ?? payload.bounds,
    maxDepth: options?.maxDepth ?? payload.maxDepth,
    leafCapacity: options?.leafCapacity ?? payload.leafCapacity,
    ...(options?.metric === undefined ? {} : { metric: options.metric }),
  };
}

/** O(1): type guard used by the class constructors' option validation. */
export function assertQuadtreeOptions(
  options: QuadtreeOptions | undefined,
  name: string,
): QuadtreeOptions {
  if (options === null || typeof options !== "object") {
    throw new TypeError(`${name} requires a bounds option`);
  }
  return options;
}
