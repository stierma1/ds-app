import {
  parseSerialized,
  readArray,
  readInteger,
  readString,
  readValue,
} from "../core/index.ts";
import type { Bounds } from "../core/index.ts";
import { validateBounds } from "../spatial/geometry.ts";

import type {
  HilbertRTreeOptions,
  RPlusTreeOptions,
  RStarTreeOptions,
  RTreeOptions,
  RTreeSplit,
} from "./types.ts";

/** Validated serialized node capacities. */
export interface RTreeCapacityPayload {
  dimensions: number;
  maxEntries: number;
  minEntries: number;
}

/** Validated serialized contents of a generic R-tree. */
export interface RTreePayload<T> extends RTreeCapacityPayload {
  split: RTreeSplit;
  entries: Array<[Bounds, T]>;
}

/** Validated serialized contents of an R+-tree. */
export interface RPlusTreePayload<T> extends RTreeCapacityPayload {
  entries: Array<[Bounds, T]>;
}

/** Validated serialized contents of an R*-tree. */
export interface RStarTreePayload<T> extends RTreeCapacityPayload {
  entries: Array<[Bounds, T]>;
}

/** Validated serialized contents of a Hilbert R-tree. */
export interface HilbertRTreePayload<T> extends RTreeCapacityPayload {
  entries: Array<[Bounds, T]>;
}

/** O(size of json): parses and validates the capacity fields shared by R-tree variants. */
function readCapacityPayload(
  record: Record<string, unknown>,
): RTreeCapacityPayload {
  const dimensions = readInteger(record, "dimensions");
  if (dimensions < 1) {
    throw new TypeError("dimensions must be a positive integer");
  }
  const maxEntries = readInteger(record, "maxEntries");
  if (maxEntries < 2) {
    throw new TypeError("maxEntries must be at least 2");
  }
  const minEntries = readInteger(record, "minEntries");
  if (minEntries < 1 || minEntries > Math.ceil(maxEntries / 2)) {
    throw new TypeError(
      "minEntries must be between 1 and ceil(maxEntries / 2)",
    );
  }
  return { dimensions, maxEntries, minEntries };
}

/** O(size of entries): parses and validates the insertion-ordered [bounds, value] pairs. */
function readBoundsEntries<T>(
  record: Record<string, unknown>,
  dimensions: number,
): Array<[Bounds, T]> {
  const raw = readArray(record, "entries");
  const entries: Array<[Bounds, T]> = [];
  for (let index = 0; index < raw.length; index++) {
    const pair = raw[index];
    if (!Array.isArray(pair) || pair.length !== 2) {
      throw new TypeError(
        `entries[${index}] must be a [bounds, value] pair`,
      );
    }
    let bounds: Bounds;
    try {
      bounds = validateBounds(pair[0], dimensions);
    } catch (error) {
      if (error instanceof TypeError) {
        throw error;
      }
      const detail = error instanceof Error ? `: ${error.message}` : "";
      throw new TypeError(`entries[${index}][0] is invalid${detail}`);
    }
    const value = readValue<T>(pair[1], `entries[${index}][1]`);
    entries.push([bounds, value]);
  }
  return entries;
}

/**
 * O(size of json): parses and validates the generic R-tree payload. Entries are returned in
 * insertion order together with the node-capacity options. Malformed input throws before any
 * structure is constructed.
 */
export function readRTreePayload<T>(
  json: unknown,
  type: string,
): RTreePayload<T> {
  const record = parseSerialized(json, type);
  const capacity = readCapacityPayload(record);
  const split = readString(record, "split");
  if (split !== "quadratic" && split !== "linear" && split !== "rstar") {
    throw new TypeError('split must be "quadratic", "linear", or "rstar"');
  }
  return {
    ...capacity,
    split,
    entries: readBoundsEntries<T>(record, capacity.dimensions),
  };
}

/**
 * O(size of json): parses and validates the R+-tree payload. Entries are logical entries in
 * insertion order; duplicated physical copies are reconstructed by insertion.
 */
export function readRPlusTreePayload<T>(
  json: unknown,
  type: string,
): RPlusTreePayload<T> {
  const record = parseSerialized(json, type);
  const capacity = readCapacityPayload(record);
  return {
    ...capacity,
    entries: readBoundsEntries<T>(record, capacity.dimensions),
  };
}

/**
 * O(size of json): parses and validates the R*-tree payload. Entries are logical entries in
 * insertion order; the R* structure is reconstructed by insertion.
 */
export function readRStarTreePayload<T>(
  json: unknown,
  type: string,
): RStarTreePayload<T> {
  const record = parseSerialized(json, type);
  const capacity = readCapacityPayload(record);
  return {
    ...capacity,
    entries: readBoundsEntries<T>(record, capacity.dimensions),
  };
}

/**
 * O(size of json): parses and validates the Hilbert R-tree payload. Entries are logical entries in
 * insertion order; the Hilbert structure is reconstructed by insertion.
 */
export function readHilbertRTreePayload<T>(
  json: unknown,
  type: string,
): HilbertRTreePayload<T> {
  const record = parseSerialized(json, type);
  const capacity = readCapacityPayload(record);
  return {
    ...capacity,
    entries: readBoundsEntries<T>(record, capacity.dimensions),
  };
}

/**
 * O(1): merges caller-supplied deserialization options over a validated payload. A conflicting
 * dimension count throws; the other fields fall back to the serialized values.
 */
export function resolveRTreeDeserializeOptions(
  payload: RTreePayload<unknown>,
  options: Partial<RTreeOptions> | undefined,
  name: string,
): RTreeOptions {
  if (
    options?.dimensions !== undefined &&
    options.dimensions !== payload.dimensions
  ) {
    throw new TypeError("dimensions do not match the serialized value");
  }
  if (options !== undefined && (options === null || typeof options !== "object")) {
    throw new TypeError(`${name} deserialize options must be an object`);
  }
  const maxEntries = options?.maxEntries ?? payload.maxEntries;
  let minEntries: number;
  if (options?.minEntries !== undefined) {
    minEntries = options.minEntries;
  } else if (
    options?.maxEntries !== undefined &&
    options.maxEntries !== payload.maxEntries
  ) {
    // A caller overriding only the capacity expects the default fill for the new capacity,
    // not the payload's minimum which may be infeasible for the smaller node size.
    minEntries = Math.ceil(maxEntries / 2);
  } else {
    minEntries = payload.minEntries;
  }
  return {
    dimensions: payload.dimensions,
    maxEntries,
    minEntries,
    split: options?.split ?? payload.split,
  };
}

/**
 * O(1): merges caller-supplied deserialization options over a validated R+-tree payload. A
 * conflicting dimension count throws; when only `maxEntries` changes, the minimum fill falls back
 * to the default for the new capacity so the payload cannot force an infeasible occupancy.
 */
export function resolveRPlusTreeDeserializeOptions(
  payload: RPlusTreePayload<unknown>,
  options: Partial<RPlusTreeOptions> | undefined,
  name: string,
): RPlusTreeOptions {
  if (
    options?.dimensions !== undefined &&
    options.dimensions !== payload.dimensions
  ) {
    throw new TypeError("dimensions do not match the serialized value");
  }
  if (options !== undefined && (options === null || typeof options !== "object")) {
    throw new TypeError(`${name} deserialize options must be an object`);
  }
  const maxEntries = options?.maxEntries ?? payload.maxEntries;
  let minEntries: number;
  if (options?.minEntries !== undefined) {
    minEntries = options.minEntries;
  } else if (
    options?.maxEntries !== undefined &&
    options.maxEntries !== payload.maxEntries
  ) {
    minEntries = Math.ceil(maxEntries / 2);
  } else {
    minEntries = payload.minEntries;
  }
  return {
    dimensions: payload.dimensions,
    maxEntries,
    minEntries,
  };
}

/**
 * O(1): merges caller-supplied deserialization options over a validated R*-tree payload. A
 * conflicting dimension count throws; when only `maxEntries` changes, the minimum fill falls back
 * to the default for the new capacity so the payload cannot force an infeasible occupancy.
 */
export function resolveRStarTreeDeserializeOptions(
  payload: RStarTreePayload<unknown>,
  options: Partial<RStarTreeOptions> | undefined,
  name: string,
): RStarTreeOptions {
  if (
    options?.dimensions !== undefined &&
    options.dimensions !== payload.dimensions
  ) {
    throw new TypeError("dimensions do not match the serialized value");
  }
  if (options !== undefined && (options === null || typeof options !== "object")) {
    throw new TypeError(`${name} deserialize options must be an object`);
  }
  const maxEntries = options?.maxEntries ?? payload.maxEntries;
  let minEntries: number;
  if (options?.minEntries !== undefined) {
    minEntries = options.minEntries;
  } else if (
    options?.maxEntries !== undefined &&
    options.maxEntries !== payload.maxEntries
  ) {
    minEntries = Math.ceil(maxEntries / 2);
  } else {
    minEntries = payload.minEntries;
  }
  return {
    dimensions: payload.dimensions,
    maxEntries,
    minEntries,
  };
}

/**
 * O(1): merges caller-supplied deserialization options over a validated Hilbert R-tree payload. A
 * conflicting dimension count throws; when only `maxEntries` changes, the minimum fill falls back
 * to the default for the new capacity so the payload cannot force an infeasible occupancy.
 */
export function resolveHilbertRTreeDeserializeOptions(
  payload: HilbertRTreePayload<unknown>,
  options: Partial<HilbertRTreeOptions> | undefined,
  name: string,
): HilbertRTreeOptions {
  if (
    options?.dimensions !== undefined &&
    options.dimensions !== payload.dimensions
  ) {
    throw new TypeError("dimensions do not match the serialized value");
  }
  if (options !== undefined && (options === null || typeof options !== "object")) {
    throw new TypeError(`${name} deserialize options must be an object`);
  }
  const maxEntries = options?.maxEntries ?? payload.maxEntries;
  let minEntries: number;
  if (options?.minEntries !== undefined) {
    minEntries = options.minEntries;
  } else if (
    options?.maxEntries !== undefined &&
    options.maxEntries !== payload.maxEntries
  ) {
    minEntries = Math.ceil(maxEntries / 2);
  } else {
    minEntries = payload.minEntries;
  }
  return {
    dimensions: payload.dimensions,
    maxEntries,
    minEntries,
  };
}

/** Validated serialized contents of a bounding-volume hierarchy. */
export interface BVHPayload<T> {
  dimensions: number;
  build: import("./types.ts").BVHBuild;
  leafSize: number;
  entries: Array<[Bounds, T]>;
}

/**
 * O(size of json): parses and validates the BVH payload. Entries are logical entries in insertion
 * order; the tree itself is rebuilt with `build`. Malformed input throws TypeError before any
 * structure is constructed.
 */
export function readBVHPayload<T>(json: unknown, type: string): BVHPayload<T> {
  const record = parseSerialized(json, type);
  const dimensions = readInteger(record, "dimensions");
  if (dimensions < 1) {
    throw new TypeError("dimensions must be a positive integer");
  }
  const build = readString(record, "build");
  if (build !== "sah" && build !== "median" && build !== "lbvh") {
    throw new TypeError('build must be "sah", "median", or "lbvh"');
  }
  const leafSize = readInteger(record, "leafSize");
  if (leafSize < 1) {
    throw new TypeError("leafSize must be at least 1");
  }
  return {
    dimensions,
    build,
    leafSize,
    entries: readBoundsEntries<T>(record, dimensions),
  };
}

/**
 * O(1): merges caller-supplied deserialization options over a validated BVH payload. A conflicting
 * dimension count throws; `build` and `leafSize` fall back to the serialized values.
 */
export function resolveBVHDeserializeOptions(
  payload: BVHPayload<unknown>,
  options: Partial<import("./types.ts").BVHOptions> | undefined,
  name: string,
): import("./types.ts").BVHOptions {
  if (options !== undefined && (options === null || typeof options !== "object")) {
    throw new TypeError(`${name} deserialize options must be an object`);
  }
  if (
    options?.dimensions !== undefined &&
    options.dimensions !== payload.dimensions
  ) {
    throw new TypeError("dimensions do not match the serialized value");
  }
  return {
    dimensions: payload.dimensions,
    build: options?.build ?? payload.build,
    leafSize: options?.leafSize ?? payload.leafSize,
  };
}
