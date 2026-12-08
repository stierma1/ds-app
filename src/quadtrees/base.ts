import { assertDefined } from "../core/index.ts";
import type { Bounds, Point } from "../core/index.ts";
import { PointIndexBase } from "../spatial/base.ts";
import {
  pointInBounds,
  validateBounds,
  validatePoint,
} from "../spatial/geometry.ts";
import { serializeSpatialEntries } from "../spatial/serialization.ts";
import type { SpatialEntry } from "../spatial/types.ts";

import type { Quadtree, QuadtreeOptions } from "./types.ts";

const DEFAULT_MAX_DEPTH = 16;
const DEFAULT_LEAF_CAPACITY = 4;
const MAX_SUBDIVISION_DEPTH = 30;

/** Resolved construction options used by the shared base. */
export interface ResolvedQuadtreeOptions {
  dimensions: 2 | 3;
  bounds: Bounds;
  maxDepth: number;
  leafCapacity: number;
  metric: QuadtreeOptions["metric"];
}

/**
 * O(d): validates a quadtree options object. `bounds` is required and closed, `maxDepth` defaults
 * to 16 and is capped at 30, and `leafCapacity` defaults to 4.
 */
export function resolveQuadtreeOptions(
  options: QuadtreeOptions | undefined,
  name: string,
): ResolvedQuadtreeOptions {
  if (options === null || typeof options !== "object") {
    throw new TypeError(`${name} requires a bounds option`);
  }
  const dimensions = options.dimensions;
  if (typeof dimensions !== "number" || !Number.isInteger(dimensions)) {
    throw new TypeError("dimensions must be an integer");
  }
  if (dimensions !== 2 && dimensions !== 3) {
    throw new RangeError("dimensions must be 2 or 3");
  }
  const bounds = validateBounds(options.bounds, dimensions);
  const maxDepth = options.maxDepth ?? DEFAULT_MAX_DEPTH;
  if (typeof maxDepth !== "number" || !Number.isInteger(maxDepth)) {
    throw new TypeError("maxDepth must be an integer");
  }
  if (maxDepth < 0) {
    throw new RangeError("maxDepth must be non-negative");
  }
  if (maxDepth > MAX_SUBDIVISION_DEPTH) {
    throw new RangeError(
      `maxDepth must not exceed ${MAX_SUBDIVISION_DEPTH}`,
    );
  }
  const leafCapacity = options.leafCapacity ?? DEFAULT_LEAF_CAPACITY;
  if (
    typeof leafCapacity !== "number" ||
    !Number.isInteger(leafCapacity)
  ) {
    throw new TypeError("leafCapacity must be an integer");
  }
  if (leafCapacity < 1) {
    throw new RangeError("leafCapacity must be at least 1");
  }
  if (
    options.metric !== undefined &&
    typeof options.metric !== "function"
  ) {
    throw new TypeError("metric must be a function");
  }
  return {
    dimensions,
    bounds,
    maxDepth,
    leafCapacity,
    metric: options.metric,
  };
}

/** O(1): asserts the options object and a fixed dimensionality for a concrete variant. */
export function requireDimensions(
  options: QuadtreeOptions | undefined,
  expected: 2 | 3,
  name: string,
): QuadtreeOptions {
  if (options === null || typeof options !== "object") {
    throw new TypeError(`${name} requires a bounds option`);
  }
  if (options.dimensions !== expected) {
    throw new RangeError(`${name} requires dimensions ${expected}`);
  }
  return options;
}

/**
 * Shared quadtree plumbing: universe validation, bounded subdivision options, point-index
 * insertion-order semantics, result ordering, serialization with the universe metadata, and the
 * common build/insert entry points.
 *
 * Concrete variants supply their tree insertion/deletion hooks and query walks.
 */
export abstract class QuadtreeBase<T>
  extends PointIndexBase<T>
  implements Quadtree<T>
{
  readonly bounds: Bounds;
  readonly maxDepth: number;
  readonly leafCapacity: number;

  protected constructor(options: QuadtreeOptions, name: string) {
    const resolved = resolveQuadtreeOptions(options, name);
    super({
      dimensions: resolved.dimensions,
      ...(resolved.metric === undefined ? {} : { metric: resolved.metric }),
      leafSize: resolved.leafCapacity,
    });
    this.bounds = resolved.bounds;
    this.maxDepth = resolved.maxDepth;
    this.leafCapacity = resolved.leafCapacity;
  }

  abstract readonly depth: number;

  /** O(n): rebuilds the structure from the live entries after `load`. */
  protected abstract rebuild(): void;

  /** O(d): inserts a point inside the universe, or throws `RangeError` outside it. */
  override insert(point: Point, value: T): void {
    const copy = validatePoint(point, this.dimensions);
    if (!pointInBounds(copy, this.bounds)) {
      throw new RangeError("point is outside the quadtree universe");
    }
    super.insert(copy, value);
  }

  /** O(n·d): replaces the contents from `[point, value]` pairs after universe validation. */
  build(points: Iterable<readonly [Point, T]>): void {
    const checked: Array<readonly [Point, T]> = [];
    for (const pair of points) {
      if (!Array.isArray(pair) || pair.length !== 2) {
        throw new TypeError("build entries must be [point, value] pairs");
      }
      const point = validatePoint(pair[0], this.dimensions);
      assertDefined(pair[1], "value");
      if (!pointInBounds(point, this.bounds)) {
        throw new RangeError("point is outside the quadtree universe");
      }
      checked.push([point, pair[1]]);
    }
    this.load(checked);
    this.rebuild();
  }

  /** O(n): serializes the universe, subdivision limits, and active entries in insertion order. */
  override serialize(): string {
    return serializeSpatialEntries(
      this.serializationType,
      this.dimensions,
      this.activeEntries(),
      {
        bounds: {
          min: [...this.bounds.min],
          max: [...this.bounds.max],
        },
        maxDepth: this.maxDepth,
        leafCapacity: this.leafCapacity,
      },
    );
  }

  /**
   * O(n): the live entries of the shared list, for `validate()`. A structure walk claims each
   * stored entry against this set (see `claimEntry`), so an entry stored twice, or a stored entry
   * that is not live in the shared list, is reported instead of hiding behind a matching count.
   */
  protected liveEntrySet(): Set<SpatialEntry<T>> {
    const live = new Set<SpatialEntry<T>>();
    for (const entry of this.entries) {
      if (entry.active) {
        live.add(entry);
      }
    }
    return live;
  }

  /** O(1): removes `entry` from the unclaimed live set, or describes why it cannot be stored. */
  protected claimEntry(
    entry: SpatialEntry<T>,
    unclaimed: Set<SpatialEntry<T>>,
  ): true | string {
    if (!unclaimed.delete(entry)) {
      return entry.active
        ? "quadtree stores an entry twice or one missing from the entry list"
        : "quadtree stores an inactive entry";
    }
    return true;
  }

  /**
   * O(d): true when `point` routes into the cell `bounds`. Cells are half-open: a coordinate equal
   * to a split plane routes to the high side, so the cell's max is exclusive on every axis except
   * those where it is the universe's own closed max (bit set in `closedMax`).
   */
  protected routesInto(point: Point, bounds: Bounds, closedMax: number): boolean {
    for (let axis = 0; axis < point.length; axis++) {
      const coordinate = point[axis] as number;
      const max = bounds.max[axis] as number;
      if (coordinate < (bounds.min[axis] as number) || coordinate > max) {
        return false;
      }
      if ((closedMax & (1 << axis)) === 0 && coordinate === max) {
        return false;
      }
    }
    return true;
  }

  /** O(d): true when `cell` is exactly the construction universe. */
  protected isUniverse(cell: Bounds): boolean {
    for (let axis = 0; axis < this.dimensions; axis++) {
      if (
        cell.min[axis] !== this.bounds.min[axis] ||
        cell.max[axis] !== this.bounds.max[axis]
      ) {
        return false;
      }
    }
    return true;
  }

  /** O(1): true when `entry` is inside the universe. */
  protected entryInsideUniverse(entry: SpatialEntry<T>): boolean {
    return pointInBounds(entry.point, this.bounds);
  }
}
