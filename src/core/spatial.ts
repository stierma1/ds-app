import type { Container } from "./container.ts";

/**
 * A point in a fixed-dimensional Euclidean space. Every coordinate must be a finite number and
 * every point handed to an index must have the index's dimension.
 */
export type Point = readonly number[];

/** A closed, axis-aligned box. `min[i] <= max[i]` for every coordinate. */
export type Bounds = { readonly min: Point; readonly max: Point };

/** One nearest-neighbour or radius-query result. `distance` is measured by the index's metric. */
export interface NearestResult<T> {
  value: T;
  distance: number;
}

/**
 * Index over axis-aligned boxes. Point indexes implement the narrower `PointIndex` contract in the
 * Part 15 document; R-trees use this box-inserting shape in Part 20.
 */
export interface SpatialIndex<T> extends Container<T> {
  insert(bounds: Bounds, value: T): void;
  delete(bounds: Bounds, value?: T): boolean;
  search(bounds: Bounds): T[];
  nearest(point: Point, k?: number): NearestResult<T>[];
}
