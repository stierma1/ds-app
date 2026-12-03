import type { Container, Point } from "../core/index.ts";
import type { RandomSource } from "../core/index.ts";

/** An oriented plane `dot(normal, point) + offset = 0` with a unit-length normal. */
export type Plane = { normal: Point; offset: number };

/** Where a polygon or point lies relative to a splitting plane. */
export type Classification = "front" | "back" | "coplanar" | "spanning";

/** A convex polygon together with its oriented supporting plane. */
export interface Polygon {
  vertices: Point[];
  plane: Plane;
  data?: unknown;
}

/** How `build` chooses the splitting polygon for each node. */
export type SplitterStrategy = "first" | "random" | "best" | "longest";

/** Construction and rebuild options for a `BSPTree`. */
export interface BSPOptions {
  /** Splitter heuristic; defaults to `first`. */
  splitter?: SplitterStrategy;
  /** Coplanarity tolerance; defaults to `1e-9` and must be finite and non-negative. */
  epsilon?: number;
  /** Random source used by the `random` splitter; a number is treated as a seed. */
  rng?: RandomSource | number;
}

/**
 * Binary space partitioning tree over polygons from Part 19.
 *
 * Nodes store splitting planes; polygons coplanar with a node plane live at that node and every
 * other polygon is classified into the front or back subtree, with spanning polygons split into
 * fragments. `classify`, `query`, and `traverse` walk the resulting partition; `clip` and the CSG
 * operations treat the tree as the boundary of a closed solid whose outward normals point front.
 */
export interface BSPTree<T> extends Container<T> {
  readonly dimensions: number;
  readonly epsilon: number;
  readonly splitter: SplitterStrategy;
  readonly height: number;
  readonly splitCount: number;
  build(entries: Iterable<[Polygon, T]>, options?: BSPOptions): void;
  insert(polygon: Polygon, value: T): void;
  delete(value: T): boolean;
  classify(point: Point): -1 | 0 | 1;
  query(point: Point): T[];
  traverse(
    viewer: Point,
    order?: "front-to-back" | "back-to-front",
  ): T[];
  clip(polygon: Polygon): Polygon[];
  union(other: BSPTree<T>): BSPTree<T>;
  intersect(other: BSPTree<T>): BSPTree<T>;
  difference(other: BSPTree<T>): BSPTree<T>;
}
