import type { FaceId } from "../../pslg/index.ts";

/** A planar point `[x, y]`. */
export type Point2D = readonly [number, number];

/** A spatial point `[x, y, z]`. */
export type Point3D = readonly [number, number, number];

/** A polygon boundary ring; the closing edge from the last point back to the first is implied. */
export type Ring2D = Point2D[];

/**
 * A polygon with an outer boundary and zero or more holes. Rings are normalized to closed rings
 * by the polygon helpers; the outer ring is counterclockwise and holes are clockwise.
 */
export interface Polygon2D {
  readonly outer: Ring2D;
  readonly holes: Ring2D[];
}

/** A named polygon region stored in a {@link PointLocationIndex}. */
export interface PolygonRegion {
  readonly id: string;
  readonly polygon: Polygon2D;
}

/**
 * Flexible polygon input accepted by the boolean and point-in-polygon helpers: a single ring, a
 * GeoJSON-style array of rings (outer first), or an explicit `{ outer, holes }` polygon.
 */
export type PolygonInput =
  | Polygon2D
  | ReadonlyArray<Point2D>
  | ReadonlyArray<ReadonlyArray<Point2D>>;

/** Convex hull construction algorithm. */
export type HullAlgorithm = "monotone-chain" | "quickhull";

/** Options for {@link convexHull}. */
export interface ConvexHullOptions {
  /** Algorithm to use; defaults to `"monotone-chain"`. */
  readonly algorithm?: HullAlgorithm;
  /** Keep collinear points that lie on hull edges; defaults to `false`. */
  readonly includeCollinear?: boolean;
}

/** A 2D edge of a convex hull or a Delaunay triangulation, stored as vertex indices. */
export type Edge2D = readonly [number, number];

/** One triangle of a 3D convex hull. */
export interface ConvexHull3DFace {
  /** Vertex indices into {@link ConvexHull3D.vertices}, oriented counterclockwise from outside. */
  readonly vertices: readonly [number, number, number];
  /** Coordinates of the three vertices. */
  readonly points: readonly [Point3D, Point3D, Point3D];
}

/** Result of {@link convexHull3D}. */
export interface ConvexHull3D {
  /** Hull vertex coordinates in first-seen order. */
  readonly vertices: Point3D[];
  /** Triangles of the hull, outward oriented. */
  readonly faces: ConvexHull3DFace[];
  /** Unique hull edges as index pairs into {@link vertices}. */
  readonly edges: Array<[number, number]>;
  /** Enclosed volume; zero for coplanar or degenerate inputs. */
  readonly volume: number;
}

/** Result of {@link closestPair}. */
export interface ClosestPairResult {
  readonly a: Point2D;
  readonly b: Point2D;
  readonly distance: number;
  readonly distanceSquared: number;
  /** Index of `a` in the input sequence. */
  readonly indexA: number;
  /** Index of `b` in the input sequence. */
  readonly indexB: number;
}

/** Result of {@link diameter}. */
export interface DiameterResult {
  readonly distance: number;
  readonly a: Point2D;
  readonly b: Point2D;
  readonly indexA: number;
  readonly indexB: number;
}

/** Result of {@link minimumAreaBoundingRectangle}. */
export interface MinimumAreaRectangle {
  readonly area: number;
  readonly width: number;
  readonly height: number;
  /** Rotation of the rectangle's width axis in radians. */
  readonly angle: number;
  /** Four corners in counterclockwise order. */
  readonly corners: [Point2D, Point2D, Point2D, Point2D];
}

/** Summary returned by {@link rotatingCalipers}. */
export interface RotatingCalipersResult {
  readonly hull: Point2D[];
  readonly diameter: DiameterResult;
  readonly width: number;
  readonly minimumAreaRectangle: MinimumAreaRectangle;
}

/** One triangle of a Delaunay triangulation. */
export interface DelaunayTriangle {
  /** Indices into {@link DelaunayTriangulation.sites}. */
  readonly vertices: readonly [number, number, number];
  readonly points: readonly [Point2D, Point2D, Point2D];
  readonly circumcenter: Point2D;
  readonly circumradius: number;
}

/** Options for {@link DelaunayTriangulation} / {@link delaunay}. */
export interface DelaunayOptions {
  /** Integer seed for the randomized insertion order. */
  readonly seed?: number;
}

/** One bounded (clipped) Voronoi cell. */
export interface VoronoiCell {
  /** Index into {@link VoronoiDiagram.sites}. */
  readonly siteIndex: number;
  readonly site: Point2D;
  /** Index into {@link VoronoiDiagram.sites} of every Delaunay neighbor. */
  readonly neighbors: number[];
  /** Face of the underlying Part 16 planar graph, or `undefined` if degraded. */
  readonly face: FaceId | undefined;
}

/** Result of locating a point in a polygon or region index. */
export interface PointLocationResult {
  /** Containing region ids in insertion order. */
  readonly regions: string[];
  /** Containing polygon indices in insertion order. */
  readonly indices: number[];
}

/** Options for {@link PointLocationIndex}. */
export interface PointLocationOptions {
  /** Reproducible seed passed to Part 16's location structures. */
  readonly rng?: number;
}

/** Options for the stateful geometry solver. */
export interface ComputationalGeometrySolverOptions {
  /** Random seed used by randomized constructions. */
  readonly seed?: number;
  /** Default 2D hull construction algorithm. */
  readonly hullAlgorithm?: HullAlgorithm;
  /** Initial points, as coordinates or `{ id, point }` entries. */
  readonly points?: Iterable<GeometryPointInput>;
  /** Initial named polygons, as `{ id, polygon }` entries. */
  readonly polygons?: Iterable<{ id: string; polygon: PolygonInput }>;
}

/** Input accepted by the geometry solver for one point. */
export type GeometryPointInput =
  | Point2D
  | { readonly id?: string; readonly point: Point2D }
  | { readonly id?: string; readonly x: number; readonly y: number };

/** A named point stored in the geometry solver. */
export interface GeometryPoint {
  readonly id: string;
  readonly point: Point2D;
}

/** One nearest-neighbor result from a geometry solver query. */
export interface GeometryNearest {
  readonly id: string;
  readonly point: Point2D;
  readonly distance: number;
  readonly distanceSquared: number;
}

/** Polygon boolean operation name. */
export type PolygonBooleanOperation =
  | "union"
  | "intersection"
  | "difference"
  | "xor";
