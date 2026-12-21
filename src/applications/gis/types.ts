import type { Point } from "../../core/index.ts";
import type { FaceId } from "../../pslg/index.ts";

/** A planar map coordinate `[x, y]` (longitude/latitude or projected map units). */
export type Point2D = readonly [number, number];

/** Closed axis-aligned map bounds, matching the core `Bounds` shape. */
export interface Bounds2D {
  readonly min: Point2D;
  readonly max: Point2D;
}

/** A GeoJSON-style point feature geometry. */
export interface GeoPoint {
  readonly type: "Point";
  readonly coordinates: Point2D;
}

/** A GeoJSON-style polyline geometry. */
export interface GeoLineString {
  readonly type: "LineString";
  readonly coordinates: readonly Point2D[];
}

/** A GeoJSON-style polygon: outer ring first, then zero or more hole rings. */
export interface GeoPolygon {
  readonly type: "Polygon";
  readonly coordinates: readonly (readonly Point2D[])[];
}

/** A GeoJSON-style collection of points. */
export interface GeoMultiPoint {
  readonly type: "MultiPoint";
  readonly coordinates: readonly Point2D[];
}

/** A GeoJSON-style collection of polylines. */
export interface GeoMultiLineString {
  readonly type: "MultiLineString";
  readonly coordinates: readonly (readonly Point2D[])[];
}

/** A GeoJSON-style collection of polygons. */
export interface GeoMultiPolygon {
  readonly type: "MultiPolygon";
  readonly coordinates: readonly (readonly (readonly Point2D[])[])[];
}

/** Every geometry kind accepted by a GIS feature layer. */
export type FeatureGeometry =
  | GeoPoint
  | GeoLineString
  | GeoPolygon
  | GeoMultiPoint
  | GeoMultiLineString
  | GeoMultiPolygon;

/** Attribute map attached to a map feature; values follow GeoJSON/JSON conventions. */
export type FeatureProperties = Record<string, unknown>;

/** A map feature with a stable id, exact planar geometry, and attributes. */
export interface Feature {
  readonly id: string;
  readonly geometry: FeatureGeometry;
  readonly properties: FeatureProperties;
}

/** Input accepted when inserting a feature; the id is generated when omitted. */
export interface FeatureInput {
  readonly id?: string;
  readonly geometry: FeatureGeometry;
  readonly properties?: FeatureProperties;
}

/** Index implementation used by a feature layer. */
export type FeatureIndexKind =
  | "auto"
  | "str"
  | "rtree"
  | "rstar"
  | "quadtree"
  | "linear";

/** Construction options for {@link FeatureLayer}. */
export interface FeatureLayerOptions {
  /** Layer name; useful when a layer is created by a solver or deserialized. */
  name?: string;
  /** Spatial index; `auto` uses `str` unless `dynamic` is true, in which case it uses `rstar`. */
  index?: FeatureIndexKind;
  /** Force the `auto` index choice to a dynamic R*-tree. */
  dynamic?: boolean;
  /** Node capacity for the R-tree variants. */
  maxEntries?: number;
  /** Minimum non-root occupancy for the R-tree variants. */
  minEntries?: number;
  /** Split heuristic for `rtree`; defaults to `quadratic`. */
  split?: "quadratic" | "linear" | "rstar";
  /** Fixed universe for `quadtree`/`linear` point indexes. Required by those kinds. */
  bounds?: Bounds2D;
  /** Maximum subdivision depth for point indexes; defaults to 16. */
  maxDepth?: number;
  /** Leaf capacity for point indexes; defaults to 4. */
  leafCapacity?: number;
  /** Initial features; bulk-loaded into the index. */
  features?: Iterable<FeatureInput>;
}

/** Options for a window or nearest feature query. */
export interface FeatureQueryOptions {
  /** Test exact geometry instead of only bounding boxes; defaults to `true`. */
  exact?: boolean;
}

/** One nearest-feature result. `distance` is exact Euclidean geometry distance. */
export interface NearestFeature {
  readonly feature: Feature;
  readonly distance: number;
}

/** One elevation sample of a triangulated irregular network. */
export interface TerrainSample {
  readonly x: number;
  readonly y: number;
  readonly z: number;
}

/** Input sample accepted by {@link Terrain.fromSamples}. */
export type TerrainSampleInput = TerrainSample | readonly [number, number, number];

/** Cached plane data for one TIN triangle. */
export interface TinTriangle {
  readonly index: number;
  readonly faceId: FaceId;
  readonly vertices: readonly [TerrainSample, TerrainSample, TerrainSample];
  readonly bounds: Bounds2D;
  /** Gradient `[dz/dx, dz/dy]` of the triangle's plane. */
  readonly gradient: readonly [number, number];
  /** Slope angle in radians, `atan(|gradient|)`. */
  readonly slope: number;
  /** Downslope azimuth in radians, counterclockwise from `+x` in `[0, 2π)`. */
  readonly aspect: number;
}

/** Construction options for {@link Terrain}. */
export interface TerrainOptions {
  /** Optional initial samples. */
  samples?: Iterable<TerrainSampleInput>;
}

/** Result of a slope/aspect query at a map point. */
export interface SlopeAspect {
  readonly gradient: readonly [number, number];
  readonly slope: number;
  readonly aspect: number;
  readonly triangleIndex: number;
}

/** One contour polyline produced by a TIN or DEM. */
export interface ContourLine {
  /** Elevation value represented by this polyline. */
  readonly level: number;
  /** Polyline vertices in order. */
  readonly points: readonly Point2D[];
  /** True when the polyline closes back on its first point. */
  readonly closed: boolean;
}

/** Options for contour extraction. */
export interface ContourOptions {
  /** Treat the numeric argument as a level spacing instead of one exact level. */
  interval?: boolean;
  /** First level for interval extraction; defaults to the first multiple of the spacing. */
  start?: number;
  /** Last level for interval extraction; defaults to the data maximum. */
  end?: number;
}

/** Options for a compressed raster DEM. */
export interface DemOptions {
  /** Grid width in cells. */
  width: number;
  /** Grid height in cells. */
  height: number;
  /** Row-major elevations (`row * width + column`). */
  data: Iterable<number> | ArrayLike<number>;
  /** World coordinate of the lower-left grid corner; defaults to `[0, 0]`. */
  origin?: Point2D;
  /** Cell edge length in world units; defaults to `1`. */
  cellSize?: number;
  /** Maximum elevation range for merging a block into one uniform patch; defaults to `0`. */
  tolerance?: number;
}

/** One compressed block of a raster DEM. */
export interface DemPatch {
  readonly level: number;
  readonly col: number;
  readonly row: number;
  readonly width: number;
  readonly height: number;
  readonly bounds: Bounds2D;
  readonly min: number;
  readonly max: number;
  readonly mean: number;
  readonly uniform: boolean;
  /** Morton address of the block's lower-left cell (Part 18 `mortonCode`). */
  readonly morton: bigint;
  readonly children: readonly DemPatch[];
}

/** Attribute join result for one face of a polygon overlay. */
export interface OverlayFace {
  readonly faceId: FaceId;
  readonly ring: readonly Point2D[];
  readonly holes: readonly (readonly Point2D[])[];
  readonly area: number;
  readonly featuresA: readonly string[];
  readonly featuresB: readonly string[];
  readonly attributesA: FeatureProperties;
  readonly attributesB: FeatureProperties;
  readonly attributes: FeatureProperties;
}

/** Result of overlaying two polygon layers. */
export interface OverlayResult {
  readonly faces: readonly OverlayFace[];
  readonly graph: import("../../pslg/index.ts").PlanarGraph;
  /** Global Euler characteristic `V - E + F` of the arrangement graph. */
  readonly eulerCharacteristic: number;
}

/** One record stored by a Hilbert-keyed tile index. */
export interface HilbertEntry<T> {
  readonly key: bigint;
  readonly hilbert: bigint;
  readonly point: Point2D;
  readonly value: T;
}

/** Construction options for {@link HilbertKeyStore}. */
export interface HilbertKeyStoreOptions {
  /** Map universe quantized by the Hilbert curve. */
  bounds: Bounds2D;
  /** Bits per axis; defaults to 16 (2^16 x 2^16 cells). */
  bits?: number;
  /** B+-tree order; defaults to 4. */
  order?: number;
}

/** Construction options for {@link GisSolver}. */
export interface GisSolverOptions {
  /** Default feature index kind for new layers. */
  index?: FeatureIndexKind;
  /** Default node capacity for R-tree indexes. */
  maxEntries?: number;
  /** Default minimum occupancy for R-tree indexes. */
  minEntries?: number;
  /** Default R-tree split heuristic. */
  split?: "quadratic" | "linear" | "rstar";
  /** Use dynamic R*-trees by default when `index` is `auto`. */
  dynamic?: boolean;
  /** Default point-index universe for layers explicitly using a quadtree. */
  bounds?: Bounds2D;
  /** Maximum subdivision depth for point indexes. */
  maxDepth?: number;
  /** Leaf capacity for point indexes. */
  leafCapacity?: number;
  /** Initial layer names or layer specs; defaults to `["default"]`. */
  layers?: Iterable<string | { name: string; options?: Partial<FeatureLayerOptions> }>;
  /** Universe used to build Hilbert tile indexes; defaults to the layer/global data bounds. */
  tileBounds?: Bounds2D;
  /** Hilbert bits per axis; defaults to 16. */
  hilbertBits?: number;
  /** Initial terrain samples. */
  terrain?: Iterable<TerrainSampleInput>;
  /** Initial raster DEM. */
  dem?: DemOptions;
}

/** A feature handle exposed by the solver container surface. */
export type GisFeature = Feature;

/** Options for a solver-level window query. */
export interface GisSearchOptions {
  layer?: string;
  exact?: boolean;
}

/** Options for solver-level nearest queries. */
export interface GisNearestOptions {
  layer?: string;
  maxDistance?: number;
}

/** One feature returned by a cross-layer solver query. */
export interface LayerFeature {
  readonly layer: string;
  readonly feature: Feature;
}

/** One nearest-feature result annotated with the layer that owns it. */
export interface LayerNearest extends NearestFeature {
  readonly layer: string;
}

/** Decoded geohash bounds and centre. */
export interface GeohashArea {
  readonly hash: string;
  readonly precision: number;
  readonly bounds: Bounds2D;
  readonly center: Point2D;
}

/** A `[x, y]` pair accepted by geometry helpers, aliasing the core point type. */
export type GeometryPoint = Point;
