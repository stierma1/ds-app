import {
  ContainerBase,
  parseSerialized,
  readArray,
  readObject,
  readString,
  serializeRecord,
} from "../../core/index.ts";
import { KdTree } from "../../spatial/index.ts";
import {
  normalizePolygon,
  readPoint2D,
  samePoint2D,
  signedPolygonArea,
  signedRingArea,
} from "./geometry.ts";
import {
  diameter as computedDiameter,
  minimumAreaBoundingRectangle as computedMinimumRectangle,
  rotatingCalipers as computedRotatingCalipers,
  width as computedWidth,
} from "./calipers.ts";
import { closestPair as computeClosestPair } from "./closest-pair.ts";
import {
  convexHull,
  convexHull3D,
} from "./convex-hull.ts";
import {
  DelaunayTriangulation,
  VoronoiDiagram,
} from "./delaunay.ts";
import { PointLocationIndex } from "./point-location.ts";
import {
  polygonBoolean,
  polygonDifference,
  polygonIntersection,
  polygonUnion,
} from "./polygon.ts";
import type {
  ClosestPairResult,
  ComputationalGeometrySolverOptions,
  ConvexHull3D,
  ConvexHullOptions,
  DelaunayOptions,
  DiameterResult,
  GeometryNearest,
  GeometryPoint,
  GeometryPointInput,
  HullAlgorithm,
  MinimumAreaRectangle,
  Point2D,
  Point3D,
  PointLocationResult,
  Polygon2D,
  PolygonBooleanOperation,
  PolygonInput,
  RotatingCalipersResult,
} from "./types.ts";

interface ResolvedOptions {
  readonly seed: number;
  readonly hullAlgorithm: HullAlgorithm;
}

function readHullAlgorithm(value: unknown): HullAlgorithm {
  if (value !== "monotone-chain" && value !== "quickhull") {
    throw new TypeError(`unknown hull algorithm ${String(value)}`);
  }
  return value;
}

function resolveOptions(
  options: ComputationalGeometrySolverOptions,
): ResolvedOptions {
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("ComputationalGeometrySolver options must be an object");
  }
  const seed = options.seed ?? 0x5eed1234;
  if (!Number.isInteger(seed)) {
    throw new TypeError("seed must be an integer");
  }
  const hullAlgorithm = readHullAlgorithm(options.hullAlgorithm ?? "monotone-chain");
  return { seed, hullAlgorithm };
}

function copyPoint(point: Point2D): Point2D {
  return [point[0], point[1]];
}

function parsePointInput(
  input: GeometryPointInput,
  fallbackId: string,
): { id: string; point: Point2D } {
  if (Array.isArray(input)) {
    const point = readPoint2D(input);
    return { id: fallbackId, point };
  }
  if (input === null || typeof input !== "object") {
    throw new TypeError("point input must be a [x, y] pair or { point } / { x, y }");
  }
  const record = input as {
    id?: unknown;
    point?: unknown;
    x?: unknown;
    y?: unknown;
  };
  if (record.id !== undefined && (typeof record.id !== "string" || record.id.length === 0)) {
    throw new TypeError("point id must be a non-empty string");
  }
  const id = record.id ?? fallbackId;
  if (record.point !== undefined) {
    return { id, point: readPoint2D(record.point, "point") };
  }
  if (record.x !== undefined || record.y !== undefined) {
    if (
      typeof record.x !== "number" ||
      !Number.isFinite(record.x) ||
      typeof record.y !== "number" ||
      !Number.isFinite(record.y)
    ) {
      throw new TypeError("point x and y must be finite numbers");
    }
    return { id, point: [record.x, record.y] };
  }
  throw new TypeError("point input must be a [x, y] pair or { point } / { x, y }");
}

type MutableOptions = {
  -readonly [K in keyof ComputationalGeometrySolverOptions]:
    ComputationalGeometrySolverOptions[K];
};

function parseSolverOptions(
  raw: Record<string, unknown>,
): ComputationalGeometrySolverOptions {
  const options: MutableOptions = {};
  if (raw.seed !== undefined) {
    if (typeof raw.seed !== "number" || !Number.isInteger(raw.seed)) {
      throw new TypeError("seed must be an integer");
    }
    options.seed = raw.seed;
  }
  if (raw.hullAlgorithm !== undefined) {
    if (typeof raw.hullAlgorithm !== "string") {
      throw new TypeError("hullAlgorithm must be a string");
    }
    options.hullAlgorithm = readHullAlgorithm(raw.hullAlgorithm);
  }
  return options;
}

/**
 * Stateful A9 computational-geometry solver.
 *
 * The solver maintains an insertion-ordered set of named planar points and an insertion-ordered
 * set of named polygon regions. Derived structures are computed lazily and cached until a relevant
 * mutation invalidates them:
 *
 * - **Hull / calipers.** Part 1 `ArrayList` stacks in Andrew's monotone chain (or QuickHull) build
 *   the convex hull; rotating calipers answer diameter, width, and minimum-area enclosing
 *   rectangle in linear time over the cached hull.
 * - **Delaunay / Voronoi.** Randomized incremental Bowyer-Watson with a history DAG for expected
 *   O(log n) point location and exact predicates; the triangulation and Voronoi dual are Part 16
 *   `PlanarGraph` DCELs. `nearest` uses a Part 15 `KdTree` built once per point-set version.
 * - **Closest pair.** A Part 9 `RedBlackTree` maintains the active sweep strip ordered by y.
 * - **Polygon booleans.** Part 16 `PlanarGraph.overlay` computes the arrangement, faces are labeled
 *   by an interior sample against both inputs, and shared edges cancel into outer rings and holes.
 * - **Point location.** Part 16's `TrapezoidalMap` accelerates non-crossing polygon regions;
 *   overlapping/nested regions fall back to bounding-box-filtered exact containment.
 * - **3D hull.** Part 6 `BinaryHeap` drives farthest-first 3D QuickHull with conflict lists.
 *
 * **State and cache invalidation.** Point edits invalidate the hull, calipers, Delaunay/Voronoi,
 * closest pair, kd-tree, and 3D-hull caches; polygon edits invalidate only the point-location index.
 * Serialization stores only the authoritative points and polygons; every cache is lazily rebuilt.
 *
 * **Performance summary** (`n` points, `h` hull vertices, `T` Delaunay triangles, `R` polygon
 * regions with `m` boundary edges, `k` query results, `b` kd-tree bucket size):
 *
 * | Operation | Time | Notes |
 * |-----------|------|-------|
 * | `addPoint` / `removePoint` / `getPoint` / `hasPoint` | O(1) average | Map operation plus cache invalidation flags |
 * | `addPolygon` / `removePolygon` / `getPolygon` | O(m) validation | Normalizes rings; invalidates the region locator |
 * | `hull` / `convexHull` | O(n log n) first call, O(1) cached | O(h) copy per access |
 * | `hull3D` | O(n log n) expected first call, O(1) cached | 3D QuickHull with Part 6 heap and conflict lists |
 * | `delaunay` | O(n log n) expected first call, O(1) cached | Randomized Bowyer-Watson with history DAG |
 * | `voronoi` | O(n log n + T) expected combinatorial dual; O(T²) to materialize the Part 16 DCEL (addEdge rebuilds cycles), O(1) cached | Clipped unbounded cells |
 * | `closestPair` | O(n log n) first call, O(1) cached | Part 9 `RedBlackTree` sweep strip |
 * | `diameter` / `width` / `minimumAreaBoundingRectangle` / `rotatingCalipers` | O(h) from cached hull, plus O(h log h) hull reuse | Rotating calipers |
 * | `nearest(point, k)` | O(n log n) kd-tree build once, then O((log n + k) log n) expected | Cached Part 15 `KdTree` |
 * | `within(point, radius)` | O(n log n) build once, then O((log n + k) log n) expected | Same kd-tree range scan |
 * | `locate` / `regionsAt` / `containsPoint` | O(log m + c) typical for non-crossing regions; O(R) fallback | Part 16 trapezoidal map or bbox-filtered scan |
 * | `union` / `intersection` / `difference` / `boolean` | O((m + k)²) typical | Part 16 overlay; reassembles rings and holes |
 * | `validate` | O(n + R + built caches) | Validates point ids, polygon orientation, and cached structures |
 * | `serialize` / `deserialize` | O(n + R·m) | Derived structures rebuild lazily |
 * | Space | O(n + T + R·m) | One cached structure per family plus authoritative maps |
 */
export class ComputationalGeometrySolver extends ContainerBase<GeometryPoint> {
  private readonly options: ResolvedOptions;
  private readonly pointMap = new Map<string, GeometryPoint>();
  private readonly polygonMap = new Map<string, Polygon2D>();
  private nextPointNumber = 1;
  private nextPolygonNumber = 1;
  private pointVersion = 0;
  private polygonVersion = 0;

  private hullCache: { version: number; value: Point2D[] } | null = null;
  private hull3DCache: { version: number; value: ConvexHull3D } | null = null;
  private delaunayCache: { version: number; value: DelaunayTriangulation } | null = null;
  private closestCache: { version: number; value: ClosestPairResult | undefined } | null = null;
  private kdCache: { version: number; tree: KdTree<string> } | null = null;
  private locationCache: { version: number; index: PointLocationIndex } | null = null;

  /** O(1) validation plus O(n + R·m) construction of any initial state. */
  constructor(options: ComputationalGeometrySolverOptions = {}) {
    super();
    this.options = resolveOptions(options);
    if (options.points !== undefined) {
      if (
        options.points === null ||
        typeof options.points !== "object" ||
        typeof (options.points as { [Symbol.iterator]?: unknown })[Symbol.iterator] !==
          "function"
      ) {
        throw new TypeError("points must be an iterable");
      }
      for (const point of options.points) {
        this.addPoint(point);
      }
    }
    if (options.polygons !== undefined) {
      if (
        options.polygons === null ||
        typeof options.polygons !== "object" ||
        typeof (options.polygons as { [Symbol.iterator]?: unknown })[Symbol.iterator] !==
          "function"
      ) {
        throw new TypeError("polygons must be an iterable of { id, polygon }");
      }
      for (const entry of options.polygons) {
        if (
          entry === null ||
          typeof entry !== "object" ||
          typeof entry.id !== "string"
        ) {
          throw new TypeError("each polygon entry needs an id and polygon");
        }
        this.addPolygon(entry.id, entry.polygon);
      }
    }
  }

  /** O(1): configured seed. */
  get seed(): number {
    return this.options.seed;
  }

  /** O(1): configured 2D hull algorithm. */
  get hullAlgorithm(): HullAlgorithm {
    return this.options.hullAlgorithm;
  }

  /** O(1): number of polygon regions. */
  get polygonCount(): number {
    return this.polygonMap.size;
  }

  /** O(R): stored polygon regions as `{ id, polygon }` snapshots. */
  get polygons(): Array<{ id: string; polygon: Polygon2D }> {
    return [...this.polygonMap.entries()].map(([id, polygon]) => ({
      id,
      polygon: {
        outer: polygon.outer.map(copyPoint),
        holes: polygon.holes.map((ring) => ring.map(copyPoint)),
      },
    }));
  }

  /** O(n): point coordinates in insertion order (fresh copies). */
  get points(): Point2D[] {
    return this.pointList();
  }

  /** Alias for {@link points}. */
  get sites(): Point2D[] {
    return this.pointList();
  }

  /** O(n): current point coordinate list used by the free-function algorithms. */
  pointList(): Point2D[] {
    const result: Point2D[] = [];
    for (const entry of this.pointMap.values()) {
      result.push(copyPoint(entry.point));
    }
    return result;
  }

  /** O(1): point snapshot, or `undefined` when absent. */
  getPoint(id: string): GeometryPoint | undefined {
    if (typeof id !== "string" || id.length === 0) {
      throw new TypeError("point id must be a non-empty string");
    }
    const entry = this.pointMap.get(id);
    if (entry === undefined) return undefined;
    return { id: entry.id, point: copyPoint(entry.point) };
  }

  /** O(1): membership test. */
  hasPoint(id: string): boolean {
    if (typeof id !== "string" || id.length === 0) {
      throw new TypeError("point id must be a non-empty string");
    }
    return this.pointMap.has(id);
  }

  /** O(n): point ids in insertion order. */
  pointIds(): string[] {
    return [...this.pointMap.keys()];
  }

  /**
   * O(1) average: adds a point and invalidates point-derived caches. Returns the stored snapshot.
   * The id is generated when omitted; duplicate ids throw RangeError.
   */
  addPoint(input: GeometryPointInput, id?: string): GeometryPoint {
    const fallbackId = id ?? `point-${this.nextPointNumber++}`;
    const parsed = parsePointInput(input, fallbackId);
    if (parsed.id.length === 0) {
      throw new TypeError("point id must be a non-empty string");
    }
    if (this.pointMap.has(parsed.id)) {
      throw new RangeError(`point ${parsed.id} already exists`);
    }
    const entry: GeometryPoint = {
      id: parsed.id,
      point: copyPoint(parsed.point),
    };
    this.pointMap.set(parsed.id, entry);
    this._size = this.pointMap.size;
    this.invalidatePoints();
    this.touch();
    return { id: entry.id, point: copyPoint(entry.point) };
  }

  /** Alias for {@link addPoint}. */
  insertPoint(input: GeometryPointInput, id?: string): GeometryPoint {
    return this.addPoint(input, id);
  }

  /** Alias for {@link addPoint} matching the Container vocabulary. */
  add(input: GeometryPointInput, id?: string): GeometryPoint {
    return this.addPoint(input, id);
  }

  /** O(n) bulk add; returns the added snapshots in order. */
  addPoints(points: Iterable<GeometryPointInput>): GeometryPoint[] {
    if (
      points === null ||
      typeof points !== "object" ||
      typeof (points as { [Symbol.iterator]?: unknown })[Symbol.iterator] !==
        "function"
    ) {
      throw new TypeError("points must be an iterable");
    }
    const result: GeometryPoint[] = [];
    for (const point of points) {
      result.push(this.addPoint(point));
    }
    return result;
  }

  /**
   * O(1) average for an id; O(n) to resolve a raw coordinate reference: removes a point. Returns
   * false when absent.
   */
  removePoint(ref: string | Point2D | GeometryPoint): boolean {
    let id: string | undefined;
    if (typeof ref === "string") {
      id = ref;
    } else if (Array.isArray(ref)) {
      const target = readPoint2D(ref);
      for (const entry of this.pointMap.values()) {
        if (samePoint2D(entry.point, target)) {
          id = entry.id;
          break;
        }
      }
    } else if (ref !== null && typeof ref === "object") {
      const candidate = ref as { id?: unknown; point?: unknown };
      if (typeof candidate.id === "string") {
        id = candidate.id;
      } else if (candidate.point !== undefined) {
        const target = readPoint2D(candidate.point);
        for (const entry of this.pointMap.values()) {
          if (samePoint2D(entry.point, target)) {
            id = entry.id;
            break;
          }
        }
      }
    } else {
      throw new TypeError("point reference must be an id, [x, y], or point snapshot");
    }
    if (id === undefined || !this.pointMap.has(id)) {
      return false;
    }
    this.pointMap.delete(id);
    this._size = this.pointMap.size;
    this.invalidatePoints();
    this.touch();
    return true;
  }

  /** Alias for {@link removePoint}. */
  deletePoint(ref: string | Point2D | GeometryPoint): boolean {
    return this.removePoint(ref);
  }

  /** Alias for {@link removePoint}. */
  remove(ref: string | Point2D | GeometryPoint): boolean {
    return this.removePoint(ref);
  }

  /** O(n): point snapshots in insertion order. */
  override toArray(): GeometryPoint[] {
    const result: GeometryPoint[] = [];
    for (const entry of this.pointMap.values()) {
      result.push({ id: entry.id, point: copyPoint(entry.point) });
    }
    return result;
  }

  /** O(n) snapshot iterator; mutations throw ConcurrentModificationError. */
  override [Symbol.iterator](): IterableIterator<GeometryPoint> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(1): true when a polygon id is stored. */
  hasPolygon(id: string): boolean {
    if (typeof id !== "string" || id.length === 0) {
      throw new TypeError("polygon id must be a non-empty string");
    }
    return this.polygonMap.has(id);
  }

  /** O(1): stored polygon (normalized copy), or `undefined`. */
  getPolygon(id: string): Polygon2D | undefined {
    if (typeof id !== "string" || id.length === 0) {
      throw new TypeError("polygon id must be a non-empty string");
    }
    const polygon = this.polygonMap.get(id);
    if (polygon === undefined) return undefined;
    return {
      outer: polygon.outer.map(copyPoint),
      holes: polygon.holes.map((ring) => ring.map(copyPoint)),
    };
  }

  /** O(R): polygon ids in insertion order. */
  polygonIds(): string[] {
    return [...this.polygonMap.keys()];
  }

  /** O(m): stores or replaces a normalized polygon region and invalidates the region locator. */
  addPolygon(
    idOrPolygon: string | PolygonInput,
    polygon?: PolygonInput,
  ): Polygon2D {
    let id: string;
    let input: PolygonInput;
    if (typeof idOrPolygon === "string") {
      if (idOrPolygon.length === 0) {
        throw new TypeError("polygon id must be a non-empty string");
      }
      if (polygon === undefined) {
        throw new TypeError("polygon geometry is required");
      }
      id = idOrPolygon;
      input = polygon;
    } else {
      id = `polygon-${this.nextPolygonNumber++}`;
      input = idOrPolygon;
    }
    const normalized = normalizePolygon(input, `polygon ${id}`);
    this.polygonMap.set(id, normalized);
    this.invalidatePolygons();
    this.touch();
    return {
      outer: normalized.outer.map(copyPoint),
      holes: normalized.holes.map((ring) => ring.map(copyPoint)),
    };
  }

  /** Alias for {@link addPolygon}. */
  setPolygon(id: string, polygon: PolygonInput): Polygon2D {
    return this.addPolygon(id, polygon);
  }

  /** Alias for {@link addPolygon}. */
  addRegion(id: string, polygon: PolygonInput): Polygon2D {
    return this.addPolygon(id, polygon);
  }

  /** O(1): removes a polygon region; returns false when absent. */
  removePolygon(id: string): boolean {
    if (typeof id !== "string" || id.length === 0) {
      throw new TypeError("polygon id must be a non-empty string");
    }
    if (!this.polygonMap.has(id)) {
      return false;
    }
    this.polygonMap.delete(id);
    this.invalidatePolygons();
    this.touch();
    return true;
  }

  /** Alias for {@link removePolygon}. */
  deletePolygon(id: string): boolean {
    return this.removePolygon(id);
  }

  /**
   * O(n log n) first call per point version, O(h) copy cached: counterclockwise convex hull of all
   * stored points. Explicit options bypass the cache and recompute.
   */
  hull(options?: ConvexHullOptions): Point2D[] {
    if (options === undefined) {
      if (this.hullCache === null || this.hullCache.version !== this.pointVersion) {
        this.hullCache = {
          version: this.pointVersion,
          value: convexHull(this.pointList(), {
            algorithm: this.options.hullAlgorithm,
          }),
        };
      }
      return this.hullCache.value.map(copyPoint);
    }
    return convexHull(this.pointList(), {
      algorithm: options.algorithm ?? this.options.hullAlgorithm,
      ...(options.includeCollinear === undefined
        ? {}
        : { includeCollinear: options.includeCollinear }),
    });
  }

  /** Alias for {@link hull}. */
  convexHull(options?: ConvexHullOptions): Point2D[] {
    return this.hull(options);
  }

  /**
   * O(n log n) expected first call, O(1) cached: 3D convex hull. With no argument the solver's
   * planar points are lifted to `z = 0` (coplanar, so the face list is empty); pass explicit 3D
   * points to compute a volume hull.
   */
  hull3D(points?: Iterable<Point3D>): ConvexHull3D {
    if (points !== undefined) {
      return convexHull3D(points);
    }
    if (this.hull3DCache === null || this.hull3DCache.version !== this.pointVersion) {
      const lifted: Point3D[] = [];
      for (const entry of this.pointMap.values()) {
        lifted.push([entry.point[0], entry.point[1], 0]);
      }
      this.hull3DCache = {
        version: this.pointVersion,
        value: convexHull3D(lifted),
      };
    }
    return this.hull3DCache.value;
  }

  /** Alias for {@link hull3D} over explicit 3D points (always computes fresh). */
  convexHull3D(points: Iterable<Point3D>): ConvexHull3D {
    return convexHull3D(points);
  }

  /** O(n log n) expected first call per point version, O(1) cached: Delaunay triangulation. */
  delaunay(options: DelaunayOptions = {}): DelaunayTriangulation {
    if (options.seed !== undefined) {
      return new DelaunayTriangulation(this.pointList(), {
        seed: options.seed,
      });
    }
    if (this.delaunayCache === null || this.delaunayCache.version !== this.pointVersion) {
      this.delaunayCache = {
        version: this.pointVersion,
        value: new DelaunayTriangulation(this.pointList(), {
          seed: this.options.seed,
        }),
      };
    }
    return this.delaunayCache.value;
  }

  /**
   * First call per point version: O(n log n + T) expected for the combinatorial dual plus
   * O(T²) typical to insert its edges into the Part 16 `PlanarGraph` (each `addEdge` rebuilds the
   * half-edge cycles) and O(T²) worst for its slab location index. Cached in O(1) afterwards.
   */
  voronoi(): VoronoiDiagram {
    return this.delaunay().voronoi();
  }

  /** O(n log n) first call per point version, O(1) cached: closest pair in the stored points. */
  closestPair(): ClosestPairResult | undefined {
    if (this.closestCache === null || this.closestCache.version !== this.pointVersion) {
      this.closestCache = {
        version: this.pointVersion,
        value: computeClosestPair(this.pointList()),
      };
    }
    const result = this.closestCache.value;
    if (result === undefined) return undefined;
    return {
      a: copyPoint(result.a),
      b: copyPoint(result.b),
      distance: result.distance,
      distanceSquared: result.distanceSquared,
      indexA: result.indexA,
      indexB: result.indexB,
    };
  }

  /** O(h) from the cached hull: rotating-calipers diameter. */
  diameter(): DiameterResult {
    return computedDiameter(this.hull());
  }

  /** O(h) from the cached hull: minimum width. */
  width(): number {
    return computedWidth(this.hull());
  }

  /** O(h) from the cached hull: minimum-area bounding rectangle. */
  minimumAreaBoundingRectangle(): MinimumAreaRectangle {
    return computedMinimumRectangle(this.hull());
  }

  /** O(h): hull plus diameter, width, and minimum-area rectangle in one pass. */
  rotatingCalipers(): RotatingCalipersResult {
    return computedRotatingCalipers(this.hull());
  }

  /** Alias for {@link width}. */
  minWidth(): number {
    return this.width();
  }

  /** Alias for {@link minimumAreaBoundingRectangle}. */
  minimumBoundingRectangle(): MinimumAreaRectangle {
    return this.minimumAreaBoundingRectangle();
  }

  /** Alias for {@link minimumAreaBoundingRectangle}. */
  boundingRectangle(): MinimumAreaRectangle {
    return this.minimumAreaBoundingRectangle();
  }

  private ensureKdTree(): KdTree<string> {
    if (this.kdCache === null || this.kdCache.version !== this.pointVersion) {
      const tree = new KdTree<string>({ dimensions: 2 });
      for (const entry of this.pointMap.values()) {
        tree.insert(entry.point, entry.id);
      }
      this.kdCache = { version: this.pointVersion, tree };
    }
    return this.kdCache.tree;
  }

  /**
   * O(n log n) kd-tree build once per point version, then O((log n + k) log n) expected: k
   * nearest stored points sorted by distance, ties in insertion order.
   */
  nearest(point: Point2D, k = 1): GeometryNearest[] {
    const query = readPoint2D(point);
    if (!Number.isInteger(k)) {
      throw new TypeError("k must be an integer");
    }
    if (k < 0) {
      throw new RangeError("k must be non-negative");
    }
    if (k === 0) return [];
    const tree = this.ensureKdTree();
    return tree.nearest(query, k).map((result) => {
      const entry = this.pointMap.get(result.value) as GeometryPoint;
      const dx = entry.point[0] - query[0];
      const dy = entry.point[1] - query[1];
      return {
        id: entry.id,
        point: copyPoint(entry.point),
        distance: result.distance,
        distanceSquared: dx * dx + dy * dy,
      };
    });
  }

  /** Alias for {@link nearest}. */
  kNearest(point: Point2D, k = 1): GeometryNearest[] {
    return this.nearest(point, k);
  }

  /** O((log n + k) log n) expected after lazy kd-tree build: points within `radius`. */
  within(point: Point2D, radius: number): GeometryNearest[] {
    const query = readPoint2D(point);
    if (typeof radius !== "number" || !Number.isFinite(radius) || radius < 0) {
      throw new RangeError("radius must be a non-negative finite number");
    }
    const tree = this.ensureKdTree();
    return tree.range(query, radius).map((result) => {
      const entry = this.pointMap.get(result.value) as GeometryPoint;
      const dx = entry.point[0] - query[0];
      const dy = entry.point[1] - query[1];
      return {
        id: entry.id,
        point: copyPoint(entry.point),
        distance: result.distance,
        distanceSquared: dx * dx + dy * dy,
      };
    });
  }

  private ensureLocationIndex(): PointLocationIndex {
    if (
      this.locationCache === null ||
      this.locationCache.version !== this.polygonVersion
    ) {
      const index = new PointLocationIndex(undefined, {
        ...(this.options.seed === undefined ? {} : { rng: this.options.seed }),
      });
      for (const [id, polygon] of this.polygonMap) {
        index.addRegion(id, polygon);
      }
      this.locationCache = { version: this.polygonVersion, index };
    }
    return this.locationCache.index;
  }

  /** O(log m + c) typical / O(R) fallback: containing polygon regions for a point. */
  locate(point: Point2D): PointLocationResult {
    return this.ensureLocationIndex().locate(point);
  }

  /** Alias for {@link locate} returning ids. */
  regionsAt(point: Point2D): string[] {
    return this.locate(point).regions;
  }

  /** O(log m + c) typical / O(R) fallback: true when any region contains the point. */
  containsPoint(point: Point2D): boolean {
    return this.locate(point).regions.length > 0;
  }

  /** Alias for {@link containsPoint}. */
  contains(point: Point2D): boolean {
    return this.containsPoint(point);
  }

  private resolvePolygon(reference: string | PolygonInput): Polygon2D {
    if (typeof reference === "string") {
      const stored = this.polygonMap.get(reference);
      if (stored === undefined) {
        throw new RangeError(`unknown polygon ${reference}`);
      }
      return stored;
    }
    return normalizePolygon(reference);
  }

  /** O((m + k)²) typical: boolean operation on a stored polygon id or inline polygon input. */
  boolean(
    operation: PolygonBooleanOperation,
    a: string | PolygonInput,
    b: string | PolygonInput,
  ): Polygon2D[] {
    return polygonBoolean(this.resolvePolygon(a), this.resolvePolygon(b), operation);
  }

  /** O((m + k)²) typical: union of two stored or inline polygons. */
  union(a: string | PolygonInput, b: string | PolygonInput): Polygon2D[] {
    return polygonUnion(this.resolvePolygon(a), this.resolvePolygon(b));
  }

  /** Alias for {@link union}. */
  polygonUnion(a: string | PolygonInput, b: string | PolygonInput): Polygon2D[] {
    return this.union(a, b);
  }

  /** O((m + k)²) typical: intersection of two stored or inline polygons. */
  intersection(a: string | PolygonInput, b: string | PolygonInput): Polygon2D[] {
    return polygonIntersection(this.resolvePolygon(a), this.resolvePolygon(b));
  }

  /** Alias for {@link intersection}. */
  polygonIntersection(a: string | PolygonInput, b: string | PolygonInput): Polygon2D[] {
    return this.intersection(a, b);
  }

  /** O((m + k)²) typical: difference `a \ b` of two stored or inline polygons. */
  difference(a: string | PolygonInput, b: string | PolygonInput): Polygon2D[] {
    return polygonDifference(this.resolvePolygon(a), this.resolvePolygon(b));
  }

  /** Alias for {@link difference}. */
  polygonDifference(a: string | PolygonInput, b: string | PolygonInput): Polygon2D[] {
    return this.difference(a, b);
  }

  /** O((m + k)²) typical: symmetric difference of two stored or inline polygons. */
  xor(a: string | PolygonInput, b: string | PolygonInput): Polygon2D[] {
    return this.boolean("xor", a, b);
  }

  private invalidatePoints(): void {
    this.pointVersion++;
    this.hullCache = null;
    this.hull3DCache = null;
    this.delaunayCache = null;
    this.closestCache = null;
    this.kdCache = null;
  }

  private invalidatePolygons(): void {
    this.polygonVersion++;
    this.locationCache = null;
  }

  /** O(n + R·m): clears all points, polygons, and cached structures. */
  override clear(): void {
    this.pointMap.clear();
    this.polygonMap.clear();
    this._size = 0;
    this.nextPointNumber = 1;
    this.nextPolygonNumber = 1;
    this.invalidatePoints();
    this.invalidatePolygons();
    this.touch();
  }

  /** O(n + R + built caches): checks authoritative state and every non-null cache. */
  override validate(): true | string {
    if (this.pointMap.size !== this._size) {
      return `solver size is ${this._size} but ${this.pointMap.size} points are stored`;
    }
    for (const [id, entry] of this.pointMap) {
      if (id.length === 0 || entry.id !== id) {
        return `point map key ${id} does not match point id ${entry.id}`;
      }
      if (!Number.isFinite(entry.point[0]) || !Number.isFinite(entry.point[1])) {
        return `point ${id} has a non-finite coordinate`;
      }
    }
    for (const [id, polygon] of this.polygonMap) {
      if (id.length === 0) {
        return "polygon has an empty id";
      }
      if (signedRingArea(polygon.outer) <= 0) {
        return `polygon ${id} outer ring is not counterclockwise`;
      }
      for (const hole of polygon.holes) {
        if (signedRingArea(hole) >= 0) {
          return `polygon ${id} has a non-clockwise hole`;
        }
      }
      if (signedPolygonArea(polygon) <= 0) {
        return `polygon ${id} has non-positive area`;
      }
    }
    if (this.hullCache !== null) {
      if (this.hullCache.version !== this.pointVersion) {
        return "hull cache is stale";
      }
      const hull = this.hullCache.value;
      if (hull.length >= 3) {
        for (let index = 0; index < hull.length; index++) {
          const a = hull[index] as Point2D;
          const b = hull[(index + 1) % hull.length] as Point2D;
          const c = hull[(index + 2) % hull.length] as Point2D;
          if (
            (b[0] - a[0]) * (c[1] - a[1]) -
              (b[1] - a[1]) * (c[0] - a[0]) <
            0
          ) {
            return "hull cache is not counterclockwise convex";
          }
        }
      }
    }
    if (this.delaunayCache !== null) {
      if (this.delaunayCache.version !== this.pointVersion) {
        return "Delaunay cache is stale";
      }
      const check = this.delaunayCache.value.validate();
      if (check !== true) {
        return `Delaunay: ${check}`;
      }
    }
    if (this.kdCache !== null) {
      if (this.kdCache.version !== this.pointVersion) {
        return "kd-tree cache is stale";
      }
      if (this.kdCache.tree.size !== this.pointMap.size) {
        return `kd-tree has ${this.kdCache.tree.size} points but solver has ${this.pointMap.size}`;
      }
      const check = this.kdCache.tree.validate();
      if (check !== true) {
        return `kd-tree: ${check}`;
      }
    }
    if (this.locationCache !== null) {
      if (this.locationCache.version !== this.polygonVersion) {
        return "point-location cache is stale";
      }
      if (this.locationCache.index.size !== this.polygonMap.size) {
        return "point-location index size does not match polygon count";
      }
      const check = this.locationCache.index.validate();
      if (check !== true) {
        return `point-location index: ${check}`;
      }
    }
    if (this.closestCache !== null && this.closestCache.version !== this.pointVersion) {
      return "closest-pair cache is stale";
    }
    if (this.hull3DCache !== null && this.hull3DCache.version !== this.pointVersion) {
      return "3D hull cache is stale";
    }
    return true;
  }

  /** O(n + R·m): serializes authoritative points and polygons; caches rebuild lazily. */
  override serialize(): string {
    return serializeRecord("ComputationalGeometrySolver", {
      options: {
        seed: this.options.seed,
        hullAlgorithm: this.options.hullAlgorithm,
      },
      points: [...this.pointMap.values()].map((entry) => ({
        id: entry.id,
        point: copyPoint(entry.point),
      })),
      polygons: [...this.polygonMap.entries()].map(([id, polygon]) => ({
        id,
        outer: polygon.outer.map(copyPoint),
        holes: polygon.holes.map((ring) => ring.map(copyPoint)),
      })),
    });
  }

  /** O(n + R·m): restores a solver from {@link serialize}; caches rebuild lazily. */
  static deserialize(json: unknown): ComputationalGeometrySolver {
    const record = parseSerialized(json, "ComputationalGeometrySolver");
    const rawOptions = readObject(record.options, "options");
    const options = parseSolverOptions(rawOptions);
    const solver = new ComputationalGeometrySolver(options);
    const rawPoints = readArray(record, "points");
    for (let index = 0; index < rawPoints.length; index++) {
      const item = readObject(rawPoints[index], `points[${index}]`);
      const id = readString(item, "id");
      const point = readPoint2D(item.point, `points[${index}].point`);
      solver.addPoint(point, id);
    }
    const rawPolygons = readArray(record, "polygons");
    for (let index = 0; index < rawPolygons.length; index++) {
      const item = readObject(rawPolygons[index], `polygons[${index}]`);
      const id = readString(item, "id");
      const outer = readArray(item, "outer");
      const rawHoles = readArray(item, "holes");
      const holes = rawHoles.map((hole, holeIndex) => {
        if (!Array.isArray(hole)) {
          throw new TypeError(
            `polygons[${index}].holes[${holeIndex}] must be an array`,
          );
        }
        return hole as Point2D[];
      });
      solver.addPolygon(id, {
        outer: outer as Point2D[],
        holes,
      });
    }
    return solver;
  }
}

/** Alias exposing the solver under a short application-oriented name. */
export const GeometrySolver = ComputationalGeometrySolver;
export type GeometrySolver = ComputationalGeometrySolver;
