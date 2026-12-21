import {
  ContainerBase,
  parseSerialized,
  readArray,
  readObject,
  readString,
  serializeRecord,
} from "../../core/index.ts";
import type { Bounds, NearestResult, Point } from "../../core/index.ts";
import {
  LinearQuadtree,
  PRQuadtree,
} from "../../quadtrees/index.ts";
import {
  RStarTree,
  RTree,
  STRTree,
} from "../../r-trees/index.ts";
import type { RTreeSplit } from "../../r-trees/index.ts";
import {
  cloneProperties,
  distancePointToGeometry,
  geometryBounds,
  geometryContainsPoint,
  geometryIntersectsBounds,
  normalizeGeometry,
  readBounds2D,
  readPoint2D,
  toCoreBounds,
  toleranceFor,
} from "./geometry.ts";
import type {
  Bounds2D,
  Feature,
  FeatureGeometry,
  FeatureIndexKind,
  FeatureInput,
  FeatureLayerOptions,
  FeatureQueryOptions,
  NearestFeature,
  Point2D,
} from "./types.ts";

interface LayerIndex {
  readonly size: number;
  search(bounds: Bounds): Feature[];
  nearest(point: Point, k?: number): NearestResult<Feature>[];
  range(point: Point, radius: number): NearestResult<Feature>[];
  validate(): true | string;
}

interface PointFeatureIndex extends LayerIndex {
  insert(point: Point, value: Feature): void;
  delete(point: Point, value?: Feature): boolean;
}

const INDEX_KINDS: readonly FeatureIndexKind[] = [
  "auto",
  "str",
  "rtree",
  "rstar",
  "quadtree",
  "linear",
];
const SPLITS: readonly RTreeSplit[] = ["quadratic", "linear", "rstar"];

function isPointIndex(kind: FeatureIndexKind): kind is "quadtree" | "linear" {
  return kind === "quadtree" || kind === "linear";
}

function isIncremental(kind: FeatureIndexKind): boolean {
  return kind !== "str";
}

function pointOf(geometry: FeatureGeometry): Point2D {
  if (geometry.type !== "Point") {
    throw new RangeError("point indexes only accept Point geometries");
  }
  return geometry.coordinates;
}

function featureBoundsMap(feature: Feature): Bounds2D {
  return geometryBounds(feature.geometry);
}

function normalizedInput(
  input: FeatureInput,
  fallbackId: string,
): Feature {
  if (input === null || typeof input !== "object" || Array.isArray(input)) {
    throw new TypeError("feature must be an object");
  }
  let id: string;
  if (input.id === undefined) {
    id = fallbackId;
  } else {
    if (typeof input.id !== "string" || input.id.length === 0) {
      throw new TypeError("feature id must be a non-empty string");
    }
    id = input.id;
  }
  return {
    id,
    geometry: normalizeGeometry(input.geometry, "feature.geometry"),
    properties: cloneProperties(input.properties),
  };
}

function geometryToJSON(geometry: FeatureGeometry): FeatureGeometry {
  switch (geometry.type) {
    case "Point":
      return { type: "Point", coordinates: [geometry.coordinates[0], geometry.coordinates[1]] };
    case "LineString":
      return {
        type: "LineString",
        coordinates: geometry.coordinates.map((point) => [point[0], point[1]]),
      };
    case "Polygon":
      return {
        type: "Polygon",
        coordinates: geometry.coordinates.map((ring) =>
          ring.map((point) => [point[0], point[1]])
        ),
      };
    case "MultiPoint":
      return {
        type: "MultiPoint",
        coordinates: geometry.coordinates.map((point) => [point[0], point[1]]),
      };
    case "MultiLineString":
      return {
        type: "MultiLineString",
        coordinates: geometry.coordinates.map((line) =>
          line.map((point) => [point[0], point[1]])
        ),
      };
    case "MultiPolygon":
      return {
        type: "MultiPolygon",
        coordinates: geometry.coordinates.map((polygon) =>
          polygon.map((ring) => ring.map((point) => [point[0], point[1]]))
        ),
      };
  }
}

function featureToGeoJSON(feature: Feature): Record<string, unknown> {
  return {
    type: "Feature",
    id: feature.id,
    properties: cloneProperties(feature.properties),
    geometry: geometryToJSON(feature.geometry),
  };
}

/**
 * Feature layer with exact geometry queries over a Part 20 R-tree or Part 18 quadtree.
 *
 * The authoritative state is an insertion-ordered feature map plus each feature's tight bounding
 * box. The spatial index is derived and cached lazily:
 *
 * - `str` (the default for bulk/static layers) is a packed Part 20 `STRTree`; every edit invalidates
 *   it in O(1) and the next query pays one O(n log n) Sort-Tile-Recursive rebuild.
 * - `rtree` and `rstar` maintain a dynamic Part 20 tree incrementally, so single edits cost
 *   O(log n) typical without invalidating the rest of the index.
 * - `quadtree` and `linear` are Part 18 point indexes for Point-only layers with a fixed universe.
 *
 * Index queries return bounding-box candidates; exact window and nearest queries refine candidates
 * with the geometry predicates, so a polygon or long road segment is measured by its true edges.
 * Nearest queries double the candidate count until the k-th exact distance is no larger than the
 * last returned bounding-box distance, which gives the exact k nearest features despite loose boxes.
 *
 * Performance summary (`n` features, `k` results, `c` exact candidates examined, `h` tree height,
 * `d` decoded feature count):
 *
 * | Operation | Time | Notes |
 * |-----------|------|-------|
 * | `add` / `update` / `delete` (static `str`) | O(1) plus geometry validation | Index invalidated; next query rebuilds in O(n log n) |
 * | `add` / `update` / `delete` (dynamic R-tree/quadtree) | O(log n) typical | Uses Part 20/18 incremental insert/delete |
 * | `search(bounds)` | O(n log n) first call after an edit, then O(log n + c) typical | Packed STR tree; exact geometry filter costs O(geometry size) per candidate |
 * | `search(bounds, { exact: false })` | O(log n + k) typical | Bounding-box candidates only |
 * | `containsPoint(point)` | O(log n + c) typical | Zero-box index query then exact containment |
 * | `nearest(point, k)` | O((log n + c) log n) typical | Candidate count doubles until exact k-th distance is certified |
 * | `within(point, radius)` | O(log n + c) typical | Radius query with exact distance filter |
 * | `validate` | O(n + index size) | Checks ids, bounds, and the cached index structure |
 * | `serialize` / `deserialize` | O(n) / O(n) | Index is rebuilt lazily after deserialize |
 * | Space | O(n + index) | One feature map, bounds map, order map, and one spatial index |
 */
export class FeatureLayer extends ContainerBase<Feature> {
  readonly name: string;
  private readonly requestedIndex: FeatureIndexKind;
  private readonly dynamicDefault: boolean;
  private readonly maxEntries: number | undefined;
  private readonly minEntries: number | undefined;
  private readonly split: RTreeSplit;
  private readonly maxDepth: number | undefined;
  private readonly leafCapacity: number | undefined;
  private readonly storedBounds: Bounds2D | null;
  private pointBounds: Bounds2D | null;
  private readonly features = new Map<string, Feature>();
  private readonly boundsById = new Map<string, Bounds2D>();
  private readonly orderById = new Map<string, number>();
  private readonly listeners = new Set<() => void>();
  private index: LayerIndex | null = null;
  private indexDirty = true;
  private nextOrder = 0;
  private nextGeneratedId = 1;

  constructor(options: FeatureLayerOptions = {}) {
    super();
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("FeatureLayer options must be an object");
    }
    if (options.name !== undefined) {
      if (typeof options.name !== "string" || options.name.length === 0) {
        throw new TypeError("layer name must be a non-empty string");
      }
      this.name = options.name;
    } else {
      this.name = "default";
    }
    this.requestedIndex = options.index ?? "auto";
    if (!INDEX_KINDS.includes(this.requestedIndex)) {
      throw new TypeError(`unknown feature index ${String(this.requestedIndex)}`);
    }
    this.dynamicDefault = options.dynamic ?? false;
    if (typeof this.dynamicDefault !== "boolean") {
      throw new TypeError("dynamic must be a boolean");
    }
    this.maxEntries = options.maxEntries;
    if (
      this.maxEntries !== undefined &&
      (!Number.isInteger(this.maxEntries) || this.maxEntries < 2)
    ) {
      throw new RangeError("maxEntries must be an integer at least 2");
    }
    this.minEntries = options.minEntries;
    if (
      this.minEntries !== undefined &&
      (!Number.isInteger(this.minEntries) || this.minEntries < 1)
    ) {
      throw new RangeError("minEntries must be a positive integer");
    }
    this.split = options.split ?? "quadratic";
    if (!SPLITS.includes(this.split)) {
      throw new RangeError("split must be quadratic, linear, or rstar");
    }
    this.maxDepth = options.maxDepth;
    if (
      this.maxDepth !== undefined &&
      (!Number.isInteger(this.maxDepth) || this.maxDepth < 0 || this.maxDepth > 30)
    ) {
      throw new RangeError("maxDepth must be an integer between 0 and 30");
    }
    this.leafCapacity = options.leafCapacity;
    if (
      this.leafCapacity !== undefined &&
      (!Number.isInteger(this.leafCapacity) || this.leafCapacity < 1)
    ) {
      throw new RangeError("leafCapacity must be a positive integer");
    }
    this.storedBounds = options.bounds === undefined
      ? null
      : readBounds2D(options.bounds);
    this.pointBounds = this.storedBounds;
    const initial: Feature[] = [];
    if (options.features !== undefined) {
      if (
        options.features === null ||
        typeof options.features !== "object" ||
        typeof (options.features as { [Symbol.iterator]?: unknown })[Symbol.iterator] !==
          "function"
      ) {
        throw new TypeError("features must be an iterable");
      }
      for (const input of options.features) {
        const feature = normalizedInput(input, `feature-${this.nextGeneratedId++}`);
        if (this.features.has(feature.id)) {
          throw new RangeError(`duplicate feature id ${feature.id}`);
        }
        this.features.set(feature.id, feature);
        this.boundsById.set(feature.id, featureBoundsMap(feature));
        this.orderById.set(feature.id, this.nextOrder++);
      }
      initial.push(...this.features.values());
    }
    if (isPointIndex(this.kind)) {
      if (this.pointBounds === null) {
        if (initial.length === 0) {
          throw new RangeError(
            `${this.kind} index requires a bounds option when the layer is empty`,
          );
        }
        this.pointBounds = this.derivePointBounds(initial);
      }
      for (const feature of initial) {
        this.assertPointAcceptable(feature);
      }
    }
    this._size = this.features.size;
  }

  /** Resolved spatial index kind; `auto` resolves to `str` or `rstar`. */
  get kind(): "str" | "rtree" | "rstar" | "quadtree" | "linear" {
    if (this.requestedIndex === "auto") {
      return this.dynamicDefault ? "rstar" : "str";
    }
    return this.requestedIndex;
  }

  /** O(1): whether the cached index is currently built and synchronized. */
  get indexBuilt(): boolean {
    return this.index !== null && !this.indexDirty;
  }

  /** O(1): whether the cached index needs a rebuild before the next query. */
  get indexNeedsRebuild(): boolean {
    return this.indexDirty;
  }

  /** O(1): whether a point-index kind requires Point-only geometries. */
  get requiresPoints(): boolean {
    return isPointIndex(this.kind);
  }

  /** O(1): registers a mutation listener; returns an unsubscribe function. */
  subscribe(listener: () => void): () => void {
    if (typeof listener !== "function") {
      throw new TypeError("listener must be a function");
    }
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  /** O(1): id lookup. */
  get(id: string): Feature | undefined {
    return this.features.get(id);
  }

  /** O(1): membership test. */
  has(id: string): boolean {
    return this.features.has(id);
  }

  /** O(1): cached tight bounds for a feature id. */
  boundsOf(id: string): Bounds2D | undefined {
    const bounds = this.boundsById.get(id);
    return bounds === undefined
      ? undefined
      : { min: [...bounds.min] as Point2D, max: [...bounds.max] as Point2D };
  }

  /** O(1) plus geometry size: adds a feature and updates a live index incrementally when possible. */
  add(input: FeatureInput): Feature {
    let candidateId = `feature-${this.nextGeneratedId}`;
    while (this.features.has(candidateId)) {
      this.nextGeneratedId++;
      candidateId = `feature-${this.nextGeneratedId}`;
    }
    const feature = normalizedInput(input, candidateId);
    if (input.id === undefined) {
      this.nextGeneratedId++;
    }
    if (this.features.has(feature.id)) {
      throw new RangeError(`duplicate feature id ${feature.id}`);
    }
    this.validateForIndex(feature);
    const bounds = featureBoundsMap(feature);
    if (this.canUpdateIndexIncrementally()) {
      this.insertIntoIndex(feature, bounds);
    } else if (this.index !== null) {
      // Dynamic kinds stay usable on insertion failure only if validation passed; static kinds
      // simply mark the tree stale.
      this.indexDirty = true;
    }
    this.features.set(feature.id, feature);
    this.boundsById.set(feature.id, bounds);
    this.orderById.set(feature.id, this.nextOrder++);
    this._size++;
    this.notifyMutation();
    return feature;
  }

  /** Alias for {@link add}. */
  insert(input: FeatureInput): Feature {
    return this.add(input);
  }

  /** O(1) plus geometry size: replaces an existing feature's geometry and properties. */
  update(id: string, input: FeatureInput): Feature | undefined {
    const old = this.features.get(id);
    if (old === undefined) {
      return undefined;
    }
    const next = normalizedInput(
      { ...input, id },
      id,
    );
    this.validateForIndex(next);
    const nextBounds = featureBoundsMap(next);
    const oldBounds = this.boundsById.get(id) as Bounds2D;
    if (this.index !== null && !this.indexDirty && isIncremental(this.kind)) {
      if (isPointIndex(this.kind)) {
        const pointIndex = this.index as unknown as PointFeatureIndex;
        pointIndex.delete(pointOf(old.geometry), old);
        pointIndex.insert(pointOf(next.geometry), next);
      } else {
        (this.index as unknown as { delete(bounds: Bounds, value?: Feature): boolean }).delete(
          toCoreBounds(oldBounds),
          old,
        );
        this.indexInsertBounds(nextBounds, next);
      }
    } else if (this.index !== null) {
      this.indexDirty = true;
    }
    this.features.set(id, next);
    this.boundsById.set(id, nextBounds);
    this.notifyMutation();
    return next;
  }

  /** O(1) plus index delete: removes a feature by id. */
  delete(id: string): boolean {
    const old = this.features.get(id);
    if (old === undefined) {
      return false;
    }
    const bounds = this.boundsById.get(id) as Bounds2D;
    if (this.index !== null && !this.indexDirty && isIncremental(this.kind)) {
      if (isPointIndex(this.kind)) {
        (this.index as unknown as PointFeatureIndex).delete(
          pointOf(old.geometry),
          old,
        );
      } else {
        (this.index as unknown as { delete(bounds: Bounds, value?: Feature): boolean }).delete(
          toCoreBounds(bounds),
          old,
        );
      }
    } else if (this.index !== null) {
      this.indexDirty = true;
    }
    this.features.delete(id);
    this.boundsById.delete(id);
    this.orderById.delete(id);
    this._size--;
    this.notifyMutation();
    return true;
  }

  /** Alias for {@link delete}. */
  remove(id: string): boolean {
    return this.delete(id);
  }

  /** O(n): features in insertion order. */
  override toArray(): Feature[] {
    return [...this.features.values()];
  }

  /** O(n) snapshot, O(1) per step; mutations invalidate live iterators. */
  override [Symbol.iterator](): IterableIterator<Feature> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(1): clears all features and discards the cached index. */
  override clear(): void {
    this.features.clear();
    this.boundsById.clear();
    this.orderById.clear();
    this.index = null;
    this.indexDirty = true;
    this._size = 0;
    this.nextOrder = 0;
    this.nextGeneratedId = 1;
    this.notifyMutation();
  }

  /** O(n log n) typical: builds or rebuilds the spatial index eagerly. */
  build(): this {
    this.ensureIndex();
    return this;
  }

  /** O(log n + c) typical after lazy build: closed-window feature query. */
  search(bounds: Bounds2D, options: FeatureQueryOptions = {}): Feature[] {
    const query = readBounds2D(bounds);
    const exact = options.exact ?? true;
    if (typeof exact !== "boolean") {
      throw new TypeError("exact must be a boolean");
    }
    const index = this.ensureIndex();
    const candidates = index.search(toCoreBounds(query));
    const result: Feature[] = [];
    for (const feature of candidates) {
      if (
        this.features.get(feature.id) !== feature ||
        (exact && !geometryIntersectsBounds(feature.geometry, query))
      ) {
        continue;
      }
      result.push(feature);
    }
    return this.sortByOrder(result);
  }

  /** O(log n + c) typical: features whose exact geometry contains a point. */
  containsPoint(point: Point2D): Feature[] {
    const checked = readPoint2D(point);
    const query: Bounds2D = { min: checked, max: checked };
    const index = this.ensureIndex();
    const candidates = index.search(toCoreBounds(query));
    const result: Feature[] = [];
    for (const feature of candidates) {
      if (
        this.features.get(feature.id) === feature &&
        geometryContainsPoint(feature.geometry, checked)
      ) {
        result.push(feature);
      }
    }
    return this.sortByOrder(result);
  }

  /** O(log n + c) typical: exact nearest features ordered by distance then insertion order. */
  nearest(point: Point2D, k = 1): NearestFeature[] {
    const query = readPoint2D(point);
    if (!Number.isInteger(k)) {
      throw new TypeError("k must be an integer");
    }
    if (k < 0) {
      throw new RangeError("k must be non-negative");
    }
    if (k === 0 || this._size === 0) {
      return [];
    }
    const index = this.ensureIndex();
    const total = this._size;
    let candidateCount = Math.min(total, Math.max(k, Math.max(4, k * 2)));
    while (true) {
      const boxed = index.nearest(query, candidateCount);
      const refined = boxed.map((result) => ({
        feature: result.value,
        distance: distancePointToGeometry(query, result.value.geometry),
        boxDistance: result.distance,
      }));
      refined.sort(
        (a, b) =>
          a.distance - b.distance ||
          this.orderOf(a.feature) - this.orderOf(b.feature),
      );
      const lastBoxDistance = boxed.length > 0
        ? (boxed[boxed.length - 1] as NearestResult<Feature>).distance
        : 0;
      const enough = candidateCount >= total ||
        (refined.length >= k &&
          (refined[k - 1] as { distance: number }).distance <=
            lastBoxDistance +
              toleranceFor(
                lastBoxDistance,
                (refined[k - 1] as { distance: number }).distance,
              ));
      if (enough) {
        return refined.slice(0, k).map(({ feature, distance }) => ({
          feature,
          distance,
        }));
      }
      const nextCount = Math.min(total, candidateCount * 2);
      if (nextCount === candidateCount) {
        return refined.slice(0, k).map(({ feature, distance }) => ({
          feature,
          distance,
        }));
      }
      candidateCount = nextCount;
    }
  }

  /** O(log n + c) typical: exact features within `radius` of a point, sorted by distance. */
  within(point: Point2D, radius: number): NearestFeature[] {
    const query = readPoint2D(point);
    if (typeof radius !== "number" || !Number.isFinite(radius) || radius < 0) {
      throw new RangeError("radius must be a non-negative finite number");
    }
    if (this._size === 0) {
      return [];
    }
    const index = this.ensureIndex();
    const candidates = index.range(query, radius);
    const result: NearestFeature[] = [];
    for (const candidate of candidates) {
      if (this.features.get(candidate.value.id) !== candidate.value) {
        continue;
      }
      const distance = distancePointToGeometry(query, candidate.value.geometry);
      if (
        distance <=
        radius + toleranceFor(radius, distance)
      ) {
        result.push({ feature: candidate.value, distance });
      }
    }
    result.sort(
      (a, b) =>
        a.distance - b.distance ||
        this.orderOf(a.feature) - this.orderOf(b.feature),
    );
    return result;
  }

  /** O(1) diagnostics about the current index and feature count. */
  indexStats(): {
    readonly kind: string;
    readonly built: boolean;
    readonly dirty: boolean;
    readonly size: number;
    readonly height?: number;
    readonly depth?: number;
  } {
    const base = {
      kind: this.kind,
      built: this.indexBuilt,
      dirty: this.indexDirty,
      size: this._size,
    };
    if (this.index === null) {
      return base;
    }
    const maybeTree = this.index as unknown as { height?: number; depth?: number };
    return {
      ...base,
      ...(maybeTree.height === undefined ? {} : { height: maybeTree.height }),
      ...(maybeTree.depth === undefined ? {} : { depth: maybeTree.depth }),
    };
  }

  /**
   * O(n + index): validates feature geometry/bounds, ids, insertion order, and any built index.
   * Returns `true` or the first failure description.
   */
  override validate(): true | string {
    if (this.features.size !== this._size) {
      return `layer size is ${this._size} but ${this.features.size} features are stored`;
    }
    if (this.orderById.size !== this._size || this.boundsById.size !== this._size) {
      return "layer bounds or order map size does not match feature count";
    }
    if (isPointIndex(this.kind) && this.pointBounds === null) {
      return "point index layer has no universe bounds";
    }
    let lastOrder = -1;
    for (const [id, feature] of this.features) {
      if (feature.id !== id) {
        return `feature map key ${id} does not match feature id ${feature.id}`;
      }
      const order = this.orderById.get(id);
      if (order === undefined) {
        return `feature ${id} has no insertion order`;
      }
      if (order <= lastOrder) {
        return `feature ${id} breaks insertion order`;
      }
      lastOrder = order;
      const bounds = this.boundsById.get(id);
      if (bounds === undefined) {
        return `feature ${id} has no cached bounds`;
      }
      let computed: Bounds2D;
      try {
        computed = geometryBounds(feature.geometry);
      } catch (error) {
        return `feature ${id} has invalid geometry: ${
          error instanceof Error ? error.message : "unknown"
        }`;
      }
      if (
        computed.min[0] !== bounds.min[0] ||
        computed.min[1] !== bounds.min[1] ||
        computed.max[0] !== bounds.max[0] ||
        computed.max[1] !== bounds.max[1]
      ) {
        return `feature ${id} cached bounds do not match its geometry`;
      }
      if (isPointIndex(this.kind)) {
        try {
          this.assertPointAcceptable(feature);
        } catch (error) {
          return `feature ${id} is not valid for point index: ${
            error instanceof Error ? error.message : "unknown"
          }`;
        }
      }
    }
    if (this.index !== null && !this.indexDirty) {
      if (this.index.size !== this._size) {
        return `cached index is stale (${this.index.size} entries vs ${this._size} features)`;
      }
      const indexCheck = this.index.validate();
      if (indexCheck !== true) {
        return `cached index: ${indexCheck}`;
      }
    }
    return true;
  }

  /** O(n): serializes options and features in insertion order. */
  override serialize(): string {
    return serializeRecord("FeatureLayer", {
      name: this.name,
      options: {
        index: this.requestedIndex,
        dynamic: this.dynamicDefault,
        ...(this.maxEntries === undefined ? {} : { maxEntries: this.maxEntries }),
        ...(this.minEntries === undefined ? {} : { minEntries: this.minEntries }),
        split: this.split,
        ...(this.storedBounds === null ? {} : { bounds: this.storedBounds }),
        ...(this.maxDepth === undefined ? {} : { maxDepth: this.maxDepth }),
        ...(this.leafCapacity === undefined ? {} : { leafCapacity: this.leafCapacity }),
      },
      features: this.toArray().map((feature) => ({
        id: feature.id,
        geometry: geometryToJSON(feature.geometry),
        properties: cloneProperties(feature.properties),
      })),
    });
  }

  /** O(n): rebuilds a layer from {@link serialize}; malformed input throws `TypeError`. */
  static deserialize(json: unknown): FeatureLayer {
    const record = parseSerialized(json, "FeatureLayer");
    const name = readString(record, "name");
    const rawOptions = readObject(record.options, "options");
    const options = parseLayerOptions(rawOptions, name);
    const rawFeatures = readArray(record, "features");
    const features: FeatureInput[] = [];
    for (let index = 0; index < rawFeatures.length; index++) {
      const item = readObject(rawFeatures[index], `features[${index}]`);
      const id = readString(item, "id");
      const geometry = normalizeGeometry(
        item.geometry,
        `features[${index}].geometry`,
      );
      const properties = cloneProperties(
        readObject(item.properties, `features[${index}].properties`),
      );
      features.push({ id, geometry, properties });
    }
    return new FeatureLayer({ ...options, name, features });
  }

  /** O(size of input): parses a GeoJSON `FeatureCollection` or single `Feature`. */
  static fromGeoJSON(
    input: string | Record<string, unknown>,
    options: Omit<FeatureLayerOptions, "features"> = {},
  ): FeatureLayer {
    let parsed: unknown = input;
    if (typeof input === "string") {
      try {
        parsed = JSON.parse(input);
      } catch {
        throw new TypeError("GeoJSON input is not valid JSON");
      }
    }
    const root = readObject(parsed, "geojson");
    let rawFeatures: unknown[];
    if (root.type === "FeatureCollection") {
      rawFeatures = readArray(root, "features");
    } else if (root.type === "Feature") {
      rawFeatures = [root];
    } else {
      throw new TypeError("GeoJSON must be a Feature or FeatureCollection");
    }
    const generated = new Set<string>();
    const features: FeatureInput[] = [];
    for (let index = 0; index < rawFeatures.length; index++) {
      const raw = readObject(rawFeatures[index], `features[${index}]`);
      if (raw.type !== "Feature") {
        throw new TypeError(`features[${index}] is not a GeoJSON Feature`);
      }
      let id: string;
      if (typeof raw.id === "string" && raw.id.length > 0) {
        id = raw.id;
      } else if (typeof raw.id === "number" && Number.isFinite(raw.id)) {
        id = String(raw.id);
      } else {
        id = `feature-${index + 1}`;
        while (generated.has(id)) {
          id = `${id}-${index + 1}`;
        }
      }
      if (generated.has(id)) {
        throw new RangeError(`duplicate GeoJSON feature id ${id}`);
      }
      generated.add(id);
      const properties =
        raw.properties === null || raw.properties === undefined
          ? {}
          : cloneProperties(readObject(raw.properties, `features[${index}].properties`));
      features.push({
        id,
        geometry: normalizeGeometry(raw.geometry, `features[${index}].geometry`),
        properties,
      });
    }
    return new FeatureLayer({ ...options, features });
  }

  /** O(n): serializes the layer as a GeoJSON `FeatureCollection` object. */
  toGeoJSON(): {
    type: "FeatureCollection";
    features: ReturnType<typeof featureToGeoJSON>[];
  } {
    return {
      type: "FeatureCollection",
      features: this.toArray().map(featureToGeoJSON),
    };
  }

  private notifyMutation(): void {
    this.touch();
    for (const listener of this.listeners) {
      listener();
    }
  }

  private orderOf(feature: Feature): number {
    return this.orderById.get(feature.id) ?? Number.MAX_SAFE_INTEGER;
  }

  private sortByOrder(features: Feature[]): Feature[] {
    return features.sort(
      (a, b) => this.orderOf(a) - this.orderOf(b),
    );
  }

  private derivePointBounds(features: Feature[]): Bounds2D {
    let minX = Number.POSITIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;
    for (const feature of features) {
      if (feature.geometry.type !== "Point") {
        throw new RangeError(
          `${this.kind} index only supports Point geometries`,
        );
      }
      const point = feature.geometry.coordinates;
      minX = Math.min(minX, point[0]);
      minY = Math.min(minY, point[1]);
      maxX = Math.max(maxX, point[0]);
      maxY = Math.max(maxY, point[1]);
    }
    if (!Number.isFinite(minX)) {
      throw new RangeError(`${this.kind} index requires bounds`);
    }
    const padding = Math.max(maxX - minX, maxY - minY, 1) * 1e-6;
    return {
      min: [minX - padding, minY - padding],
      max: [maxX + padding, maxY + padding],
    };
  }

  private assertPointAcceptable(feature: Feature): void {
    const point = pointOf(feature.geometry);
    const bounds = this.pointBounds as Bounds2D;
    if (
      point[0] < bounds.min[0] ||
      point[0] > bounds.max[0] ||
      point[1] < bounds.min[1] ||
      point[1] > bounds.max[1]
    ) {
      throw new RangeError("feature point is outside the point-index bounds");
    }
  }

  private validateForIndex(feature: Feature): void {
    if (isPointIndex(this.kind)) {
      this.assertPointAcceptable(feature);
    }
  }

  private canUpdateIndexIncrementally(): boolean {
    return (
      this.index !== null &&
      !this.indexDirty &&
      isIncremental(this.kind)
    );
  }

  private insertIntoIndex(feature: Feature, bounds: Bounds2D): void {
    if (isPointIndex(this.kind)) {
      (this.index as unknown as PointFeatureIndex).insert(
        pointOf(feature.geometry) as Point,
        feature,
      );
    } else {
      this.indexInsertBounds(bounds, feature);
    }
  }

  private indexInsertBounds(bounds: Bounds2D, feature: Feature): void {
    (this.index as unknown as { insert(bounds: Bounds, value: Feature): void }).insert(
      toCoreBounds(bounds),
      feature,
    );
  }

  private ensureIndex(): LayerIndex {
    if (this.index !== null && !this.indexDirty) {
      return this.index;
    }
    this.index = this.buildIndex();
    this.indexDirty = false;
    return this.index;
  }

  private buildIndex(): LayerIndex {
    const entries = [...this.features.values()].map((feature) => {
      const bounds = this.boundsById.get(feature.id) as Bounds2D;
      return [toCoreBounds(bounds), feature] as const;
    });
    switch (this.kind) {
      case "str": {
        const tree = new STRTree<Feature>({
          dimensions: 2,
          ...(this.maxEntries === undefined ? {} : { maxEntries: this.maxEntries }),
        });
        tree.bulkLoad(entries);
        return tree;
      }
      case "rtree": {
        const tree = new RTree<Feature>({
          dimensions: 2,
          split: this.split,
          ...(this.maxEntries === undefined ? {} : { maxEntries: this.maxEntries }),
          ...(this.minEntries === undefined ? {} : { minEntries: this.minEntries }),
        });
        tree.bulkLoad(entries);
        return tree;
      }
      case "rstar": {
        const tree = new RStarTree<Feature>({
          dimensions: 2,
          ...(this.maxEntries === undefined ? {} : { maxEntries: this.maxEntries }),
          ...(this.minEntries === undefined ? {} : { minEntries: this.minEntries }),
        });
        tree.bulkLoad(entries);
        return tree;
      }
      case "quadtree": {
        const tree = new PRQuadtree<Feature>({
          dimensions: 2,
          bounds: toCoreBounds(this.pointBounds as Bounds2D),
          ...(this.maxDepth === undefined ? {} : { maxDepth: this.maxDepth }),
          ...(this.leafCapacity === undefined ? {} : { leafCapacity: this.leafCapacity }),
        });
        tree.build(
          [...this.features.values()].map((feature) => [
            pointOf(feature.geometry) as Point,
            feature,
          ] as const),
        );
        return tree;
      }
      case "linear": {
        const tree = new LinearQuadtree<Feature>({
          dimensions: 2,
          bounds: toCoreBounds(this.pointBounds as Bounds2D),
          ...(this.maxDepth === undefined ? {} : { maxDepth: this.maxDepth }),
          ...(this.leafCapacity === undefined ? {} : { leafCapacity: this.leafCapacity }),
        });
        tree.build(
          [...this.features.values()].map((feature) => [
            pointOf(feature.geometry) as Point,
            feature,
          ] as const),
        );
        return tree;
      }
    }
  }
}

function parseLayerOptions(
  raw: Record<string, unknown>,
  name?: string,
): FeatureLayerOptions {
  const index = raw.index;
  if (typeof index !== "string" || !INDEX_KINDS.includes(index as FeatureIndexKind)) {
    throw new TypeError(`unknown feature index ${String(index)}`);
  }
  if (typeof raw.dynamic !== "boolean") {
    throw new TypeError("dynamic must be a boolean");
  }
  const split = raw.split;
  if (typeof split !== "string" || !SPLITS.includes(split as RTreeSplit)) {
    throw new TypeError(`unknown R-tree split ${String(split)}`);
  }
  const options: FeatureLayerOptions = {
    ...(name === undefined ? {} : { name }),
    index: index as FeatureIndexKind,
    dynamic: raw.dynamic,
    split: split as RTreeSplit,
  };
  if (raw.maxEntries !== undefined) {
    if (typeof raw.maxEntries !== "number" || !Number.isInteger(raw.maxEntries)) {
      throw new TypeError("maxEntries must be an integer");
    }
    options.maxEntries = raw.maxEntries;
  }
  if (raw.minEntries !== undefined) {
    if (typeof raw.minEntries !== "number" || !Number.isInteger(raw.minEntries)) {
      throw new TypeError("minEntries must be an integer");
    }
    options.minEntries = raw.minEntries;
  }
  if (raw.bounds !== undefined) {
    options.bounds = readBounds2D(raw.bounds);
  }
  if (raw.maxDepth !== undefined) {
    if (typeof raw.maxDepth !== "number" || !Number.isInteger(raw.maxDepth)) {
      throw new TypeError("maxDepth must be an integer");
    }
    options.maxDepth = raw.maxDepth;
  }
  if (raw.leafCapacity !== undefined) {
    if (typeof raw.leafCapacity !== "number" || !Number.isInteger(raw.leafCapacity)) {
      throw new TypeError("leafCapacity must be an integer");
    }
    options.leafCapacity = raw.leafCapacity;
  }
  return options;
}
