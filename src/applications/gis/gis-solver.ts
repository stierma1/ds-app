import {
  ContainerBase,
  parseSerialized,
  readArray,
  readObject,
  readString,
  serializeRecord,
} from "../../core/index.ts";
import { FeatureLayer } from "./feature-layer.ts";
import {
  geometryAnchor,
  geometryBounds,
  padBounds2D,
  readBounds2D,
  readPoint2D,
  unionBounds2D,
} from "./geometry.ts";
import { RasterDem } from "./dem.ts";
import { overlayPolygonLayers } from "./overlay.ts";
import { Terrain } from "./terrain.ts";
import {
  geohashEncode,
  HilbertKeyStore,
  hilbertKeyForPoint,
} from "./tiles.ts";
import type { RTreeSplit } from "../../r-trees/index.ts";
import type {
  Bounds2D,
  ContourLine,
  ContourOptions,
  DemOptions,
  DemPatch,
  Feature,
  FeatureIndexKind,
  FeatureInput,
  FeatureLayerOptions,
  GisFeature,
  GisNearestOptions,
  GisSearchOptions,
  GisSolverOptions,
  LayerFeature,
  LayerNearest,
  NearestFeature,
  OverlayResult,
  Point2D,
  SlopeAspect,
  TerrainOptions,
  TerrainSampleInput,
} from "./types.ts";

const INDEX_KINDS: readonly FeatureIndexKind[] = [
  "auto",
  "str",
  "rtree",
  "rstar",
  "quadtree",
  "linear",
];
const SPLITS: readonly RTreeSplit[] = ["quadratic", "linear", "rstar"];

/** Options for building a Hilbert tile index from a solver layer. */
export interface TileIndexOptions {
  /** Universe for the Hilbert curve; defaults to the layer/solver bounds. */
  bounds?: Bounds2D;
  /** Bits per axis; defaults to the solver's `hilbertBits`. */
  bits?: number;
  /** B+-tree order; defaults to 4. */
  order?: number;
}

interface ResolvedSolverOptions {
  readonly index: FeatureIndexKind;
  readonly maxEntries?: number;
  readonly minEntries?: number;
  readonly split: RTreeSplit;
  readonly dynamic: boolean;
  readonly bounds?: Bounds2D;
  readonly maxDepth?: number;
  readonly leafCapacity?: number;
  readonly tileBounds?: Bounds2D;
  readonly hilbertBits: number;
}

interface LayerRegistration {
  readonly layer: FeatureLayer;
  readonly unsubscribe: () => void;
}

interface TileCacheEntry {
  readonly version: number;
  readonly bounds: Bounds2D;
  readonly bits: number;
  readonly order: number;
  readonly allPoints: boolean;
  readonly store: HilbertKeyStore<Feature>;
}

function resolveSolverOptions(options: GisSolverOptions): ResolvedSolverOptions {
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("GisSolver options must be an object");
  }
  const index = options.index ?? "auto";
  if (!INDEX_KINDS.includes(index)) {
    throw new TypeError(`unknown feature index ${String(index)}`);
  }
  const split = options.split ?? "quadratic";
  if (!SPLITS.includes(split)) {
    throw new RangeError("split must be quadratic, linear, or rstar");
  }
  const dynamic = options.dynamic ?? false;
  if (typeof dynamic !== "boolean") {
    throw new TypeError("dynamic must be a boolean");
  }
  const maxEntries = options.maxEntries;
  if (
    maxEntries !== undefined &&
    (!Number.isInteger(maxEntries) || maxEntries < 2)
  ) {
    throw new RangeError("maxEntries must be an integer at least 2");
  }
  const minEntries = options.minEntries;
  if (
    minEntries !== undefined &&
    (!Number.isInteger(minEntries) || minEntries < 1)
  ) {
    throw new RangeError("minEntries must be a positive integer");
  }
  const maxDepth = options.maxDepth;
  if (
    maxDepth !== undefined &&
    (!Number.isInteger(maxDepth) || maxDepth < 0 || maxDepth > 30)
  ) {
    throw new RangeError("maxDepth must be an integer between 0 and 30");
  }
  const leafCapacity = options.leafCapacity;
  if (
    leafCapacity !== undefined &&
    (!Number.isInteger(leafCapacity) || leafCapacity < 1)
  ) {
    throw new RangeError("leafCapacity must be a positive integer");
  }
  const hilbertBits = options.hilbertBits ?? 16;
  if (!Number.isInteger(hilbertBits) || hilbertBits < 1 || hilbertBits > 26) {
    throw new RangeError("hilbertBits must be an integer between 1 and 26");
  }
  return {
    index,
    ...(maxEntries === undefined ? {} : { maxEntries }),
    ...(minEntries === undefined ? {} : { minEntries }),
    split,
    dynamic,
    ...(options.bounds === undefined ? {} : { bounds: readBounds2D(options.bounds, "bounds") }),
    ...(maxDepth === undefined ? {} : { maxDepth }),
    ...(leafCapacity === undefined ? {} : { leafCapacity }),
    ...(options.tileBounds === undefined
      ? {}
      : { tileBounds: readBounds2D(options.tileBounds, "tileBounds") }),
    hilbertBits,
  };
}

function assertLayerName(value: unknown, name = "layer"): asserts value is string {
  if (typeof value !== "string" || value.length === 0) {
    throw new TypeError(`${name} must be a non-empty string`);
  }
}

/**
 * Stateful A7 GIS solver.
 *
 * The solver maintains named feature layers, an optional triangulated terrain (TIN), an optional
 * compressed raster DEM, and lazy Hilbert tile indexes. It composes the repository's data
 * structures rather than duplicating them:
 *
 * - Feature layers use Part 20 packed STR trees (default bulk/static layers) or dynamic R*-trees,
 *   and Part 18 PR/linear quadtrees for Point-only layers.
 * - TIN topology and point location use Part 16 `PlanarGraph` and `TrapezoidalMap`; rasters use a
 *   compressed block tree addressed by Part 18 Morton codes.
 * - Map overlay uses Part 16's DCEL overlay, with exact attribute joins through each layer's
 *   spatial index.
 * - Hilbert tile indexes store features in a Part 14 `BPlusTree`, turning a window query into a
 *   few contiguous range scans.
 *
 * **State and caching.** Each layer is authoritative for its own features. The solver tracks layer
 * registrations and caches: `featureLayer.index` is rebuilt lazily after a static edit; TIN and DEM
 * objects are replaced atomically by `setTerrain`/`setDem`; and every tile store is tagged with the
 * layer's mutation version so an edit invalidates only that layer's Hilbert cache. Layer mutations
 * notify the solver through a subscription, which refreshes the solver size and version in O(1).
 *
 * **Performance summary** (`n` features in a layer, `L` layers, `k` query results, `c` exact
 * candidates examined, `t` TIN triangles, `W×H` DEM cells, `b` quadtree blocks covering a tile
 * window, `B` B+-tree order, `h = log_B n`):
 *
 * | Operation | Time | Notes |
 * |-----------|------|-------|
 * | `addLayer` / `removeLayer` | O(1) | Map operation plus subscribe/unsubscribe |
 * | `insert` (static layer) | O(geometry size) + O(1) invalidation | Next layer query pays O(n log n) STR rebuild |
 * | `insert` / `updateFeature` / `delete` (dynamic layer) | O(log n) typical | Part 20 R*-tree or Part 18 quadtree incremental edit |
 * | `get` / `has` | O(1) per layer, O(L) without a layer name | Layer map lookup then id map lookup |
 * | `search` (one layer) | O(log n + c) typical after lazy index build | Exact geometry filter; `{exact:false}` returns bbox candidates |
 * | `searchAll` / `search` (all layers) | O(Σ(log nᵢ + cᵢ)) | Concatenates per-layer results in layer creation order |
 * | `nearest(point, k)` | O(L·(log n + c) log n) typical | Exact k nearest per layer, merged and sorted; ties by layer/insertion order |
 * | `within(point, radius)` | O(L·(log n + c)) typical | Per-layer radius query, exact geometry filter, distance sort |
 * | `containsPoint` / `featuresAt` | O(L·(log n + c)) typical | Uses each layer's index then exact point-in-polygon/line test |
 * | `buildTerrain` / `fromSamples` | O(n²) worst, O(n log n) expected + DCEL/trapezoidal build | Part 16 topology and location map |
 * | `elevationAt` / `slopeAt` | O(log t) typical | TIN trapezoidal location; falls back to DEM bilinear O(1) |
 * | `contours` | O(t + r log r) typical | Marching triangles and polyline stitching |
 * | `buildDem` | O(W·H log max(W,H)) | Morton-addressed compressed block tree |
 * | `demElevationAt` / `demPatchAt` | O(1) bilinear / O(log max(W,H)) | Level-of-detail query stops at uniform blocks |
 * | `overlay` | O((n + k)² + F·(log n + c)) typical | Part 16 pairwise overlay; attributes joined via input indexes |
 * | `tileIndex` | O(n + n·(bits + h)) first call per layer version; O(1) cached | Part 14 B+-tree keyed by Hilbert code |
 * | `tileWindow` (Point layer) | O(b·h + s + k log k) typical | Hilbert range scans over disjoint covering blocks (`s` scanned points filtered exactly); non-Point layers fall back to exact layer search |
 * | `validate` | O(layers + terrain + DEM + cached tile stores) | Validates each authoritative structure and synchronized cache |
 * | `serialize` / `deserialize` | O(layers + terrain + DEM) | Tile caches and spatial indexes rebuild lazily |
 * | Space | O(total features + layers + terrain + DEM) | One authoritative map per layer plus lazy indexes and tile caches |
 */
export class GisSolver extends ContainerBase<GisFeature> {
  private readonly defaults: ResolvedSolverOptions;
  private readonly layerMap = new Map<string, LayerRegistration>();
  private readonly tileCaches = new Map<string, TileCacheEntry>();
  private terrainState: Terrain | null = null;
  private demState: RasterDem | null = null;

  constructor(options: GisSolverOptions = {}) {
    super();
    this.defaults = resolveSolverOptions(options);
    if (options.layers !== undefined) {
      if (
        options.layers === null ||
        typeof options.layers !== "object" ||
        typeof (options.layers as { [Symbol.iterator]?: unknown })[Symbol.iterator] !==
          "function"
      ) {
        throw new TypeError("layers must be an iterable of layer names or specs");
      }
      for (const entry of options.layers) {
        if (typeof entry === "string") {
          assertLayerName(entry, "layer name");
          this.addLayer(entry);
        } else {
          if (
            entry === null ||
            typeof entry !== "object" ||
            Array.isArray(entry)
          ) {
            throw new TypeError("layer spec must be a name or { name, options }");
          }
          assertLayerName(entry.name, "layer name");
          if (
            entry.options !== undefined &&
            (entry.options === null ||
              typeof entry.options !== "object" ||
              Array.isArray(entry.options))
          ) {
            throw new TypeError("layer spec options must be an object");
          }
          this.addLayer(entry.name, entry.options ?? {});
        }
      }
    } else {
      this.addLayer("default");
    }
    if (options.terrain !== undefined) {
      this.terrainState = new Terrain({ samples: options.terrain });
    }
    if (options.dem !== undefined) {
      this.demState = new RasterDem(options.dem);
    }
    this.recomputeSize();
  }

  /** O(1): current TIN terrain, if any. */
  get terrain(): Terrain | null {
    return this.terrainState;
  }

  /** O(1): current raster DEM, if any. */
  get dem(): RasterDem | null {
    return this.demState;
  }

  /** O(1): Hilbert tile bits per axis. */
  get hilbertBits(): number {
    return this.defaults.hilbertBits;
  }

  /** O(L): layer names in creation order. */
  layerNames(): string[] {
    return [...this.layerMap.keys()];
  }

  /** O(1): true when a layer exists. */
  hasLayer(name: string): boolean {
    assertLayerName(name);
    return this.layerMap.has(name);
  }

  /** O(1): the named layer, if present. */
  layer(name = "default"): FeatureLayer | undefined {
    assertLayerName(name);
    return this.layerMap.get(name)?.layer;
  }

  /** Alias for {@link layer}. */
  getLayer(name = "default"): FeatureLayer | undefined {
    return this.layer(name);
  }

  /** O(L): layer snapshots in creation order. */
  layers(): FeatureLayer[] {
    return [...this.layerMap.values()].map((entry) => entry.layer);
  }

  /** O(1): creates a layer and registers its mutation listener. */
  addLayer(
    name: string,
    options: Partial<Omit<FeatureLayerOptions, "name">> = {},
  ): FeatureLayer {
    assertLayerName(name);
    if (this.layerMap.has(name)) {
      throw new RangeError(`layer ${name} already exists`);
    }
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("layer options must be an object");
    }
    const layerOptions: FeatureLayerOptions = {
      ...options,
      name,
      index: options.index ?? this.defaults.index,
      dynamic: options.dynamic ?? this.defaults.dynamic,
      split: options.split ?? this.defaults.split,
      ...(options.maxEntries === undefined && this.defaults.maxEntries !== undefined
        ? { maxEntries: this.defaults.maxEntries }
        : {}),
      ...(options.minEntries === undefined && this.defaults.minEntries !== undefined
        ? { minEntries: this.defaults.minEntries }
        : {}),
      ...(options.bounds === undefined && this.defaults.bounds !== undefined
        ? { bounds: this.defaults.bounds }
        : {}),
      ...(options.maxDepth === undefined && this.defaults.maxDepth !== undefined
        ? { maxDepth: this.defaults.maxDepth }
        : {}),
      ...(options.leafCapacity === undefined && this.defaults.leafCapacity !== undefined
        ? { leafCapacity: this.defaults.leafCapacity }
        : {}),
    };
    const layer = new FeatureLayer(layerOptions);
    this.registerLayer(layer);
    this.touch();
    return layer;
  }

  /** O(1): removes a layer, its features, and its cached tile index. */
  removeLayer(name: string): boolean {
    assertLayerName(name);
    const entry = this.layerMap.get(name);
    if (entry === undefined) {
      return false;
    }
    entry.unsubscribe();
    this.layerMap.delete(name);
    this.tileCaches.delete(name);
    this.recomputeSize();
    this.touch();
    return true;
  }

  /** O(geometry size): inserts a feature into `default` or the specified layer. */
  insert(
    feature: FeatureInput,
    options?: string | { layer?: string },
  ): Feature {
    const layerName = resolveLayerArgument(options);
    const layer = this.ensureLayer(layerName);
    return layer.add(feature);
  }

  /** Alias for {@link insert}. */
  addFeature(
    feature: FeatureInput,
    options?: string | { layer?: string },
  ): Feature {
    return this.insert(feature, options);
  }

  /** O(1) or O(L): feature lookup in one layer or the first layer that has the id. */
  get(id: string, layerName?: string): Feature | undefined {
    if (layerName !== undefined) {
      assertLayerName(layerName);
      return this.layerMap.get(layerName)?.layer.get(id);
    }
    for (const entry of this.layerMap.values()) {
      const found = entry.layer.get(id);
      if (found !== undefined) {
        return found;
      }
    }
    return undefined;
  }

  /** O(1) or O(L): membership test. */
  has(id: string, layerName?: string): boolean {
    return this.get(id, layerName) !== undefined;
  }

  /** Alias for {@link get}. */
  findFeature(id: string, layerName?: string): Feature | undefined {
    return this.get(id, layerName);
  }

  /** O(geometry size) plus index edit: updates a feature in the named or owning layer. */
  updateFeature(
    id: string,
    feature: FeatureInput,
    layerName?: string,
  ): Feature | undefined {
    if (layerName !== undefined) {
      assertLayerName(layerName);
      return this.layerMap.get(layerName)?.layer.update(id, feature);
    }
    for (const entry of this.layerMap.values()) {
      if (entry.layer.has(id)) {
        return entry.layer.update(id, feature);
      }
    }
    return undefined;
  }

  /** O(1) or O(L): removes a feature from the named layer or first owning layer. */
  delete(id: string, layerName?: string): boolean {
    if (layerName !== undefined) {
      assertLayerName(layerName);
      return this.layerMap.get(layerName)?.layer.delete(id) ?? false;
    }
    for (const entry of this.layerMap.values()) {
      if (entry.layer.delete(id)) {
        return true;
      }
    }
    return false;
  }

  /** Alias for {@link delete}. */
  removeFeature(id: string, layerName?: string): boolean {
    return this.delete(id, layerName);
  }

  /** Alias for {@link delete}. */
  deleteFeature(id: string, layerName?: string): boolean {
    return this.delete(id, layerName);
  }

  /** O(total features): features in layer creation order, then per-layer insertion order. */
  override toArray(): GisFeature[] {
    const result: GisFeature[] = [];
    for (const entry of this.layerMap.values()) {
      result.push(...entry.layer.toArray());
    }
    return result;
  }

  /** O(total features) snapshot, O(1) per step; solver or layer mutations invalidate it. */
  override [Symbol.iterator](): IterableIterator<GisFeature> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(log n + c) typical per layer: closed-window feature query. */
  search(bounds: Bounds2D, options: GisSearchOptions = {}): Feature[] {
    const query = readBounds2D(bounds);
    const exact = options.exact ?? true;
    if (typeof exact !== "boolean") {
      throw new TypeError("exact must be a boolean");
    }
    if (options.layer !== undefined) {
      assertLayerName(options.layer);
      return this.layerMap.get(options.layer)?.layer.search(query, { exact }) ?? [];
    }
    const result: Feature[] = [];
    for (const entry of this.layerMap.values()) {
      result.push(
        ...entry.layer.search(query, { exact }),
      );
    }
    return result;
  }

  /** O(Σ(log nᵢ + cᵢ)): window results annotated with their owning layer. */
  searchAll(bounds: Bounds2D, options: GisSearchOptions = {}): LayerFeature[] {
    const query = readBounds2D(bounds);
    const exact = options.exact ?? true;
    if (typeof exact !== "boolean") {
      throw new TypeError("exact must be a boolean");
    }
    const results: LayerFeature[] = [];
    if (options.layer !== undefined) {
      assertLayerName(options.layer);
      const entry = this.layerMap.get(options.layer);
      if (entry === undefined) {
        return [];
      }
      for (const feature of entry.layer.search(query, { exact })) {
        results.push({ layer: entry.layer.name, feature });
      }
      return results;
    }
    for (const entry of this.layerMap.values()) {
      for (const feature of entry.layer.search(query, { exact })) {
        results.push({ layer: entry.layer.name, feature });
      }
    }
    return results;
  }

  /** O(Σ(log nᵢ + cᵢ)): features whose exact geometry contains a point. */
  containsPoint(
    point: Point2D,
    layerName?: string,
  ): Feature[] {
    const query = readPoint2D(point);
    if (layerName !== undefined) {
      assertLayerName(layerName);
      return this.layerMap.get(layerName)?.layer.containsPoint(query) ?? [];
    }
    const results: Feature[] = [];
    for (const entry of this.layerMap.values()) {
      results.push(...entry.layer.containsPoint(query));
    }
    return results;
  }

  /** O(Σ(log nᵢ + cᵢ)): containing features annotated with layer names. */
  featuresAt(point: Point2D, layerName?: string): LayerFeature[] {
    const query = readPoint2D(point);
    const results: LayerFeature[] = [];
    const entries = layerName === undefined
      ? [...this.layerMap.values()]
      : (() => {
          assertLayerName(layerName);
          const entry = this.layerMap.get(layerName);
          return entry === undefined ? [] : [entry];
        })();
    for (const entry of entries) {
      for (const feature of entry.layer.containsPoint(query)) {
        results.push({ layer: entry.layer.name, feature });
      }
    }
    return results;
  }

  /** O(L·(log n + c) log n) typical: exact nearest features across layers or one layer. */
  nearest(
    point: Point2D,
    k = 1,
    options: GisNearestOptions = {},
  ): LayerNearest[] {
    const query = readPoint2D(point);
    if (!Number.isInteger(k)) {
      throw new TypeError("k must be an integer");
    }
    if (k < 0) {
      throw new RangeError("k must be non-negative");
    }
    const maxDistance = options.maxDistance;
    if (
      maxDistance !== undefined &&
      (typeof maxDistance !== "number" ||
        !Number.isFinite(maxDistance) ||
        maxDistance < 0)
    ) {
      throw new RangeError("maxDistance must be a non-negative finite number");
    }
    if (k === 0) {
      return [];
    }
    const entries: Array<{ layerIndex: number; entry: LayerRegistration }> = [];
    if (options.layer !== undefined) {
      assertLayerName(options.layer);
      const entry = this.layerMap.get(options.layer);
      if (entry !== undefined) {
        entries.push({ layerIndex: 0, entry });
      }
    } else {
      let layerIndex = 0;
      for (const entry of this.layerMap.values()) {
        entries.push({ layerIndex, entry });
        layerIndex++;
      }
    }
    const merged: Array<LayerNearest & { tie: number }> = [];
    for (const { layerIndex, entry } of entries) {
      const found = entry.layer.nearest(query, k);
      for (let tie = 0; tie < found.length; tie++) {
        const candidate = found[tie] as NearestFeature;
        if (
          maxDistance !== undefined &&
          candidate.distance > maxDistance
        ) {
          continue;
        }
        merged.push({
          layer: entry.layer.name,
          feature: candidate.feature,
          distance: candidate.distance,
          tie: layerIndex * 1e9 + tie,
        });
      }
    }
    merged.sort((a, b) => a.distance - b.distance || a.tie - b.tie);
    return merged.slice(0, k).map(({ layer, feature, distance }) => ({
      layer,
      feature,
      distance,
    }));
  }

  /** O(L·(log n + c)) typical: exact features within a radius of a point. */
  within(
    point: Point2D,
    radius: number,
    layerName?: string,
  ): LayerNearest[] {
    const query = readPoint2D(point);
    if (typeof radius !== "number" || !Number.isFinite(radius) || radius < 0) {
      throw new RangeError("radius must be a non-negative finite number");
    }
    const entries: LayerRegistration[] = [];
    if (layerName !== undefined) {
      assertLayerName(layerName);
      const entry = this.layerMap.get(layerName);
      if (entry !== undefined) entries.push(entry);
    } else {
      entries.push(...this.layerMap.values());
    }
    const merged: Array<LayerNearest & { tie: number }> = [];
    let layerIndex = 0;
    for (const entry of entries) {
      const found = entry.layer.within(query, radius);
      for (let tie = 0; tie < found.length; tie++) {
        const candidate = found[tie] as NearestFeature;
        merged.push({
          layer: entry.layer.name,
          feature: candidate.feature,
          distance: candidate.distance,
          tie: layerIndex * 1e9 + tie,
        });
      }
      layerIndex++;
    }
    merged.sort((a, b) => a.distance - b.distance || a.tie - b.tie);
    return merged.map(({ layer, feature, distance }) => ({
      layer,
      feature,
      distance,
    }));
  }

  /** O(1): installs or clears the TIN terrain. */
  setTerrain(terrain: Terrain | null): this {
    if (terrain !== null && !(terrain instanceof Terrain)) {
      throw new TypeError("terrain must be a Terrain or null");
    }
    this.terrainState = terrain;
    this.touch();
    return this;
  }

  /** O(n²) worst / O(n log n) expected: builds and installs a TIN from samples. */
  buildTerrain(
    samples: Iterable<TerrainSampleInput>,
    options: Omit<TerrainOptions, "samples"> = {},
  ): this {
    this.terrainState = Terrain.fromSamples(samples, options);
    this.touch();
    return this;
  }

  /** O(1): clears the TIN terrain. */
  clearTerrain(): this {
    this.terrainState = null;
    this.touch();
    return this;
  }

  /** O(log t) typical: TIN elevation, falling back to the DEM bilinear elevation. */
  elevationAt(point: Point2D): number | undefined {
    if (this.terrainState !== null) {
      const value = this.terrainState.elevationAt(point);
      if (value !== undefined || this.demState === null) {
        return value;
      }
    }
    return this.demState?.elevationAt(point);
  }

  /** O(log t) typical: TIN slope/aspect at a point. */
  slopeAt(point: Point2D): SlopeAspect | undefined {
    return this.terrainState?.slopeAt(point);
  }

  /** O(t + r log r) typical: TIN contour polylines. */
  contours(interval: number, options?: ContourOptions): ContourLine[] {
    if (this.terrainState === null) {
      return [];
    }
    return this.terrainState.contours(interval, options);
  }

  /** O(1): installs or clears the raster DEM. */
  setDem(dem: RasterDem | null): this {
    if (dem !== null && !(dem instanceof RasterDem)) {
      throw new TypeError("dem must be a RasterDem or null");
    }
    this.demState = dem;
    this.touch();
    return this;
  }

  /** O(W·H log W): builds and installs a compressed raster DEM. */
  buildDem(options: DemOptions): this {
    this.demState = new RasterDem(options);
    this.touch();
    return this;
  }

  /** O(1): clears the raster DEM. */
  clearDem(): this {
    this.demState = null;
    this.touch();
    return this;
  }

  /** O(1): DEM bilinear elevation. */
  demElevationAt(point: Point2D): number | undefined {
    return this.demState?.elevationAt(point);
  }

  /** O(log max(W,H)): DEM level-of-detail block summary at a point. */
  demPatchAt(point: Point2D, level = 0): DemPatch | undefined {
    return this.demState?.patchAt(point, level);
  }

  /** O(W·H + r log r): DEM marching-squares contours at one level. */
  demContours(level: number): ContourLine[] {
    return this.demState?.contours(level) ?? [];
  }

  /** O((n + k)² + F·(log n + c)): polygon overlay with attribute join. */
  overlay(layerA: string, layerB: string): OverlayResult {
    assertLayerName(layerA, "layerA");
    assertLayerName(layerB, "layerB");
    const first = this.layerMap.get(layerA)?.layer;
    const second = this.layerMap.get(layerB)?.layer;
    if (first === undefined) {
      throw new RangeError(`unknown layer ${layerA}`);
    }
    if (second === undefined) {
      throw new RangeError(`unknown layer ${layerB}`);
    }
    return overlayPolygonLayers(first, second);
  }

  /**
   * O(n + n·(bits + h)) first call per layer version: builds and caches a Hilbert-keyed B+-tree
   * store over the layer's feature anchors. Subsequent calls return the cached store in O(1) until
   * the layer is edited.
   */
  tileIndex(layerName = "default", options: TileIndexOptions = {}): HilbertKeyStore<Feature> {
    assertLayerName(layerName);
    const entry = this.ensureTileCache(layerName, options);
    return entry.store;
  }

  /** O(b·h + k log k) typical: Hilbert range-scan window for Point layers; exact search otherwise. */
  tileWindow(bounds: Bounds2D, layerName = "default"): Feature[] {
    assertLayerName(layerName);
    const layer = this.layerMap.get(layerName)?.layer;
    if (layer === undefined) {
      return [];
    }
    const query = readBounds2D(bounds);
    const cache = this.ensureTileCache(layerName, {});
    if (!cache.allPoints) {
      return layer.search(query, { exact: true });
    }
    return cache.store.window(query);
  }

  /** O(precision): geohash of a longitude/latitude point. */
  geohash(point: Point2D, precision = 12): string {
    return geohashEncode(point, precision);
  }

  /** O(bits): Hilbert tile key of a point using the solver/layer tile bounds. */
  hilbertKey(
    point: Point2D,
    options: { layer?: string; bounds?: Bounds2D; bits?: number } = {},
  ): bigint {
    const bounds = options.bounds !== undefined
      ? readBounds2D(options.bounds)
      : this.resolveTileBounds(options.layer ?? "default");
    const bits = options.bits ?? this.defaults.hilbertBits;
    return hilbertKeyForPoint(point, bounds, bits);
  }

  /** Alias for {@link hilbertKey}. */
  tileKey(
    point: Point2D,
    options: { layer?: string; bounds?: Bounds2D; bits?: number } = {},
  ): bigint {
    return this.hilbertKey(point, options);
  }

  /** O(total features + terrain + DEM): clears feature contents, terrain, DEM, and tile caches. */
  override clear(): void {
    for (const entry of this.layerMap.values()) {
      entry.layer.clear();
    }
    this.terrainState = null;
    this.demState = null;
    this.tileCaches.clear();
    this._size = 0;
    this.touch();
  }

  /** O(layers + terrain + DEM + caches): validates every owned authoritative and derived state. */
  override validate(): true | string {
    let total = 0;
    for (const [name, entry] of this.layerMap) {
      if (entry.layer.name !== name) {
        return `layer map key ${name} does not match layer name ${entry.layer.name}`;
      }
      const layerCheck = entry.layer.validate();
      if (layerCheck !== true) {
        return `layer ${name}: ${layerCheck}`;
      }
      total += entry.layer.size;
      const cached = this.tileCaches.get(name);
      if (cached !== undefined && cached.version === entry.layer.version) {
        const storeCheck = cached.store.validate();
        if (storeCheck !== true) {
          return `layer ${name} tile index: ${storeCheck}`;
        }
        if (cached.store.size !== entry.layer.size) {
          return `layer ${name} tile index is stale (${cached.store.size} vs ${entry.layer.size})`;
        }
      }
    }
    if (total !== this._size) {
      return `solver size is ${this._size} but layers hold ${total} features`;
    }
    if (this.terrainState !== null) {
      const terrainCheck = this.terrainState.validate();
      if (terrainCheck !== true) {
        return `terrain: ${terrainCheck}`;
      }
    }
    if (this.demState !== null) {
      const demCheck = this.demState.validate();
      if (demCheck !== true) {
        return `dem: ${demCheck}`;
      }
    }
    return true;
  }

  /** O(layers + terrain + DEM): serializes authoritative state; caches rebuild lazily. */
  override serialize(): string {
    const layers = [...this.layerMap.values()].map((entry) => ({
      name: entry.layer.name,
      layer: JSON.parse(entry.layer.serialize()) as Record<string, unknown>,
    }));
    return serializeRecord("GisSolver", {
      options: {
        index: this.defaults.index,
        dynamic: this.defaults.dynamic,
        split: this.defaults.split,
        hilbertBits: this.defaults.hilbertBits,
        ...(this.defaults.maxEntries === undefined
          ? {}
          : { maxEntries: this.defaults.maxEntries }),
        ...(this.defaults.minEntries === undefined
          ? {}
          : { minEntries: this.defaults.minEntries }),
        ...(this.defaults.bounds === undefined
          ? {}
          : { bounds: this.defaults.bounds }),
        ...(this.defaults.maxDepth === undefined
          ? {}
          : { maxDepth: this.defaults.maxDepth }),
        ...(this.defaults.leafCapacity === undefined
          ? {}
          : { leafCapacity: this.defaults.leafCapacity }),
        ...(this.defaults.tileBounds === undefined
          ? {}
          : { tileBounds: this.defaults.tileBounds }),
      },
      layers,
      terrain: this.terrainState === null
        ? null
        : JSON.parse(this.terrainState.serialize()) as Record<string, unknown>,
      dem: this.demState === null
        ? null
        : JSON.parse(this.demState.serialize()) as Record<string, unknown>,
    });
  }

  /** O(layers + terrain + DEM): restores a solver from {@link serialize}. */
  static deserialize(json: unknown): GisSolver {
    const record = parseSerialized(json, "GisSolver");
    const rawOptions = readObject(record.options, "options");
    const options: GisSolverOptions = parseSolverOptions(rawOptions);
    const solver = new GisSolver({ ...options, layers: [] });
    const rawLayers = readArray(record, "layers");
    for (let index = 0; index < rawLayers.length; index++) {
      const item = readObject(rawLayers[index], `layers[${index}]`);
      const name = readString(item, "name");
      const layerRecord = readObject(item.layer, `layers[${index}].layer`);
      const layer = FeatureLayer.deserialize(layerRecord);
      if (layer.name !== name) {
        throw new TypeError(
          `layers[${index}] name ${name} does not match its layer payload ${layer.name}`,
        );
      }
      if (solver.layerMap.has(name)) {
        throw new TypeError(`layers[${index}] duplicates layer ${name}`);
      }
      solver.registerLayer(layer);
    }
    if (record.terrain !== null && record.terrain !== undefined) {
      solver.terrainState = Terrain.deserialize(
        readObject(record.terrain, "terrain"),
      );
    }
    if (record.dem !== null && record.dem !== undefined) {
      solver.demState = RasterDem.deserialize(
        readObject(record.dem, "dem"),
      );
    }
    solver.recomputeSize();
    solver.touch();
    return solver;
  }

  private registerLayer(layer: FeatureLayer): void {
    const unsubscribe = layer.subscribe(() => {
      this.recomputeSize();
      const cached = this.tileCaches.get(layer.name);
      if (cached !== undefined && cached.version !== layer.version) {
        this.tileCaches.delete(layer.name);
      }
      this.touch();
    });
    this.layerMap.set(layer.name, { layer, unsubscribe });
    this.recomputeSize();
  }

  private ensureLayer(name: string): FeatureLayer {
    const existing = this.layerMap.get(name);
    if (existing !== undefined) {
      return existing.layer;
    }
    return this.addLayer(name);
  }

  private recomputeSize(): void {
    let total = 0;
    for (const entry of this.layerMap.values()) {
      total += entry.layer.size;
    }
    this._size = total;
  }

  private computeLayerBounds(layer: FeatureLayer): Bounds2D | null {
    let bounds: Bounds2D | null = null;
    for (const feature of layer) {
      const featureBounds = geometryBounds(feature.geometry);
      bounds = bounds === null ? featureBounds : unionBounds2D(bounds, featureBounds);
    }
    return bounds;
  }

  private resolveTileBounds(layerName: string): Bounds2D {
    if (this.defaults.tileBounds !== undefined) {
      return this.defaults.tileBounds;
    }
    const layer = this.layerMap.get(layerName)?.layer;
    if (layer !== undefined) {
      const layerBounds = this.computeLayerBounds(layer);
      if (layerBounds !== null) {
        return padBounds2D(layerBounds, 0);
      }
    }
    if (this.defaults.bounds !== undefined) {
      return this.defaults.bounds;
    }
    return { min: [-1, -1], max: [1, 1] };
  }

  private ensureTileCache(
    layerName: string,
    options: TileIndexOptions,
  ): TileCacheEntry {
    const registration = this.layerMap.get(layerName);
    if (registration === undefined) {
      throw new RangeError(`unknown layer ${layerName}`);
    }
    const layer = registration.layer;
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("tile index options must be an object");
    }
    const bounds = options.bounds !== undefined
      ? readBounds2D(options.bounds, "bounds")
      : this.resolveTileBounds(layerName);
    const bits = options.bits ?? this.defaults.hilbertBits;
    const order = options.order ?? 4;
    const cached = this.tileCaches.get(layerName);
    if (
      cached !== undefined &&
      cached.version === layer.version &&
      cached.bits === bits &&
      cached.order === order &&
      cached.bounds.min[0] === bounds.min[0] &&
      cached.bounds.min[1] === bounds.min[1] &&
      cached.bounds.max[0] === bounds.max[0] &&
      cached.bounds.max[1] === bounds.max[1]
    ) {
      return cached;
    }
    const store = new HilbertKeyStore<Feature>({ bounds, bits, order });
    let allPoints = true;
    for (const feature of layer) {
      if (feature.geometry.type !== "Point") {
        allPoints = false;
      }
      store.insert(geometryAnchor(feature.geometry), feature);
    }
    const entry: TileCacheEntry = {
      version: layer.version,
      bounds,
      bits,
      order,
      allPoints,
      store,
    };
    this.tileCaches.set(layerName, entry);
    return entry;
  }
}

function resolveLayerArgument(options?: string | { layer?: string }): string {
  if (options === undefined) {
    return "default";
  }
  if (typeof options === "string") {
    assertLayerName(options);
    return options;
  }
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("insert options must be a string or { layer }");
  }
  const layer = options.layer ?? "default";
  assertLayerName(layer);
  return layer;
}

function parseSolverOptions(raw: Record<string, unknown>): GisSolverOptions {
  const options: GisSolverOptions = {};
  if (raw.index !== undefined) {
    if (typeof raw.index !== "string" || !INDEX_KINDS.includes(raw.index as FeatureIndexKind)) {
      throw new TypeError(`unknown feature index ${String(raw.index)}`);
    }
    options.index = raw.index as FeatureIndexKind;
  }
  if (raw.dynamic !== undefined) {
    if (typeof raw.dynamic !== "boolean") {
      throw new TypeError("dynamic must be a boolean");
    }
    options.dynamic = raw.dynamic;
  }
  if (raw.split !== undefined) {
    if (typeof raw.split !== "string" || !SPLITS.includes(raw.split as RTreeSplit)) {
      throw new TypeError(`unknown R-tree split ${String(raw.split)}`);
    }
    options.split = raw.split as RTreeSplit;
  }
  if (raw.hilbertBits !== undefined) {
    if (typeof raw.hilbertBits !== "number" || !Number.isInteger(raw.hilbertBits)) {
      throw new TypeError("hilbertBits must be an integer");
    }
    options.hilbertBits = raw.hilbertBits;
  }
  for (const key of ["maxEntries", "minEntries", "maxDepth", "leafCapacity"] as const) {
    const value = raw[key];
    if (value !== undefined) {
      if (typeof value !== "number" || !Number.isInteger(value)) {
        throw new TypeError(`${key} must be an integer`);
      }
      options[key] = value;
    }
  }
  if (raw.bounds !== undefined) {
    options.bounds = readBounds2D(raw.bounds, "bounds");
  }
  if (raw.tileBounds !== undefined) {
    options.tileBounds = readBounds2D(raw.tileBounds, "tileBounds");
  }
  return options;
}
