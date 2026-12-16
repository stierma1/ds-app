import {
  ContainerBase,
  parseSerialized,
  readArray,
  readNumber,
  readObject,
  readString,
  serializeRecord,
} from "../../core/index.ts";
import {
  CornerStitchedPlane,
  LayoutRectangle,
  type CornerStitchedPlaneOptions,
  type LayoutBounds,
  type LayoutRectInput,
  type LayoutSide,
  type LayoutTile,
} from "./corner-stitched-plane.ts";
import {
  StaticLayoutIndex,
} from "./static-index.ts";
import {
  findClosePairs,
  findCrossLayerPairs,
  type LayoutPair,
} from "./spacing.ts";

/** Construction options for {@link LayoutSolver}. */
export interface LayoutSolverOptions {
  /** Optional fixed bounds shared by every layer's corner-stitched plane. */
  bounds?: LayoutBounds;
  /** Allow auto-expanding unbounded layers; defaults to `true` when no bounds are supplied. */
  autoExpand?: boolean;
  /** Initial layer names; defaults to `["default"]`. */
  layers?: Iterable<string>;
}

/** Per-insert options for {@link LayoutSolver.insert}. */
export interface LayoutInsertOptions {
  layer?: string;
}

/** Per-query options for {@link LayoutSolver.window}. */
export interface LayoutWindowOptions {
  layer?: string;
  /** Return only solid rectangles instead of every tile intersecting the window. */
  solidsOnly?: boolean;
}

/** Result entry returned by {@link LayoutSolver.locateAll}. */
export interface LayerLocation {
  readonly layer: string;
  readonly tile: LayoutTile;
}

interface LayerState {
  readonly name: string;
  readonly plane: CornerStitchedPlane;
  index: StaticLayoutIndex | null;
}

function assertLayerName(value: unknown, name = "layer"): asserts value is string {
  if (typeof value !== "string" || value.length === 0) {
    throw new TypeError(`${name} must be a non-empty string`);
  }
}

function readWindowInput(input: LayoutRectInput): LayoutRectInput {
  if (input === null || typeof input !== "object" || Array.isArray(input)) {
    throw new TypeError("window must be an object with x, y, w, and h");
  }
  for (const [key, value] of [
    ["x", input.x],
    ["y", input.y],
    ["w", input.w],
    ["h", input.h],
  ] as const) {
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new TypeError(`window.${key} must be a finite number`);
    }
  }
  if (input.w <= 0 || input.h <= 0) {
    throw new RangeError("window width and height must be positive");
  }
  return input;
}

/**
 * Stateful multi-layer VLSI layout solver.
 *
 * Each layer owns a {@link CornerStitchedPlane} for interactive Manhattan editing. The solver keeps
 * the layer map, global rectangle insertion order, and a lazy Part 20 {@link StaticLayoutIndex} per
 * layer. Edits invalidate only that layer's static index; DRC spacing checks run a Part 17 interval
 * tree sweep over the layer's live rectangles.
 *
 * Performance summary (`T` tiles in a layer, `n` rectangles, `k` query results):
 *
 * | Operation | Time | Notes |
 * |-----------|------|-------|
 * | `insert` / `remove` | O(tiles bordering the edit) amortized | Delegates local corner-stitching splits/merges; invalidates one lazy index |
 * | `locate` | O(tiles crossed), ~O(sqrt(n)) typical | Uses the layer plane's last-tile hint; O(log n) static queries use {@link StaticPointLocator} |
 * | `neighbors` | O(neighbors on side) | Stitch walk along one side of the rectangle |
 * | `window` | O(tiles intersecting window + boundary) | Interactive plane window via stitches |
 * | `staticWindow` | O(log n + k) typical after O(n log n) lazy build | Packed STR tree; the O(n log n) build is paid once per mutation-free batch |
 * | `checkSpacing` / `checkSpacingBetween` | O((n + k) log n) typical | Sweep over x with augmented interval tree over y |
 * | `validate` | O(total tiles + total rectangles) | Validates every layer plane, handle map, and built static index |
 *
 * All queries and mutations are O(1) map lookups in addition to the table costs. The solver's own
 * state (global insertion-order map and per-layer metadata) is O(n) space on top of the O(T) tiles
 * and O(n) static indexes (built lazily, rebuilt only after an edit).
 */
export class LayoutSolver extends ContainerBase<LayoutRectangle> {
  private readonly planeOptions: CornerStitchedPlaneOptions;
  private readonly storedBounds: LayoutBounds | null;
  private readonly storedAutoExpand: boolean;
  private readonly layerMap = new Map<string, LayerState>();
  private readonly rectLayer = new Map<LayoutRectangle, string>();

  constructor(options: LayoutSolverOptions = {}) {
    super();
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("LayoutSolver options must be an object");
    }
    let bounds: LayoutBounds | null = null;
    if (options.bounds !== undefined) {
      if (
        options.bounds === null ||
        typeof options.bounds !== "object" ||
        Array.isArray(options.bounds)
      ) {
        throw new TypeError("bounds must be an object with x0, y0, x1, and y1");
      }
      for (const key of ["x0", "y0", "x1", "y1"] as const) {
        const value = options.bounds[key];
        if (typeof value !== "number" || !Number.isFinite(value)) {
          throw new TypeError(`bounds.${key} must be a finite number`);
        }
      }
      if (
        !(options.bounds.x0 < options.bounds.x1) ||
        !(options.bounds.y0 < options.bounds.y1)
      ) {
        throw new RangeError("bounds must have x0 < x1 and y0 < y1");
      }
      bounds = {
        x0: options.bounds.x0,
        y0: options.bounds.y0,
        x1: options.bounds.x1,
        y1: options.bounds.y1,
      };
    }
    const autoExpand = options.autoExpand ?? (bounds === null);
    if (typeof autoExpand !== "boolean") {
      throw new TypeError("autoExpand must be a boolean");
    }
    this.storedBounds = bounds;
    this.storedAutoExpand = autoExpand;
    this.planeOptions =
      bounds === null
        ? { autoExpand }
        : { bounds, autoExpand };
    if (options.layers !== undefined) {
      if (
        options.layers === null ||
        typeof options.layers !== "object" ||
        typeof (options.layers as { [Symbol.iterator]?: unknown })[Symbol.iterator] !== "function"
      ) {
        throw new TypeError("layers must be an iterable of layer names");
      }
      for (const name of options.layers) {
        assertLayerName(name);
        this.addLayerInternal(name);
      }
    } else {
      this.addLayerInternal("default");
    }
  }

  /** O(n) layer names in creation order. */
  layerNames(): string[] {
    return [...this.layerMap.keys()];
  }

  /** O(1). */
  hasLayer(name: string): boolean {
    assertLayerName(name);
    return this.layerMap.has(name);
  }

  /** O(1): the interactive corner-stitched plane for a layer, if it exists. */
  plane(name = "default"): CornerStitchedPlane | undefined {
    assertLayerName(name);
    return this.layerMap.get(name)?.plane;
  }

  /**
   * O(1): creates an empty layer. Existing layers throw `RangeError`; this keeps an accidental
   * duplicate layer from silently discarding edits.
   */
  addLayer(name: string): this {
    assertLayerName(name);
    if (this.layerMap.has(name)) {
      throw new RangeError(`layer ${name} already exists`);
    }
    this.addLayerInternal(name);
    this.touch();
    return this;
  }

  /**
   * O(tiles bordering the rectangle) amortized: inserts a rectangle on `default` or the requested
   * layer, auto-creating a missing layer. The layer's static STR index is invalidated in O(1).
   */
  insert(
    input: LayoutRectInput,
    options?: LayoutInsertOptions | string,
  ): LayoutRectangle {
    let layer = "default";
    if (typeof options === "string") {
      layer = options;
    } else if (options !== undefined) {
      if (options === null || typeof options !== "object" || Array.isArray(options)) {
        throw new TypeError("insert options must be an object or layer name");
      }
      layer = options.layer ?? "default";
    }
    assertLayerName(layer);
    const state = this.ensureLayerInternal(layer);
    const rect = state.plane.insert(input);
    this.rectLayer.set(rect, layer);
    this._size++;
    state.index = null;
    this.touch();
    return rect;
  }

  /**
   * O(tiles bordering the rectangle) amortized: removes a rectangle handle from its layer and
   * invalidates that layer's static index. Returns whether the handle was live.
   */
  remove(rect: LayoutRectangle): boolean {
    if (!(rect instanceof LayoutRectangle)) {
      throw new TypeError("remove expects a LayoutRectangle returned by insert");
    }
    const layer = this.rectLayer.get(rect);
    if (layer === undefined) {
      return false;
    }
    const state = this.layerMap.get(layer);
    if (state === undefined || !state.plane.remove(rect)) {
      return false;
    }
    this.rectLayer.delete(rect);
    this._size--;
    state.index = null;
    this.touch();
    return true;
  }

  /** Alias for {@link remove}. */
  delete(rect: LayoutRectangle): boolean {
    return this.remove(rect);
  }

  /** Alias for {@link remove}. */
  erase(rect: LayoutRectangle): boolean {
    return this.remove(rect);
  }

  /**
   * O(tiles crossed), ~O(sqrt(n)) typical: point-locates through one layer's stitched tiles. Returns
   * `undefined` for an unknown layer or a point outside that layer's bounds.
   */
  locate(x: number, y: number, layer = "default"): LayoutTile | undefined {
    assertLayerName(layer);
    const state = this.layerMap.get(layer);
    if (state === undefined) {
      return undefined;
    }
    return state.plane.locate(x, y);
  }

  /** O(tiles crossed): returns the solid rectangle at `(x, y)` when one exists. */
  locateRectangle(
    x: number,
    y: number,
    layer = "default",
  ): LayoutRectangle | undefined {
    const tile = this.locate(x, y, layer);
    return tile !== undefined && tile.solid ? tile : undefined;
  }

  /**
   * O(layers * tiles crossed): point-locates on every layer in creation order and returns each
   * layer's tile at the point (solid or space). Useful for multi-layer overlap inspection.
   */
  locateAll(x: number, y: number): LayerLocation[] {
    const result: LayerLocation[] = [];
    for (const [name, state] of this.layerMap) {
      const tile = state.plane.locate(x, y);
      if (tile !== undefined) {
        result.push({ layer: name, tile });
      }
    }
    return result;
  }

  /**
   * O(neighbors on side): enumerates adjacent tiles along a side of a rectangle. The rectangle
   * handle determines its layer in O(1); an unknown handle throws `RangeError`.
   */
  neighbors(rect: LayoutRectangle, side: LayoutSide): LayoutTile[] {
    if (!(rect instanceof LayoutRectangle)) {
      throw new TypeError("neighbors expects a LayoutRectangle handle");
    }
    const layer = this.rectLayer.get(rect);
    if (layer === undefined) {
      throw new RangeError("rectangle does not belong to this solver");
    }
    const state = this.layerMap.get(layer) as LayerState;
    return state.plane.neighbors(rect, side);
  }

  /**
   * O(tiles intersecting window + boundary) interactive window query through the layer's stitched
   * plane. Pass `{ layer, solidsOnly: true }` to filter to solid rectangles.
   */
  window(
    input: LayoutRectInput,
    options: LayoutWindowOptions | string = {},
  ): LayoutTile[] {
    const query = readWindowInput(input);
    let layer = "default";
    let solidsOnly = false;
    if (typeof options === "string") {
      layer = options;
    } else {
      if (options === null || typeof options !== "object" || Array.isArray(options)) {
        throw new TypeError("window options must be an object or layer name");
      }
      layer = options.layer ?? "default";
      solidsOnly = options.solidsOnly ?? false;
      if (typeof solidsOnly !== "boolean") {
        throw new TypeError("solidsOnly must be a boolean");
      }
    }
    assertLayerName(layer);
    const state = this.layerMap.get(layer);
    if (state === undefined) {
      return [];
    }
    return solidsOnly
      ? state.plane.shapesInWindow(query)
      : state.plane.window(query);
  }

  /** O(tiles intersecting window): shorthand for a solids-only interactive window query. */
  shapesInWindow(input: LayoutRectInput, layer = "default"): LayoutRectangle[] {
    assertLayerName(layer);
    const state = this.layerMap.get(layer);
    if (state === undefined) {
      return [];
    }
    return state.plane.shapesInWindow(input);
  }

  /**
   * O(n log n) first call per layer after an edit; O(1) afterwards. Builds and caches the packed
   * Part 20 STR tree over the layer's solid rectangles. An unknown layer throws `RangeError`.
   */
  staticIndex(layer = "default"): StaticLayoutIndex {
    assertLayerName(layer);
    const state = this.layerMap.get(layer);
    if (state === undefined) {
      throw new RangeError(`unknown layer ${layer}`);
    }
    if (state.index === null) {
      state.index = new StaticLayoutIndex(state.plane.toArray());
    }
    return state.index;
  }

  /** O(1) invalidation + next build O(n log n): forces the layer's static index to rebuild. */
  rebuildStaticIndex(layer = "default"): StaticLayoutIndex {
    assertLayerName(layer);
    const state = this.layerMap.get(layer);
    if (state === undefined) {
      throw new RangeError(`unknown layer ${layer}`);
    }
    state.index = null;
    return this.staticIndex(layer);
  }

  /**
   * O(log n + k) typical after the one-time O(n log n) lazy static-index build: static closed
   * window query on a layer, returning solid rectangles in insertion order.
   */
  staticWindow(input: LayoutRectInput, layer = "default"): LayoutRectangle[] {
    assertLayerName(layer);
    const state = this.layerMap.get(layer);
    if (state === undefined) {
      return [];
    }
    return this.staticIndex(layer).window(readWindowInput(input));
  }

  /**
   * O((n + k) log n) typical: reports overlapping/near pairs on one layer using a Part 17
   * interval-tree sweep. `spacing` is the maximum Euclidean gap; default `0` reports overlapping or
   * touching pairs. The layer's stitched plane is read once in O(n); no static index is built.
   */
  checkSpacing(layer = "default", spacing = 0): LayoutPair[] {
    assertLayerName(layer);
    const state = this.layerMap.get(layer);
    if (state === undefined) {
      return [];
    }
    return findClosePairs(state.plane.toArray(), { spacing });
  }

  /** Alias for `checkSpacing(layer, 0)`. */
  overlaps(layer = "default"): LayoutPair[] {
    return this.checkSpacing(layer, 0);
  }

  /**
   * O((nA + nB + k) log(nA + nB)) typical: reports pairs across two layers whose Euclidean gap is
   * at most `spacing`. When both names are the same layer, all pairs within it are reported.
   */
  checkSpacingBetween(
    layerA: string,
    layerB: string,
    spacing = 0,
  ): LayoutPair[] {
    assertLayerName(layerA, "layerA");
    assertLayerName(layerB, "layerB");
    const a = this.layerMap.get(layerA);
    const b = this.layerMap.get(layerB);
    if (a === undefined || b === undefined) {
      return [];
    }
    if (layerA === layerB) {
      return findClosePairs(a.plane.toArray(), { spacing });
    }
    return findCrossLayerPairs(
      a.plane.toArray(),
      b.plane.toArray(),
      { spacing },
    );
  }

  /** O(n) global solid rectangles in insertion order across all layers. */
  override toArray(): LayoutRectangle[] {
    return [...this.rectLayer.keys()];
  }

  /** O(n) snapshot iterator; any mutation invalidates it (throws `ConcurrentModificationError`). */
  override [Symbol.iterator](): IterableIterator<LayoutRectangle> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(total tiles): clears every layer and discards cached static indexes. */
  override clear(): void {
    for (const state of this.layerMap.values()) {
      state.plane.clear();
      state.index = null;
    }
    this.rectLayer.clear();
    this._size = 0;
    this.touch();
  }

  /**
   * O(total tiles + total rectangles): validates every layer's corner-stitched invariant, the
   * global handle-to-layer map, and any cached static STR index. Returns `true` or the first failure
   * message.
   */
  override validate(): true | string {
    if (this.rectLayer.size !== this._size) {
      return `solver size is ${this._size} but ${this.rectLayer.size} handles are tracked`;
    }
    let counted = 0;
    for (const [name, state] of this.layerMap) {
      const planeResult = state.plane.validate();
      if (planeResult !== true) {
        return `layer ${name}: ${planeResult}`;
      }
      for (const rect of state.plane) {
        counted++;
        if (this.rectLayer.get(rect) !== name) {
          return `rectangle ${rect.id} on layer ${name} has the wrong layer map entry`;
        }
        if (!state.plane.has(rect)) {
          return `rectangle ${rect.id} is missing from layer ${name}`;
        }
      }
      if (state.index !== null) {
        if (state.index.size !== state.plane.size) {
          return `layer ${name}: static index is stale (${state.index.size} vs ${state.plane.size})`;
        }
        const indexResult = state.index.validate();
        if (indexResult !== true) {
          return `layer ${name}: static index: ${indexResult}`;
        }
      }
    }
    if (counted !== this._size) {
      return `solver size is ${this._size} but layers hold ${counted} rectangles`;
    }
    for (const [rect, layer] of this.rectLayer) {
      const state = this.layerMap.get(layer);
      if (state === undefined || !state.plane.has(rect)) {
        return `rectangle ${rect.id} maps to layer ${layer} but is not live there`;
      }
    }
    return true;
  }

  /** O(n) serialization of layers and rectangles in solver insertion order. */
  override serialize(): string {
    return serializeRecord("LayoutSolver", {
      bounds: this.storedBounds,
      autoExpand: this.storedAutoExpand,
      layers: [...this.layerMap.keys()],
      rectangles: [...this.rectLayer.entries()].map(([rect, layer]) => ({
        layer,
        x: rect.x,
        y: rect.y,
        w: rect.width,
        h: rect.height,
      })),
    });
  }

  /** O(n * local edit): rebuilds a solver from serialization; malformed input throws `TypeError`. */
  static deserialize(json: unknown): LayoutSolver {
    const record = parseSerialized(json, "LayoutSolver");
    let bounds: LayoutBounds | undefined;
    if (record.bounds !== null && record.bounds !== undefined) {
      const raw = readObject(record.bounds, "bounds");
      bounds = {
        x0: readNumber(raw, "x0"),
        y0: readNumber(raw, "y0"),
        x1: readNumber(raw, "x1"),
        y1: readNumber(raw, "y1"),
      };
    }
    if (typeof record.autoExpand !== "boolean") {
      throw new TypeError("autoExpand must be a boolean");
    }
    const rawLayers = readArray(record, "layers");
    const layers: string[] = [];
    for (let index = 0; index < rawLayers.length; index++) {
      const name = rawLayers[index];
      if (typeof name !== "string" || name.length === 0) {
        throw new TypeError(`layers[${index}] must be a non-empty string`);
      }
      if (layers.includes(name)) {
        throw new TypeError(`layers[${index}] duplicates ${name}`);
      }
      layers.push(name);
    }
    const solver = new LayoutSolver({
      bounds,
      autoExpand: record.autoExpand,
      layers,
    });
    const rawRectangles = readArray(record, "rectangles");
    for (let index = 0; index < rawRectangles.length; index++) {
      const item = readObject(rawRectangles[index], `rectangles[${index}]`);
      const layer = readString(item, "layer");
      const rect: LayoutRectInput = {
        x: readNumber(item, "x"),
        y: readNumber(item, "y"),
        w: readNumber(item, "w"),
        h: readNumber(item, "h"),
      };
      solver.insert(rect, { layer });
    }
    return solver;
  }

  private addLayerInternal(name: string): void {
    const plane = new CornerStitchedPlane({ ...this.planeOptions });
    this.layerMap.set(name, { name, plane, index: null });
  }

  private ensureLayerInternal(name: string): LayerState {
    let state = this.layerMap.get(name);
    if (state === undefined) {
      this.addLayerInternal(name);
      state = this.layerMap.get(name) as LayerState;
    }
    return state;
  }
}

/** Descriptive alias matching the naming of the other application solvers. */
export { LayoutSolver as VlsiLayoutSolver };
