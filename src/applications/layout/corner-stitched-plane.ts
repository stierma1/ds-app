import {
  ContainerBase,
  parseSerialized,
  readArray,
  readNumber,
  readObject,
  serializeRecord,
} from "../../core/index.ts";

/** A point in layout coordinates. */
export interface LayoutPoint {
  readonly x: number;
  readonly y: number;
}

/** Axis-aligned rectangle input accepted by insertion and window queries. */
export interface LayoutRectInput {
  readonly x: number;
  readonly y: number;
  readonly w: number;
  readonly h: number;
}

/** Finite bounding box of a corner-stitched plane. */
export interface LayoutBounds {
  readonly x0: number;
  readonly y0: number;
  readonly x1: number;
  readonly y1: number;
}

/** Construction options for {@link CornerStitchedPlane}. */
export interface CornerStitchedPlaneOptions {
  /**
   * Optional fixed bounding box. When omitted, the plane starts unbounded and takes a padded box
   * around the first inserted rectangle; later inserts outside the box rebuild it with a larger one.
   */
  bounds?: LayoutBounds;
  /**
   * Allow expanding the bounding box on out-of-bounds inserts. Defaults to `true` when `bounds` is
   * omitted and `false` when a fixed `bounds` is supplied.
   */
  autoExpand?: boolean;
}

/** Side of a tile used by {@link CornerStitchedPlane.neighbors}. */
export type LayoutSide = "left" | "right" | "top" | "bottom" | "above" | "below";

/** A solid rectangle in a layout layer. Returned by insertion and solid point location. */
export class LayoutRectangle {
  readonly solid = true as const;
  readonly id: number;
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;

  constructor(id: number, x: number, y: number, width: number, height: number) {
    this.id = id;
    this.x = x;
    this.y = y;
    this.width = width;
    this.height = height;
  }

  get w(): number {
    return this.width;
  }

  get h(): number {
    return this.height;
  }

  get x0(): number {
    return this.x;
  }

  get y0(): number {
    return this.y;
  }

  get x1(): number {
    return this.x + this.width;
  }

  get y1(): number {
    return this.y + this.height;
  }
}

/**
 * A space tile reported by point, neighbor, or window queries. It is a lightweight snapshot of the
 * plane's internal tile: coordinates are immutable, but the tile can disappear after a later edit.
 */
export interface LayoutSpaceTile {
  readonly solid: false;
  readonly id: number;
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
  readonly w: number;
  readonly h: number;
  readonly x0: number;
  readonly y0: number;
  readonly x1: number;
  readonly y1: number;
}

/** Public view of a tile: a solid rectangle handle or a space-tile snapshot. */
export type LayoutTile = LayoutRectangle | LayoutSpaceTile;

const INTERNAL_TILE = Symbol("layout.internalTile");

interface InternalSpaceView extends LayoutSpaceTile {
  [INTERNAL_TILE]: Tile;
}

/** Internal corner-stitched tile. Only space tiles are ever exposed publicly. */
class Tile {
  readonly id: number;
  readonly x0: number;
  readonly y0: number;
  readonly x1: number;
  readonly y1: number;
  rect: LayoutRectangle | null;
  rightTop: Tile | null = null;
  aboveRight: Tile | null = null;
  leftBottom: Tile | null = null;
  belowLeft: Tile | null = null;
  active = true;
  private view: InternalSpaceView | null = null;

  constructor(id: number, x0: number, y0: number, x1: number, y1: number, rect: LayoutRectangle | null) {
    this.id = id;
    this.x0 = x0;
    this.y0 = y0;
    this.x1 = x1;
    this.y1 = y1;
    this.rect = rect;
  }

  get solid(): boolean {
    return this.rect !== null;
  }

  asSpaceView(): InternalSpaceView {
    if (this.view === null) {
      const width = this.x1 - this.x0;
      const height = this.y1 - this.y0;
      const view: InternalSpaceView = {
        solid: false,
        id: this.id,
        x: this.x0,
        y: this.y0,
        width,
        height,
        w: width,
        h: height,
        x0: this.x0,
        y0: this.y0,
        x1: this.x1,
        y1: this.y1,
        [INTERNAL_TILE]: this,
      };
      this.view = view;
    }
    return this.view;
  }
}

function assertFiniteNumber(value: unknown, name: string): asserts value is number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
}

function readRectInput(rect: LayoutRectInput, name = "rectangle"): LayoutRectInput {
  if (rect === null || typeof rect !== "object" || Array.isArray(rect)) {
    throw new TypeError(`${name} must be an object with x, y, w, and h`);
  }
  assertFiniteNumber(rect.x, `${name}.x`);
  assertFiniteNumber(rect.y, `${name}.y`);
  assertFiniteNumber(rect.w, `${name}.w`);
  assertFiniteNumber(rect.h, `${name}.h`);
  if (rect.w <= 0 || rect.h <= 0) {
    throw new RangeError(`${name} width and height must be positive`);
  }
  return rect;
}

function readBounds(bounds: LayoutBounds, name = "bounds"): LayoutBounds {
  if (bounds === null || typeof bounds !== "object" || Array.isArray(bounds)) {
    throw new TypeError(`${name} must be an object with x0, y0, x1, and y1`);
  }
  assertFiniteNumber(bounds.x0, `${name}.x0`);
  assertFiniteNumber(bounds.y0, `${name}.y0`);
  assertFiniteNumber(bounds.x1, `${name}.x1`);
  assertFiniteNumber(bounds.y1, `${name}.y1`);
  if (!(bounds.x0 < bounds.x1) || !(bounds.y0 < bounds.y1)) {
    throw new RangeError(`${name} must have x0 < x1 and y0 < y1`);
  }
  return { x0: bounds.x0, y0: bounds.y0, x1: bounds.x1, y1: bounds.y1 };
}

function rectBounds(rect: LayoutRectInput): LayoutBounds {
  return {
    x0: rect.x,
    y0: rect.y,
    x1: rect.x + rect.w,
    y1: rect.y + rect.h,
  };
}

function boundsContain(outer: LayoutBounds, inner: LayoutBounds): boolean {
  return (
    inner.x0 >= outer.x0 &&
    inner.y0 >= outer.y0 &&
    inner.x1 <= outer.x1 &&
    inner.y1 <= outer.y1
  );
}

function intersectsClosed(tile: Tile, q: LayoutBounds): boolean {
  return (
    tile.x0 <= q.x1 &&
    tile.x1 >= q.x0 &&
    tile.y0 <= q.y1 &&
    tile.y1 >= q.y0
  );
}

function overlapsPositive(a: LayoutBounds, b: LayoutBounds): boolean {
  return a.x0 < b.x1 && a.x1 > b.x0 && a.y0 < b.y1 && a.y1 > b.y0;
}

/**
 * Corner-stitched rectangle plane (Part A4, VLSI layout).
 *
 * The plane completely tiles a finite bounding box with solid rectangle tiles and empty space
 * tiles kept as maximal horizontal strips. Each tile stores four corner stitches: the tile to the
 * right at its top edge (`rightTop`), above at its right edge (`aboveRight`), left at its bottom
 * edge (`leftBottom`), and below at its left edge (`belowLeft`). There is no spatial tree; point
 * finding and neighbor walks follow these stitches.
 *
 * Performance summary (`T` total tiles, `n` solid rectangles):
 *
 * | Operation | Time | Notes |
 * |-----------|------|-------|
 * | `locate` | O(tiles crossed), ~O(sqrt(n)) typical, O(T) worst | Starts at the last tile hint; consecutive queries nearby stay local |
 * | `neighbors` | O(neighbors on side) | Follows stitches along one side |
 * | `window` | O(tiles intersecting window + boundary) | Floods stitches from the tile at the window center |
 * | `insert` / `remove` | O(tiles bordering and covered by the rectangle) amortized | Local splits and merges only; periodic auto-expansion rebuilds in O(n log n)-ish time |
 * | `validate` | O(T) | Checks stitches, side coverage, canonical space strips, and area |
 * | Space | O(T) tiles, no spatial index | Four pointers and geometry per tile |
 *
 * The hint is deliberately retained after `locate` because layout editors query near their last
 * edit. A random-access workload across a huge layout is the adversarial O(T) case; use the static
 * Part 16 trapezoidal map for fixed cells and the Part 20 STR tree for repeated window queries.
 */
export class CornerStitchedPlane extends ContainerBase<LayoutRectangle> {
  private readonly fixedBounds: boolean;
  private readonly autoExpand: boolean;
  private boundsBox: LayoutBounds | null = null;
  private hint: Tile | null = null;
  private home: Tile | null = null;
  private tileCountValue = 0;
  private nextTileId = 1;
  private nextRectId = 1;
  private readonly records = new Map<number, LayoutRectangle>();
  private readonly solidTiles = new Map<number, Tile>();

  constructor(options: CornerStitchedPlaneOptions = {}) {
    super();
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("CornerStitchedPlane options must be an object");
    }
    if (options.bounds !== undefined) {
      this.boundsBox = readBounds(options.bounds);
      this.fixedBounds = true;
      this.autoExpand = options.autoExpand ?? false;
    } else {
      this.boundsBox = null;
      this.fixedBounds = false;
      this.autoExpand = options.autoExpand ?? true;
    }
    if (typeof this.autoExpand !== "boolean") {
      throw new TypeError("autoExpand must be a boolean");
    }
    if (this.boundsBox !== null) {
      this.resetTiles(this.boundsBox);
    }
  }

  /** Number of live tiles (solid plus space). Useful for diagnostics and validation costs. */
  get tileCount(): number {
    return this.tileCountValue;
  }

  /** Current plane bounding box, or `undefined` for a freshly constructed auto-bounds plane. */
  get bounds(): LayoutBounds | undefined {
    return this.boundsBox === null ? undefined : { ...this.boundsBox };
  }

  /** O(n) solid rectangles in insertion order. */
  override toArray(): LayoutRectangle[] {
    return [...this.records.values()];
  }

  /** O(n) snapshot, O(1) per step; mutation throws `ConcurrentModificationError` on next step. */
  override [Symbol.iterator](): IterableIterator<LayoutRectangle> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(1) rectangle lookup by handle identity. */
  has(rect: LayoutRectangle): boolean {
    return this.records.get(rect.id) === rect;
  }

  /** O(1) rectangle lookup by id. */
  get(id: number): LayoutRectangle | undefined {
    return this.records.get(id);
  }

  /**
   * O(tiles in plane): clears every rectangle and returns to one space tile. With auto bounds the
   * plane becomes unbounded again until the next insert establishes a box.
   */
  override clear(): void {
    this.records.clear();
    this.solidTiles.clear();
    this._size = 0;
    this.nextRectId = 1;
    if (this.fixedBounds && this.boundsBox !== null) {
      this.resetTileGraph(this.boundsBox);
    } else {
      this.boundsBox = null;
      this.hint = null;
      this.home = null;
      this.tileCountValue = 0;
    }
    this.touch();
  }

  /**
   * O(1) argument validation plus O(tiles bordering or intersecting the rectangle) local editing.
   * Inserts a solid axis-aligned rectangle; rectangles may touch but their interiors may not overlap.
   * Returns the stable solid handle used by `locate` and `neighbors`.
   *
   * If the rectangle exceeds a fixed bounding box this throws `RangeError`. With auto bounds the
   * plane rebuilds around a larger box first, which is the documented O(n log n)-ish exception to
   * local editing.
   */
  insert(input: LayoutRectInput): LayoutRectangle {
    const rect = readRectInput(input);
    const target = rectBounds(rect);
    this.prepareBounds(target);
    if (this.fixedBounds && this.boundsBox !== null && !boundsContain(this.boundsBox, target)) {
      throw new RangeError("rectangle lies outside the plane bounds");
    }
    this.assertNoOverlap(target);
    const handle = new LayoutRectangle(
      this.nextRectId++,
      rect.x,
      rect.y,
      rect.w,
      rect.h,
    );
    this.placeSolid(handle);
    this.records.set(handle.id, handle);
    this._size++;
    this.touch();
    return handle;
  }

  /**
   * O(tiles bordering the removed rectangle) amortized. Deletes a solid rectangle by handle and
   * re-merges space strips locally so the maximal-strip invariant holds. Returns whether it existed.
   */
  remove(rect: LayoutRectangle): boolean {
    if (!(rect instanceof LayoutRectangle)) {
      throw new TypeError("remove expects a LayoutRectangle returned by insert");
    }
    const existing = this.records.get(rect.id);
    if (existing !== rect) {
      return false;
    }
    const tile = this.solidTiles.get(rect.id);
    if (tile === undefined || !tile.active) {
      return false;
    }
    this.records.delete(rect.id);
    this.solidTiles.delete(rect.id);
    this._size--;
    tile.rect = null;
    this.normalizeSpaceAfterDelete(tile);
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
   * O(tiles crossed), about O(sqrt(n)) typical and O(T) worst. Finds the tile containing the
   * half-open point `[x, y)`. The last located tile is kept as a hint, so nearby queries cross
   * only the local tile boundary. Returns `undefined` outside the plane or on the far boundary.
   */
  locate(x: number, y: number): LayoutTile | undefined {
    assertFiniteNumber(x, "x");
    assertFiniteNumber(y, "y");
    if (this.boundsBox === null) {
      return undefined;
    }
    const bounds = this.boundsBox;
    if (x < bounds.x0 || x >= bounds.x1 || y < bounds.y0 || y >= bounds.y1) {
      return undefined;
    }
    if (this.home === null) {
      return undefined;
    }
    let tile = this.hint !== null && this.hint.active ? this.hint : this.home;
    let guard = 0;
    const limit = this.tileCountValue * 4 + 16;
    while (true) {
      if (++guard > limit) {
        throw new Error("corner-stitch walk did not converge");
      }
      // Vertical moves use a probe x inside the current tile; once y is inside the tile range,
      // horizontal moves preserve y and converge monotonically toward x.
      if (y < tile.y0) {
        const probeX = x < tile.x0 || x >= tile.x1 ? (tile.x0 + tile.x1) / 2 : x;
        const next = this.belowNeighborAt(tile, probeX);
        if (next === null) return undefined;
        tile = next;
        continue;
      }
      if (y >= tile.y1) {
        const probeX = x < tile.x0 || x >= tile.x1 ? (tile.x0 + tile.x1) / 2 : x;
        const next = this.aboveNeighborAt(tile, probeX);
        if (next === null) return undefined;
        tile = next;
        continue;
      }
      if (x < tile.x0) {
        const next = this.leftNeighborAt(tile, y);
        if (next === null) return undefined;
        tile = next;
        continue;
      }
      if (x >= tile.x1) {
        const next = this.rightNeighborAt(tile, y);
        if (next === null) return undefined;
        tile = next;
        continue;
      }
      this.hint = tile;
      return this.publicTile(tile);
    }
  }

  /** O(tiles crossed): converts a point to a solid rectangle handle when the tile is solid. */
  locateRectangle(x: number, y: number): LayoutRectangle | undefined {
    const tile = this.locate(x, y);
    return tile !== undefined && tile.solid ? tile : undefined;
  }

  /**
   * O(k) for `k` neighbors on that side. Enumerates every tile sharing a positive-length boundary
   * with the given tile side, in geometric order (right/left top-to-bottom/bottom-to-top, top/bottom
   * right-to-left/left-to-right). Solid neighbors are returned as handles; space neighbors as
   * snapshots. Accepts a solid handle or a space snapshot returned by this plane.
   */
  neighbors(tile: LayoutTile, side: LayoutSide): LayoutTile[] {
    const internal = this.resolveTile(tile);
    let list: Tile[];
    switch (side) {
      case "right":
        list = this.rightNeighbors(internal);
        break;
      case "left":
        list = this.leftNeighbors(internal);
        break;
      case "top":
      case "above":
        list = this.aboveNeighbors(internal);
        break;
      case "bottom":
      case "below":
        list = this.belowNeighbors(internal);
        break;
      default:
        throw new TypeError("side must be left, right, top, bottom, above, or below");
    }
    return list.map((item) => this.publicTile(item));
  }

  /**
   * O(k) for `k` tiles intersecting the window plus its boundary. Floods stitches from the tile at
   * the window center; closed window intersection is used, matching the Part 20 STR tree. A static
   * layer can also use {@link StaticLayoutIndex.window} for O(log n + k) typical queries.
   */
  window(input: LayoutRectInput): LayoutTile[] {
    const rect = readRectInput(input, "window");
    const query = rectBounds(rect);
    if (this.boundsBox === null || this.home === null) {
      return [];
    }
    const clipped = intersectBounds(query, this.boundsBox);
    if (clipped === null) {
      return [];
    }
    const cx = (clipped.x0 + clipped.x1) / 2;
    const cy = (clipped.y0 + clipped.y1) / 2;
    const start = this.locate(cx, cy);
    if (start === undefined) {
      return [];
    }
    const startTile = this.resolveTile(start);
    const seen = new Set<Tile>();
    const stack: Tile[] = [startTile];
    const found: Tile[] = [];
    seen.add(startTile);
    while (stack.length > 0) {
      const current = stack.pop() as Tile;
      if (!current.active || !intersectsClosed(current, query)) {
        continue;
      }
      found.push(current);
      for (const neighbor of this.allSideNeighbors(current)) {
        if (!seen.has(neighbor) && intersectsClosed(neighbor, query)) {
          seen.add(neighbor);
          stack.push(neighbor);
        }
      }
    }
    return found.map((item) => this.publicTile(item));
  }

  /** O(k) window query that returns only solid rectangles, in insertion order. */
  shapesInWindow(input: LayoutRectInput): LayoutRectangle[] {
    const rect = readRectInput(input, "window");
    const query = rectBounds(rect);
    if (this.boundsBox === null || this.home === null) {
      return [];
    }
    const found = this.window(rect);
    const solidSet = new Set<LayoutRectangle>();
    for (const item of found) {
      if (item.solid) {
        solidSet.add(item);
      }
    }
    return [...this.records.values()].filter((item) => solidSet.has(item) && intersectsClosedBounds(item, query));
  }

  /** O(T): returns every live tile in breadth-first order from the home tile. */
  tiles(): LayoutTile[] {
    if (this.home === null) {
      return [];
    }
    const seen = new Set<Tile>();
    const queue: Tile[] = [this.home];
    const result: LayoutTile[] = [];
    seen.add(this.home);
    while (queue.length > 0) {
      const current = queue.shift() as Tile;
      result.push(this.publicTile(current));
      for (const neighbor of this.allSideNeighbors(current)) {
        if (!seen.has(neighbor)) {
          seen.add(neighbor);
          queue.push(neighbor);
        }
      }
    }
    return result;
  }

  /**
   * O(T) validation of the corner-stitch invariant: every pointer is geometrically right, every
   * side's neighbors tile it without gaps, solid handles agree with the tile set, space tiles are
   * maximal horizontal strips (no horizontal space neighbors and no identical-width stacked space
   * tiles), and tile areas sum to the plane area.
   */
  override validate(): true | string {
    if (this.home === null) {
      if (this.tileCountValue === 0 && this.records.size === 0 && this.boundsBox === null) {
        return true;
      }
      return "plane has tiles but no home tile";
    }
    if (this.boundsBox === null) {
      return "plane has a home tile but no bounds";
    }
    if (!this.home.active) {
      return "home tile is inactive";
    }
    if (this.records.size !== this.solidTiles.size) {
      return "solid handle and tile maps differ in size";
    }
    const seen = new Set<Tile>();
    const queue: Tile[] = [this.home];
    seen.add(this.home);
    let liveCount = 0;
    let area = 0;
    while (queue.length > 0) {
      const tile = queue.shift() as Tile;
      liveCount++;
      if (!tile.active) {
        return `tile ${tile.id} is inert but referenced`;
      }
      const width = tile.x1 - tile.x0;
      const height = tile.y1 - tile.y0;
      if (!(width > 0) || !(height > 0)) {
        return `tile ${tile.id} has non-positive size`;
      }
      if (
        tile.x0 < this.boundsBox.x0 ||
        tile.y0 < this.boundsBox.y0 ||
        tile.x1 > this.boundsBox.x1 ||
        tile.y1 > this.boundsBox.y1
      ) {
        return `tile ${tile.id} lies outside the plane bounds`;
      }
      area += width * height;
      if (tile.rect !== null) {
        const handle = tile.rect;
        if (this.records.get(handle.id) !== handle) {
          return `solid tile ${tile.id} holds an unregistered handle ${handle.id}`;
        }
        if (this.solidTiles.get(handle.id) !== tile) {
          return `solid tile ${tile.id} disagrees with handle ${handle.id}`;
        }
        if (
          tile.x0 !== handle.x ||
          tile.y0 !== handle.y ||
          width !== handle.width ||
          height !== handle.height
        ) {
          return `solid tile ${tile.id} geometry disagrees with handle ${handle.id}`;
        }
      } else {
        const view = tile.asSpaceView()[INTERNAL_TILE];
        if (view !== tile) {
          return `space tile ${tile.id} has a stale view`;
        }
      }
      const stitchError = this.validateStitches(tile);
      if (stitchError !== null) {
        return stitchError;
      }
      const sides: Array<[string, Tile[]]> = [
        ["right", this.rightNeighbors(tile)],
        ["left", this.leftNeighbors(tile)],
        ["above", this.aboveNeighbors(tile)],
        ["below", this.belowNeighbors(tile)],
      ];
      for (const [side, list] of sides) {
        const error = this.validateSideCoverage(tile, side, list);
        if (error !== null) {
          return error;
        }
      }
      if (tile.rect === null) {
        for (const neighbor of sides[0]![1]) {
          if (neighbor.rect === null) {
            return `space tiles ${tile.id} and ${neighbor.id} are horizontally adjacent`;
          }
        }
        for (const neighbor of sides[2]![1]) {
          if (
            neighbor.rect === null &&
            neighbor.x0 === tile.x0 &&
            neighbor.x1 === tile.x1
          ) {
            return `space tiles ${tile.id} and ${neighbor.id} can be merged vertically`;
          }
        }
      }
      for (const [, list] of sides) {
        for (const neighbor of list) {
          if (!neighbor.active) {
            return `tile ${tile.id} points at inactive tile ${neighbor.id}`;
          }
          if (!seen.has(neighbor)) {
            seen.add(neighbor);
            queue.push(neighbor);
          }
        }
      }
    }
    if (liveCount !== this.tileCountValue) {
      return `tile count is ${this.tileCountValue} but reached ${liveCount} tiles`;
    }
    const bounds = this.boundsBox;
    const expectedArea = (bounds.x1 - bounds.x0) * (bounds.y1 - bounds.y0);
    const tolerance = 1e-9 * Math.max(1, expectedArea);
    if (Math.abs(area - expectedArea) > tolerance) {
      return `tile areas sum to ${area}, expected ${expectedArea}`;
    }
    for (const [id, handle] of this.records) {
      const tile = this.solidTiles.get(id);
      if (tile === undefined || tile.rect !== handle) {
        return `handle ${id} has no matching solid tile`;
      }
    }
    if (this.hint !== null && !this.hint.active) {
      return "point-location hint is inactive";
    }
    return true;
  }

  /** O(n) serialization of the bounds and solid rectangles in insertion order. */
  override serialize(): string {
    return serializeRecord("CornerStitchedPlane", {
      bounds: this.boundsBox === null ? null : { ...this.boundsBox },
      autoExpand: this.autoExpand,
      rectangles: [...this.records.values()].map((rect) => ({
        x: rect.x,
        y: rect.y,
        w: rect.width,
        h: rect.height,
      })),
    });
  }

  /**
   * O(n * local edit) rebuilds a plane from a serialized payload. Malformed input throws `TypeError`
   * and never leaves a partially constructed plane as the result.
   */
  static deserialize(json: unknown): CornerStitchedPlane {
    const record = parseSerialized(json, "CornerStitchedPlane");
    let bounds: LayoutBounds | undefined;
    if (record.bounds !== null && record.bounds !== undefined) {
      bounds = readBounds(readObject(record.bounds, "bounds") as unknown as LayoutBounds);
    }
    if (typeof record.autoExpand !== "boolean") {
      throw new TypeError("autoExpand must be a boolean");
    }
    const rawRectangles = readArray(record, "rectangles");
    const plane = new CornerStitchedPlane({
      bounds,
      autoExpand: record.autoExpand,
    });
    for (let index = 0; index < rawRectangles.length; index++) {
      const item = readObject(rawRectangles[index], `rectangles[${index}]`);
      const rect: LayoutRectInput = {
        x: readNumber(item, "x"),
        y: readNumber(item, "y"),
        w: readNumber(item, "w"),
        h: readNumber(item, "h"),
      };
      plane.insert(rect);
    }
    return plane;
  }

  // ---------------------------------------------------------------------------------------------
  // Internal tile management
  // ---------------------------------------------------------------------------------------------

  private resetTileGraph(bounds: LayoutBounds): void {
    this.boundsBox = bounds;
    this.nextTileId = 2;
    this.tileCountValue = 1;
    const root = new Tile(1, bounds.x0, bounds.y0, bounds.x1, bounds.y1, null);
    this.home = root;
    this.hint = root;
  }

  private resetTiles(bounds: LayoutBounds): void {
    this.records.clear();
    this.solidTiles.clear();
    this._size = 0;
    this.nextRectId = 1;
    this.resetTileGraph(bounds);
  }

  private newTile(x0: number, y0: number, x1: number, y1: number, rect: LayoutRectangle | null): Tile {
    this.tileCountValue++;
    return new Tile(this.nextTileId++, x0, y0, x1, y1, rect);
  }

  private retireTile(tile: Tile): void {
    if (!tile.active) {
      return;
    }
    tile.active = false;
    this.tileCountValue--;
    if (this.hint === tile) {
      this.hint = null;
    }
    if (this.home === tile) {
      this.home = null;
    }
  }

  private publicTile(tile: Tile): LayoutTile {
    return tile.rect !== null ? tile.rect : tile.asSpaceView();
  }

  private resolveTile(shape: LayoutTile): Tile {
    if (shape instanceof LayoutRectangle) {
      const tile = this.solidTiles.get(shape.id);
      if (tile === undefined || tile.rect !== shape || !tile.active) {
        throw new RangeError("rectangle does not belong to this plane");
      }
      return tile;
    }
    if (shape !== null && typeof shape === "object") {
      const internal = (shape as Partial<InternalSpaceView>)[INTERNAL_TILE];
      if (internal instanceof Tile && internal.active && internal.rect === null) {
        return internal;
      }
    }
    throw new RangeError("tile does not belong to this plane");
  }

  private prepareBounds(target: LayoutBounds): void {
    if (this.boundsBox === null) {
      const span = Math.max(target.x1 - target.x0, target.y1 - target.y0, 1);
      const padding = span;
      const bounds: LayoutBounds = {
        x0: target.x0 - padding,
        y0: target.y0 - padding,
        x1: target.x1 + padding,
        y1: target.y1 + padding,
      };
      this.resetTileGraph(bounds);
      return;
    }
    if (boundsContain(this.boundsBox, target)) {
      return;
    }
    if (!this.autoExpand) {
      throw new RangeError("rectangle lies outside the plane bounds");
    }
    // Auto-expansion is the rare non-local path: preserve solid handles and replay them.
    const span = Math.max(target.x1 - target.x0, target.y1 - target.y0, 1);
    const padding = span;
    const old = this.boundsBox;
    const next: LayoutBounds = {
      x0: Math.min(old.x0, target.x0) - padding,
      y0: Math.min(old.y0, target.y0) - padding,
      x1: Math.max(old.x1, target.x1) + padding,
      y1: Math.max(old.y1, target.y1) + padding,
    };
    const existing = [...this.records.values()];
    this.records.clear();
    this.solidTiles.clear();
    this._size = 0;
    this.resetTileGraph(next);
    for (const rect of existing) {
      this.placeSolid(rect);
      this.records.set(rect.id, rect);
      this._size++;
    }
  }

  private assertNoOverlap(target: LayoutBounds): void {
    const tiles = this.collectTilesInBounds(target);
    for (const tile of tiles) {
      if (tile.rect === null) {
        continue;
      }
      const tileBounds: LayoutBounds = {
        x0: tile.x0,
        y0: tile.y0,
        x1: tile.x1,
        y1: tile.y1,
      };
      if (overlapsPositive(tileBounds, target)) {
        throw new RangeError("rectangle overlaps an existing solid rectangle");
      }
    }
  }

  private placeSolid(handle: LayoutRectangle): Tile {
    let x0 = handle.x;
    let y0 = handle.y;
    const x1 = handle.x + handle.width;
    const y1 = handle.y + handle.height;
    const target: LayoutBounds = { x0, y0, x1, y1 };
    // Horizontal cuts at y0 and y1 first, so the rectangle's vertical band is closed.
    let stack = this.collectTilesInBounds(target);
    while (stack.length > 0) {
      const tile = stack.pop() as Tile;
      if (!tile.active || tile.rect !== null) {
        continue;
      }
      if (!(tile.x0 < x1 && tile.x1 > x0)) {
        continue;
      }
      if (tile.y0 < y0 && y0 < tile.y1) {
        const pair = this.splitHorizontal(tile, y0);
        stack.push(pair.bottom, pair.top);
        continue;
      }
      if (tile.y0 < y1 && y1 < tile.y1) {
        const pair = this.splitHorizontal(tile, y1);
        stack.push(pair.bottom, pair.top);
        continue;
      }
    }
    // Vertical cuts at x0 and x1 within the rectangle's y band.
    stack = this.collectTilesInBounds(target);
    while (stack.length > 0) {
      const tile = stack.pop() as Tile;
      if (!tile.active || tile.rect !== null) {
        continue;
      }
      if (!(tile.y0 < y1 && tile.y1 > y0)) {
        continue;
      }
      if (tile.x0 < x0 && x0 < tile.x1) {
        const pair = this.splitVertical(tile, x0);
        stack.push(pair.left, pair.right);
        continue;
      }
      if (tile.x0 < x1 && x1 < tile.x1) {
        const pair = this.splitVertical(tile, x1);
        stack.push(pair.left, pair.right);
        continue;
      }
    }
    // Merge any stacked space fragments that now have identical x extent inside the rectangle.
    stack = this.collectTilesInBounds(target);
    const touching = stack.filter(
      (tile) =>
        tile.active &&
        tile.rect === null &&
        tile.x0 < x1 &&
        tile.x1 > x0 &&
        tile.y0 < y1 &&
        tile.y1 > y0,
    );
    // All fragments inside the target should now have x range [x0, x1]. Merge vertically in y order.
    touching.sort((a, b) => a.y0 - b.y0);
    for (let index = 0; index < touching.length; index++) {
      const tile = touching[index] as Tile;
      if (!tile.active || tile.rect !== null) {
        continue;
      }
      const next = touching[index + 1] as Tile | undefined;
      if (
        next !== undefined &&
        next.active &&
        next.rect === null &&
        next.y0 === tile.y1 &&
        next.x0 === tile.x0 &&
        next.x1 === tile.x1
      ) {
        const merged = this.mergeVertical(tile, next);
        touching[index + 1] = merged;
      }
    }
    // Locate the single space tile that now equals the target rectangle.
    const inside = this.collectTilesInBounds(target).filter(
      (tile) =>
        tile.active &&
        tile.rect === null &&
        tile.x0 === x0 &&
        tile.y0 === y0 &&
        tile.x1 === x1 &&
        tile.y1 === y1,
    );
    if (inside.length !== 1) {
      throw new Error(`corner-stitching insertion failed to isolate rectangle (${inside.length} tiles)`);
    }
    const solid = inside[0] as Tile;
    const affected = this.collectTilesInBounds(target).filter(
      (tile) => tile.active && tile.rect === null,
    );
    solid.rect = handle;
    this.solidTiles.set(handle.id, solid);
    this.normalizeSpace(affected);
    this.hint = solid;
    this.home = solid;
    return solid;
  }

  private normalizeSpaceAfterDelete(start: Tile): void {
    this.normalizeSpace([start]);
    if (this.hint === null || !this.hint.active) {
      this.hint = start.active ? start : this.home;
    }
  }

  /**
   * Restores the canonical space-strip invariant locally. Horizontal space adjacency is fixed by
   * splitting the two tiles at each other's y boundaries and merging the aligned pair; identical-x
   * vertical neighbors are then merged. Only tiles touching the edit are queued, so the cost is
   * proportional to the local strip neighborhood rather than the layout size.
   */
  private normalizeSpace(seed: Iterable<Tile>): void {
    const queue: Tile[] = [];
    for (const tile of seed) {
      if (tile.active && tile.rect === null) {
        queue.push(tile);
      }
    }
    let guard = 0;
    const limit = 10000 + this.tileCountValue * 16;
    while (queue.length > 0) {
      if (++guard > limit) {
        throw new Error("space normalization did not converge");
      }
      const tile = queue.pop() as Tile;
      if (!tile.active || tile.rect !== null) {
        continue;
      }
      const horizontal = [
        ...this.leftNeighbors(tile),
        ...this.rightNeighbors(tile),
      ].find((neighbor) => neighbor.rect === null);
      if (horizontal !== undefined) {
        const pieces = this.alignAndMergeHorizontal(tile, horizontal);
        for (const piece of pieces) {
          if (piece.active && piece.rect === null) {
            queue.push(piece);
            for (const neighbor of this.allSideNeighbors(piece)) {
              if (neighbor.active && neighbor.rect === null) {
                queue.push(neighbor);
              }
            }
          }
        }
        continue;
      }
      const vertical =
        this.aboveNeighbors(tile).find(
          (neighbor) =>
            neighbor.rect === null &&
            neighbor.x0 === tile.x0 &&
            neighbor.x1 === tile.x1,
        ) ??
        this.belowNeighbors(tile).find(
          (neighbor) =>
            neighbor.rect === null &&
            neighbor.x0 === tile.x0 &&
            neighbor.x1 === tile.x1,
        );
      if (vertical !== undefined) {
        const merged =
          vertical.y1 === tile.y0
            ? this.mergeVertical(vertical, tile)
            : this.mergeVertical(tile, vertical);
        queue.push(merged);
        for (const neighbor of this.allSideNeighbors(merged)) {
          if (neighbor.active && neighbor.rect === null) {
            queue.push(neighbor);
          }
        }
      }
    }
  }

  private alignAndMergeHorizontal(a: Tile, b: Tile): Tile[] {
    const left = a.x0 === b.x1 ? b : a;
    const right = a.x0 === b.x1 ? a : b;
    const overlapY0 = Math.max(left.y0, right.y0);
    const overlapY1 = Math.min(left.y1, right.y1);
    const leftPieces = this.splitTilesAtY(left, [right.y0, right.y1]);
    const rightPieces = this.splitTilesAtY(right, [left.y0, left.y1]);
    let leftMatch: Tile | null = null;
    let rightMatch: Tile | null = null;
    for (const piece of leftPieces) {
      if (piece.active && piece.y0 === overlapY0 && piece.y1 === overlapY1) {
        leftMatch = piece;
      }
    }
    for (const piece of rightPieces) {
      if (piece.active && piece.y0 === overlapY0 && piece.y1 === overlapY1) {
        rightMatch = piece;
      }
    }
    if (leftMatch === null || rightMatch === null) {
      throw new Error("horizontal alignment failed");
    }
    const merged = this.mergeHorizontal(leftMatch, rightMatch);
    const result: Tile[] = [merged];
    for (const piece of leftPieces) {
      if (piece.active) result.push(piece);
    }
    for (const piece of rightPieces) {
      if (piece.active) result.push(piece);
    }
    return result;
  }

  private splitTilesAtY(tile: Tile, cuts: number[]): Tile[] {
    const unique = [...new Set(cuts)].filter(
      (cut) => tile.y0 < cut && cut < tile.y1,
    );
    unique.sort((a, b) => a - b);
    let pieces: Tile[] = [tile];
    for (const cut of unique) {
      const next: Tile[] = [];
      for (const piece of pieces) {
        if (piece.active && piece.y0 < cut && cut < piece.y1) {
          const pair = this.splitHorizontal(piece, cut);
          next.push(pair.bottom, pair.top);
        } else {
          next.push(piece);
        }
      }
      pieces = next;
    }
    return pieces;
  }

  private splitHorizontal(tile: Tile, y: number): { bottom: Tile; top: Tile } {
    if (tile.rect !== null || !tile.active) {
      throw new Error("cannot split a non-space tile");
    }
    if (!(tile.y0 < y && y < tile.y1)) {
      throw new Error("horizontal split is outside tile");
    }
    const right = this.rightNeighbors(tile);
    const left = this.leftNeighbors(tile);
    const above = this.aboveNeighbors(tile);
    const below = this.belowNeighbors(tile);
    const bottom = this.newTile(tile.x0, tile.y0, tile.x1, y, null);
    const top = this.newTile(tile.x0, y, tile.x1, tile.y1, null);

    top.rightTop = tile.rightTop;
    top.aboveRight = tile.aboveRight;
    bottom.leftBottom = tile.leftBottom;
    bottom.belowLeft = tile.belowLeft;
    top.belowLeft = bottom;
    bottom.aboveRight = top;

    const leftAtCut = left.find((neighbor) => neighbor.y0 <= y && y < neighbor.y1) ?? null;
    const rightBelowCut = right.find((neighbor) => neighbor.y0 < y && y <= neighbor.y1) ?? null;
    if (tile.x0 === this.boundsBox!.x0) {
      top.leftBottom = null;
    } else {
      if (leftAtCut === null) throw new Error("missing left neighbor at cut");
      top.leftBottom = leftAtCut;
    }
    if (tile.x1 === this.boundsBox!.x1) {
      bottom.rightTop = null;
    } else {
      if (rightBelowCut === null) throw new Error("missing right neighbor below cut");
      bottom.rightTop = rightBelowCut;
    }

    for (const neighbor of right) {
      if (neighbor.leftBottom === tile) {
        neighbor.leftBottom = neighbor.y0 < y ? bottom : top;
      }
    }
    for (const neighbor of left) {
      if (neighbor.rightTop === tile) {
        neighbor.rightTop = neighbor.y1 > y ? top : bottom;
      }
    }
    for (const neighbor of above) {
      if (neighbor.belowLeft === tile) {
        neighbor.belowLeft = top;
      }
    }
    for (const neighbor of below) {
      if (neighbor.aboveRight === tile) {
        neighbor.aboveRight = bottom;
      }
    }
    this.retireTile(tile);
    if (this.hint === null) this.hint = top;
    if (this.home === null) this.home = top;
    return { bottom, top };
  }

  private splitVertical(tile: Tile, x: number): { left: Tile; right: Tile } {
    if (tile.rect !== null || !tile.active) {
      throw new Error("cannot split a non-space tile");
    }
    if (!(tile.x0 < x && x < tile.x1)) {
      throw new Error("vertical split is outside tile");
    }
    const leftNeighbors = this.leftNeighbors(tile);
    const rightNeighbors = this.rightNeighbors(tile);
    const above = this.aboveNeighbors(tile);
    const below = this.belowNeighbors(tile);
    const left = this.newTile(tile.x0, tile.y0, x, tile.y1, null);
    const right = this.newTile(x, tile.y0, tile.x1, tile.y1, null);

    left.rightTop = right;
    right.leftBottom = left;
    left.leftBottom = tile.leftBottom;
    left.belowLeft = tile.belowLeft;
    right.rightTop = tile.rightTop;
    right.aboveRight = tile.aboveRight;

    const aboveAtCut = above.find((neighbor) => neighbor.x0 < x && x <= neighbor.x1) ?? null;
    const belowAtCut = below.find((neighbor) => neighbor.x0 <= x && x < neighbor.x1) ?? null;
    if (tile.y1 === this.boundsBox!.y1) {
      left.aboveRight = null;
    } else {
      if (aboveAtCut === null) throw new Error("missing above neighbor at cut");
      left.aboveRight = aboveAtCut;
    }
    if (tile.y0 === this.boundsBox!.y0) {
      right.belowLeft = null;
    } else {
      if (belowAtCut === null) throw new Error("missing below neighbor at cut");
      right.belowLeft = belowAtCut;
    }

    for (const neighbor of above) {
      if (neighbor.belowLeft === tile) {
        neighbor.belowLeft = neighbor.x0 < x ? left : right;
      }
    }
    for (const neighbor of below) {
      if (neighbor.aboveRight === tile) {
        neighbor.aboveRight = neighbor.x1 <= x ? left : right;
      }
    }
    for (const neighbor of leftNeighbors) {
      if (neighbor.rightTop === tile) {
        neighbor.rightTop = left;
      }
    }
    for (const neighbor of rightNeighbors) {
      if (neighbor.leftBottom === tile) {
        neighbor.leftBottom = right;
      }
    }
    this.retireTile(tile);
    if (this.hint === null) this.hint = left;
    if (this.home === null) this.home = left;
    return { left, right };
  }

  private mergeHorizontal(left: Tile, right: Tile): Tile {
    if (
      left.rect !== null ||
      right.rect !== null ||
      !left.active ||
      !right.active ||
      left.x1 !== right.x0 ||
      left.y0 !== right.y0 ||
      left.y1 !== right.y1
    ) {
      throw new Error("invalid horizontal merge");
    }
    const leftOutside = this.leftNeighbors(left);
    const rightOutside = this.rightNeighbors(right);
    const aboveLeft = this.aboveNeighbors(left);
    const aboveRight = this.aboveNeighbors(right);
    const belowLeft = this.belowNeighbors(left);
    const belowRight = this.belowNeighbors(right);
    const merged = this.newTile(left.x0, left.y0, right.x1, left.y1, null);
    merged.rightTop = right.rightTop;
    merged.aboveRight = right.aboveRight;
    merged.leftBottom = left.leftBottom;
    merged.belowLeft = left.belowLeft;

    for (const neighbor of leftOutside) {
      if (neighbor.rightTop === left) neighbor.rightTop = merged;
    }
    for (const neighbor of rightOutside) {
      if (neighbor.leftBottom === right) neighbor.leftBottom = merged;
    }
    for (const neighbor of [...aboveLeft, ...aboveRight]) {
      if (neighbor.belowLeft === left || neighbor.belowLeft === right) {
        neighbor.belowLeft = merged;
      }
    }
    for (const neighbor of [...belowLeft, ...belowRight]) {
      if (neighbor.aboveRight === left || neighbor.aboveRight === right) {
        neighbor.aboveRight = merged;
      }
    }
    this.retireTile(left);
    this.retireTile(right);
    if (this.hint === null) this.hint = merged;
    if (this.home === null) this.home = merged;
    return merged;
  }

  private mergeVertical(bottom: Tile, top: Tile): Tile {
    if (
      bottom.rect !== null ||
      top.rect !== null ||
      !bottom.active ||
      !top.active ||
      bottom.y1 !== top.y0 ||
      bottom.x0 !== top.x0 ||
      bottom.x1 !== top.x1
    ) {
      throw new Error("invalid vertical merge");
    }
    const leftBottom = this.leftNeighbors(bottom);
    const leftTop = this.leftNeighbors(top);
    const rightBottom = this.rightNeighbors(bottom);
    const rightTop = this.rightNeighbors(top);
    const belowBottom = this.belowNeighbors(bottom);
    const aboveTop = this.aboveNeighbors(top);
    const merged = this.newTile(
      bottom.x0,
      bottom.y0,
      bottom.x1,
      top.y1,
      null,
    );
    merged.rightTop = top.rightTop;
    merged.leftBottom = bottom.leftBottom;
    merged.aboveRight = top.aboveRight;
    merged.belowLeft = bottom.belowLeft;

    for (const neighbor of [...leftBottom, ...leftTop]) {
      if (neighbor.rightTop === bottom || neighbor.rightTop === top) {
        neighbor.rightTop = merged;
      }
    }
    for (const neighbor of [...rightBottom, ...rightTop]) {
      if (neighbor.leftBottom === bottom || neighbor.leftBottom === top) {
        neighbor.leftBottom = merged;
      }
    }
    for (const neighbor of belowBottom) {
      if (neighbor.aboveRight === bottom) neighbor.aboveRight = merged;
    }
    for (const neighbor of aboveTop) {
      if (neighbor.belowLeft === top) neighbor.belowLeft = merged;
    }
    this.retireTile(bottom);
    this.retireTile(top);
    if (this.hint === null) this.hint = merged;
    if (this.home === null) this.home = merged;
    return merged;
  }

  // ---------------------------------------------------------------------------------------------
  // Stitch walks
  // ---------------------------------------------------------------------------------------------

  private rightNeighbors(tile: Tile): Tile[] {
    const result: Tile[] = [];
    let current = tile.rightTop;
    const limit = this.tileCountValue + 2;
    for (let guard = 0; current !== null && guard <= limit; guard++) {
      if (
        current.x0 !== tile.x1 ||
        !(current.y0 < tile.y1 && current.y1 > tile.y0)
      ) {
        break;
      }
      result.push(current);
      if (current.y0 <= tile.y0) break;
      const next = current.belowLeft;
      if (next === null || next === current) break;
      current = next;
    }
    return result;
  }

  private leftNeighbors(tile: Tile): Tile[] {
    const result: Tile[] = [];
    let current = tile.leftBottom;
    const limit = this.tileCountValue + 2;
    for (let guard = 0; current !== null && guard <= limit; guard++) {
      if (
        current.x1 !== tile.x0 ||
        !(current.y0 < tile.y1 && current.y1 > tile.y0)
      ) {
        break;
      }
      result.push(current);
      if (current.y1 >= tile.y1) break;
      const next = current.aboveRight;
      if (next === null || next === current) break;
      current = next;
    }
    return result;
  }

  private aboveNeighbors(tile: Tile): Tile[] {
    const result: Tile[] = [];
    let current = tile.aboveRight;
    const limit = this.tileCountValue + 2;
    for (let guard = 0; current !== null && guard <= limit; guard++) {
      if (
        current.y0 !== tile.y1 ||
        !(current.x0 < tile.x1 && current.x1 > tile.x0)
      ) {
        break;
      }
      result.push(current);
      if (current.x0 <= tile.x0) break;
      const next = current.leftBottom;
      if (next === null || next === current) break;
      current = next;
    }
    return result;
  }

  private belowNeighbors(tile: Tile): Tile[] {
    const result: Tile[] = [];
    let current = tile.belowLeft;
    const limit = this.tileCountValue + 2;
    for (let guard = 0; current !== null && guard <= limit; guard++) {
      if (
        current.y1 !== tile.y0 ||
        !(current.x0 < tile.x1 && current.x1 > tile.x0)
      ) {
        break;
      }
      result.push(current);
      if (current.x1 >= tile.x1) break;
      const next = current.rightTop;
      if (next === null || next === current) break;
      current = next;
    }
    return result;
  }

  private allSideNeighbors(tile: Tile): Tile[] {
    return [
      ...this.rightNeighbors(tile),
      ...this.aboveNeighbors(tile),
      ...this.leftNeighbors(tile),
      ...this.belowNeighbors(tile),
    ];
  }

  private rightNeighborAt(tile: Tile, y: number): Tile | null {
    let current = tile.rightTop;
    const limit = this.tileCountValue + 2;
    for (let guard = 0; current !== null && guard <= limit; guard++) {
      if (current.x0 !== tile.x1) return null;
      if (current.y0 <= y && y < current.y1) return current;
      if (current.y0 <= tile.y0) return null;
      const next = current.belowLeft;
      if (next === null || next === current) return null;
      current = next;
    }
    return null;
  }

  private leftNeighborAt(tile: Tile, y: number): Tile | null {
    let current = tile.leftBottom;
    const limit = this.tileCountValue + 2;
    for (let guard = 0; current !== null && guard <= limit; guard++) {
      if (current.x1 !== tile.x0) return null;
      if (current.y0 <= y && y < current.y1) return current;
      if (current.y1 >= tile.y1) return null;
      const next = current.aboveRight;
      if (next === null || next === current) return null;
      current = next;
    }
    return null;
  }

  private aboveNeighborAt(tile: Tile, x: number): Tile | null {
    let current = tile.aboveRight;
    const limit = this.tileCountValue + 2;
    for (let guard = 0; current !== null && guard <= limit; guard++) {
      if (current.y0 !== tile.y1) return null;
      if (current.x0 <= x && x < current.x1) return current;
      if (current.x0 <= tile.x0) return null;
      const next = current.leftBottom;
      if (next === null || next === current) return null;
      current = next;
    }
    return null;
  }

  private belowNeighborAt(tile: Tile, x: number): Tile | null {
    let current = tile.belowLeft;
    const limit = this.tileCountValue + 2;
    for (let guard = 0; current !== null && guard <= limit; guard++) {
      if (current.y1 !== tile.y0) return null;
      if (current.x0 <= x && x < current.x1) return current;
      if (current.x1 >= tile.x1) return null;
      const next = current.rightTop;
      if (next === null || next === current) return null;
      current = next;
    }
    return null;
  }

  private collectTilesInBounds(query: LayoutBounds): Tile[] {
    if (this.boundsBox === null || this.home === null) {
      return [];
    }
    const clipped = intersectBounds(query, this.boundsBox);
    if (clipped === null) {
      return [];
    }
    const cx = (clipped.x0 + clipped.x1) / 2;
    const cy = (clipped.y0 + clipped.y1) / 2;
    const start = this.locate(cx, cy);
    if (start === undefined) {
      return [];
    }
    const startTile = this.resolveTile(start);
    const seen = new Set<Tile>();
    const stack: Tile[] = [startTile];
    const result: Tile[] = [];
    seen.add(startTile);
    while (stack.length > 0) {
      const current = stack.pop() as Tile;
      if (!current.active || !intersectsClosed(current, query)) {
        continue;
      }
      result.push(current);
      for (const neighbor of this.allSideNeighbors(current)) {
        if (!seen.has(neighbor) && intersectsClosed(neighbor, query)) {
          seen.add(neighbor);
          stack.push(neighbor);
        }
      }
    }
    return result;
  }

  // ---------------------------------------------------------------------------------------------
  // Validation helpers
  // ---------------------------------------------------------------------------------------------

  private validateStitches(tile: Tile): string | null {
    const bounds = this.boundsBox!;
    const check = (
      pointer: Tile | null,
      name: string,
      atBoundary: boolean,
      predicate: (other: Tile) => boolean,
    ): string | null => {
      if (atBoundary) {
        return pointer === null ? null : `tile ${tile.id} ${name} should be null at boundary`;
      }
      if (pointer === null) {
        return `tile ${tile.id} ${name} is null inside the plane`;
      }
      if (!pointer.active) {
        return `tile ${tile.id} ${name} points at an inactive tile`;
      }
      if (!predicate(pointer)) {
        return `tile ${tile.id} ${name} points at tile ${pointer.id} with wrong geometry`;
      }
      return null;
    };
    const glitches = [
      check(
        tile.rightTop,
        "rightTop",
        tile.x1 === bounds.x1,
        (other) =>
          other.x0 === tile.x1 &&
          other.y0 < tile.y1 &&
          other.y1 >= tile.y1,
      ),
      check(
        tile.aboveRight,
        "aboveRight",
        tile.y1 === bounds.y1,
        (other) =>
          other.y0 === tile.y1 &&
          other.x0 < tile.x1 &&
          other.x1 >= tile.x1,
      ),
      check(
        tile.leftBottom,
        "leftBottom",
        tile.x0 === bounds.x0,
        (other) =>
          other.x1 === tile.x0 &&
          other.y0 <= tile.y0 &&
          other.y1 > tile.y0,
      ),
      check(
        tile.belowLeft,
        "belowLeft",
        tile.y0 === bounds.y0,
        (other) =>
          other.y1 === tile.y0 &&
          other.x0 <= tile.x0 &&
          other.x1 > tile.x0,
      ),
    ];
    return glitches.find((value) => value !== null) ?? null;
  }

  private validateSideCoverage(
    tile: Tile,
    side: string,
    list: Tile[],
  ): string | null {
    const bounds = this.boundsBox!;
    if (side === "right") {
      if (tile.x1 === bounds.x1) {
        return list.length === 0 ? null : `tile ${tile.id} has right neighbors at boundary`;
      }
      if (list.length === 0) return `tile ${tile.id} has no right neighbor`;
      for (const neighbor of list) {
        if (neighbor.x0 !== tile.x1) {
          return `tile ${tile.id} right neighbor ${neighbor.id} does not touch its right edge`;
        }
      }
      return coverageError(
        tile.id,
        "right",
        tile.y0,
        tile.y1,
        list.map((neighbor) => [
          Math.max(neighbor.y0, tile.y0),
          Math.min(neighbor.y1, tile.y1),
          neighbor,
        ]),
      );
    }
    if (side === "left") {
      if (tile.x0 === bounds.x0) {
        return list.length === 0 ? null : `tile ${tile.id} has left neighbors at boundary`;
      }
      if (list.length === 0) return `tile ${tile.id} has no left neighbor`;
      for (const neighbor of list) {
        if (neighbor.x1 !== tile.x0) {
          return `tile ${tile.id} left neighbor ${neighbor.id} does not touch its left edge`;
        }
      }
      return coverageError(
        tile.id,
        "left",
        tile.y0,
        tile.y1,
        list.map((neighbor) => [
          Math.max(neighbor.y0, tile.y0),
          Math.min(neighbor.y1, tile.y1),
          neighbor,
        ]),
      );
    }
    if (side === "above") {
      if (tile.y1 === bounds.y1) {
        return list.length === 0 ? null : `tile ${tile.id} has above neighbors at boundary`;
      }
      if (list.length === 0) return `tile ${tile.id} has no above neighbor`;
      for (const neighbor of list) {
        if (neighbor.y0 !== tile.y1) {
          return `tile ${tile.id} above neighbor ${neighbor.id} does not touch its top edge`;
        }
      }
      return coverageError(
        tile.id,
        "above",
        tile.x0,
        tile.x1,
        list.map((neighbor) => [
          Math.max(neighbor.x0, tile.x0),
          Math.min(neighbor.x1, tile.x1),
          neighbor,
        ]),
      );
    }
    if (tile.y0 === bounds.y0) {
      return list.length === 0 ? null : `tile ${tile.id} has below neighbors at boundary`;
    }
    if (list.length === 0) return `tile ${tile.id} has no below neighbor`;
    for (const neighbor of list) {
      if (neighbor.y1 !== tile.y0) {
        return `tile ${tile.id} below neighbor ${neighbor.id} does not touch its bottom edge`;
      }
    }
    return coverageError(
      tile.id,
      "below",
      tile.x0,
      tile.x1,
      list.map((neighbor) => [
        Math.max(neighbor.x0, tile.x0),
        Math.min(neighbor.x1, tile.x1),
        neighbor,
      ]),
    );
  }
}

function intersectBounds(a: LayoutBounds, b: LayoutBounds): LayoutBounds | null {
  const x0 = Math.max(a.x0, b.x0);
  const y0 = Math.max(a.y0, b.y0);
  const x1 = Math.min(a.x1, b.x1);
  const y1 = Math.min(a.y1, b.y1);
  if (x0 > x1 || y0 > y1) {
    return null;
  }
  return { x0, y0, x1, y1 };
}

function intersectsClosedBounds(rect: LayoutRectangle, q: LayoutBounds): boolean {
  return (
    rect.x0 <= q.x1 &&
    rect.x1 >= q.x0 &&
    rect.y0 <= q.y1 &&
    rect.y1 >= q.y0
  );
}

function coverageError(
  tileId: number,
  side: string,
  rangeStart: number,
  rangeEnd: number,
  intervals: Array<[number, number, Tile]>,
): string | null {
  const valid = intervals.filter(([low, high]) => high > low);
  valid.sort((a, b) => a[0] - b[0]);
  let cursor = rangeStart;
  for (const [low, high] of valid) {
    if (low > cursor) {
      return `tile ${tileId} ${side} neighbors leave a gap`;
    }
    if (low < cursor) {
      return `tile ${tileId} ${side} neighbors overlap`;
    }
    cursor = high;
  }
  return cursor >= rangeEnd
    ? cursor === rangeEnd
      ? null
      : `tile ${tileId} ${side} neighbors extend past the side`
    : `tile ${tileId} ${side} is not fully covered`;
}
