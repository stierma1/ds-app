import { RTree } from "../../r-trees/index.ts";
import { SpatialHash } from "../../spatial/index.ts";
import { PRQuadtree } from "../../quadtrees/index.ts";
import { TPRTree } from "../../spatiotemporal/index.ts";
import type { Bounds } from "../../core/index.ts";
import {
  boundsOfPoints,
  readCrowdPoint,
  readNonNegative,
  segmentBounds,
} from "./geometry.ts";
import type {
  CrowdPoint,
  CrowdSpatialOptions,
  NeighborIndexKind,
  WallSegment,
} from "./types.ts";

export interface CrowdIndexEntry {
  readonly id: number;
  readonly position: CrowdPoint;
  readonly velocity?: CrowdPoint;
}

function toCoreBounds(
  bounds: { readonly min: CrowdPoint; readonly max: CrowdPoint },
): Bounds {
  return {
    min: [bounds.min[0], bounds.min[1]],
    max: [bounds.max[0], bounds.max[1]],
  };
}

function expandBounds(bounds: Bounds, pad: number): Bounds {
  return {
    min: [bounds.min[0] - pad, bounds.min[1] - pad],
    max: [bounds.max[0] + pad, bounds.max[1] + pad],
  };
}

function pointInBounds(point: CrowdPoint, bounds: Bounds): boolean {
  return (
    point[0] >= bounds.min[0] - 1e-9 &&
    point[0] <= bounds.max[0] + 1e-9 &&
    point[1] >= bounds.min[1] - 1e-9 &&
    point[1] <= bounds.max[1] + 1e-9
  );
}

/**
 * Per-tick neighbor broad phase. Selects `SpatialHash` (Part 15), a
 * `PRQuadtree` (Part 18), or a `TPRTree` (Part 33) for short-horizon predicted
 * neighbor queries. All variants rebuild or incrementally sync from the same
 * sorted entry list, so results are deterministic.
 */
export class CrowdNeighborIndex {
  readonly kind: NeighborIndexKind;
  private readonly _options: CrowdSpatialOptions;
  private readonly _bounds: Bounds;
  private readonly _hash?: SpatialHash<number>;
  private readonly _quadtree?: PRQuadtree<number>;
  private readonly _tpr?: TPRTree<number>;
  private readonly _entries = new Map<number, CrowdIndexEntry>();
  private _syncedTime = 0;
  private _synced = false;

  constructor(options: CrowdSpatialOptions = {}, worldBounds?: Bounds) {
    if (options === null || typeof options !== "object") {
      throw new TypeError("options must be an object");
    }
    const kind = options.kind ?? "spatial-hash";
    if (!["spatial-hash", "quadtree", "tpr"].includes(kind)) {
      throw new RangeError("unknown neighbor index kind");
    }
    this.kind = kind;
    this._options = { ...options };
    let bounds: Bounds;
    if (options.bounds !== undefined) {
      bounds = toCoreBounds(options.bounds);
    } else if (worldBounds !== undefined) {
      bounds = expandBounds(worldBounds, 16);
    } else if (kind === "quadtree") {
      throw new RangeError("quadtree neighbor index requires bounds");
    } else {
      bounds = { min: [-1e6, -1e6], max: [1e6, 1e6] };
    }
    this._bounds = bounds;
    if (kind === "spatial-hash") {
      const cellSize = options.cellSize === undefined
        ? 2
        : readNonNegative(options.cellSize, "options.cellSize");
      if (cellSize <= 0) {
        throw new RangeError("options.cellSize must be positive");
      }
      this._hash = new SpatialHash<number>({ dimensions: 2, cellSize });
    } else if (kind === "quadtree") {
      this._quadtree = new PRQuadtree<number>({
        dimensions: 2,
        bounds,
        maxDepth: options.maxDepth ?? 12,
        leafCapacity: 4,
      });
    } else {
      this._tpr = new TPRTree<number>({
        dimensions: 2,
        horizon: options.hazardHorizon ?? 0.5,
        maxEntries: 8,
      });
    }
  }

  get size(): number {
    return this._entries.size;
  }

  get syncedTime(): number {
    return this._syncedTime;
  }

  get bounds(): Bounds {
    return this._bounds;
  }

  private sortedEntries(entries: readonly CrowdIndexEntry[]): CrowdIndexEntry[] {
    if (!Array.isArray(entries)) {
      throw new TypeError("entries must be an array");
    }
    const seen = new Set<number>();
    const checked: CrowdIndexEntry[] = [];
    for (const entry of entries) {
      if (!Number.isInteger(entry.id)) {
        throw new TypeError("entry id must be an integer");
      }
      if (seen.has(entry.id)) {
        throw new RangeError(`duplicate neighbor entry id ${entry.id}`);
      }
      seen.add(entry.id);
      checked.push({
        id: entry.id,
        position: readCrowdPoint(entry.position, "entry.position"),
        velocity: entry.velocity === undefined
          ? [0, 0]
          : readCrowdPoint(entry.velocity, "entry.velocity"),
      });
    }
    checked.sort((a, b) => a.id - b.id);
    return checked;
  }

  /** O(n) for hash/quadtree, O(n log n) for the TPR-tree. Time must not move backwards. */
  sync(entries: readonly CrowdIndexEntry[], time = 0): void {
    if (typeof time !== "number" || !Number.isFinite(time) || time < 0) {
      throw new RangeError("time must be a finite non-negative number");
    }
    if (this._synced && time < this._syncedTime) {
      throw new RangeError("neighbor index time cannot move backwards");
    }
    const sorted = this.sortedEntries(entries);
    const oldEntries = this.kind === "tpr" ? new Map(this._entries) : undefined;
    this._entries.clear();
    if (this.kind === "spatial-hash" || this.kind === "quadtree") {
      const hash = this._hash;
      const quadtree = this._quadtree;
      if (hash !== undefined) {
        hash.clear();
      }
      if (quadtree !== undefined) {
        quadtree.clear();
      }
      for (const entry of sorted) {
        this._entries.set(entry.id, entry);
        if (hash !== undefined) {
          hash.insert(entry.position, entry.id);
        } else if (quadtree !== undefined) {
          if (!pointInBounds(entry.position, this._bounds)) {
            throw new RangeError(
              `agent ${entry.id} position lies outside the quadtree bounds`,
            );
          }
          quadtree.insert(entry.position, entry.id);
        }
      }
    } else {
      const tpr = this._tpr as TPRTree<number>;
      if (time > tpr.now) {
        tpr.advance(time);
      }
      const present = new Set(sorted.map((entry) => entry.id));
      for (const previousId of (oldEntries as Map<number, CrowdIndexEntry>).keys()) {
        if (!present.has(previousId)) {
          tpr.delete(previousId);
        }
      }
      for (const entry of sorted) {
        const existed = (oldEntries as Map<number, CrowdIndexEntry>).has(entry.id);
        if (!existed) {
          tpr.insert(
            entry.id,
            entry.id,
            entry.position,
            entry.velocity ?? [0, 0],
          );
        } else {
          tpr.update(
            entry.id,
            entry.position,
            entry.velocity ?? [0, 0],
          );
        }
        this._entries.set(entry.id, entry);
      }
    }
    this._syncedTime = time;
    this._synced = true;
  }

  /** O(log n + k) broad phase: ids whose box intersects the query square. */
  query(point: CrowdPoint, radius: number, time?: number): number[] {
    const query = readCrowdPoint(point, "point");
    const limit = readNonNegative(radius, "radius");
    if (!this._synced) {
      return [];
    }
    if (this.kind === "spatial-hash") {
      const hash = this._hash as SpatialHash<number>;
      return hash.search({
        min: [query[0] - limit, query[1] - limit],
        max: [query[0] + limit, query[1] + limit],
      }).sort((a, b) => a - b);
    }
    if (this.kind === "quadtree") {
      const quadtree = this._quadtree as PRQuadtree<number>;
      return quadtree.search({
        min: [query[0] - limit, query[1] - limit],
        max: [query[0] + limit, query[1] + limit],
      }).sort((a, b) => a - b);
    }
    const tpr = this._tpr as TPRTree<number>;
    const at = time === undefined ? tpr.now : time;
    if (typeof at !== "number" || !Number.isFinite(at)) {
      throw new RangeError("query time must be finite");
    }
    if (at < tpr.now) {
      throw new RangeError("query time cannot precede the TPR-tree reference time");
    }
    return tpr.searchAt(
      {
        min: [query[0] - limit, query[1] - limit],
        max: [query[0] + limit, query[1] + limit],
      },
      at,
    ).sort((a, b) => a - b);
  }

  /** O(k log k) predicted position lookup for one indexed entry at `time`. */
  predictedPosition(id: number, time: number): CrowdPoint | undefined {
    const entry = this._entries.get(id);
    if (entry === undefined) {
      return undefined;
    }
    const velocity = entry.velocity ?? [0, 0];
    if (this.kind !== "tpr") {
      return [entry.position[0], entry.position[1]];
    }
    const delta = time - this._syncedTime;
    return [
      entry.position[0] + velocity[0] * delta,
      entry.position[1] + velocity[1] * delta,
    ];
  }

  /** O(n + capacity) for hash/quadtree, O(n) for TPR: checks index and registry parity. */
  validate(): true | string {
    if (this.kind === "spatial-hash") {
      const result = (this._hash as SpatialHash<number>).validate();
      if (result !== true) {
        return `spatial hash invalid: ${result}`;
      }
      if ((this._hash as SpatialHash<number>).size !== this._entries.size) {
        return "spatial hash size does not match neighbor registry";
      }
    } else if (this.kind === "quadtree") {
      const result = (this._quadtree as PRQuadtree<number>).validate();
      if (result !== true) {
        return `quadtree invalid: ${result}`;
      }
      if ((this._quadtree as PRQuadtree<number>).size !== this._entries.size) {
        return "quadtree size does not match neighbor registry";
      }
    } else {
      const result = (this._tpr as TPRTree<number>).validate();
      if (result !== true) {
        return `TPR-tree invalid: ${result}`;
      }
      if ((this._tpr as TPRTree<number>).size !== this._entries.size) {
        return "TPR-tree size does not match neighbor registry";
      }
    }
    return true;
  }
}

/**
 * Spatial index over wall and prop segments (Part 20 `RTree`). Navmesh boundary
 * segments and dynamic props live here; broad-phase box queries are followed by exact
 * point-to-segment distances in the local avoidance solver.
 */
export class WallSpatialIndex {
  private readonly _tree = new RTree<WallSegment>({
    dimensions: 2,
    maxEntries: 8,
    split: "rstar",
  });
  private readonly _walls = new Map<number, WallSegment>();
  private readonly _boxes = new Map<number, Bounds>();

  constructor(walls: readonly WallSegment[] = []) {
    if (!Array.isArray(walls)) {
      throw new TypeError("walls must be an array");
    }
    if (walls.length > 0) {
      this.rebuild(walls);
    }
  }

  get size(): number {
    return this._walls.size;
  }

  private validateWall(wall: WallSegment): WallSegment {
    if (wall === null || typeof wall !== "object") {
      throw new TypeError("wall must be an object");
    }
    if (!Number.isInteger(wall.id) || wall.id < 0) {
      throw new RangeError("wall id must be a non-negative integer");
    }
    const a = readCrowdPoint(wall.a, "wall.a");
    const b = readCrowdPoint(wall.b, "wall.b");
    if (a[0] === b[0] && a[1] === b[1]) {
      throw new RangeError("wall endpoints must be distinct");
    }
    return {
      id: wall.id,
      a,
      b,
      kind: wall.kind,
      portalId: wall.portalId,
    };
  }

  /** O(n log n): replaces all walls with a fresh STR/R*-tree bulk load. */
  rebuild(walls: readonly WallSegment[]): void {
    if (!Array.isArray(walls)) {
      throw new TypeError("walls must be an array");
    }
    this._tree.clear();
    this._walls.clear();
    this._boxes.clear();
    const entries: Array<readonly [Bounds, WallSegment]> = [];
    for (const raw of walls) {
      const wall = this.validateWall(raw);
      if (this._walls.has(wall.id)) {
        throw new RangeError(`duplicate wall id ${wall.id}`);
      }
      const box = segmentBounds(wall.a, wall.b);
      this._walls.set(wall.id, wall);
      this._boxes.set(wall.id, box);
      entries.push([box, wall]);
    }
    this._tree.build(entries);
  }

  /** O(log n): inserts one wall; replacing an existing id keeps the index consistent. */
  addWall(raw: WallSegment): void {
    const wall = this.validateWall(raw);
    if (this._walls.has(wall.id)) {
      this.removeWall(wall.id);
    }
    const box = segmentBounds(wall.a, wall.b);
    this._walls.set(wall.id, wall);
    this._boxes.set(wall.id, box);
    this._tree.insert(box, wall);
  }

  /** O(log n): removes a wall by id. */
  removeWall(id: number): boolean {
    const wall = this._walls.get(id);
    const box = this._boxes.get(id);
    if (wall === undefined || box === undefined) {
      return false;
    }
    this._walls.delete(id);
    this._boxes.delete(id);
    return this._tree.delete(box, wall);
  }

  /** O(log n + k): walls whose bounds lie within `radius` of `point`, nearest box first. */
  query(point: CrowdPoint, radius: number): WallSegment[] {
    const query = readCrowdPoint(point, "point");
    const limit = readNonNegative(radius, "radius");
    return this._tree.range(query, limit).map((entry) => entry.value);
  }

  /** O(1): lookup by id. */
  wall(id: number): WallSegment | undefined {
    return this._walls.get(id);
  }

  /** O(n): active walls in insertion order. */
  walls(): WallSegment[] {
    return [...this._walls.values()];
  }

  /** O(n): validates tree occupancy and box/value parity. */
  validate(): true | string {
    const treeResult = this._tree.validate();
    if (treeResult !== true) {
      return `wall R-tree invalid: ${treeResult}`;
    }
    if (this._tree.size !== this._walls.size) {
      return "wall R-tree size does not match wall registry";
    }
    for (const [id, wall] of this._walls) {
      const box = this._boxes.get(id);
      if (box === undefined) {
        return `wall ${id} lacks a stored bounding box`;
      }
      const expected = segmentBounds(wall.a, wall.b);
      if (
        box.min[0] !== expected.min[0] ||
        box.min[1] !== expected.min[1] ||
        box.max[0] !== expected.max[0] ||
        box.max[1] !== expected.max[1]
      ) {
        return `wall ${id} box does not match its segment`;
      }
    }
    return true;
  }
}

/** Convenience helper to derive a quadtree universe from map bounds. */
export function crowdWorldBounds(points: readonly CrowdPoint[], pad = 16): Bounds {
  return expandBounds(boundsOfPoints(points), pad);
}
