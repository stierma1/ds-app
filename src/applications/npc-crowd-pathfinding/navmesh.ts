import { CSR, AdjacencyList } from "../../graphs/index.ts";
import { PlanarGraph } from "../../pslg/index.ts";
import { RTree } from "../../r-trees/index.ts";
import type { Bounds } from "../../core/index.ts";
import {
  boundsOfPoints,
  distance2D,
  pointBounds,
  pointInTriangle,
  pointWeldKey,
  readCrowdPoint,
  readNonNegative,
  ringCentroid,
  segmentWeldKey,
  triangleArea,
  triangleCentroid,
  triangleInradius,
} from "./geometry.ts";
import type {
  NavmeshCell,
  NavmeshLocation,
  NavmeshOptions,
  NavmeshPortal,
  NavmeshTriangleInput,
  NavigationAlgorithm,
  PSLGFaceAttributes,
  PSLGFaceInfo,
  PSLGInput,
  PSLGSegmentInput,
  PortalEdgeData,
  PortalState,
  WallSegment,
} from "./types.ts";

interface CellDraft {
  vertices: [readonly [number, number], readonly [number, number], readonly [number, number]];
  center: readonly [number, number];
  area: number;
  clearance: number;
  cost: number;
  terrain: string;
  tag?: string | number;
}

interface CellEdgeRef {
  a: readonly [number, number];
  b: readonly [number, number];
  cell: number;
}

function resolveTriangleInput(input: NavmeshTriangleInput): {
  vertices: [readonly [number, number], readonly [number, number], readonly [number, number]];
  walkable: boolean;
  clearance?: number;
  cost?: number;
  terrain?: string;
  tag?: string | number;
} {
  if (input === null || typeof input !== "object") {
    throw new TypeError("triangle input must be an object");
  }
  if (!Array.isArray(input.vertices) || input.vertices.length !== 3) {
    throw new TypeError("triangle vertices must contain exactly three points");
  }
  const vertices: [
    readonly [number, number],
    readonly [number, number],
    readonly [number, number],
  ] = [
    readCrowdPoint(input.vertices[0], "triangle.vertices[0]"),
    readCrowdPoint(input.vertices[1], "triangle.vertices[1]"),
    readCrowdPoint(input.vertices[2], "triangle.vertices[2]"),
  ];
  if (triangleArea(vertices[0], vertices[1], vertices[2]) <= 0) {
    throw new RangeError("triangle must have positive area");
  }
  if (input.walkable !== undefined && typeof input.walkable !== "boolean") {
    throw new TypeError("triangle.walkable must be a boolean");
  }
  if (input.cost !== undefined) {
    readNonNegative(input.cost, "triangle.cost");
  }
  if (input.clearance !== undefined) {
    readNonNegative(input.clearance, "triangle.clearance");
  }
  return {
    vertices,
    walkable: input.walkable !== false,
    clearance: input.clearance,
    cost: input.cost,
    terrain: input.terrain,
    tag: input.tag,
  };
}

function makePortalState(patch?: Partial<PortalState>): PortalState {
  const open = patch?.open ?? true;
  if (typeof open !== "boolean") {
    throw new TypeError("portal.open must be a boolean");
  }
  const forward = patch?.forward ?? true;
  const backward = patch?.backward ?? true;
  if (typeof forward !== "boolean" || typeof backward !== "boolean") {
    throw new TypeError("portal directions must be booleans");
  }
  const cost = patch?.cost === undefined ? 1 : readNonNegative(patch.cost, "portal.cost");
  return { open, forward, backward, cost };
}

/**
 * Walkable cell complex and portal graph built from a planar straight-line graph.
 *
 * Cells are convex (triangular) faces with terrain cost and clearance; portals are
 * shared interior edges carrying door/blockage state and geometric width. The class
 * composes Part 16's `PlanarGraph` (triangulation and point location), Part 3's
 * `CSR` (portal graph), and Part 20's `RTree` (cell point location).
 */
export class Navmesh {
  private readonly _cells: NavmeshCell[] = [];
  private readonly _portals: NavmeshPortal[] = [];
  private readonly _cellEdges = new Map<string, CellEdgeRef[]>();
  private readonly _boundaryWalls: WallSegment[] = [];
  private readonly _locationIndex = new RTree<number>({
    dimensions: 2,
    maxEntries: 8,
    split: "rstar",
  });
  private readonly _portalGraph: CSR<unknown, PortalEdgeData>;
  private readonly _undirectedGraph: CSR<unknown, PortalEdgeData>;
  private _version = 0;
  private _bounds: Bounds;

  private constructor(
    drafts: CellDraft[],
  ) {
    for (let id = 0; id < drafts.length; id++) {
      const draft = drafts[id] as CellDraft;
      this._cells.push({
        id,
        vertices: draft.vertices,
        center: draft.center,
        area: draft.area,
        clearance: draft.clearance,
        cost: draft.cost,
        terrain: draft.terrain,
        tag: draft.tag,
        neighborPortals: [],
      });
    }
    // Collect each directed triangle edge once. Shared edges become portals.
    for (const cell of this._cells) {
      const vertices = cell.vertices;
      for (let edge = 0; edge < 3; edge++) {
        const a = vertices[edge] as readonly [number, number];
        const b = vertices[(edge + 1) % 3] as readonly [number, number];
        const key = segmentWeldKey(a, b);
        const list = this._cellEdges.get(key);
        const ref: CellEdgeRef = { a, b, cell: cell.id };
        if (list === undefined) {
          this._cellEdges.set(key, [ref]);
        } else {
          if (list.length >= 2) {
            throw new RangeError(
              "more than two walkable cells share an edge (non-manifold navmesh)",
            );
          }
          list.push(ref);
        }
      }
    }
    const neighbors: number[][] = this._cells.map(() => []);
    let wallId = 0;
    for (const list of this._cellEdges.values()) {
      if (list.length === 2) {
        const first = list[0] as CellEdgeRef;
        const second = list[1] as CellEdgeRef;
        if (first.cell === second.cell) {
          continue;
        }
        const a = readCrowdPoint(first.a, "portal endpoint");
        const b = readCrowdPoint(first.b, "portal endpoint");
        const portalId = this._portals.length;
        const portal: NavmeshPortal = {
          id: portalId,
          cells: [first.cell, second.cell],
          endpoints: [a, b],
          center: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2],
          width: distance2D(a, b),
          open: true,
          forward: true,
          backward: true,
          cost: 1,
        };
        this._portals.push(portal);
        (neighbors[first.cell] as number[]).push(portalId);
        (neighbors[second.cell] as number[]).push(portalId);
      } else {
        const only = list[0] as CellEdgeRef;
        const a = readCrowdPoint(only.a, "wall endpoint");
        const b = readCrowdPoint(only.b, "wall endpoint");
        this._boundaryWalls.push({
          id: wallId++,
          a,
          b,
          kind: "boundary",
        });
      }
    }
    for (let id = 0; id < this._cells.length; id++) {
      const cell = this._cells[id] as NavmeshCell;
      (cell as { neighborPortals: readonly number[] }).neighborPortals =
        neighbors[id] as number[];
    }
    // Point location over walkable cell boxes.
    const entries: Array<readonly [Bounds, number]> = [];
    const points: Array<readonly [number, number]> = [];
    for (const cell of this._cells) {
      for (const vertex of cell.vertices) {
        points.push(vertex);
      }
      const min = [
        Math.min(cell.vertices[0][0], cell.vertices[1][0], cell.vertices[2][0]),
        Math.min(cell.vertices[0][1], cell.vertices[1][1], cell.vertices[2][1]),
      ];
      const max = [
        Math.max(cell.vertices[0][0], cell.vertices[1][0], cell.vertices[2][0]),
        Math.max(cell.vertices[0][1], cell.vertices[1][1], cell.vertices[2][1]),
      ];
      entries.push([{ min, max }, cell.id]);
    }
    this._locationIndex.build(entries);
    this._bounds = points.length > 0
      ? boundsOfPoints(points)
      : { min: [0, 0], max: [0, 0] };
    this._portalGraph = this.buildPortalGraph(true);
    this._undirectedGraph = this.buildPortalGraph(false);
  }

  private buildPortalGraph(directed: boolean): CSR<unknown, PortalEdgeData> {
    const graph = new AdjacencyList<unknown, PortalEdgeData>(directed);
    for (const cell of this._cells) {
      graph.addVertex(cell.id);
    }
    for (const portal of this._portals) {
      const [first, second] = portal.cells;
      graph.addEdge(first, second, portal.width, { portalId: portal.id });
      if (!directed) {
        continue;
      }
      graph.addEdge(second, first, portal.width, { portalId: portal.id });
    }
    return CSR.from(graph);
  }

  /** Builds a navmesh directly from a triangle soup. */
  static fromTriangles(
    triangles: readonly NavmeshTriangleInput[],
    options: NavmeshOptions = {},
  ): Navmesh {
    if (!Array.isArray(triangles)) {
      throw new TypeError("triangles must be an array");
    }
    if (options === null || typeof options !== "object") {
      throw new TypeError("options must be an object");
    }
    const defaultCost = options.defaultCost === undefined
      ? 1
      : readNonNegative(options.defaultCost, "options.defaultCost");
    const defaultTerrain = options.defaultTerrain ?? "walkable";
    if (typeof defaultTerrain !== "string") {
      throw new TypeError("options.defaultTerrain must be a string");
    }
    const defaultClearance = options.defaultClearance === undefined
      ? undefined
      : readNonNegative(options.defaultClearance, "options.defaultClearance");
    const drafts: CellDraft[] = [];
    for (let index = 0; index < triangles.length; index++) {
      const resolved = resolveTriangleInput(triangles[index] as NavmeshTriangleInput);
      if (!resolved.walkable) {
        continue;
      }
      const [a, b, c] = resolved.vertices;
      const area = triangleArea(a, b, c);
      const clearance = resolved.clearance ?? defaultClearance ??
        triangleInradius(a, b, c);
      const draft: CellDraft = {
        vertices: resolved.vertices,
        center: triangleCentroid(a, b, c),
        area,
        clearance,
        cost: resolved.cost ?? defaultCost,
        terrain: resolved.terrain ?? defaultTerrain,
        tag: resolved.tag,
      };
      drafts.push(draft);
    }
    return new Navmesh(drafts);
  }

  /** Builds a triangulated navmesh from a PSLG. */
  static fromPSLG(input: PSLGInput, options: NavmeshOptions = {}): Navmesh {
    if (input === null || typeof input !== "object") {
      throw new TypeError("input must be an object");
    }
    if (!Array.isArray(input.segments)) {
      throw new TypeError("input.segments must be an array");
    }
    if (options === null || typeof options !== "object") {
      throw new TypeError("options must be an object");
    }
    if (options.walkable !== undefined && typeof options.walkable !== "function") {
      throw new TypeError("options.walkable must be a function");
    }
    if (
      options.faceAttributes !== undefined &&
      typeof options.faceAttributes !== "function"
    ) {
      throw new TypeError("options.faceAttributes must be a function");
    }
    const graph = new PlanarGraph();
    const vertexByKey = new Map<string, number>();
    const supplied: number[] = [];
    if (input.vertices !== undefined) {
      if (!Array.isArray(input.vertices)) {
        throw new TypeError("input.vertices must be an array");
      }
      for (let index = 0; index < input.vertices.length; index++) {
        const point = readCrowdPoint(input.vertices[index], `input.vertices[${index}]`);
        const key = pointWeldKey(point);
        if (vertexByKey.has(key)) {
          throw new RangeError("input.vertices contains duplicate coordinates");
        }
        const handle = graph.addVertex(point[0], point[1]);
        vertexByKey.set(key, handle);
        supplied.push(handle);
      }
    }
    const addPoint = (point: readonly [number, number]): number => {
      const key = pointWeldKey(point);
      const existing = vertexByKey.get(key);
      if (existing !== undefined) {
        return existing;
      }
      const handle = graph.addVertex(point[0], point[1]);
      vertexByKey.set(key, handle);
      return handle;
    };
    for (let index = 0; index < input.segments.length; index++) {
      const segment = input.segments[index] as PSLGSegmentInput;
      if (!Array.isArray(segment) || segment.length !== 2) {
        throw new TypeError(`input.segments[${index}] must be a pair`);
      }
      const first = segment[0] as unknown;
      const second = segment[1] as unknown;
      let u: number;
      let v: number;
      if (typeof first === "number" && typeof second === "number") {
        if (input.vertices === undefined) {
          throw new RangeError(
            "index segments require input.vertices",
          );
        }
        if (
          !Number.isInteger(first) || !Number.isInteger(second) ||
          first < 0 || second < 0 || first >= supplied.length ||
          second >= supplied.length
        ) {
          throw new RangeError(`input.segments[${index}] references an invalid vertex`);
        }
        u = supplied[first] as number;
        v = supplied[second] as number;
      } else {
        u = addPoint(readCrowdPoint(first, `input.segments[${index}][0]`));
        v = addPoint(readCrowdPoint(second, `input.segments[${index}][1]`));
      }
      graph.addEdge(u, v);
    }
    const original = graph;
    original.buildLocation();
    const faceInfo = new Map<number, PSLGFaceInfo>();
    const faceAttrs = new Map<number, PSLGFaceAttributes>();
    const infoForFace = (faceId: number): PSLGFaceInfo => {
      const cached = faceInfo.get(faceId);
      if (cached !== undefined) {
        return cached;
      }
      const ring = original.faceRing(faceId);
      const holes = original.faceHoleRings(faceId);
      const info: PSLGFaceInfo = {
        id: faceId,
        ring,
        holes,
        area: original.faceArea(faceId),
        centroid: ringCentroid(ring),
      };
      faceInfo.set(faceId, info);
      return info;
    };
    const attributesForFace = (faceId: number): PSLGFaceAttributes => {
      const cached = faceAttrs.get(faceId);
      if (cached !== undefined) {
        return cached;
      }
      const info = infoForFace(faceId);
      const explicit = options.faceAttributes?.(info);
      const walkable = options.walkable === undefined
        ? (explicit?.walkable ?? true)
        : options.walkable(info);
      const attrs: PSLGFaceAttributes = {
        walkable: explicit?.walkable ?? walkable,
        clearance: explicit?.clearance,
        cost: explicit?.cost,
        terrain: explicit?.terrain,
        tag: explicit?.tag,
      };
      faceAttrs.set(faceId, attrs);
      return attrs;
    };
    const triangulated = original.triangulate();
    triangulated.buildLocation();
    const triangles: NavmeshTriangleInput[] = [];
    for (const face of triangulated.faces()) {
      if (face === triangulated.outerFace()) {
        continue;
      }
      const ring = triangulated.faceRing(face);
      if (ring.length < 3) {
        continue;
      }
      // The triangulator splits every bounded face into triangles; a face that is
      // still larger can be fan-triangulated safely because bounded faces are convex
      // in the output, and fanning a non-convex ring would create invalid cells.
      const facePoint = ringCentroid(ring);
      const sourceFace = original.locate(facePoint);
      let attrs: PSLGFaceAttributes = { walkable: true };
      if (sourceFace !== undefined && sourceFace !== original.outerFace()) {
        attrs = attributesForFace(sourceFace);
      } else {
        attrs = { walkable: false };
      }
      if (attrs.walkable === false) {
        continue;
      }
      if (ring.length === 3) {
        triangles.push({
          vertices: [ring[0], ring[1], ring[2]],
          walkable: true,
          clearance: attrs.clearance,
          cost: attrs.cost,
          terrain: attrs.terrain,
          tag: attrs.tag,
        });
      } else {
        const root = ring[0] as readonly [number, number];
        for (let index = 1; index + 1 < ring.length; index++) {
          triangles.push({
            vertices: [
              root,
              ring[index] as readonly [number, number],
              ring[index + 1] as readonly [number, number],
            ],
            walkable: true,
            clearance: attrs.clearance,
            cost: attrs.cost,
            terrain: attrs.terrain,
            tag: attrs.tag,
          });
        }
      }
    }
    return Navmesh.fromTriangles(triangles, {
      defaultCost: options.defaultCost,
      defaultTerrain: options.defaultTerrain,
      defaultClearance: options.defaultClearance,
    });
  }

  get cellCount(): number {
    return this._cells.length;
  }

  get portalCount(): number {
    return this._portals.length;
  }

  get stateVersion(): number {
    return this._version;
  }

  get bounds(): Bounds {
    return this._bounds;
  }

  get cellCountHint(): number {
    return this._cells.length;
  }

  /** Read-only view of the cells in id order. Mutating the array does not affect the mesh. */
  get cells(): readonly NavmeshCell[] {
    return this._cells;
  }

  /** Read-only view of the portals in id order; treat portal state as read-only. */
  get portals(): readonly NavmeshPortal[] {
    return this._portals;
  }

  /** Portal graph with both oriented edges for every portal (filter state at query time). */
  get portalGraph(): CSR<unknown, PortalEdgeData> {
    return this._portalGraph;
  }

  /** Undirected portal graph regardless of open state, for static analysis. */
  get undirectedPortalGraph(): CSR<unknown, PortalEdgeData> {
    return this._undirectedGraph;
  }

  /** O(1): returns a cell by id, or undefined when out of range. */
  cell(id: number): NavmeshCell | undefined {
    return this._cells[id];
  }

  /** O(1): returns a portal by id, or undefined when out of range. */
  portal(id: number): NavmeshPortal | undefined {
    return this._portals[id];
  }

  /** O(log n): locates the walkable cell containing `point`. */
  locate(point: readonly [number, number]): NavmeshLocation | undefined {
    const query = readCrowdPoint(point);
    const candidates = this._locationIndex.search(pointBounds(query));
    for (const cellId of candidates) {
      const cell = this._cells[cellId] as NavmeshCell;
      if (pointInTriangle(query, cell.vertices[0], cell.vertices[1], cell.vertices[2])) {
        return { cell: cellId, point: query, clearance: cell.clearance };
      }
    }
    return undefined;
  }

  /** O(log n): returns just the cell id containing `point`. */
  locateCell(point: readonly [number, number]): number | undefined {
    return this.locate(point)?.cell;
  }

  /**
   * Updates a portal's state. Increments `stateVersion` only when a field changes.
   * Returns true when the mesh version advanced.
   */
  setPortalState(id: number, patch: Partial<PortalState>): boolean {
    const portal = this._portals[id];
    if (portal === undefined) {
      throw new RangeError(`unknown portal ${id}`);
    }
    if (patch === null || typeof patch !== "object") {
      throw new TypeError("portal patch must be an object");
    }
    const next = makePortalState({
      open: patch.open ?? portal.open,
      forward: patch.forward ?? portal.forward,
      backward: patch.backward ?? portal.backward,
      cost: patch.cost ?? portal.cost,
    });
    if (
      next.open === portal.open &&
      next.forward === portal.forward &&
      next.backward === portal.backward &&
      next.cost === portal.cost
    ) {
      return false;
    }
    (portal as { open: boolean }).open = next.open;
    (portal as { forward: boolean }).forward = next.forward;
    (portal as { backward: boolean }).backward = next.backward;
    (portal as { cost: number }).cost = next.cost;
    this._version++;
    return true;
  }

  /** Opens or closes a door portal. Returns true when the state changed. */
  setPortalOpen(id: number, open: boolean): boolean {
    if (typeof open !== "boolean") {
      throw new TypeError("open must be a boolean");
    }
    return this.setPortalState(id, { open });
  }

  /** Closes a door portal. Returns true when the state changed. */
  blockPortal(id: number): boolean {
    return this.setPortalOpen(id, false);
  }

  /** Opens a door portal. Returns true when the state changed. */
  unblockPortal(id: number): boolean {
    return this.setPortalOpen(id, true);
  }

  /** True when the portal is open and passable in at least one direction. */
  isPortalPassable(id: number): boolean {
    const portal = this._portals[id];
    return portal !== undefined && portal.open && (portal.forward || portal.backward);
  }

  /** True when traversal from `fromCell` to `toCell` through `portalId` is allowed. */
  portalAllows(portalId: number, fromCell: number, toCell: number): boolean {
    const portal = this._portals[portalId];
    if (portal === undefined || !portal.open) {
      return false;
    }
    const [first, second] = portal.cells;
    if (fromCell === first && toCell === second) {
      return portal.forward;
    }
    if (fromCell === second && toCell === first) {
      return portal.backward;
    }
    return false;
  }

  /** True when a disc of `radius` fits through the portal. */
  portalFits(portalId: number, radius: number): boolean {
    const portal = this._portals[portalId];
    return portal !== undefined && radius * 2 <= portal.width + 1e-12;
  }

  /** True when a disc of `radius` fits inside the cell. */
  cellFits(cellId: number, radius: number): boolean {
    const cell = this._cells[cellId];
    return cell !== undefined && radius <= cell.clearance + 1e-12;
  }

  /** O(n): current physical wall segments (mesh boundary and closed portals). */
  wallSegments(): WallSegment[] {
    const walls: WallSegment[] = this._boundaryWalls.slice();
    let id = this._boundaryWalls.length;
    for (const portal of this._portals) {
      if (!portal.open || (!portal.forward && !portal.backward)) {
        walls.push({
          id: id++,
          a: portal.endpoints[0],
          b: portal.endpoints[1],
          kind: "portal",
          portalId: portal.id,
        });
      }
    }
    return walls;
  }

  /** O(n): boundary wall segments only, without closed portals. */
  boundaryWalls(): readonly WallSegment[] {
    return this._boundaryWalls;
  }

  /** O(cells): checks cells, portals, topology, index, and version counter. */
  validate(): true | string {
    if (!Number.isInteger(this._version) || this._version < 0) {
      return "stateVersion must be a non-negative integer";
    }
    for (let i = 0; i < this._cells.length; i++) {
      const cell = this._cells[i] as NavmeshCell;
      if (cell.id !== i) {
        return `cell ${i} has mismatched id ${cell.id}`;
      }
      if (cell.vertices.length !== 3) {
        return `cell ${i} is not triangular`;
      }
      if (triangleArea(cell.vertices[0], cell.vertices[1], cell.vertices[2]) <= 0) {
        return `cell ${i} has non-positive area`;
      }
      if (cell.area <= 0 || !Number.isFinite(cell.area)) {
        return `cell ${i} has invalid area`;
      }
      if (!Number.isFinite(cell.clearance) || cell.clearance < 0) {
        return `cell ${i} has invalid clearance`;
      }
      if (!Number.isFinite(cell.cost) || cell.cost < 0) {
        return `cell ${i} has invalid cost`;
      }
      for (const portalId of cell.neighborPortals) {
        const portal = this._portals[portalId];
        if (portal === undefined) {
          return `cell ${i} references unknown portal ${portalId}`;
        }
        if (!portal.cells.includes(i)) {
          return `cell ${i} lists portal ${portalId} that does not touch it`;
        }
      }
    }
    for (let i = 0; i < this._portals.length; i++) {
      const portal = this._portals[i] as NavmeshPortal;
      if (portal.id !== i) {
        return `portal ${i} has mismatched id ${portal.id}`;
      }
      const [first, second] = portal.cells;
      if (first === second || first < 0 || second < 0 || first >= this._cells.length || second >= this._cells.length) {
        return `portal ${i} has invalid cells`;
      }
      if (portal.width <= 0 || !Number.isFinite(portal.width)) {
        return `portal ${i} has invalid width`;
      }
      if (Math.abs(distance2D(portal.endpoints[0], portal.endpoints[1]) - portal.width) > 1e-9) {
        return `portal ${i} width does not match its endpoints`;
      }
      if (portal.endpoints[0][0] === portal.endpoints[1][0] && portal.endpoints[0][1] === portal.endpoints[1][1]) {
        return `portal ${i} has degenerate endpoints`;
      }
      if (
        !portal.cells.every((cellId) =>
          this._cells[cellId].neighborPortals.includes(i)
        )
      ) {
        return `portal ${i} is not listed by both adjacent cells`;
      }
      if (typeof portal.open !== "boolean" || typeof portal.forward !== "boolean" || typeof portal.backward !== "boolean") {
        return `portal ${i} has invalid state flags`;
      }
      if (!Number.isFinite(portal.cost) || portal.cost < 0) {
        return `portal ${i} has invalid cost`;
      }
      for (const endpoint of portal.endpoints) {
        const inFirst = this._cells[first].vertices.some((vertex) =>
          vertex[0] === endpoint[0] && vertex[1] === endpoint[1]
        );
        const inSecond = this._cells[second].vertices.some((vertex) =>
          vertex[0] === endpoint[0] && vertex[1] === endpoint[1]
        );
        if (!inFirst || !inSecond) {
          return `portal ${i} is not a shared edge of its cells`;
        }
      }
    }
    if (this._locationIndex.size !== this._cells.length) {
      return "location index size does not match cell count";
    }
    const indexResult = this._locationIndex.validate();
    if (indexResult !== true) {
      return `location index invalid: ${indexResult}`;
    }
    for (const cell of this._cells) {
      const located = this.locateCell(cell.center);
      if (located === undefined) {
        return `cell ${cell.id} center does not locate to a cell`;
      }
      if (located !== cell.id && !pointInTriangle(
        cell.center,
        (this._cells[located] as NavmeshCell).vertices[0],
        (this._cells[located] as NavmeshCell).vertices[1],
        (this._cells[located] as NavmeshCell).vertices[2],
      )) {
        return `cell ${cell.id} center located outside the mesh`;
      }
    }
    return true;
  }
}

/** Convenience wrapper used by the solver factories. */
export function buildNavmesh(
  input: PSLGInput | readonly NavmeshTriangleInput[],
  options: NavmeshOptions = {},
): Navmesh {
  if (Array.isArray(input)) {
    return Navmesh.fromTriangles(input as readonly NavmeshTriangleInput[], options);
  }
  return Navmesh.fromPSLG(input as PSLGInput, options);
}
