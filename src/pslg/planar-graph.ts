import { resolveRandomSource } from "../core/index.ts";
import type { Point } from "../core/index.ts";

import {
  distanceSquared,
  EPSILON,
  coordinateTolerance,
  orientation,
  pointInPolygon,
  pointOnSegment,
  pointInTriangle,
  readPoint,
  samePoint,
  segmentIntersection,
  signedAreaWithError,
  sweepSlabOrders,
  yAtX,
} from "./geometry.ts";
import type { XY } from "./geometry.ts";
import type {
  FaceId,
  HalfEdgeId,
  LocationOptions,
  VertexId,
} from "./types.ts";

interface VertexRecord {
  x: number;
  y: number;
  active: boolean;
  halfEdge: HalfEdgeId;
}

interface HalfEdgeRecord {
  origin: VertexId;
  twin: HalfEdgeId;
  next: HalfEdgeId;
  prev: HalfEdgeId;
  face: FaceId;
  active: boolean;
}

interface FaceRecord {
  id: FaceId;
  outer: boolean;
  cycles: HalfEdgeId[];
  outerCycle: HalfEdgeId;
  holes: HalfEdgeId[];
  ring: XY[];
  holeRings: XY[][];
  area: number;
}

interface LocationSlab {
  x0: number;
  x1: number;
  spanning: number[];
  base: number;
}

interface OverlaySegment {
  a: XY;
  b: XY;
  halfEdge?: HalfEdgeId;
}

const OUTER_FACE: FaceId = 0;

function coordinateKey(point: XY): string {
  // Exact text is intentional: rounding to a fixed grid collapses sub-1e-9 geometry. Near-equal
  // points are merged by `addPoint` with a scale-aware tolerance before this key is assigned.
  return `${point[0]},${point[1]}`;
}

function edgeKey(a: VertexId, b: VertexId): string {
  return a < b ? `${a}:${b}` : `${b}:${a}`;
}

function pointKey(a: XY, b: XY): string {
  const keyA = coordinateKey(a);
  const keyB = coordinateKey(b);
  return keyA < keyB ? `${keyA}|${keyB}` : `${keyB}|${keyA}`;
}

function clamp01(value: number): number {
  return Math.min(1, Math.max(0, value));
}

/** O(n): axis-aligned bounding box `[minX, minY, maxX, maxY]` of a ring. */
function ringBox(ring: readonly XY[]): [number, number, number, number] {
  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  for (const point of ring) {
    minX = Math.min(minX, point[0]);
    minY = Math.min(minY, point[1]);
    maxX = Math.max(maxX, point[0]);
    maxY = Math.max(maxY, point[1]);
  }
  return [minX, minY, maxX, maxY];
}

/**
 * O(n²) for a simple ring: ear-clipping triangulation of a counterclockwise ring, including weak
 * rings that contain bridge cuts. Returns the diagonals as vertex-id pairs.
 *
 * The ring is a doubly linked list with a cached ear flag per vertex. Every flag is computed once
 * (O(n) each), and clipping an ear re-evaluates only its two neighbours: in a simple polygon a
 * clipped ear tip is convex, so it is never the only vertex blocking another vertex's triangle
 * (the deepest vertex of any pocket inside a triangle is reflex), and removing it cannot change a
 * non-adjacent flag. Restarting the ear search from the first vertex after every clip instead cost
 * O(n) failed candidates of O(n) each per clip, Θ(n³) on a thin curved band. Weak rings, where
 * that argument can fail, fall back to a full O(n²) re-evaluation when no flagged ear is left.
 */
function earClip(
  input: VertexId[],
  coords: (id: VertexId) => XY,
): Array<[VertexId, VertexId]> {
  const ring = input.slice();
  while (ring.length > 1 && ring[0] === ring[ring.length - 1]) {
    ring.pop();
  }
  const diagonals: Array<[VertexId, VertexId]> = [];
  const count = ring.length;
  if (count <= 3) {
    return diagonals;
  }
  const points = ring.map(coords);
  const prev = new Int32Array(count);
  const next = new Int32Array(count);
  const alive = new Uint8Array(count).fill(1);
  const ear = new Uint8Array(count);
  for (let index = 0; index < count; index++) {
    prev[index] = (index - 1 + count) % count;
    next[index] = (index + 1) % count;
  }
  // Convexity and containment use a rounding-error bound per triple, not a fraction of the
  // squared ring extent: 1e-12 * extent² rejected every ear of a long thin face (a 1e6 by 2e-8
  // rectangle has ears of area 0.01 < 1), leaving it untriangulated. An ear whose apex lies within
  // the edge tolerance of its diagonal is skipped, since `diagonalAllowed` would reject it.
  const convexAt = (index: number): boolean => {
    const a = points[prev[index] as number] as XY;
    const b = points[index] as XY;
    const c = points[next[index] as number] as XY;
    return orientation(a, b, c) > 0 && !pointOnSegment(b, a, c);
  };
  // The candidate diagonal must not cross or touch any non-adjacent ring edge. A weak ring formed
  // by hole bridges can otherwise yield a diagonal that cuts across another hole.
  const diagonalClear = (index: number): boolean => {
    const p = prev[index] as number;
    const n = next[index] as number;
    const a = points[p] as XY;
    const c = points[n] as XY;
    for (let j = next[n] as number; j !== p && next[j] !== p; j = next[j] as number) {
      const k = next[j] as number;
      if (
        !bridgeIntersectionAllowed(
          a,
          c,
          points[j] as XY,
          points[k] as XY,
          sharesVertex(ring[p] as VertexId, ring[n] as VertexId, ring[j] as VertexId, ring[k] as VertexId),
        )
      ) {
        return false;
      }
    }
    return true;
  };
  const isEar = (index: number): boolean => {
    if (!convexAt(index)) {
      return false;
    }
    const p = prev[index] as number;
    const n = next[index] as number;
    const a = points[p] as XY;
    const b = points[index] as XY;
    const c = points[n] as XY;
    for (let j = next[n] as number; j !== p; j = next[j] as number) {
      const candidate = points[j] as XY;
      if (
        samePoint(candidate, a, EPSILON) ||
        samePoint(candidate, b, EPSILON) ||
        samePoint(candidate, c, EPSILON)
      ) {
        continue;
      }
      // Strict interior: vertices exactly on the ear's sides (common in the weak ring produced by
      // hole bridges) do not block it, but a vertex on the diagonal does.
      if (
        (orientation(a, b, candidate) > 0 &&
          orientation(b, c, candidate) > 0 &&
          orientation(c, a, candidate) > 0) ||
        pointOnSegment(candidate, a, c)
      ) {
        return false;
      }
    }
    return diagonalClear(index);
  };
  const stack: number[] = [];
  const refresh = (index: number): void => {
    ear[index] = isEar(index) ? 1 : 0;
    if (ear[index] === 1) {
      stack.push(index);
    }
  };
  let remaining = count;
  let head = 0;
  const refreshAll = (): void => {
    let index = head;
    for (let step = 0; step < remaining; step++) {
      refresh(index);
      index = next[index] as number;
    }
  };
  const clip = (index: number): void => {
    const p = prev[index] as number;
    const n = next[index] as number;
    diagonals.push([ring[p] as VertexId, ring[n] as VertexId]);
    alive[index] = 0;
    next[p] = n;
    prev[n] = p;
    remaining--;
    head = n;
  };
  for (let index = count - 1; index >= 0; index--) {
    refresh(index);
  }
  let fullPasses = 0;
  while (remaining > 3) {
    let tip = -1;
    while (stack.length > 0) {
      const candidate = stack.pop() as number;
      if (alive[candidate] === 1 && ear[candidate] === 1) {
        tip = candidate;
        break;
      }
    }
    if (tip >= 0) {
      fullPasses = 0;
      const p = prev[tip] as number;
      const n = next[tip] as number;
      clip(tip);
      if (remaining > 3) {
        refresh(p);
        refresh(n);
      }
      continue;
    }
    if (fullPasses === 0) {
      // Weak-ring fallback: re-evaluate every flag once before giving up.
      fullPasses++;
      refreshAll();
      if (stack.length > 0) {
        continue;
      }
    }
    // Last resort for weak rings: any convex vertex whose diagonal crosses no ring edge.
    let relaxed = -1;
    let index = head;
    for (let step = 0; step < remaining; step++) {
      if (convexAt(index) && diagonalClear(index)) {
        relaxed = index;
        break;
      }
      index = next[index] as number;
    }
    if (relaxed < 0) {
      break;
    }
    clip(relaxed);
    fullPasses = 0;
    stack.length = 0;
    if (remaining > 3) {
      refreshAll();
      fullPasses = 1;
    }
  }
  return diagonals;
}

/** O(1): true when the vertex pairs `u`-`v` and `w`-`x` have a vertex in common. */
function sharesVertex(u: VertexId, v: VertexId, w: VertexId, x: VertexId): boolean {
  return u === w || u === x || v === w || v === x;
}

/**
 * O(1): true when `a`-`b` only meets `c`-`d` at the allowed bridge endpoints. When the two
 * segments share a vertex (by handle), any non-overlapping contact is that vertex: two straight
 * segments with a common endpoint meet elsewhere only if collinear. The coordinate fallback is
 * unreliable there, because an intersection point recomputed from a parameter just below 1 can be
 * many ulps away from the shared vertex at large coordinates.
 */
function bridgeIntersectionAllowed(
  a: XY,
  b: XY,
  c: XY,
  d: XY,
  shared = false,
): boolean {
  const intersection = segmentIntersection(a, b, c, d);
  if (intersection.kind === "none") {
    return true;
  }
  if (intersection.kind === "overlap") {
    return false;
  }
  if (shared) {
    return true;
  }
  const point = intersection.point;
  const atA = samePoint(point, a, EPSILON) &&
    (samePoint(c, a, EPSILON) || samePoint(d, a, EPSILON));
  const atB = samePoint(point, b, EPSILON) &&
    (samePoint(c, b, EPSILON) || samePoint(d, b, EPSILON));
  return atA || atB;
}

/**
 * A planar straight-line graph in doubly connected edge list (DCEL) form. Every undirected edge
 * is stored as two half-edges; `next` walks counterclockwise around the incident face. The graph may
 * be disconnected, and the outer face `0` owns every outermost boundary cycle.
 */
export class PlanarGraph {
  private _vertices: VertexRecord[] = [];
  private _halfEdges: HalfEdgeRecord[] = [];
  private _faces: FaceRecord[];
  private _outgoing: HalfEdgeId[][] = [];
  private _edgeLookup = new Map<string, HalfEdgeId>();
  private _vertexCount = 0;
  private _halfEdgeCount = 0;
  private _locationBuilt = false;
  private _locXs: number[] = [];
  private _locSlabs: LocationSlab[] = [];
  private _locRegionFace: FaceId[] = [];
  private _locSegments: OverlaySegment[] = [];
  private _locTolerance = 0;
  /** Boundary-cycle key of each hole cycle -> key of its enclosing face ("" for the outer face). */
  private _holeTargets = new Map<string, string>();
  /** Keys (joined half-edge ids) of the bounded faces' outer cycles after the last rebuild. */
  private _primaryKeys = new Set<string>();

  constructor() {
    this._faces = [this.makeOuterFace()];
  }

  /**
   * Builds a planar embedding directly from a rotation system: `rotation[v]`
   * lists the neighbours of vertex `v` in counterclockwise cyclic order. The
   * coordinates are placeholders on the unit circle; the combinatorial
   * embedding (half-edges, faces, and Euler characteristic) is exact.
   *
   * O(V + E) expected. Throws `TypeError` when `vertexCount` or a neighbour is
   * not an integer, and `RangeError` when `vertexCount` is negative, a
   * neighbour is out of range, repeated, or the vertex itself, the rotation
   * system is not symmetric, or it is not planar (some connected component
   * violates Euler's formula `V - E + F = 2`).
   */
  static fromRotationSystem(
    vertexCount: number,
    rotation: ReadonlyArray<ReadonlyArray<number>>,
  ): PlanarGraph {
    if (typeof vertexCount !== "number" || !Number.isInteger(vertexCount)) {
      throw new TypeError("vertexCount must be an integer");
    }
    if (vertexCount < 0) {
      throw new RangeError("vertexCount must be non-negative");
    }
    if (rotation.length !== vertexCount) {
      throw new RangeError("rotation must have one entry per vertex");
    }

    const graph = new PlanarGraph();
    graph._vertices = [];
    graph._halfEdges = [];
    graph._outgoing = [];
    graph._edgeLookup = new Map();
    graph._vertexCount = vertexCount;
    graph._halfEdgeCount = 0;
    graph._locationBuilt = false;
    graph._holeTargets = new Map();
    graph._primaryKeys = new Set();

    const neighbourSets: Array<Set<number>> = [];
    for (let vertex = 0; vertex < vertexCount; vertex++) {
      const order = rotation[vertex] as ReadonlyArray<number>;
      const seen = new Set<number>();
      for (const neighbour of order) {
        if (typeof neighbour !== "number" || !Number.isInteger(neighbour)) {
          throw new TypeError("rotation neighbours must be integers");
        }
        if (neighbour < 0 || neighbour >= vertexCount) {
          throw new RangeError("rotation contains an out-of-range neighbour");
        }
        if (neighbour === vertex) {
          throw new RangeError("rotation may not contain self-loops");
        }
        if (seen.has(neighbour)) {
          throw new RangeError("rotation contains a repeated neighbour");
        }
        seen.add(neighbour);
      }
      neighbourSets.push(seen);
    }
    for (let vertex = 0; vertex < vertexCount; vertex++) {
      for (const neighbour of neighbourSets[vertex] as Set<number>) {
        if (!(neighbourSets[neighbour] as Set<number>).has(vertex)) {
          throw new RangeError("rotation system is not symmetric");
        }
      }
    }

    const radius = vertexCount === 0 ? 0 : 1;
    for (let vertex = 0; vertex < vertexCount; vertex++) {
      const angle = vertexCount === 0 ? 0 : (2 * Math.PI * vertex) / vertexCount;
      graph._vertices.push({
        x: radius * Math.cos(angle),
        y: radius * Math.sin(angle),
        active: true,
        halfEdge: -1,
      });
      graph._outgoing.push([]);
    }

    // One half-edge pair per undirected edge, created when the lower endpoint
    // lists it; `dart[v]` maps a neighbour w to the half-edge v -> w.
    const undirected: Array<[number, number]> = [];
    const dart: Array<Map<number, HalfEdgeId>> = Array.from(
      { length: vertexCount },
      () => new Map(),
    );
    for (let u = 0; u < vertexCount; u++) {
      for (const v of neighbourSets[u] as Set<number>) {
        if (v < u) {
          continue;
        }
        const base = graph._halfEdges.length;
        graph._halfEdges.push(
          { origin: u, twin: base + 1, next: -1, prev: -1, face: -1, active: true },
          { origin: v, twin: base, next: -1, prev: -1, face: -1, active: true },
        );
        graph._halfEdgeCount += 2;
        (dart[u] as Map<number, HalfEdgeId>).set(v, base);
        (dart[v] as Map<number, HalfEdgeId>).set(u, base + 1);
        graph._edgeLookup.set(edgeKey(u, v), base);
        undirected.push([u, v]);
      }
    }

    for (let vertex = 0; vertex < vertexCount; vertex++) {
      const outgoing: HalfEdgeId[] = [];
      const own = dart[vertex] as Map<number, HalfEdgeId>;
      for (const neighbour of rotation[vertex] as ReadonlyArray<number>) {
        outgoing.push(own.get(neighbour) as HalfEdgeId);
      }
      graph._outgoing[vertex] = outgoing;
      (graph._vertices[vertex] as VertexRecord).halfEdge = outgoing[0] ?? -1;
    }

    // The half-edge u -> v continues with v -> w, where w precedes u in the
    // rotation at v. Walking each rotation once keeps this O(V + E) (an
    // `indexOf` per half-edge would be Θ(deg²) at a high-degree vertex).
    for (let vertex = 0; vertex < vertexCount; vertex++) {
      const outgoing = graph._outgoing[vertex] as HalfEdgeId[];
      for (let at = 0; at < outgoing.length; at++) {
        const leaving = outgoing[at] as HalfEdgeId;
        const previous = outgoing[(at - 1 + outgoing.length) % outgoing.length] as HalfEdgeId;
        const arriving = (graph._halfEdges[leaving] as HalfEdgeRecord).twin;
        (graph._halfEdges[arriving] as HalfEdgeRecord).next = previous;
      }
    }
    for (let edge = 0; edge < graph._halfEdges.length; edge++) {
      const next = (graph._halfEdges[edge] as HalfEdgeRecord).next;
      (graph._halfEdges[next] as HalfEdgeRecord).prev = edge;
    }

    const parents = new Int32Array(Math.max(1, vertexCount));
    for (let index = 0; index < vertexCount; index++) {
      parents[index] = index;
    }
    const find = (value: number): number => {
      let root = value;
      while ((parents[root] as number) !== root) {
        root = parents[root] as number;
      }
      let current = value;
      while ((parents[current] as number) !== current) {
        const next = parents[current] as number;
        parents[current] = root;
        current = next;
      }
      return root;
    };
    for (const [u, v] of undirected) {
      const rootU = find(u);
      const rootV = find(v);
      if (rootU !== rootV) {
        parents[rootU] = rootV;
      }
    }

    interface Cycle {
      start: HalfEdgeId;
      component: number;
    }
    const visited = new Uint8Array(graph._halfEdges.length);
    const cycles: Cycle[] = [];
    for (let edge = 0; edge < graph._halfEdges.length; edge++) {
      if (visited[edge] === 1) {
        continue;
      }
      const start = edge;
      let current = start;
      let guard = 0;
      do {
        visited[current] = 1;
        current = (graph._halfEdges[current] as HalfEdgeRecord).next;
        if (++guard > graph._halfEdges.length + 1) {
          throw new RangeError("rotation system does not define finite faces");
        }
      } while (current !== start);
      const origin = (graph._halfEdges[start] as HalfEdgeRecord).origin;
      cycles.push({ start, component: find(origin) });
    }

    // Euler's formula per component: a connected rotation system is planar
    // exactly when V - E + F = 2. Reject higher-genus rotation systems instead
    // of returning a PlanarGraph that fails its own validate().
    const componentVertices = new Map<number, number>();
    const componentEdges = new Map<number, number>();
    const componentFaces = new Map<number, number>();
    for (let vertex = 0; vertex < vertexCount; vertex++) {
      const root = find(vertex);
      componentVertices.set(root, (componentVertices.get(root) ?? 0) + 1);
    }
    for (const [u] of undirected) {
      const root = find(u);
      componentEdges.set(root, (componentEdges.get(root) ?? 0) + 1);
    }
    for (const cycle of cycles) {
      componentFaces.set(cycle.component, (componentFaces.get(cycle.component) ?? 0) + 1);
    }
    for (const [root, edges] of componentEdges) {
      const vertices = componentVertices.get(root) as number;
      const facesOfComponent = componentFaces.get(root) ?? 0;
      if (vertices - edges + facesOfComponent !== 2) {
        throw new RangeError("rotation system is not planar (Euler's formula fails)");
      }
    }

    const outerByComponent = new Set<number>();
    const outerCycles: HalfEdgeId[] = [];
    const innerCycles: Cycle[] = [];
    for (const cycle of cycles) {
      if (!outerByComponent.has(cycle.component)) {
        outerByComponent.add(cycle.component);
        outerCycles.push(cycle.start);
      } else {
        innerCycles.push(cycle);
      }
    }

    const outer = graph.makeOuterFace();
    outer.cycles = outerCycles;
    outer.outerCycle = outerCycles[0] ?? -1;
    const faces: FaceRecord[] = [outer];
    for (const cycle of innerCycles) {
      faces.push({
        id: faces.length,
        outer: false,
        cycles: [cycle.start],
        outerCycle: cycle.start,
        holes: [],
        ring: [],
        holeRings: [],
        area: 0,
      });
    }
    graph._faces = faces;

    for (let face = 0; face < faces.length; face++) {
      for (const start of (faces[face] as FaceRecord).cycles) {
        let current = start;
        do {
          (graph._halfEdges[current] as HalfEdgeRecord).face = face;
          current = (graph._halfEdges[current] as HalfEdgeRecord).next;
        } while (current !== start);
      }
    }

    return graph;
  }

  /** Number of active vertices. */
  get vertexCount(): number {
    return this._vertexCount;
  }

  /** Number of active half-edges, twice the number of undirected edges. */
  get halfEdgeCount(): number {
    return this._halfEdgeCount;
  }

  /** Number of faces including the outer face. */
  get faceCount(): number {
    return this._faces.length;
  }

  /** True once `buildLocation` has built the slab search structure. */
  get locationBuilt(): boolean {
    return this._locationBuilt;
  }

  /** O(1): adds an isolated vertex and returns its handle. */
  addVertex(x: number, y: number): VertexId {
    if (typeof x !== "number" || !Number.isFinite(x)) {
      throw new TypeError("x must be a finite number");
    }
    if (typeof y !== "number" || !Number.isFinite(y)) {
      throw new TypeError("y must be a finite number");
    }
    const id = this._vertices.length;
    this._vertices.push({ x, y, active: true, halfEdge: -1 });
    this._outgoing.push([]);
    this._vertexCount++;
    this._invalidateLocation();
    return id;
  }

  /**
   * O(V + E) typical, O(V + E log Δ + H·r) worst (see doc 16): removes a vertex together with
   * every incident edge and rebuilds the cycles.
   */
  removeVertex(v: VertexId): boolean {
    if (!this.isActiveVertex(v)) {
      return false;
    }
    for (let edge = 0; edge < this._halfEdges.length; edge++) {
      const halfEdge = this._halfEdges[edge];
      if (!halfEdge.active) {
        continue;
      }
      const twin = this._halfEdges[halfEdge.twin];
      if (halfEdge.origin === v || twin.origin === v) {
        this.deactivatePair(edge);
      }
    }
    this._vertices[v].active = false;
    this._vertices[v].halfEdge = -1;
    this._vertexCount--;
    this.rebuild();
    return true;
  }

  /**
   * O(V + E) typical, O(V + E log Δ + H·r) worst (see doc 16): inserts an undirected edge if its
   * interior crosses no existing edge, does not pass through another vertex, and is not a
   * duplicate or a self-loop. Returns the `u -> v` half-edge.
   */
  addEdge(u: VertexId, v: VertexId): HalfEdgeId {
    const base = this.checkedInsert(u, v);
    this.rebuild();
    return base;
  }

  /**
   * O(V + E): validates the edge exactly like `addEdge` and appends its half-edge pair without
   * rebuilding the cycles. Callers that insert many edges rebuild once at the end. Throws before
   * mutating anything when the edge is rejected.
   */
  private checkedInsert(u: VertexId, v: VertexId): HalfEdgeId {
    this.assertVertex(u);
    this.assertVertex(v);
    if (u === v) {
      throw new RangeError("self-loops are not supported");
    }
    const a: XY = [this._vertices[u].x, this._vertices[u].y];
    const b: XY = [this._vertices[v].x, this._vertices[v].y];
    if (samePoint(a, b, EPSILON)) {
      throw new RangeError("edge endpoints must be distinct");
    }
    if (this._edgeLookup.has(edgeKey(u, v))) {
      throw new RangeError("duplicate edge");
    }
    this.assertEdgeClear(u, v, a, b);
    for (let index = 0; index < this._vertices.length; index++) {
      const vertex = this._vertices[index] as VertexRecord;
      if (!vertex.active) {
        continue;
      }
      const point: XY = [vertex.x, vertex.y];
      if (samePoint(point, a, EPSILON) || samePoint(point, b, EPSILON)) {
        if (index === u || index === v) {
          continue;
        }
        throw new RangeError("edge endpoint coincides with another vertex");
      }
      if (pointOnSegment(point, a, b)) {
        throw new RangeError("edge passes through an existing vertex");
      }
    }

    const base = this._halfEdges.length;
    this._halfEdges.push(
      {
        origin: u,
        twin: base + 1,
        next: -1,
        prev: -1,
        face: -1,
        active: true,
      },
      {
        origin: v,
        twin: base,
        next: -1,
        prev: -1,
        face: -1,
        active: true,
      },
    );
    this._halfEdgeCount += 2;
    this._edgeLookup.set(edgeKey(u, v), base);
    return base;
  }

  /**
   * O(V + E) typical, O(V + E log Δ + H·r) worst (see doc 16): removes the undirected edge
   * containing half-edge `e` and rebuilds the cycles.
   */
  removeEdge(e: HalfEdgeId): boolean {
    if (!Number.isInteger(e) || e < 0 || e >= this._halfEdges.length) {
      return false;
    }
    const base = e & ~1;
    if (!this._halfEdges[base]?.active) {
      return false;
    }
    this.deactivatePair(base);
    this.rebuild();
    return true;
  }

  /** Iterates the active vertex handles. */
  *vertices(): IterableIterator<VertexId> {
    for (let index = 0; index < this._vertices.length; index++) {
      if ((this._vertices[index] as VertexRecord).active) {
        yield index;
      }
    }
  }

  /** Iterates the active half-edge handles. */
  *halfEdges(): IterableIterator<HalfEdgeId> {
    for (let index = 0; index < this._halfEdges.length; index++) {
      if ((this._halfEdges[index] as HalfEdgeRecord).active) {
        yield index;
      }
    }
  }

  /** Iterates the face handles, starting with the outer face. */
  *faces(): IterableIterator<FaceId> {
    for (let index = 0; index < this._faces.length; index++) {
      yield index;
    }
  }

  /** O(1): origin vertex of a half-edge. */
  source(e: HalfEdgeId): VertexId {
    return this.getHalfEdge(e).origin;
  }

  /** O(1): destination vertex of a half-edge. */
  target(e: HalfEdgeId): VertexId {
    return this._halfEdges[this.getHalfEdge(e).twin].origin;
  }

  /** O(1): the opposite half-edge. */
  twin(e: HalfEdgeId): HalfEdgeId {
    return this.getHalfEdge(e).twin;
  }

  /** O(1): next half-edge counterclockwise around `face(e)`. */
  next(e: HalfEdgeId): HalfEdgeId {
    return this.getHalfEdge(e).next;
  }

  /** O(1): previous half-edge around `face(e)`. */
  prev(e: HalfEdgeId): HalfEdgeId {
    return this.getHalfEdge(e).prev;
  }

  /** O(1): face on the left of a half-edge. */
  face(e: HalfEdgeId): FaceId {
    return this.getHalfEdge(e).face;
  }

  /** O(deg): outgoing half-edges in counterclockwise order. */
  incidentHalfEdges(v: VertexId): IterableIterator<HalfEdgeId> {
    this.assertVertex(v);
    const list = this._outgoing[v] ?? [];
    return list[Symbol.iterator]();
  }

  /** O(1): the outer face handle, always `0`. */
  outerFace(): FaceId {
    return OUTER_FACE;
  }

  /** O(1): coordinates of an active vertex. Unknown or removed handles throw `RangeError`. */
  vertexPoint(v: VertexId): [number, number] {
    this.assertVertex(v);
    const record = this._vertices[v] as VertexRecord;
    return [record.x, record.y];
  }

  /**
   * O(cycle length): a fresh copy of a face's outer boundary ring. Bounded faces are returned in
   * counterclockwise order; the outer face returns an empty array.
   */
  faceRing(face: FaceId): [number, number][] {
    const record = this.getFace(face);
    return record.ring.map((point) => [point[0], point[1]]);
  }

  /**
   * O(total hole boundary length): fresh copies of a face's hole rings. Bounded faces with no holes
   * return an empty array; the outer face returns an empty array.
   */
  faceHoleRings(face: FaceId): [number, number][][] {
    const record = this.getFace(face);
    return record.holeRings.map((ring) =>
      ring.map((point) => [point[0], point[1]])
    );
  }

  /** O(1): cached positive area of a bounded face; `0` for the outer face. */
  faceArea(face: FaceId): number {
    return this.getFace(face).area;
  }

  private getFace(face: FaceId): FaceRecord {
    if (
      !Number.isInteger(face) ||
      face < 0 ||
      face >= this._faces.length
    ) {
      throw new RangeError("unknown face handle");
    }
    return this._faces[face] as FaceRecord;
  }

  private _invalidateLocation(): void {
    this._locationBuilt = false;
    this._locXs = [];
    this._locSlabs = [];
    this._locRegionFace = [];
    this._locSegments = [];
  }

  /**
   * O(n²) worst case time and space: builds the slab search structure with one sweep over the
   * O(n) slabs (see `sweepSlabOrders`). The seed is validated and accepted for interface
   * compatibility; the construction is deterministic.
   */
  buildLocation(options?: LocationOptions): void {
    if (options !== undefined && options !== null && typeof options !== "object") {
      throw new TypeError("options must be an object");
    }
    if (options?.rng !== undefined) {
      resolveRandomSource(options.rng);
    }
    this.buildFaceIndex();
    this._locationBuilt = true;
  }

  /** O(log n) after `buildLocation`, O(n) before it; returns `undefined` on an empty graph. */
  locate(point: Point): FaceId | undefined {
    const query = readPoint(point);
    if (this._vertexCount === 0) {
      return undefined;
    }
    if (this._locationBuilt) {
      return this.locateIndexed(query);
    }
    return this.locateNaive(query);
  }

  /** Triangulates every bounded face of a copy of this graph. */
  triangulate(): PlanarGraph {
    const result = new PlanarGraph();
    const mapping = new Map<VertexId, VertexId>();
    for (const vertex of this.vertices()) {
      mapping.set(
        vertex,
        result.addVertex(this._vertices[vertex].x, this._vertices[vertex].y),
      );
    }
    // This graph is already a valid embedding, so its edges are copied in one batch with a single
    // rebuild instead of one collision check and rebuild per edge (O(E·(V + E)) before).
    const copies: Array<[VertexId, VertexId]> = [];
    for (const base of this.activeEdgeBases()) {
      const halfEdge = this._halfEdges[base] as HalfEdgeRecord;
      const twin = this._halfEdges[halfEdge.twin] as HalfEdgeRecord;
      copies.push([
        mapping.get(halfEdge.origin) as VertexId,
        mapping.get(twin.origin) as VertexId,
      ]);
    }
    result.appendEdgesUnchecked(copies);
    this.earClipSimpleFaces(result);
    this.triangulateFaces(result);
    return result;
  }

  /**
   * O(n²): batch ear-clipping for faces that are a single simple ring with no isolated interior
   * vertices. This is the common large-polygon case and avoids a full graph rebuild per diagonal.
   */
  private earClipSimpleFaces(result: PlanarGraph): void {
    const diagonals: Array<[VertexId, VertexId]> = [];
    for (let faceIndex = 1; faceIndex < result._faces.length; faceIndex++) {
      const face = result._faces[faceIndex] as FaceRecord;
      if (face.outerCycle < 0) {
        continue;
      }
      const outer = result.cycleVertices(face.outerCycle);
      const holes = face.holes.map((rep) => result.cycleVertices(rep));
      if (holes.length > 0 || outer.length <= 3) {
        continue;
      }
      if (this.findInteriorVertex(result, outer, holes) !== null) {
        continue;
      }
      for (const [from, to] of earClip(
        outer,
        (id) => this.resultVertexPoint(result, id),
      )) {
        diagonals.push([from, to]);
      }
    }
    this.appendValidDiagonals(result, diagonals);
  }

  /**
   * O(r² + r·(V + E)) for a face ring of r vertices: ear-clips one hole-free (possibly weak) ring
   * and appends every diagonal that passes validation with a single rebuild. Returns false when no
   * diagonal was added.
   */
  private appendEarDiagonals(result: PlanarGraph, ring: VertexId[]): boolean {
    const points = ring.map((id) => this.resultVertexPoint(result, id));
    const diagonals = earClip(ring, (id) => this.resultVertexPoint(result, id)).filter(
      ([from, to]) => {
        // The midpoint must not be outside the face ring (a weak ring's ear test alone does not
        // rule out a diagonal through another face).
        const a = this.resultVertexPoint(result, from);
        const b = this.resultVertexPoint(result, to);
        return pointInPolygon([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], points) !== -1;
      },
    );
    return this.appendValidDiagonals(result, diagonals) > 0;
  }

  /**
   * O(k·(V + E + k)): validates each candidate diagonal against the current embedding and against
   * the diagonals already accepted in this batch, then inserts the accepted ones with a single
   * rebuild. A diagonal that fails validation is skipped; `triangulateFaces` finishes any face it
   * leaves open. Returns the number of diagonals added.
   */
  private appendValidDiagonals(
    result: PlanarGraph,
    diagonals: ReadonlyArray<[VertexId, VertexId]>,
  ): number {
    const accepted: Array<[VertexId, VertexId]> = [];
    const acceptedKeys = new Set<string>();
    for (const [from, to] of diagonals) {
      const key = edgeKey(from, to);
      if (from === to || result._edgeLookup.has(key) || acceptedKeys.has(key)) {
        continue;
      }
      if (!this.diagonalAllowed(result, from, to)) {
        continue;
      }
      const a = this.resultVertexPoint(result, from);
      const b = this.resultVertexPoint(result, to);
      let clear = true;
      for (const [otherFrom, otherTo] of accepted) {
        if (
          !bridgeIntersectionAllowed(
            a,
            b,
            this.resultVertexPoint(result, otherFrom),
            this.resultVertexPoint(result, otherTo),
            sharesVertex(from, to, otherFrom, otherTo),
          )
        ) {
          clear = false;
          break;
        }
      }
      if (!clear) {
        continue;
      }
      accepted.push([from, to]);
      acceptedKeys.add(key);
    }
    result.appendEdgesUnchecked(accepted);
    return accepted.length;
  }

  /**
   * O(V + E + k): appends `k` edges already known to keep the embedding planar, then rebuilds once.
   * Callers must have validated every edge (no crossings, overlaps, or duplicates).
   */
  private appendEdgesUnchecked(pairs: ReadonlyArray<[VertexId, VertexId]>): void {
    let appended = false;
    for (const [u, v] of pairs) {
      const key = edgeKey(u, v);
      if (u === v || this._edgeLookup.has(key)) {
        continue;
      }
      const base = this._halfEdges.length;
      this._halfEdges.push(
        { origin: u, twin: base + 1, next: -1, prev: -1, face: -1, active: true },
        { origin: v, twin: base, next: -1, prev: -1, face: -1, active: true },
      );
      this._halfEdgeCount += 2;
      this._edgeLookup.set(key, base);
      appended = true;
    }
    if (appended) {
      this.rebuild();
    }
  }

  /**
   * Complex faces add valid bridges and diagonals until triangular; candidates are checked against
   * the live embedding, so holes, isolated vertices, and collinear or duplicate coordinates cannot
   * introduce a crossing edge. Simple faces take the O(n²) batch ear-clipping path instead, and a face
   * that bridging has reduced to a single weak ring is ear-clipped in one batch as well.
   */
  private triangulateFaces(result: PlanarGraph): void {
    const limit =
      4 * (this._vertexCount + 1) * (this._vertexCount + 1) + 64;
    for (let step = 0; step < limit; step++) {
      let added = false;
      for (let faceIndex = 1; faceIndex < result._faces.length; faceIndex++) {
        const face = result._faces[faceIndex] as FaceRecord;
        if (face.outerCycle < 0) {
          continue;
        }
        const outer = result.cycleVertices(face.outerCycle);
        const holes = face.holes.map((rep) => result.cycleVertices(rep));
        if (holes.length > 0) {
          const bridge = this.findBridge(result, outer, holes);
          if (bridge !== null) {
            result.addEdge(bridge[0], bridge[1]);
            added = true;
            break;
          }
          continue;
        }
        const interior = this.findInteriorVertex(result, outer, holes);
        if (interior !== null) {
          const bridge = this.findInteriorBridge(result, interior, outer, holes);
          if (bridge !== null) {
            result.addEdge(bridge[0], bridge[1]);
            added = true;
            break;
          }
        }
        if (outer.length > 3 && interior === null) {
          // After bridging, the face is a single (weak) ring: ear-clip it in one batch instead of
          // searching for one diagonal and rebuilding per diagonal.
          if (this.appendEarDiagonals(result, outer)) {
            added = true;
            break;
          }
        }
        if (outer.length > 3) {
          const diagonal = this.findDiagonal(result, outer);
          if (diagonal !== null) {
            result.addEdge(diagonal[0], diagonal[1]);
            added = true;
            break;
          }
        }
      }
      if (!added) {
        return;
      }
    }
  }

  /** O(V + I · r) for I isolated vertices and r boundary vertices: an isolated vertex inside the face. */
  private findInteriorVertex(
    result: PlanarGraph,
    outer: readonly VertexId[],
    holes: readonly VertexId[][],
  ): VertexId | null {
    const boundary = new Set<VertexId>(outer);
    for (const hole of holes) {
      for (const vertex of hole) {
        boundary.add(vertex);
      }
    }
    for (const vertex of result.vertices()) {
      // Only isolated vertices can sit strictly inside a face; vertices with edges lie on some
      // boundary cycle (an outer ring or a hole of this or another face).
      if (boundary.has(vertex) || (result._outgoing[vertex]?.length ?? 0) > 0) {
        continue;
      }
      const point = this.resultVertexPoint(result, vertex);
      if (this.insideFace(result, point, outer, holes)) {
        return vertex;
      }
    }
    return null;
  }

  /** O(V^2·E): the shortest valid edge from an isolated interior vertex to the boundary. */
  private findInteriorBridge(
    result: PlanarGraph,
    interior: VertexId,
    outer: readonly VertexId[],
    holes: readonly VertexId[][],
  ): [VertexId, VertexId] | null {
    const a = this.resultVertexPoint(result, interior);
    let best: { to: VertexId; length: number } | null = null;
    const candidates = [...outer, ...holes.flat()];
    for (const to of candidates) {
      const b = this.resultVertexPoint(result, to);
      const length = distanceSquared(a, b);
      if (best !== null && length >= best.length) {
        continue;
      }
      const midpoint: XY = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
      if (!this.insideFace(result, midpoint, outer, holes)) {
        continue;
      }
      if (!this.diagonalAllowed(result, interior, to)) {
        continue;
      }
      best = { to, length };
    }
    return best === null ? null : [interior, best.to];
  }

  /** O(V^2·E): the shortest bridge that connects the outer ring to one of its holes. */
  private findBridge(
    result: PlanarGraph,
    outer: readonly VertexId[],
    holes: readonly VertexId[][],
  ): [VertexId, VertexId] | null {
    let best: { from: VertexId; to: VertexId; length: number } | null = null;
    for (const hole of holes) {
      for (const from of outer) {
        const a = this.resultVertexPoint(result, from);
        for (const to of hole) {
          const b = this.resultVertexPoint(result, to);
          if (samePoint(a, b, EPSILON)) {
            continue;
          }
          const length = distanceSquared(a, b);
          if (best !== null && length >= best.length) {
            continue;
          }
          const midpoint: XY = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
          if (!this.insideFace(result, midpoint, outer, holes)) {
            continue;
          }
          if (!this.diagonalAllowed(result, from, to)) {
            continue;
          }
          best = { from, to, length };
        }
      }
    }
    return best === null ? null : [best.from, best.to];
  }

  /** O(V^2·E): a valid diagonal of a simple (possibly weak) face boundary. */
  private findDiagonal(
    result: PlanarGraph,
    cycle: readonly VertexId[],
  ): [VertexId, VertexId] | null {
    let best: { from: VertexId; to: VertexId; length: number } | null = null;
    const count = cycle.length;
    const rings = cycle.map((id) => this.resultVertexPoint(result, id));
    for (let first = 0; first < count; first++) {
      for (let second = first + 2; second < count; second++) {
        if (first === 0 && second === count - 1) {
          continue;
        }
        const from = cycle[first] as VertexId;
        const to = cycle[second] as VertexId;
        const a = rings[first] as XY;
        const b = rings[second] as XY;
        if (samePoint(a, b, EPSILON)) {
          continue;
        }
        const length = distanceSquared(a, b);
        if (best !== null && length >= best.length) {
          continue;
        }
        const midpoint: XY = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
        // A midpoint on the boundary (within tolerance) is allowed: in a long, thin face every
        // diagonal's midpoint is that close to an edge. `diagonalAllowed` still rejects overlaps
        // and diagonals passing through a vertex.
        if (pointInPolygon(midpoint, rings) === -1) {
          continue;
        }
        if (!this.diagonalAllowed(result, from, to)) {
          continue;
        }
        best = { from, to, length };
      }
    }
    return best === null ? null : [best.from, best.to];
  }

  /** O(1): the stored coordinates of a vertex in `result`. */
  private resultVertexPoint(graph: PlanarGraph, vertex: VertexId): XY {
    const record = graph._vertices[vertex] as VertexRecord;
    return [record.x, record.y];
  }

  /** O(r) for r boundary vertices: true when a point lies strictly inside `outer` minus `holes`. */
  private insideFace(
    result: PlanarGraph,
    point: XY,
    outer: readonly VertexId[],
    holes: readonly VertexId[][],
  ): boolean {
    const outerRing = outer.map((id) => this.resultVertexPoint(result, id));
    if (pointInPolygon(point, outerRing) !== 1) {
      return false;
    }
    for (const hole of holes) {
      const ring = hole.map((id) => this.resultVertexPoint(result, id));
      if (pointInPolygon(point, ring) !== -1) {
        return false;
      }
    }
    return true;
  }

  /** O(V + E): true when the segment `from`-`to` crosses no edge and passes through no vertex. */
  private diagonalAllowed(
    result: PlanarGraph,
    from: VertexId,
    to: VertexId,
  ): boolean {
    const a = this.resultVertexPoint(result, from);
    const b = this.resultVertexPoint(result, to);
    if (samePoint(a, b, EPSILON)) {
      return false;
    }
    for (const vertex of result.vertices()) {
      if (vertex === from || vertex === to) {
        continue;
      }
      if (pointOnSegment(this.resultVertexPoint(result, vertex), a, b)) {
        return false;
      }
    }
    for (const base of result.activeEdgeBases()) {
      const halfEdge = result._halfEdges[base] as HalfEdgeRecord;
      const twin = result._halfEdges[halfEdge.twin] as HalfEdgeRecord;
      const c = this.resultVertexPoint(result, halfEdge.origin);
      const d = this.resultVertexPoint(result, twin.origin);
      if (
        !bridgeIntersectionAllowed(
          a,
          b,
          c,
          d,
          sharesVertex(from, to, halfEdge.origin, twin.origin),
        )
      ) {
        return false;
      }
    }
    return true;
  }

  /** Returns the arrangement of both graphs as a new graph; neither input is mutated. */
  overlay(other: PlanarGraph): PlanarGraph {
    if (!(other instanceof PlanarGraph)) {
      throw new TypeError("other must be a PlanarGraph");
    }
    const points = new Map<string, XY>();
    const pointKeys: string[] = [];
    const pointList: XY[] = [];
    // No absolute floor: a floor of 1 merged every vertex of a graph drawn at 1e-15 scale.
    let sceneMagnitude = 0;
    for (const vertex of this.vertices()) {
      const record = this._vertices[vertex] as VertexRecord;
      sceneMagnitude = Math.max(sceneMagnitude, Math.abs(record.x), Math.abs(record.y));
    }
    for (const vertex of other.vertices()) {
      const record = other._vertices[vertex] as VertexRecord;
      sceneMagnitude = Math.max(sceneMagnitude, Math.abs(record.x), Math.abs(record.y));
    }
    const sceneTolerance = Number.EPSILON * sceneMagnitude * 64;
    const addPoint = (point: XY): string => {
      // Intersection points computed from different segments can differ by a few ulps. Merge at a
      // magnitude-scaled tolerance; a purely absolute epsilon is too small at large coordinates and
      // produces near-coincident vertices that later make addEdge reject a valid arrangement.
      const magnitude = Math.max(Math.abs(point[0]), Math.abs(point[1]));
      const mergeTolerance = Math.max(
        sceneTolerance,
        Number.EPSILON * magnitude * 32,
      );
      for (let index = 0; index < pointList.length; index++) {
        const existing = pointList[index] as XY;
        if (
          Math.abs(existing[0] - point[0]) <= mergeTolerance &&
          Math.abs(existing[1] - point[1]) <= mergeTolerance
        ) {
          return pointKeys[index] as string;
        }
      }
      const base = coordinateKey(point);
      let key = base;
      let suffix = 1;
      while (points.has(key)) {
        key = `${base}#${suffix++}`;
      }
      points.set(key, point);
      pointKeys.push(key);
      pointList.push(point);
      return key;
    };

    for (const vertex of this.vertices()) {
      const record = this._vertices[vertex] as VertexRecord;
      addPoint([record.x, record.y]);
    }
    for (const vertex of other.vertices()) {
      const record = other._vertices[vertex] as VertexRecord;
      addPoint([record.x, record.y]);
    }

    const segments: OverlaySegment[] = [];
    const seenSegments = new Set<string>();
    const addSegment = (a: XY, b: XY): void => {
      const keyA = addPoint(a);
      const keyB = addPoint(b);
      if (keyA === keyB) {
        return;
      }
      const key = keyA < keyB ? `${keyA}|${keyB}` : `${keyB}|${keyA}`;
      if (seenSegments.has(key)) {
        return;
      }
      seenSegments.add(key);
      segments.push({ a, b });
    };
    for (const base of this.activeEdgeBases()) {
      const halfEdge = this._halfEdges[base] as HalfEdgeRecord;
      const twin = this._halfEdges[halfEdge.twin] as HalfEdgeRecord;
      const a: XY = [
        (this._vertices[halfEdge.origin] as VertexRecord).x,
        (this._vertices[halfEdge.origin] as VertexRecord).y,
      ];
      const b: XY = [
        (this._vertices[twin.origin] as VertexRecord).x,
        (this._vertices[twin.origin] as VertexRecord).y,
      ];
      addSegment(a, b);
    }
    for (const base of other.activeEdgeBases()) {
      const halfEdge = other._halfEdges[base] as HalfEdgeRecord;
      const twin = other._halfEdges[halfEdge.twin] as HalfEdgeRecord;
      const a: XY = [
        (other._vertices[halfEdge.origin] as VertexRecord).x,
        (other._vertices[halfEdge.origin] as VertexRecord).y,
      ];
      const b: XY = [
        (other._vertices[twin.origin] as VertexRecord).x,
        (other._vertices[twin.origin] as VertexRecord).y,
      ];
      addSegment(a, b);
    }

    const parameters: number[][] = segments.map(() => [0, 1]);
    const addParameter = (segment: number, value: number): void => {
      if (value < -EPSILON || value > 1 + EPSILON) {
        return;
      }
      (parameters[segment] as number[]).push(clamp01(value));
    };

    for (let i = 0; i < segments.length; i++) {
      const first = segments[i] as OverlaySegment;
      for (let j = i + 1; j < segments.length; j++) {
        const second = segments[j] as OverlaySegment;
        const intersection = segmentIntersection(
          first.a,
          first.b,
          second.a,
          second.b,
        );
        if (intersection.kind === "none") {
          continue;
        }
        if (intersection.kind === "point") {
          addParameter(i, intersection.t);
          addParameter(j, intersection.u);
        } else {
          addParameter(i, intersection.t0);
          addParameter(i, intersection.t1);
          addParameter(j, intersection.u0);
          addParameter(j, intersection.u1);
        }
      }
    }

    for (const point of points.values()) {
      for (let index = 0; index < segments.length; index++) {
        const segment = segments[index] as OverlaySegment;
        if (!pointOnSegment(point, segment.a, segment.b)) {
          continue;
        }
        const dx = segment.b[0] - segment.a[0];
        const dy = segment.b[1] - segment.a[1];
        const lengthSquared = dx * dx + dy * dy;
        // Scale-relative: an absolute epsilon here skipped every segment shorter than 1e-9, so
        // tiny edges were never split at vertices lying on them.
        const degenerate = coordinateTolerance(segment.a, segment.b);
        if (lengthSquared <= degenerate * degenerate) {
          continue;
        }
        const t =
          ((point[0] - segment.a[0]) * dx +
            (point[1] - segment.a[1]) * dy) /
          lengthSquared;
        addParameter(index, t);
      }
    }

    const edges = new Set<string>();
    for (let index = 0; index < segments.length; index++) {
      const segment = segments[index] as OverlaySegment;
      const values = (parameters[index] as number[])
        .slice()
        .sort((a, b) => a - b);
      const unique: number[] = [];
      for (const value of values) {
        const clamped = clamp01(value);
        const last = unique[unique.length - 1];
        if (last === undefined || clamped - last > EPSILON) {
          unique.push(clamped);
        }
      }
      for (let step = 0; step + 1 < unique.length; step++) {
        const t0 = unique[step] as number;
        const t1 = unique[step + 1] as number;
        const from: XY = [
          segment.a[0] + t0 * (segment.b[0] - segment.a[0]),
          segment.a[1] + t0 * (segment.b[1] - segment.a[1]),
        ];
        const to: XY = [
          segment.a[0] + t1 * (segment.b[0] - segment.a[0]),
          segment.a[1] + t1 * (segment.b[1] - segment.a[1]),
        ];
        if (samePoint(from, to, EPSILON)) {
          continue;
        }
        const keyA = addPoint(from);
        const keyB = addPoint(to);
        if (keyA === keyB) {
          continue;
        }
        edges.add(keyA < keyB ? `${keyA}|${keyB}` : `${keyB}|${keyA}`);
      }
    }

    const result = new PlanarGraph();
    const ids = new Map<string, VertexId>();
    for (const [key, point] of points) {
      ids.set(key, result.addVertex(point[0], point[1]));
    }
    for (const key of edges) {
      const [keyA, keyB] = key.split("|") as [string, string];
      const from = ids.get(keyA);
      const to = ids.get(keyB);
      if (from === undefined || to === undefined || from === to) {
        continue;
      }
      // Each edge is still collision-checked against every edge inserted so far, but the cycles are
      // rebuilt once at the end instead of after every edge.
      result.checkedInsert(from, to);
    }
    result.rebuild();
    return result;
  }

  /** O(V + E): checks the half-edge cycles, twin/next links, face cycles, and Euler's formula. */
  validate(): true | string {
    // Mark every half-edge listed in its origin's incidence list once, so the incidence check below
    // is O(1) per half-edge instead of an O(deg) list scan.
    const listed = new Uint8Array(this._halfEdges.length);
    for (let vertex = 0; vertex < this._outgoing.length; vertex++) {
      for (const halfEdge of this._outgoing[vertex] ?? []) {
        const record = this._halfEdges[halfEdge];
        if (record !== undefined && record.origin === vertex) {
          listed[halfEdge] = 1;
        }
      }
    }
    for (let index = 0; index < this._vertices.length; index++) {
      const vertex = this._vertices[index] as VertexRecord;
      if (!vertex.active) {
        continue;
      }
      if (!Number.isFinite(vertex.x) || !Number.isFinite(vertex.y)) {
        return `vertex ${index} has a non-finite coordinate`;
      }
      if (vertex.halfEdge >= 0) {
        const record = this._halfEdges[vertex.halfEdge];
        if (
          record === undefined ||
          !record.active ||
          record.origin !== index
        ) {
          return `vertex ${index} has an invalid outgoing half-edge`;
        }
      } else if ((this._outgoing[index]?.length ?? 0) > 0) {
        return `vertex ${index} is missing its outgoing half-edge`;
      }
    }

    for (let index = 0; index < this._halfEdges.length; index++) {
      const halfEdge = this._halfEdges[index] as HalfEdgeRecord;
      if (!halfEdge.active) {
        continue;
      }
      const twin = this._halfEdges[halfEdge.twin];
      if (twin === undefined || !twin.active || twin.twin !== index) {
        return `half-edge ${index} has a broken twin link`;
      }
      if (twin.origin === halfEdge.origin) {
        return `half-edge ${index} is a self-loop`;
      }
      if (!this.isActiveVertex(halfEdge.origin)) {
        return `half-edge ${index} has an inactive origin`;
      }
      const next = this._halfEdges[halfEdge.next];
      if (next === undefined || !next.active) {
        return `half-edge ${index} has a missing next link`;
      }
      if (next.prev !== index) {
        return `half-edge ${index} has an inconsistent next/prev link`;
      }
      if (next.origin !== twin.origin) {
        return `half-edge ${index} has a next half-edge that does not start at its target`;
      }
      const prev = this._halfEdges[halfEdge.prev];
      if (prev === undefined || !prev.active || prev.next !== index) {
        return `half-edge ${index} has an inconsistent prev/next link`;
      }
      if (halfEdge.face < 0 || halfEdge.face >= this._faces.length) {
        return `half-edge ${index} has an invalid face`;
      }
      if (next.face !== halfEdge.face) {
        return `half-edge ${index} and its next edge have different faces`;
      }
      if (listed[index] !== 1) {
        return `half-edge ${index} is not incident to its origin`;
      }
    }

    const visited = new Uint8Array(this._halfEdges.length);
    for (const face of this._faces) {
      for (const start of face.cycles) {
        if (
          start < 0 ||
          start >= this._halfEdges.length ||
          !this._halfEdges[start]?.active
        ) {
          return `face ${face.id} has an invalid boundary half-edge`;
        }
        let current = start;
        let guard = 0;
        do {
          const record = this._halfEdges[current];
          if (record === undefined || !record.active) {
            return `face ${face.id} has an inactive boundary half-edge`;
          }
          if (record.face !== face.id) {
            return `face ${face.id} contains a foreign half-edge`;
          }
          if (visited[current] === 1) {
            return `face ${face.id} has a repeated or corrupted cycle`;
          }
          visited[current] = 1;
          current = record.next;
          if (++guard > this._halfEdges.length + 1) {
            return `face ${face.id} has a non-terminating cycle`;
          }
        } while (current !== start);
      }
    }
    for (let index = 0; index < this._halfEdges.length; index++) {
      const halfEdge = this._halfEdges[index] as HalfEdgeRecord;
      if (halfEdge.active && visited[index] !== 1) {
        return `half-edge ${index} belongs to no face cycle`;
      }
    }

    const components = this.componentCount();
    if (
      this._vertexCount -
        this._halfEdgeCount / 2 +
        this._faces.length !==
      1 + components
    ) {
      return "Euler's formula does not hold";
    }
    return true;
  }

  private makeOuterFace(): FaceRecord {
    return {
      id: OUTER_FACE,
      outer: true,
      cycles: [],
      outerCycle: -1,
      holes: [],
      ring: [],
      holeRings: [],
      area: 0,
    };
  }

  private isActiveVertex(v: VertexId): boolean {
    return (
      Number.isInteger(v) &&
      v >= 0 &&
      v < this._vertices.length &&
      (this._vertices[v] as VertexRecord).active
    );
  }

  private isActiveHalfEdge(e: HalfEdgeId): boolean {
    return (
      Number.isInteger(e) &&
      e >= 0 &&
      e < this._halfEdges.length &&
      (this._halfEdges[e] as HalfEdgeRecord).active
    );
  }

  private assertVertex(v: VertexId): void {
    if (!this.isActiveVertex(v)) {
      throw new RangeError(`vertex ${v} is not active`);
    }
  }

  private getHalfEdge(e: HalfEdgeId): HalfEdgeRecord {
    if (!this.isActiveHalfEdge(e)) {
      throw new RangeError(`half-edge ${e} is not active`);
    }
    return this._halfEdges[e] as HalfEdgeRecord;
  }

  private *activeEdgeBases(): IterableIterator<HalfEdgeId> {
    for (let index = 0; index + 1 < this._halfEdges.length; index += 2) {
      if (
        (this._halfEdges[index] as HalfEdgeRecord).active &&
        (this._halfEdges[index + 1] as HalfEdgeRecord).active
      ) {
        yield index;
      }
    }
  }

  private deactivatePair(e: HalfEdgeId): void {
    const base = e & ~1;
    const first = this._halfEdges[base];
    const second = this._halfEdges[base + 1];
    if (first === undefined || second === undefined || !first.active) {
      return;
    }
    this._edgeLookup.delete(edgeKey(first.origin, second.origin));
    first.active = false;
    second.active = false;
    this._halfEdgeCount -= 2;
  }

  private assertEdgeClear(u: VertexId, v: VertexId, a: XY, b: XY): void {
    for (const base of this.activeEdgeBases()) {
      const halfEdge = this._halfEdges[base] as HalfEdgeRecord;
      const twin = this._halfEdges[halfEdge.twin] as HalfEdgeRecord;
      const c: XY = [
        (this._vertices[halfEdge.origin] as VertexRecord).x,
        (this._vertices[halfEdge.origin] as VertexRecord).y,
      ];
      const d: XY = [
        (this._vertices[twin.origin] as VertexRecord).x,
        (this._vertices[twin.origin] as VertexRecord).y,
      ];
      const sharesEndpoint =
        halfEdge.origin === u ||
        halfEdge.origin === v ||
        twin.origin === u ||
        twin.origin === v;
      const intersection = segmentIntersection(a, b, c, d);
      if (intersection.kind === "overlap") {
        throw new RangeError("edge overlaps an existing edge");
      }
      if (intersection.kind === "none") {
        continue;
      }
      // Sharing a DCEL vertex is always legal; do not re-test the numerically recomputed point
      // against an absolute epsilon, which is unreliable at large coordinates.
      if (sharesEndpoint) {
        continue;
      }
      const point = intersection.point;
      const atNewEndpoint =
        samePoint(point, a, EPSILON) || samePoint(point, b, EPSILON);
      const atExistingEndpoint =
        samePoint(point, c, EPSILON) || samePoint(point, d, EPSILON);
      if (!atNewEndpoint || !atExistingEndpoint) {
        throw new RangeError("edge crosses an existing edge");
      }
    }
  }

  private angleOf(e: HalfEdgeId): number {
    const halfEdge = this._halfEdges[e] as HalfEdgeRecord;
    const origin = this._vertices[halfEdge.origin] as VertexRecord;
    const target = this._vertices[
      (this._halfEdges[halfEdge.twin] as HalfEdgeRecord).origin
    ] as VertexRecord;
    return Math.atan2(target.y - origin.y, target.x - origin.x);
  }

  private rebuild(): void {
    const halfEdgeCount = this._halfEdges.length;
    const vertexCount = this._vertices.length;
    const outgoing: HalfEdgeId[][] = new Array(vertexCount);
    for (let index = 0; index < vertexCount; index++) {
      outgoing[index] = [];
    }
    for (let index = 0; index < halfEdgeCount; index++) {
      const halfEdge = this._halfEdges[index] as HalfEdgeRecord;
      if (!halfEdge.active) {
        continue;
      }
      halfEdge.next = -1;
      halfEdge.prev = -1;
      halfEdge.face = -1;
      outgoing[halfEdge.origin].push(index);
    }

    for (let vertex = 0; vertex < vertexCount; vertex++) {
      const record = this._vertices[vertex] as VertexRecord;
      const list = outgoing[vertex] as HalfEdgeId[];
      if (!record.active) {
        list.length = 0;
        continue;
      }
      list.sort(
        (a, b) => this.angleOf(a) - this.angleOf(b) || a - b,
      );
      const degree = list.length;
      if (degree === 0) {
        record.halfEdge = -1;
        continue;
      }
      record.halfEdge = list[0] as HalfEdgeId;
      for (let index = 0; index < degree; index++) {
        const outgoingEdge = list[index] as HalfEdgeId;
        const incoming = outgoingEdge ^ 1;
        const next = list[(index - 1 + degree) % degree] as HalfEdgeId;
        (this._halfEdges[incoming] as HalfEdgeRecord).next = next;
        (this._halfEdges[next] as HalfEdgeRecord).prev = incoming;
      }
    }
    this._outgoing = outgoing;

    const visited = new Uint8Array(halfEdgeCount);
    const cycles: HalfEdgeId[][] = [];
    for (let start = 0; start < halfEdgeCount; start++) {
      if (
        !(this._halfEdges[start] as HalfEdgeRecord).active ||
        visited[start] === 1
      ) {
        continue;
      }
      const cycle: HalfEdgeId[] = [];
      let current = start;
      let guard = 0;
      while (
        current >= 0 &&
        visited[current] !== 1 &&
        guard++ <= halfEdgeCount
      ) {
        visited[current] = 1;
        cycle.push(current);
        current = (this._halfEdges[current] as HalfEdgeRecord).next;
      }
      if (cycle.length > 0) {
        cycles.push(cycle);
      }
    }

    const faces: FaceRecord[] = [this.makeOuterFace()];
    const classified: Array<{
      cycle: HalfEdgeId[];
      ring: XY[];
      extent: number;
      area: number;
      tolerance: number;
    }> = [];
    for (const cycle of cycles) {
      const ring = this.ringOf(cycle);
      const extent = this.ringExtent(ring);
      const { area, error } = signedAreaWithError(ring);
      classified.push({
        cycle,
        ring,
        extent,
        area,
        // A cycle is a bounded face only when its area is positive beyond the rounding error of
        // its own shoelace sum. The bound depends only on this cycle, never on the whole graph,
        // so a small component cannot be swallowed by a far-away feature, and it does not grow
        // with the squared extent, so long thin faces are kept.
        tolerance: error,
      });
    }
    const primaries: FaceRecord[] = [];
    const primaryKeys = new Map<string, FaceRecord>();
    const primaryBoxes = new Map<FaceRecord, [number, number, number, number]>();
    const newPrimaries: FaceRecord[] = [];
    const faceKeys = new Map<FaceRecord, string>();
    for (const entry of classified) {
      if (entry.area <= entry.tolerance) {
        continue;
      }
      const face: FaceRecord = {
        id: faces.length,
        outer: false,
        cycles: [entry.cycle[0] as HalfEdgeId],
        outerCycle: entry.cycle[0] as HalfEdgeId,
        holes: [],
        ring: entry.ring,
        holeRings: [],
        area: entry.area,
      };
      faces.push(face);
      primaries.push(face);
      const key = entry.cycle.join(",");
      primaryKeys.set(key, face);
      faceKeys.set(face, key);
      primaryBoxes.set(face, ringBox(entry.ring));
      if (!this._primaryKeys.has(key)) {
        newPrimaries.push(face);
      }
      for (const halfEdge of entry.cycle) {
        (this._halfEdges[halfEdge] as HalfEdgeRecord).face = face.id;
      }
    }

    const outer = faces[OUTER_FACE] as FaceRecord;
    const holeTargets = new Map<string, string>();
    for (const entry of classified) {
      if (entry.area > entry.tolerance) {
        continue;
      }
      // The hole is located by one of its own vertices: a vertex of another component never lies
      // on this component's boundary (addEdge rejects touching), so it is strictly inside exactly
      // the faces that enclose the component. A point stepped off an edge by a fixed fraction of
      // the extent could land beyond a nearby enclosing boundary. Only when the vertex is
      // classified as on a face's boundary (its own component's faces, or a tolerance tie) is the
      // stepped-off sample consulted.
      const vertexSample = entry.ring[0] as XY;
      let offsetSample: XY | undefined;
      const encloses = (face: FaceRecord): boolean => {
        const side = pointInPolygon(vertexSample, face.ring);
        if (side !== 0) {
          return side === 1;
        }
        offsetSample ??= this.sampleLeft(entry.cycle, entry.extent);
        return pointInPolygon(offsetSample, face.ring) === 1;
      };
      const holeKey = entry.cycle.join(",");
      const smallestContaining = (
        candidates: readonly FaceRecord[],
        limit: number,
      ): FaceRecord | undefined => {
        let found: FaceRecord | undefined;
        let bestArea = limit;
        for (const face of candidates) {
          if (face.area >= bestArea) {
            continue;
          }
          const box = primaryBoxes.get(face) as [number, number, number, number];
          if (
            vertexSample[0] < box[0] ||
            vertexSample[0] > box[2] ||
            vertexSample[1] < box[1] ||
            vertexSample[1] > box[3]
          ) {
            continue;
          }
          if (encloses(face)) {
            found = face;
            bestArea = face.area;
          }
        }
        return found;
      };
      // Incremental hole assignment. A boundary cycle that is unchanged since the previous rebuild
      // keeps its previous enclosing face when that face is also unchanged, unless one of the faces
      // created by this mutation is smaller and contains it. Only cycles touched by the mutation, or
      // whose enclosing face disappeared, are located against every face. This keeps a mutation from
      // costing O(C·E) in a graph with C untouched components.
      let target: FaceRecord | undefined;
      const previous = this._holeTargets.get(holeKey);
      const previousFace =
        previous === undefined || previous === ""
          ? undefined
          : primaryKeys.get(previous);
      if (previous !== undefined && (previous === "" || previousFace !== undefined)) {
        const limit = previousFace === undefined
          ? Number.POSITIVE_INFINITY
          : previousFace.area;
        target = smallestContaining(newPrimaries, limit) ?? previousFace;
      } else {
        target = smallestContaining(newPrimaries, Number.POSITIVE_INFINITY) ??
          smallestContaining(primaries, Number.POSITIVE_INFINITY);
      }
      holeTargets.set(holeKey, target === undefined ? "" : (faceKeys.get(target) ?? ""));
      if (target !== undefined) {
        target.holes.push(entry.cycle[0] as HalfEdgeId);
        target.cycles.push(entry.cycle[0] as HalfEdgeId);
        target.holeRings.push(this.ringOf(entry.cycle));
        for (const halfEdge of entry.cycle) {
          (this._halfEdges[halfEdge] as HalfEdgeRecord).face = target.id;
        }
      } else {
        outer.cycles.push(entry.cycle[0] as HalfEdgeId);
        for (const halfEdge of entry.cycle) {
          (this._halfEdges[halfEdge] as HalfEdgeRecord).face = OUTER_FACE;
        }
      }
    }

    this._faces = faces;
    this._holeTargets = holeTargets;
    this._primaryKeys = new Set(primaryKeys.keys());
    this._invalidateLocation();

    let activeVertices = 0;
    for (const vertex of this._vertices) {
      if (vertex.active) {
        activeVertices++;
      }
    }
    this._vertexCount = activeVertices;
    let activeHalfEdges = 0;
    for (const halfEdge of this._halfEdges) {
      if (halfEdge.active) {
        activeHalfEdges++;
      }
    }
    this._halfEdgeCount = activeHalfEdges;
  }

  private ringOf(cycle: readonly HalfEdgeId[]): XY[] {
    const ring: XY[] = new Array(cycle.length);
    for (let index = 0; index < cycle.length; index++) {
      const halfEdge = this._halfEdges[cycle[index] as HalfEdgeId] as HalfEdgeRecord;
      const vertex = this._vertices[halfEdge.origin] as VertexRecord;
      ring[index] = [vertex.x, vertex.y];
    }
    return ring;
  }

  /** O(n): largest axis span of a ring, used for per-component tolerances. */
  private ringExtent(ring: readonly XY[]): number {
    let minX = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;
    for (const point of ring) {
      minX = Math.min(minX, point[0]);
      maxX = Math.max(maxX, point[0]);
      minY = Math.min(minY, point[1]);
      maxY = Math.max(maxY, point[1]);
    }
    if (!Number.isFinite(minX)) {
      return 0;
    }
    return Math.max(maxX - minX, maxY - minY);
  }

  private sampleLeft(cycle: readonly HalfEdgeId[], extent: number): XY {
    for (const halfEdge of cycle) {
      const record = this._halfEdges[halfEdge] as HalfEdgeRecord;
      const a = this._vertices[record.origin] as VertexRecord;
      const b = this._vertices[
        (this._halfEdges[record.twin] as HalfEdgeRecord).origin
      ] as VertexRecord;
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const length = Math.hypot(dx, dy);
      if (length <= coordinateTolerance([a.x, a.y], [b.x, b.y])) {
        continue;
      }
      // Step off the edge by a tiny, representable amount. Scaling by the cycle extent keeps the
      // sample inside even when the component sits very close to its enclosing boundary, while the
      // coordinate-relative term prevents the offset from vanishing at large magnitudes.
      const magnitude = Math.max(
        Math.abs(a.x),
        Math.abs(a.y),
        Math.abs(b.x),
        Math.abs(b.y),
      );
      const offset = Math.max(
        (extent > 0 ? extent : length) * 1e-9,
        Number.EPSILON * magnitude * 16,
      );
      return [
        (a.x + b.x) / 2 - (dy / length) * offset,
        (a.y + b.y) / 2 + (dx / length) * offset,
      ];
    }
    return [0, 0];
  }

  private cycleVertices(start: HalfEdgeId): VertexId[] {
    const vertices: VertexId[] = [];
    let current = start;
    let guard = 0;
    do {
      const record = this._halfEdges[current] as HalfEdgeRecord;
      vertices.push(record.origin);
      current = record.next;
      if (++guard > this._halfEdges.length + 1) {
        break;
      }
    } while (current !== start);
    return vertices;
  }

  private faceContains(face: FaceRecord, point: XY): boolean {
    if (face.ring.length < 3) {
      return false;
    }
    if (pointInPolygon(point, face.ring) === -1) {
      return false;
    }
    for (const hole of face.holeRings) {
      if (pointInPolygon(point, hole) !== -1) {
        return false;
      }
    }
    return true;
  }

  private locateNaive(point: XY): FaceId | undefined {
    if (this._vertexCount === 0) {
      return undefined;
    }
    for (let index = 1; index < this._faces.length; index++) {
      if (this.faceContains(this._faces[index] as FaceRecord, point)) {
        return index;
      }
    }
    return OUTER_FACE;
  }

  private buildFaceIndex(): void {
    const segments: OverlaySegment[] = [];
    for (const base of this.activeEdgeBases()) {
      const halfEdge = this._halfEdges[base] as HalfEdgeRecord;
      const twin = this._halfEdges[halfEdge.twin] as HalfEdgeRecord;
      const a: XY = [
        (this._vertices[halfEdge.origin] as VertexRecord).x,
        (this._vertices[halfEdge.origin] as VertexRecord).y,
      ];
      const b: XY = [
        (this._vertices[twin.origin] as VertexRecord).x,
        (this._vertices[twin.origin] as VertexRecord).y,
      ];
      segments.push({ a, b, halfEdge: base });
    }
    this._locXs = [];
    this._locSlabs = [];
    this._locRegionFace = [];
    this._locSegments = segments;
    if (segments.length === 0) {
      return;
    }
    const xSet = new Set<number>();
    let magnitude = 0;
    for (const segment of segments) {
      xSet.add(segment.a[0]);
      xSet.add(segment.b[0]);
      magnitude = Math.max(
        magnitude,
        Math.abs(segment.a[0]),
        Math.abs(segment.a[1]),
        Math.abs(segment.b[0]),
        Math.abs(segment.b[1]),
      );
    }
    this._locTolerance = Number.EPSILON * magnitude * 64;
    const xs = [...xSet].sort((a, b) => a - b);
    // One left-to-right sweep keeps the spanning edges in vertical order (O(n²) worst case
    // instead of a sort per slab). Slab boundaries are exact endpoint coordinates.
    const orders = sweepSlabOrders(segments, xs);
    for (let index = 0; index < orders.length; index++) {
      const spanning = orders[index] as number[];
      const base = this._locRegionFace.length;
      this._locRegionFace.push(OUTER_FACE);
      for (let gap = 1; gap <= spanning.length; gap++) {
        const segment = segments[spanning[gap - 1] as number] as OverlaySegment;
        this._locRegionFace.push(this.upperFace(segment));
      }
      this._locSlabs.push({
        x0: xs[index] as number,
        x1: xs[index + 1] as number,
        spanning,
        base,
      });
    }
    this._locXs = xs;
  }

  private locateIndexed(point: XY): FaceId {
    if (this._locXs.length === 0) {
      return this.locateNaive(point) ?? OUTER_FACE;
    }
    // Scale-relative tolerances: an absolute epsilon sent every query below ~1e-9 to the O(n)
    // linear scan.
    const tolerance = Math.max(
      this._locTolerance,
      Number.EPSILON * Math.max(Math.abs(point[0]), Math.abs(point[1])) * 64,
    );
    let low = 0;
    let high = this._locXs.length - 1;
    while (low <= high) {
      const middle = (low + high) >> 1;
      const value = this._locXs[middle] as number;
      if (Math.abs(value - point[0]) <= tolerance) {
        return this.locateNaive(point) ?? OUTER_FACE;
      }
      if (value < point[0]) {
        low = middle + 1;
      } else {
        high = middle - 1;
      }
    }
    if (low <= 0 || low >= this._locXs.length) {
      return OUTER_FACE;
    }
    const slab = this._locSlabs[low - 1] as LocationSlab;
    const boundary = tolerance;
    let lo = 0;
    let hi = slab.spanning.length;
    while (lo < hi) {
      const middle = (lo + hi) >> 1;
      const segment = this.segmentOf(slab.spanning[middle] as number);
      const difference = yAtX(segment.a, segment.b, point[0]) - point[1];
      if (Math.abs(difference) <= boundary) {
        return this.locateNaive(point) ?? OUTER_FACE;
      }
      if (difference < 0) {
        lo = middle + 1;
      } else {
        hi = middle;
      }
    }
    return this._locRegionFace[slab.base + lo] ?? OUTER_FACE;
  }

  private segmentOf(index: number): OverlaySegment {
    const segment = this._locSegments[index];
    if (segment === undefined) {
      throw new RangeError("location segment index is out of range");
    }
    return segment;
  }

  private upperFace(segment: OverlaySegment): FaceId {
    const halfEdgeId = segment.halfEdge;
    if (halfEdgeId === undefined) {
      return OUTER_FACE;
    }
    if (segment.b[0] - segment.a[0] > 0) {
      return (this._halfEdges[halfEdgeId] as HalfEdgeRecord).face;
    }
    const twin = (this._halfEdges[halfEdgeId] as HalfEdgeRecord).twin;
    return (this._halfEdges[twin] as HalfEdgeRecord).face;
  }

  private componentCount(): number {
    const parents = new Int32Array(this._vertices.length);
    for (let index = 0; index < parents.length; index++) {
      parents[index] = index;
    }
    const find = (value: number): number => {
      let root = value;
      while ((parents[root] as number) !== root) {
        root = parents[root] as number;
      }
      let current = value;
      while ((parents[current] as number) !== current) {
        const next = parents[current] as number;
        parents[current] = root;
        current = next;
      }
      return root;
    };
    for (const base of this.activeEdgeBases()) {
      const halfEdge = this._halfEdges[base] as HalfEdgeRecord;
      const twin = this._halfEdges[halfEdge.twin] as HalfEdgeRecord;
      const rootA = find(halfEdge.origin);
      const rootB = find(twin.origin);
      if (rootA !== rootB) {
        parents[rootA] = rootB;
      }
    }
    const roots = new Set<number>();
    for (let index = 0; index < this._vertices.length; index++) {
      if ((this._vertices[index] as VertexRecord).active) {
        roots.add(find(index));
      }
    }
    return roots.size;
  }
}
