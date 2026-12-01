import { resolveRandomSource } from "../core/index.ts";
import type { Point } from "../core/index.ts";

import {
  cross,
  distanceSquared,
  EPSILON,
  pointInPolygon,
  pointOnSegment,
  pointInTriangle,
  readPoint,
  samePoint,
  segmentIntersection,
  signedArea,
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
const COORDINATE_SCALE = 1e9;

function coordinateKey(point: XY): string {
  const x = Math.round(point[0] * COORDINATE_SCALE) || 0;
  const y = Math.round(point[1] * COORDINATE_SCALE) || 0;
  return `${x},${y}`;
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

function ringSpan(ring: VertexId[], coords: (id: VertexId) => XY): number {
  let minX = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  for (const id of ring) {
    const point = coords(id);
    minX = Math.min(minX, point[0]);
    maxX = Math.max(maxX, point[0]);
    minY = Math.min(minY, point[1]);
    maxY = Math.max(maxY, point[1]);
  }
  return Math.max(maxX - minX, maxY - minY);
}

/**
 * O(n²): ear-clipping triangulation of a simple counterclockwise ring, including weak rings that
 * contain bridge cuts. Returns the diagonals as vertex-id pairs.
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
  const extent = ringSpan(ring, coords);
  const scale = extent > 0 ? extent : 1;
  const areaTolerance = 1e-12 * scale * scale;
  let guard = 0;
  while (ring.length > 3) {
    if (guard++ > ring.length * ring.length + 16) {
      break;
    }
    const count = ring.length;
    let clipped = false;
    for (let index = 0; index < count; index++) {
      const previous = ring[(index - 1 + count) % count] as VertexId;
      const current = ring[index] as VertexId;
      const next = ring[(index + 1) % count] as VertexId;
      const a = coords(previous);
      const b = coords(current);
      const c = coords(next);
      if (cross(a, b, c) <= areaTolerance) {
        continue;
      }
      let blocked = false;
      for (let other = 0; other < count; other++) {
        if (
          other === index ||
          other === (index - 1 + count) % count ||
          other === (index + 1) % count
        ) {
          continue;
        }
        const candidate = coords(ring[other] as VertexId);
        if (
          samePoint(candidate, a, EPSILON) ||
          samePoint(candidate, b, EPSILON) ||
          samePoint(candidate, c, EPSILON)
        ) {
          continue;
        }
        if (pointInTriangle(candidate, a, b, c)) {
          blocked = true;
          break;
        }
      }
      if (blocked) {
        continue;
      }
      diagonals.push([previous, next]);
      ring.splice(index, 1);
      clipped = true;
      break;
    }
    if (clipped) {
      continue;
    }
    for (let index = 0; index < count; index++) {
      const previous = ring[(index - 1 + count) % count] as VertexId;
      const current = ring[index] as VertexId;
      const next = ring[(index + 1) % count] as VertexId;
      if (cross(coords(previous), coords(current), coords(next)) > areaTolerance) {
        diagonals.push([previous, next]);
        ring.splice(index, 1);
        clipped = true;
        break;
      }
    }
    if (!clipped) {
      break;
    }
  }
  return diagonals;
}

/** O(1): true when `a`-`b` only meets `c`-`d` at the allowed bridge endpoints. */
function bridgeIntersectionAllowed(
  a: XY,
  b: XY,
  c: XY,
  d: XY,
): boolean {
  const intersection = segmentIntersection(a, b, c, d);
  if (intersection.kind === "none") {
    return true;
  }
  if (intersection.kind === "overlap") {
    return false;
  }
  const point = intersection.point;
  const atA = samePoint(point, a, EPSILON) &&
    (samePoint(c, a, EPSILON) || samePoint(d, a, EPSILON));
  const atB = samePoint(point, b, EPSILON) &&
    (samePoint(c, b, EPSILON) || samePoint(d, b, EPSILON));
  return atA || atB;
}

/** O(n): true when the bridge `from`-`to` is internal to the face and crosses no boundary. */
function bridgeVisible(
  from: XY,
  to: XY,
  ring: readonly VertexId[],
  hole: readonly VertexId[],
  allHoles: readonly VertexId[][],
  outer: readonly VertexId[],
  coords: (id: VertexId) => XY,
): boolean {
  for (let index = 0; index < ring.length; index++) {
    const a = coords(ring[index] as VertexId);
    const b = coords(ring[(index + 1) % ring.length] as VertexId);
    if (!bridgeIntersectionAllowed(from, to, a, b)) {
      return false;
    }
  }
  for (let index = 0; index < hole.length; index++) {
    const a = coords(hole[index] as VertexId);
    const b = coords(hole[(index + 1) % hole.length] as VertexId);
    if (!bridgeIntersectionAllowed(from, to, a, b)) {
      return false;
    }
  }
  for (const other of allHoles) {
    if (other === hole) {
      continue;
    }
    for (let index = 0; index < other.length; index++) {
      const a = coords(other[index] as VertexId);
      const b = coords(other[(index + 1) % other.length] as VertexId);
      if (!bridgeIntersectionAllowed(from, to, a, b)) {
        return false;
      }
    }
  }
  const midpoint: XY = [(from[0] + to[0]) / 2, (from[1] + to[1]) / 2];
  if (pointInPolygon(midpoint, outer.map(coords)) !== 1) {
    return false;
  }
  for (const other of allHoles) {
    if (pointInPolygon(midpoint, other.map(coords)) === 1) {
      return false;
    }
  }
  return true;
}

/** O(n²): splices one hole into the outer ring along the shortest visible bridge. */
function mergeHole(
  ring: VertexId[],
  hole: VertexId[],
  allHoles: readonly VertexId[][],
  outer: readonly VertexId[],
  coords: (id: VertexId) => XY,
  bridges: Array<[VertexId, VertexId]>,
): VertexId[] {
  let best: { ringIndex: number; holeIndex: number; length: number } | null = null;
  for (let ringIndex = 0; ringIndex < ring.length; ringIndex++) {
    const from = coords(ring[ringIndex] as VertexId);
    for (let holeIndex = 0; holeIndex < hole.length; holeIndex++) {
      const to = coords(hole[holeIndex] as VertexId);
      if (samePoint(from, to, EPSILON)) {
        continue;
      }
      if (best !== null && distanceSquared(from, to) >= best.length) {
        continue;
      }
      if (!bridgeVisible(from, to, ring, hole, allHoles, outer, coords)) {
        continue;
      }
      best = {
        ringIndex,
        holeIndex,
        length: distanceSquared(from, to),
      };
    }
  }
  if (best === null) {
    return ring;
  }
  bridges.push([
    ring[best.ringIndex] as VertexId,
    hole[best.holeIndex] as VertexId,
  ]);
  return [
    ...ring.slice(0, best.ringIndex + 1),
    ...hole.slice(best.holeIndex),
    ...hole.slice(0, best.holeIndex + 1),
    ring[best.ringIndex] as VertexId,
    ...ring.slice(best.ringIndex + 1),
  ];
}

/** O(n²): triangulates one face, bridging holes before ear clipping. */
function triangulateFace(
  outer: VertexId[],
  holes: VertexId[][],
  coords: (id: VertexId) => XY,
): Array<[VertexId, VertexId]> {
  let ring = outer.slice();
  const bridges: Array<[VertexId, VertexId]> = [];
  for (const hole of holes) {
    ring = mergeHole(ring, hole, holes, outer, coords, bridges);
  }
  return [...bridges, ...earClip(ring, coords)];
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

  constructor() {
    this._faces = [this.makeOuterFace()];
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

  /** O(deg + E): removes a vertex together with every incident edge. */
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
   * O(V + E): inserts an undirected edge if its interior crosses no existing edge, does not pass
   * through another vertex, and is not a duplicate or a self-loop. Returns the `u -> v` half-edge.
   */
  addEdge(u: VertexId, v: VertexId): HalfEdgeId {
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
    this.assertEdgeClear(a, b);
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
    this.rebuild();
    return base;
  }

  /** O(E): removes the undirected edge containing half-edge `e`. */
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

  private _invalidateLocation(): void {
    this._locationBuilt = false;
    this._locXs = [];
    this._locSlabs = [];
    this._locRegionFace = [];
    this._locSegments = [];
  }

  /**
   * O(n log n) expected: builds the slab search structure. The seed is accepted for
   * reproducibility, matching the randomized trapezoidal-map interface.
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
    const coords = (id: VertexId): XY => {
      const vertex = this._vertices[id] as VertexRecord;
      return [vertex.x, vertex.y];
    };
    for (const vertex of this.vertices()) {
      mapping.set(
        vertex,
        result.addVertex(this._vertices[vertex].x, this._vertices[vertex].y),
      );
    }
    const existing = new Set<string>();
    for (const base of this.activeEdgeBases()) {
      const halfEdge = this._halfEdges[base] as HalfEdgeRecord;
      const twin = this._halfEdges[halfEdge.twin] as HalfEdgeRecord;
      const source = mapping.get(halfEdge.origin) as VertexId;
      const target = mapping.get(twin.origin) as VertexId;
      result.addEdge(source, target);
      existing.add(edgeKey(source, target));
    }
    for (let faceIndex = 1; faceIndex < this._faces.length; faceIndex++) {
      const face = this._faces[faceIndex] as FaceRecord;
      if (face.outerCycle < 0) {
        continue;
      }
      const outer = this.cycleVertices(face.outerCycle);
      const holes = face.holes.map((rep) => this.cycleVertices(rep));
      const diagonals = triangulateFace(outer, holes, coords);
      for (const [from, to] of diagonals) {
        if (from === to || samePoint(coords(from), coords(to), EPSILON)) {
          continue;
        }
        const mappedFrom = mapping.get(from) as VertexId;
        const mappedTo = mapping.get(to) as VertexId;
        const key = edgeKey(mappedFrom, mappedTo);
        if (existing.has(key)) {
          continue;
        }
        result.addEdge(mappedFrom, mappedTo);
        existing.add(key);
      }
    }
    return result;
  }

  /** Returns the arrangement of both graphs as a new graph; neither input is mutated. */
  overlay(other: PlanarGraph): PlanarGraph {
    if (!(other instanceof PlanarGraph)) {
      throw new TypeError("other must be a PlanarGraph");
    }
    const points = new Map<string, XY>();
    const addPoint = (point: XY): string => {
      const key = coordinateKey(point);
      if (!points.has(key)) {
        points.set(key, point);
      }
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
      const key = pointKey(a, b);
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
        if (lengthSquared <= EPSILON * EPSILON) {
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
      result.addEdge(from, to);
    }
    return result;
  }

  /** O(V + E): checks the half-edge cycles, twin/next links, face cycles, and Euler's formula. */
  validate(): true | string {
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
      if (!(this._outgoing[halfEdge.origin] ?? []).includes(index)) {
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

  private assertEdgeClear(a: XY, b: XY): void {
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
      const intersection = segmentIntersection(a, b, c, d);
      if (intersection.kind === "overlap") {
        throw new RangeError("edge overlaps an existing edge");
      }
      if (intersection.kind === "none") {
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

    let minX = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;
    for (const vertex of this._vertices) {
      if (!vertex.active) {
        continue;
      }
      minX = Math.min(minX, vertex.x);
      maxX = Math.max(maxX, vertex.x);
      minY = Math.min(minY, vertex.y);
      maxY = Math.max(maxY, vertex.y);
    }
    const extent = Math.max(maxX - minX, maxY - minY);
    const scale = extent > 0 ? extent : 1;
    const areaTolerance = 1e-10 * scale * scale;

    const faces: FaceRecord[] = [this.makeOuterFace()];
    const classified: Array<{ cycle: HalfEdgeId[]; area: number }> = [];
    for (const cycle of cycles) {
      const ring = this.ringOf(cycle);
      classified.push({ cycle, area: signedArea(ring) });
    }
    const primaries: FaceRecord[] = [];
    for (const entry of classified) {
      if (entry.area <= areaTolerance) {
        continue;
      }
      const face: FaceRecord = {
        id: faces.length,
        outer: false,
        cycles: [entry.cycle[0] as HalfEdgeId],
        outerCycle: entry.cycle[0] as HalfEdgeId,
        holes: [],
        ring: this.ringOf(entry.cycle),
        holeRings: [],
        area: entry.area,
      };
      faces.push(face);
      primaries.push(face);
      for (const halfEdge of entry.cycle) {
        (this._halfEdges[halfEdge] as HalfEdgeRecord).face = face.id;
      }
    }

    const outer = faces[OUTER_FACE] as FaceRecord;
    for (const entry of classified) {
      if (entry.area > areaTolerance) {
        continue;
      }
      const sample = this.sampleLeft(entry.cycle, extent);
      let target: FaceRecord | undefined;
      let bestArea = Number.POSITIVE_INFINITY;
      for (const face of primaries) {
        const classification = pointInPolygon(sample, face.ring);
        if (classification === 1 && face.area < bestArea) {
          target = face;
          bestArea = face.area;
        }
      }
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

  private sampleLeft(cycle: readonly HalfEdgeId[], extent: number): XY {
    const scale = extent > 0 ? extent : 1;
    const offset = scale * 1e-7;
    for (const halfEdge of cycle) {
      const record = this._halfEdges[halfEdge] as HalfEdgeRecord;
      const a = this._vertices[record.origin] as VertexRecord;
      const b = this._vertices[
        (this._halfEdges[record.twin] as HalfEdgeRecord).origin
      ] as VertexRecord;
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const length = Math.hypot(dx, dy);
      if (length <= EPSILON) {
        continue;
      }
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
    for (const segment of segments) {
      xSet.add(segment.a[0]);
      xSet.add(segment.b[0]);
    }
    const xs = [...xSet].sort((a, b) => a - b);
    for (let index = 0; index + 1 < xs.length; index++) {
      const x0 = xs[index] as number;
      const x1 = xs[index + 1] as number;
      const midX = (x0 + x1) / 2;
      const spanning: number[] = [];
      for (let segmentIndex = 0; segmentIndex < segments.length; segmentIndex++) {
        const segment = segments[segmentIndex] as OverlaySegment;
        const minX = Math.min(segment.a[0], segment.b[0]);
        const maxX = Math.max(segment.a[0], segment.b[0]);
        if (minX === maxX) {
          continue;
        }
        if (minX <= x0 + EPSILON && maxX >= x1 - EPSILON) {
          spanning.push(segmentIndex);
        }
      }
      spanning.sort((a, b) => {
        const first = segments[a] as OverlaySegment;
        const second = segments[b] as OverlaySegment;
        return (
          yAtX(first.a, first.b, midX) - yAtX(second.a, second.b, midX) ||
          a - b
        );
      });
      const base = this._locRegionFace.length;
      this._locRegionFace.push(OUTER_FACE);
      for (let gap = 1; gap <= spanning.length; gap++) {
        const segment = segments[spanning[gap - 1] as number] as OverlaySegment;
        this._locRegionFace.push(this.upperFace(segment));
      }
      this._locSlabs.push({ x0, x1, spanning, base });
    }
    this._locXs = xs;
  }

  private locateIndexed(point: XY): FaceId {
    if (this._locXs.length === 0) {
      return this.locateNaive(point) ?? OUTER_FACE;
    }
    let low = 0;
    let high = this._locXs.length - 1;
    while (low <= high) {
      const middle = (low + high) >> 1;
      const value = this._locXs[middle] as number;
      if (Math.abs(value - point[0]) <= EPSILON) {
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
    const boundary = EPSILON * Math.max(1, Math.abs(point[1]));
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
