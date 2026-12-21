import { PlanarGraph } from "../../pslg/index.ts";
import type { FaceId } from "../../pslg/index.ts";
import {
  cleanRing,
  coordinateTolerance,
  normalizePolygon,
  pointKey2D,
  readPoint2D,
  signedPolygonArea,
  signedRingArea,
} from "./geometry.ts";
import { orient2dSign } from "./predicates.ts";
import type {
  Point2D,
  Polygon2D,
  PolygonBooleanOperation,
  PolygonInput,
  Ring2D,
} from "./types.ts";

function isPolygonObject(value: unknown): value is Polygon2D {
  return (
    value !== null &&
    typeof value === "object" &&
    !Array.isArray(value) &&
    Array.isArray((value as { outer?: unknown }).outer)
  );
}

/** O(1): true when `point` lies on the closed segment `a`-`b`. */
function pointOnSegment(
  point: Point2D,
  a: Point2D,
  b: Point2D,
): boolean {
  const tolerance = coordinateTolerance(point[0], point[1], a[0], a[1], b[0], b[1]);
  const minX = Math.min(a[0], b[0]) - tolerance;
  const maxX = Math.max(a[0], b[0]) + tolerance;
  const minY = Math.min(a[1], b[1]) - tolerance;
  const maxY = Math.max(a[1], b[1]) + tolerance;
  if (
    point[0] < minX ||
    point[0] > maxX ||
    point[1] < minY ||
    point[1] > maxY
  ) {
    return false;
  }
  return orient2dSign(a, b, point) === 0;
}

/**
 * O(n): point-in-ring classification using exact orientation for boundary tests and a
 * crossing-number ray cast. Returns `1` inside, `0` on the boundary, `-1` outside.
 */
export function pointInRing(
  point: Point2D,
  ring: readonly Point2D[],
): -1 | 0 | 1 {
  const query = readPoint2D(point);
  if (ring.length < 3) {
    return -1;
  }
  let inside = false;
  for (let index = 0; index < ring.length; index++) {
    const a = ring[index] as Point2D;
    const b = ring[(index + 1) % ring.length] as Point2D;
    if (pointOnSegment(query, a, b)) {
      return 0;
    }
    const aboveA = a[1] > query[1];
    const aboveB = b[1] > query[1];
    if (aboveA === aboveB) {
      continue;
    }
    const crossingX =
      a[0] + ((query[1] - a[1]) * (b[0] - a[0])) / (b[1] - a[1]);
    if (crossingX > query[0]) {
      inside = !inside;
    }
  }
  return inside ? 1 : -1;
}

/**
 * O(n): point-in-polygon classification with holes. Returns `1` inside the outer ring and outside
 * every hole, `0` on any boundary, `-1` outside.
 */
export function pointInPolygon(
  point: Point2D,
  polygon: PolygonInput,
): -1 | 0 | 1 {
  const query = readPoint2D(point);
  const normalized =
    isPolygonObject(polygon)
      ? normalizePolygon(polygon)
      : normalizePolygon(polygon);
  const outerStatus = pointInRing(query, normalized.outer);
  if (outerStatus <= 0) {
    return outerStatus;
  }
  for (const hole of normalized.holes) {
    const holeStatus = pointInRing(query, hole);
    if (holeStatus === 0) {
      return 0;
    }
    if (holeStatus === 1) {
      return -1;
    }
  }
  return 1;
}

/** O(n): true when `point` lies inside or on the boundary of the polygon. */
export function polygonContainsPoint(
  point: Point2D,
  polygon: PolygonInput,
): boolean {
  return pointInPolygon(point, polygon) >= 0;
}

/**
 * O(n): total area of a polygon or array of polygons. Accepts a single ring, a ring list, a
 * `{ outer, holes }` polygon, or an array of polygons (such as the output of a boolean operation).
 */
export function polygonArea(polygon: PolygonInput | readonly Polygon2D[]): number {
  if (Array.isArray(polygon)) {
    if (polygon.length === 0) {
      return 0;
    }
    if (polygon.length > 0 && isPolygonObject(polygon[0])) {
      let total = 0;
      for (const item of polygon as readonly Polygon2D[]) {
        total += Math.abs(signedPolygonArea(normalizePolygon(item)));
      }
      return total;
    }
    if (polygon.length > 0) {
      const first = polygon[0] as unknown;
      if (
        Array.isArray(first) &&
        Array.isArray(first[0]) &&
        Array.isArray((first[0] as unknown[])[0])
      ) {
        // Array of polygons spelled as ring lists.
        let total = 0;
        for (const item of polygon as ReadonlyArray<ReadonlyArray<Point2D>>) {
          total += Math.abs(signedPolygonArea(normalizePolygon(item)));
        }
        return total;
      }
    }
    return Math.abs(
      signedPolygonArea(normalizePolygon(polygon as unknown as PolygonInput)),
    );
  }
  return Math.abs(
    signedPolygonArea(normalizePolygon(polygon as unknown as PolygonInput)),
  );
}

/** O(n): unsigned perimeter of a polygon (outer plus holes). */
export function polygonPerimeter(polygon: PolygonInput): number {
  const normalized = normalizePolygon(polygon);
  let total = 0;
  for (const ring of [normalized.outer, ...normalized.holes]) {
    for (let index = 0; index < ring.length; index++) {
      const a = ring[index] as Point2D;
      const b = ring[(index + 1) % ring.length] as Point2D;
      total += Math.hypot(b[0] - a[0], b[1] - a[1]);
    }
  }
  return total;
}

/** O(n): chooses a point strictly inside a simple polygon ring (scanline midpoint). */
function interiorPointOfRings(
  outer: readonly Point2D[],
  holes: readonly (readonly Point2D[])[] = [],
): Point2D {
  const ys = [...new Set(outer.map((point) => point[1]))].sort((a, b) => a - b);
  const allRings = [outer, ...holes];
  for (let index = 0; index + 1 < ys.length; index++) {
    const y = ((ys[index] as number) + (ys[index + 1] as number)) / 2;
    if (y === ys[index] || y === ys[index + 1]) continue;
    const intersections: number[] = [];
    for (const ring of allRings) {
      for (let edge = 0; edge < ring.length; edge++) {
        const a = ring[edge] as Point2D;
        const b = ring[(edge + 1) % ring.length] as Point2D;
        if ((a[1] > y) !== (b[1] > y)) {
          intersections.push(
            a[0] + ((y - a[1]) * (b[0] - a[0])) / (b[1] - a[1]),
          );
        }
      }
    }
    intersections.sort((a, b) => a - b);
    for (let pair = 0; pair + 1 < intersections.length; pair += 2) {
      const left = intersections[pair] as number;
      const right = intersections[pair + 1] as number;
      if (right - left <= coordinateTolerance(left, right)) continue;
      const candidate: Point2D = [(left + right) / 2, y];
      let insideOuter = pointInRing(candidate, outer) === 1;
      if (!insideOuter) continue;
      let insideHole = false;
      for (const hole of holes) {
        if (pointInRing(candidate, hole) === 1) {
          insideHole = true;
          break;
        }
      }
      if (!insideHole) {
        return candidate;
      }
    }
  }
  let sumX = 0;
  let sumY = 0;
  for (const point of outer) {
    sumX += point[0];
    sumY += point[1];
  }
  return [sumX / outer.length, sumY / outer.length];
}

/** O(n): deterministic interior sample of a normalized polygon. */
export function interiorPointOfPolygon(polygon: PolygonInput): Point2D {
  const normalized = normalizePolygon(polygon);
  return interiorPointOfRings(normalized.outer, normalized.holes);
}

function polygonToGraph(polygon: Polygon2D): PlanarGraph {
  const graph = new PlanarGraph();
  const vertexIds = new Map<string, number>();
  const edgeKeys = new Set<string>();
  const addVertex = (point: Point2D): number => {
    const key = pointKey2D(point);
    const existing = vertexIds.get(key);
    if (existing !== undefined) return existing;
    const id = graph.addVertex(point[0], point[1]);
    vertexIds.set(key, id);
    return id;
  };
  const addRing = (ring: Ring2D): void => {
    const cleaned = cleanRing(ring);
    if (cleaned.length < 3) return;
    const ids = cleaned.map(addVertex);
    for (let index = 0; index < ids.length; index++) {
      const from = ids[index] as number;
      const to = ids[(index + 1) % ids.length] as number;
      if (from === to) continue;
      const key = from < to ? `${from}:${to}` : `${to}:${from}`;
      if (edgeKeys.has(key)) continue;
      graph.addEdge(from, to);
      edgeKeys.add(key);
    }
  };
  addRing(polygon.outer);
  for (const hole of polygon.holes) {
    addRing(hole);
  }
  return graph;
}

function faceInteriorPoint(graph: PlanarGraph, face: FaceId): Point2D {
  const ring = graph.faceRing(face);
  const holes = graph.faceHoleRings(face);
  if (ring.length === 0) {
    return [0, 0];
  }
  return interiorPointOfRings(ring, holes);
}

function ringEdgesForCancellation(
  graph: PlanarGraph,
  face: FaceId,
): Array<[Point2D, Point2D]> {
  const result: Array<[Point2D, Point2D]> = [];
  const outer = graph.faceRing(face);
  const outerPositive = signedRingArea(outer) >= 0;
  const pushRing = (ring: Point2D[], positive: boolean): void => {
    const area = signedRingArea(ring);
    const oriented =
      (area >= 0) === positive ? ring : [...ring].reverse();
    for (let index = 0; index < oriented.length; index++) {
      const a = oriented[index] as Point2D;
      const b = oriented[(index + 1) % oriented.length] as Point2D;
      if (a[0] === b[0] && a[1] === b[1]) continue;
      result.push([[a[0], a[1]], [b[0], b[1]]]);
    }
  };
  pushRing(outer, outerPositive);
  for (const hole of graph.faceHoleRings(face)) {
    pushRing(hole, false);
  }
  return result;
}

function assembleRings(
  edges: Array<[Point2D, Point2D]>,
): Point2D[][] {
  const directed = new Map<
    string,
    { a: Point2D; b: Point2D; count: number }
  >();
  for (const [a, b] of edges) {
    const key = `${a[0]},${a[1]}>${b[0]},${b[1]}`;
    const reverseKey = `${b[0]},${b[1]}>${a[0]},${a[1]}`;
    const reverse = directed.get(reverseKey);
    if (reverse !== undefined) {
      reverse.count--;
      if (reverse.count === 0) {
        directed.delete(reverseKey);
      }
      continue;
    }
    const existing = directed.get(key);
    if (existing !== undefined) {
      existing.count++;
    } else {
      directed.set(key, { a, b, count: 1 });
    }
  }
  const outgoing = new Map<
    string,
    Array<{ key: string; a: Point2D; b: Point2D }>
  >();
  for (const [key, edge] of directed) {
    const startKey = `${edge.a[0]},${edge.a[1]}`;
    const list = outgoing.get(startKey) ?? [];
    for (let repeat = 0; repeat < edge.count; repeat++) {
      list.push({ key, a: edge.a, b: edge.b });
    }
    outgoing.set(startKey, list);
  }
  const rings: Point2D[][] = [];
  let remaining = 0;
  for (const edge of directed.values()) {
    remaining += edge.count;
  }
  const takeEdge = (startKey: string): { a: Point2D; b: Point2D } | null => {
    const list = outgoing.get(startKey);
    if (list === undefined || list.length === 0) return null;
    const edge = list.shift() as { key: string; a: Point2D; b: Point2D };
    if (list.length === 0) outgoing.delete(startKey);
    remaining--;
    return { a: edge.a, b: edge.b };
  };
  let guard = 0;
  while (remaining > 0 && guard < edges.length * 2 + 10) {
    guard++;
    let startKey: string | null = null;
    for (const key of outgoing.keys()) {
      startKey = key;
      break;
    }
    if (startKey === null) break;
    const first = takeEdge(startKey);
    if (first === null) continue;
    const ring: Point2D[] = [first.a];
    let currentKey = `${first.b[0]},${first.b[1]}`;
    let currentPoint = first.b;
    let closed = false;
    let steps = 0;
    while (steps <= edges.length + 1) {
      steps++;
      if (currentKey === startKey) {
        ring.push(ring[0] as Point2D);
        closed = true;
        break;
      }
      ring.push(currentPoint);
      const next = takeEdge(currentKey);
      if (next === null) {
        break;
      }
      currentPoint = next.b;
      currentKey = `${next.b[0]},${next.b[1]}`;
    }
    if (closed && ring.length >= 4) {
      rings.push(ring);
    }
  }
  return rings;
}

function buildBooleanResult(
  graph: PlanarGraph,
  operation: PolygonBooleanOperation,
  polygonA: Polygon2D,
  polygonB: Polygon2D,
): Polygon2D[] {
  if (
    graph.faceCount <= 1 ||
    graph.halfEdgeCount === 0
  ) {
    return [];
  }
  const selectedEdges: Array<[Point2D, Point2D]> = [];
  for (const face of graph.faces()) {
    if (face === graph.outerFace()) continue;
    const ring = graph.faceRing(face);
    if (ring.length < 3) continue;
    const sample = faceInteriorPoint(graph, face);
    const inA = pointInPolygon(sample, polygonA) === 1;
    const inB = pointInPolygon(sample, polygonB) === 1;
    let keep = false;
    switch (operation) {
      case "union":
        keep = inA || inB;
        break;
      case "intersection":
        keep = inA && inB;
        break;
      case "difference":
        keep = inA && !inB;
        break;
      case "xor":
        keep = inA !== inB;
        break;
      default:
        throw new TypeError(`unknown polygon boolean ${String(operation)}`);
    }
    if (keep) {
      selectedEdges.push(...ringEdgesForCancellation(graph, face));
    }
  }
  const rings = assembleRings(selectedEdges);
  const outers: Point2D[][] = [];
  const holes: Point2D[][] = [];
  const scale = Math.max(
    1,
    ...polygonA.outer.flatMap((point) => [Math.abs(point[0]), Math.abs(point[1])]),
    ...polygonB.outer.flatMap((point) => [Math.abs(point[0]), Math.abs(point[1])]),
  );
  const areaTolerance = Math.max(Number.EPSILON * scale * scale * 256, Number.MIN_VALUE);
  for (const ring of rings) {
    const signed = signedRingArea(ring);
    if (Math.abs(signed) <= areaTolerance) continue;
    if (signed > 0) {
      outers.push(ring);
    } else {
      holes.push(ring);
    }
  }
  const results: Polygon2D[] = outers.map((outer) => ({
    outer: outer.map((point) => [point[0], point[1]] as Point2D),
    holes: [],
  }));
  for (const hole of holes) {
    const reversed = [...hole].reverse();
    const sample = interiorPointOfRings(reversed);
    let bestIndex = -1;
    let bestArea = Number.POSITIVE_INFINITY;
    for (let index = 0; index < results.length; index++) {
      const candidate = results[index] as Polygon2D;
      if (pointInRing(sample, candidate.outer) < 0) continue;
      const area = signedRingArea(candidate.outer);
      if (area < bestArea) {
        bestArea = area;
        bestIndex = index;
      }
    }
    if (bestIndex >= 0) {
      (results[bestIndex] as { holes: Ring2D[] }).holes.push(
        hole.map((point) => [point[0], point[1]] as Point2D),
      );
    }
  }
  results.sort((a, b) => {
    const ax = Math.min(...a.outer.map((p) => p[0]));
    const ay = Math.min(...a.outer.map((p) => p[1]));
    const bx = Math.min(...b.outer.map((p) => p[0]));
    const by = Math.min(...b.outer.map((p) => p[1]));
    return ax - bx || ay - by;
  });
  return results;
}

/**
 * O((n + k)²): general polygon boolean through Part 16's planar-graph overlay. The input rings are
 * built into DCELs, `PlanarGraph.overlay` splits every pairwise intersection and rebuilds faces,
 * each result face is labeled by one interior sample against both inputs, and selected faces are
 * reassembled by canceling shared directed edges into outer rings and holes. `n` is input boundary
 * edges and `k` is intersections; the repository's overlay is the quadratic pairwise pass, while a
 * sweep-line overlay would improve the asymptotic bound.
 */
export function polygonBoolean(
  a: PolygonInput,
  b: PolygonInput,
  operation: PolygonBooleanOperation,
): Polygon2D[] {
  const polygonA = normalizePolygon(a, "a");
  const polygonB = normalizePolygon(b, "b");
  if (
    operation !== "union" &&
    operation !== "intersection" &&
    operation !== "difference" &&
    operation !== "xor"
  ) {
    throw new TypeError(`unknown polygon boolean ${String(operation)}`);
  }
  const graphA = polygonToGraph(polygonA);
  const graphB = polygonToGraph(polygonB);
  const overlay = graphA.overlay(graphB);
  return buildBooleanResult(overlay, operation, polygonA, polygonB);
}

/** O((n + k)²): union of two polygons or multipolygons, reassembled with holes. */
export function polygonUnion(
  a: PolygonInput,
  b: PolygonInput,
): Polygon2D[] {
  return polygonBoolean(a, b, "union");
}

/** O((n + k)²): intersection of two polygons or multipolygons. */
export function polygonIntersection(
  a: PolygonInput,
  b: PolygonInput,
): Polygon2D[] {
  return polygonBoolean(a, b, "intersection");
}

/** O((n + k)²): difference `a \ b` of two polygons or multipolygons. */
export function polygonDifference(
  a: PolygonInput,
  b: PolygonInput,
): Polygon2D[] {
  return polygonBoolean(a, b, "difference");
}

/** Alias for {@link polygonDifference}. */
export function polygonSubtract(
  a: PolygonInput,
  b: PolygonInput,
): Polygon2D[] {
  return polygonBoolean(a, b, "difference");
}

/** O((n + k)²): symmetric difference of two polygons or multipolygons. */
export function polygonXor(
  a: PolygonInput,
  b: PolygonInput,
): Polygon2D[] {
  return polygonBoolean(a, b, "xor");
}

/**
 * O(n³) worst per Part 16: triangulates a simple polygon (or polygon with holes) using the DCEL's
 * `triangulate`; returns one closed counterclockwise triangle ring per bounded face.
 */
export function triangulatePolygon(polygon: PolygonInput): Point2D[][] {
  const normalized = normalizePolygon(polygon);
  const graph = polygonToGraph(normalized);
  const triangulated = graph.triangulate();
  const triangles: Point2D[][] = [];
  for (const face of triangulated.faces()) {
    if (face === triangulated.outerFace()) continue;
    const ring = triangulated.faceRing(face);
    if (ring.length === 3) {
      const triangle: Point2D[] = [
        [ring[0]![0], ring[0]![1]],
        [ring[1]![0], ring[1]![1]],
        [ring[2]![0], ring[2]![1]],
      ];
      // Disconnected hole cycles appear as their own bounded faces in the DCEL; keep only
      // triangles whose centroid is inside the original polygon (outer minus holes).
      const centroid: Point2D = [
        ((ring[0]![0] + ring[1]![0] + ring[2]![0]) / 3),
        ((ring[0]![1] + ring[1]![1] + ring[2]![1]) / 3),
      ];
      if (pointInPolygon(centroid, normalized) === 1) {
        triangles.push(triangle);
      }
    }
  }
  return triangles;
}
