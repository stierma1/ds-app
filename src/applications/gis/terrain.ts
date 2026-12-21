import {
  ContainerBase,
  parseSerialized,
  readArray,
  readNumber,
  serializeRecord,
} from "../../core/index.ts";
import {
  buildTrapezoidalMap,
  PlanarGraph,
} from "../../pslg/index.ts";
import type { TrapezoidalMap } from "../../pslg/index.ts";
import {
  boundsIntersect2D,
  readPoint2D,
  toleranceFor,
} from "./geometry.ts";
import type {
  Bounds2D,
  ContourLine,
  ContourOptions,
  Point2D,
  SlopeAspect,
  TerrainOptions,
  TerrainSample,
  TerrainSampleInput,
  TinTriangle,
} from "./types.ts";

interface DelaunayPoint {
  readonly x: number;
  readonly y: number;
}

function readSample(input: TerrainSampleInput, index: number): TerrainSample {
  if (Array.isArray(input)) {
    if (input.length !== 3) {
      throw new TypeError(`samples[${index}] must be [x, y, z]`);
    }
    const x = input[0];
    const y = input[1];
    const z = input[2];
    if (typeof x !== "number" || !Number.isFinite(x)) {
      throw new TypeError(`samples[${index}][0] must be a finite number`);
    }
    if (typeof y !== "number" || !Number.isFinite(y)) {
      throw new TypeError(`samples[${index}][1] must be a finite number`);
    }
    if (typeof z !== "number" || !Number.isFinite(z)) {
      throw new TypeError(`samples[${index}][2] must be a finite number`);
    }
    return { x, y, z };
  }
  if (input === null || typeof input !== "object") {
    throw new TypeError(`samples[${index}] must be an object or [x, y, z]`);
  }
  const { x, y, z } = input as { x?: unknown; y?: unknown; z?: unknown };
  for (const [key, value] of [["x", x], ["y", y], ["z", z]] as const) {
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new TypeError(`samples[${index}].${key} must be a finite number`);
    }
  }
  return { x: x as number, y: y as number, z: z as number };
}

function orient(a: DelaunayPoint, b: DelaunayPoint, c: DelaunayPoint): number {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

function nonDegenerate(
  a: DelaunayPoint,
  b: DelaunayPoint,
  c: DelaunayPoint,
): boolean {
  const scale = Math.max(
    Math.hypot(b.x - a.x, b.y - a.y),
    Math.hypot(c.x - a.x, c.y - a.y),
    Math.hypot(c.x - b.x, c.y - b.y),
  );
  const area = orient(a, b, c);
  const tolerance = Math.max(
    Number.EPSILON * scale * scale * 128,
    Number.MIN_VALUE * 128,
  );
  return Math.abs(area) > tolerance;
}

function inCircumcircle(
  p: DelaunayPoint,
  a: DelaunayPoint,
  b: DelaunayPoint,
  c: DelaunayPoint,
): boolean {
  const ax = a.x - p.x;
  const ay = a.y - p.y;
  const bx = b.x - p.x;
  const by = b.y - p.y;
  const cx = c.x - p.x;
  const cy = c.y - p.y;
  const a2 = ax * ax + ay * ay;
  const b2 = bx * bx + by * by;
  const c2 = cx * cx + cy * cy;
  const det =
    a2 * (bx * cy - by * cx) -
    b2 * (ax * cy - ay * cx) +
    c2 * (ax * by - ay * bx);
  const magnitude =
    Math.abs(a2 * (bx * cy - by * cx)) +
    Math.abs(b2 * (ax * cy - ay * cx)) +
    Math.abs(c2 * (ax * by - ay * bx));
  return det > Number.EPSILON * magnitude * 256;
}

/**
 * O(n²) worst, O(n log n) expected typical: Bowyer-Watson incremental Delaunay triangulation.
 * Returns counterclockwise triples of sample indices; collinear inputs produce no triangles.
 */
function triangulateDelaunay(samples: readonly TerrainSample[]): Array<[number, number, number]> {
  const count = samples.length;
  if (count < 3) {
    return [];
  }
  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  for (const sample of samples) {
    minX = Math.min(minX, sample.x);
    minY = Math.min(minY, sample.y);
    maxX = Math.max(maxX, sample.x);
    maxY = Math.max(maxY, sample.y);
  }
  const centerX = (minX + maxX) / 2;
  const centerY = (minY + maxY) / 2;
  const extent = Math.max(maxX - minX, maxY - minY, 1);
  const points: DelaunayPoint[] = samples.map((sample) => ({
    x: sample.x,
    y: sample.y,
  }));
  const superStart = points.length;
  points.push(
    { x: centerX - 20 * extent, y: centerY - 20 * extent },
    { x: centerX + 20 * extent, y: centerY - 20 * extent },
    { x: centerX, y: centerY + 20 * extent },
  );
  let triangles: Array<[number, number, number]> = [
    [superStart, superStart + 1, superStart + 2],
  ];
  for (let index = 0; index < count; index++) {
    const point = points[index] as DelaunayPoint;
    const bad: Array<[number, number, number]> = [];
    const kept: Array<[number, number, number]> = [];
    for (const triangle of triangles) {
      const [a, b, c] = triangle;
      if (
        inCircumcircle(
          point,
          points[a] as DelaunayPoint,
          points[b] as DelaunayPoint,
          points[c] as DelaunayPoint,
        )
      ) {
        bad.push(triangle);
      } else {
        kept.push(triangle);
      }
    }
    if (bad.length === 0) {
      continue;
    }
    const boundary = new Map<string, [number, number]>();
    const addEdge = (from: number, to: number): void => {
      const key = from < to ? `${from}:${to}` : `${to}:${from}`;
      if (boundary.has(key)) {
        boundary.delete(key);
      } else {
        boundary.set(key, [from, to]);
      }
    };
    for (const [a, b, c] of bad) {
      addEdge(a, b);
      addEdge(b, c);
      addEdge(c, a);
    }
    const next = kept;
    for (const [from, to] of boundary.values()) {
      const a = points[from] as DelaunayPoint;
      const b = points[to] as DelaunayPoint;
      if (!nonDegenerate(a, b, point)) {
        continue;
      }
      if (orient(a, b, point) > 0) {
        next.push([from, to, index]);
      } else {
        next.push([to, from, index]);
      }
    }
    triangles = next;
  }
  const result: Array<[number, number, number]> = [];
  for (const [a, b, c] of triangles) {
    if (a >= superStart || b >= superStart || c >= superStart) {
      continue;
    }
    const pa = samples[a] as TerrainSample;
    const pb = samples[b] as TerrainSample;
    const pc = samples[c] as TerrainSample;
    if (!nonDegenerate(pa, pb, pc)) {
      continue;
    }
    result.push(orient(pa, pb, pc) > 0 ? [a, b, c] : [a, c, b]);
  }
  return result;
}

function triangleGradient(
  a: TerrainSample,
  b: TerrainSample,
  c: TerrainSample,
): [number, number] {
  const det = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
  if (det === 0) {
    return [0, 0];
  }
  const dzB = b.z - a.z;
  const dzC = c.z - a.z;
  const gx = (dzB * (c.y - a.y) - dzC * (b.y - a.y)) / det;
  const gy = ((b.x - a.x) * dzC - (c.x - a.x) * dzB) / det;
  return [gx, gy];
}

function triangleBounds(
  a: TerrainSample,
  b: TerrainSample,
  c: TerrainSample,
): Bounds2D {
  return {
    min: [Math.min(a.x, b.x, c.x), Math.min(a.y, b.y, c.y)],
    max: [Math.max(a.x, b.x, c.x), Math.max(a.y, b.y, c.y)],
  };
}

function barycentric(
  point: Point2D,
  a: TerrainSample,
  b: TerrainSample,
  c: TerrainSample,
): [number, number, number] | null {
  const det = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
  if (det === 0) {
    return null;
  }
  const u =
    ((b.y - c.y) * (point[0] - c.x) + (c.x - b.x) * (point[1] - c.y)) / det;
  const v =
    ((c.y - a.y) * (point[0] - c.x) + (a.x - c.x) * (point[1] - c.y)) / det;
  const w = 1 - u - v;
  const tolerance = 1e-9;
  if (u < -tolerance || v < -tolerance || w < -tolerance) {
    return null;
  }
  return [u, v, w];
}

function pointKey(point: Point2D): string {
  return `${point[0]},${point[1]}`;
}

function canonicalEdgeIntersection(
  a: TerrainSample,
  b: TerrainSample,
  level: number,
): Point2D {
  let first = a;
  let second = b;
  if (
    a.x > b.x ||
    (a.x === b.x && a.y > b.y)
  ) {
    first = b;
    second = a;
  }
  const dz = second.z - first.z;
  const t = dz === 0 ? 0 : (level - first.z) / dz;
  return [
    first.x + t * (second.x - first.x),
    first.y + t * (second.y - first.y),
  ];
}

function triangleContourSegment(
  a: TerrainSample,
  b: TerrainSample,
  c: TerrainSample,
  level: number,
): [Point2D, Point2D] | null {
  const edges: Array<[TerrainSample, TerrainSample]> = [
    [a, b],
    [b, c],
    [c, a],
  ];
  const crossings: Point2D[] = [];
  for (const [start, end] of edges) {
    const startAbove = start.z >= level;
    const endAbove = end.z >= level;
    if (startAbove === endAbove) {
      continue;
    }
    crossings.push(canonicalEdgeIntersection(start, end, level));
  }
  if (crossings.length < 2) {
    return null;
  }
  const first = crossings[0] as Point2D;
  for (let index = 1; index < crossings.length; index++) {
    const candidate = crossings[index] as Point2D;
    if (
      Math.abs(candidate[0] - first[0]) >
        toleranceFor(first[0], candidate[0]) ||
      Math.abs(candidate[1] - first[1]) >
        toleranceFor(first[1], candidate[1])
    ) {
      return [first, candidate];
    }
  }
  return null;
}

/** O(s): stitches unordered contour segments into open polylines and closed loops. */
export function linkContourSegments(
  level: number,
  segments: Array<[Point2D, Point2D]>,
): ContourLine[] {
  if (segments.length === 0) {
    return [];
  }
  const coordinates = new Map<string, Point2D>();
  const adjacency = new Map<string, string[]>();
  const segmentKeys: Array<[string, string]> = [];
  const addNeighbor = (from: string, to: string): void => {
    let list = adjacency.get(from);
    if (list === undefined) {
      list = [];
      adjacency.set(from, list);
    }
    list.push(to);
  };
  for (const [a, b] of segments) {
    const keyA = pointKey(a);
    const keyB = pointKey(b);
    if (keyA === keyB) {
      continue;
    }
    coordinates.set(keyA, a);
    coordinates.set(keyB, b);
    segmentKeys.push([keyA, keyB]);
    addNeighbor(keyA, keyB);
    addNeighbor(keyB, keyA);
  }
  const visited = new Set<string>();
  const edgeId = (a: string, b: string): string =>
    a < b ? `${a}|${b}` : `${b}|${a}`;
  const lines: ContourLine[] = [];
  const walk = (start: string): void => {
    const points: Point2D[] = [];
    let previous: string | null = null;
    let current = start;
    while (true) {
      points.push(coordinates.get(current) as Point2D);
      const neighbors = adjacency.get(current) ?? [];
      let next: string | null = null;
      for (const candidate of neighbors) {
        if (candidate === previous) {
          continue;
        }
        if (!visited.has(edgeId(current, candidate))) {
          next = candidate;
          break;
        }
      }
      if (next === null) {
        break;
      }
      visited.add(edgeId(current, next));
      previous = current;
      current = next;
      if (current === start) {
        points.push(coordinates.get(start) as Point2D);
        lines.push({ level, points, closed: true });
        return;
      }
    }
    if (points.length >= 2) {
      lines.push({
        level,
        points,
        closed:
          points.length > 2 &&
          pointKey(points[0] as Point2D) ===
            pointKey(points[points.length - 1] as Point2D),
      });
    }
  };
  const degreeOne = [...adjacency.entries()]
    .filter(([, neighbors]) => neighbors.length === 1)
    .map(([key]) => key);
  for (const key of degreeOne) {
    if (adjacency.get(key)?.every((other) => visited.has(edgeId(key, other)))) {
      continue;
    }
    walk(key);
  }
  for (const [key] of adjacency) {
    const neighbors = adjacency.get(key) ?? [];
    if (neighbors.some((other) => !visited.has(edgeId(key, other)))) {
      walk(key);
    }
  }
  return lines;
}

/**
 * Triangulated irregular network (TIN) terrain solver.
 *
 * Elevation samples are triangulated with an incremental Delaunay construction. The triangle
 * topology is stored in a Part 16 `PlanarGraph` half-edge structure; point location uses a Part 16
 * `TrapezoidalMap` built over the unique triangle edges, mapping the segments immediately above and
 * below a query point to their incident triangles. Each triangle caches its plane gradient, slope,
 * and aspect once at build time.
 *
 * Performance summary (`n` samples, `t` triangles, `e` unique edges, `r` output contour vertices):
 *
 * | Operation | Time | Notes |
 * |-----------|------|-------|
 * | `fromSamples` / constructor | O(n²) worst, O(n log n) expected for Delaunay; plus DCEL and trapezoidal build | Delaunay uses Bowyer-Watson; topology build adds edges to Part 16 |
 * | `elevationAt` / `triangleAt` | O(log e) typical after trapezoidal map; O(t) boundary fallback | Exact barycentric interpolation in the located triangle |
 * | `slopeAt` | O(log e) typical | Cached triangle plane gradient |
 * | `contours(step)` / `contourAt(level)` | O(t + r log r) typical | Marching triangles; segments stitched into polylines |
 * | `validate` | O(n + e + t) | Validates the DCEL and trapezoidal map |
 * | `serialize` / `deserialize` | O(n) / build cost | Rebuilds triangulation from the samples |
 * | Space | O(n + t) cache, O(e²) worst trapezoidal slabs | DCEL O(n + t); plane/contour edge maps O(e) |
 */
export class Terrain extends ContainerBase<TerrainSample> {
  private readonly samples: TerrainSample[];
  private graph: PlanarGraph;
  private trapezoidalMap: TrapezoidalMap;
  private readonly triangleIndexes: Array<[number, number, number]> = [];
  private readonly triangleInfos: TinTriangle[] = [];
  private readonly edgeTriangles = new Map<number, number[]>();
  private sampleBounds: Bounds2D;

  constructor(options: TerrainOptions = {}) {
    super();
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("Terrain options must be an object");
    }
    const samples: TerrainSample[] = [];
    if (options.samples !== undefined) {
      if (
        options.samples === null ||
        typeof options.samples !== "object" ||
        typeof (options.samples as { [Symbol.iterator]?: unknown })[Symbol.iterator] !==
          "function"
      ) {
        throw new TypeError("samples must be an iterable");
      }
      const seen = new Set<string>();
      let index = 0;
      for (const input of options.samples) {
        const sample = readSample(input, index++);
        const key = `${sample.x},${sample.y}`;
        if (seen.has(key)) {
          throw new RangeError(`duplicate terrain sample at ${key}`);
        }
        seen.add(key);
        samples.push(sample);
      }
    }
    this.samples = samples;
    this._size = samples.length;
    this.sampleBounds = this.computeSampleBounds();
    this.triangleIndexes = triangulateDelaunay(samples);
    this.graph = new PlanarGraph();
    const graphVertices: number[] = [];
    for (const sample of samples) {
      graphVertices.push(this.graph.addVertex(sample.x, sample.y));
    }
    const edgeHandles = new Map<string, { from: number; halfEdge: number }>();
    const halfEdgeFor = (from: number, to: number): number => {
      const key = from < to ? `${from}:${to}` : `${to}:${from}`;
      const record = edgeHandles.get(key);
      if (record === undefined) {
        throw new Error("missing TIN edge");
      }
      return record.from === from
        ? record.halfEdge
        : this.graph.twin(record.halfEdge);
    };
    const segmentIndex = new Map<string, number>();
    const segments: Array<[Point2D, Point2D]> = [];
    for (let triangleIndex = 0; triangleIndex < this.triangleIndexes.length; triangleIndex++) {
      const [ia, ib, ic] = this.triangleIndexes[triangleIndex] as [number, number, number];
      const ga = graphVertices[ia] as number;
      const gb = graphVertices[ib] as number;
      const gc = graphVertices[ic] as number;
      const triangleVertices: Array<[number, number]> = [
        [ia, ga],
        [ib, gb],
        [ic, gc],
      ];
      const pairs: Array<[[number, number], [number, number]]> = [
        [triangleVertices[0] as [number, number], triangleVertices[1] as [number, number]],
        [triangleVertices[1] as [number, number], triangleVertices[2] as [number, number]],
        [triangleVertices[2] as [number, number], triangleVertices[0] as [number, number]],
      ];
      for (const [[sampleFrom, from], [sampleTo, to]] of pairs) {
        const key = from < to ? `${from}:${to}` : `${to}:${from}`;
        if (!edgeHandles.has(key)) {
          const halfEdge = this.graph.addEdge(from, to);
          edgeHandles.set(key, { from, halfEdge });
        }
        let segment = segmentIndex.get(key);
        if (segment === undefined) {
          segment = segments.length;
          segmentIndex.set(key, segment);
          const a = samples[sampleFrom] as TerrainSample;
          const b = samples[sampleTo] as TerrainSample;
          segments.push([
            [a.x, a.y],
            [b.x, b.y],
          ]);
        }
        let list = this.edgeTriangles.get(segment);
        if (list === undefined) {
          list = [];
          this.edgeTriangles.set(segment, list);
        }
        if (!list.includes(triangleIndex)) {
          list.push(triangleIndex);
        }
      }
    }
    for (let triangleIndex = 0; triangleIndex < this.triangleIndexes.length; triangleIndex++) {
      const [ia, ib, ic] = this.triangleIndexes[triangleIndex] as [number, number, number];
      const ga = graphVertices[ia] as number;
      const gb = graphVertices[ib] as number;
      const faceId = this.graph.face(halfEdgeFor(ga, gb));
      const a = samples[ia] as TerrainSample;
      const b = samples[ib] as TerrainSample;
      const c = samples[ic] as TerrainSample;
      const gradient = triangleGradient(a, b, c);
      const magnitude = Math.hypot(gradient[0], gradient[1]);
      const slope = Math.atan(magnitude);
      let aspect = Math.atan2(-gradient[1], -gradient[0]);
      if (aspect < 0) {
        aspect += Math.PI * 2;
      }
      this.triangleInfos.push({
        index: triangleIndex,
        faceId,
        vertices: [a, b, c],
        bounds: triangleBounds(a, b, c),
        gradient,
        slope,
        aspect,
      });
    }
    this.trapezoidalMap = buildTrapezoidalMap(segments);
  }

  /** O(n): constructs a TIN from elevation samples. */
  static fromSamples(
    samples: Iterable<TerrainSampleInput>,
    options: Omit<TerrainOptions, "samples"> = {},
  ): Terrain {
    return new Terrain({ ...options, samples });
  }

  /** O(1): number of elevation samples. */
  get sampleCount(): number {
    return this.samples.length;
  }

  /** O(1): number of Delaunay triangles. */
  get triangleCount(): number {
    return this.triangleInfos.length;
  }

  /** O(1): cached triangle plane records. */
  get triangles(): readonly TinTriangle[] {
    return this.triangleInfos;
  }

  /** O(1): sample bounds. */
  get bounds(): Bounds2D {
    return {
      min: [...this.sampleBounds.min] as Point2D,
      max: [...this.sampleBounds.max] as Point2D,
    };
  }

  /** O(1): lowest sample elevation, or `undefined` when empty. */
  get minElevation(): number | undefined {
    if (this.samples.length === 0) return undefined;
    let min = Number.POSITIVE_INFINITY;
    for (const sample of this.samples) {
      if (sample.z < min) min = sample.z;
    }
    return min;
  }

  /** O(1): highest sample elevation, or `undefined` when empty. */
  get maxElevation(): number | undefined {
    if (this.samples.length === 0) return undefined;
    let max = Number.NEGATIVE_INFINITY;
    for (const sample of this.samples) {
      if (sample.z > max) max = sample.z;
    }
    return max;
  }

  /** O(1): underlying half-edge topology graph. */
  get planarGraph(): PlanarGraph {
    return this.graph;
  }

  /** O(1): underlying Part 16 trapezoidal location map. */
  get locationMap(): TrapezoidalMap {
    return this.trapezoidalMap;
  }

  /** O(n): samples in insertion order. */
  override toArray(): TerrainSample[] {
    return this.samples.map((sample) => ({ ...sample }));
  }

  /** O(n) snapshot, O(1) per step; mutations invalidate live iterators. */
  override [Symbol.iterator](): IterableIterator<TerrainSample> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(1): clears samples, triangles, half-edges, and the location map. */
  override clear(): void {
    this.samples.length = 0;
    this.triangleIndexes.length = 0;
    this.triangleInfos.length = 0;
    this.edgeTriangles.clear();
    this.graph = new PlanarGraph();
    this.trapezoidalMap = buildTrapezoidalMap([]);
    this.sampleBounds = { min: [0, 0], max: [0, 0] };
    this._size = 0;
    this.touch();
  }

  /** O(log t) typical: triangle containing a point, or `undefined` outside the TIN. */
  triangleAt(point: Point2D): TinTriangle | undefined {
    const query = readPoint2D(point);
    if (this.triangleInfos.length === 0) {
      return undefined;
    }
    if (
      !boundsIntersect2D(
        { min: query, max: query },
        this.sampleBounds,
      )
    ) {
      return undefined;
    }
    const location = this.trapezoidalMap.locate(query);
    const candidates = new Set<number>();
    for (const segment of [location.above, location.below]) {
      if (segment === undefined) {
        continue;
      }
      for (const triangle of this.edgeTriangles.get(segment) ?? []) {
        candidates.add(triangle);
      }
    }
    for (const triangleIndex of candidates) {
      const info = this.triangleInfos[triangleIndex] as TinTriangle;
      if (!boundsIntersect2D({ min: query, max: query }, info.bounds)) {
        continue;
      }
      const [a, b, c] = info.vertices;
      if (barycentric(query, a, b, c) !== null) {
        return info;
      }
    }
    for (const info of this.triangleInfos) {
      const [a, b, c] = info.vertices;
      if (barycentric(query, a, b, c) !== null) {
        return info;
      }
    }
    return undefined;
  }

  /** O(log t) typical: interpolated elevation at a point, or `undefined` outside the hull. */
  elevationAt(point: Point2D): number | undefined {
    const query = readPoint2D(point);
    const triangle = this.triangleAt(query);
    if (triangle === undefined) {
      return undefined;
    }
    const [a, b, c] = triangle.vertices;
    const weights = barycentric(query, a, b, c);
    if (weights === null) {
      return undefined;
    }
    return weights[0] * a.z + weights[1] * b.z + weights[2] * c.z;
  }

  /** O(log t) typical: cached slope/aspect data for the triangle at a point. */
  slopeAt(point: Point2D): SlopeAspect | undefined {
    const triangle = this.triangleAt(readPoint2D(point));
    if (triangle === undefined) {
      return undefined;
    }
    return {
      gradient: [triangle.gradient[0], triangle.gradient[1]],
      slope: triangle.slope,
      aspect: triangle.aspect,
      triangleIndex: triangle.index,
    };
  }

  /**
   * O(t + r log r) typical: contour polylines over the TIN. By default `interval` is treated as a
   * spacing and every multiple between the minimum and maximum sample elevation is extracted; pass
   * `{ interval: false }` to extract one exact level equal to the argument.
   */
  contours(interval: number, options: ContourOptions = {}): ContourLine[] {
    if (typeof interval !== "number" || !Number.isFinite(interval) || interval <= 0) {
      throw new RangeError("contour interval must be a positive finite number");
    }
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("contour options must be an object");
    }
    const minZ = this.minElevation;
    const maxZ = this.maxElevation;
    if (minZ === undefined || maxZ === undefined || this.triangleInfos.length === 0) {
      return [];
    }
    const useInterval = options.interval ?? true;
    let levels: number[];
    if (!useInterval) {
      levels = [interval];
    } else {
      const start = options.start ?? Math.ceil(minZ / interval) * interval;
      const end = options.end ?? maxZ;
      if (
        typeof start !== "number" ||
        typeof end !== "number" ||
        !Number.isFinite(start) ||
        !Number.isFinite(end)
      ) {
        throw new TypeError("contour start and end must be finite numbers");
      }
      levels = [];
      const tolerance = toleranceFor(minZ, maxZ, interval);
      if (end >= start - tolerance) {
        for (
          let level = start;
          level <= end + tolerance;
          level += interval
        ) {
          levels.push(level);
        }
      }
    }
    const result: ContourLine[] = [];
    for (const level of levels) {
      const segments: Array<[Point2D, Point2D]> = [];
      for (const triangle of this.triangleInfos) {
        const [a, b, c] = triangle.vertices;
        const segment = triangleContourSegment(a, b, c, level);
        if (segment !== null) {
          segments.push(segment);
        }
      }
      result.push(...linkContourSegments(level, segments));
    }
    return result;
  }

  /** O(t + r log r) typical: contour polylines at one exact elevation level. */
  contourAt(level: number): ContourLine[] {
    if (typeof level !== "number" || !Number.isFinite(level)) {
      throw new TypeError("contour level must be a finite number");
    }
    // `contours` validates positive interval; route through a direct implementation for any level.
    const segments: Array<[Point2D, Point2D]> = [];
    for (const triangle of this.triangleInfos) {
      const [a, b, c] = triangle.vertices;
      const segment = triangleContourSegment(a, b, c, level);
      if (segment !== null) {
        segments.push(segment);
      }
    }
    return linkContourSegments(level, segments);
  }

  /** O(n + e + t): validates samples, DCEL topology, triangle records, and location map. */
  override validate(): true | string {
    if (this.samples.length !== this._size) {
      return `terrain size is ${this._size} but ${this.samples.length} samples are stored`;
    }
    const graphCheck = this.graph.validate();
    if (graphCheck !== true) {
      return `planar graph: ${graphCheck}`;
    }
    const locationCheck = this.trapezoidalMap.validate();
    if (locationCheck !== true) {
      return `trapezoidal map: ${locationCheck}`;
    }
    if (this.graph.vertexCount !== this.samples.length) {
      return "planar graph vertex count does not match sample count";
    }
    if (this.graph.faceCount !== this.triangleInfos.length + 1) {
      return `planar graph has ${this.graph.faceCount} faces but ${this.triangleInfos.length} triangles`;
    }
    for (let index = 0; index < this.triangleInfos.length; index++) {
      const info = this.triangleInfos[index] as TinTriangle;
      if (info.index !== index) {
        return `triangle ${index} has a mismatched index`;
      }
      const [a, b, c] = info.vertices;
      if (!nonDegenerate(a, b, c)) {
        return `triangle ${index} is degenerate`;
      }
      if (
        !Number.isFinite(info.slope) ||
        !Number.isFinite(info.aspect) ||
        !Number.isFinite(info.gradient[0]) ||
        !Number.isFinite(info.gradient[1])
      ) {
        return `triangle ${index} has non-finite slope data`;
      }
      if (info.faceId <= 0 || info.faceId >= this.graph.faceCount) {
        return `triangle ${index} has an invalid face handle`;
      }
      const centroid: Point2D = [
        (a.x + b.x + c.x) / 3,
        (a.y + b.y + c.y) / 3,
      ];
      if (
        !boundsIntersect2D(
          { min: centroid, max: centroid },
          info.bounds,
        )
      ) {
        return `triangle ${index} bounds do not contain its centroid`;
      }
    }
    return true;
  }

  /** O(n): serializes the elevation samples; derived topology rebuilds on deserialize. */
  override serialize(): string {
    return serializeRecord("Terrain", {
      samples: this.samples.map((sample) => [sample.x, sample.y, sample.z]),
    });
  }

  /** Build cost: restores a terrain from {@link serialize}. */
  static deserialize(json: unknown): Terrain {
    const record = parseSerialized(json, "Terrain");
    const rawSamples = readArray(record, "samples");
    const samples: TerrainSample[] = [];
    for (let index = 0; index < rawSamples.length; index++) {
      const raw = rawSamples[index];
      if (!Array.isArray(raw) || raw.length !== 3) {
        throw new TypeError(`samples[${index}] must be [x, y, z]`);
      }
      samples.push({
        x: readNumber({ value: raw[0] }, "value"),
        y: readNumber({ value: raw[1] }, "value"),
        z: readNumber({ value: raw[2] }, "value"),
      });
    }
    return new Terrain({ samples });
  }

  private computeSampleBounds(): Bounds2D {
    if (this.samples.length === 0) {
      return { min: [0, 0], max: [0, 0] };
    }
    let minX = Number.POSITIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;
    for (const sample of this.samples) {
      minX = Math.min(minX, sample.x);
      minY = Math.min(minY, sample.y);
      maxX = Math.max(maxX, sample.x);
      maxY = Math.max(maxY, sample.y);
    }
    return { min: [minX, minY], max: [maxX, maxY] };
  }
}

