import { SeededRandom } from "../../core/index.ts";
import { KdTree } from "../../spatial/index.ts";
import { PlanarGraph } from "../../pslg/index.ts";
import type { FaceId } from "../../pslg/index.ts";
import {
  distance2D,
  pointKey2D,
  readPoint2D,
  readPoints2D,
} from "./geometry.ts";
import { convexHull } from "./convex-hull.ts";
import { incircleSign, orient2dSign } from "./predicates.ts";
import type {
  DelaunayOptions,
  DelaunayTriangle,
  Edge2D,
  Point2D,
  VoronoiCell,
} from "./types.ts";

interface WorkTriangle {
  readonly id: number;
  readonly v: [number, number, number];
  readonly nb: [number, number, number];
  alive: boolean;
  children: WorkTriangle[];
}

function edgeKey(u: number, v: number): string {
  return u < v ? `${u}:${v}` : `${v}:${u}`;
}

function pointInTriangle(
  triangle: WorkTriangle,
  points: readonly Point2D[],
  point: Point2D,
): boolean {
  const [a, b, c] = triangle.v;
  return (
    orient2dSign(points[a] as Point2D, points[b] as Point2D, point) >= 0 &&
    orient2dSign(points[b] as Point2D, points[c] as Point2D, point) >= 0 &&
    orient2dSign(points[c] as Point2D, points[a] as Point2D, point) >= 0
  );
}

function triangleContainsStrict(
  a: Point2D,
  b: Point2D,
  c: Point2D,
  point: Point2D,
): boolean {
  return (
    orient2dSign(a, b, point) > 0 &&
    orient2dSign(b, c, point) > 0 &&
    orient2dSign(c, a, point) > 0
  );
}

function circumcircleOf(
  a: Point2D,
  b: Point2D,
  c: Point2D,
): { center: Point2D; radius: number } {
  const ax = a[0];
  const ay = a[1];
  const bx = b[0];
  const by = b[1];
  const cx = c[0];
  const cy = c[1];
  const d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
  if (d === 0) {
    const centerX = (ax + bx + cx) / 3;
    const centerY = (ay + by + cy) / 3;
    return {
      center: [centerX, centerY],
      radius: Math.max(distance2D(a, [centerX, centerY]), 0),
    };
  }
  const a2 = ax * ax + ay * ay;
  const b2 = bx * bx + by * by;
  const c2 = cx * cx + cy * cy;
  const ux =
    (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d;
  const uy =
    (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d;
  return {
    center: [ux, uy],
    radius: distance2D([ux, uy], a),
  };
}

interface EdgeInfo {
  readonly triangles: number[];
}

interface InternalConstruction {
  readonly triangles: Array<{
    readonly vertices: [number, number, number];
    readonly circumcenter: Point2D;
  }>;
  readonly hullIndices: number[];
}

/**
 * Randomized incremental Bowyer-Watson construction.
 *
 * The location history DAG makes point location expected O(log n): every deleted triangle keeps a
 * child pointer to the triangles that replaced it, and a query walks a containing child until it
 * reaches a live leaf. The cavity is the connected set of live triangles whose circumcircle
 * contains the new point (degree in the current triangulation, expected O(1)); its boundary is
 * retriangulated as a fan to the new point and the adjacency arrays are patched locally. Exact
 * `incircle`/`orient2d` signs keep cocircular and collinear points consistent. Overall expected
 * O(n log n) for randomized insertion order; the worst case is O(n²).
 */
function buildDelaunay(sites: readonly Point2D[], seed: number): InternalConstruction {
  const siteCount = sites.length;
  if (siteCount < 3) {
    return { triangles: [], hullIndices: uniqueHullIndices(sites) };
  }
  const hullPoints = convexHull(sites);
  if (hullPoints.length < 3) {
    return { triangles: [], hullIndices: uniqueHullIndices(sites) };
  }
  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  for (const site of sites) {
    minX = Math.min(minX, site[0]);
    minY = Math.min(minY, site[1]);
    maxX = Math.max(maxX, site[0]);
    maxY = Math.max(maxY, site[1]);
  }
  const centerX = (minX + maxX) / 2;
  const centerY = (minY + maxY) / 2;
  const extent = Math.max(maxX - minX, maxY - minY, 1);
  const points: Point2D[] = sites.map((site) => [site[0], site[1]]);
  const superStart = points.length;
  points.push(
    [centerX - 1e4 * extent, centerY - 1e4 * extent],
    [centerX + 1e4 * extent, centerY - 1e4 * extent],
    [centerX, centerY + 1e4 * extent],
  );
  const triangles: WorkTriangle[] = [];
  let nextTriangleId = 0;
  const createTriangle = (
    a: number,
    b: number,
    c: number,
  ): WorkTriangle => {
    let va = a;
    let vb = b;
    let vc = c;
    if (
      orient2dSign(
        points[va] as Point2D,
        points[vb] as Point2D,
        points[vc] as Point2D,
      ) < 0
    ) {
      const swap = vb;
      vb = vc;
      vc = swap;
    }
    const triangle: WorkTriangle = {
      id: nextTriangleId++,
      v: [va, vb, vc],
      nb: [-1, -1, -1],
      alive: true,
      children: [],
    };
    triangles.push(triangle);
    return triangle;
  };
  const root = createTriangle(superStart, superStart + 1, superStart + 2);
  const random = new SeededRandom(seed);
  const insertionOrder = Array.from({ length: siteCount }, (_, index) => index);
  for (let index = siteCount - 1; index > 0; index--) {
    const swapIndex = Math.floor(random.next() * (index + 1));
    const temporary = insertionOrder[index] as number;
    insertionOrder[index] = insertionOrder[swapIndex] as number;
    insertionOrder[swapIndex] = temporary;
  }

  const link = (a: WorkTriangle, aEdge: number, b: WorkTriangle, bEdge: number): void => {
    a.nb[aEdge] = b.id;
    b.nb[bEdge] = a.id;
  };
  const triangleById = (id: number): WorkTriangle => triangles[id] as WorkTriangle;

  for (const siteIndex of insertionOrder) {
    const point = points[siteIndex] as Point2D;
    // Walk the history DAG to a live leaf containing the point.
    let node: WorkTriangle = root;
    let guard = 0;
    while (node.children.length > 0 && guard <= siteCount + 2) {
      let next: WorkTriangle | null = null;
      for (const child of node.children) {
        if (pointInTriangle(child, points, point)) {
          next = child;
          break;
        }
      }
      if (next === null) {
        // Numerical boundary: pick the child whose circumcircle contains the point.
        for (const child of node.children) {
          const [a, b, c] = child.v;
          if (
            incircleSign(
              points[a] as Point2D,
              points[b] as Point2D,
              points[c] as Point2D,
              point,
            ) >= 0
          ) {
            next = child;
            break;
          }
        }
      }
      if (next === null) {
        break;
      }
      node = next;
      guard++;
    }
    let seedTriangle: WorkTriangle | null = node.alive
      ? node
      : null;
    if (seedTriangle === null) {
      for (const candidate of triangles) {
        if (candidate.alive && pointInTriangle(candidate, points, point)) {
          seedTriangle = candidate;
          break;
        }
      }
    }
    if (seedTriangle === null) {
      // Point fell exactly on a shared edge/vertex boundary; include any visible leaf.
      for (const candidate of triangles) {
        if (!candidate.alive) continue;
        const [a, b, c] = candidate.v;
        if (
          incircleSign(
            points[a] as Point2D,
            points[b] as Point2D,
            points[c] as Point2D,
            point,
          ) > 0
        ) {
          seedTriangle = candidate;
          break;
        }
      }
    }
    if (seedTriangle === null) {
      continue;
    }
    const bad = new Set<number>();
    const queue: WorkTriangle[] = [seedTriangle];
    const seedVertices = seedTriangle.v;
    if (
      !triangleContainsStrict(
        points[seedVertices[0]] as Point2D,
        points[seedVertices[1]] as Point2D,
        points[seedVertices[2]] as Point2D,
        point,
      ) &&
      incircleSign(
        points[seedVertices[0]] as Point2D,
        points[seedVertices[1]] as Point2D,
        points[seedVertices[2]] as Point2D,
        point,
      ) <= 0
    ) {
      // Not in the open circumcircle; retain the containing triangle only if the point is on its
      // boundary, otherwise skip this point (it is numerically coincident).
      if (!pointInTriangle(seedTriangle, points, point)) {
        continue;
      }
    }
    bad.add(seedTriangle.id);
    while (queue.length > 0) {
      const current = queue.pop() as WorkTriangle;
      for (let edge = 0; edge < 3; edge++) {
        const neighborId = current.nb[edge];
        if (neighborId < 0 || bad.has(neighborId)) continue;
        const neighbor = triangleById(neighborId);
        if (!neighbor.alive) continue;
        const [a, b, c] = neighbor.v;
        if (
          incircleSign(
            points[a] as Point2D,
            points[b] as Point2D,
            points[c] as Point2D,
            point,
          ) > 0
        ) {
          bad.add(neighborId);
          queue.push(neighbor);
        }
      }
    }
    interface BoundaryEdge {
      readonly u: number;
      readonly v: number;
      readonly owner: WorkTriangle;
      readonly outside: number;
    }
    const boundary: BoundaryEdge[] = [];
    for (const badId of bad) {
      const triangle = triangleById(badId);
      const [a, b, c] = triangle.v;
      for (let edge = 0; edge < 3; edge++) {
        const neighborId = triangle.nb[edge];
        if (neighborId >= 0 && bad.has(neighborId)) {
          continue;
        }
        let u: number;
        let v: number;
        if (edge === 0) {
          u = b;
          v = c;
        } else if (edge === 1) {
          u = c;
          v = a;
        } else {
          u = a;
          v = b;
        }
        boundary.push({ u, v, owner: triangle, outside: neighborId });
      }
    }
    const newTriangles: WorkTriangle[] = [];
    const radialEdges = new Map<string, { triangle: WorkTriangle; edge: number }>();
    const created: Array<{
      triangle: WorkTriangle;
      boundaryEdge: BoundaryEdge;
    }> = [];
    for (const boundaryEdge of boundary) {
      const pu = points[boundaryEdge.u] as Point2D;
      const pv = points[boundaryEdge.v] as Point2D;
      const turn = orient2dSign(pu, pv, point);
      if (turn === 0) {
        continue;
      }
      // Keep the new apex at slot 2 so slot 2 is always the boundary edge opposite the apex.
      const triangle =
        turn > 0
          ? createTriangle(boundaryEdge.u, boundaryEdge.v, siteIndex)
          : createTriangle(boundaryEdge.v, boundaryEdge.u, siteIndex);
      newTriangles.push(triangle);
      created.push({ triangle, boundaryEdge });
      if (boundaryEdge.outside >= 0) {
        const outside = triangleById(boundaryEdge.outside);
        const slot = outside.nb.indexOf(boundaryEdge.owner.id);
        if (slot >= 0) {
          outside.nb[slot] = triangle.id;
          triangle.nb[2] = outside.id;
        }
      }
    }
    // Link radial edges shared by two new triangles.
    for (const { triangle } of created) {
      const [a, b, c] = triangle.v;
      const edgeEndpoints: Array<[number, number]> = [
        [b, c],
        [c, a],
        [a, b],
      ];
      for (let edge = 0; edge < 3; edge++) {
        const [u, v] = edgeEndpoints[edge] as [number, number];
        const key = edgeKey(u, v);
        const existing = radialEdges.get(key);
        if (existing !== undefined) {
          link(triangle, edge, existing.triangle, existing.edge);
        } else {
          radialEdges.set(key, { triangle, edge });
        }
      }
    }
    if (newTriangles.length === 0) {
      continue;
    }
    for (const badId of bad) {
      const triangle = triangleById(badId);
      triangle.alive = false;
      triangle.children = newTriangles;
    }
  }

  const result: Array<{
    vertices: [number, number, number];
    circumcenter: Point2D;
  }> = [];
  for (const triangle of triangles) {
    if (!triangle.alive) continue;
    const [a, b, c] = triangle.v;
    if (a >= siteCount || b >= siteCount || c >= siteCount) continue;
    const pa = sites[a] as Point2D;
    const pb = sites[b] as Point2D;
    const pc = sites[c] as Point2D;
    if (orient2dSign(pa, pb, pc) <= 0) continue;
    result.push({
      vertices: [a, b, c],
      circumcenter: circumcircleOf(pa, pb, pc).center,
    });
  }
  return { triangles: result, hullIndices: uniqueHullIndices(sites) };
}

function uniqueHullIndices(sites: readonly Point2D[]): number[] {
  const hull = convexHull(sites);
  const indexMap = new Map<string, number>();
  for (let index = 0; index < sites.length; index++) {
    const key = pointKey2D(sites[index] as Point2D);
    if (!indexMap.has(key)) {
      indexMap.set(key, index);
    }
  }
  const result: number[] = [];
  for (const point of hull) {
    const index = indexMap.get(pointKey2D(point));
    if (index !== undefined) {
      result.push(index);
    }
  }
  return result;
}

interface Rect {
  readonly minX: number;
  readonly minY: number;
  readonly maxX: number;
  readonly maxY: number;
}

function perimeterParameter(point: Point2D, rect: Rect): number {
  const width = rect.maxX - rect.minX;
  const height = rect.maxY - rect.minY;
  const tolerance = Math.max(1, width, height) * 1e-9;
  if (Math.abs(point[1] - rect.minY) <= tolerance) {
    return point[0] - rect.minX;
  }
  if (Math.abs(point[0] - rect.maxX) <= tolerance) {
    return width + (point[1] - rect.minY);
  }
  if (Math.abs(point[1] - rect.maxY) <= tolerance) {
    return width + height + (rect.maxX - point[0]);
  }
  if (Math.abs(point[0] - rect.minX) <= tolerance) {
    return 2 * width + height + (rect.maxY - point[1]);
  }
  return 0;
}

function rayExitPoint(
  origin: Point2D,
  direction: Point2D,
  rect: Rect,
): Point2D {
  let bestT = Number.POSITIVE_INFINITY;
  if (direction[0] > 1e-15) {
    bestT = Math.min(bestT, (rect.maxX - origin[0]) / direction[0]);
  } else if (direction[0] < -1e-15) {
    bestT = Math.min(bestT, (rect.minX - origin[0]) / direction[0]);
  }
  if (direction[1] > 1e-15) {
    bestT = Math.min(bestT, (rect.maxY - origin[1]) / direction[1]);
  } else if (direction[1] < -1e-15) {
    bestT = Math.min(bestT, (rect.minY - origin[1]) / direction[1]);
  }
  if (!Number.isFinite(bestT)) {
    return [origin[0], origin[1]];
  }
  return [
    origin[0] + direction[0] * bestT,
    origin[1] + direction[1] * bestT,
  ];
}

function intersectLineWithRect(
  direction: Point2D,
  offset: number,
  rect: Rect,
): [Point2D, Point2D] {
  // Line is dot(direction, p) = offset for a unit direction.
  const candidates: Point2D[] = [];
  const pushUnique = (point: Point2D): void => {
    const scale = Math.max(1, Math.abs(point[0]), Math.abs(point[1]));
    const tolerance = scale * 1e-9;
    for (const existing of candidates) {
      if (
        Math.abs(existing[0] - point[0]) <= tolerance &&
        Math.abs(existing[1] - point[1]) <= tolerance
      ) {
        return;
      }
    }
    candidates.push(point);
  };
  const ux = direction[0];
  const uy = direction[1];
  if (Math.abs(uy) > 1e-15) {
    for (const x of [rect.minX, rect.maxX]) {
      const y = (offset - ux * x) / uy;
      if (y >= rect.minY - 1e-9 && y <= rect.maxY + 1e-9) {
        pushUnique([x, y]);
      }
    }
  }
  if (Math.abs(ux) > 1e-15) {
    for (const y of [rect.minY, rect.maxY]) {
      const x = (offset - uy * y) / ux;
      if (x >= rect.minX - 1e-9 && x <= rect.maxX + 1e-9) {
        pushUnique([x, y]);
      }
    }
  }
  if (candidates.length < 2) {
    return [
      [rect.minX, rect.minY],
      [rect.maxX, rect.maxY],
    ];
  }
  const v: Point2D = [-uy, ux];
  candidates.sort(
    (a, b) =>
      (v[0] * a[0] + v[1] * a[1]) - (v[0] * b[0] + v[1] * b[1]),
  );
  return [candidates[0] as Point2D, candidates[candidates.length - 1] as Point2D];
}

/**
 * Voronoi diagram as the dual of a Delaunay triangulation, materialized as a Part 16
 * `PlanarGraph`. Finite vertices are triangle circumcenters; unbounded dual rays are clipped to a
 * rectangle that encloses all sites and circumcenters, and consecutive clipped rays are joined
 * along the rectangle boundary. Each site owns one bounded face (plus the outer face), so
 * `faceCount` is `sites + 1`. Nearest-site queries use a Part 15 `KdTree` built once in
 * O(n log n); point location uses the planar graph's slab index.
 */
export class VoronoiDiagram {
  readonly sites: Point2D[];
  readonly cells: VoronoiCell[];
  /** Underlying Part 16 planar graph of the clipped Voronoi subdivision. */
  readonly graph: PlanarGraph;
  private readonly siteFaces = new Map<number, FaceId>();
  private readonly faceSites = new Map<FaceId, number>();
  private readonly index: KdTree<number>;
  private locationReady = false;
  private readonly addedEdges = new Set<string>();

  private addEdgeSafe(u: number, v: number): void {
    if (u === v) return;
    const key = u < v ? `${u}:${v}` : `${v}:${u}`;
    if (this.addedEdges.has(key)) return;
    this.addedEdges.add(key);
    this.graph.addEdge(u, v);
  }

  constructor(
    sites: readonly Point2D[],
    triangles: readonly DelaunayTriangle[],
    hullIndices: readonly number[],
  ) {
    this.sites = sites.map((site) => [site[0], site[1]]);
    this.index = new KdTree<number>({ dimensions: 2 });
    for (let index = 0; index < this.sites.length; index++) {
      this.index.insert(this.sites[index] as Point2D, index);
    }
    this.graph = new PlanarGraph();
    if (this.sites.length === 0) {
      this.cells = [];
      return;
    }
    if (this.sites.length === 1) {
      const site = this.sites[0] as Point2D;
      const delta = 1;
      const ids = [
        this.graph.addVertex(site[0] - delta, site[1] - delta),
        this.graph.addVertex(site[0] + delta, site[1] - delta),
        this.graph.addVertex(site[0] + delta, site[1] + delta),
        this.graph.addVertex(site[0] - delta, site[1] + delta),
      ];
      for (let i = 0; i < 4; i++) {
        this.addEdgeSafe(ids[i] as number, ids[(i + 1) % 4] as number);
      }
      this.graph.buildLocation();
      this.setSiteFace(0);
      this.cells = [
        { siteIndex: 0, site, neighbors: [], face: this.siteFaces.get(0) },
      ];
      this.locationReady = true;
      return;
    }
    if (hullIndices.length < 3 || triangles.length === 0) {
      this.buildCollinear(hullIndices);
      const neighbors = new Map<number, number[]>();
      for (let i = 0; i < this.sites.length; i++) {
        neighbors.set(i, []);
      }
      this.cells = this.sites.map((site, siteIndex) => ({
        siteIndex,
        site: [site[0], site[1]],
        neighbors: neighbors.get(siteIndex) ?? [],
        face: this.siteFaces.get(siteIndex),
      }));
      return;
    }
    this.buildNonDegenerate(triangles, hullIndices);
    const neighbors = new Map<number, Set<number>>();
    for (let i = 0; i < this.sites.length; i++) {
      neighbors.set(i, new Set());
    }
    for (const triangle of triangles) {
      const [a, b, c] = triangle.vertices;
      for (const [u, v] of [
        [a, b],
        [b, c],
        [c, a],
      ] as Array<[number, number]>) {
        neighbors.get(u)?.add(v);
        neighbors.get(v)?.add(u);
      }
    }
    this.cells = this.sites.map((site, siteIndex) => ({
      siteIndex,
      site: [site[0], site[1]],
      neighbors: [...(neighbors.get(siteIndex) ?? [])].sort((a, b) => a - b),
      face: this.siteFaces.get(siteIndex),
    }));
  }

  /** O(1): number of Voronoi faces including the outer face. */
  get faceCount(): number {
    return this.graph.faceCount;
  }

  /** O(1): number of sites. */
  get size(): number {
    return this.sites.length;
  }

  /** Part 16 planar graph holding the clipped Voronoi subdivision. */
  get planarGraph(): PlanarGraph {
    return this.graph;
  }

  /** Alias for {@link planarGraph}. */
  get graphRef(): PlanarGraph {
    return this.graph;
  }

  /** O(h): cell polygon of a site from the planar graph face, closed, counterclockwise. */
  cellPolygon(siteIndex: number): Point2D[] {
    const face = this.siteFaces.get(siteIndex);
    if (face === undefined) {
      return [];
    }
    return this.graph.faceRing(face).map((point) => [point[0], point[1]] as Point2D);
  }

  /** O(1): cell record for a site index. */
  cell(siteIndex: number): VoronoiCell | undefined {
    return this.cells[siteIndex];
  }

  /** O(log n) typical after the lazy location build: face id of the Voronoi cell containing a point. */
  faceAt(point: Point2D): FaceId | undefined {
    const query = readPoint2D(point);
    this.ensureLocation();
    const face = this.graph.locate(query);
    if (face === undefined) {
      return undefined;
    }
    return this.faceSites.has(face) ? face : undefined;
  }

  /** O(log n) typical: site index whose Voronoi cell contains `point`, or nearest site outside. */
  siteIndexAt(point: Point2D): number | undefined {
    const query = readPoint2D(point);
    this.ensureLocation();
    const face = this.graph.locate(query);
    if (face !== undefined) {
      const site = this.faceSites.get(face);
      if (site !== undefined) {
        return site;
      }
    }
    return this.nearestSiteIndex(query);
  }

  /**
   * O(log n) expected: exact nearest site index via the Part 15 kd-tree, with insertion-order ties.
   * The Voronoi cell boundary is consistent with this result.
   */
  nearestSiteIndex(point: Point2D): number | undefined {
    const query = readPoint2D(point);
    const result = this.index.nearest(query, 1)[0];
    return result?.value;
  }

  /** O(log n) expected: nearest site coordinates. */
  nearestSite(point: Point2D): Point2D | undefined {
    const index = this.nearestSiteIndex(point);
    if (index === undefined) return undefined;
    const site = this.sites[index] as Point2D;
    return [site[0], site[1]];
  }

  /** O((log n + k) log n) expected: k nearest sites sorted by distance. */
  nearestSites(
    point: Point2D,
    k = 1,
  ): Array<{ index: number; site: Point2D; distance: number; distanceSquared: number }> {
    const query = readPoint2D(point);
    if (!Number.isInteger(k)) {
      throw new TypeError("k must be an integer");
    }
    if (k < 0) {
      throw new RangeError("k must be non-negative");
    }
    if (k === 0) {
      return [];
    }
    return this.index.nearest(query, k).map((result) => {
      const site = this.sites[result.value] as Point2D;
      return {
        index: result.value,
        site: [site[0], site[1]],
        distance: result.distance,
        distanceSquared: result.distance * result.distance,
      };
    });
  }

  /** O(n + E) plus graph location validation: checks the clipped Voronoi subdivision. */
  validate(): true | string {
    const graphCheck = this.graph.validate();
    if (graphCheck !== true) {
      return `voronoi graph: ${graphCheck}`;
    }
    if (this.sites.length > 0) {
      const expectedFaces = this.sites.length + 1;
      if (this.graph.faceCount !== expectedFaces) {
        return `voronoi face count ${this.graph.faceCount} does not match ${expectedFaces}`;
      }
      this.ensureLocation();
      for (let siteIndex = 0; siteIndex < this.sites.length; siteIndex++) {
        const face = this.graph.locate(this.sites[siteIndex] as Point2D);
        if (face === undefined || face === this.graph.outerFace()) {
          return `site ${siteIndex} is not located in a bounded Voronoi cell`;
        }
        const mapped = this.faceSites.get(face);
        if (mapped !== siteIndex) {
          return `site ${siteIndex} maps to face ${face} owned by site ${String(mapped)}`;
        }
      }
    }
    return true;
  }

  private ensureLocation(): void {
    if (!this.locationReady) {
      this.graph.buildLocation();
      this.locationReady = true;
      for (let siteIndex = 0; siteIndex < this.sites.length; siteIndex++) {
        const face = this.graph.locate(this.sites[siteIndex] as Point2D);
        if (face !== undefined && face !== this.graph.outerFace()) {
          if (!this.faceSites.has(face)) {
            this.faceSites.set(face, siteIndex);
            this.siteFaces.set(siteIndex, face);
          }
        }
      }
    }
  }

  private setSiteFace(siteIndex: number): void {
    const face = this.graph.locate(this.sites[siteIndex] as Point2D);
    if (face !== undefined && face !== this.graph.outerFace()) {
      this.faceSites.set(face, siteIndex);
      this.siteFaces.set(siteIndex, face);
    }
  }

  private buildNonDegenerate(
    triangles: readonly DelaunayTriangle[],
    hullIndices: readonly number[],
  ): void {
    const rectBounds = this.computeRect(triangles);
    const edgeTriangles = new Map<string, number[]>();
    for (let triangleIndex = 0; triangleIndex < triangles.length; triangleIndex++) {
      const [a, b, c] = (triangles[triangleIndex] as DelaunayTriangle).vertices;
      for (const [u, v] of [
        [a, b],
        [b, c],
        [c, a],
      ] as Array<[number, number]>) {
        const key = edgeKey(u, v);
        const list = edgeTriangles.get(key);
        if (list === undefined) {
          edgeTriangles.set(key, [triangleIndex]);
        } else {
          list.push(triangleIndex);
        }
      }
    }
    // Merge coincident circumcenters (cocircular Delaunay triangles share one Voronoi vertex).
    let minSiteX = Number.POSITIVE_INFINITY;
    let minSiteY = Number.POSITIVE_INFINITY;
    let maxSiteX = Number.NEGATIVE_INFINITY;
    let maxSiteY = Number.NEGATIVE_INFINITY;
    for (const site of this.sites) {
      minSiteX = Math.min(minSiteX, site[0]);
      minSiteY = Math.min(minSiteY, site[1]);
      maxSiteX = Math.max(maxSiteX, site[0]);
      maxSiteY = Math.max(maxSiteY, site[1]);
    }
    const siteExtent = Math.max(maxSiteX - minSiteX, maxSiteY - minSiteY, 1);
    const cellSize = siteExtent * 1e-4;
    const centerVertex = new Map<string, number[]>();
    const centerPoints: Array<{ point: Point2D; id: number }> = [];
    const findOrAddCenter = (center: Point2D): number => {
      const cellX = Math.floor(center[0] / cellSize);
      const cellY = Math.floor(center[1] / cellSize);
      const tolerance =
        Math.max(siteExtent, Math.abs(center[0]), Math.abs(center[1])) *
        Number.EPSILON *
        4096;
      for (let dx = -1; dx <= 1; dx++) {
        for (let dy = -1; dy <= 1; dy++) {
          const bucket = centerVertex.get(`${cellX + dx},${cellY + dy}`);
          if (bucket !== undefined) {
            for (const bucketEntry of bucket) {
              const existing = centerPoints[bucketEntry] as { point: Point2D; id: number };
              const localTolerance = Math.max(
                tolerance,
                Math.max(
                  Math.abs(existing.point[0]),
                  Math.abs(existing.point[1]),
                ) *
                  Number.EPSILON *
                  4096,
              );
              if (
                Math.abs(existing.point[0] - center[0]) <= localTolerance &&
                Math.abs(existing.point[1] - center[1]) <= localTolerance
              ) {
                return existing.id;
              }
            }
          }
        }
      }
      const id = this.graph.addVertex(center[0], center[1]);
      const bucketIndex = centerPoints.length;
      centerPoints.push({ point: [center[0], center[1]], id });
      const key = `${cellX},${cellY}`;
      const bucket = centerVertex.get(key);
      if (bucket === undefined) {
        centerVertex.set(key, [bucketIndex]);
      } else {
        bucket.push(bucketIndex);
      }
      return id;
    };
    const triangleVertexIds: number[] = [];
    for (const triangle of triangles) {
      triangleVertexIds.push(findOrAddCenter(triangle.circumcenter));
    }
    // Boundary cycle including collinear boundary sites, so every hull edge is an actual
    // Delaunay edge even when the strict convex hull omits an intermediate boundary point.
    const siteIndexByKey = new Map<string, number>();
    for (let index = 0; index < this.sites.length; index++) {
      const site = this.sites[index] as Point2D;
      const key = `${site[0]},${site[1]}`;
      if (!siteIndexByKey.has(key)) siteIndexByKey.set(key, index);
    }
    const boundaryIndices: number[] = [];
    for (const point of convexHull(this.sites, { includeCollinear: true })) {
      const index = siteIndexByKey.get(`${point[0]},${point[1]}`);
      if (index !== undefined) boundaryIndices.push(index);
    }
    const hullCycle = boundaryIndices.length >= 3 ? boundaryIndices : [...hullIndices];
    const hullCount = hullCycle.length;
    const exitPointByHullEdge = new Map<string, { point: Point2D; vertex: number; s: number }>();
    for (let i = 0; i < hullCount; i++) {
      const u = hullCycle[i] as number;
      const v = hullCycle[(i + 1) % hullCount] as number;
      const key = edgeKey(u, v);
      const owners = edgeTriangles.get(key);
      if (owners === undefined || owners.length !== 1) {
        continue;
      }
      const triangleIndex = owners[0] as number;
      const triangle = triangles[triangleIndex] as DelaunayTriangle;
      const center = triangle.circumcenter;
      const pu = this.sites[u] as Point2D;
      const pv = this.sites[v] as Point2D;
      const dx = pv[0] - pu[0];
      const dy = pv[1] - pu[1];
      const length = Math.hypot(dx, dy);
      if (length === 0) continue;
      const outward: Point2D = [dy / length, -dx / length];
      const exit = rayExitPoint(center, outward, rectBounds);
      const vertex = this.graph.addVertex(exit[0], exit[1]);
      exitPointByHullEdge.set(key, {
        point: exit,
        vertex,
        s: perimeterParameter(exit, rectBounds),
      });
    }
    // Boundary chains between consecutive clipped hull rays, with rectangle corners inserted.
    const width = rectBounds.maxX - rectBounds.minX;
    const height = rectBounds.maxY - rectBounds.minY;
    const perimeter = 2 * (width + height);
    const corners: Array<{ s: number; point: Point2D; vertex: number }> = [
      { s: 0, point: [rectBounds.minX, rectBounds.minY], vertex: -1 },
      { s: width, point: [rectBounds.maxX, rectBounds.minY], vertex: -1 },
      { s: width + height, point: [rectBounds.maxX, rectBounds.maxY], vertex: -1 },
      { s: 2 * width + height, point: [rectBounds.minX, rectBounds.maxY], vertex: -1 },
    ];
    const ensureCornerVertex = (corner: { s: number; point: Point2D; vertex: number }): number => {
      if (corner.vertex < 0) {
        corner.vertex = this.graph.addVertex(corner.point[0], corner.point[1]);
      }
      return corner.vertex;
    };
    const addBoundaryChain = (
      from: { vertex: number; s: number },
      to: { vertex: number; s: number },
    ): void => {
      const delta = (to.s - from.s + perimeter) % perimeter;
      if (delta <= 1e-12) {
        return;
      }
      const passed: Array<{ s: number; d: number; corner: (typeof corners)[number] }> = [];
      for (const corner of corners) {
        let d = (corner.s - from.s + perimeter) % perimeter;
        if (d <= 1e-12) {
          d = delta > 0 ? perimeter : 0;
        }
        if (d < delta - 1e-12) {
          passed.push({ s: corner.s, d, corner });
        }
      }
      passed.sort((a, b) => a.d - b.d);
      let previous = from.vertex;
      for (const item of passed) {
        const vertex = ensureCornerVertex(item.corner);
        this.addEdgeSafe(previous, vertex);
        previous = vertex;
      }
      if (previous !== to.vertex) {
        this.addEdgeSafe(previous, to.vertex);
      }
    };
    const hullExitVertices: Array<{ vertex: number; s: number }> = [];
    for (let i = 0; i < hullCount; i++) {
      const u = hullCycle[i] as number;
      const v = hullCycle[(i + 1) % hullCount] as number;
      const entry = exitPointByHullEdge.get(edgeKey(u, v));
      if (entry !== undefined) {
        hullExitVertices.push({ vertex: entry.vertex, s: entry.s });
      }
    }
    if (hullExitVertices.length === hullCount) {
      for (let i = 0; i < hullCount; i++) {
        const previous = hullExitVertices[(i - 1 + hullCount) % hullCount] as {
          vertex: number;
          s: number;
        };
        const current = hullExitVertices[i] as { vertex: number; s: number };
        addBoundaryChain(previous, current);
      }
    }
    // Dual edges.
    for (const [key, owners] of edgeTriangles) {
      if (owners.length === 2) {
        this.addEdgeSafe(
          triangleVertexIds[owners[0] as number] as number,
          triangleVertexIds[owners[1] as number] as number,
        );
      } else if (owners.length === 1) {
        const exit = exitPointByHullEdge.get(key);
        if (exit !== undefined) {
          this.addEdgeSafe(
            triangleVertexIds[owners[0] as number] as number,
            exit.vertex,
          );
        }
      }
    }
    this.graph.buildLocation();
    this.locationReady = true;
    for (let siteIndex = 0; siteIndex < this.sites.length; siteIndex++) {
      this.setSiteFace(siteIndex);
    }
  }

  private computeRect(triangles: readonly DelaunayTriangle[]): Rect {
    let minX = Number.POSITIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;
    for (const site of this.sites) {
      minX = Math.min(minX, site[0]);
      minY = Math.min(minY, site[1]);
      maxX = Math.max(maxX, site[0]);
      maxY = Math.max(maxY, site[1]);
    }
    for (const triangle of triangles) {
      minX = Math.min(minX, triangle.circumcenter[0]);
      minY = Math.min(minY, triangle.circumcenter[1]);
      maxX = Math.max(maxX, triangle.circumcenter[0]);
      maxY = Math.max(maxY, triangle.circumcenter[1]);
    }
    const extent = Math.max(maxX - minX, maxY - minY, 1);
    const margin = extent * 4;
    return {
      minX: minX - margin,
      minY: minY - margin,
      maxX: maxX + margin,
      maxY: maxY + margin,
    };
  }

  private buildCollinear(hullIndices: readonly number[]): void {
    // One-dimensional sites (or two sites): cells are parallel strips cut into a bounding
    // rectangle. The boundary offsets are computed once per cut so adjacent cells share endpoints
    // exactly in the planar graph.
    let first = this.sites[0] as Point2D;
    let last = this.sites[this.sites.length - 1] as Point2D;
    let direction: Point2D = [last[0] - first[0], last[1] - first[1]];
    let dx = direction[0];
    let dy = direction[1];
    for (let i = 1; i < this.sites.length; i++) {
      const candidate = this.sites[i] as Point2D;
      const dist = Math.hypot(candidate[0] - first[0], candidate[1] - first[1]);
      if (dist > Math.hypot(dx, dy)) {
        last = candidate;
        dx = last[0] - first[0];
        dy = last[1] - first[1];
      }
    }
    if (dx === 0 && dy === 0) {
      const ids = [
        this.graph.addVertex(first[0] - 1, first[1] - 1),
        this.graph.addVertex(first[0] + 1, first[1] - 1),
        this.graph.addVertex(first[0] + 1, first[1] + 1),
        this.graph.addVertex(first[0] - 1, first[1] + 1),
      ];
      for (let i = 0; i < 4; i++) {
        this.addEdgeSafe(ids[i] as number, ids[(i + 1) % 4] as number);
      }
      this.graph.buildLocation();
      this.locationReady = true;
      this.setSiteFace(0);
      return;
    }
    const length = Math.hypot(dx, dy);
    direction = [dx / length, dy / length];
    const ux = direction[0];
    const uy = direction[1];
    const projection = (point: Point2D): number => ux * point[0] + uy * point[1];
    const order = this.sites
      .map((point, index) => ({ point, index, t: projection(point) }))
      .sort((a, b) => a.t - b.t || a.index - b.index);
    let minX = Number.POSITIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;
    for (const site of this.sites) {
      minX = Math.min(minX, site[0]);
      minY = Math.min(minY, site[1]);
      maxX = Math.max(maxX, site[0]);
      maxY = Math.max(maxY, site[1]);
    }
    const extent = Math.max(maxX - minX, maxY - minY, 1);
    const rect: Rect = {
      minX: minX - extent * 2,
      minY: minY - extent * 2,
      maxX: maxX + extent * 2,
      maxY: maxY + extent * 2,
    };
    const corners: Point2D[] = [
      [rect.minX, rect.minY],
      [rect.maxX, rect.minY],
      [rect.maxX, rect.maxY],
      [rect.minX, rect.maxY],
    ];
    const vertexMap = new Map<string, number>();
    const addVertex = (point: Point2D): number => {
      const key = `${point[0]},${point[1]}`;
      const existing = vertexMap.get(key);
      if (existing !== undefined) return existing;
      const id = this.graph.addVertex(point[0], point[1]);
      vertexMap.set(key, id);
      return id;
    };
    const cornerIds = corners.map(addVertex);
    const cuts: Array<{ points: [Point2D, Point2D]; ids: [number, number] }> = [];
    for (let i = 0; i + 1 < order.length; i++) {
      const left = order[i] as { t: number };
      const right = order[i + 1] as { t: number };
      const offset = (left.t + right.t) / 2;
      const endpoints = intersectLineWithRect(direction, offset, rect);
      cuts.push({
        points: endpoints,
        ids: [addVertex(endpoints[0]), addVertex(endpoints[1])],
      });
    }
    // Boundary edges: sort vertices on each of the four rectangle sides and connect neighbors.
    const sidePoints = new Map<number, Array<{ point: Point2D; id: number; t: number }>>();
    const tolerance = Math.max(1, rect.maxX - rect.minX, rect.maxY - rect.minY) * 1e-9;
    const registerSide = (
      side: number,
      condition: boolean,
      point: Point2D,
      id: number,
      t: number,
    ): void => {
      if (!condition) return;
      const list = sidePoints.get(side) ?? [];
      list.push({ point, id, t });
      sidePoints.set(side, list);
    };
    const classify = (point: Point2D, id: number): void => {
      registerSide(0, Math.abs(point[1] - rect.minY) <= tolerance, point, id, point[0]);
      registerSide(1, Math.abs(point[0] - rect.maxX) <= tolerance, point, id, point[1]);
      registerSide(2, Math.abs(point[1] - rect.maxY) <= tolerance, point, id, -point[0]);
      registerSide(3, Math.abs(point[0] - rect.minX) <= tolerance, point, id, -point[1]);
    };
    for (let i = 0; i < 4; i++) {
      classify(corners[i] as Point2D, cornerIds[i] as number);
    }
    for (const cut of cuts) {
      classify(cut.points[0], cut.ids[0]);
      classify(cut.points[1], cut.ids[1]);
    }
    for (const list of sidePoints.values()) {
      list.sort((a, b) => a.t - b.t);
      for (let i = 0; i + 1 < list.length; i++) {
        const from = (list[i] as { id: number }).id;
        const to = (list[i + 1] as { id: number }).id;
        if (from !== to) {
          this.addEdgeSafe(from, to);
        }
      }
    }
    for (const cut of cuts) {
      this.addEdgeSafe(cut.ids[0], cut.ids[1]);
    }
    this.graph.buildLocation();
    this.locationReady = true;
    for (let siteIndex = 0; siteIndex < this.sites.length; siteIndex++) {
      this.setSiteFace(siteIndex);
    }
    void hullIndices;
  }
}

/**
 * Randomized incremental Delaunay triangulation with Voronoi dual, nearest-site queries, and a
 * Part 16 planar graph view.
 */
export class DelaunayTriangulation {
  /** Unique site coordinates in first-seen order. */
  readonly sites: Point2D[];
  /** Delaunay triangles in counterclockwise order. */
  readonly triangles: DelaunayTriangle[];
  /** Counterclockwise convex hull sites. */
  readonly hull: Point2D[];
  /** Indices into {@link sites} of the hull vertices. */
  readonly hullIndices: number[];
  private readonly seed: number;
  private graphCache: PlanarGraph | null = null;
  private voronoiCache: VoronoiDiagram | null = null;
  private edgeCache: Edge2D[] | null = null;

  /** O(n log n) expected: builds the triangulation and its location history DAG. */
  constructor(points: Iterable<Point2D>, options: DelaunayOptions = {}) {
    const input = readPoints2D(points);
    const seed = options.seed ?? 0x5eed1234;
    if (!Number.isInteger(seed)) {
      throw new TypeError("seed must be an integer");
    }
    this.seed = seed;
    const unique: Point2D[] = [];
    const seen = new Set<string>();
    for (const point of input) {
      const key = pointKey2D(point);
      if (!seen.has(key)) {
        seen.add(key);
        unique.push([point[0], point[1]]);
      }
    }
    this.sites = unique;
    this.hull = convexHull(unique);
    const construction = buildDelaunay(unique, seed);
    this.triangles = construction.triangles.map((triangle) => {
      const [a, b, c] = triangle.vertices;
      const pa = unique[a] as Point2D;
      const pb = unique[b] as Point2D;
      const pc = unique[c] as Point2D;
      const circle = circumcircleOf(pa, pb, pc);
      return {
        vertices: [a, b, c] as const,
        points: [pa, pb, pc] as const,
        circumcenter: circle.center,
        circumradius: circle.radius,
      };
    });
    this.hullIndices = construction.hullIndices;
  }

  /** O(1): number of triangles. */
  get triangleCount(): number {
    return this.triangles.length;
  }

  /** O(1): number of unique edges in the triangulation. */
  get edgeCount(): number {
    return this.edges().length;
  }

  /** O(t): unique triangle (and hull) edges as site-index pairs. */
  edges(): Edge2D[] {
    if (this.edgeCache !== null) {
      return this.edgeCache.map(([a, b]) => [a, b] as Edge2D);
    }
    const seen = new Set<string>();
    const edges: Edge2D[] = [];
    const add = (u: number, v: number): void => {
      const key = edgeKey(u, v);
      if (seen.has(key)) return;
      seen.add(key);
      edges.push([u, v]);
    };
    for (const triangle of this.triangles) {
      const [a, b, c] = triangle.vertices;
      add(a, b);
      add(b, c);
      add(c, a);
    }
    for (let i = 0; i < this.hullIndices.length; i++) {
      add(
        this.hullIndices[i] as number,
        this.hullIndices[(i + 1) % this.hullIndices.length] as number,
      );
    }
    this.edgeCache = edges;
    return edges.map(([a, b]) => [a, b] as Edge2D);
  }

  /**
   * O(V + E) per Part 16 edge insertion (O(n²) materialization): underlying planar graph. Sites
   * are vertices `0..sites.length-1`, and each Delaunay edge is added as an undirected edge.
   */
  get planarGraph(): PlanarGraph {
    if (this.graphCache === null) {
      const graph = new PlanarGraph();
      for (const site of this.sites) {
        graph.addVertex(site[0], site[1]);
      }
      for (const [a, b] of this.edges()) {
        if (a !== b) {
          graph.addEdge(a, b);
        }
      }
      this.graphCache = graph;
    }
    return this.graphCache;
  }

  /** Alias for {@link planarGraph}. */
  get graph(): PlanarGraph {
    return this.planarGraph;
  }

  /** O(1): site count, matching the planar graph view's vertex count. */
  get vertexCount(): number {
    return this.sites.length;
  }

  /** O(E): half-edge count of the materialized planar graph view. */
  get halfEdgeCount(): number {
    return this.edges().length * 2;
  }

  /** O(n²) first access (materializes the DCEL) then O(1): planar graph face count. */
  get faceCount(): number {
    return this.planarGraph.faceCount;
  }

  /** O(1): whether the planar graph's slab location index has been built. */
  get locationBuilt(): boolean {
    return this.planarGraph.locationBuilt;
  }

  /** O(n²) worst: builds the planar graph slab location index for `locate`. */
  buildLocation(options?: { rng?: number }): void {
    this.planarGraph.buildLocation(options);
  }

  /** O(log T) typical after location build: located face id, or `undefined`. */
  locate(point: Point2D): FaceId | undefined {
    return this.planarGraph.locate(point);
  }

  /** O(cycle length): boundary ring of a materialized planar graph face. */
  faceRing(face: FaceId): [number, number][] {
    return this.planarGraph.faceRing(face);
  }

  /** O(1): outer face id of the planar graph view. */
  outerFace(): FaceId {
    return this.planarGraph.outerFace();
  }

  /**
   * O(n log n + E) expected: Voronoi dual as a Part 16 planar graph (clipped unbounded cells).
   * Cached after the first call.
   */
  voronoi(): VoronoiDiagram {
    if (this.voronoiCache === null) {
      this.voronoiCache = new VoronoiDiagram(
        this.sites,
        this.triangles,
        this.hullIndices,
      );
    }
    return this.voronoiCache;
  }

  /**
   * O(log T) typical after the lazy planar-graph location build; returns the Delaunay triangle
   * containing `point`, or `undefined` outside the hull.
   */
  triangleAt(point: Point2D): DelaunayTriangle | undefined {
    const query = readPoint2D(point);
    const graph = this.planarGraph;
    if (!graph.locationBuilt) {
      graph.buildLocation();
    }
    const face = graph.locate(query);
    if (face === undefined || face === graph.outerFace()) {
      return undefined;
    }
    const ring = graph.faceRing(face);
    if (ring.length !== 3) {
      return undefined;
    }
    const key = ring
      .map((p) => pointKey2D([p[0], p[1]]))
      .sort()
      .join("|");
    for (const triangle of this.triangles) {
      const triangleKey = triangle.points
        .map((p) => pointKey2D(p))
        .sort()
        .join("|");
      if (triangleKey === key) {
        return triangle;
      }
    }
    return undefined;
  }

  /** O(log n) expected: nearest site to `point`. */
  nearestSite(point: Point2D): Point2D | undefined {
    return this.voronoi().nearestSite(point);
  }

  /** O(log n) expected: index of the nearest site. */
  nearestSiteIndex(point: Point2D): number | undefined {
    return this.voronoi().nearestSiteIndex(point);
  }

  /**
   * O(n · t) worst: validates triangle orientation, vertex indices, and the empty-circumcircle
   * property against every site. The Voronoi graph validation is included when it has been built.
   */
  validate(): true | string {
    const triangleEdges = new Set<string>();
    for (let index = 0; index < this.triangles.length; index++) {
      const triangle = this.triangles[index] as DelaunayTriangle;
      const [a, b, c] = triangle.vertices;
      const pa = this.sites[a];
      const pb = this.sites[b];
      const pc = this.sites[c];
      if (pa === undefined || pb === undefined || pc === undefined) {
        return `triangle ${index} has an out-of-range vertex`;
      }
      if (orient2dSign(pa, pb, pc) <= 0) {
        return `triangle ${index} is not counterclockwise`;
      }
      triangleEdges.add(edgeKey(a, b));
      triangleEdges.add(edgeKey(b, c));
      triangleEdges.add(edgeKey(c, a));
      for (let siteIndex = 0; siteIndex < this.sites.length; siteIndex++) {
        if (siteIndex === a || siteIndex === b || siteIndex === c) continue;
        if (incircleSign(pa, pb, pc, this.sites[siteIndex] as Point2D) > 0) {
          return `triangle ${index} circumcircle contains site ${siteIndex}`;
        }
      }
    }
    if (this.triangles.length > 0) {
      const siteKeys = new Map<string, number>();
      for (let index = 0; index < this.sites.length; index++) {
        const site = this.sites[index] as Point2D;
        const key = `${site[0]},${site[1]}`;
        if (!siteKeys.has(key)) siteKeys.set(key, index);
      }
      const boundaryCycle: number[] = [];
      for (const point of convexHull(this.sites, { includeCollinear: true })) {
        const index = siteKeys.get(`${point[0]},${point[1]}`);
        if (index !== undefined) boundaryCycle.push(index);
      }
      for (let index = 0; index < boundaryCycle.length; index++) {
        const u = boundaryCycle[index] as number;
        const v = boundaryCycle[(index + 1) % boundaryCycle.length] as number;
        if (!triangleEdges.has(edgeKey(u, v))) {
          return `hull edge ${u}-${v} is missing from the triangulation`;
        }
      }
      const euler =
        this.sites.length - triangleEdges.size + (this.triangles.length + 1);
      if (euler !== 2) {
        return `Euler formula gives ${euler}, expected 2`;
      }
    }
    if (this.voronoiCache !== null) {
      const voronoiCheck = this.voronoiCache.validate();
      if (voronoiCheck !== true) {
        return `voronoi: ${voronoiCheck}`;
      }
    }
    void this.seed;
    return true;
  }
}

/** O(n log n) expected: constructs a Delaunay triangulation of the planar points. */
export function delaunay(
  points: Iterable<Point2D>,
  options: DelaunayOptions = {},
): DelaunayTriangulation {
  return new DelaunayTriangulation(points, options);
}

export { circumcircleOf };
