import { BinaryHeap } from "../../heaps/index.ts";
import { PlanarGraph } from "../../pslg/index.ts";
import type {
  Aabb,
  DecimateOptions,
  DecimateResult,
  EditableMeshData,
  Mesh,
  MeshInput,
  Vec3,
} from "./types.ts";
import {
  aabbFromPoints,
  crossVec3,
  dotVec3,
  readVec3,
  subVec3,
  tryNormalizeVec3,
} from "./math.ts";

type Quadric = [
  number, number, number, number,
  number, number, number,
  number, number,
  number,
];

interface Edge {
  u: number;
  v: number;
  cost: number;
  target: Vec3;
  versionU: number;
  versionV: number;
}

interface EdgeCandidate {
  u: number;
  v: number;
  versionU: number;
  versionV: number;
}

function emptyQuadric(): Quadric {
  return [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
}

function addQuadric(a: Quadric, b: Quadric): Quadric {
  return [
    a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3],
    a[4] + b[4], a[5] + b[5], a[6] + b[6],
    a[7] + b[7], a[8] + b[8],
    a[9] + b[9],
  ];
}

function planeQuadric(normal: Vec3, d: number): Quadric {
  const [nx, ny, nz] = normal;
  return [
    nx * nx, nx * ny, nx * nz, nx * d,
    ny * ny, ny * nz, ny * d,
    nz * nz, nz * d,
    d * d,
  ];
}

function quadricError(q: Quadric, point: Vec3): number {
  const [x, y, z] = point;
  return (
    q[0] * x * x +
    2 * q[1] * x * y +
    2 * q[2] * x * z +
    2 * q[3] * x +
    q[4] * y * y +
    2 * q[5] * y * z +
    2 * q[6] * y +
    q[7] * z * z +
    2 * q[8] * z +
    q[9]
  );
}

function solveOptimalPoint(q: Quadric): Vec3 | null {
  const a00 = q[0];
  const a01 = q[1];
  const a02 = q[2];
  const a11 = q[4];
  const a12 = q[5];
  const a22 = q[7];
  const b0 = -q[3];
  const b1 = -q[6];
  const b2 = -q[8];
  const c00 = a11 * a22 - a12 * a12;
  const c01 = a02 * a12 - a01 * a22;
  const c02 = a01 * a12 - a02 * a11;
  const det = a00 * c00 + a01 * c01 + a02 * c02;
  const scale = Math.max(
    1,
    Math.abs(a00), Math.abs(a01), Math.abs(a02),
    Math.abs(a11), Math.abs(a12), Math.abs(a22),
  );
  if (Math.abs(det) <= 1e-12 * scale * scale * scale) {
    return null;
  }
  const c11 = a00 * a22 - a02 * a02;
  const c12 = a01 * a02 - a00 * a12;
  const c22 = a00 * a11 - a01 * a01;
  const inv = 1 / det;
  const x = (c00 * b0 + c01 * b1 + c02 * b2) * inv;
  const y = (c01 * b0 + c11 * b1 + c12 * b2) * inv;
  const z = (c02 * b0 + c12 * b1 + c22 * b2) * inv;
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
    return null;
  }
  return [x, y, z];
}

function edgeKey(u: number, v: number): string {
  return u < v ? `${u}:${v}` : `${v}:${u}`;
}

function triangleNormalAt(
  triangle: readonly [number, number, number],
  positions: readonly Vec3[],
): Vec3 | null {
  const a = positions[triangle[0]] as Vec3;
  const b = positions[triangle[1]] as Vec3;
  const c = positions[triangle[2]] as Vec3;
  return tryNormalizeVec3(crossVec3(subVec3(b, a), subVec3(c, a)), 1e-15);
}

/**
 * Indexed triangle mesh with topology-derived operations: area-weighted vertex normals, Loop
 * subdivision, quadric-error edge-collapse decimation over Part 6's {@link BinaryHeap}, and a
 * Part 16 {@link PlanarGraph} projection for planar 2-D meshes.
 *
 * The mesh stores indexed vertices and CCW triangles. Construction validates indices and rejects
 * zero-area/duplicate-index triangles. All operations return new meshes or new arrays; `decimate`
 * keeps the original intact.
 */
export class EditableMesh {
  readonly vertices: Vec3[];
  readonly triangles: [number, number, number][];

  constructor(data: EditableMeshData | MeshInput) {
    if (data === null || typeof data !== "object" || Array.isArray(data)) {
      throw new TypeError("EditableMesh requires vertices and triangles");
    }
    if (!Array.isArray(data.vertices) || !Array.isArray(data.triangles)) {
      throw new TypeError("vertices and triangles must be arrays");
    }
    this.vertices = data.vertices.map((vertex, index) =>
      readVec3(vertex, `vertices[${index}]`),
    );
    this.triangles = data.triangles.map((triangle, index) => {
      if (!Array.isArray(triangle) || triangle.length !== 3) {
        throw new TypeError(`triangles[${index}] must be an index triple`);
      }
      const result: [number, number, number] = [
        validateVertexIndex(triangle[0], this.vertices.length, `triangles[${index}][0]`),
        validateVertexIndex(triangle[1], this.vertices.length, `triangles[${index}][1]`),
        validateVertexIndex(triangle[2], this.vertices.length, `triangles[${index}][2]`),
      ];
      if (
        result[0] === result[1] ||
        result[1] === result[2] ||
        result[0] === result[2]
      ) {
        throw new RangeError(`triangles[${index}] repeats a vertex index`);
      }
      if (triangleNormalAt(result, this.vertices) === null) {
        throw new RangeError(`triangles[${index}] is degenerate (zero area)`);
      }
      return result;
    });
  }

  /** O(1): vertex count. */
  get vertexCount(): number {
    return this.vertices.length;
  }

  /** O(1): triangle count. */
  get triangleCount(): number {
    return this.triangles.length;
  }

  /** O(V): local-space bounding box. */
  get bounds(): Aabb {
    return this.vertices.length === 0 ? { min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity] } : aabbFromPoints(this.vertices);
  }

  /** O(V + F): independent copy of the mesh data. */
  toData(): EditableMeshData {
    return {
      vertices: this.vertices.map((vertex) => [vertex[0], vertex[1], vertex[2]] as Vec3),
      triangles: this.triangles.map(
        (triangle) => [triangle[0], triangle[1], triangle[2]] as [number, number, number],
      ),
    };
  }

  /** O(V + F): a {@link MeshInput} suitable for a scene. */
  toMeshInput(options: { id?: string; materialId?: string } = {}): MeshInput {
    const data = this.toData();
    return {
      id: options.id,
      vertices: data.vertices,
      triangles: data.triangles,
      materialId: options.materialId,
    };
  }

  /** O(V + F): builds an editable mesh from an existing {@link Mesh}. */
  static fromMesh(mesh: Mesh | MeshInput): EditableMesh {
    return new EditableMesh(mesh);
  }

  /**
   * O(V + F): area-weighted unit vertex normals. Each incident triangle contributes the unnormalized
   * cross product (twice its area) to its three vertices; isolated vertices receive `[0, 1, 0]`.
   */
  vertexNormals(): Vec3[] {
    const accumulated: Array<[number, number, number]> = this.vertices.map(() => [0, 0, 0]);
    for (const [i0, i1, i2] of this.triangles) {
      const a = this.vertices[i0] as Vec3;
      const b = this.vertices[i1] as Vec3;
      const c = this.vertices[i2] as Vec3;
      const normal = crossVec3(subVec3(b, a), subVec3(c, a));
      for (const index of [i0, i1, i2]) {
        const sum = accumulated[index] as [number, number, number];
        sum[0] += normal[0];
        sum[1] += normal[1];
        sum[2] += normal[2];
      }
    }
    return accumulated.map((normal) => tryNormalizeVec3(normal) ?? ([0, 1, 0] as Vec3));
  }

  /**
   * O(V + F): builds a Part 16 `PlanarGraph` from the mesh's 2-D projection. Every vertex must have
   * `|z| <= 1e-9`; crossing projected edges are rejected by `PlanarGraph.addEdge`.
   */
  toPlanarGraph(): PlanarGraph {
    for (let index = 0; index < this.vertices.length; index++) {
      const vertex = this.vertices[index] as Vec3;
      if (Math.abs(vertex[2]) > 1e-9) {
        throw new RangeError(`vertex ${index} is not planar in the z = 0 plane`);
      }
    }
    const graph = new PlanarGraph();
    const handles = this.vertices.map((vertex) => graph.addVertex(vertex[0], vertex[1]));
    const seenEdges = new Set<string>();
    for (const [i0, i1, i2] of this.triangles) {
      for (const [a, b] of [[i0, i1], [i1, i2], [i2, i0]] as const) {
        const key = a < b ? `${a}:${b}` : `${b}:${a}`;
        if (seenEdges.has(key)) {
          continue;
        }
        seenEdges.add(key);
        graph.addEdge(handles[a] as number, handles[b] as number);
      }
    }
    return graph;
  }

  /**
   * O(V + F): one iteration of Loop subdivision on a triangle mesh. Interior edge midpoints use
   * 3/8(a + b) + 1/8(c + d); boundary edges use the midpoint. Interior vertex weights use the
   * standard Loop beta; boundary vertices use 3/4 v + 1/8 of each boundary neighbor. Non-manifold
   * edges (more than two incident triangles) fall back to midpoint insertion.
   */
  loopSubdivide(): EditableMesh {
    interface EdgeInfo {
      a: number;
      b: number;
      faces: number[];
      opposites: number[];
    }
    const edges = new Map<string, EdgeInfo>();
    const neighbors: Array<Set<number>> = this.vertices.map(() => new Set<number>());
    const boundaryNeighbors: Array<Set<number>> = this.vertices.map(() => new Set<number>());
    const addEdge = (a: number, b: number, opposite: number): void => {
      const key = edgeKey(a, b);
      let info = edges.get(key);
      if (info === undefined) {
        info = { a, b, faces: [], opposites: [] };
        edges.set(key, info);
      }
      info.faces.push(opposite);
      info.opposites.push(opposite);
      neighbors[a]?.add(b);
      neighbors[b]?.add(a);
    };
    for (const [i0, i1, i2] of this.triangles) {
      addEdge(i0, i1, i2);
      addEdge(i1, i2, i0);
      addEdge(i2, i0, i1);
    }
    for (const info of edges.values()) {
      if (info.faces.length === 1) {
        boundaryNeighbors[info.a]?.add(info.b);
        boundaryNeighbors[info.b]?.add(info.a);
      }
    }
    const newVertices: Vec3[] = new Array(this.vertices.length);
    for (let index = 0; index < this.vertices.length; index++) {
      const vertex = this.vertices[index] as Vec3;
      const boundary = [...(boundaryNeighbors[index] as Set<number>)];
      if (boundary.length > 0) {
        if (boundary.length === 2) {
          const b0 = this.vertices[boundary[0] as number] as Vec3;
          const b1 = this.vertices[boundary[1] as number] as Vec3;
          newVertices[index] = [
            0.75 * vertex[0] + 0.125 * (b0[0] + b1[0]),
            0.75 * vertex[1] + 0.125 * (b0[1] + b1[1]),
            0.75 * vertex[2] + 0.125 * (b0[2] + b1[2]),
          ];
        } else {
          newVertices[index] = [vertex[0], vertex[1], vertex[2]];
        }
        continue;
      }
      const ring = [...(neighbors[index] as Set<number>)];
      const n = ring.length;
      if (n === 0) {
        newVertices[index] = [vertex[0], vertex[1], vertex[2]];
        continue;
      }
      const beta =
        (1 / n) *
        (5 / 8 - Math.pow(3 / 8 + 0.25 * Math.cos((2 * Math.PI) / n), 2));
      let sum: [number, number, number] = [0, 0, 0];
      for (const neighbor of ring) {
        const p = this.vertices[neighbor] as Vec3;
        sum[0] += p[0];
        sum[1] += p[1];
        sum[2] += p[2];
      }
      const weight = 1 - n * beta;
      newVertices[index] = [
        weight * vertex[0] + beta * sum[0],
        weight * vertex[1] + beta * sum[1],
        weight * vertex[2] + beta * sum[2],
      ];
    }
    const edgePoint = new Map<string, number>();
    for (const [key, info] of edges) {
      const a = this.vertices[info.a] as Vec3;
      const b = this.vertices[info.b] as Vec3;
      let point: Vec3;
      if (info.faces.length === 2) {
        const c = this.vertices[info.opposites[0] as number] as Vec3;
        const d = this.vertices[info.opposites[1] as number] as Vec3;
        point = [
          0.375 * (a[0] + b[0]) + 0.125 * (c[0] + d[0]),
          0.375 * (a[1] + b[1]) + 0.125 * (c[1] + d[1]),
          0.375 * (a[2] + b[2]) + 0.125 * (c[2] + d[2]),
        ];
      } else {
        point = [
          0.5 * (a[0] + b[0]),
          0.5 * (a[1] + b[1]),
          0.5 * (a[2] + b[2]),
        ];
      }
      edgePoint.set(key, newVertices.length);
      newVertices.push(point);
    }
    const newTriangles: [number, number, number][] = [];
    for (const [i0, i1, i2] of this.triangles) {
      const m01 = edgePoint.get(edgeKey(i0, i1)) as number;
      const m12 = edgePoint.get(edgeKey(i1, i2)) as number;
      const m20 = edgePoint.get(edgeKey(i2, i0)) as number;
      newTriangles.push(
        [i0, m01, m20],
        [i1, m12, m01],
        [i2, m20, m12],
        [m01, m12, m20],
      );
    }
    return new EditableMesh({ vertices: newVertices, triangles: newTriangles });
  }

  /**
   * O(n log n) typical: quadric-error edge-collapse decimation. Every edge's collapse cost is the
   * minimum quadric error at its optimal point, midpoint, or either endpoint; candidates live in a
   * Part 6 `BinaryHeap` and stale entries are skipped with per-vertex version counters. A collapse
   * is rejected when it violates the link condition, duplicates a face, or flips/degenerates a
   * surviving face. The original mesh is not modified.
   */
  decimate(options: DecimateOptions = {}): DecimateResult {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("decimate options must be an object");
    }
    const targetTriangles = options.targetTriangles;
    const targetVertices = options.targetVertices;
    const maxCollapses = options.maxCollapses;
    const maxError = options.maxError ?? Number.POSITIVE_INFINITY;
    for (const [name, value] of [
      ["targetTriangles", targetTriangles],
      ["targetVertices", targetVertices],
      ["maxCollapses", maxCollapses],
    ] as const) {
      if (value !== undefined) {
        if (typeof value !== "number" || !Number.isInteger(value) || value < 0) {
          throw new RangeError(`${name} must be a non-negative integer`);
        }
      }
    }
    if (
      typeof maxError !== "number" ||
      Number.isNaN(maxError) ||
      maxError < 0
    ) {
      throw new RangeError("maxError must be a non-negative number");
    }
    const positions: Vec3[] = this.vertices.map(
      (vertex) => [vertex[0], vertex[1], vertex[2]] as Vec3,
    );
    const triangles: [number, number, number][] = this.triangles.map(
      (triangle) => [triangle[0], triangle[1], triangle[2]] as [number, number, number],
    );
    const activeVertex = new Array<boolean>(positions.length).fill(true);
    const activeTriangle = new Array<boolean>(triangles.length).fill(true);
    const incident: Array<Set<number>> = positions.map(() => new Set<number>());
    const neighbors: Array<Set<number>> = positions.map(() => new Set<number>());
    const quadrics: Quadric[] = positions.map(() => emptyQuadric());
    const version = new Array<number>(positions.length).fill(0);
    for (let t = 0; t < triangles.length; t++) {
      const triangle = triangles[t] as [number, number, number];
      const a = positions[triangle[0]] as Vec3;
      const b = positions[triangle[1]] as Vec3;
      const c = positions[triangle[2]] as Vec3;
      const normal = tryNormalizeVec3(crossVec3(subVec3(b, a), subVec3(c, a)), 1e-15);
      if (normal === null) {
        continue;
      }
      const d = -dotVec3(normal, a);
      const q = planeQuadric(normal, d);
      for (const index of triangle) {
        incident[index]?.add(t);
        quadrics[index] = addQuadric(quadrics[index] as Quadric, q);
      }
      for (const [u, v] of [
        [triangle[0], triangle[1]],
        [triangle[1], triangle[2]],
        [triangle[2], triangle[0]],
      ] as const) {
        neighbors[u]?.add(v);
        neighbors[v]?.add(u);
      }
    }
    const computeEdge = (u: number, v: number): Edge | null => {
      const quadric = addQuadric(quadrics[u] as Quadric, quadrics[v] as Quadric);
      const candidates: Vec3[] = [];
      const optimal = solveOptimalPoint(quadric);
      if (optimal !== null) {
        candidates.push(optimal);
      }
      const pu = positions[u] as Vec3;
      const pv = positions[v] as Vec3;
      candidates.push(
        [(pu[0] + pv[0]) / 2, (pu[1] + pv[1]) / 2, (pu[2] + pv[2]) / 2],
        pu,
        pv,
      );
      let bestPoint: Vec3 | null = null;
      let bestCost = Number.POSITIVE_INFINITY;
      for (const point of candidates) {
        const cost = quadricError(quadric, point);
        if (cost < bestCost) {
          bestCost = cost;
          bestPoint = point;
        }
      }
      if (bestPoint === null || !Number.isFinite(bestCost)) {
        return null;
      }
      return {
        u,
        v,
        cost: Math.max(0, bestCost),
        target: bestPoint,
        versionU: version[u] as number,
        versionV: version[v] as number,
      };
    };
    const heap = new BinaryHeap<Edge>((a, b) => a.cost - b.cost || a.u - b.u || a.v - b.v);
    const pushEdge = (u0: number, v0: number): void => {
      if (!activeVertex[u0] || !activeVertex[v0] || u0 === v0) {
        return;
      }
      if (!((neighbors[u0] as Set<number>).has(v0))) {
        return;
      }
      const u = Math.min(u0, v0);
      const v = Math.max(u0, v0);
      const edge = computeEdge(u, v);
      if (edge === null) {
        return;
      }
      heap.push(edge);
    };
    const initialEdges = new Set<string>();
    for (let t = 0; t < triangles.length; t++) {
      const triangle = triangles[t] as [number, number, number];
      for (const [u, v] of [
        [triangle[0], triangle[1]],
        [triangle[1], triangle[2]],
        [triangle[2], triangle[0]],
      ] as const) {
        const key = edgeKey(u, v);
        if (!initialEdges.has(key)) {
          initialEdges.add(key);
          pushEdge(u, v);
        }
      }
    }
    let activeVertices = positions.length;
    let activeTriangleCount = triangles.length;
    let collapses = 0;
    let maxErrorSeen = 0;
    const parent = positions.map((_, index) => index);
    const find = (index: number): number => {
      let root = index;
      while (parent[root] !== root) {
        root = parent[root] as number;
      }
      let current = index;
      while (parent[current] !== current) {
        const next = parent[current] as number;
        parent[current] = root;
        current = next;
      }
      return root;
    };
    const removeTriangle = (t: number): void => {
      if (!activeTriangle[t]) {
        return;
      }
      activeTriangle[t] = false;
      activeTriangleCount--;
      const triangle = triangles[t] as [number, number, number];
      for (const index of triangle) {
        incident[index]?.delete(t);
      }
    };
    while (heap.size > 0) {
      if (targetTriangles !== undefined && activeTriangleCount <= targetTriangles) {
        break;
      }
      if (targetVertices !== undefined && activeVertices <= targetVertices) {
        break;
      }
      if (maxCollapses !== undefined && collapses >= maxCollapses) {
        break;
      }
      const edge = heap.pop() as Edge;
      if (edge.cost > maxError) {
        break;
      }
      const u = edge.u;
      const v = edge.v;
      if (!activeVertex[u] || !activeVertex[v]) {
        continue;
      }
      if (edge.versionU !== version[u] || edge.versionV !== version[v]) {
        continue;
      }
      if (!((neighbors[u] as Set<number>).has(v))) {
        continue;
      }
      const incidentU = incident[u] as Set<number>;
      const incidentV = incident[v] as Set<number>;
      const shared: number[] = [];
      const opposites = new Set<number>();
      for (const t of incidentV) {
        const triangle = triangles[t] as [number, number, number];
        if (triangle.includes(u)) {
          shared.push(t);
          for (const index of triangle) {
            if (index !== u && index !== v) {
              opposites.add(index);
            }
          }
        }
      }
      if (shared.length === 0 || shared.length > 2 || opposites.size !== shared.length) {
        continue;
      }
      const commonNeighbors = new Set<number>();
      for (const w of neighbors[u] as Set<number>) {
        if (w !== v && (neighbors[v] as Set<number>).has(w)) {
          commonNeighbors.add(w);
        }
      }
      if (commonNeighbors.size !== opposites.size) {
        continue;
      }
      let linkOk = true;
      for (const w of commonNeighbors) {
        if (!opposites.has(w)) {
          linkOk = false;
          break;
        }
      }
      if (!linkOk) {
        continue;
      }
      const target = edge.target;
      const sharedSet = new Set(shared);
      const affected: number[] = [];
      for (const t of incidentU) {
        if (!sharedSet.has(t)) affected.push(t);
      }
      for (const t of incidentV) {
        if (!sharedSet.has(t)) affected.push(t);
      }
      let geometryOk = true;
      const updatedTriangles: Array<{
        t: number;
        next: [number, number, number];
      }> = [];
      for (const t of affected) {
        const oldTriangle = triangles[t] as [number, number, number];
        const oldNormal = tryNormalizeVec3(
          crossVec3(
            subVec3(positions[oldTriangle[1]] as Vec3, positions[oldTriangle[0]] as Vec3),
            subVec3(positions[oldTriangle[2]] as Vec3, positions[oldTriangle[0]] as Vec3),
          ),
          1e-15,
        );
        const nextTriangle: [number, number, number] = [
          oldTriangle[0] === v ? u : oldTriangle[0],
          oldTriangle[1] === v ? u : oldTriangle[1],
          oldTriangle[2] === v ? u : oldTriangle[2],
        ];
        if (
          nextTriangle[0] === nextTriangle[1] ||
          nextTriangle[1] === nextTriangle[2] ||
          nextTriangle[0] === nextTriangle[2]
        ) {
          geometryOk = false;
          break;
        }
        const nextPos = (index: number): Vec3 =>
          index === u ? target : (positions[index] as Vec3);
        const newNormal = tryNormalizeVec3(
          crossVec3(
            subVec3(nextPos(nextTriangle[1]), nextPos(nextTriangle[0])),
            subVec3(nextPos(nextTriangle[2]), nextPos(nextTriangle[0])),
          ),
          1e-15,
        );
        if (newNormal === null || oldNormal === null || dotVec3(oldNormal, newNormal) <= 1e-12) {
          geometryOk = false;
          break;
        }
        updatedTriangles.push({ t, next: nextTriangle });
      }
      if (!geometryOk) {
        continue;
      }
      // Reject collapses that would create a duplicate face.
      for (const update of updatedTriangles) {
        const [a, b, c] = update.next;
        for (const other of incidentU) {
          if (other === update.t || sharedSet.has(other)) continue;
          const tri = triangles[other] as [number, number, number];
          const hasA = tri[0] === a || tri[1] === a || tri[2] === a;
          const hasB = tri[0] === b || tri[1] === b || tri[2] === b;
          const hasC = tri[0] === c || tri[1] === c || tri[2] === c;
          if (hasA && hasB && hasC) {
            geometryOk = false;
            break;
          }
        }
        if (!geometryOk) break;
      }
      if (!geometryOk) {
        continue;
      }
      // Apply the collapse: keep u, remove v.
      for (const t of shared) {
        removeTriangle(t);
      }
      for (const update of updatedTriangles) {
        const oldTriangle = triangles[update.t] as [number, number, number];
        for (const index of oldTriangle) {
          if (index === v) {
            incident[v]?.delete(update.t);
            incident[u]?.add(update.t);
          }
        }
        triangles[update.t] = update.next;
      }
      for (const w of [...(neighbors[v] as Set<number>)]) {
        (neighbors[w] as Set<number>).delete(v);
        if (w !== u && activeVertex[w]) {
          (neighbors[w] as Set<number>).add(u);
          (neighbors[u] as Set<number>).add(w);
        }
      }
      (neighbors[u] as Set<number>).delete(v);
      (neighbors[v] as Set<number>).clear();
      positions[u] = target;
      quadrics[u] = addQuadric(quadrics[u] as Quadric, quadrics[v] as Quadric);
      activeVertex[v] = false;
      parent[v] = u;
      activeVertices--;
      version[u] = (version[u] as number) + 1;
      version[v] = (version[v] as number) + 1;
      collapses++;
      if (edge.cost > maxErrorSeen) {
        maxErrorSeen = edge.cost;
      }
      for (const w of neighbors[u] as Set<number>) {
        pushEdge(u, w);
      }
    }
    const compactIndex = new Map<number, number>();
    const newVertices: Vec3[] = [];
    for (let index = 0; index < positions.length; index++) {
      if (activeVertex[index]) {
        compactIndex.set(index, newVertices.length);
        newVertices.push([
          (positions[index] as Vec3)[0],
          (positions[index] as Vec3)[1],
          (positions[index] as Vec3)[2],
        ]);
      }
    }
    const newTriangles: [number, number, number][] = [];
    for (let t = 0; t < triangles.length; t++) {
      if (!activeTriangle[t]) {
        continue;
      }
      const triangle = triangles[t] as [number, number, number];
      newTriangles.push([
        compactIndex.get(triangle[0]) as number,
        compactIndex.get(triangle[1]) as number,
        compactIndex.get(triangle[2]) as number,
      ]);
    }
    const vertexMap = positions.map((_, index) =>
      activeVertex[index] ? (compactIndex.get(index) as number) : -1,
    );
    const resultMesh = new EditableMesh({ vertices: newVertices, triangles: newTriangles });
    return {
      mesh: resultMesh,
      collapses,
      removedTriangles: this.triangles.length - resultMesh.triangleCount,
      maxError: maxErrorSeen,
      vertexMap,
    };
  }

  /** O(V + F): verifies finite vertices, in-range distinct indices, and non-degenerate faces. */
  validate(): true | string {
    for (let index = 0; index < this.vertices.length; index++) {
      const vertex = this.vertices[index];
      if (
        !Array.isArray(vertex) ||
        vertex.length !== 3 ||
        vertex.some((coordinate) => typeof coordinate !== "number" || !Number.isFinite(coordinate))
      ) {
        return `vertex ${index} is invalid`;
      }
    }
    for (let index = 0; index < this.triangles.length; index++) {
      const triangle = this.triangles[index] as [number, number, number];
      for (const vertexIndex of triangle) {
        if (
          !Number.isInteger(vertexIndex) ||
          vertexIndex < 0 ||
          vertexIndex >= this.vertices.length
        ) {
          return `triangle ${index} references invalid vertex ${vertexIndex}`;
        }
      }
      if (
        triangle[0] === triangle[1] ||
        triangle[1] === triangle[2] ||
        triangle[0] === triangle[2]
      ) {
        return `triangle ${index} repeats a vertex index`;
      }
      if (triangleNormalAt(triangle, this.vertices) === null) {
        return `triangle ${index} is degenerate`;
      }
    }
    return true;
  }
}

function validateVertexIndex(value: unknown, vertexCount: number, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < 0 || value >= vertexCount) {
    throw new RangeError(`${name} is out of range for ${vertexCount} vertices`);
  }
  return value;
}
