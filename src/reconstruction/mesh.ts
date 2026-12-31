import {
  parseSerialized,
  readArray,
  readNumberValue,
  serializeRecord,
  type Serializable,
} from "../core/index.ts";
import { HashMap } from "../hash-tables/separate-chaining.ts";
import { UnionFind } from "../sets/union-find.ts";
import type { EditableMeshData } from "../applications/graphics/types.ts";
import type { Vec3 } from "../vision/so3.ts";
import { SE3 } from "../vision/se3.ts";
import { ConjugateGradient } from "../numeric/iterative.ts";
import { SparseMatrix } from "../numeric/sparse.ts";
import { DenseVoxelGrid } from "./dense-voxel-grid.ts";
import type { TSDFVolume } from "./tsdf-volume.ts";
import {
  assertFiniteNumber,
  assertNonNegativeNumber,
  assertPositiveInteger,
  assertVoxelOptions,
  readVec3,
} from "./voxel-channel.ts";

export type SolverStatus =
  | "converged"
  | "maxIterations"
  | "degenerate"
  | "breakdown";

const NORMAL_TOLERANCE = 1e-6;

function readArrayLike(value: unknown, name: string): ArrayLike<number> {
  if (
    value === null ||
    (typeof value !== "object" && typeof value !== "function") ||
    typeof (value as { length?: unknown }).length !== "number"
  ) {
    throw new TypeError(`${name} must be an array-like of numbers`);
  }
  const length = (value as { length: number }).length;
  if (!Number.isInteger(length) || length < 0) {
    throw new TypeError(`${name} length must be a non-negative integer`);
  }
  return value as ArrayLike<number>;
}

function checkColorComponent(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  if (!Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < 0 || value > 255) {
    throw new RangeError(`${name} must be between 0 and 255`);
  }
  return value;
}

function edgeKey(a: number, b: number): string {
  return a < b ? `${a},${b}` : `${b},${a}`;
}

function arrayCopy<T extends Float32Array | Uint32Array | Uint8Array>(
  source: unknown,
  ctor: new (length: number) => T,
  name: string,
  copy: boolean,
): T {
  if (!(source instanceof ctor)) {
    if (copy === false) {
      throw new TypeError(`${name} must be a ${ctor.name} when copy is false`);
    }
    const array = readArrayLike(source, name);
    const result = new ctor(array.length);
    for (let index = 0; index < array.length; index++) {
      result[index] = array[index] as number;
    }
    return result;
  }
  return (copy ? source.slice() : source) as T;
}

export class TriangleMesh implements Serializable {
  private _positions: Float32Array;
  private _indices: Uint32Array;
  private _normals: Float32Array | undefined;
  private _colors: Uint8Array | undefined;

  constructor(options: {
    positions: Float32Array | ArrayLike<number>;
    indices: Uint32Array | ArrayLike<number>;
    normals?: Float32Array;
    colors?: Uint8Array;
    copy?: boolean;
  }) {
    const input = assertVoxelOptions(options);
    const copy = input.copy === undefined ? true : input.copy;
    if (typeof copy !== "boolean") {
      throw new TypeError("copy must be a boolean");
    }
    const positions = arrayCopy(
      input.positions,
      Float32Array,
      "positions",
      copy,
    );
    const indices = arrayCopy(input.indices, Uint32Array, "indices", copy);
    if (positions.length % 3 !== 0) {
      throw new RangeError("positions length must be a multiple of 3");
    }
    if (indices.length % 3 !== 0) {
      throw new RangeError("indices length must be a multiple of 3");
    }
    for (let index = 0; index < positions.length; index++) {
      if (!Number.isFinite(positions[index])) {
        throw new TypeError(`positions[${index}] must be a finite number`);
      }
    }
    const vertexCount = positions.length / 3;
    for (let index = 0; index < indices.length; index++) {
      const vertex = indices[index] as number;
      if (!Number.isInteger(vertex) || vertex < 0) {
        throw new TypeError(`indices[${index}] must be a non-negative integer`);
      }
      if (vertex >= vertexCount) {
        throw new RangeError(`indices[${index}] is out of range`);
      }
    }
    let normals: Float32Array | undefined;
    if (input.normals !== undefined) {
      normals = arrayCopy(input.normals, Float32Array, "normals", copy);
      if (normals.length !== positions.length) {
        throw new RangeError("normals length must match positions length");
      }
      for (let index = 0; index < positions.length; index++) {
        if (!Number.isFinite(normals[index])) {
          throw new TypeError(`normals[${index}] must be a finite number`);
        }
      }
      for (let vertex = 0; vertex < vertexCount; vertex++) {
        const x = normals[3 * vertex] as number;
        const y = normals[3 * vertex + 1] as number;
        const z = normals[3 * vertex + 2] as number;
        const length = Math.hypot(x, y, z);
        if (length !== 0 && Math.abs(length - 1) > NORMAL_TOLERANCE) {
          throw new RangeError(`normal at vertex ${vertex} must be unit length`);
        }
      }
    }
    let colors: Uint8Array | undefined;
    if (input.colors !== undefined) {
      colors = arrayCopy(input.colors, Uint8Array, "colors", copy);
      if (colors.length !== positions.length) {
        throw new RangeError("colors length must match positions length");
      }
      for (let index = 0; index < colors.length; index++) {
        const value = colors[index] as number;
        if (!Number.isInteger(value) || value < 0 || value > 255) {
          throw new TypeError(`colors[${index}] must be an integer in 0..255`);
        }
      }
    }
    this._positions = positions;
    this._indices = indices;
    this._normals = normals;
    this._colors = colors;
  }

  get positions(): Float32Array {
    return this._positions;
  }

  get indices(): Uint32Array {
    return this._indices;
  }

  get normals(): Float32Array | undefined {
    return this._normals;
  }

  get colors(): Uint8Array | undefined {
    return this._colors;
  }

  get vertexCount(): number {
    return this._positions.length / 3;
  }

  get faceCount(): number {
    return this._indices.length / 3;
  }

  private _vertex(index: number): [number, number, number] {
    const base = index * 3;
    return [
      this._positions[base] as number,
      this._positions[base + 1] as number,
      this._positions[base + 2] as number,
    ];
  }

  static fromEditableMesh(mesh: EditableMeshData): TriangleMesh {
    const input = assertVoxelOptions(mesh, "mesh");
    const vertices = input.vertices;
    const triangles = input.triangles;
    if (!Array.isArray(vertices) || !Array.isArray(triangles)) {
      throw new TypeError("mesh vertices and triangles must be arrays");
    }
    const positions = new Float32Array(vertices.length * 3);
    for (let index = 0; index < vertices.length; index++) {
      const vertex = readVec3(vertices[index], `vertices[${index}]`);
      positions[3 * index] = vertex[0];
      positions[3 * index + 1] = vertex[1];
      positions[3 * index + 2] = vertex[2];
    }
    const indices = new Uint32Array(triangles.length * 3);
    for (let face = 0; face < triangles.length; face++) {
      const triangle = triangles[face];
      if (!Array.isArray(triangle) || triangle.length !== 3) {
        throw new TypeError(`triangles[${face}] must have length 3`);
      }
      for (let corner = 0; corner < 3; corner++) {
        const value = triangle[corner];
        if (typeof value !== "number" || !Number.isInteger(value) || value < 0) {
          throw new TypeError(
            `triangles[${face}][${corner}] must be a non-negative integer`,
          );
        }
        if (value >= vertices.length) {
          throw new RangeError(`triangles[${face}][${corner}] is out of range`);
        }
        indices[3 * face + corner] = value;
      }
    }
    return new TriangleMesh({ positions, indices, copy: false });
  }

  toEditableMesh(): EditableMeshData {
    const vertices: Vec3[] = [];
    for (let vertex = 0; vertex < this.vertexCount; vertex++) {
      vertices.push(this._vertex(vertex));
    }
    const triangles: [number, number, number][] = [];
    for (let face = 0; face < this.faceCount; face++) {
      const base = face * 3;
      triangles.push([
        this._indices[base] as number,
        this._indices[base + 1] as number,
        this._indices[base + 2] as number,
      ]);
    }
    return { vertices, triangles };
  }

  computeNormals(weighting: "area" | "angle" = "area"): this {
    if (weighting !== "area" && weighting !== "angle") {
      throw new TypeError("weighting must be 'area' or 'angle'");
    }
    const normals = new Float32Array(this._positions.length);
    for (let face = 0; face < this.faceCount; face++) {
      const base = face * 3;
      const ia = this._indices[base] as number;
      const ib = this._indices[base + 1] as number;
      const ic = this._indices[base + 2] as number;
      const a = this._vertex(ia);
      const b = this._vertex(ib);
      const c = this._vertex(ic);
      const ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
      const ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
      const crossX = ab[1] * ac[2] - ab[2] * ac[1];
      const crossY = ab[2] * ac[0] - ab[0] * ac[2];
      const crossZ = ab[0] * ac[1] - ab[1] * ac[0];
      const doubleArea = Math.hypot(crossX, crossY, crossZ);
      if (doubleArea === 0) {
        continue;
      }
      const unit = [crossX / doubleArea, crossY / doubleArea, crossZ / doubleArea];
      if (weighting === "area") {
        const weight = doubleArea / 2;
        for (const vertex of [ia, ib, ic]) {
          normals[3 * vertex] += unit[0] * weight;
          normals[3 * vertex + 1] += unit[1] * weight;
          normals[3 * vertex + 2] += unit[2] * weight;
        }
      } else {
        const vertices = [ia, ib, ic];
        const points = [a, b, c];
        for (let corner = 0; corner < 3; corner++) {
          const p = points[corner] as [number, number, number];
          const pPrev = points[(corner + 2) % 3] as [number, number, number];
          const pNext = points[(corner + 1) % 3] as [number, number, number];
          const e1 = [pPrev[0] - p[0], pPrev[1] - p[1], pPrev[2] - p[2]];
          const e2 = [pNext[0] - p[0], pNext[1] - p[1], pNext[2] - p[2]];
          const len1 = Math.hypot(e1[0], e1[1], e1[2]);
          const len2 = Math.hypot(e2[0], e2[1], e2[2]);
          if (len1 === 0 || len2 === 0) {
            continue;
          }
          const cos =
            (e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2]) / (len1 * len2);
          const angle = Math.acos(Math.max(-1, Math.min(1, cos)));
          const vertex = vertices[corner] as number;
          normals[3 * vertex] += unit[0] * angle;
          normals[3 * vertex + 1] += unit[1] * angle;
          normals[3 * vertex + 2] += unit[2] * angle;
        }
      }
    }
    for (let vertex = 0; vertex < this.vertexCount; vertex++) {
      const base = vertex * 3;
      const x = normals[base] as number;
      const y = normals[base + 1] as number;
      const z = normals[base + 2] as number;
      const length = Math.hypot(x, y, z);
      if (length > 0) {
        normals[base] = x / length;
        normals[base + 1] = y / length;
        normals[base + 2] = z / length;
      }
    }
    this._normals = normals;
    return this;
  }

  weld(tolerance = 1e-6): TriangleMesh {
    const tol = assertNonNegativeNumber(tolerance, "tolerance");
    const count = this.vertexCount;
    const parent = new Int32Array(count);
    for (let index = 0; index < count; index++) {
      parent[index] = index;
    }
    const find = (index: number): number => {
      let root = index;
      while ((parent[root] as number) !== root) {
        root = parent[root] as number;
      }
      let current = index;
      while ((parent[current] as number) !== current) {
        const next = parent[current] as number;
        parent[current] = root;
        current = next;
      }
      return root;
    };
    const unionMin = (a: number, b: number): void => {
      const ra = find(a);
      const rb = find(b);
      if (ra === rb) {
        return;
      }
      if (ra < rb) {
        parent[rb] = ra;
      } else {
        parent[ra] = rb;
      }
    };
    if (tol === 0) {
      const exact = new Map<string, number>();
      for (let index = 0; index < count; index++) {
        const base = index * 3;
        const key = `${this._positions[base]},${this._positions[base + 1]},${this._positions[base + 2]}`;
        const previous = exact.get(key);
        if (previous === undefined) {
          exact.set(key, index);
        } else {
          unionMin(index, previous);
        }
      }
    } else {
      const cells = new HashMap<string, number[]>();
      for (let index = 0; index < count; index++) {
        const base = index * 3;
        const x = this._positions[base] as number;
        const y = this._positions[base + 1] as number;
        const z = this._positions[base + 2] as number;
        const cx = Math.floor(x / tol);
        const cy = Math.floor(y / tol);
        const cz = Math.floor(z / tol);
        for (let ox = -1; ox <= 1; ox++) {
          for (let oy = -1; oy <= 1; oy++) {
            for (let oz = -1; oz <= 1; oz++) {
              const key = `${cx + ox},${cy + oy},${cz + oz}`;
              const bucket = cells.get(key);
              if (bucket === undefined) {
                continue;
              }
              for (const previous of bucket) {
                const prevBase = previous * 3;
                const dx = Math.abs(x - (this._positions[prevBase] as number));
                const dy = Math.abs(y - (this._positions[prevBase + 1] as number));
                const dz = Math.abs(z - (this._positions[prevBase + 2] as number));
                if (Math.max(dx, dy, dz) <= tol) {
                  unionMin(index, previous);
                }
              }
            }
          }
        }
        const cellKey = `${cx},${cy},${cz}`;
        const bucket = cells.get(cellKey);
        if (bucket === undefined) {
          cells.set(cellKey, [index]);
        } else {
          bucket.push(index);
        }
      }
    }
    const rootToNew = new Map<number, number>();
    const newPositions: number[] = [];
    const newNormals: number[] = [];
    const newColors: number[] = [];
    const vertexMap = new Int32Array(count);
    for (let index = 0; index < count; index++) {
      const root = find(index);
      let mapped = rootToNew.get(root);
      if (mapped === undefined) {
        mapped = rootToNew.size;
        rootToNew.set(root, mapped);
        const base = root * 3;
        newPositions.push(
          this._positions[base] as number,
          this._positions[base + 1] as number,
          this._positions[base + 2] as number,
        );
        if (this._normals !== undefined) {
          newNormals.push(
            this._normals[base] as number,
            this._normals[base + 1] as number,
            this._normals[base + 2] as number,
          );
        }
        if (this._colors !== undefined) {
          newColors.push(
            this._colors[base] as number,
            this._colors[base + 1] as number,
            this._colors[base + 2] as number,
          );
        }
      }
      vertexMap[index] = mapped;
    }
    const newIndices: number[] = [];
    for (let face = 0; face < this.faceCount; face++) {
      const base = face * 3;
      const a = vertexMap[this._indices[base] as number] as number;
      const b = vertexMap[this._indices[base + 1] as number] as number;
      const c = vertexMap[this._indices[base + 2] as number] as number;
      if (a === b || b === c || a === c) {
        continue;
      }
      newIndices.push(a, b, c);
    }
    return new TriangleMesh({
      positions: Float32Array.from(newPositions),
      indices: Uint32Array.from(newIndices),
      normals: this._normals === undefined ? undefined : Float32Array.from(newNormals),
      colors: this._colors === undefined ? undefined : Uint8Array.from(newColors),
      copy: false,
    });
  }

  removeDegenerate(areaEpsilon = 0): TriangleMesh {
    const epsilon = assertNonNegativeNumber(areaEpsilon, "areaEpsilon");
    const kept: number[] = [];
    for (let face = 0; face < this.faceCount; face++) {
      const base = face * 3;
      const ia = this._indices[base] as number;
      const ib = this._indices[base + 1] as number;
      const ic = this._indices[base + 2] as number;
      if (ia === ib || ib === ic || ia === ic) {
        continue;
      }
      const a = this._vertex(ia);
      const b = this._vertex(ib);
      const c = this._vertex(ic);
      const abx = b[0] - a[0];
      const aby = b[1] - a[1];
      const abz = b[2] - a[2];
      const acx = c[0] - a[0];
      const acy = c[1] - a[1];
      const acz = c[2] - a[2];
      const crossX = aby * acz - abz * acy;
      const crossY = abz * acx - abx * acz;
      const crossZ = abx * acy - aby * acx;
      const area = 0.5 * Math.hypot(crossX, crossY, crossZ);
      if (area <= epsilon) {
        continue;
      }
      kept.push(ia, ib, ic);
    }
    return new TriangleMesh({
      positions: this._positions,
      indices: Uint32Array.from(kept),
      normals: this._normals,
      colors: this._colors,
      copy: true,
    });
  }

  components(): { count: number; faceLabels: Int32Array } {
    const uf = new UnionFind<number>();
    for (let vertex = 0; vertex < this.vertexCount; vertex++) {
      uf.makeSet(vertex);
    }
    for (let face = 0; face < this.faceCount; face++) {
      const base = face * 3;
      const a = this._indices[base] as number;
      const b = this._indices[base + 1] as number;
      const c = this._indices[base + 2] as number;
      uf.union(a, b);
      uf.union(a, c);
    }
    const rootToId = new Map<number, number>();
    const labels = new Int32Array(this.faceCount);
    for (let face = 0; face < this.faceCount; face++) {
      const root = uf.find(this._indices[face * 3] as number);
      let id = rootToId.get(root);
      if (id === undefined) {
        id = rootToId.size;
        rootToId.set(root, id);
      }
      labels[face] = id;
    }
    let count = rootToId.size;
    for (let vertex = 0; vertex < this.vertexCount; vertex++) {
      const root = uf.find(vertex);
      if (!rootToId.has(root)) {
        rootToId.set(root, count++);
      }
    }
    return { count, faceLabels: labels };
  }

  bounds(): { min: Vec3; max: Vec3 } | undefined {
    if (this.vertexCount === 0) {
      return undefined;
    }
    let minX = Number.POSITIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let minZ = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;
    let maxZ = Number.NEGATIVE_INFINITY;
    for (let vertex = 0; vertex < this.vertexCount; vertex++) {
      const base = vertex * 3;
      const x = this._positions[base] as number;
      const y = this._positions[base + 1] as number;
      const z = this._positions[base + 2] as number;
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;
    }
    return { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] };
  }

  area(): number {
    let total = 0;
    for (let face = 0; face < this.faceCount; face++) {
      const base = face * 3;
      const a = this._vertex(this._indices[base] as number);
      const b = this._vertex(this._indices[base + 1] as number);
      const c = this._vertex(this._indices[base + 2] as number);
      const abx = b[0] - a[0];
      const aby = b[1] - a[1];
      const abz = b[2] - a[2];
      const acx = c[0] - a[0];
      const acy = c[1] - a[1];
      const acz = c[2] - a[2];
      const crossX = aby * acz - abz * acy;
      const crossY = abz * acx - abx * acz;
      const crossZ = abx * acy - aby * acx;
      total += 0.5 * Math.hypot(crossX, crossY, crossZ);
    }
    return total;
  }

  volume(): number {
    let total = 0;
    for (let face = 0; face < this.faceCount; face++) {
      const base = face * 3;
      const a = this._vertex(this._indices[base] as number);
      const b = this._vertex(this._indices[base + 1] as number);
      const c = this._vertex(this._indices[base + 2] as number);
      const crossX = b[1] * c[2] - b[2] * c[1];
      const crossY = b[2] * c[0] - b[0] * c[2];
      const crossZ = b[0] * c[1] - b[1] * c[0];
      total += (a[0] * crossX + a[1] * crossY + a[2] * crossZ) / 6;
    }
    return total;
  }

  transform(pose: SE3): TriangleMesh {
    if (!(pose instanceof SE3)) {
      throw new TypeError("pose must be an SE3");
    }
    const positions = new Float32Array(this._positions.length);
    for (let vertex = 0; vertex < this.vertexCount; vertex++) {
      const base = vertex * 3;
      const point = pose.apply([
        this._positions[base] as number,
        this._positions[base + 1] as number,
        this._positions[base + 2] as number,
      ]);
      positions[base] = point[0];
      positions[base + 1] = point[1];
      positions[base + 2] = point[2];
    }
    let normals: Float32Array | undefined;
    if (this._normals !== undefined) {
      normals = new Float32Array(this._normals.length);
      for (let vertex = 0; vertex < this.vertexCount; vertex++) {
        const base = vertex * 3;
        const normal = pose.rotation.apply([
          this._normals[base] as number,
          this._normals[base + 1] as number,
          this._normals[base + 2] as number,
        ]);
        normals[base] = normal[0];
        normals[base + 1] = normal[1];
        normals[base + 2] = normal[2];
      }
    }
    return new TriangleMesh({
      positions,
      indices: this._indices,
      normals,
      colors: this._colors,
      copy: true,
    });
  }

  isWatertight(): boolean {
    if (this.faceCount === 0) {
      return true;
    }
    const edges = new HashMap<string, number>();
    for (let face = 0; face < this.faceCount; face++) {
      const base = face * 3;
      const a = this._indices[base] as number;
      const b = this._indices[base + 1] as number;
      const c = this._indices[base + 2] as number;
      if (a === b || b === c || a === c) {
        return false;
      }
      for (const [u, v] of [
        [a, b],
        [b, c],
        [c, a],
      ] as const) {
        const key = edgeKey(u, v);
        const count = edges.get(key);
        if (count === undefined) {
          edges.set(key, 1);
        } else if (count >= 2) {
          return false;
        } else {
          edges.set(key, count + 1);
        }
      }
    }
    for (const count of edges.values()) {
      if (count !== 2) {
        return false;
      }
    }
    return true;
  }

  toHalfEdge(): HalfEdgeMesh {
    return HalfEdgeMesh.fromTriangles(this._positions, this._indices);
  }

  validate(): true | string {
    if (!(this._positions instanceof Float32Array)) {
      return "positions must be a Float32Array";
    }
    if (!(this._indices instanceof Uint32Array)) {
      return "indices must be a Uint32Array";
    }
    if (this._positions.length % 3 !== 0) {
      return "positions length must be a multiple of 3";
    }
    if (this._indices.length % 3 !== 0) {
      return "indices length must be a multiple of 3";
    }
    const vertexCount = this._positions.length / 3;
    for (let index = 0; index < this._positions.length; index++) {
      if (!Number.isFinite(this._positions[index])) {
        return `positions[${index}] must be finite`;
      }
    }
    for (let index = 0; index < this._indices.length; index++) {
      const vertex = this._indices[index] as number;
      if (!Number.isInteger(vertex) || vertex < 0 || vertex >= vertexCount) {
        return `indices[${index}] is out of range`;
      }
    }
    if (this._normals !== undefined) {
      if (!(this._normals instanceof Float32Array)) {
        return "normals must be a Float32Array";
      }
      if (this._normals.length !== this._positions.length) {
        return "normals length must match positions length";
      }
      for (let index = 0; index < this._normals.length; index++) {
        if (!Number.isFinite(this._normals[index])) {
          return `normals[${index}] must be finite`;
        }
      }
      for (let vertex = 0; vertex < vertexCount; vertex++) {
        const base = vertex * 3;
        const length = Math.hypot(
          this._normals[base] as number,
          this._normals[base + 1] as number,
          this._normals[base + 2] as number,
        );
        if (length !== 0 && Math.abs(length - 1) > NORMAL_TOLERANCE) {
          return `normal at vertex ${vertex} must be unit length`;
        }
      }
    }
    if (this._colors !== undefined) {
      if (!(this._colors instanceof Uint8Array)) {
        return "colors must be a Uint8Array";
      }
      if (this._colors.length !== this._positions.length) {
        return "colors length must match positions length";
      }
      for (let index = 0; index < this._colors.length; index++) {
        const value = this._colors[index] as number;
        if (!Number.isInteger(value) || value < 0 || value > 255) {
          return `colors[${index}] must be an integer in 0..255`;
        }
      }
    }
    return true;
  }

  serialize(): string {
    const payload: Record<string, unknown> = {
      positions: Array.from(this._positions),
      indices: Array.from(this._indices),
    };
    if (this._normals !== undefined) {
      payload.normals = Array.from(this._normals);
    }
    if (this._colors !== undefined) {
      payload.colors = Array.from(this._colors);
    }
    return serializeRecord("TriangleMesh", payload);
  }

  static deserialize(json: unknown): TriangleMesh {
    const record = parseSerialized(json, "TriangleMesh");
    const positionsRaw = readArray(record, "positions");
    const indicesRaw = readArray(record, "indices");
    if (positionsRaw.length % 3 !== 0) {
      throw new TypeError("positions must have a length divisible by 3");
    }
    if (indicesRaw.length % 3 !== 0) {
      throw new TypeError("indices must have a length divisible by 3");
    }
    const positions = new Float32Array(positionsRaw.length);
    for (let index = 0; index < positionsRaw.length; index++) {
      positions[index] = readNumberValue(
        positionsRaw[index],
        `positions[${index}]`,
      );
    }
    const indices = new Uint32Array(indicesRaw.length);
    for (let index = 0; index < indicesRaw.length; index++) {
      const value = readNumberValue(indicesRaw[index], `indices[${index}]`);
      if (!Number.isInteger(value) || value < 0) {
        throw new TypeError(`indices[${index}] must be a non-negative integer`);
      }
      indices[index] = value;
    }
    let normals: Float32Array | undefined;
    if (record.normals !== undefined) {
      const raw = readArray(record, "normals");
      if (raw.length !== positions.length) {
        throw new TypeError("normals length must match positions length");
      }
      normals = new Float32Array(raw.length);
      for (let index = 0; index < raw.length; index++) {
        normals[index] = readNumberValue(raw[index], `normals[${index}]`);
      }
    }
    let colors: Uint8Array | undefined;
    if (record.colors !== undefined) {
      const raw = readArray(record, "colors");
      if (raw.length !== positions.length) {
        throw new TypeError("colors length must match positions length");
      }
      colors = new Uint8Array(raw.length);
      for (let index = 0; index < raw.length; index++) {
        const value = raw[index];
        if (typeof value !== "number" || !Number.isInteger(value) || value < 0 || value > 255) {
          throw new TypeError(`colors[${index}] must be an integer in 0..255`);
        }
        colors[index] = value;
      }
    }
    try {
      const mesh = new TriangleMesh({
        positions,
        indices,
        normals,
        colors,
        copy: false,
      });
      const issue = mesh.validate();
      if (issue !== true) {
        throw new TypeError(issue);
      }
      return mesh;
    } catch (error) {
      if (error instanceof TypeError) {
        throw error;
      }
      throw new TypeError(error instanceof Error ? error.message : "invalid mesh");
    }
  }
}

export interface IsoFieldSample {
  value: number;
  weight: number;
}

const CUBE_CORNERS: readonly (readonly [number, number, number])[] = [
  [0, 0, 0],
  [1, 0, 0],
  [0, 1, 0],
  [1, 1, 0],
  [0, 0, 1],
  [1, 0, 1],
  [0, 1, 1],
  [1, 1, 1],
];

const CUBE_EDGE_CORNERS: readonly (readonly [number, number])[] = [
  [0, 1],
  [2, 3],
  [4, 5],
  [6, 7],
  [0, 2],
  [1, 3],
  [4, 6],
  [5, 7],
  [0, 4],
  [1, 5],
  [2, 6],
  [3, 7],
];

const CUBE_EDGE_LOOKUP = new Map<number, number>();
for (let edge = 0; edge < CUBE_EDGE_CORNERS.length; edge++) {
  const [a, b] = CUBE_EDGE_CORNERS[edge] as readonly [number, number];
  const low = Math.min(a, b);
  const high = Math.max(a, b);
  CUBE_EDGE_LOOKUP.set(low * 8 + high, edge);
}

const CUBE_FACES: readonly (readonly [number, number, number, number])[] = [
  [0, 4, 6, 2],
  [1, 3, 7, 5],
  [0, 1, 5, 4],
  [2, 6, 7, 3],
  [0, 2, 3, 1],
  [4, 5, 7, 6],
];

const CUBE_EDGE_FACES: number[][] = Array.from({ length: 12 }, () => []);
for (let face = 0; face < CUBE_FACES.length; face++) {
  const corners = CUBE_FACES[face] as readonly [number, number, number, number];
  for (let side = 0; side < 4; side++) {
    const a = corners[side] as number;
    const b = corners[(side + 1) % 4] as number;
    const low = Math.min(a, b);
    const high = Math.max(a, b);
    const edge = CUBE_EDGE_LOOKUP.get(low * 8 + high) as number;
    (CUBE_EDGE_FACES[edge] as number[]).push(face);
  }
}

function cubeEdgeId(a: number, b: number): number {
  const low = Math.min(a, b);
  const high = Math.max(a, b);
  return CUBE_EDGE_LOOKUP.get(low * 8 + high) as number;
}

function cubeEdgesShareFace(a: number, b: number): boolean {
  for (const face of CUBE_EDGE_FACES[a] as number[]) {
    if ((CUBE_EDGE_FACES[b] as number[]).includes(face)) {
      return true;
    }
  }
  return false;
}

export function buildIsoSurface(
  cubes: Iterable<readonly [number, number, number]>,
  lookup: (x: number, y: number, z: number) => IsoFieldSample | undefined,
  isoLevel: number,
  minWeight: number,
  worldPosition: (x: number, y: number, z: number) => [number, number, number],
): TriangleMesh {
  assertFiniteNumber(isoLevel, "isoLevel");
  assertFiniteNumber(minWeight, "minWeight");
  const vertexPositions: number[] = [];
  const triangleIndices: number[] = [];
  const vertexCache = new Map<string, number>();
  const cornerCoords: Array<[number, number, number]> = new Array(8);
  const cornerValues = new Float64Array(8);
  const cornerWorld: Array<[number, number, number]> = new Array(8);
  const cornerInside = new Uint8Array(8);

  const vertexFor = (ai: number, bi: number): number => {
    const aCoord = cornerCoords[ai] as [number, number, number];
    const bCoord = cornerCoords[bi] as [number, number, number];
    const aValue = cornerValues[ai] as number;
    const bValue = cornerValues[bi] as number;
    let key: string;
    let point: [number, number, number];
    if (aValue === isoLevel) {
      key = `v:${aCoord[0]},${aCoord[1]},${aCoord[2]}`;
      point = cornerWorld[ai] as [number, number, number];
    } else if (bValue === isoLevel) {
      key = `v:${bCoord[0]},${bCoord[1]},${bCoord[2]}`;
      point = cornerWorld[bi] as [number, number, number];
    } else {
      const aKey = `${aCoord[0]},${aCoord[1]},${aCoord[2]}`;
      const bKey = `${bCoord[0]},${bCoord[1]},${bCoord[2]}`;
      const ordered = aKey < bKey ? [aKey, bKey] : [bKey, aKey];
      key = `e:${ordered[0]}|${ordered[1]}`;
      const existing = vertexCache.get(key);
      if (existing !== undefined) {
        return existing;
      }
      const t = (isoLevel - aValue) / (bValue - aValue);
      const aWorld = cornerWorld[ai] as [number, number, number];
      const bWorld = cornerWorld[bi] as [number, number, number];
      point = [
        aWorld[0] + t * (bWorld[0] - aWorld[0]),
        aWorld[1] + t * (bWorld[1] - aWorld[1]),
        aWorld[2] + t * (bWorld[2] - aWorld[2]),
      ];
      const index = vertexPositions.length / 3;
      vertexPositions.push(point[0], point[1], point[2]);
      vertexCache.set(key, index);
      return index;
    }
    const existing = vertexCache.get(key);
    if (existing !== undefined) {
      return existing;
    }
    const index = vertexPositions.length / 3;
    vertexPositions.push(point[0], point[1], point[2]);
    vertexCache.set(key, index);
    return index;
  };

  const pushTriangle = (ia: number, ib: number, ic: number): void => {
    if (ia === ib || ib === ic || ia === ic) {
      return;
    }
    const ax = vertexPositions[ia * 3] as number;
    const ay = vertexPositions[ia * 3 + 1] as number;
    const az = vertexPositions[ia * 3 + 2] as number;
    const bx = vertexPositions[ib * 3] as number;
    const by = vertexPositions[ib * 3 + 1] as number;
    const bz = vertexPositions[ib * 3 + 2] as number;
    const cx = vertexPositions[ic * 3] as number;
    const cy = vertexPositions[ic * 3 + 1] as number;
    const cz = vertexPositions[ic * 3 + 2] as number;
    const abx = bx - ax;
    const aby = by - ay;
    const abz = bz - az;
    const acx = cx - ax;
    const acy = cy - ay;
    const acz = cz - az;
    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;
    if (nx * nx + ny * ny + nz * nz === 0) {
      return;
    }
    triangleIndices.push(ia, ib, ic);
  };

  const nextEdge = new Int32Array(12);
  const previousEdge = new Int32Array(12);
  const visitedEdge = new Uint8Array(12);
  const cubeEdgeVertices = new Int32Array(12);
  const usedEdges = new Uint8Array(12);

  for (const cube of cubes) {
    const [cx, cy, cz] = cube;
    let allInside = true;
    let allOutside = true;
    let valid = true;
    for (let corner = 0; corner < 8; corner++) {
      const offset = CUBE_CORNERS[corner] as readonly [number, number, number];
      const gx = cx + offset[0];
      const gy = cy + offset[1];
      const gz = cz + offset[2];
      const sample = lookup(gx, gy, gz);
      if (sample === undefined || sample.weight < minWeight) {
        valid = false;
        break;
      }
      cornerCoords[corner] = [gx, gy, gz];
      cornerValues[corner] = sample.value;
      cornerWorld[corner] = worldPosition(gx, gy, gz);
      const inside = sample.value < isoLevel;
      cornerInside[corner] = inside ? 1 : 0;
      if (inside) {
        allOutside = false;
      } else {
        allInside = false;
      }
    }
    if (!valid || allInside || allOutside) {
      continue;
    }
    nextEdge.fill(-1);
    previousEdge.fill(-1);
    visitedEdge.fill(0);
    cubeEdgeVertices.fill(-1);
    usedEdges.fill(0);
    let conflict = false;
    const addSegment = (from: number, to: number): void => {
      if (from === to) {
        return;
      }
      if (nextEdge[from] !== -1 || previousEdge[to] !== -1) {
        conflict = true;
        return;
      }
      nextEdge[from] = to;
      previousEdge[to] = from;
      usedEdges[from] = 1;
      usedEdges[to] = 1;
    };
    for (const face of CUBE_FACES) {
      const edgeIds = [
        cubeEdgeId(face[0], face[1]),
        cubeEdgeId(face[1], face[2]),
        cubeEdgeId(face[2], face[3]),
        cubeEdgeId(face[3], face[0]),
      ];
      const crossings: number[] = [];
      const enters: boolean[] = [];
      for (let side = 0; side < 4; side++) {
        const c0 = face[side] as number;
        const c1 = face[(side + 1) % 4] as number;
        const inside0 = cornerInside[c0] === 1;
        const inside1 = cornerInside[c1] === 1;
        if (inside0 !== inside1) {
          crossings.push(side);
          enters[side] = !inside0 && inside1;
        }
      }
      if (crossings.length === 2) {
        const first = crossings[0] as number;
        const second = crossings[1] as number;
        if (enters[first]) {
          addSegment(edgeIds[first] as number, edgeIds[second] as number);
        } else {
          addSegment(edgeIds[second] as number, edgeIds[first] as number);
        }
      } else if (crossings.length === 4) {
        const coordKey = (corner: number): string => {
          const coord = cornerCoords[corner] as [number, number, number];
          return `${coord[0]},${coord[1]},${coord[2]}`;
        };
        const pair02 = [coordKey(face[0]), coordKey(face[2])].sort().join("|");
        const pair13 = [coordKey(face[1]), coordKey(face[3])].sort().join("|");
        const diagonal = pair02 < pair13 ? [0, 2] : [1, 3];
        for (const cornerPosition of diagonal) {
          const previousSide = (cornerPosition + 3) % 4;
          const nextSide = cornerPosition;
          const corner = face[cornerPosition] as number;
          if (cornerInside[corner] === 1) {
            addSegment(
              edgeIds[previousSide] as number,
              edgeIds[nextSide] as number,
            );
          } else {
            addSegment(
              edgeIds[nextSide] as number,
              edgeIds[previousSide] as number,
            );
          }
        }
      }
      if (conflict) {
        break;
      }
    }
    if (conflict) {
      continue;
    }
    for (let startEdge = 0; startEdge < 12; startEdge++) {
      if (usedEdges[startEdge] === 0 || visitedEdge[startEdge] !== 0) {
        continue;
      }
      const loopEdges: number[] = [];
      let current = startEdge;
      let closed = false;
      for (let guard = 0; guard < 13; guard++) {
        if (visitedEdge[current] !== 0) {
          closed = current === startEdge;
          break;
        }
        if (usedEdges[current] === 0) {
          break;
        }
        visitedEdge[current] = 1;
        loopEdges.push(current);
        const next = nextEdge[current] as number;
        if (next === -1) {
          break;
        }
        current = next;
      }
      if (!closed || loopEdges.length < 3) {
        continue;
      }
      const vertices: number[] = [];
      for (const edgeId of loopEdges) {
        let vertex = cubeEdgeVertices[edgeId] as number;
        if (vertex === -1) {
          const pair = CUBE_EDGE_CORNERS[edgeId] as readonly [number, number];
          vertex = vertexFor(pair[0], pair[1]);
          cubeEdgeVertices[edgeId] = vertex;
        }
        vertices.push(vertex);
      }
      const count = vertices.length;
      const allowed = (a: number, b: number): boolean => {
        if (a === b) {
          return false;
        }
        if ((a + 1) % count === b || (b + 1) % count === a) {
          return true;
        }
        return !cubeEdgesShareFace(loopEdges[a] as number, loopEdges[b] as number);
      };
      const dp: boolean[][] = Array.from({ length: count }, () =>
        new Array<boolean>(count).fill(false),
      );
      const split: number[][] = Array.from({ length: count }, () =>
        new Array<number>(count).fill(-1),
      );
      for (let span = 1; span < count; span++) {
        for (let start = 0; start + span < count; start++) {
          const end = start + span;
          if (span === 1) {
            dp[start][end] = true;
            continue;
          }
          if (!allowed(start, end)) {
            continue;
          }
          for (let mid = start + 1; mid < end; mid++) {
            if (
              dp[start][mid] === true &&
              dp[mid][end] === true &&
              allowed(start, mid) &&
              allowed(mid, end)
            ) {
              dp[start][end] = true;
              split[start][end] = mid;
              break;
            }
          }
        }
      }
      if (dp[0][count - 1] !== true) {
        continue;
      }
      const emit = (start: number, end: number): void => {
        const mid = split[start][end] as number;
        if (mid < 0) {
          return;
        }
        emit(start, mid);
        emit(mid, end);
        pushTriangle(
          vertices[start] as number,
          vertices[mid] as number,
          vertices[end] as number,
        );
      };
      emit(0, count - 1);
    }
  }
  const mesh = new TriangleMesh({
    positions: Float32Array.from(vertexPositions),
    indices: Uint32Array.from(triangleIndices),
    copy: false,
  });
  mesh.computeNormals("area");
  return mesh;
}

interface HalfEdgeTriangle {
  faceId: number;
  a: number;
  b: number;
  c: number;
}

interface LaplacianWeights {
  neighbors: Array<Array<{ vertex: number; weight: number }>>;
  denominator: Float64Array;
}

export class HalfEdgeMesh implements Serializable {
  private _positions: number[] = [];
  private _vertexAlive: boolean[] = [];
  private _outgoing: number[] = [];
  private _twin: number[] = [];
  private _next: number[] = [];
  private _prev: number[] = [];
  private _origin: number[] = [];
  private _faceOf: number[] = [];
  private _halfAlive: boolean[] = [];
  private _faceStart: number[] = [];
  private _faceAlive: boolean[] = [];

  private constructor() {}

  static fromTriangles(
    positions: ArrayLike<number>,
    indices: ArrayLike<number>,
  ): HalfEdgeMesh {
    const pos = readArrayLike(positions, "positions");
    if (pos.length % 3 !== 0) {
      throw new RangeError("positions length must be a multiple of 3");
    }
    const vertexCount = pos.length / 3;
    const mesh = new HalfEdgeMesh();
    mesh._positions = new Array(pos.length);
    for (let index = 0; index < pos.length; index++) {
      const value = pos[index];
      if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new TypeError(`positions[${index}] must be a finite number`);
      }
      mesh._positions[index] = value;
    }
    mesh._vertexAlive = new Array(vertexCount).fill(true);
    const idx = readArrayLike(indices, "indices");
    if (idx.length % 3 !== 0) {
      throw new RangeError("indices length must be a multiple of 3");
    }
    const triangles: HalfEdgeTriangle[] = [];
    const faceCount = idx.length / 3;
    for (let face = 0; face < faceCount; face++) {
      const corners: number[] = [];
      for (let corner = 0; corner < 3; corner++) {
        const value = idx[face * 3 + corner];
        if (typeof value !== "number" || !Number.isInteger(value) || value < 0) {
          throw new TypeError(
            `indices[${face * 3 + corner}] must be a non-negative integer`,
          );
        }
        if (value >= vertexCount) {
          throw new RangeError(`indices[${face * 3 + corner}] is out of range`);
        }
        corners.push(value);
      }
      const [a, b, c] = corners as [number, number, number];
      if (a === b || b === c || a === c) {
        const repeated = a === b || a === c ? a : b;
        throw new RangeError(
          `face ${face} is degenerate; vertex ${repeated} is repeated`,
        );
      }
      triangles.push({ faceId: face, a, b, c });
    }
    mesh._faceAlive = new Array(faceCount).fill(true);
    mesh._installTopology(triangles);
    return mesh;
  }

  private _installTopology(triangles: readonly HalfEdgeTriangle[]): void {
    const vertexSlots = this._vertexAlive.length;
    this._outgoing = new Array(vertexSlots).fill(-1);
    this._twin = [];
    this._next = [];
    this._prev = [];
    this._origin = [];
    this._faceOf = [];
    this._halfAlive = [];
    this._faceStart = new Array(this._faceAlive.length).fill(-1);
    const addHalf = (origin: number, face: number): number => {
      const id = this._origin.length;
      this._twin.push(-1);
      this._next.push(-1);
      this._prev.push(-1);
      this._origin.push(origin);
      this._faceOf.push(face);
      this._halfAlive.push(true);
      return id;
    };
    for (const triangle of triangles) {
      const f = triangle.faceId;
      if (!Number.isInteger(f) || f < 0 || f >= this._faceAlive.length || !this._faceAlive[f]) {
        throw new RangeError(`face ${f} is not live`);
      }
      if (this._faceStart[f] !== -1) {
        throw new RangeError(`face ${f} appears more than once`);
      }
      const h0 = addHalf(triangle.a, f);
      const h1 = addHalf(triangle.b, f);
      const h2 = addHalf(triangle.c, f);
      this._next[h0] = h1;
      this._prev[h1] = h0;
      this._next[h1] = h2;
      this._prev[h2] = h1;
      this._next[h2] = h0;
      this._prev[h0] = h2;
      this._faceStart[f] = h0;
    }
    interface EdgeUse {
      forward: number;
      backward: number;
    }
    const edges = new Map<string, EdgeUse>();
    for (let h = 0; h < this._origin.length; h++) {
      const u = this._origin[h] as number;
      const v = this._origin[this._next[h] as number] as number;
      const low = u < v ? u : v;
      const high = u < v ? v : u;
      const key = `${low},${high}`;
      let entry = edges.get(key);
      if (entry === undefined) {
        entry = { forward: -1, backward: -1 };
        edges.set(key, entry);
      }
      if (u < v) {
        if (entry.forward !== -1) {
          if (entry.backward !== -1) {
            throw new RangeError(
              `edge (${low}, ${high}) is shared by more than two faces`,
            );
          }
          throw new RangeError(
            `edge (${low}, ${high}) has inconsistent face orientation`,
          );
        }
        entry.forward = h;
      } else {
        if (entry.backward !== -1) {
          if (entry.forward !== -1) {
            throw new RangeError(
              `edge (${low}, ${high}) is shared by more than two faces`,
            );
          }
          throw new RangeError(
            `edge (${low}, ${high}) has inconsistent face orientation`,
          );
        }
        entry.backward = h;
      }
    }
    const boundary: number[] = [];
    for (const entry of edges.values()) {
      if (entry.forward !== -1 && entry.backward !== -1) {
        this._twin[entry.forward] = entry.backward;
        this._twin[entry.backward] = entry.forward;
      } else if (entry.forward !== -1) {
        const h = entry.forward;
        const destination = this._origin[this._next[h] as number] as number;
        const b = addHalf(destination, -1);
        this._twin[h] = b;
        this._twin[b] = h;
        boundary.push(b);
      } else if (entry.backward !== -1) {
        const h = entry.backward;
        const destination = this._origin[this._next[h] as number] as number;
        const b = addHalf(destination, -1);
        this._twin[h] = b;
        this._twin[b] = h;
        boundary.push(b);
      }
    }
    const boundaryOut = new Array<number>(vertexSlots).fill(-1);
    for (const b of boundary) {
      const origin = this._origin[b] as number;
      if (
        origin < 0 ||
        origin >= vertexSlots ||
        !this._vertexAlive[origin]
      ) {
        throw new RangeError(`half-edge origin ${origin} is not a live vertex`);
      }
      if (boundaryOut[origin] !== -1) {
        throw new RangeError(
          `vertex ${origin} has a non-manifold boundary fan`,
        );
      }
      boundaryOut[origin] = b;
    }
    for (const b of boundary) {
      const destination = this._origin[this._twin[b] as number] as number;
      const next = boundaryOut[destination] as number;
      if (next === -1) {
        throw new RangeError(
          `vertex ${destination} has a non-manifold boundary fan`,
        );
      }
      this._next[b] = next;
      if (this._prev[next] !== -1) {
        throw new RangeError(`vertex ${destination} has a non-manifold fan`);
      }
      this._prev[next] = b;
    }
    for (const b of boundary) {
      if (this._prev[b] === -1) {
        const vertex = this._origin[b] as number;
        throw new RangeError(`vertex ${vertex} has a non-manifold boundary fan`);
      }
    }
    const firstOutgoing = new Array<number>(vertexSlots).fill(-1);
    const outgoingCount = new Array<number>(vertexSlots).fill(0);
    for (let h = 0; h < this._origin.length; h++) {
      const vertex = this._origin[h] as number;
      if (
        vertex < 0 ||
        vertex >= vertexSlots ||
        !this._vertexAlive[vertex]
      ) {
        throw new RangeError(`half-edge origin ${vertex} is not a live vertex`);
      }
      if (firstOutgoing[vertex] === -1) {
        firstOutgoing[vertex] = h;
      }
      outgoingCount[vertex] = (outgoingCount[vertex] as number) + 1;
    }
    for (let vertex = 0; vertex < vertexSlots; vertex++) {
      const start = firstOutgoing[vertex] as number;
      if (start === -1) {
        continue;
      }
      let current = start;
      let count = 0;
      const limit = this._origin.length;
      do {
        const tw = this._twin[current] as number;
        if (tw < 0) {
          throw new RangeError(`vertex ${vertex} has a non-manifold fan`);
        }
        const next = this._next[tw] as number;
        if (next < 0 || this._origin[next] !== vertex) {
          throw new RangeError(`vertex ${vertex} has a non-manifold fan`);
        }
        current = next;
        count++;
        if (count > limit) {
          throw new RangeError(`vertex ${vertex} has a non-manifold fan`);
        }
      } while (current !== start);
      if (count !== outgoingCount[vertex]) {
        throw new RangeError(`vertex ${vertex} has a non-manifold fan`);
      }
      this._outgoing[vertex] =
        (boundaryOut[vertex] as number) !== -1
          ? (boundaryOut[vertex] as number)
          : start;
    }
    for (let face = 0; face < this._faceAlive.length; face++) {
      if (this._faceAlive[face] && this._faceStart[face] === -1) {
        throw new RangeError(`face ${face} has no triangles`);
      }
    }
  }

  private _refreshBoundaryLinks(): void {
    const vertexSlots = this._vertexAlive.length;
    const boundary: number[] = [];
    const firstOutgoing = new Array<number>(vertexSlots).fill(-1);
    for (let h = 0; h < this._origin.length; h++) {
      if (!this._halfAlive[h]) {
        continue;
      }
      const vertex = this._origin[h] as number;
      if (
        vertex < 0 ||
        vertex >= vertexSlots ||
        !this._vertexAlive[vertex]
      ) {
        throw new RangeError(`half-edge origin ${vertex} is not a live vertex`);
      }
      if (firstOutgoing[vertex] === -1) {
        firstOutgoing[vertex] = h;
      }
      if (this._faceOf[h] === -1) {
        boundary.push(h);
      }
    }
    const boundaryOut = new Array<number>(vertexSlots).fill(-1);
    for (const b of boundary) {
      const origin = this._origin[b] as number;
      if (boundaryOut[origin] !== -1) {
        throw new RangeError(`vertex ${origin} has a non-manifold boundary fan`);
      }
      boundaryOut[origin] = b;
      this._prev[b] = -1;
      this._next[b] = -1;
    }
    for (const b of boundary) {
      const destination = this._origin[this._twin[b] as number] as number;
      const next = boundaryOut[destination] as number;
      if (next === -1) {
        throw new RangeError(
          `vertex ${destination} has a non-manifold boundary fan`,
        );
      }
      this._next[b] = next;
      if (this._prev[next] !== -1) {
        throw new RangeError(`vertex ${destination} has a non-manifold fan`);
      }
      this._prev[next] = b;
    }
    for (const b of boundary) {
      if (this._prev[b] === -1) {
        const vertex = this._origin[b] as number;
        throw new RangeError(`vertex ${vertex} has a non-manifold boundary fan`);
      }
    }
    this._outgoing = new Array<number>(vertexSlots).fill(-1);
    for (let vertex = 0; vertex < vertexSlots; vertex++) {
      const first = firstOutgoing[vertex] as number;
      if (first === -1) {
        continue;
      }
      this._outgoing[vertex] =
        (boundaryOut[vertex] as number) !== -1
          ? (boundaryOut[vertex] as number)
          : first;
    }
  }

  get vertexCount(): number {
    let count = 0;
    for (const alive of this._vertexAlive) {
      if (alive) count++;
    }
    return count;
  }

  get faceCount(): number {
    let count = 0;
    for (const alive of this._faceAlive) {
      if (alive) count++;
    }
    return count;
  }

  get halfEdgeCount(): number {
    let count = 0;
    for (const alive of this._halfAlive) {
      if (alive) count++;
    }
    return count;
  }

  private _checkHalfEdge(h: number, name = "half-edge"): void {
    if (typeof h !== "number" || !Number.isInteger(h)) {
      throw new TypeError(`${name} must be an integer`);
    }
    if (h < 0 || h >= this._halfAlive.length) {
      throw new RangeError(`${name} ${h} is out of range`);
    }
    if (!this._halfAlive[h]) {
      throw new RangeError(`${name} ${h} is dead`);
    }
  }

  private _checkVertex(v: number, name = "vertex"): void {
    if (typeof v !== "number" || !Number.isInteger(v)) {
      throw new TypeError(`${name} must be an integer`);
    }
    if (v < 0 || v >= this._vertexAlive.length) {
      throw new RangeError(`${name} ${v} is out of range`);
    }
    if (!this._vertexAlive[v]) {
      throw new RangeError(`${name} ${v} is dead`);
    }
  }

  private _checkFace(f: number, name = "face"): void {
    if (typeof f !== "number" || !Number.isInteger(f)) {
      throw new TypeError(`${name} must be an integer`);
    }
    if (f < 0 || f >= this._faceAlive.length) {
      throw new RangeError(`${name} ${f} is out of range`);
    }
    if (!this._faceAlive[f]) {
      throw new RangeError(`${name} ${f} is dead`);
    }
  }

  twin(h: number): number {
    this._checkHalfEdge(h);
    return this._twin[h] as number;
  }

  next(h: number): number {
    this._checkHalfEdge(h);
    return this._next[h] as number;
  }

  prev(h: number): number {
    this._checkHalfEdge(h);
    return this._prev[h] as number;
  }

  origin(h: number): number {
    this._checkHalfEdge(h);
    return this._origin[h] as number;
  }

  face(h: number): number {
    this._checkHalfEdge(h);
    return this._faceOf[h] as number;
  }

  outgoing(v: number): number {
    this._checkVertex(v);
    return this._outgoing[v] as number;
  }

  position(v: number): [number, number, number] {
    this._checkVertex(v);
    const base = v * 3;
    return [
      this._positions[base] as number,
      this._positions[base + 1] as number,
      this._positions[base + 2] as number,
    ];
  }

  setPosition(v: number, position: Vec3): void {
    this._checkVertex(v);
    const point = readVec3(position, "position");
    const base = v * 3;
    this._positions[base] = point[0];
    this._positions[base + 1] = point[1];
    this._positions[base + 2] = point[2];
  }

  vertexRing(v: number): IterableIterator<number> {
    this._checkVertex(v);
    const result: number[] = [];
    const start = this._outgoing[v] as number;
    if (start === -1) {
      return result[Symbol.iterator]();
    }
    let current = start;
    const limit = this._origin.length + 1;
    let count = 0;
    do {
      const tw = this._twin[current] as number;
      if (tw < 0 || !this._halfAlive[tw]) {
        break;
      }
      result.push(this._origin[tw] as number);
      const previous = this._prev[current] as number;
      if (previous < 0 || !this._halfAlive[previous]) {
        break;
      }
      const nextCurrent = this._twin[previous] as number;
      if (nextCurrent < 0 || !this._halfAlive[nextCurrent]) {
        break;
      }
      current = nextCurrent;
      count++;
      if (count > limit) {
        break;
      }
    } while (current !== start);
    return result[Symbol.iterator]();
  }

  faceVertices(f: number): [number, number, number] {
    this._checkFace(f);
    const start = this._faceStart[f] as number;
    if (start < 0 || !this._halfAlive[start]) {
      throw new RangeError(`face ${f} has no half-edge`);
    }
    const second = this._next[start] as number;
    const third = this._next[second] as number;
    return [
      this._origin[start] as number,
      this._origin[second] as number,
      this._origin[third] as number,
    ];
  }

  isBoundaryVertex(v: number): boolean {
    this._checkVertex(v);
    const out = this._outgoing[v] as number;
    return out !== -1 && this._faceOf[out] === -1;
  }

  isBoundaryEdge(h: number): boolean {
    this._checkHalfEdge(h);
    const tw = this._twin[h] as number;
    return this._faceOf[h] === -1 || this._faceOf[tw] === -1;
  }

  boundaryLoops(): number[][] {
    const loops: number[][] = [];
    const visited = new Array<boolean>(this._halfAlive.length).fill(false);
    for (let h = 0; h < this._halfAlive.length; h++) {
      if (!this._halfAlive[h] || this._faceOf[h] !== -1 || visited[h]) {
        continue;
      }
      const loop: number[] = [];
      let current = h;
      let guard = 0;
      while (true) {
        if (
          current < 0 ||
          current >= this._halfAlive.length ||
          !this._halfAlive[current] ||
          visited[current]
        ) {
          break;
        }
        visited[current] = true;
        loop.push(this._origin[current] as number);
        current = this._next[current] as number;
        if (current === h || ++guard > this._halfAlive.length) {
          break;
        }
      }
      if (loop.length > 0) {
        loops.push(loop);
      }
    }
    return loops;
  }

  valence(v: number): number {
    this._checkVertex(v);
    const start = this._outgoing[v] as number;
    if (start === -1) {
      return 0;
    }
    let count = 0;
    let current = start;
    const limit = this._origin.length + 1;
    do {
      current = this._next[this._twin[current] as number] as number;
      count++;
      if (current < 0 || count > limit) {
        break;
      }
    } while (current !== start);
    return count;
  }

  eulerCharacteristic(): number {
    return this.vertexCount - this.halfEdgeCount / 2 + this.faceCount;
  }

  genus(): number | undefined {
    if (this.validate() !== true) {
      return undefined;
    }
    if (this.faceCount === 0) {
      return undefined;
    }
    for (let h = 0; h < this._halfAlive.length; h++) {
      if (this._halfAlive[h] && this._faceOf[h] === -1) {
        return undefined;
      }
    }
    if (this.vertexCount === 0) {
      return undefined;
    }
    let startVertex = -1;
    for (let v = 0; v < this._vertexAlive.length; v++) {
      if (this._vertexAlive[v]) {
        if (this._outgoing[v] === -1) {
          return undefined;
        }
        if (startVertex === -1) startVertex = v;
      }
    }
    const visited = new Set<number>();
    const queue: number[] = [startVertex];
    visited.add(startVertex);
    while (queue.length > 0) {
      const current = queue.pop() as number;
      for (const neighbor of this.vertexRing(current)) {
        if (!visited.has(neighbor)) {
          visited.add(neighbor);
          queue.push(neighbor);
        }
      }
    }
    if (visited.size !== this.vertexCount) {
      return undefined;
    }
    const chi = this.eulerCharacteristic();
    const genus = (2 - chi) / 2;
    return Number.isInteger(genus) && genus >= 0 ? genus : undefined;
  }

  private _areAdjacent(u: number, v: number): boolean {
    for (const neighbor of this.vertexRing(u)) {
      if (neighbor === v) {
        return true;
      }
    }
    return false;
  }

  canFlip(h: number): boolean {
    this._checkHalfEdge(h);
    const tw = this._twin[h] as number;
    if (tw < 0 || !this._halfAlive[tw]) {
      return false;
    }
    if (this._faceOf[h] === -1 || this._faceOf[tw] === -1) {
      return false;
    }
    if (this._faceOf[h] === this._faceOf[tw]) {
      return false;
    }
    const c = this._origin[this._prev[h] as number] as number;
    const d = this._origin[this._prev[tw] as number] as number;
    if (c === d) {
      return false;
    }
    return !this._areAdjacent(c, d);
  }

  flip(h: number): void {
    this._checkHalfEdge(h);
    if (!this.canFlip(h)) {
      throw new RangeError(`half-edge ${h} cannot be flipped`);
    }
    const t = this._twin[h] as number;
    const f1 = this._faceOf[h] as number;
    const f2 = this._faceOf[t] as number;
    const h1 = this._next[h] as number;
    const h2 = this._prev[h] as number;
    const t1 = this._next[t] as number;
    const t2 = this._prev[t] as number;
    const c = this._origin[h2] as number;
    const d = this._origin[t2] as number;
    this._origin[h] = c;
    this._origin[t] = d;
    this._twin[h] = t;
    this._twin[t] = h;
    this._next[h] = t2;
    this._prev[h] = h1;
    this._next[h1] = h;
    this._prev[h1] = t2;
    this._next[t2] = h1;
    this._prev[t2] = h;
    this._faceOf[t2] = f1;
    this._next[t] = h2;
    this._prev[t] = t1;
    this._next[t1] = t;
    this._prev[t1] = h2;
    this._next[h2] = t1;
    this._prev[h2] = t;
    this._faceOf[h1] = f1;
    this._faceOf[h2] = f2;
    this._faceStart[f1] = h;
    this._faceStart[f2] = t;
    this._refreshBoundaryLinks();
  }

  private _addHalfEdge(origin: number, face: number, twin = -1): number {
    const id = this._origin.length;
    this._twin.push(twin);
    this._next.push(-1);
    this._prev.push(-1);
    this._origin.push(origin);
    this._faceOf.push(face);
    this._halfAlive.push(true);
    return id;
  }

  private _addFace(): number {
    const id = this._faceAlive.length;
    this._faceAlive.push(true);
    this._faceStart.push(-1);
    return id;
  }

  split(h: number, t = 0.5): number {
    this._checkHalfEdge(h);
    if (typeof t !== "number" || !Number.isFinite(t)) {
      throw new TypeError("t must be a finite number");
    }
    if (t <= 0 || t >= 1) {
      throw new RangeError("t must be strictly between 0 and 1");
    }
    const twOriginal = this._twin[h] as number;
    if (this._faceOf[h] === -1 && this._faceOf[twOriginal] === -1) {
      throw new RangeError(`half-edge ${h} has no incident face`);
    }
    const boundaryHalf = this._faceOf[h] === -1 ? h : this._faceOf[twOriginal] === -1 ? twOriginal : -1;
    const interiorH = boundaryHalf === h ? twOriginal : h;
    const a = this._origin[interiorH] as number;
    const tw = this._twin[interiorH] as number;
    const b = this._origin[tw] as number;
    const pa = this.position(this._origin[h] as number);
    const pb = this.position(this._origin[twOriginal] as number);
    const newVertex = this._vertexAlive.length;
    this._positions.push(
      pa[0] + t * (pb[0] - pa[0]),
      pa[1] + t * (pb[1] - pa[1]),
      pa[2] + t * (pb[2] - pa[2]),
    );
    this._vertexAlive.push(true);
    this._outgoing.push(-1);
    if (boundaryHalf === -1) {
      const f1 = this._faceOf[interiorH] as number;
      const f2 = this._faceOf[tw] as number;
      const h1 = this._next[interiorH] as number;
      const h2 = this._prev[interiorH] as number;
      const t1 = this._next[tw] as number;
      const t2 = this._prev[tw] as number;
      const c = this._origin[h2] as number;
      const d = this._origin[t2] as number;
      const f3 = this._addFace();
      const f4 = this._addFace();
      const nMc = this._addHalfEdge(newVertex, f1);
      const nMa = this._addHalfEdge(newVertex, f2, interiorH);
      const nCm = this._addHalfEdge(c, f3, nMc);
      const nBm = this._addHalfEdge(b, f4, tw);
      const nMd = this._addHalfEdge(newVertex, f4);
      const nDm = this._addHalfEdge(d, f2, nMd);
      this._twin[interiorH] = nMa;
      this._twin[tw] = nBm;
      this._twin[nMc] = nCm;
      this._twin[nMd] = nDm;
      this._origin[tw] = newVertex;
      this._faceOf[interiorH] = f1;
      this._faceOf[nMc] = f1;
      this._faceOf[h2] = f1;
      this._faceOf[tw] = f3;
      this._faceOf[h1] = f3;
      this._faceOf[nCm] = f3;
      this._faceOf[nMa] = f2;
      this._faceOf[t1] = f2;
      this._faceOf[nDm] = f2;
      this._faceOf[nBm] = f4;
      this._faceOf[nMd] = f4;
      this._faceOf[t2] = f4;
      this._next[interiorH] = nMc;
      this._prev[nMc] = interiorH;
      this._next[nMc] = h2;
      this._prev[h2] = nMc;
      this._next[h2] = interiorH;
      this._prev[interiorH] = h2;
      this._next[tw] = h1;
      this._prev[h1] = tw;
      this._next[h1] = nCm;
      this._prev[nCm] = h1;
      this._next[nCm] = tw;
      this._prev[tw] = nCm;
      this._next[nMa] = t1;
      this._prev[t1] = nMa;
      this._next[t1] = nDm;
      this._prev[nDm] = t1;
      this._next[nDm] = nMa;
      this._prev[nMa] = nDm;
      this._next[nBm] = nMd;
      this._prev[nMd] = nBm;
      this._next[nMd] = t2;
      this._prev[t2] = nMd;
      this._next[t2] = nBm;
      this._prev[nBm] = t2;
      this._faceStart[f1] = interiorH;
      this._faceStart[f2] = nMa;
      this._faceStart[f3] = tw;
      this._faceStart[f4] = nBm;
    } else {
      const interior = interiorH;
      const f1 = this._faceOf[interior] as number;
      const h1 = this._next[interior] as number;
      const h2 = this._prev[interior] as number;
      const c = this._origin[h2] as number;
      const f3 = this._addFace();
      const nMc = this._addHalfEdge(newVertex, f1);
      const nCm = this._addHalfEdge(c, f3, nMc);
      const nMb = this._addHalfEdge(newVertex, f3, boundaryHalf);
      const nMa = this._addHalfEdge(newVertex, -1, interior);
      this._twin[interior] = nMa;
      this._twin[nMc] = nCm;
      this._twin[boundaryHalf] = nMb;
      this._origin[boundaryHalf] = b;
      this._faceOf[interior] = f1;
      this._faceOf[nMc] = f1;
      this._faceOf[h2] = f1;
      this._faceOf[nMb] = f3;
      this._faceOf[h1] = f3;
      this._faceOf[nCm] = f3;
      this._next[interior] = nMc;
      this._prev[nMc] = interior;
      this._next[nMc] = h2;
      this._prev[h2] = nMc;
      this._next[h2] = interior;
      this._prev[interior] = h2;
      this._next[nMb] = h1;
      this._prev[h1] = nMb;
      this._next[h1] = nCm;
      this._prev[nCm] = h1;
      this._next[nCm] = nMb;
      this._prev[nMb] = nCm;
      this._faceStart[f1] = interior;
      this._faceStart[f3] = nMb;
    }
    this._refreshBoundaryLinks();
    return newVertex;
  }

  private _collectCollapseTriangles(
    a: number,
    b: number,
  ): { triangles: HalfEdgeTriangle[]; removedFaces: number[] } {
    const triangles: HalfEdgeTriangle[] = [];
    const removedFaces: number[] = [];
    for (let face = 0; face < this._faceAlive.length; face++) {
      if (!this._faceAlive[face]) {
        continue;
      }
      const [u, v, w] = this.faceVertices(face);
      const hasA = u === a || v === a || w === a;
      const hasB = u === b || v === b || w === b;
      if (hasA && hasB) {
        removedFaces.push(face);
        continue;
      }
      const map = (vertex: number): number => (vertex === b ? a : vertex);
      triangles.push({ faceId: face, a: map(u), b: map(v), c: map(w) });
    }
    return { triangles, removedFaces };
  }

  private _topologyManifold(triangles: readonly HalfEdgeTriangle[]): boolean {
    let maxVertex = 0;
    for (const triangle of triangles) {
      maxVertex = Math.max(maxVertex, triangle.a, triangle.b, triangle.c);
    }
    const temp = new HalfEdgeMesh();
    temp._positions = new Array(maxVertex * 3 + 3).fill(0);
    temp._vertexAlive = new Array(maxVertex + 1).fill(true);
    temp._faceAlive = new Array(triangles.length).fill(true);
    try {
      temp._installTopology(
        triangles.map((triangle, index) => ({
          faceId: index,
          a: triangle.a,
          b: triangle.b,
          c: triangle.c,
        })),
      );
    } catch {
      return false;
    }
    return true;
  }

  private _canCollapseAt(
    h: number,
    target: [number, number, number],
  ): boolean {
    const tw = this._twin[h] as number;
    const a = this._origin[h] as number;
    const b = this._origin[tw] as number;
    if (a === b) {
      return false;
    }
    if (this._faceOf[h] === -1 && this._faceOf[tw] === -1) {
      return false;
    }
    const linkA = new Set<number>(this.vertexRing(a));
    linkA.delete(b);
    const linkB = new Set<number>(this.vertexRing(b));
    linkB.delete(a);
    const linkAB = new Set<number>();
    if (this._faceOf[h] !== -1) {
      linkAB.add(this._origin[this._prev[h] as number] as number);
    }
    if (this._faceOf[tw] !== -1) {
      linkAB.add(this._origin[this._prev[tw] as number] as number);
    }
    for (const vertex of linkAB) {
      if (!linkA.has(vertex) || !linkB.has(vertex)) {
        return false;
      }
    }
    for (const vertex of linkA) {
      if (linkB.has(vertex) && !linkAB.has(vertex)) {
        return false;
      }
    }
    for (const vertex of linkB) {
      if (linkA.has(vertex) && !linkAB.has(vertex)) {
        return false;
      }
    }
    const { triangles } = this._collectCollapseTriangles(a, b);
    if (!this._topologyManifold(triangles)) {
      return false;
    }
    for (let face = 0; face < this._faceAlive.length; face++) {
      if (!this._faceAlive[face]) continue;
      const [u, v, w] = this.faceVertices(face);
      const iu = u === b ? a : u;
      const iv = v === b ? a : v;
      const iw = w === b ? a : w;
      const hasA = u === a || v === a || w === a;
      const hasB = u === b || v === b || w === b;
      if (hasA && hasB) continue;
      if (!(hasA || hasB)) continue;
      const point = (vertex: number): [number, number, number] => {
        if (vertex === a || vertex === b) {
          return [target[0], target[1], target[2]];
        }
        return this.position(vertex);
      };
      const oldA = this.position(u);
      const oldB = this.position(v);
      const oldC = this.position(w);
      const newA = point(iu);
      const newB = point(iv);
      const newC = point(iw);
      const oldNormal = crossVectors(
        [oldB[0] - oldA[0], oldB[1] - oldA[1], oldB[2] - oldA[2]],
        [oldC[0] - oldA[0], oldC[1] - oldA[1], oldC[2] - oldA[2]],
      );
      const newNormal = crossVectors(
        [newB[0] - newA[0], newB[1] - newA[1], newB[2] - newA[2]],
        [newC[0] - newA[0], newC[1] - newA[1], newC[2] - newA[2]],
      );
      const oldLength = Math.hypot(oldNormal[0], oldNormal[1], oldNormal[2]);
      const newLength = Math.hypot(newNormal[0], newNormal[1], newNormal[2]);
      if (oldLength === 0) continue;
      if (newLength === 0) return false;
      const dot =
        (oldNormal[0] * newNormal[0] +
          oldNormal[1] * newNormal[1] +
          oldNormal[2] * newNormal[2]) /
        (oldLength * newLength);
      if (dot < 0) {
        return false;
      }
    }
    return true;
  }

  canCollapse(h: number): boolean {
    this._checkHalfEdge(h);
    const tw = this._twin[h] as number;
    const a = this._origin[h] as number;
    const b = this._origin[tw] as number;
    const pa = this.position(a);
    const pb = this.position(b);
    return this._canCollapseAt(h, [
      (pa[0] + pb[0]) / 2,
      (pa[1] + pb[1]) / 2,
      (pa[2] + pb[2]) / 2,
    ]);
  }

  collapse(h: number, position?: Vec3): number {
    this._checkHalfEdge(h);
    const tw = this._twin[h] as number;
    const a = this._origin[h] as number;
    const b = this._origin[tw] as number;
    let target: [number, number, number];
    if (position === undefined) {
      const pa = this.position(a);
      const pb = this.position(b);
      target = [
        (pa[0] + pb[0]) / 2,
        (pa[1] + pb[1]) / 2,
        (pa[2] + pb[2]) / 2,
      ];
    } else {
      target = readVec3(position, "position");
    }
    if (!this._canCollapseAt(h, target)) {
      throw new RangeError(`half-edge ${h} cannot be collapsed`);
    }
    const { triangles, removedFaces } = this._collectCollapseTriangles(a, b);
    for (const face of removedFaces) {
      this._faceAlive[face] = false;
    }
    const baseA = a * 3;
    this._positions[baseA] = target[0];
    this._positions[baseA + 1] = target[1];
    this._positions[baseA + 2] = target[2];
    this._vertexAlive[b] = false;
    this._installTopology(triangles);
    return a;
  }

  private _compactedData(): {
    positions: number[];
    indices: number[];
    vertexMap: Int32Array;
  } {
    const vertexMap = new Int32Array(this._vertexAlive.length);
    vertexMap.fill(-1);
    const positions: number[] = [];
    let nextVertex = 0;
    for (let vertex = 0; vertex < this._vertexAlive.length; vertex++) {
      if (!this._vertexAlive[vertex]) continue;
      vertexMap[vertex] = nextVertex++;
      const base = vertex * 3;
      positions.push(
        this._positions[base] as number,
        this._positions[base + 1] as number,
        this._positions[base + 2] as number,
      );
    }
    const indices: number[] = [];
    for (let face = 0; face < this._faceAlive.length; face++) {
      if (!this._faceAlive[face]) continue;
      const [a, b, c] = this.faceVertices(face);
      indices.push(
        vertexMap[a] as number,
        vertexMap[b] as number,
        vertexMap[c] as number,
      );
    }
    return { positions, indices, vertexMap };
  }

  compact(): Int32Array {
    const { positions, indices, vertexMap } = this._compactedData();
    const faceCount = indices.length / 3;
    this._positions = positions;
    this._vertexAlive = new Array(positions.length / 3).fill(true);
    this._faceAlive = new Array(faceCount).fill(true);
    const triangles: HalfEdgeTriangle[] = [];
    for (let face = 0; face < faceCount; face++) {
      triangles.push({
        faceId: face,
        a: indices[face * 3] as number,
        b: indices[face * 3 + 1] as number,
        c: indices[face * 3 + 2] as number,
      });
    }
    this._installTopology(triangles);
    return vertexMap;
  }

  toTriangleMesh(): TriangleMesh {
    const { positions, indices } = this._compactedData();
    return new TriangleMesh({
      positions: Float32Array.from(positions),
      indices: Uint32Array.from(indices),
      copy: false,
    });
  }

  validate(): true | string {
    const vertexSlots = this._vertexAlive.length;
    if (this._positions.length % 3 !== 0) {
      return "positions length must be a multiple of 3";
    }
    if (this._positions.length / 3 !== vertexSlots) {
      return "positions length must match the vertex count";
    }
    if (this._outgoing.length !== vertexSlots) {
      return "outgoing array must match the vertex count";
    }
    for (let index = 0; index < this._positions.length; index++) {
      if (!Number.isFinite(this._positions[index])) {
        return `positions[${index}] must be finite`;
      }
    }
    const halfCount = this._halfAlive.length;
    if (
      this._twin.length !== halfCount ||
      this._next.length !== halfCount ||
      this._prev.length !== halfCount ||
      this._origin.length !== halfCount ||
      this._faceOf.length !== halfCount
    ) {
      return "half-edge arrays must have the same length";
    }
    if (this._faceStart.length !== this._faceAlive.length) {
      return "face arrays must have the same length";
    }
    for (let h = 0; h < halfCount; h++) {
      if (!this._halfAlive[h]) continue;
      const origin = this._origin[h] as number;
      if (
        !Number.isInteger(origin) ||
        origin < 0 ||
        origin >= vertexSlots ||
        !this._vertexAlive[origin]
      ) {
        return `half-edge ${h} has an invalid origin`;
      }
      const twin = this._twin[h] as number;
      if (
        !Number.isInteger(twin) ||
        twin < 0 ||
        twin >= halfCount ||
        !this._halfAlive[twin]
      ) {
        return `half-edge ${h} has an invalid twin`;
      }
      if (twin === h) {
        return `half-edge ${h} is its own twin`;
      }
      if (this._twin[twin] !== h) {
        return `twin mismatch at half-edge ${h}`;
      }
      const next = this._next[h] as number;
      const prev = this._prev[h] as number;
      if (
        !Number.isInteger(next) ||
        next < 0 ||
        next >= halfCount ||
        !this._halfAlive[next]
      ) {
        return `half-edge ${h} has an invalid next`;
      }
      if (
        !Number.isInteger(prev) ||
        prev < 0 ||
        prev >= halfCount ||
        !this._halfAlive[prev]
      ) {
        return `half-edge ${h} has an invalid prev`;
      }
      if (this._prev[next] !== h || this._next[prev] !== h) {
        return `next/prev mismatch at half-edge ${h}`;
      }
      if (this._origin[next] !== this._origin[twin]) {
        return `origin(next(${h})) must equal origin(twin(${h}))`;
      }
      const face = this._faceOf[h] as number;
      if (face !== -1) {
        if (
          !Number.isInteger(face) ||
          face < 0 ||
          face >= this._faceAlive.length ||
          !this._faceAlive[face]
        ) {
          return `half-edge ${h} references an invalid face`;
        }
        if (this._faceOf[next] !== face || this._faceOf[prev] !== face) {
          return `face link mismatch at half-edge ${h}`;
        }
      } else {
        if (this._faceOf[next] !== -1 || this._faceOf[prev] !== -1) {
          return `boundary half-edge ${h} links to an interior half-edge`;
        }
        const twinFace = this._faceOf[twin] as number;
        if (twinFace === -1) {
          return `boundary half-edge ${h} has a boundary twin`;
        }
      }
    }
    for (let face = 0; face < this._faceAlive.length; face++) {
      if (!this._faceAlive[face]) continue;
      const start = this._faceStart[face] as number;
      if (
        !Number.isInteger(start) ||
        start < 0 ||
        start >= halfCount ||
        !this._halfAlive[start]
      ) {
        return `face ${face} has an invalid half-edge`;
      }
      if (this._faceOf[start] !== face) {
        return `face ${face} references a half-edge of another face`;
      }
      const h1 = this._next[start] as number;
      const h2 = this._next[h1] as number;
      const h3 = this._next[h2] as number;
      if (h3 !== start) {
        return `face ${face} does not form a triangle`;
      }
      if (
        this._faceOf[h1] !== face ||
        this._faceOf[h2] !== face
      ) {
        return `face ${face} has a mismatched half-edge`;
      }
      if (
        this._origin[start] === this._origin[h1] ||
        this._origin[h1] === this._origin[h2] ||
        this._origin[h2] === this._origin[start]
      ) {
        return `face ${face} repeats a vertex`;
      }
    }
    const boundaryOut = new Array<number>(vertexSlots).fill(-1);
    const outCount = new Array<number>(vertexSlots).fill(0);
    const hasBoundary = new Array<boolean>(vertexSlots).fill(false);
    for (let h = 0; h < halfCount; h++) {
      if (!this._halfAlive[h]) continue;
      const origin = this._origin[h] as number;
      outCount[origin] = (outCount[origin] as number) + 1;
      if (this._faceOf[h] === -1) {
        if (boundaryOut[origin] !== -1) {
          return `vertex ${origin} has multiple boundary half-edges`;
        }
        boundaryOut[origin] = h;
        hasBoundary[origin] = true;
      }
    }
    for (let vertex = 0; vertex < vertexSlots; vertex++) {
      if (!this._vertexAlive[vertex]) continue;
      const outgoing = this._outgoing[vertex] as number;
      const count = outCount[vertex] as number;
      if (count === 0) {
        if (outgoing !== -1) {
          return `vertex ${vertex} points to a half-edge without incident half-edges`;
        }
        continue;
      }
      if (
        !Number.isInteger(outgoing) ||
        outgoing < 0 ||
        outgoing >= halfCount ||
        !this._halfAlive[outgoing] ||
        this._origin[outgoing] !== vertex
      ) {
        return `vertex ${vertex} has an invalid outgoing half-edge`;
      }
      if ((hasBoundary[vertex] as boolean) && this._faceOf[outgoing] !== -1) {
        return `boundary vertex ${vertex} must have a boundary outgoing half-edge`;
      }
      let current = outgoing;
      let seen = 0;
      const limit = halfCount + 1;
      do {
        const twin = this._twin[current] as number;
        const next = this._next[twin] as number;
        if (next < 0 || this._origin[next] !== vertex) {
          return `vertex ${vertex} has a non-manifold fan`;
        }
        current = next;
        seen++;
        if (seen > limit) {
          return `vertex ${vertex} has a non-manifold fan`;
        }
      } while (current !== outgoing);
      if (seen !== count) {
        return `vertex ${vertex} has a non-manifold fan`;
      }
    }
    for (let h = 0; h < halfCount; h++) {
      if (!this._halfAlive[h] || this._faceOf[h] !== -1) continue;
      const visited = new Set<number>();
      let current = h;
      let guard = 0;
      while (true) {
        if (visited.has(current)) {
          return `boundary half-edge ${h} does not form a closed loop`;
        }
        visited.add(current);
        const next = this._next[current] as number;
        if (next < 0 || next >= halfCount || !this._halfAlive[next] || this._faceOf[next] !== -1) {
          return `boundary half-edge ${h} does not link to a boundary half-edge`;
        }
        current = next;
        if (current === h) break;
        if (++guard > halfCount) {
          return `boundary half-edge ${h} does not form a closed loop`;
        }
      }
    }
    return true;
  }

  serialize(): string {
    const { positions, indices } = this._compactedData();
    return serializeRecord("HalfEdgeMesh", {
      positions,
      indices,
    });
  }

  static deserialize(json: unknown): HalfEdgeMesh {
    const record = parseSerialized(json, "HalfEdgeMesh");
    const positionsRaw = readArray(record, "positions");
    let indicesRaw: unknown[];
    if (record.indices !== undefined) {
      indicesRaw = readArray(record, "indices");
    } else if (record.triangles !== undefined) {
      const raw = readArray(record, "triangles");
      indicesRaw = [];
      for (const entry of raw) {
        if (Array.isArray(entry)) {
          if (entry.length !== 3) {
            throw new TypeError("triangles entries must have length 3");
          }
          indicesRaw.push(entry[0], entry[1], entry[2]);
        } else {
          indicesRaw.push(entry);
        }
      }
    } else {
      throw new TypeError("missing indices");
    }
    if (positionsRaw.length % 3 !== 0) {
      throw new TypeError("positions length must be a multiple of 3");
    }
    if (indicesRaw.length % 3 !== 0) {
      throw new TypeError("indices length must be a multiple of 3");
    }
    const positions = new Array<number>(positionsRaw.length);
    for (let index = 0; index < positionsRaw.length; index++) {
      positions[index] = readNumberValue(
        positionsRaw[index],
        `positions[${index}]`,
      );
    }
    const indices = new Array<number>(indicesRaw.length);
    for (let index = 0; index < indicesRaw.length; index++) {
      const value = readNumberValue(indicesRaw[index], `indices[${index}]`);
      if (!Number.isInteger(value) || value < 0) {
        throw new TypeError(`indices[${index}] must be a non-negative integer`);
      }
      indices[index] = value;
    }
    let mesh: HalfEdgeMesh;
    try {
      mesh = HalfEdgeMesh.fromTriangles(positions, indices);
    } catch (error) {
      throw new TypeError(
        error instanceof Error ? error.message : "invalid HalfEdgeMesh",
      );
    }
    const issue = mesh.validate();
    if (issue !== true) {
      throw new TypeError(issue);
    }
    return mesh;
  }
}

function crossVectors(
  a: readonly [number, number, number],
  b: readonly [number, number, number],
): [number, number, number] {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function marchingCubes(
  field: DenseVoxelGrid | TSDFVolume,
  options: {
    channel?: string;
    isoLevel?: number;
    minWeight?: number;
    weightChannel?: string;
  } = {},
): TriangleMesh {
  const input = assertVoxelOptions(options);
  const isoLevel =
    input.isoLevel === undefined
      ? 0
      : assertFiniteNumber(input.isoLevel, "isoLevel");
  let channel = input.channel;
  if (channel !== undefined && typeof channel !== "string") {
    throw new TypeError("channel must be a string");
  }
  let weightChannel = input.weightChannel;
  if (weightChannel !== undefined && typeof weightChannel !== "string") {
    throw new TypeError("weightChannel must be a string");
  }
  let minWeight: number | undefined;
  if (input.minWeight !== undefined) {
    minWeight = assertNonNegativeNumber(input.minWeight, "minWeight");
  }
  if (field instanceof DenseVoxelGrid) {
    const order = (field as unknown as { _channelOrder: string[] })._channelOrder;
    const channelName = channel ?? order[0];
    if (channelName === undefined) {
      throw new RangeError("DenseVoxelGrid has no channels");
    }
    const values = field.channel(channelName) as ArrayLike<number>;
    const weights =
      weightChannel === undefined
        ? undefined
        : (field.channel(weightChannel) as ArrayLike<number>);
    const [dimX, dimY, dimZ] = field.dimensions;
    if (dimX < 2 || dimY < 2 || dimZ < 2) {
      const mesh = new TriangleMesh({
        positions: new Float32Array(0),
        indices: new Uint32Array(0),
        copy: false,
      });
      return mesh;
    }
    const threshold = minWeight ?? 0;
    const index = (x: number, y: number, z: number): number =>
      (z * dimY + y) * dimX + x;
    const cubes = function* (): Generator<[number, number, number]> {
      for (let z = 0; z < dimZ - 1; z++) {
        for (let y = 0; y < dimY - 1; y++) {
          for (let x = 0; x < dimX - 1; x++) {
            yield [x, y, z];
          }
        }
      }
    };
    return buildIsoSurface(
      cubes(),
      (x, y, z) => {
        const i = index(x, y, z);
        return {
          value: values[i] as number,
          weight: weights === undefined ? 1 : (weights[i] as number),
        };
      },
      isoLevel,
      threshold,
      (x, y, z) => field.voxelToWorld(x, y, z),
    );
  }
  const internal = field as unknown as {
    _voxelAt?: (
      x: number,
      y: number,
      z: number,
    ) => { d: number; w: number } | undefined;
    _minimumPositiveWeight?: () => number | undefined;
    _blockSize?: number;
    _voxelSize?: number;
    blocks?: TSDFVolume["blocks"];
  };
  if (
    internal === null ||
    typeof internal !== "object" ||
    typeof internal._voxelAt !== "function" ||
    typeof internal._minimumPositiveWeight !== "function" ||
    typeof internal._blockSize !== "number" ||
    typeof internal._voxelSize !== "number" ||
    internal.blocks === undefined
  ) {
    throw new TypeError("field must be a DenseVoxelGrid or TSDFVolume");
  }
  let threshold = minWeight;
  if (threshold === undefined) {
    const minimum = internal._minimumPositiveWeight();
    if (minimum === undefined) {
      return new TriangleMesh({
        positions: new Float32Array(0),
        indices: new Uint32Array(0),
        copy: false,
      });
    }
    threshold = minimum;
  }
  const blockSize = internal._blockSize;
  const voxelSize = internal._voxelSize;
  const volume = field as TSDFVolume;
  const cubes = function* (): Generator<[number, number, number]> {
    for (const block of volume.blocks) {
      const baseX = (block.coordinates[0] as number) * blockSize;
      const baseY = (block.coordinates[1] as number) * blockSize;
      const baseZ = (block.coordinates[2] as number) * blockSize;
      for (let lz = 0; lz < blockSize; lz++) {
        for (let ly = 0; ly < blockSize; ly++) {
          for (let lx = 0; lx < blockSize; lx++) {
            yield [baseX + lx, baseY + ly, baseZ + lz];
          }
        }
      }
    }
  };
  return buildIsoSurface(
    cubes(),
    (x, y, z) => {
      const value = internal._voxelAt!(x, y, z);
      if (value === undefined) return undefined;
      return { value: value.d, weight: value.w };
    },
    isoLevel,
    threshold,
    (x, y, z) => [
      (x + 0.5) * voxelSize,
      (y + 0.5) * voxelSize,
      (z + 0.5) * voxelSize,
    ],
  );
}

function computeLaplacianWeights(
  mesh: HalfEdgeMesh,
  liveVertices: readonly number[],
  method: "uniform" | "cotangent",
): LaplacianWeights {
  const internal = mesh as unknown as {
    _vertexAlive: boolean[];
    _faceAlive: boolean[];
  };
  const slots = internal._vertexAlive.length;
  const neighbors: Array<Array<{ vertex: number; weight: number }>> = new Array(slots);
  for (const vertex of liveVertices) {
    neighbors[vertex] = [];
  }
  const denominator = new Float64Array(slots);
  if (method === "uniform") {
    for (const vertex of liveVertices) {
      const list = neighbors[vertex] as Array<{ vertex: number; weight: number }>;
      for (const neighbor of mesh.vertexRing(vertex)) {
        list.push({ vertex: neighbor, weight: 1 });
      }
      denominator[vertex] = Math.max(1, list.length);
    }
    return { neighbors, denominator };
  }
  const edgeWeights = new Map<string, { u: number; v: number; weight: number }>();
  const addEdge = (u: number, v: number, weight: number): void => {
    const low = u < v ? u : v;
    const high = u < v ? v : u;
    const key = `${low},${high}`;
    const existing = edgeWeights.get(key);
    if (existing === undefined) {
      edgeWeights.set(key, { u: low, v: high, weight });
    } else {
      existing.weight += weight;
    }
  };
  for (let face = 0; face < internal._faceAlive.length; face++) {
    if (!internal._faceAlive[face]) continue;
    const [a, b, c] = mesh.faceVertices(face);
    const pa = mesh.position(a);
    const pb = mesh.position(b);
    const pc = mesh.position(c);
    const ab = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]] as const;
    const ac = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]] as const;
    const bc = [pc[0] - pb[0], pc[1] - pb[1], pc[2] - pb[2]] as const;
    const cross = crossVectors(ab, ac);
    const doubleArea = Math.hypot(cross[0], cross[1], cross[2]);
    if (!(doubleArea > 0)) continue;
    const area = doubleArea / 2;
    const ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    const ac2 = ac[0] * ac[0] + ac[1] * ac[1] + ac[2] * ac[2];
    const bc2 = bc[0] * bc[0] + bc[1] * bc[1] + bc[2] * bc[2];
    const dotA = ab[0] * ac[0] + ab[1] * ac[1] + ab[2] * ac[2];
    const dotB =
      (pa[0] - pb[0]) * (pc[0] - pb[0]) +
      (pa[1] - pb[1]) * (pc[1] - pb[1]) +
      (pa[2] - pb[2]) * (pc[2] - pb[2]);
    const dotC =
      (pa[0] - pc[0]) * (pb[0] - pc[0]) +
      (pa[1] - pc[1]) * (pb[1] - pc[1]) +
      (pa[2] - pc[2]) * (pb[2] - pc[2]);
    const cotA = dotA / doubleArea;
    const cotB = dotB / doubleArea;
    const cotC = dotC / doubleArea;
    addEdge(b, c, 0.5 * cotA);
    addEdge(c, a, 0.5 * cotB);
    addEdge(a, b, 0.5 * cotC);
    if (dotA < 0) {
      denominator[a] += area / 2;
      denominator[b] += area / 4;
      denominator[c] += area / 4;
    } else if (dotB < 0) {
      denominator[b] += area / 2;
      denominator[a] += area / 4;
      denominator[c] += area / 4;
    } else if (dotC < 0) {
      denominator[c] += area / 2;
      denominator[a] += area / 4;
      denominator[b] += area / 4;
    } else {
      denominator[a] += (ab2 * cotC + ac2 * cotB) / 8;
      denominator[b] += (ab2 * cotC + bc2 * cotA) / 8;
      denominator[c] += (ac2 * cotB + bc2 * cotA) / 8;
    }
  }
  for (const edge of edgeWeights.values()) {
    (neighbors[edge.u] as Array<{ vertex: number; weight: number }>).push({
      vertex: edge.v,
      weight: edge.weight,
    });
    (neighbors[edge.v] as Array<{ vertex: number; weight: number }>).push({
      vertex: edge.u,
      weight: edge.weight,
    });
  }
  for (const vertex of liveVertices) {
    const list = neighbors[vertex] as Array<{ vertex: number; weight: number }>;
    if (!(denominator[vertex] > 1e-15) || !Number.isFinite(denominator[vertex])) {
      denominator[vertex] = Math.max(1, list.length);
    }
  }
  return { neighbors, denominator };
}

export function smoothMesh(
  mesh: HalfEdgeMesh,
  options: {
    method: "uniform" | "cotangent";
    lambda: number;
    iterations?: number;
    implicit?: boolean;
    fixBoundary?: boolean;
  },
): { iterations: number; status: SolverStatus } {
  if (!(mesh instanceof HalfEdgeMesh)) {
    throw new TypeError("mesh must be a HalfEdgeMesh");
  }
  const input = assertVoxelOptions(options, "options");
  const method = input.method;
  if (method !== "uniform" && method !== "cotangent") {
    throw new TypeError("method must be 'uniform' or 'cotangent'");
  }
  const lambda = assertFiniteNumber(input.lambda, "lambda");
  if (lambda < 0) {
    throw new RangeError("lambda must be non-negative");
  }
  const iterations =
    input.iterations === undefined
      ? 1
      : assertPositiveInteger(input.iterations, "iterations");
  let implicit = false;
  if (input.implicit !== undefined) {
    if (typeof input.implicit !== "boolean") {
      throw new TypeError("implicit must be a boolean");
    }
    implicit = input.implicit;
  }
  let fixBoundary = true;
  if (input.fixBoundary !== undefined) {
    if (typeof input.fixBoundary !== "boolean") {
      throw new TypeError("fixBoundary must be a boolean");
    }
    fixBoundary = input.fixBoundary;
  }
  const internal = mesh as unknown as {
    _vertexAlive: boolean[];
    _faceAlive: boolean[];
  };
  const liveVertices: number[] = [];
  for (let vertex = 0; vertex < internal._vertexAlive.length; vertex++) {
    if (internal._vertexAlive[vertex]) {
      liveVertices.push(vertex);
    }
  }
  const freeVertices = liveVertices.filter(
    (vertex) => !(fixBoundary && mesh.isBoundaryVertex(vertex)),
  );
  if (!implicit) {
    let completed = 0;
    for (let iteration = 0; iteration < iterations; iteration++) {
      const { neighbors, denominator } = computeLaplacianWeights(
        mesh,
        liveVertices,
        method,
      );
      const updates = new Map<number, [number, number, number]>();
      for (const vertex of freeVertices) {
        const current = mesh.position(vertex);
        const list = neighbors[vertex] as Array<{ vertex: number; weight: number }>;
        let dx = 0;
        let dy = 0;
        let dz = 0;
        for (const { vertex: neighbor, weight } of list) {
          const point = mesh.position(neighbor);
          dx += weight * (point[0] - current[0]);
          dy += weight * (point[1] - current[1]);
          dz += weight * (point[2] - current[2]);
        }
        const scale = lambda / (denominator[vertex] as number);
        updates.set(vertex, [
          current[0] + scale * dx,
          current[1] + scale * dy,
          current[2] + scale * dz,
        ]);
      }
      for (const [vertex, position] of updates) {
        mesh.setPosition(vertex, position);
      }
      completed++;
    }
    return { iterations: completed, status: "converged" };
  }
  const slotToUnknown = new Int32Array(internal._vertexAlive.length);
  slotToUnknown.fill(-1);
  for (let index = 0; index < freeVertices.length; index++) {
    slotToUnknown[freeVertices[index] as number] = index;
  }
  const unknownCount = freeVertices.length;
  const fixedSet = new Set<number>();
  if (fixBoundary) {
    for (const vertex of liveVertices) {
      if (mesh.isBoundaryVertex(vertex)) fixedSet.add(vertex);
    }
  }
  let completed = 0;
  for (let iteration = 0; iteration < iterations; iteration++) {
    const { neighbors, denominator } = computeLaplacianWeights(
      mesh,
      liveVertices,
      method,
    );
    if (unknownCount > 0) {
      const entries: Array<[number, number, number]> = [];
      const rhsX = new Float64Array(unknownCount);
      const rhsY = new Float64Array(unknownCount);
      const rhsZ = new Float64Array(unknownCount);
      for (let row = 0; row < unknownCount; row++) {
        const vertex = freeVertices[row] as number;
        const list = neighbors[vertex] as Array<{ vertex: number; weight: number }>;
        const d = denominator[vertex] as number;
        let sumWeights = 0;
        for (const { weight } of list) {
          sumWeights += weight;
        }
        entries.push([row, row, d + lambda * sumWeights]);
        const current = mesh.position(vertex);
        let bx = d * current[0];
        let by = d * current[1];
        let bz = d * current[2];
        for (const { vertex: neighbor, weight } of list) {
          const column = slotToUnknown[neighbor] as number;
          if (column >= 0) {
            entries.push([row, column, -lambda * weight]);
          } else if (fixedSet.has(neighbor)) {
            const fixed = mesh.position(neighbor);
            bx += lambda * weight * fixed[0];
            by += lambda * weight * fixed[1];
            bz += lambda * weight * fixed[2];
          }
        }
        rhsX[row] = bx;
        rhsY[row] = by;
        rhsZ[row] = bz;
      }
      const matrix = SparseMatrix.fromCOO(unknownCount, unknownCount, entries);
      const cg = ConjugateGradient.fromMatrix(matrix);
      const solvedX = cg.solve(rhsX);
      if (solvedX.status !== "converged") {
        return {
          iterations: completed + 1,
          status:
            solvedX.status === "maxIterations" ? "maxIterations" : "breakdown",
        };
      }
      const solvedY = cg.solve(rhsY);
      if (solvedY.status !== "converged") {
        return {
          iterations: completed + 1,
          status:
            solvedY.status === "maxIterations" ? "maxIterations" : "breakdown",
        };
      }
      const solvedZ = cg.solve(rhsZ);
      if (solvedZ.status !== "converged") {
        return {
          iterations: completed + 1,
          status:
            solvedZ.status === "maxIterations" ? "maxIterations" : "breakdown",
        };
      }
      for (let row = 0; row < unknownCount; row++) {
        mesh.setPosition(freeVertices[row] as number, [
          solvedX.value[row] as number,
          solvedY.value[row] as number,
          solvedZ.value[row] as number,
        ]);
      }
    }
    completed++;
  }
  return { iterations: completed, status: "converged" };
}
