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
import {
  assertFiniteNumber,
  assertNonNegativeNumber,
  assertPositiveInteger,
  assertVoxelOptions,
  readVec3,
} from "./voxel-channel.ts";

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

  toHalfEdge(): never {
    throw new Error("HalfEdgeMesh is not implemented in this build");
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

const CUBE_TETS: readonly (readonly [number, number, number, number])[] = [
  [0, 1, 3, 7],
  [0, 1, 5, 7],
  [0, 2, 3, 7],
  [0, 2, 6, 7],
  [0, 4, 5, 7],
  [0, 4, 6, 7],
];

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

  const vertexFor = (
    ai: number,
    bi: number,
  ): number => {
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
      const ordered =
        aKey < bKey
          ? [aKey, bKey]
          : [bKey, aKey];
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

  const pushTriangle = (
    ia: number,
    ib: number,
    ic: number,
    inside: [number, number, number],
    outside: [number, number, number],
  ): void => {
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
    const area = Math.hypot(nx, ny, nz);
    if (area === 0) {
      return;
    }
    const dx = outside[0] - inside[0];
    const dy = outside[1] - inside[1];
    const dz = outside[2] - inside[2];
    if (nx * dx + ny * dy + nz * dz < 0) {
      triangleIndices.push(ia, ic, ib);
    } else {
      triangleIndices.push(ia, ib, ic);
    }
  };

  for (const cube of cubes) {
    const [cx, cy, cz] = cube;
    const values = cornerValues;
    const coords = cornerCoords;
    const world = cornerWorld;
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
      coords[corner] = [gx, gy, gz];
      values[corner] = sample.value;
      world[corner] = worldPosition(gx, gy, gz);
      if (sample.value < isoLevel) {
        allOutside = false;
      } else {
        allInside = false;
      }
    }
    if (!valid || allInside || allOutside) {
      continue;
    }
    for (const tet of CUBE_TETS) {
      const insideCorners: number[] = [];
      const outsideCorners: number[] = [];
      for (const corner of tet) {
        if ((values[corner] as number) < isoLevel) {
          insideCorners.push(corner);
        } else {
          outsideCorners.push(corner);
        }
      }
      if (insideCorners.length === 0 || outsideCorners.length === 0) {
        continue;
      }
      const centroid = (list: number[]): [number, number, number] => {
        let x = 0;
        let y = 0;
        let z = 0;
        for (const corner of list) {
          const point = world[corner] as [number, number, number];
          x += point[0];
          y += point[1];
          z += point[2];
        }
        return [x / list.length, y / list.length, z / list.length];
      };
      const insideCenter = centroid(insideCorners);
      const outsideCenter = centroid(outsideCorners);
      if (insideCorners.length === 1) {
        const lone = insideCorners[0] as number;
        const [o0, o1, o2] = outsideCorners as [number, number, number];
        const a = vertexFor(lone, o0);
        const b = vertexFor(lone, o1);
        const c = vertexFor(lone, o2);
        pushTriangle(a, b, c, insideCenter, outsideCenter);
      } else if (outsideCorners.length === 1) {
        const lone = outsideCorners[0] as number;
        const [i0, i1, i2] = insideCorners as [number, number, number];
        const a = vertexFor(lone, i0);
        const b = vertexFor(lone, i1);
        const c = vertexFor(lone, i2);
        pushTriangle(a, b, c, insideCenter, outsideCenter);
      } else {
        const [i0, i1] = insideCorners as [number, number];
        const [o0, o1] = outsideCorners as [number, number];
        const a = vertexFor(i0, o0);
        const b = vertexFor(i0, o1);
        const c = vertexFor(i1, o1);
        const d = vertexFor(i1, o0);
        pushTriangle(a, b, c, insideCenter, outsideCenter);
        pushTriangle(a, c, d, insideCenter, outsideCenter);
      }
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
