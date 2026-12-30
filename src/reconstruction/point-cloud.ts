import {
  ContainerBase,
  parseSerialized,
  readArray,
  readNumberValue,
  readObject,
  serializeRecord,
} from "../core/index.ts";
import { AdjacencyList } from "../graphs/adjacency-list.ts";
import { minimumSpanningTree } from "../graphs/mst.ts";
import { SymmetricEigen } from "../numeric/symmetric-eigen.ts";
import { KdTree } from "../spatial/kd-tree.ts";
import type { Vec3 } from "../vision/so3.ts";
import { SE3 } from "../vision/se3.ts";
import { Raster } from "../vision/raster.ts";
import { PinholeCamera } from "./pinhole-camera.ts";

export interface PointCloudOptions {
  capacity?: number;
  normals?: boolean;
  colors?: boolean;
  attributes?: readonly string[];
}

export interface PointRecord {
  position: Vec3;
  normal?: Vec3;
  color?: readonly [number, number, number];
  attributes?: Record<string, number>;
}

type ReduceMode = "centroid" | "first" | "closest-to-centroid";

const DEFAULT_CAPACITY = 16;
const NORMAL_TOLERANCE = 1e-6;
const RANK_TOLERANCE = 1e-12;

function assertFiniteNumber(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return value;
}

function float32Value(value: unknown, name: string): number {
  const number = assertFiniteNumber(value, name);
  if (!Number.isFinite(Math.fround(number))) {
    throw new RangeError(`${name} is outside the float32 range`);
  }
  return number;
}

function assertPositiveNumber(value: unknown, name: string): number {
  const number = assertFiniteNumber(value, name);
  if (number <= 0) {
    throw new RangeError(`${name} must be positive`);
  }
  return number;
}

function assertIntegerValue(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  return value;
}

function assertPositiveInteger(value: unknown, name: string): number {
  const integer = assertIntegerValue(value, name);
  if (integer < 1) {
    throw new RangeError(`${name} must be positive`);
  }
  return integer;
}

function assertNonNegativeInteger(value: unknown, name: string): number {
  const integer = assertIntegerValue(value, name);
  if (integer < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return integer;
}

function assertOptions(value: unknown, name = "options"): Record<string, unknown> {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError(`${name} must be an object`);
  }
  return value as Record<string, unknown>;
}

function assertArrayLike(value: unknown, name: string): ArrayLike<number> {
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

function readVec3(value: unknown, name: string): [number, number, number] {
  const array = assertArrayLike(value, name);
  if (array.length !== 3) {
    throw new RangeError(`${name} must have length 3`);
  }
  return [
    assertFiniteNumber(array[0], `${name}[0]`),
    assertFiniteNumber(array[1], `${name}[1]`),
    assertFiniteNumber(array[2], `${name}[2]`),
  ];
}

function readFloatVec3(value: unknown, name: string): [number, number, number] {
  const array = assertArrayLike(value, name);
  if (array.length !== 3) {
    throw new RangeError(`${name} must have length 3`);
  }
  return [
    float32Value(array[0], `${name}[0]`),
    float32Value(array[1], `${name}[1]`),
    float32Value(array[2], `${name}[2]`),
  ];
}

function checkNormal(normal: [number, number, number], name: string): void {
  const norm = Math.hypot(normal[0], normal[1], normal[2]);
  if (norm !== 0 && Math.abs(norm - 1) > NORMAL_TOLERANCE) {
    throw new RangeError(`${name} must have unit length`);
  }
}

function readNormal(value: unknown, name: string): [number, number, number] {
  const normal = readFloatVec3(value, name);
  checkNormal(normal, name);
  return normal;
}

function readColor(value: unknown, name: string): [number, number, number] {
  const array = assertArrayLike(value, name);
  if (array.length !== 3) {
    throw new RangeError(`${name} must have length 3`);
  }
  const result: [number, number, number] = [0, 0, 0];
  for (let index = 0; index < 3; index++) {
    const component = assertFiniteNumber(array[index], `${name}[${index}]`);
    if (!Number.isInteger(component)) {
      throw new TypeError(`${name}[${index}] must be an integer`);
    }
    if (component < 0 || component > 255) {
      throw new RangeError(`${name}[${index}] must be between 0 and 255`);
    }
    result[index] = component;
  }
  return result;
}

function assertIndex(index: unknown, size: number, name = "index"): number {
  const value = assertIntegerValue(index, name);
  if (value < 0 || value >= size) {
    throw new RangeError(`${name} is out of range`);
  }
  return value;
}

function resolveCapacity(value: unknown): number {
  if (value === undefined) {
    return 0;
  }
  return assertNonNegativeInteger(value, "capacity");
}

function growCapacity(current: number, required: number): number {
  let capacity = current === 0 ? DEFAULT_CAPACITY : current;
  while (capacity < required) {
    capacity *= 2;
  }
  return capacity;
}

function normalizeComponent(value: number): number {
  const normalized = value === 0 ? 0 : value;
  return normalized;
}

function normalizedNormal(
  x: number,
  y: number,
  z: number,
): [number, number, number] {
  const length = Math.hypot(x, y, z);
  if (length === 0) {
    return [0, 0, 0];
  }
  return [
    normalizeComponent(x / length),
    normalizeComponent(y / length),
    normalizeComponent(z / length),
  ];
}

function flipped(value: number): number {
  return value === 0 ? 0 : -value;
}

function toByte(value: number): number {
  return Math.min(255, Math.max(0, Math.round(value)));
}

interface VoxelBucket {
  vx: number;
  vy: number;
  vz: number;
  indices: number[];
}

export class PointCloud extends ContainerBase<PointRecord> {
  private _positions: Float32Array;
  private _normals: Float32Array | undefined;
  private _colors: Uint8Array | undefined;
  private _attributes: Map<string, Float32Array>;

  constructor(options: PointCloudOptions = {}) {
    super();
    const input = assertOptions(options);
    const capacity = resolveCapacity(input.capacity);
    const normals = input.normals === undefined ? false : input.normals;
    const colors = input.colors === undefined ? false : input.colors;
    if (typeof normals !== "boolean") {
      throw new TypeError("normals must be a boolean");
    }
    if (typeof colors !== "boolean") {
      throw new TypeError("colors must be a boolean");
    }
    const attributeNames: string[] = [];
    if (input.attributes !== undefined) {
      if (!Array.isArray(input.attributes)) {
        throw new TypeError("attributes must be an array of strings");
      }
      for (const name of input.attributes) {
        if (typeof name !== "string") {
          throw new TypeError("attribute names must be strings");
        }
        if (attributeNames.includes(name)) {
          throw new TypeError(`duplicate attribute name ${name}`);
        }
        attributeNames.push(name);
      }
    }
    this._positions = new Float32Array(capacity * 3);
    this._normals = normals ? new Float32Array(capacity * 3) : undefined;
    this._colors = colors ? new Uint8Array(capacity * 3) : undefined;
    this._attributes = new Map();
    for (const name of attributeNames) {
      this._attributes.set(name, new Float32Array(capacity));
    }
  }

  get positions(): Float32Array {
    return this._positions;
  }

  get normals(): Float32Array | undefined {
    return this._normals;
  }

  get colors(): Uint8Array | undefined {
    return this._colors;
  }

  get hasNormals(): boolean {
    return this._normals !== undefined;
  }

  get hasColors(): boolean {
    return this._colors !== undefined;
  }

  attribute(name: string): Float32Array {
    if (typeof name !== "string") {
      throw new TypeError("attribute name must be a string");
    }
    const column = this._attributes.get(name);
    if (column === undefined) {
      throw new RangeError(`unknown attribute ${name}`);
    }
    return column;
  }

  static fromArrays(
    positions: Float32Array,
    extras: { normals?: Float32Array; colors?: Uint8Array; copy?: boolean } = {},
  ): PointCloud {
    if (!(positions instanceof Float32Array)) {
      throw new TypeError("positions must be a Float32Array");
    }
    const input = assertOptions(extras, "extras");
    const copy = input.copy === undefined ? true : input.copy;
    if (typeof copy !== "boolean") {
      throw new TypeError("copy must be a boolean");
    }
    if (positions.length % 3 !== 0) {
      throw new RangeError("positions length must be a multiple of 3");
    }
    const n = positions.length / 3;
    for (let index = 0; index < positions.length; index++) {
      if (!Number.isFinite(positions[index])) {
        throw new TypeError(`positions[${index}] must be a finite number`);
      }
    }
    let normals: Float32Array | undefined;
    if (input.normals !== undefined) {
      if (!(input.normals instanceof Float32Array)) {
        throw new TypeError("normals must be a Float32Array");
      }
      if (input.normals.length !== positions.length) {
        throw new RangeError("normals must have the same length as positions");
      }
      for (let index = 0; index < n; index++) {
        const px = input.normals[3 * index];
        const py = input.normals[3 * index + 1];
        const pz = input.normals[3 * index + 2];
        if (
          !Number.isFinite(px) ||
          !Number.isFinite(py) ||
          !Number.isFinite(pz)
        ) {
          throw new TypeError(`normal at index ${index} must be finite`);
        }
        checkNormal([px, py, pz], `normal at index ${index}`);
      }
      normals = copy ? input.normals.slice() : input.normals;
    }
    let colors: Uint8Array | undefined;
    if (input.colors !== undefined) {
      if (!(input.colors instanceof Uint8Array)) {
        throw new TypeError("colors must be a Uint8Array");
      }
      if (input.colors.length !== positions.length) {
        throw new RangeError("colors must have the same length as positions");
      }
      colors = copy ? input.colors.slice() : input.colors;
    }
    const cloud = new PointCloud({
      capacity: n,
      normals: normals !== undefined,
      colors: colors !== undefined,
    });
    cloud._positions = copy ? positions.slice() : positions;
    cloud._normals = normals;
    cloud._colors = colors;
    cloud._size = n;
    cloud.touch();
    return cloud;
  }

  static fromDepth(
    depth: Raster,
    camera: PinholeCamera,
    options: {
      pose?: SE3;
      color?: Raster;
      stride?: number;
      minDepth?: number;
      maxDepth?: number;
    } = {},
  ): PointCloud {
    if (!(depth instanceof Raster)) {
      throw new TypeError("depth must be a Raster");
    }
    if (!(camera instanceof PinholeCamera)) {
      throw new TypeError("camera must be a PinholeCamera");
    }
    const input = assertOptions(options);
    let pose: SE3 | undefined;
    if (input.pose !== undefined) {
      if (!(input.pose instanceof SE3)) {
        throw new TypeError("pose must be an SE3");
      }
      pose = input.pose;
    }
    let color: Raster | undefined;
    let colorChannels = 0;
    if (input.color !== undefined) {
      if (!(input.color instanceof Raster)) {
        throw new TypeError("color must be a Raster");
      }
      color = input.color;
      if (color.width !== depth.width || color.height !== depth.height) {
        throw new RangeError("color raster dimensions must match depth raster");
      }
      if (
        color.channels !== 1 &&
        color.channels !== 3 &&
        color.channels !== 4
      ) {
        throw new RangeError("color raster must have 1, 3, or 4 channels");
      }
      colorChannels = color.channels;
    }
    const stride =
      input.stride === undefined ? 1 : assertPositiveInteger(input.stride, "stride");
    const minDepth =
      input.minDepth === undefined
        ? 0
        : assertFiniteNumber(input.minDepth, "minDepth");
    if (minDepth < 0) {
      throw new RangeError("minDepth must be non-negative");
    }
    let maxDepth: number;
    if (input.maxDepth === undefined) {
      maxDepth = Number.POSITIVE_INFINITY;
    } else {
      if (
        typeof input.maxDepth !== "number" ||
        (input.maxDepth !== Number.POSITIVE_INFINITY &&
          !Number.isFinite(input.maxDepth))
      ) {
        throw new TypeError("maxDepth must be a finite number or Infinity");
      }
      maxDepth = input.maxDepth;
    }
    if (maxDepth < minDepth) {
      throw new RangeError("maxDepth must be at least minDepth");
    }
    const cloud = new PointCloud({ colors: color !== undefined });
    for (let y = 0; y < depth.height; y += stride) {
      for (let x = 0; x < depth.width; x += stride) {
        const z = depth.get(x, y, 0);
        if (!Number.isFinite(z) || z <= 0 || z < minDepth || z > maxDepth) {
          continue;
        }
        const local = camera.unproject(x, y, z);
        const world = pose === undefined ? local : pose.apply(local);
        if (color === undefined) {
          cloud.push({ position: world });
        } else {
          let r: number;
          let g: number;
          let b: number;
          if (colorChannels === 1) {
            r = g = b = toByte(color.get(x, y, 0));
          } else {
            r = toByte(color.get(x, y, 0));
            g = toByte(color.get(x, y, 1));
            b = toByte(color.get(x, y, 2));
          }
          cloud.push({ position: world, color: [r, g, b] });
        }
      }
    }
    return cloud;
  }

  private _ensureCapacity(required: number): void {
    const current = this._positions.length / 3;
    if (required <= current) {
      return;
    }
    const capacity = growCapacity(current, required);
    const positions = new Float32Array(capacity * 3);
    positions.set(this._positions);
    this._positions = positions;
    if (this._normals !== undefined) {
      const normals = new Float32Array(capacity * 3);
      normals.set(this._normals);
      this._normals = normals;
    }
    if (this._colors !== undefined) {
      const colors = new Uint8Array(capacity * 3);
      colors.set(this._colors);
      this._colors = colors;
    }
    for (const [name, column] of this._attributes) {
      const grown = new Float32Array(capacity);
      grown.set(column);
      this._attributes.set(name, grown);
    }
  }

  private _emptyLike(capacity: number): PointCloud {
    return new PointCloud({
      capacity,
      normals: this.hasNormals,
      colors: this.hasColors,
      attributes: Array.from(this._attributes.keys()),
    });
  }

  private _copyRowTo(
    target: PointCloud,
    sourceIndex: number,
    targetIndex: number,
  ): void {
    const sourceBase = sourceIndex * 3;
    const targetBase = targetIndex * 3;
    target._positions[targetBase] = this._positions[sourceBase];
    target._positions[targetBase + 1] = this._positions[sourceBase + 1];
    target._positions[targetBase + 2] = this._positions[sourceBase + 2];
    if (target._normals !== undefined && this._normals !== undefined) {
      target._normals[targetBase] = this._normals[sourceBase];
      target._normals[targetBase + 1] = this._normals[sourceBase + 1];
      target._normals[targetBase + 2] = this._normals[sourceBase + 2];
    }
    if (target._colors !== undefined && this._colors !== undefined) {
      target._colors[targetBase] = this._colors[sourceBase];
      target._colors[targetBase + 1] = this._colors[sourceBase + 1];
      target._colors[targetBase + 2] = this._colors[sourceBase + 2];
    }
    for (const [name, targetColumn] of target._attributes) {
      const sourceColumn = this._attributes.get(name);
      if (sourceColumn !== undefined) {
        targetColumn[targetIndex] = sourceColumn[sourceIndex];
      }
    }
  }

  push(point: PointRecord): number {
    const input = assertOptions(point, "point");
    const position = readVec3(input.position, "position");
    let normal: [number, number, number] | undefined;
    if (this._normals !== undefined) {
      normal =
        input.normal === undefined
          ? [0, 0, 0]
          : readNormal(input.normal, "normal");
    }
    let color: [number, number, number] | undefined;
    if (this._colors !== undefined) {
      color =
        input.color === undefined ? [0, 0, 0] : readColor(input.color, "color");
    }
    let attributes: Record<string, unknown> | undefined;
    if (this._attributes.size > 0 && input.attributes !== undefined) {
      attributes = assertOptions(input.attributes, "attributes");
    }
    const attributeValues: number[] = [];
    for (const name of this._attributes.keys()) {
      const raw = attributes === undefined ? undefined : attributes[name];
      attributeValues.push(
        raw === undefined ? 0 : float32Value(raw, `attributes.${name}`),
      );
    }
    const index = this._size;
    this._ensureCapacity(index + 1);
    const base = index * 3;
    this._positions[base] = position[0];
    this._positions[base + 1] = position[1];
    this._positions[base + 2] = position[2];
    if (this._normals !== undefined && normal !== undefined) {
      this._normals[base] = normal[0];
      this._normals[base + 1] = normal[1];
      this._normals[base + 2] = normal[2];
    }
    if (this._colors !== undefined && color !== undefined) {
      this._colors[base] = color[0];
      this._colors[base + 1] = color[1];
      this._colors[base + 2] = color[2];
    }
    let attributeIndex = 0;
    for (const column of this._attributes.values()) {
      column[index] = attributeValues[attributeIndex++] as number;
    }
    this._size = index + 1;
    this.touch();
    return index;
  }

  get(index: number): PointRecord {
    const position = assertIndex(index, this._size);
    const base = position * 3;
    const record: PointRecord = {
      position: [
        this._positions[base] as number,
        this._positions[base + 1] as number,
        this._positions[base + 2] as number,
      ],
    };
    if (this._normals !== undefined) {
      record.normal = [
        this._normals[base] as number,
        this._normals[base + 1] as number,
        this._normals[base + 2] as number,
      ];
    }
    if (this._colors !== undefined) {
      record.color = [
        this._colors[base] as number,
        this._colors[base + 1] as number,
        this._colors[base + 2] as number,
      ];
    }
    if (this._attributes.size > 0) {
      const attributes: Record<string, number> = {};
      for (const [name, column] of this._attributes) {
        attributes[name] = column[position] as number;
      }
      record.attributes = attributes;
    }
    return record;
  }

  position(index: number): [number, number, number] {
    const position = assertIndex(index, this._size);
    const base = position * 3;
    return [
      this._positions[base] as number,
      this._positions[base + 1] as number,
      this._positions[base + 2] as number,
    ];
  }

  select(indices: ArrayLike<number>): PointCloud {
    const list = assertArrayLike(indices, "indices");
    const selected = new Array<number>(list.length);
    for (let index = 0; index < list.length; index++) {
      selected[index] = assertIndex(list[index], this._size);
    }
    const result = this._emptyLike(selected.length);
    for (let index = 0; index < selected.length; index++) {
      this._copyRowTo(result, selected[index] as number, index);
    }
    result._size = selected.length;
    result.touch();
    return result;
  }

  concat(other: PointCloud): PointCloud {
    if (!(other instanceof PointCloud)) {
      throw new TypeError("other must be a PointCloud");
    }
    if (this.hasNormals !== other.hasNormals) {
      throw new TypeError("point clouds must agree on normals");
    }
    if (this.hasColors !== other.hasColors) {
      throw new TypeError("point clouds must agree on colors");
    }
    if (this._attributes.size !== other._attributes.size) {
      throw new TypeError("point clouds must have the same attributes");
    }
    for (const name of this._attributes.keys()) {
      if (!other._attributes.has(name)) {
        throw new TypeError("point clouds must have the same attributes");
      }
    }
    const total = this._size + other._size;
    const result = this._emptyLike(total);
    for (let index = 0; index < this._size; index++) {
      this._copyRowTo(result, index, index);
    }
    for (let index = 0; index < other._size; index++) {
      other._copyRowTo(result, index, this._size + index);
    }
    result._size = total;
    result.touch();
    return result;
  }

  transform(pose: SE3): PointCloud {
    if (!(pose instanceof SE3)) {
      throw new TypeError("pose must be an SE3");
    }
    const result = this._emptyLike(this._size);
    for (let index = 0; index < this._size; index++) {
      const base = index * 3;
      const position = pose.apply([
        this._positions[base] as number,
        this._positions[base + 1] as number,
        this._positions[base + 2] as number,
      ]);
      const px = float32Value(position[0], "transformed position");
      const py = float32Value(position[1], "transformed position");
      const pz = float32Value(position[2], "transformed position");
      result._positions[base] = px;
      result._positions[base + 1] = py;
      result._positions[base + 2] = pz;
      if (this._normals !== undefined && result._normals !== undefined) {
        const rotated = pose.rotation.apply([
          this._normals[base] as number,
          this._normals[base + 1] as number,
          this._normals[base + 2] as number,
        ]);
        const normalized = normalizedNormal(rotated[0], rotated[1], rotated[2]);
        result._normals[base] = normalized[0];
        result._normals[base + 1] = normalized[1];
        result._normals[base + 2] = normalized[2];
      }
      if (this._colors !== undefined && result._colors !== undefined) {
        result._colors[base] = this._colors[base] as number;
        result._colors[base + 1] = this._colors[base + 1] as number;
        result._colors[base + 2] = this._colors[base + 2] as number;
      }
      for (const [name, targetColumn] of result._attributes) {
        targetColumn[index] = this._attributes.get(name)![index] as number;
      }
    }
    result._size = this._size;
    result.touch();
    return result;
  }

  bounds(): { min: Vec3; max: Vec3 } | undefined {
    if (this._size === 0) {
      return undefined;
    }
    let minX = Number.POSITIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let minZ = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;
    let maxZ = Number.NEGATIVE_INFINITY;
    for (let index = 0; index < this._size; index++) {
      const base = index * 3;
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

  centroid(): Vec3 | undefined {
    if (this._size === 0) {
      return undefined;
    }
    let x = 0;
    let y = 0;
    let z = 0;
    for (let index = 0; index < this._size; index++) {
      const base = index * 3;
      x += this._positions[base] as number;
      y += this._positions[base + 1] as number;
      z += this._positions[base + 2] as number;
    }
    const inverse = 1 / this._size;
    return [x * inverse, y * inverse, z * inverse];
  }

  voxelDownsample(
    voxelSize: number,
    options: { reduce?: ReduceMode } = {},
  ): PointCloud {
    const size = assertPositiveNumber(voxelSize, "voxelSize");
    const input = assertOptions(options);
    const reduce = input.reduce === undefined ? "centroid" : input.reduce;
    if (
      reduce !== "centroid" &&
      reduce !== "first" &&
      reduce !== "closest-to-centroid"
    ) {
      throw new TypeError(
        "reduce must be centroid, first, or closest-to-centroid",
      );
    }
    const buckets = new Map<string, VoxelBucket>();
    for (let index = 0; index < this._size; index++) {
      const base = index * 3;
      const px = this._positions[base] as number;
      const py = this._positions[base + 1] as number;
      const pz = this._positions[base + 2] as number;
      const rawX = Math.floor(px / size);
      const rawY = Math.floor(py / size);
      const rawZ = Math.floor(pz / size);
      const vx = rawX === 0 ? 0 : rawX;
      const vy = rawY === 0 ? 0 : rawY;
      const vz = rawZ === 0 ? 0 : rawZ;
      const key = `${vx},${vy},${vz}`;
      const bucket = buckets.get(key);
      if (bucket === undefined) {
        buckets.set(key, { vx, vy, vz, indices: [index] });
      } else {
        bucket.indices.push(index);
      }
    }
    const ordered = Array.from(buckets.values());
    ordered.sort(
      (a, b) => a.vx - b.vx || a.vy - b.vy || a.vz - b.vz,
    );
    const result = this._emptyLike(ordered.length);
    for (let output = 0; output < ordered.length; output++) {
      const bucket = ordered[output] as VoxelBucket;
      if (reduce === "first") {
        this._copyRowTo(result, bucket.indices[0] as number, output);
        continue;
      }
      const count = bucket.indices.length;
      let cx = 0;
      let cy = 0;
      let cz = 0;
      for (const index of bucket.indices) {
        const base = index * 3;
        cx += this._positions[base] as number;
        cy += this._positions[base + 1] as number;
        cz += this._positions[base + 2] as number;
      }
      cx /= count;
      cy /= count;
      cz /= count;
      if (reduce === "closest-to-centroid") {
        let bestIndex = bucket.indices[0] as number;
        let bestDistance = Number.POSITIVE_INFINITY;
        for (const index of bucket.indices) {
          const base = index * 3;
          const dx = (this._positions[base] as number) - cx;
          const dy = (this._positions[base + 1] as number) - cy;
          const dz = (this._positions[base + 2] as number) - cz;
          const distance = dx * dx + dy * dy + dz * dz;
          if (distance < bestDistance) {
            bestDistance = distance;
            bestIndex = index;
          }
        }
        this._copyRowTo(result, bestIndex, output);
        continue;
      }
      const base = output * 3;
      result._positions[base] = cx;
      result._positions[base + 1] = cy;
      result._positions[base + 2] = cz;
      if (this._normals !== undefined && result._normals !== undefined) {
        let nx = 0;
        let ny = 0;
        let nz = 0;
        for (const index of bucket.indices) {
          const sourceBase = index * 3;
          nx += this._normals[sourceBase] as number;
          ny += this._normals[sourceBase + 1] as number;
          nz += this._normals[sourceBase + 2] as number;
        }
        const normal = normalizedNormal(nx, ny, nz);
        result._normals[base] = normal[0];
        result._normals[base + 1] = normal[1];
        result._normals[base + 2] = normal[2];
      }
      if (this._colors !== undefined && result._colors !== undefined) {
        for (let channel = 0; channel < 3; channel++) {
          let sum = 0;
          for (const index of bucket.indices) {
            sum += this._colors[index * 3 + channel] as number;
          }
          result._colors[base + channel] = toByte(sum / count);
        }
      }
      for (const [name, targetColumn] of result._attributes) {
        const sourceColumn = this._attributes.get(name)!;
        let sum = 0;
        for (const index of bucket.indices) {
          sum += sourceColumn[index] as number;
        }
        targetColumn[output] = sum / count;
      }
    }
    result._size = ordered.length;
    result.touch();
    return result;
  }

  buildIndex(): KdTree<number> {
    const entries: Array<[readonly number[], number]> = new Array(this._size);
    for (let index = 0; index < this._size; index++) {
      const base = index * 3;
      entries[index] = [
        [
          this._positions[base] as number,
          this._positions[base + 1] as number,
          this._positions[base + 2] as number,
        ],
        index,
      ];
    }
    const tree = new KdTree<number>({ dimensions: 3 });
    tree.build(entries);
    return tree;
  }

  private _neighbourIndices(tree: KdTree<number>, k: number | undefined, radius: number | undefined, index: number): number[] {
    const base = index * 3;
    const point = [
      this._positions[base] as number,
      this._positions[base + 1] as number,
      this._positions[base + 2] as number,
    ];
    const result: number[] = [];
    if (radius !== undefined) {
      for (const candidate of tree.range(point, radius)) {
        const value = candidate.value;
        if (!Number.isInteger(value)) {
          throw new TypeError("index values must be integers");
        }
        if (value < 0 || value >= this._size) {
          throw new RangeError("index value is out of range");
        }
        if (value === index) {
          continue;
        }
        result.push(value);
        if (k !== undefined && result.length >= k) {
          break;
        }
      }
      return result;
    }
    const limit = (k ?? 10) + 1;
    for (const candidate of tree.nearest(point, limit)) {
      const value = candidate.value;
      if (!Number.isInteger(value)) {
        throw new TypeError("index values must be integers");
      }
      if (value < 0 || value >= this._size) {
        throw new RangeError("index value is out of range");
      }
      if (value === index) {
        continue;
      }
      result.push(value);
      if (result.length >= (k ?? 10)) {
        break;
      }
    }
    return result;
  }

  estimateNormals(
    options: { k?: number; radius?: number; index?: KdTree<number> } = {},
  ): this {
    const input = assertOptions(options);
    const k =
      input.k === undefined ? undefined : assertPositiveInteger(input.k, "k");
    let radius: number | undefined;
    if (input.radius !== undefined) {
      radius = assertFiniteNumber(input.radius, "radius");
      if (radius < 0) {
        throw new RangeError("radius must be non-negative");
      }
    }
    let tree: KdTree<number>;
    if (input.index !== undefined) {
      if (!(input.index instanceof KdTree)) {
        throw new TypeError("index must be a KdTree");
      }
      if (input.index.dimensions !== 3) {
        throw new RangeError("index must have three dimensions");
      }
      tree = input.index;
    } else {
      tree = this.buildIndex();
    }
    if (this._normals === undefined) {
      this._normals = new Float32Array(this._positions.length);
    }
    for (let index = 0; index < this._size; index++) {
      const neighbours = this._neighbourIndices(tree, k, radius, index);
      const base = index * 3;
      if (neighbours.length < 3) {
        this._normals[base] = 0;
        this._normals[base + 1] = 0;
        this._normals[base + 2] = 0;
        continue;
      }
      let mx = 0;
      let my = 0;
      let mz = 0;
      for (const neighbour of neighbours) {
        const neighbourBase = neighbour * 3;
        mx += this._positions[neighbourBase] as number;
        my += this._positions[neighbourBase + 1] as number;
        mz += this._positions[neighbourBase + 2] as number;
      }
      const inverse = 1 / neighbours.length;
      mx *= inverse;
      my *= inverse;
      mz *= inverse;
      let xx = 0;
      let xy = 0;
      let xz = 0;
      let yy = 0;
      let yz = 0;
      let zz = 0;
      for (const neighbour of neighbours) {
        const neighbourBase = neighbour * 3;
        const dx = (this._positions[neighbourBase] as number) - mx;
        const dy = (this._positions[neighbourBase + 1] as number) - my;
        const dz = (this._positions[neighbourBase + 2] as number) - mz;
        xx += dx * dx;
        xy += dx * dy;
        xz += dx * dz;
        yy += dy * dy;
        yz += dy * dz;
        zz += dz * dz;
      }
      xx *= inverse;
      xy *= inverse;
      xz *= inverse;
      yy *= inverse;
      yz *= inverse;
      zz *= inverse;
      const eigen = new SymmetricEigen([
        [xx, xy, xz],
        [xy, yy, yz],
        [xz, yz, zz],
      ]);
      const values = eigen.eigenvalues();
      const largest = Math.max(values[2] as number, 0);
      if (
        !(largest > 0) ||
        !Number.isFinite(largest) ||
        (values[1] as number) <= RANK_TOLERANCE * largest
      ) {
        this._normals[base] = 0;
        this._normals[base + 1] = 0;
        this._normals[base + 2] = 0;
        continue;
      }
      const vector = eigen.eigenvector(0);
      const normal = normalizedNormal(
        vector[0] as number,
        vector[1] as number,
        vector[2] as number,
      );
      this._normals[base] = normal[0];
      this._normals[base + 1] = normal[1];
      this._normals[base + 2] = normal[2];
    }
    this.touch();
    return this;
  }

  orientNormals(
    options: { toward: Vec3 } | { mst: { k?: number; seed?: number } },
  ): this {
    const input = assertOptions(options);
    if (this._normals === undefined) {
      throw new TypeError("point cloud has no normals");
    }
    const hasToward = input.toward !== undefined;
    const hasMst = input.mst !== undefined;
    if (hasToward === hasMst) {
      throw new TypeError("orientNormals requires exactly one of toward or mst");
    }
    if (hasToward) {
      const target = readVec3(input.toward, "toward");
      const normals = this._normals;
      for (let index = 0; index < this._size; index++) {
        const base = index * 3;
        const nx = normals[base] as number;
        const ny = normals[base + 1] as number;
        const nz = normals[base + 2] as number;
        if (nx === 0 && ny === 0 && nz === 0) {
          continue;
        }
        const dx = target[0] - (this._positions[base] as number);
        const dy = target[1] - (this._positions[base + 1] as number);
        const dz = target[2] - (this._positions[base + 2] as number);
        if (nx * dx + ny * dy + nz * dz < 0) {
          normals[base] = flipped(nx);
          normals[base + 1] = flipped(ny);
          normals[base + 2] = flipped(nz);
        }
      }
      this.touch();
      return this;
    }
    const mstOptions = assertOptions(input.mst, "mst");
    const k =
      mstOptions.k === undefined
        ? 10
        : assertPositiveInteger(mstOptions.k, "k");
    let seed: number | undefined;
    if (mstOptions.seed !== undefined) {
      seed = assertNonNegativeInteger(mstOptions.seed, "seed");
      if (seed >= this._size) {
        throw new RangeError("seed is out of range");
      }
    }
    if (this._size === 0) {
      this.touch();
      return this;
    }
    const normals = this._normals;
    const tree = this.buildIndex();
    const graph = new AdjacencyList<unknown, unknown>();
    for (let index = 0; index < this._size; index++) {
      graph.addVertex(index);
    }
    const seen = new Set<string>();
    for (let index = 0; index < this._size; index++) {
      const neighbours = this._neighbourIndices(tree, k, undefined, index);
      const base = index * 3;
      const nix = normals[base] as number;
      const niy = normals[base + 1] as number;
      const niz = normals[base + 2] as number;
      for (const neighbour of neighbours) {
        const a = index < neighbour ? index : neighbour;
        const b = index < neighbour ? neighbour : index;
        const key = `${a}:${b}`;
        if (seen.has(key)) {
          continue;
        }
        seen.add(key);
        const neighbourBase = neighbour * 3;
        const dot =
          nix * (normals[neighbourBase] as number) +
          niy * (normals[neighbourBase + 1] as number) +
          niz * (normals[neighbourBase + 2] as number);
        graph.addEdge(a, b, 1 - Math.abs(dot));
      }
    }
    const edges = minimumSpanningTree(graph);
    const adjacency: number[][] = Array.from(
      { length: this._size },
      () => [],
    );
    for (const edge of edges) {
      const a = edge.from as number;
      const b = edge.to as number;
      adjacency[a]!.push(b);
      adjacency[b]!.push(a);
    }
    const visited = new Uint8Array(this._size);
    const processed = new Uint8Array(this._size);
    for (let start = 0; start < this._size; start++) {
      if (visited[start] === 1) {
        continue;
      }
      const component: number[] = [];
      const stack = [start];
      visited[start] = 1;
      while (stack.length > 0) {
        const vertex = stack.pop() as number;
        component.push(vertex);
        for (const neighbour of adjacency[vertex]!) {
          if (visited[neighbour] === 0) {
            visited[neighbour] = 1;
            stack.push(neighbour);
          }
        }
      }
      let root = -1;
      if (seed !== undefined && component.includes(seed)) {
        root = seed;
      } else {
        let bestZ = Number.NEGATIVE_INFINITY;
        for (const vertex of component) {
          const z = this._positions[vertex * 3 + 2] as number;
          if (
            z > bestZ ||
            (z === bestZ && (root === -1 || vertex < root))
          ) {
            bestZ = z;
            root = vertex;
          }
        }
      }
      const rootBase = root * 3;
      if ((normals[rootBase + 2] as number) < 0) {
        normals[rootBase] = flipped(normals[rootBase] as number);
        normals[rootBase + 1] = flipped(normals[rootBase + 1] as number);
        normals[rootBase + 2] = flipped(normals[rootBase + 2] as number);
      }
      processed[root] = 1;
      const queue = [root];
      let head = 0;
      while (head < queue.length) {
        const parent = queue[head++] as number;
        const parentBase = parent * 3;
        const pnx = normals[parentBase] as number;
        const pny = normals[parentBase + 1] as number;
        const pnz = normals[parentBase + 2] as number;
        for (const child of adjacency[parent]!) {
          if (processed[child] === 1) {
            continue;
          }
          processed[child] = 1;
          const childBase = child * 3;
          const cnx = normals[childBase] as number;
          const cny = normals[childBase + 1] as number;
          const cnz = normals[childBase + 2] as number;
          if (
            !(pnx === 0 && pny === 0 && pnz === 0) &&
            !(cnx === 0 && cny === 0 && cnz === 0) &&
            pnx * cnx + pny * cny + pnz * cnz < 0
          ) {
            normals[childBase] = flipped(cnx);
            normals[childBase + 1] = flipped(cny);
            normals[childBase + 2] = flipped(cnz);
          }
          queue.push(child);
        }
      }
    }
    this.touch();
    return this;
  }

  removeStatisticalOutliers(
    options: { k?: number; stdRatio?: number } = {},
  ): { cloud: PointCloud; kept: Int32Array } {
    const input = assertOptions(options);
    const k =
      input.k === undefined ? 20 : assertPositiveInteger(input.k, "k");
    let stdRatio: number;
    if (input.stdRatio === undefined) {
      stdRatio = 2;
    } else {
      stdRatio = assertFiniteNumber(input.stdRatio, "stdRatio");
      if (stdRatio < 0) {
        throw new RangeError("stdRatio must be non-negative");
      }
    }
    if (this._size === 0) {
      return { cloud: this.select(new Int32Array(0)), kept: new Int32Array(0) };
    }
    const tree = this.buildIndex();
    const distances = new Float64Array(this._size);
    for (let index = 0; index < this._size; index++) {
      const neighbours = this._neighbourIndices(tree, k, undefined, index);
      if (neighbours.length === 0) {
        distances[index] = 0;
        continue;
      }
      const base = index * 3;
      const px = this._positions[base] as number;
      const py = this._positions[base + 1] as number;
      const pz = this._positions[base + 2] as number;
      let sum = 0;
      for (const neighbour of neighbours) {
        const neighbourBase = neighbour * 3;
        const dx = (this._positions[neighbourBase] as number) - px;
        const dy = (this._positions[neighbourBase + 1] as number) - py;
        const dz = (this._positions[neighbourBase + 2] as number) - pz;
        sum += Math.hypot(dx, dy, dz);
      }
      distances[index] = sum / neighbours.length;
    }
    let mean = 0;
    for (let index = 0; index < this._size; index++) {
      mean += distances[index] as number;
    }
    mean /= this._size;
    let variance = 0;
    for (let index = 0; index < this._size; index++) {
      const difference = (distances[index] as number) - mean;
      variance += difference * difference;
    }
    variance /= this._size;
    const threshold = mean + stdRatio * Math.sqrt(variance);
    const kept: number[] = [];
    for (let index = 0; index < this._size; index++) {
      if ((distances[index] as number) <= threshold) {
        kept.push(index);
      }
    }
    return {
      cloud: this.select(kept),
      kept: Int32Array.from(kept),
    };
  }

  removeRadiusOutliers(
    radius: number,
    minNeighbours: number,
  ): { cloud: PointCloud; kept: Int32Array } {
    const distance = assertFiniteNumber(radius, "radius");
    if (distance < 0) {
      throw new RangeError("radius must be non-negative");
    }
    const minimum = assertNonNegativeInteger(minNeighbours, "minNeighbours");
    if (this._size === 0) {
      return { cloud: this.select(new Int32Array(0)), kept: new Int32Array(0) };
    }
    const tree = this.buildIndex();
    const kept: number[] = [];
    for (let index = 0; index < this._size; index++) {
      const base = index * 3;
      const point = [
        this._positions[base] as number,
        this._positions[base + 1] as number,
        this._positions[base + 2] as number,
      ];
      let count = 0;
      for (const candidate of tree.range(point, distance)) {
        const value = candidate.value;
        if (!Number.isInteger(value)) {
          throw new TypeError("index values must be integers");
        }
        if (value < 0 || value >= this._size) {
          throw new RangeError("index value is out of range");
        }
        if (value !== index) {
          count++;
        }
      }
      if (count >= minimum) {
        kept.push(index);
      }
    }
    return {
      cloud: this.select(kept),
      kept: Int32Array.from(kept),
    };
  }

  clear(): void {
    this._size = 0;
    this.touch();
  }

  toArray(): PointRecord[] {
    const result = new Array<PointRecord>(this._size);
    for (let index = 0; index < this._size; index++) {
      result[index] = this.get(index);
    }
    return result;
  }

  [Symbol.iterator](): IterableIterator<PointRecord> {
    return this.snapshotIterator(this.toArray());
  }

  validate(): true | string {
    if (!(this._positions instanceof Float32Array)) {
      return "positions must be a Float32Array";
    }
    if (this._positions.length % 3 !== 0) {
      return "positions length must be a multiple of 3";
    }
    const capacity = this._positions.length / 3;
    if (!Number.isInteger(this._size) || this._size < 0) {
      return "size must be a non-negative integer";
    }
    if (this._size > capacity) {
      return "size exceeds column capacity";
    }
    if (this._normals !== undefined) {
      if (!(this._normals instanceof Float32Array)) {
        return "normals must be a Float32Array";
      }
      if (this._normals.length !== this._positions.length) {
        return "normals length does not match positions";
      }
    }
    if (this._colors !== undefined) {
      if (!(this._colors instanceof Uint8Array)) {
        return "colors must be a Uint8Array";
      }
      if (this._colors.length !== this._positions.length) {
        return "colors length does not match positions";
      }
    }
    for (const [name, column] of this._attributes) {
      if (typeof name !== "string") {
        return "attribute names must be strings";
      }
      if (!(column instanceof Float32Array)) {
        return "attributes must be Float32Arrays";
      }
      if (column.length !== capacity) {
        return "attribute column length does not match capacity";
      }
    }
    for (let index = 0; index < this._size; index++) {
      const base = index * 3;
      if (
        !Number.isFinite(this._positions[base]) ||
        !Number.isFinite(this._positions[base + 1]) ||
        !Number.isFinite(this._positions[base + 2])
      ) {
        return `point at index ${index} has a non-finite position`;
      }
      if (this._normals !== undefined) {
        const nx = this._normals[base] as number;
        const ny = this._normals[base + 1] as number;
        const nz = this._normals[base + 2] as number;
        if (!Number.isFinite(nx) || !Number.isFinite(ny) || !Number.isFinite(nz)) {
          return `point at index ${index} has a non-finite normal`;
        }
        const norm = Math.hypot(nx, ny, nz);
        if (norm !== 0 && Math.abs(norm - 1) > NORMAL_TOLERANCE) {
          return `point at index ${index} has a non-unit normal`;
        }
      }
      for (const [name, column] of this._attributes) {
        if (!Number.isFinite(column[index])) {
          return `point at index ${index} has a non-finite attribute ${name}`;
        }
      }
    }
    return true;
  }

  serialize(): string {
    const n = this._size;
    const payload: Record<string, unknown> = {
      positions: Array.from(this._positions.subarray(0, n * 3)),
    };
    if (this._normals !== undefined) {
      payload.normals = Array.from(this._normals.subarray(0, n * 3));
    }
    if (this._colors !== undefined) {
      payload.colors = Array.from(this._colors.subarray(0, n * 3));
    }
    if (this._attributes.size > 0) {
      const attributes: Record<string, number[]> = {};
      for (const [name, column] of this._attributes) {
        attributes[name] = Array.from(column.subarray(0, n));
      }
      payload.attributes = attributes;
    }
    return serializeRecord("PointCloud", payload);
  }

  static deserialize(json: unknown): PointCloud {
    const record = parseSerialized(json, "PointCloud");
    const positionsRaw = readArray(record, "positions");
    if (positionsRaw.length % 3 !== 0) {
      throw new TypeError("positions must have a length divisible by 3");
    }
    const n = positionsRaw.length / 3;
    const positions = new Float32Array(positionsRaw.length);
    for (let index = 0; index < positionsRaw.length; index++) {
      positions[index] = float32Value(
        readNumberValue(positionsRaw[index], `positions[${index}]`),
        `positions[${index}]`,
      );
    }
    let normals: Float32Array | undefined;
    if (record.normals !== undefined) {
      const normalsRaw = readArray(record, "normals");
      if (normalsRaw.length !== positionsRaw.length) {
        throw new TypeError("normals must have the same length as positions");
      }
      normals = new Float32Array(normalsRaw.length);
      for (let index = 0; index < normalsRaw.length; index++) {
        normals[index] = float32Value(
          readNumberValue(normalsRaw[index], `normals[${index}]`),
          `normals[${index}]`,
        );
      }
    }
    let colors: Uint8Array | undefined;
    if (record.colors !== undefined) {
      const colorsRaw = readArray(record, "colors");
      if (colorsRaw.length !== positionsRaw.length) {
        throw new TypeError("colors must have the same length as positions");
      }
      colors = new Uint8Array(colorsRaw.length);
      for (let index = 0; index < colorsRaw.length; index++) {
        const value = colorsRaw[index];
        if (
          typeof value !== "number" ||
          !Number.isInteger(value) ||
          value < 0 ||
          value > 255
        ) {
          throw new TypeError(`colors[${index}] must be an integer in 0..255`);
        }
        colors[index] = value;
      }
    }
    let attributes: Map<string, Float32Array> | undefined;
    if (record.attributes !== undefined) {
      const raw = readObject(record.attributes, "attributes");
      attributes = new Map();
      for (const name of Object.keys(raw)) {
        const valuesRaw = readArray(raw, name);
        if (valuesRaw.length !== n) {
          throw new TypeError(`attributes.${name} must have length ${n}`);
        }
        const column = new Float32Array(n);
        for (let index = 0; index < n; index++) {
          column[index] = float32Value(
            readNumberValue(valuesRaw[index], `attributes.${name}[${index}]`),
            `attributes.${name}[${index}]`,
          );
        }
        attributes.set(name, column);
      }
    }
    const cloud = new PointCloud({
      capacity: n,
      normals: normals !== undefined,
      colors: colors !== undefined,
      attributes: attributes === undefined ? [] : Array.from(attributes.keys()),
    });
    cloud._positions = positions;
    cloud._normals = normals;
    cloud._colors = colors;
    cloud._attributes = attributes ?? new Map();
    cloud._size = n;
    cloud.touch();
    const issue = cloud.validate();
    if (issue !== true) {
      throw new TypeError(issue);
    }
    return cloud;
  }
}
