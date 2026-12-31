import {
  parseSerialized,
  readArray,
  readNumber,
  readNumberValue,
  readObject,
  serializeRecord,
  type Serializable,
} from "../core/index.ts";
import type { Vec3 } from "../vision/so3.ts";
import {
  assertFiniteNumber,
  assertPositiveInteger,
  assertPositiveNumber,
  assertVoxelOptions,
  checkVoxelChannelValue,
  createVoxelChannelArray,
  readVec3,
  resolveVoxelChannels,
  type VoxelChannelArray,
  type VoxelChannelSpec,
  type VoxelChannelType,
} from "./voxel-channel.ts";

const MAX_VOXELS = 2 ** 30;

function assertVoxelCoordinate(
  value: unknown,
  limit: number,
  name: string,
): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < 0 || value >= limit) {
    throw new RangeError(`${name} is out of range`);
  }
  return value;
}

export class DenseVoxelGrid implements Serializable {
  readonly dimensions: readonly [number, number, number];
  readonly voxelSize: number;
  readonly origin: Vec3;
  private readonly _specs: VoxelChannelSpec[];
  private readonly _channels: Map<string, VoxelChannelArray>;
  private readonly _channelOrder: string[];

  constructor(options: {
    dimensions: readonly [number, number, number];
    voxelSize: number;
    origin?: Vec3;
    channels: Readonly<Record<string, VoxelChannelType>>;
    fill?: Readonly<Record<string, number>>;
  }) {
    const input = assertVoxelOptions(options);
    const rawDimensions = readVec3(input.dimensions, "dimensions");
    const x = assertPositiveInteger(rawDimensions[0], "dimensions[0]");
    const y = assertPositiveInteger(rawDimensions[1], "dimensions[1]");
    const z = assertPositiveInteger(rawDimensions[2], "dimensions[2]");
    const total = x * y * z;
    if (!Number.isSafeInteger(total) || total > MAX_VOXELS) {
      throw new RangeError("grid volume exceeds 2^30 voxels");
    }
    this.dimensions = Object.freeze([x, y, z] as const);
    this.voxelSize = assertPositiveNumber(input.voxelSize, "voxelSize");
    const origin =
      input.origin === undefined ? ([0, 0, 0] as const) : readVec3(input.origin, "origin");
    this.origin = Object.freeze([origin[0], origin[1], origin[2]] as const);
    this._specs = resolveVoxelChannels(input.channels, input.fill);
    this._channels = new Map();
    this._channelOrder = [];
    for (const spec of this._specs) {
      const array = createVoxelChannelArray(spec.type, total);
      if (spec.fill !== 0) {
        array.fill(spec.fill);
      }
      this._channels.set(spec.name, array);
      this._channelOrder.push(spec.name);
    }
  }

  private _channelSpec(name: string): VoxelChannelSpec {
    if (typeof name !== "string") {
      throw new TypeError("channel name must be a string");
    }
    for (const spec of this._specs) {
      if (spec.name === name) {
        return spec;
      }
    }
    throw new RangeError(`unknown channel ${name}`);
  }

  channel(name: string): VoxelChannelArray {
    this._channelSpec(name);
    return this._channels.get(name) as VoxelChannelArray;
  }

  index(x: number, y: number, z: number): number {
    const [dimX, dimY, dimZ] = this.dimensions;
    const vx = assertVoxelCoordinate(x, dimX, "x");
    const vy = assertVoxelCoordinate(y, dimY, "y");
    const vz = assertVoxelCoordinate(z, dimZ, "z");
    return (vz * dimY + vy) * dimX + vx;
  }

  get(name: string, x: number, y: number, z: number): number {
    const spec = this._channelSpec(name);
    const array = this._channels.get(spec.name) as VoxelChannelArray;
    return array[this.index(x, y, z)] as number;
  }

  set(name: string, x: number, y: number, z: number, value: number): void {
    const spec = this._channelSpec(name);
    const checked = checkVoxelChannelValue(value, spec.type, "value");
    const array = this._channels.get(spec.name) as VoxelChannelArray;
    array[this.index(x, y, z)] = checked;
  }

  sample(name: string, world: Vec3): number | undefined {
    const spec = this._channelSpec(name);
    const position = readVec3(world, "world");
    const offset = this.worldToVoxel(position);
    const [dimX, dimY, dimZ] = this.dimensions;
    for (let axis = 0; axis < 3; axis++) {
      const coordinate = offset[axis] as number;
      const limit = (axis === 0 ? dimX : axis === 1 ? dimY : dimZ) - 1;
      if (coordinate < 0 || coordinate > limit) {
        return undefined;
      }
    }
    const array = this._channels.get(spec.name) as VoxelChannelArray;
    const x = offset[0] as number;
    const y = offset[1] as number;
    const z = offset[2] as number;
    const x0 = Math.floor(x);
    const y0 = Math.floor(y);
    const z0 = Math.floor(z);
    const x1 = Math.min(x0 + 1, dimX - 1);
    const y1 = Math.min(y0 + 1, dimY - 1);
    const z1 = Math.min(z0 + 1, dimZ - 1);
    const fx = x - x0;
    const fy = y - y0;
    const fz = z - z0;
    const c000 = array[this._linear(x0, y0, z0)] as number;
    const c100 = array[this._linear(x1, y0, z0)] as number;
    const c010 = array[this._linear(x0, y1, z0)] as number;
    const c110 = array[this._linear(x1, y1, z0)] as number;
    const c001 = array[this._linear(x0, y0, z1)] as number;
    const c101 = array[this._linear(x1, y0, z1)] as number;
    const c011 = array[this._linear(x0, y1, z1)] as number;
    const c111 = array[this._linear(x1, y1, z1)] as number;
    const c00 = c000 * (1 - fx) + c100 * fx;
    const c10 = c010 * (1 - fx) + c110 * fx;
    const c01 = c001 * (1 - fx) + c101 * fx;
    const c11 = c011 * (1 - fx) + c111 * fx;
    const c0 = c00 * (1 - fy) + c10 * fy;
    const c1 = c01 * (1 - fy) + c11 * fy;
    return c0 * (1 - fz) + c1 * fz;
  }

  private _linear(x: number, y: number, z: number): number {
    const [dimX, dimY] = this.dimensions;
    return (z * dimY + y) * dimX + x;
  }

  worldToVoxel(world: Vec3): [number, number, number] {
    const p = readVec3(world, "world");
    const scale = 1 / this.voxelSize;
    return [
      (p[0] - this.origin[0]) * scale,
      (p[1] - this.origin[1]) * scale,
      (p[2] - this.origin[2]) * scale,
    ];
  }

  voxelToWorld(x: number, y: number, z: number): [number, number, number] {
    const vx = assertFiniteNumber(x, "x");
    const vy = assertFiniteNumber(y, "y");
    const vz = assertFiniteNumber(z, "z");
    const size = this.voxelSize;
    return [
      this.origin[0] + vx * size,
      this.origin[1] + vy * size,
      this.origin[2] + vz * size,
    ];
  }

  validate(): true | string {
    if (this.dimensions.length !== 3) {
      return "dimensions must have length 3";
    }
    for (let axis = 0; axis < 3; axis++) {
      const dimension = this.dimensions[axis];
      if (!Number.isInteger(dimension) || (dimension as number) < 1) {
        return `dimensions[${axis}] must be a positive integer`;
      }
    }
    const total = this.dimensions[0] * this.dimensions[1] * this.dimensions[2];
    if (total > MAX_VOXELS) {
      return "grid volume exceeds 2^30 voxels";
    }
    if (!Number.isFinite(this.voxelSize) || this.voxelSize <= 0) {
      return "voxelSize must be a positive finite number";
    }
    if (
      !Array.isArray(this.origin) ||
      this.origin.length !== 3 ||
      !this.origin.every((value) => typeof value === "number" && Number.isFinite(value))
    ) {
      return "origin must be a finite Vec3";
    }
    if (this._channels.size !== this._specs.length) {
      return "channel table does not match channel specifications";
    }
    for (const spec of this._specs) {
      const array = this._channels.get(spec.name);
      if (array === undefined) {
        return `missing channel ${spec.name}`;
      }
      if (array.length !== total) {
        return `channel ${spec.name} has the wrong length`;
      }
      for (let index = 0; index < array.length; index++) {
        const value = array[index] as number;
        if (!Number.isFinite(value)) {
          return `channel ${spec.name} has a non-finite value at ${index}`;
        }
        if (spec.type === "uint8" && (value < 0 || value > 255)) {
          return `channel ${spec.name} is outside the uint8 range`;
        }
        if (spec.type === "uint16" && (value < 0 || value > 65535)) {
          return `channel ${spec.name} is outside the uint16 range`;
        }
      }
    }
    return true;
  }

  serialize(): string {
    const channels: Record<string, { type: VoxelChannelType; data: number[] }> = {};
    for (const name of this._channelOrder) {
      const spec = this._specs.find((entry) => entry.name === name) as VoxelChannelSpec;
      const array = this._channels.get(name) as VoxelChannelArray;
      channels[name] = { type: spec.type, data: Array.from(array) };
    }
    return serializeRecord("DenseVoxelGrid", {
      dimensions: [this.dimensions[0], this.dimensions[1], this.dimensions[2]],
      voxelSize: this.voxelSize,
      origin: [this.origin[0], this.origin[1], this.origin[2]],
      channels,
    });
  }

  static deserialize(json: unknown): DenseVoxelGrid {
    const record = parseSerialized(json, "DenseVoxelGrid");
    const dimensionsRaw = readArray(record, "dimensions");
    if (dimensionsRaw.length !== 3) {
      throw new TypeError("dimensions must have length 3");
    }
    const dimensions: [number, number, number] = [0, 0, 0];
    for (let axis = 0; axis < 3; axis++) {
      const value = readNumberValue(
        dimensionsRaw[axis],
        `dimensions[${axis}]`,
      );
      if (!Number.isInteger(value) || value < 1) {
        throw new TypeError(`dimensions[${axis}] must be a positive integer`);
      }
      dimensions[axis] = value;
    }
    const total = dimensions[0] * dimensions[1] * dimensions[2];
    if (!Number.isSafeInteger(total) || total > MAX_VOXELS) {
      throw new TypeError("grid volume exceeds 2^30 voxels");
    }
    const voxelSize = readNumber(record, "voxelSize");
    if (voxelSize <= 0) {
      throw new TypeError("voxelSize must be positive");
    }
    const originRaw = readArray(record, "origin");
    if (originRaw.length !== 3) {
      throw new TypeError("origin must have length 3");
    }
    const origin: [number, number, number] = [
      readNumberValue(originRaw[0], "origin[0]"),
      readNumberValue(originRaw[1], "origin[1]"),
      readNumberValue(originRaw[2], "origin[2]"),
    ];
    const channelsRaw = readObject(record.channels, "channels");
    const channelNames = Object.keys(channelsRaw);
    const types: Record<string, VoxelChannelType> = {};
    for (const name of channelNames) {
      const descriptor = readObject(channelsRaw[name], `channels.${name}`);
      const type = descriptor.type;
      if (
        type !== "uint8" &&
        type !== "uint16" &&
        type !== "float32" &&
        type !== "float64"
      ) {
        throw new TypeError(`channels.${name}.type is invalid`);
      }
      types[name] = type;
      const dataRaw = readArray(descriptor, "data");
      if (dataRaw.length !== total) {
        throw new TypeError(`channels.${name}.data must have length ${total}`);
      }
      for (let index = 0; index < dataRaw.length; index++) {
        const value = dataRaw[index];
        try {
          checkVoxelChannelValue(value, type, `channels.${name}.data[${index}]`);
        } catch {
          throw new TypeError(
            `channels.${name}.data[${index}] is invalid for ${type}`,
          );
        }
      }
    }
    const grid = new DenseVoxelGrid({
      dimensions,
      voxelSize,
      origin,
      channels: types,
    });
    for (const name of channelNames) {
      const descriptor = channelsRaw[name] as Record<string, unknown>;
      const dataRaw = descriptor.data as unknown[];
      const array = grid._channels.get(name) as VoxelChannelArray;
      for (let index = 0; index < dataRaw.length; index++) {
        array[index] = dataRaw[index] as number;
      }
    }
    const issue = grid.validate();
    if (issue !== true) {
      throw new TypeError(issue);
    }
    return grid;
  }
}
