import {
  ContainerBase,
  parseSerialized,
  readArray,
  readNumber,
  readNumberValue,
  readObject,
  serializeRecord,
} from "../core/index.ts";
import { HashMap } from "../hash-tables/separate-chaining.ts";
import type { Vec3 } from "../vision/so3.ts";
import {
  assertFiniteNumber,
  assertIntegerValue,
  assertNonNegativeInteger,
  assertPositiveInteger,
  assertPositiveNumber,
  assertVoxelOptions,
  channelArrayMatchesType,
  checkVoxelChannelValue,
  createVoxelChannelArray,
  isPowerOfTwo,
  readVec3,
  resolveVoxelChannels,
  type VoxelChannelArray,
  type VoxelChannelSpec,
  type VoxelChannelType,
} from "./voxel-channel.ts";

export interface VoxelBlock {
  readonly key: number;
  readonly coordinates: readonly [number, number, number];
  readonly lastTouched: number;
  channel(name: string): VoxelChannelArray;
}

const MIN_BLOCK_COORD = -(2 ** 20);
const MAX_BLOCK_COORD = 2 ** 20 - 1;

function wrapSigned(value: number, bits: number): number {
  const modulus = 2 ** bits;
  const half = 2 ** (bits - 1);
  let result = value % modulus;
  if (result < -half) {
    result += modulus;
  } else if (result >= half) {
    result -= modulus;
  }
  return result;
}

export function packBlockKey(bx: number, by: number, bz: number): number {
  const x = wrapSigned(bx, 18);
  const y = wrapSigned(by, 18);
  const z = wrapSigned(bz, 17);
  return x * 2 ** 35 + y * 2 ** 17 + z;
}

function assertBlockCoordinate(value: unknown, name: string): number {
  const coordinate = assertIntegerValue(value, name);
  if (coordinate < MIN_BLOCK_COORD || coordinate > MAX_BLOCK_COORD) {
    throw new RangeError(
      `${name} must be in [${MIN_BLOCK_COORD}, ${MAX_BLOCK_COORD}]`,
    );
  }
  return coordinate;
}

function compareBlocks(a: VoxelBlock, b: VoxelBlock): number {
  if (a.key !== b.key) {
    return a.key - b.key;
  }
  for (let axis = 0; axis < 3; axis++) {
    const difference =
      (a.coordinates[axis] as number) - (b.coordinates[axis] as number);
    if (difference !== 0) {
      return difference;
    }
  }
  return 0;
}

class HashBlock implements VoxelBlock {
  readonly key: number;
  readonly coordinates: readonly [number, number, number];
  _lastTouched = 0;
  readonly _channels: Map<string, VoxelChannelArray>;
  private readonly _specs: Map<string, VoxelChannelSpec>;

  constructor(
    bx: number,
    by: number,
    bz: number,
    key: number,
    specs: readonly VoxelChannelSpec[],
    voxelCount: number,
  ) {
    this.key = key;
    this.coordinates = Object.freeze([bx, by, bz] as const);
    this._channels = new Map();
    this._specs = new Map();
    for (const spec of specs) {
      const array = createVoxelChannelArray(spec.type, voxelCount);
      if (spec.fill !== 0) {
        array.fill(spec.fill);
      }
      this._channels.set(spec.name, array);
      this._specs.set(spec.name, spec);
    }
  }

  get lastTouched(): number {
    return this._lastTouched;
  }

  channel(name: string): VoxelChannelArray {
    if (typeof name !== "string") {
      throw new TypeError("channel name must be a string");
    }
    const array = this._channels.get(name);
    if (array === undefined) {
      throw new RangeError(`unknown channel ${name}`);
    }
    return array;
  }
}

export class VoxelBlockHash extends ContainerBase<VoxelBlock> {
  readonly voxelSize: number;
  readonly blockSize: number;
  private readonly _blockMask: number;
  private readonly _blockWorldSize: number;
  private readonly _specs: VoxelChannelSpec[];
  private readonly _specByName: Map<string, VoxelChannelSpec>;
  private readonly _voxelCount: number;
  private readonly _maxBlocks: number;
  private readonly _map: HashMap<number, HashBlock>;
  private _sortedCache: VoxelBlock[] | null = null;

  constructor(options: {
    voxelSize: number;
    blockSize?: number;
    channels: Readonly<Record<string, VoxelChannelType>>;
    fill?: Readonly<Record<string, number>>;
    maxBlocks?: number;
  }) {
    super();
    const input = assertVoxelOptions(options);
    this.voxelSize = assertPositiveNumber(input.voxelSize, "voxelSize");
    const blockSize =
      input.blockSize === undefined
        ? 8
        : assertPositiveInteger(input.blockSize, "blockSize");
    if (!isPowerOfTwo(blockSize)) {
      throw new RangeError("blockSize must be a power of two");
    }
    this.blockSize = blockSize;
    this._blockMask = blockSize - 1;
    this._blockWorldSize = this.voxelSize * blockSize;
    this._specs = resolveVoxelChannels(input.channels, input.fill);
    this._specByName = new Map();
    for (const spec of this._specs) {
      this._specByName.set(spec.name, spec);
    }
    this._voxelCount = blockSize * blockSize * blockSize;
    if (input.maxBlocks === undefined || input.maxBlocks === Number.POSITIVE_INFINITY) {
      this._maxBlocks = Number.POSITIVE_INFINITY;
    } else {
      this._maxBlocks = assertNonNegativeInteger(input.maxBlocks, "maxBlocks");
    }
    this._map = new HashMap<number, HashBlock>();
  }

  private _spec(name: string): VoxelChannelSpec {
    if (typeof name !== "string") {
      throw new TypeError("channel name must be a string");
    }
    const spec = this._specByName.get(name);
    if (spec === undefined) {
      throw new RangeError(`unknown channel ${name}`);
    }
    return spec;
  }

  blockKey(bx: number, by: number, bz: number): number {
    return packBlockKey(
      assertBlockCoordinate(bx, "bx"),
      assertBlockCoordinate(by, "by"),
      assertBlockCoordinate(bz, "bz"),
    );
  }

  blockOf(world: Vec3): [number, number, number] {
    const point = readVec3(world, "world");
    const scale = 1 / this._blockWorldSize;
    return [
      Math.floor(point[0] * scale),
      Math.floor(point[1] * scale),
      Math.floor(point[2] * scale),
    ];
  }

  private _blockCoordinates(
    bx: number,
    by: number,
    bz: number,
  ): [number, number, number] {
    return [
      assertBlockCoordinate(bx, "bx"),
      assertBlockCoordinate(by, "by"),
      assertBlockCoordinate(bz, "bz"),
    ];
  }

  private _matchingBlock(
    bx: number,
    by: number,
    bz: number,
  ): HashBlock | undefined {
    const key = packBlockKey(bx, by, bz);
    const block = this._map.get(key);
    if (block === undefined) {
      return undefined;
    }
    if (
      block.coordinates[0] !== bx ||
      block.coordinates[1] !== by ||
      block.coordinates[2] !== bz
    ) {
      return undefined;
    }
    return block;
  }

  get(bx: number, by: number, bz: number): VoxelBlock | undefined {
    const [x, y, z] = this._blockCoordinates(bx, by, bz);
    return this._matchingBlock(x, y, z);
  }

  allocate(bx: number, by: number, bz: number): VoxelBlock {
    const [x, y, z] = this._blockCoordinates(bx, by, bz);
    const existing = this._matchingBlock(x, y, z);
    if (existing !== undefined) {
      return existing;
    }
    if (this._size >= this._maxBlocks) {
      throw new RangeError("maxBlocks limit reached");
    }
    const key = packBlockKey(x, y, z);
    if (this._map.has(key)) {
      throw new RangeError("block key collision");
    }
    const block = new HashBlock(
      x,
      y,
      z,
      key,
      this._specs,
      this._voxelCount,
    );
    this._map.set(key, block);
    this._size++;
    this._sortedCache = null;
    this.touch();
    return block;
  }

  free(bx: number, by: number, bz: number): boolean {
    const [x, y, z] = this._blockCoordinates(bx, by, bz);
    const block = this._matchingBlock(x, y, z);
    if (block === undefined) {
      return false;
    }
    this._map.delete(block.key);
    this._size--;
    this._sortedCache = null;
    this.touch();
    return true;
  }

  override touch(block?: VoxelBlock, counter?: number): void {
    if (block === undefined && counter === undefined) {
      this._version++;
      return;
    }
    if (block === undefined || counter === undefined) {
      throw new TypeError("touch requires a block and counter");
    }
    const value = assertFiniteNumber(counter, "counter");
    if (block === null || typeof block !== "object") {
      throw new TypeError("block must be a VoxelBlock");
    }
    const stored = this._matchingBlock(
      block.coordinates[0],
      block.coordinates[1],
      block.coordinates[2],
    );
    if (stored === undefined || stored !== block) {
      throw new RangeError("block does not belong to this hash");
    }
    stored._lastTouched = value;
    this._version++;
  }

  evictOlderThan(counter: number): number {
    const threshold = assertFiniteNumber(counter, "counter");
    const victims = this.toArray().filter(
      (block) => block.lastTouched < threshold,
    );
    for (const block of victims) {
      this._map.delete(block.key);
      this._size--;
    }
    if (victims.length > 0) {
      this._sortedCache = null;
      this._version++;
    }
    return victims.length;
  }

  private _globalVoxel(
    name: string,
    vx: number,
    vy: number,
    vz: number,
  ): number | undefined {
    const bx = Math.floor(vx / this.blockSize);
    const by = Math.floor(vy / this.blockSize);
    const bz = Math.floor(vz / this.blockSize);
    if (
      bx < MIN_BLOCK_COORD ||
      bx > MAX_BLOCK_COORD ||
      by < MIN_BLOCK_COORD ||
      by > MAX_BLOCK_COORD ||
      bz < MIN_BLOCK_COORD ||
      bz > MAX_BLOCK_COORD
    ) {
      return undefined;
    }
    const block = this._matchingBlock(bx, by, bz);
    if (block === undefined) {
      return undefined;
    }
    const lx = vx - bx * this.blockSize;
    const ly = vy - by * this.blockSize;
    const lz = vz - bz * this.blockSize;
    const array = block._channels.get(name) as VoxelChannelArray;
    return array[(lz * this.blockSize + ly) * this.blockSize + lx] as number;
  }

  voxel(name: string, world: Vec3): number | undefined {
    this._spec(name);
    const point = readVec3(world, "world");
    const vx = Math.floor(point[0] / this.voxelSize);
    const vy = Math.floor(point[1] / this.voxelSize);
    const vz = Math.floor(point[2] / this.voxelSize);
    return this._globalVoxel(name, vx, vy, vz);
  }

  sample(name: string, world: Vec3): number | undefined {
    this._spec(name);
    const point = readVec3(world, "world");
    const cx = point[0] / this.voxelSize - 0.5;
    const cy = point[1] / this.voxelSize - 0.5;
    const cz = point[2] / this.voxelSize - 0.5;
    const x0 = Math.floor(cx);
    const y0 = Math.floor(cy);
    const z0 = Math.floor(cz);
    const fx = cx - x0;
    const fy = cy - y0;
    const fz = cz - z0;
    const c000 = this._globalVoxel(name, x0, y0, z0);
    const c100 = this._globalVoxel(name, x0 + 1, y0, z0);
    const c010 = this._globalVoxel(name, x0, y0 + 1, z0);
    const c110 = this._globalVoxel(name, x0 + 1, y0 + 1, z0);
    const c001 = this._globalVoxel(name, x0, y0, z0 + 1);
    const c101 = this._globalVoxel(name, x0 + 1, y0, z0 + 1);
    const c011 = this._globalVoxel(name, x0, y0 + 1, z0 + 1);
    const c111 = this._globalVoxel(name, x0 + 1, y0 + 1, z0 + 1);
    if (
      c000 === undefined ||
      c100 === undefined ||
      c010 === undefined ||
      c110 === undefined ||
      c001 === undefined ||
      c101 === undefined ||
      c011 === undefined ||
      c111 === undefined
    ) {
      return undefined;
    }
    const c00 = c000 * (1 - fx) + c100 * fx;
    const c10 = c010 * (1 - fx) + c110 * fx;
    const c01 = c001 * (1 - fx) + c101 * fx;
    const c11 = c011 * (1 - fx) + c111 * fx;
    const c0 = c00 * (1 - fy) + c10 * fy;
    const c1 = c01 * (1 - fy) + c11 * fy;
    return c0 * (1 - fz) + c1 * fz;
  }

  blocksInBox(min: Vec3, max: Vec3): VoxelBlock[] {
    const minPoint = readVec3(min, "min");
    const maxPoint = readVec3(max, "max");
    for (let axis = 0; axis < 3; axis++) {
      if ((minPoint[axis] as number) > (maxPoint[axis] as number)) {
        throw new RangeError("min must not exceed max");
      }
    }
    const scale = 1 / this._blockWorldSize;
    const minX = Math.floor(minPoint[0] * scale);
    const minY = Math.floor(minPoint[1] * scale);
    const minZ = Math.floor(minPoint[2] * scale);
    const maxX = Math.floor(maxPoint[0] * scale);
    const maxY = Math.floor(maxPoint[1] * scale);
    const maxZ = Math.floor(maxPoint[2] * scale);
    const countX = maxX - minX + 1;
    const countY = maxY - minY + 1;
    const countZ = maxZ - minZ + 1;
    const result: VoxelBlock[] = [];
    if (countX <= 0 || countY <= 0 || countZ <= 0) {
      return result;
    }
    const boxCount = countX * countY * countZ;
    if (!Number.isSafeInteger(boxCount) || boxCount > this._size) {
      for (const block of this._map.values()) {
        const bx = block.coordinates[0] as number;
        const by = block.coordinates[1] as number;
        const bz = block.coordinates[2] as number;
        if (
          bx >= minX &&
          bx <= maxX &&
          by >= minY &&
          by <= maxY &&
          bz >= minZ &&
          bz <= maxZ
        ) {
          result.push(block);
        }
      }
    } else {
      for (let bz = minZ; bz <= maxZ; bz++) {
        for (let by = minY; by <= maxY; by++) {
          for (let bx = minX; bx <= maxX; bx++) {
            if (
              bx < MIN_BLOCK_COORD ||
              bx > MAX_BLOCK_COORD ||
              by < MIN_BLOCK_COORD ||
              by > MAX_BLOCK_COORD ||
              bz < MIN_BLOCK_COORD ||
              bz > MAX_BLOCK_COORD
            ) {
              continue;
            }
            const block = this._matchingBlock(bx, by, bz);
            if (block !== undefined) {
              result.push(block);
            }
          }
        }
      }
    }
    result.sort(compareBlocks);
    return result;
  }

  private _sortedBlocks(): VoxelBlock[] {
    if (this._sortedCache === null) {
      this._sortedCache = Array.from(this._map.values()).sort(compareBlocks);
    }
    return this._sortedCache;
  }

  toArray(): VoxelBlock[] {
    return this._sortedBlocks().slice();
  }

  [Symbol.iterator](): IterableIterator<VoxelBlock> {
    return this.snapshotIterator(this.toArray());
  }

  clear(): void {
    if (this._size === 0 && this._map.size === 0) {
      return;
    }
    this._map.clear();
    this._size = 0;
    this._sortedCache = null;
    this.touch();
  }

  validate(): true | string {
    if (!Number.isFinite(this.voxelSize) || this.voxelSize <= 0) {
      return "voxelSize must be a positive finite number";
    }
    if (!isPowerOfTwo(this.blockSize)) {
      return "blockSize must be a power of two";
    }
    const hashIssue = this._map.validate();
    if (hashIssue !== true) {
      return hashIssue;
    }
    if (this._map.size !== this._size) {
      return "size does not match the number of stored blocks";
    }
    if (this._size > this._maxBlocks) {
      return "stored blocks exceed maxBlocks";
    }
    const seen = new Set<string>();
    for (const [key, block] of this._map.entries()) {
      if (block.key !== key) {
        return "block key does not match its map key";
      }
      const [bx, by, bz] = block.coordinates;
      if (
        !Number.isInteger(bx) ||
        !Number.isInteger(by) ||
        !Number.isInteger(bz) ||
        bx < MIN_BLOCK_COORD ||
        bx > MAX_BLOCK_COORD ||
        by < MIN_BLOCK_COORD ||
        by > MAX_BLOCK_COORD ||
        bz < MIN_BLOCK_COORD ||
        bz > MAX_BLOCK_COORD
      ) {
        return "block coordinates are out of range";
      }
      if (packBlockKey(bx, by, bz) !== block.key) {
        return "packed block key is inconsistent with its coordinates";
      }
      const coordKey = `${bx},${by},${bz}`;
      if (seen.has(coordKey)) {
        return "duplicate block coordinates";
      }
      seen.add(coordKey);
      if (
        typeof block.lastTouched !== "number" ||
        !Number.isFinite(block.lastTouched)
      ) {
        return "block lastTouched must be a finite number";
      }
      if (block._channels.size !== this._specs.length) {
        return "block channel count does not match channel specifications";
      }
      for (const spec of this._specs) {
        const array = block._channels.get(spec.name);
        if (array === undefined) {
          return `block is missing channel ${spec.name}`;
        }
        if (!channelArrayMatchesType(array, spec.type)) {
          return `channel ${spec.name} has the wrong array type`;
        }
        if (array.length !== this._voxelCount) {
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
    }
    return true;
  }

  serialize(): string {
    const channels: Record<string, VoxelChannelType> = {};
    const fill: Record<string, number> = {};
    for (const spec of this._specs) {
      channels[spec.name] = spec.type;
      fill[spec.name] = spec.fill;
    }
    const blocks = this._sortedBlocks().map((block) => {
      const blockChannels: Record<string, number[]> = {};
      for (const spec of this._specs) {
        blockChannels[spec.name] = Array.from(block.channel(spec.name));
      }
      return {
        key: block.key,
        coordinates: [
          block.coordinates[0],
          block.coordinates[1],
          block.coordinates[2],
        ],
        lastTouched: block.lastTouched,
        channels: blockChannels,
      };
    });
    return serializeRecord("VoxelBlockHash", {
      voxelSize: this.voxelSize,
      blockSize: this.blockSize,
      channels,
      fill,
      maxBlocks: Number.isFinite(this._maxBlocks) ? this._maxBlocks : null,
      blocks,
    });
  }

  static deserialize(json: unknown): VoxelBlockHash {
    const record = parseSerialized(json, "VoxelBlockHash");
    const voxelSize = readNumber(record, "voxelSize");
    if (voxelSize <= 0) {
      throw new TypeError("voxelSize must be positive");
    }
    const blockSize = readNumber(record, "blockSize");
    if (!Number.isInteger(blockSize) || blockSize < 1 || !isPowerOfTwo(blockSize)) {
      throw new TypeError("blockSize must be a positive power of two");
    }
    const channelsRaw = readObject(record.channels, "channels");
    const channelTypes: Record<string, VoxelChannelType> = {};
    for (const name of Object.keys(channelsRaw)) {
      const type = channelsRaw[name];
      if (
        type !== "uint8" &&
        type !== "uint16" &&
        type !== "float32" &&
        type !== "float64"
      ) {
        throw new TypeError(`channels.${name} is invalid`);
      }
      channelTypes[name] = type;
    }
    const fillRaw = record.fill === undefined ? {} : readObject(record.fill, "fill");
    const fill: Record<string, number> = {};
    for (const name of Object.keys(fillRaw)) {
      if (!Object.prototype.hasOwnProperty.call(channelTypes, name)) {
        throw new TypeError(`fill.${name} does not name a channel`);
      }
      fill[name] = readNumberValue(fillRaw[name], `fill.${name}`);
    }
    let maxBlocks: number = Number.POSITIVE_INFINITY;
    if (record.maxBlocks !== undefined && record.maxBlocks !== null) {
      const value = readNumberValue(record.maxBlocks, "maxBlocks");
      if (!Number.isInteger(value) || value < 0) {
        throw new TypeError("maxBlocks must be a non-negative integer");
      }
      maxBlocks = value;
    }
    const hash = new VoxelBlockHash({
      voxelSize,
      blockSize,
      channels: channelTypes,
      fill,
      maxBlocks,
    });
    const blocksRaw = readArray(record, "blocks");
    const voxelCount = blockSize ** 3;
    let previousKey = Number.NEGATIVE_INFINITY;
    const seen = new Set<string>();
    for (let index = 0; index < blocksRaw.length; index++) {
      const entry = readObject(blocksRaw[index], `blocks[${index}]`);
      const coordsRaw = readArray(entry, "coordinates");
      if (coordsRaw.length !== 3) {
        throw new TypeError(`blocks[${index}].coordinates must have length 3`);
      }
      const bx = assertBlockCoordinate(coordsRaw[0], `blocks[${index}].coordinates[0]`);
      const by = assertBlockCoordinate(coordsRaw[1], `blocks[${index}].coordinates[1]`);
      const bz = assertBlockCoordinate(coordsRaw[2], `blocks[${index}].coordinates[2]`);
      const key = readNumber(entry, "key");
      if (!Number.isInteger(key) || key !== packBlockKey(bx, by, bz)) {
        throw new TypeError(`blocks[${index}].key is inconsistent`);
      }
      if (key <= previousKey) {
        throw new TypeError("blocks must be sorted by ascending key");
      }
      previousKey = key;
      const coordKey = `${bx},${by},${bz}`;
      if (seen.has(coordKey)) {
        throw new TypeError("duplicate block coordinates");
      }
      seen.add(coordKey);
      if (hash._matchingBlock(bx, by, bz) !== undefined) {
        throw new TypeError("duplicate block coordinates");
      }
      if (hash._size >= maxBlocks) {
        throw new TypeError("blocks exceed maxBlocks");
      }
      const lastTouched = readNumber(entry, "lastTouched");
      const channelsEntry = readObject(entry.channels, `blocks[${index}].channels`);
      const channelKeys = Object.keys(channelsEntry);
      if (channelKeys.length !== hash._specs.length) {
        throw new TypeError(`blocks[${index}].channels has the wrong channel count`);
      }
      const block = new HashBlock(bx, by, bz, key, hash._specs, voxelCount);
      block._lastTouched = lastTouched;
      for (const spec of hash._specs) {
        if (!Object.prototype.hasOwnProperty.call(channelsEntry, spec.name)) {
          throw new TypeError(`blocks[${index}] is missing channel ${spec.name}`);
        }
        const values = readArray(channelsEntry, spec.name);
        if (values.length !== voxelCount) {
          throw new TypeError(
            `blocks[${index}].channels.${spec.name} must have length ${voxelCount}`,
          );
        }
        const array = block._channels.get(spec.name) as VoxelChannelArray;
        for (let voxel = 0; voxel < values.length; voxel++) {
          const rawValue = values[voxel];
          if (typeof rawValue !== "number" || !Number.isFinite(rawValue)) {
            throw new TypeError(
              `blocks[${index}].channels.${spec.name}[${voxel}] must be a finite number`,
            );
          }
          if ((spec.type === "uint8" || spec.type === "uint16")) {
            if (!Number.isInteger(rawValue)) {
              throw new TypeError(
                `blocks[${index}].channels.${spec.name}[${voxel}] must be an integer`,
              );
            }
            const max = spec.type === "uint8" ? 255 : 65535;
            if (rawValue < 0 || rawValue > max) {
              throw new TypeError(
                `blocks[${index}].channels.${spec.name}[${voxel}] is out of range`,
              );
            }
          }
          array[voxel] = rawValue;
        }
      }
      hash._map.set(key, block);
      hash._size++;
    }
    hash._sortedCache = null;
    const issue = hash.validate();
    if (issue !== true) {
      throw new TypeError(issue);
    }
    return hash;
  }
}
