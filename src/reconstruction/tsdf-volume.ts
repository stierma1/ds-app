import {
  ContainerBase,
  parseSerialized,
  readArray,
  readNumber,
  readNumberValue,
  readObject,
  serializeRecord,
} from "../core/index.ts";
import { Raster } from "../vision/raster.ts";
import { SE3 } from "../vision/se3.ts";
import type { Vec3 } from "../vision/so3.ts";
import { PinholeCamera } from "./pinhole-camera.ts";
import { PointCloud } from "./point-cloud.ts";
import { TriangleMesh, buildIsoSurface } from "./mesh.ts";
import {
  assertBoolean,
  assertFiniteNumber,
  assertNonNegativeInteger,
  assertNonNegativeNumber,
  assertPositiveInteger,
  assertPositiveNumber,
  assertVoxelOptions,
  checkVoxelChannelValue,
  createVoxelChannelArray,
  isPowerOfTwo,
  readVec3,
} from "./voxel-channel.ts";
import { VoxelBlockHash, type VoxelBlock } from "./voxel-block-hash.ts";
import { traverseVoxels } from "./voxel-traversal.ts";

export interface TSDFOptions {
  voxelSize: number;
  truncation?: number;
  blockSize?: number;
  maxWeight?: number;
  colors?: boolean;
  maxBlocks?: number;
  weighting?: "constant" | "depth-squared";
}

export interface IntegrationReport {
  readonly allocatedBlocks: number;
  readonly visibleBlocks: number;
  readonly updatedVoxels: number;
  readonly evictedBlocks: number;
}

interface VoxelValue {
  d: number;
  w: number;
  r: number;
  g: number;
  b: number;
  block: VoxelBlock;
  index: number;
}

const MIN_BLOCK_COORD = -(2 ** 20);
const MAX_BLOCK_COORD = 2 ** 20 - 1;

function toByte(value: number): number {
  if (!Number.isFinite(value)) {
    return 0;
  }
  const rounded = Math.round(value);
  if (rounded <= 0) {
    return 0;
  }
  if (rounded >= 255) {
    return 255;
  }
  return rounded;
}

function normalizeVector(x: number, y: number, z: number): Vec3 {
  const length = Math.hypot(x, y, z);
  if (!(length > 0)) {
    return [0, 0, 0];
  }
  return [x / length, y / length, z / length];
}

function rayBoxIntersection(
  origin: Vec3,
  direction: Vec3,
  min: Vec3,
  max: Vec3,
): [number, number] | undefined {
  let tNear = Number.NEGATIVE_INFINITY;
  let tFar = Number.POSITIVE_INFINITY;
  for (let axis = 0; axis < 3; axis++) {
    const o = origin[axis] as number;
    const d = direction[axis] as number;
    const lo = min[axis] as number;
    const hi = max[axis] as number;
    if (Math.abs(d) < 1e-15) {
      if (o < lo || o > hi) {
        return undefined;
      }
      continue;
    }
    const t1 = (lo - o) / d;
    const t2 = (hi - o) / d;
    const near = Math.min(t1, t2);
    const far = Math.max(t1, t2);
    if (near > tNear) tNear = near;
    if (far < tFar) tFar = far;
    if (tNear > tFar) {
      return undefined;
    }
  }
  return [tNear, tFar];
}

export class TSDFVolume extends ContainerBase<VoxelBlock> {
  readonly blocks: VoxelBlockHash;
  readonly truncation: number;
  private _frames = 0;
  private readonly _voxelSize: number;
  private readonly _blockSize: number;
  private readonly _maxWeight: number;
  private readonly _colors: boolean;
  private readonly _maxBlocks: number;
  private readonly _weighting: "constant" | "depth-squared";
  private readonly _channelNames: readonly string[];

  constructor(options: TSDFOptions) {
    super();
    const input = assertVoxelOptions(options);
    this._voxelSize = assertPositiveNumber(input.voxelSize, "voxelSize");
    const truncation =
      input.truncation === undefined
        ? 4 * this._voxelSize
        : assertPositiveNumber(input.truncation, "truncation");
    this.truncation = truncation;
    const blockSize =
      input.blockSize === undefined
        ? 8
        : assertPositiveInteger(input.blockSize, "blockSize");
    if (!isPowerOfTwo(blockSize)) {
      throw new RangeError("blockSize must be a power of two");
    }
    this._blockSize = blockSize;
    this._maxWeight =
      input.maxWeight === undefined
        ? 64
        : assertPositiveNumber(input.maxWeight, "maxWeight");
    this._colors =
      input.colors === undefined ? false : assertBoolean(input.colors, "colors");
    if (input.maxBlocks === undefined || input.maxBlocks === Number.POSITIVE_INFINITY) {
      this._maxBlocks = Number.POSITIVE_INFINITY;
    } else {
      this._maxBlocks = assertNonNegativeInteger(input.maxBlocks, "maxBlocks");
    }
    const weighting =
      input.weighting === undefined ? "constant" : input.weighting;
    if (weighting !== "constant" && weighting !== "depth-squared") {
      throw new TypeError("weighting must be 'constant' or 'depth-squared'");
    }
    this._weighting = weighting;
    const channels: Record<string, "float32" | "uint8"> = {
      tsdf: "float32",
      weight: "float32",
    };
    const fill: Record<string, number> = { tsdf: 1, weight: 0 };
    const names = ["tsdf", "weight"];
    if (this._colors) {
      channels.r = "uint8";
      channels.g = "uint8";
      channels.b = "uint8";
      fill.r = 0;
      fill.g = 0;
      fill.b = 0;
      names.push("r", "g", "b");
    }
    this._channelNames = names;
    this.blocks = new VoxelBlockHash({
      voxelSize: this._voxelSize,
      blockSize,
      channels,
      fill,
      maxBlocks: this._maxBlocks,
    });
  }

  get frames(): number {
    return this._frames;
  }

  override get size(): number {
    return this.blocks.size;
  }

  override isEmpty(): boolean {
    return this.blocks.size === 0;
  }

  override toArray(): VoxelBlock[] {
    return this.blocks.toArray();
  }

  override [Symbol.iterator](): IterableIterator<VoxelBlock> {
    return this.snapshotIterator(this.toArray());
  }

  override clear(): void {
    this.blocks.clear();
    this._frames = 0;
    this._size = 0;
    this.touch();
  }

  private _voxelAt(
    vx: number,
    vy: number,
    vz: number,
  ): VoxelValue | undefined {
    const blockSize = this._blockSize;
    const bx = Math.floor(vx / blockSize);
    const by = Math.floor(vy / blockSize);
    const bz = Math.floor(vz / blockSize);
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
    const block = this.blocks.get(bx, by, bz);
    if (block === undefined) {
      return undefined;
    }
    const lx = vx - bx * blockSize;
    const ly = vy - by * blockSize;
    const lz = vz - bz * blockSize;
    const index = (lz * blockSize + ly) * blockSize + lx;
    const d = block.channel("tsdf")[index] as number;
    const w = block.channel("weight")[index] as number;
    const r = this._colors ? (block.channel("r")[index] as number) : 0;
    const g = this._colors ? (block.channel("g")[index] as number) : 0;
    const b = this._colors ? (block.channel("b")[index] as number) : 0;
    return { d, w, r, g, b, block, index };
  }

  private _sampleD(world: Vec3): number | undefined {
    const cx = world[0] / this._voxelSize - 0.5;
    const cy = world[1] / this._voxelSize - 0.5;
    const cz = world[2] / this._voxelSize - 0.5;
    const x0 = Math.floor(cx);
    const y0 = Math.floor(cy);
    const z0 = Math.floor(cz);
    const fx = cx - x0;
    const fy = cy - y0;
    const fz = cz - z0;
    const weight = (v: VoxelValue | undefined): number | undefined =>
      v !== undefined && v.w > 0 ? v.d : undefined;
    const c000 = weight(this._voxelAt(x0, y0, z0));
    const c100 = weight(this._voxelAt(x0 + 1, y0, z0));
    const c010 = weight(this._voxelAt(x0, y0 + 1, z0));
    const c110 = weight(this._voxelAt(x0 + 1, y0 + 1, z0));
    const c001 = weight(this._voxelAt(x0, y0, z0 + 1));
    const c101 = weight(this._voxelAt(x0 + 1, y0, z0 + 1));
    const c011 = weight(this._voxelAt(x0, y0 + 1, z0 + 1));
    const c111 = weight(this._voxelAt(x0 + 1, y0 + 1, z0 + 1));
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

  private _sampleColor(
    world: Vec3,
  ): [number, number, number] | undefined {
    if (!this._colors) {
      return undefined;
    }
    const cx = world[0] / this._voxelSize - 0.5;
    const cy = world[1] / this._voxelSize - 0.5;
    const cz = world[2] / this._voxelSize - 0.5;
    const x0 = Math.floor(cx);
    const y0 = Math.floor(cy);
    const z0 = Math.floor(cz);
    const fx = cx - x0;
    const fy = cy - y0;
    const fz = cz - z0;
    const corners: VoxelValue[] = [];
    for (let dz = 0; dz <= 1; dz++) {
      for (let dy = 0; dy <= 1; dy++) {
        for (let dx = 0; dx <= 1; dx++) {
          const corner = this._voxelAt(x0 + dx, y0 + dy, z0 + dz);
          if (corner === undefined || !(corner.w > 0)) {
            return undefined;
          }
          corners.push(corner);
        }
      }
    }
    const sampleChannel = (channel: "r" | "g" | "b"): number => {
      const c000 = corners[0]![channel];
      const c100 = corners[1]![channel];
      const c010 = corners[2]![channel];
      const c110 = corners[3]![channel];
      const c001 = corners[4]![channel];
      const c101 = corners[5]![channel];
      const c011 = corners[6]![channel];
      const c111 = corners[7]![channel];
      const c00 = c000 * (1 - fx) + c100 * fx;
      const c10 = c010 * (1 - fx) + c110 * fx;
      const c01 = c001 * (1 - fx) + c101 * fx;
      const c11 = c011 * (1 - fx) + c111 * fx;
      const c0 = c00 * (1 - fy) + c10 * fy;
      const c1 = c01 * (1 - fy) + c11 * fy;
      return c0 * (1 - fz) + c1 * fz;
    };
    return [
      toByte(sampleChannel("r")),
      toByte(sampleChannel("g")),
      toByte(sampleChannel("b")),
    ];
  }

  sdf(world: Vec3): number | undefined {
    const point = readVec3(world, "world");
    const d = this._sampleD(point);
    return d === undefined ? undefined : d * this.truncation;
  }

  gradient(world: Vec3): Vec3 | undefined {
    const point = readVec3(world, "world");
    const h = this._voxelSize;
    const xp = this.sdf([point[0] + h, point[1], point[2]]);
    const xm = this.sdf([point[0] - h, point[1], point[2]]);
    const yp = this.sdf([point[0], point[1] + h, point[2]]);
    const ym = this.sdf([point[0], point[1] - h, point[2]]);
    const zp = this.sdf([point[0], point[1], point[2] + h]);
    const zm = this.sdf([point[0], point[1], point[2] - h]);
    if (
      xp === undefined ||
      xm === undefined ||
      yp === undefined ||
      ym === undefined ||
      zp === undefined ||
      zm === undefined
    ) {
      return undefined;
    }
    const scale = 1 / (2 * h);
    return [
      (xp - xm) * scale,
      (yp - ym) * scale,
      (zp - zm) * scale,
    ];
  }

  private _blockVisible(
    bx: number,
    by: number,
    bz: number,
    camera: PinholeCamera,
    inversePose: SE3,
    width: number,
    height: number,
  ): boolean {
    const blockWorld = this._blockSize * this._voxelSize;
    const minX = bx * blockWorld;
    const minY = by * blockWorld;
    const minZ = bz * blockWorld;
    const maxX = (bx + 1) * blockWorld;
    const maxY = (by + 1) * blockWorld;
    const maxZ = (bz + 1) * blockWorld;
    for (let corner = 0; corner < 8; corner++) {
      const x = corner & 1 ? maxX : minX;
      const y = corner & 2 ? maxY : minY;
      const z = corner & 4 ? maxZ : minZ;
      const local = inversePose.apply([x, y, z]);
      if (local[2] <= 0) {
        continue;
      }
      const projected = camera.project(local);
      if (projected === undefined) {
        continue;
      }
      if (
        projected[0] >= 0 &&
        projected[0] < width &&
        projected[1] >= 0 &&
        projected[1] < height
      ) {
        return true;
      }
    }
    return false;
  }

  integrate(
    depth: Raster,
    camera: PinholeCamera,
    pose: SE3,
    options: {
      color?: Raster;
      minDepth?: number;
      maxDepth?: number;
      carve?: boolean;
    } = {},
  ): IntegrationReport {
    if (!(depth instanceof Raster)) {
      throw new TypeError("depth must be a Raster");
    }
    if (!(camera instanceof PinholeCamera)) {
      throw new TypeError("camera must be a PinholeCamera");
    }
    if (!(pose instanceof SE3)) {
      throw new TypeError("pose must be an SE3");
    }
    const input = assertVoxelOptions(options);
    const minDepth =
      input.minDepth === undefined
        ? 0
        : assertNonNegativeNumber(input.minDepth, "minDepth");
    let maxDepth: number;
    if (input.maxDepth === undefined || input.maxDepth === Number.POSITIVE_INFINITY) {
      maxDepth = Number.POSITIVE_INFINITY;
    } else {
      maxDepth = assertFiniteNumber(input.maxDepth, "maxDepth");
      if (maxDepth < 0) {
        throw new RangeError("maxDepth must be non-negative");
      }
    }
    if (maxDepth < minDepth) {
      throw new RangeError("maxDepth must be at least minDepth");
    }
    const carve = input.carve === undefined ? false : assertBoolean(input.carve, "carve");
    let color: Raster | undefined;
    let colorChannels = 0;
    if (input.color !== undefined) {
      if (!(input.color instanceof Raster)) {
        throw new TypeError("color must be a Raster");
      }
      if (!this._colors) {
        throw new TypeError("volume was created without colour channels");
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
    const width = depth.width;
    const height = depth.height;
    const inversePose = pose.inverse();
    const originWorld = pose.apply([0, 0, 0]);
    const blockWorld = this._blockSize * this._voxelSize;
    const truncation = this.truncation;

    const neededByKey = new Map<number, [number, number, number]>();
    const neededByCoord = new Set<string>();
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const z = depth.get(x, y, 0);
        if (!Number.isFinite(z) || z <= 0 || z < minDepth || z > maxDepth) {
          continue;
        }
        const localRay = camera.ray(x, y);
        const worldRay = pose.rotation.apply(localRay);
        const dz = localRay[2];
        if (!(dz > 0)) {
          continue;
        }
        const tStart = carve
          ? Math.max(0, minDepth / dz)
          : Math.max(0, (z - truncation) / dz);
        const tEnd = (z + truncation) / dz;
        for (const step of traverseVoxels(originWorld, worldRay, {
          voxelSize: blockWorld,
          minDistance: tStart,
          maxDistance: tEnd,
        })) {
          const [bx, by, bz] = step.voxel;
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
          const coord = `${bx},${by},${bz}`;
          if (neededByCoord.has(coord)) {
            continue;
          }
          neededByCoord.add(coord);
          const key = this.blocks.blockKey(bx, by, bz);
          if (!neededByKey.has(key)) {
            neededByKey.set(key, [bx, by, bz]);
          }
        }
      }
    }

    const visibleExisting = new Set<number>();
    let newCount = 0;
    for (const block of this.blocks) {
      const [bx, by, bz] = block.coordinates;
      if (
        this._blockVisible(bx, by, bz, camera, inversePose, width, height)
      ) {
        visibleExisting.add(block.key);
      }
    }
    for (const [key, coords] of neededByKey) {
      const existing = this.blocks.get(coords[0], coords[1], coords[2]);
      if (existing === undefined) {
        newCount++;
      } else if (existing.key !== key) {
        newCount++;
      }
    }

    let victims: VoxelBlock[] = [];
    if (this._maxBlocks !== Number.POSITIVE_INFINITY) {
      const required = this.blocks.size + newCount;
      if (required > this._maxBlocks) {
        const toEvict = required - this._maxBlocks;
        const candidates = this.blocks.toArray().filter((block) => {
          if (visibleExisting.has(block.key)) {
            return false;
          }
          const coord = `${block.coordinates[0]},${block.coordinates[1]},${block.coordinates[2]}`;
          if (neededByCoord.has(coord)) {
            return false;
          }
          return true;
        });
        candidates.sort((a, b) => {
          if (a.lastTouched !== b.lastTouched) {
            return a.lastTouched - b.lastTouched;
          }
          return a.key - b.key;
        });
        if (candidates.length < toEvict) {
          throw new RangeError(
            "maxBlocks is too small for the visible blocks in this frame",
          );
        }
        victims = candidates.slice(0, toEvict);
      }
    }

    const frameCounter = this._frames + 1;
    let evictedBlocks = 0;
    for (const victim of victims) {
      const [bx, by, bz] = victim.coordinates;
      if (this.blocks.free(bx, by, bz)) {
        evictedBlocks++;
      }
    }
    let allocatedBlocks = 0;
    const neededKeys = Array.from(neededByKey.keys()).sort((a, b) => a - b);
    for (const key of neededKeys) {
      const coords = neededByKey.get(key) as [number, number, number];
      const existing = this.blocks.get(coords[0], coords[1], coords[2]);
      if (existing === undefined) {
        const block = this.blocks.allocate(coords[0], coords[1], coords[2]);
        this.blocks.touch(block, frameCounter);
        allocatedBlocks++;
      }
    }

    const visibleBlocks: VoxelBlock[] = [];
    for (const block of this.blocks.toArray()) {
      const [bx, by, bz] = block.coordinates;
      if (this._blockVisible(bx, by, bz, camera, inversePose, width, height)) {
        visibleBlocks.push(block);
        this.blocks.touch(block, frameCounter);
      } else {
        const coord = `${bx},${by},${bz}`;
        if (neededByCoord.has(coord)) {
          this.blocks.touch(block, frameCounter);
        }
      }
    }

    let updatedVoxels = 0;
    const blockSize = this._blockSize;
    const voxelSize = this._voxelSize;
    const maxWeight = this._maxWeight;
    const weighting = this._weighting;
    for (const block of visibleBlocks) {
      const bx = block.coordinates[0] as number;
      const by = block.coordinates[1] as number;
      const bz = block.coordinates[2] as number;
      const tsdfArray = block.channel("tsdf") as Float32Array;
      const weightArray = block.channel("weight") as Float32Array;
      const rArray = this._colors ? (block.channel("r") as Uint8Array) : undefined;
      const gArray = this._colors ? (block.channel("g") as Uint8Array) : undefined;
      const bArray = this._colors ? (block.channel("b") as Uint8Array) : undefined;
      for (let lz = 0; lz < blockSize; lz++) {
        const vz = bz * blockSize + lz;
        const worldZ = (vz + 0.5) * voxelSize;
        for (let ly = 0; ly < blockSize; ly++) {
          const vy = by * blockSize + ly;
          const worldY = (vy + 0.5) * voxelSize;
          for (let lx = 0; lx < blockSize; lx++) {
            const vx = bx * blockSize + lx;
            const worldX = (vx + 0.5) * voxelSize;
            const local = inversePose.apply([worldX, worldY, worldZ]);
            if (local[2] <= 0) {
              continue;
            }
            const projected = camera.project(local);
            if (projected === undefined) {
              continue;
            }
            const u = projected[0];
            const v = projected[1];
            if (u < 0 || u >= width || v < 0 || v >= height) {
              continue;
            }
            const px = Math.min(width - 1, Math.max(0, Math.round(u)));
            const py = Math.min(height - 1, Math.max(0, Math.round(v)));
            const measured = depth.get(px, py, 0);
            if (
              !Number.isFinite(measured) ||
              measured <= 0 ||
              measured < minDepth ||
              measured > maxDepth
            ) {
              continue;
            }
            const eta = measured - local[2];
            if (eta < -truncation) {
              continue;
            }
            const sampleWeight =
              weighting === "constant" ? 1 : 1 / (measured * measured);
            const index = (lz * blockSize + ly) * blockSize + lx;
            const oldWeight = weightArray[index] as number;
            const oldD = tsdfArray[index] as number;
            const targetD = Math.min(1, eta / truncation);
            const totalWeight = oldWeight + sampleWeight;
            let newD = (oldWeight * oldD + sampleWeight * targetD) / totalWeight;
            if (newD > 1) newD = 1;
            if (newD < -1) newD = -1;
            tsdfArray[index] = newD;
            const newWeight = Math.min(totalWeight, maxWeight);
            weightArray[index] = newWeight;
            if (
              color !== undefined &&
              rArray !== undefined &&
              gArray !== undefined &&
              bArray !== undefined
            ) {
              let r: number;
              let g: number;
              let b: number;
              if (colorChannels === 1) {
                r = g = b = toByte(color.get(px, py, 0));
              } else {
                r = toByte(color.get(px, py, 0));
                g = toByte(color.get(px, py, 1));
                b = toByte(color.get(px, py, 2));
              }
              const average = (oldValue: number, sample: number): number => {
                const value = Math.round(
                  (oldWeight * oldValue + sampleWeight * sample) / totalWeight,
                );
                return Math.min(255, Math.max(0, value));
              };
              rArray[index] = average(rArray[index] as number, r);
              gArray[index] = average(gArray[index] as number, g);
              bArray[index] = average(bArray[index] as number, b);
            }
            updatedVoxels++;
          }
        }
      }
    }

    this._frames = frameCounter;
    this._size = this.blocks.size;
    this.touch();
    return {
      allocatedBlocks,
      visibleBlocks: visibleBlocks.length,
      updatedVoxels,
      evictedBlocks,
    };
  }

  raycast(
    camera: PinholeCamera,
    pose: SE3,
    size: { width: number; height: number },
    options: {
      minDepth?: number;
      maxDepth?: number;
      step?: number;
    } = {},
  ): { depth: Raster; normals: Raster; color?: Raster; hits: number } {
    if (!(camera instanceof PinholeCamera)) {
      throw new TypeError("camera must be a PinholeCamera");
    }
    if (!(pose instanceof SE3)) {
      throw new TypeError("pose must be an SE3");
    }
    const sizeInput = assertVoxelOptions(size, "size");
    const width = assertPositiveInteger(sizeInput.width, "width");
    const height = assertPositiveInteger(sizeInput.height, "height");
    const input = assertVoxelOptions(options);
    const minDepth =
      input.minDepth === undefined
        ? 0
        : assertNonNegativeNumber(input.minDepth, "minDepth");
    let maxDepth: number;
    if (input.maxDepth === undefined || input.maxDepth === Number.POSITIVE_INFINITY) {
      maxDepth = Number.POSITIVE_INFINITY;
    } else {
      maxDepth = assertFiniteNumber(input.maxDepth, "maxDepth");
      if (maxDepth < 0) {
        throw new RangeError("maxDepth must be non-negative");
      }
    }
    if (maxDepth < minDepth) {
      throw new RangeError("maxDepth must be at least minDepth");
    }
    const step =
      input.step === undefined
        ? 0.8 * this.truncation
        : assertPositiveNumber(input.step, "step");
    const depthData = new Float32Array(width * height);
    depthData.fill(Number.NaN);
    const normalsData = new Float32Array(width * height * 3);
    const colorData = this._colors ? new Uint8Array(width * height * 3) : undefined;
    let hits = 0;
    if (this.blocks.size > 0) {
      const inversePose = pose.inverse();
      const originWorld = pose.apply([0, 0, 0]);
      const blockWorld = this._blockSize * this._voxelSize;
      let minBx = Number.POSITIVE_INFINITY;
      let minBy = Number.POSITIVE_INFINITY;
      let minBz = Number.POSITIVE_INFINITY;
      let maxBx = Number.NEGATIVE_INFINITY;
      let maxBy = Number.NEGATIVE_INFINITY;
      let maxBz = Number.NEGATIVE_INFINITY;
      for (const block of this.blocks) {
        const [bx, by, bz] = block.coordinates;
        if (bx < minBx) minBx = bx;
        if (by < minBy) minBy = by;
        if (bz < minBz) minBz = bz;
        if (bx > maxBx) maxBx = bx;
        if (by > maxBy) maxBy = by;
        if (bz > maxBz) maxBz = bz;
      }
      const boxMin: Vec3 = [
        minBx * blockWorld,
        minBy * blockWorld,
        minBz * blockWorld,
      ];
      const boxMax: Vec3 = [
        (maxBx + 1) * blockWorld,
        (maxBy + 1) * blockWorld,
        (maxBz + 1) * blockWorld,
      ];
      const fineStep = Math.min(this._voxelSize, step);
      for (let py = 0; py < height; py++) {
        for (let px = 0; px < width; px++) {
          const localRay = camera.ray(px, py);
          const worldRay = pose.rotation.apply(localRay);
          const dz = localRay[2];
          const depthStart = minDepth / dz;
          const depthEnd =
            maxDepth === Number.POSITIVE_INFINITY
              ? Number.POSITIVE_INFINITY
              : maxDepth / dz;
          const boxHit = rayBoxIntersection(
            originWorld,
            worldRay,
            boxMin,
            boxMax,
          );
          if (boxHit === undefined) {
            continue;
          }
          let tStart = Math.max(0, depthStart, boxHit[0]);
          let tEnd = Math.min(depthEnd, boxHit[1]);
          if (tEnd < tStart) {
            continue;
          }
          let seenPositive = false;
          let prevValid = false;
          let prevT = 0;
          let prevD = 0;
          let hitFound = false;
          let insideSurface = false;
          let hitT = 0;
          for (const stepInfo of traverseVoxels(originWorld, worldRay, {
            voxelSize: blockWorld,
            minDistance: tStart,
            maxDistance: tEnd,
          })) {
            const [bx, by, bz] = stepInfo.voxel;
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
            const block = this.blocks.get(bx, by, bz);
            if (block === undefined) {
              prevValid = false;
              continue;
            }
            const tA = stepInfo.tEnter;
            const tB = stepInfo.tExit;
            const samples = Math.max(1, Math.ceil((tB - tA) / fineStep));
            for (let index = 0; index <= samples; index++) {
              const t =
                index === samples
                  ? tB
                  : tA + ((tB - tA) * index) / samples;
              const world: Vec3 = [
                originWorld[0] + t * worldRay[0],
                originWorld[1] + t * worldRay[1],
                originWorld[2] + t * worldRay[2],
              ];
              const sample = this._sampleD(world);
              if (sample === undefined) {
                prevValid = false;
                continue;
              }
              if (!seenPositive) {
                if (sample < 0) {
                  insideSurface = true;
                  break;
                }
                seenPositive = true;
              }
              if (
                prevValid &&
                ((prevD > 0 && sample <= 0) ||
                  (prevD === 0 && sample < 0))
              ) {
                const denominator = prevD - sample;
                const fraction = denominator === 0 ? 0 : prevD / denominator;
                hitT = prevT + (t - prevT) * fraction;
                hitFound = true;
                break;
              }
              prevValid = true;
              prevT = t;
              prevD = sample;
            }
            if (insideSurface || hitFound) {
              break;
            }
          }
          if (!hitFound) {
            continue;
          }
          const hitWorld: Vec3 = [
            originWorld[0] + hitT * worldRay[0],
            originWorld[1] + hitT * worldRay[1],
            originWorld[2] + hitT * worldRay[2],
          ];
          const pixel = py * width + px;
          depthData[pixel] = hitT * dz;
          let normal: Vec3 = [0, 0, 0];
          const grad = this.gradient(hitWorld);
          if (grad !== undefined) {
            const unit = normalizeVector(grad[0], grad[1], grad[2]);
            if (unit[0] !== 0 || unit[1] !== 0 || unit[2] !== 0) {
              normal = inversePose.rotation.apply(unit);
            }
          }
          normalsData[pixel * 3] = normal[0];
          normalsData[pixel * 3 + 1] = normal[1];
          normalsData[pixel * 3 + 2] = normal[2];
          if (colorData !== undefined) {
            const sampled = this._sampleColor(hitWorld);
            if (sampled !== undefined) {
              colorData[pixel * 3] = sampled[0];
              colorData[pixel * 3 + 1] = sampled[1];
              colorData[pixel * 3 + 2] = sampled[2];
            }
          }
          hits++;
        }
      }
    }
    const depthRaster = new Raster({
      width,
      height,
      channels: 1,
      type: "float32",
    });
    (depthRaster.data as Float32Array).set(depthData);
    const normalsRaster = new Raster({
      width,
      height,
      channels: 3,
      type: "float32",
      data: normalsData,
      copy: false,
    });
    const colorRaster =
      colorData === undefined
        ? undefined
        : new Raster({
            width,
            height,
            channels: 3,
            type: "uint8",
            data: colorData,
            copy: false,
          });
    if (colorRaster !== undefined) {
      return { depth: depthRaster, normals: normalsRaster, color: colorRaster, hits };
    }
    return { depth: depthRaster, normals: normalsRaster, hits };
  }

  private _minimumPositiveWeight(): number | undefined {
    let minimum: number | undefined;
    for (const block of this.blocks) {
      const weights = block.channel("weight") as Float32Array;
      for (let index = 0; index < weights.length; index++) {
        const value = weights[index] as number;
        if (value > 0 && (minimum === undefined || value < minimum)) {
          minimum = value;
        }
      }
    }
    return minimum;
  }

  extractPoints(options: { minWeight?: number } = {}): PointCloud {
    const input = assertVoxelOptions(options);
    let minWeight: number;
    if (input.minWeight === undefined) {
      const minimum = this._minimumPositiveWeight();
      if (minimum === undefined) {
        return new PointCloud({ normals: true });
      }
      minWeight = minimum;
    } else {
      minWeight = assertNonNegativeNumber(input.minWeight, "minWeight");
    }
    const cloud = new PointCloud({ normals: true });
    const blockSize = this._blockSize;
    const voxelSize = this._voxelSize;
    const axes: readonly [number, number, number][] = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ];
    for (const block of this.blocks) {
      const bx = block.coordinates[0] as number;
      const by = block.coordinates[1] as number;
      const bz = block.coordinates[2] as number;
      const tsdfArray = block.channel("tsdf") as Float32Array;
      const weightArray = block.channel("weight") as Float32Array;
      for (let lz = 0; lz < blockSize; lz++) {
        for (let ly = 0; ly < blockSize; ly++) {
          for (let lx = 0; lx < blockSize; lx++) {
            const index = (lz * blockSize + ly) * blockSize + lx;
            const w0 = weightArray[index] as number;
            if (w0 < minWeight) {
              continue;
            }
            const d0 = tsdfArray[index] as number;
            const vx = bx * blockSize + lx;
            const vy = by * blockSize + ly;
            const vz = bz * blockSize + lz;
            for (const axis of axes) {
              const second = this._voxelAt(
                vx + axis[0],
                vy + axis[1],
                vz + axis[2],
              );
              if (second === undefined || second.w < minWeight) {
                continue;
              }
              const d1 = second.d;
              if ((d0 < 0) === (d1 < 0)) {
                continue;
              }
              const denominator = d1 - d0;
              const t = denominator === 0 ? 0 : -d0 / denominator;
              const position: Vec3 = [
                (vx + axis[0] * t + 0.5) * voxelSize,
                (vy + axis[1] * t + 0.5) * voxelSize,
                (vz + axis[2] * t + 0.5) * voxelSize,
              ];
              const grad = this.gradient(position);
              const normal =
                grad === undefined
                  ? ([0, 0, 0] as const)
                  : normalizeVector(grad[0], grad[1], grad[2]);
              cloud.push({ position, normal });
            }
          }
        }
      }
    }
    return cloud;
  }

  extractMesh(
    options: { minWeight?: number; weld?: boolean } = {},
  ): TriangleMesh {
    const input = assertVoxelOptions(options);
    let minWeight: number;
    if (input.minWeight === undefined) {
      const minimum = this._minimumPositiveWeight();
      if (minimum === undefined) {
        return new TriangleMesh({
          positions: new Float32Array(0),
          indices: new Uint32Array(0),
          copy: false,
        });
      }
      minWeight = minimum;
    } else {
      minWeight = assertNonNegativeNumber(input.minWeight, "minWeight");
    }
    if (input.weld !== undefined) {
      assertBoolean(input.weld, "weld");
    }
    const blockSize = this._blockSize;
    const voxelSize = this._voxelSize;
    const cubes = function* (volume: TSDFVolume): Generator<[number, number, number]> {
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
      cubes(this),
      (x, y, z) => {
        const value = this._voxelAt(x, y, z);
        if (value === undefined) {
          return undefined;
        }
        return { value: value.d, weight: value.w };
      },
      0,
      minWeight,
      (x, y, z) => [
        (x + 0.5) * voxelSize,
        (y + 0.5) * voxelSize,
        (z + 0.5) * voxelSize,
      ],
    );
  }

  prune(minWeight = Number.MIN_VALUE): number {
    const threshold = assertNonNegativeNumber(minWeight, "minWeight");
    let freed = 0;
    for (const block of this.blocks.toArray()) {
      const weights = block.channel("weight") as Float32Array;
      let pruneBlock = true;
      for (let index = 0; index < weights.length; index++) {
        if ((weights[index] as number) >= threshold) {
          pruneBlock = false;
          break;
        }
      }
      if (pruneBlock) {
        const [bx, by, bz] = block.coordinates;
        if (this.blocks.free(bx, by, bz)) {
          freed++;
        }
      }
    }
    if (freed > 0) {
      this._size = this.blocks.size;
      this.touch();
    }
    return freed;
  }

  override validate(): true | string {
    if (!Number.isFinite(this._voxelSize) || this._voxelSize <= 0) {
      return "voxelSize must be a positive finite number";
    }
    if (!Number.isFinite(this.truncation) || this.truncation <= 0) {
      return "truncation must be a positive finite number";
    }
    if (!Number.isFinite(this._maxWeight) || this._maxWeight <= 0) {
      return "maxWeight must be a positive finite number";
    }
    if (!Number.isInteger(this._frames) || this._frames < 0) {
      return "frames must be a non-negative integer";
    }
    const blockIssue = this.blocks.validate();
    if (blockIssue !== true) {
      return blockIssue;
    }
    for (const block of this.blocks) {
      if (block.coordinates.length !== 3) {
        return "block coordinates are malformed";
      }
      if (block.channel === undefined) {
        return "block is missing its channel accessor";
      }
      let channelCount = 0;
      for (const name of this._channelNames) {
        try {
          const array = block.channel(name);
          channelCount++;
          if (array.length !== this._blockSize ** 3) {
            return `block channel ${name} has the wrong length`;
          }
        } catch {
          return `block is missing channel ${name}`;
        }
      }
      if (channelCount !== this._channelNames.length) {
        return "block has the wrong number of channels";
      }
      const tsdfArray = block.channel("tsdf") as Float32Array;
      const weightArray = block.channel("weight") as Float32Array;
      const weightTolerance = Math.max(1, this._maxWeight) * 1e-6;
      for (let index = 0; index < tsdfArray.length; index++) {
        const d = tsdfArray[index] as number;
        const w = weightArray[index] as number;
        if (!Number.isFinite(d) || Math.abs(d) > 1) {
          return "tsdf value is outside [-1, 1]";
        }
        if (
          !Number.isFinite(w) ||
          w < 0 ||
          w > this._maxWeight + weightTolerance
        ) {
          return "weight is outside [0, maxWeight]";
        }
        if (w === 0 && d !== 1) {
          return "unobserved voxels must have tsdf equal to 1";
        }
        if (this._colors) {
          for (const name of ["r", "g", "b"]) {
            const value = block.channel(name)[index] as number;
            if (!Number.isFinite(value) || value < 0 || value > 255) {
              return `colour channel ${name} is out of range`;
            }
          }
        }
      }
    }
    return true;
  }

  override serialize(): string {
    const channels: Record<string, string> = {};
    const fill: Record<string, number> = {};
    for (const name of this._channelNames) {
      channels[name] = name === "tsdf" || name === "weight" ? "float32" : "uint8";
      fill[name] = name === "tsdf" ? 1 : 0;
    }
    const blocks = this.blocks.toArray().map((block) => {
      const channelData: Record<string, number[]> = {};
      for (const name of this._channelNames) {
        channelData[name] = Array.from(block.channel(name));
      }
      return {
        key: block.key,
        coordinates: [
          block.coordinates[0],
          block.coordinates[1],
          block.coordinates[2],
        ],
        lastTouched: block.lastTouched,
        channels: channelData,
      };
    });
    return serializeRecord("TSDFVolume", {
      voxelSize: this._voxelSize,
      truncation: this.truncation,
      blockSize: this._blockSize,
      maxWeight: this._maxWeight,
      colors: this._colors,
      maxBlocks: Number.isFinite(this._maxBlocks) ? this._maxBlocks : null,
      weighting: this._weighting,
      frames: this._frames,
      channels,
      fill,
      blocks,
    });
  }

  static deserialize(json: unknown): TSDFVolume {
    const record = parseSerialized(json, "TSDFVolume");
    const voxelSize = readNumber(record, "voxelSize");
    if (voxelSize <= 0) {
      throw new TypeError("voxelSize must be positive");
    }
    const truncation = readNumber(record, "truncation");
    if (truncation <= 0) {
      throw new TypeError("truncation must be positive");
    }
    const blockSize = readNumber(record, "blockSize");
    if (!Number.isInteger(blockSize) || blockSize < 1 || !isPowerOfTwo(blockSize)) {
      throw new TypeError("blockSize must be a positive power of two");
    }
    const maxWeight = readNumber(record, "maxWeight");
    if (maxWeight <= 0) {
      throw new TypeError("maxWeight must be positive");
    }
    const colors = record.colors;
    if (typeof colors !== "boolean") {
      throw new TypeError("colors must be a boolean");
    }
    let maxBlocks: number = Number.POSITIVE_INFINITY;
    if (record.maxBlocks !== undefined && record.maxBlocks !== null) {
      const value = readNumberValue(record.maxBlocks, "maxBlocks");
      if (!Number.isInteger(value) || value < 0) {
        throw new TypeError("maxBlocks must be a non-negative integer");
      }
      maxBlocks = value;
    }
    const weighting = record.weighting;
    if (weighting !== "constant" && weighting !== "depth-squared") {
      throw new TypeError("weighting is invalid");
    }
    const frames = readNumber(record, "frames");
    if (!Number.isInteger(frames) || frames < 0) {
      throw new TypeError("frames must be a non-negative integer");
    }
    const volume = new TSDFVolume({
      voxelSize,
      truncation,
      blockSize,
      maxWeight,
      colors,
      maxBlocks,
      weighting,
    });
    const expectedNames = volume._channelNames;
    const channelsRaw =
      record.channels === undefined ? undefined : readObject(record.channels, "channels");
    if (channelsRaw !== undefined) {
      const keys = Object.keys(channelsRaw);
      if (keys.length !== expectedNames.length) {
        throw new TypeError("channels does not match the volume options");
      }
      for (const name of expectedNames) {
        const expectedType =
          name === "tsdf" || name === "weight" ? "float32" : "uint8";
        if (channelsRaw[name] !== expectedType) {
          throw new TypeError(`channels.${name} has the wrong type`);
        }
      }
    }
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
      const bx = readNumberValue(coordsRaw[0], `blocks[${index}].coordinates[0]`);
      const by = readNumberValue(coordsRaw[1], `blocks[${index}].coordinates[1]`);
      const bz = readNumberValue(coordsRaw[2], `blocks[${index}].coordinates[2]`);
      for (const [value, name] of [
        [bx, "bx"],
        [by, "by"],
        [bz, "bz"],
      ] as const) {
        if (!Number.isInteger(value) || value < MIN_BLOCK_COORD || value > MAX_BLOCK_COORD) {
          throw new TypeError(`blocks[${index}].${name} is out of range`);
        }
      }
      const key = readNumber(entry, "key");
      if (!Number.isInteger(key) || key !== volume.blocks.blockKey(bx, by, bz)) {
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
      const lastTouched = readNumber(entry, "lastTouched");
      const channelsEntry = readObject(entry.channels, `blocks[${index}].channels`);
      if (Object.keys(channelsEntry).length !== expectedNames.length) {
        throw new TypeError(`blocks[${index}].channels has the wrong channel count`);
      }
      let block: VoxelBlock;
      try {
        block = volume.blocks.allocate(bx, by, bz);
      } catch (error) {
        throw new TypeError(
          error instanceof Error ? error.message : "invalid block allocation",
        );
      }
      volume.blocks.touch(block, lastTouched);
      for (const name of expectedNames) {
        const values = readArray(channelsEntry, name);
        if (values.length !== voxelCount) {
          throw new TypeError(
            `blocks[${index}].channels.${name} must have length ${voxelCount}`,
          );
        }
        const array = block.channel(name);
        const type = name === "tsdf" || name === "weight" ? "float32" : "uint8";
        for (let voxel = 0; voxel < values.length; voxel++) {
          const rawValue = values[voxel];
          if (typeof rawValue !== "number" || !Number.isFinite(rawValue)) {
            throw new TypeError(
              `blocks[${index}].channels.${name}[${voxel}] must be a finite number`,
            );
          }
          try {
            checkVoxelChannelValue(
              rawValue,
              type,
              `blocks[${index}].channels.${name}[${voxel}]`,
            );
          } catch {
            throw new TypeError(
              `blocks[${index}].channels.${name}[${voxel}] is invalid`,
            );
          }
          array[voxel] = rawValue;
        }
      }
    }
    volume._frames = frames;
    volume._size = volume.blocks.size;
    const issue = volume.validate();
    if (issue !== true) {
      throw new TypeError(issue);
    }
    return volume;
  }
}
