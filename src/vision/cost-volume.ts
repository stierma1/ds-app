import {
  parseSerialized,
  readArray,
  readInteger,
  readNumberValue,
  readString,
  serializeRecord,
  type Serializable,
  type SerializedRecord,
} from "../core/index.ts";
import {
  assertPositiveInteger,
  readRasterValue,
  type RasterLike,
} from "../core/raster.ts";
import { Raster } from "./raster.ts";

export interface CostVolumeOptions {
  width: number;
  height: number;
  minDisparity?: number;
  disparities: number;
  type?: "uint16" | "float32";
  fill?: number;
}

type CostArray = Uint16Array | Float32Array;
type CostType = "uint16" | "float32";

function assertInteger(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  return value;
}

function assertFinite(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return value;
}

function checkCost(type: CostType, value: unknown, name: string): number {
  if (typeof value !== "number" || Number.isNaN(value)) {
    throw new TypeError(`${name} must not be NaN`);
  }
  if (type === "uint16") {
    if (!Number.isFinite(value) || !Number.isInteger(value)) {
      throw new RangeError(`${name} must be an integer for uint16`);
    }
    if (value < 0 || value > 65535) {
      throw new RangeError(`${name} is outside the uint16 range`);
    }
  } else if (value !== Number.POSITIVE_INFINITY && value !== Number.NEGATIVE_INFINITY && !Number.isFinite(value)) {
    throw new RangeError(`${name} must be finite or infinite`);
  }
  return value;
}

function encodeCost(value: number): number | string {
  if (Number.isFinite(value)) {
    return value;
  }
  if (value === Number.POSITIVE_INFINITY) {
    return "Infinity";
  }
  if (value === Number.NEGATIVE_INFINITY) {
    return "-Infinity";
  }
  throw new TypeError("cost must not be NaN");
}

function decodeCost(value: unknown, name: string): number {
  if (typeof value === "number") {
    if (Number.isNaN(value)) {
      throw new TypeError(`${name} must not be NaN`);
    }
    return value;
  }
  if (value === "Infinity") {
    return Number.POSITIVE_INFINITY;
  }
  if (value === "-Infinity") {
    return Number.NEGATIVE_INFINITY;
  }
  throw new TypeError(`${name} must be a finite number`);
}

function allocateCosts(type: CostType, length: number, fill: number): CostArray {
  if (type === "uint16") {
    const array = new Uint16Array(length);
    array.fill(fill);
    return array;
  }
  const array = new Float32Array(length);
  array.fill(fill);
  return array;
}

function clampUint16(value: number): number {
  if (!Number.isFinite(value)) {
    return value > 0 ? 65535 : 0;
  }
  if (value <= 0) {
    return 0;
  }
  if (value >= 65535) {
    return 65535;
  }
  return Math.round(value);
}

interface PathDirection {
  dx: number;
  dy: number;
}

const PATHS_4: readonly PathDirection[] = [
  { dx: 1, dy: 0 },
  { dx: -1, dy: 0 },
  { dx: 0, dy: 1 },
  { dx: 0, dy: -1 },
];
const PATHS_8: readonly PathDirection[] = [
  ...PATHS_4,
  { dx: 1, dy: 1 },
  { dx: -1, dy: 1 },
  { dx: 1, dy: -1 },
  { dx: -1, dy: -1 },
];
const PATHS_16: readonly PathDirection[] = [
  ...PATHS_8,
  { dx: 1, dy: 2 },
  { dx: 2, dy: 1 },
  { dx: -1, dy: 2 },
  { dx: -2, dy: 1 },
  { dx: 1, dy: -2 },
  { dx: 2, dy: -1 },
  { dx: -1, dy: -2 },
  { dx: -2, dy: -1 },
];

function validDisparityRange(
  x: number,
  width: number,
  disparities: number,
  minDisparity: number,
): [number, number] {
  const low = Math.max(0, x - (width - 1) - minDisparity);
  const high = Math.min(disparities - 1, x - minDisparity);
  return [low, high];
}

export class CostVolume implements Serializable {
  readonly width: number;
  readonly height: number;
  readonly minDisparity: number;
  readonly disparities: number;
  readonly data: CostArray;
  readonly type: CostType;
  private readonly _fill: number;

  constructor(options: CostVolumeOptions) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    this.width = assertPositiveInteger(options.width, "width");
    this.height = assertPositiveInteger(options.height, "height");
    this.disparities = assertPositiveInteger(options.disparities, "disparities");
    this.minDisparity =
      options.minDisparity === undefined
        ? 0
        : assertInteger(options.minDisparity, "minDisparity");
    const type = options.type === undefined ? "float32" : options.type;
    if (type !== "uint16" && type !== "float32") {
      throw new TypeError("type must be uint16 or float32");
    }
    this.type = type;
    const length = this.width * this.height * this.disparities;
    if (!Number.isSafeInteger(length)) {
      throw new RangeError("volume dimensions are too large");
    }
    const fill =
      options.fill === undefined
        ? type === "uint16"
          ? 65535
          : Number.POSITIVE_INFINITY
        : checkCost(type, options.fill, "fill");
    this._fill = fill;
    this.data = allocateCosts(type, length, fill);
  }

  private _pixelIndex(x: unknown, y: unknown): number {
    const px = assertInteger(x, "x");
    const py = assertInteger(y, "y");
    if (px < 0 || px >= this.width || py < 0 || py >= this.height) {
      throw new RangeError("coordinate is out of range");
    }
    return py * this.width + px;
  }

  private _disparityIndex(disparity: unknown): number {
    const d = assertInteger(disparity, "disparity");
    const index = d - this.minDisparity;
    if (index < 0 || index >= this.disparities) {
      throw new RangeError("disparity is out of range");
    }
    return index;
  }

  get(x: number, y: number, disparity: number): number {
    const pixel = this._pixelIndex(x, y);
    const di = this._disparityIndex(disparity);
    return this.data[pixel * this.disparities + di] as number;
  }

  set(x: number, y: number, disparity: number, cost: number): void {
    const pixel = this._pixelIndex(x, y);
    const di = this._disparityIndex(disparity);
    const value = checkCost(this.type, cost, "cost");
    this.data[pixel * this.disparities + di] = value;
  }

  costs(x: number, y: number): Uint16Array | Float32Array {
    const pixel = this._pixelIndex(x, y);
    const start = pixel * this.disparities;
    return this.data.subarray(start, start + this.disparities);
  }

  fillFrom(
    cost: (x: number, y: number, disparity: number) => number,
  ): this {
    if (typeof cost !== "function") {
      throw new TypeError("cost must be a function");
    }
    const { width, height, disparities, minDisparity, data, type } = this;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const base = (y * width + x) * disparities;
        for (let di = 0; di < disparities; di++) {
          const value = cost(x, y, minDisparity + di);
          data[base + di] = checkCost(
            type,
            value,
            `cost(${x}, ${y}, ${minDisparity + di})`,
          );
        }
      }
    }
    return this;
  }

  aggregate(options: {
    P1: number;
    P2: number;
    paths?: 4 | 8 | 16;
    adaptiveP2?: Raster;
  }): CostVolume {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    const P1 = assertFinite(options.P1, "P1");
    const P2 = assertFinite(options.P2, "P2");
    if (P1 < 0 || P2 < 0) {
      throw new RangeError("P1 and P2 must be non-negative");
    }
    if (P1 > P2) {
      throw new RangeError("P1 must not exceed P2");
    }
    const paths = options.paths === undefined ? 8 : options.paths;
    if (paths !== 4 && paths !== 8 && paths !== 16) {
      throw new RangeError("paths must be 4, 8, or 16");
    }
    const adaptive = options.adaptiveP2;
    let p2Penalties: Float64Array | undefined;
    if (adaptive !== undefined) {
      if (adaptive === null || typeof adaptive !== "object") {
        throw new TypeError("adaptiveP2 must be a Raster");
      }
      if (adaptive.width !== this.width || adaptive.height !== this.height) {
        throw new RangeError("adaptiveP2 shape must match the volume");
      }
      p2Penalties = new Float64Array(this.width * this.height);
      for (let y = 0; y < this.height; y++) {
        for (let x = 0; x < this.width; x++) {
          const gradient = readRasterValue(adaptive, x, y, 0);
          const penalty = P2 / (Math.abs(gradient) + 1);
          p2Penalties[y * this.width + x] = Math.max(P1, penalty);
        }
      }
    }

    const { width, height, disparities: D, minDisparity, type, data, _fill: fill } = this;
    const N = width * height;
    const sums = new Float64Array(N * D);
    const directions = paths === 4 ? PATHS_4 : paths === 8 ? PATHS_8 : PATHS_16;
    const validRanges = new Int32Array(width * 2);
    for (let x = 0; x < width; x++) {
      const [low, high] = validDisparityRange(x, width, D, minDisparity);
      validRanges[x * 2] = low;
      validRanges[x * 2 + 1] = high;
    }

    for (const { dx, dy } of directions) {
      const absDy = Math.abs(dy);
      const ringSize = absDy + 1;
      const ring: Float64Array[] = [];
      for (let i = 0; i < ringSize; i++) {
        ring.push(new Float64Array(width * D));
      }
      const yStart = dy < 0 ? height - 1 : 0;
      const yEnd = dy < 0 ? -1 : height;
      const yStep = dy < 0 ? -1 : 1;
      const xStart = dx < 0 ? width - 1 : 0;
      const xEnd = dx < 0 ? -1 : width;
      const xStep = dx < 0 ? -1 : 1;
      for (let y = yStart; y !== yEnd; y += yStep) {
        const currentSlot = ring[((y % ringSize) + ringSize) % ringSize] as Float64Array;
        const py = y - dy;
        const hasPrevRow = py >= 0 && py < height;
        const prevSlot = hasPrevRow
          ? ring[((py % ringSize) + ringSize) % ringSize] as Float64Array
          : undefined;
        for (let x = xStart; x !== xEnd; x += xStep) {
          const pxIndex = y * width + x;
          const base = pxIndex * D;
          const low = validRanges[x * 2] as number;
          const high = validRanges[x * 2 + 1] as number;
          if (low > high) {
            continue;
          }
          const px = x - dx;
          const hasPrev = hasPrevRow && px >= 0 && px < width;
          let prevMin = 0;
          let prevLow = 1;
          let prevHigh = 0;
          let usePrev = false;
          if (hasPrev && prevSlot !== undefined) {
            prevLow = validRanges[px * 2] as number;
            prevHigh = validRanges[px * 2 + 1] as number;
            if (prevLow <= prevHigh) {
              let minimum = Number.POSITIVE_INFINITY;
              const prevBase = px * D;
              for (let k = prevLow; k <= prevHigh; k++) {
                const value = prevSlot[prevBase + k] as number;
                if (value < minimum) {
                  minimum = value;
                }
              }
              if (Number.isFinite(minimum)) {
                prevMin = minimum;
                usePrev = true;
              }
            }
          }
          const outBase = x * D;
          const p2Base = adaptive === undefined ? 0 : pxIndex;
          const p2 = adaptive === undefined ? P2 : (p2Penalties as Float64Array)[p2Base] as number;
          const prevBase = hasPrev ? px * D : 0;
          for (let di = low; di <= high; di++) {
            const cost = data[base + di] as number;
            let pathCost: number;
            if (!usePrev) {
              pathCost = cost;
            } else {
              let best = prevMin + p2;
              if (di >= prevLow && di <= prevHigh) {
                const same = prevSlot![prevBase + di] as number;
                if (same < best) {
                  best = same;
                }
              }
              if (di - 1 >= prevLow && di - 1 <= prevHigh) {
                const previous = (prevSlot![prevBase + di - 1] as number) + P1;
                if (previous < best) {
                  best = previous;
                }
              }
              if (di + 1 >= prevLow && di + 1 <= prevHigh) {
                const next = (prevSlot![prevBase + di + 1] as number) + P1;
                if (next < best) {
                  best = next;
                }
              }
              pathCost = cost + best - prevMin;
            }
            currentSlot[outBase + di] = pathCost;
            sums[base + di] += pathCost;
          }
        }
      }
    }

    const result = new CostVolume({
      width,
      height,
      minDisparity,
      disparities: D,
      type,
      fill,
    });
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const [low, high] = validDisparityRange(x, width, D, minDisparity);
        const base = (y * width + x) * D;
        for (let di = low; di <= high; di++) {
          const value = sums[base + di] as number;
          result.data[base + di] =
            type === "uint16" ? clampUint16(value) : Math.fround(value);
        }
      }
    }
    return result;
  }

  winnerTakesAll(options: {
    subpixel?: boolean;
    uniqueness?: number;
    invalid?: number;
  } = {}): Raster {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    const subpixel = options.subpixel === undefined ? true : options.subpixel;
    if (typeof subpixel !== "boolean") {
      throw new TypeError("subpixel must be a boolean");
    }
    let uniqueness: number | undefined;
    if (options.uniqueness !== undefined) {
      uniqueness = assertFinite(options.uniqueness, "uniqueness");
      if (uniqueness < 0) {
        throw new RangeError("uniqueness must be non-negative");
      }
    }
    const invalid = options.invalid === undefined ? Number.NaN : options.invalid;
    if (typeof invalid !== "number") {
      throw new TypeError("invalid must be a number");
    }
    const { width, height, disparities: D, minDisparity, data } = this;
    const output = Raster.zeros(width, height, { channels: 1, type: "float32" });
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const pixel = y * width + x;
        const base = pixel * D;
        const [low, high] = validDisparityRange(x, width, D, minDisparity);
        let bestDi = -1;
        let bestCost = Number.POSITIVE_INFINITY;
        for (let di = low; di <= high; di++) {
          const cost = data[base + di] as number;
          if (cost < bestCost) {
            bestCost = cost;
            bestDi = di;
          }
        }
        let value = invalid;
        if (bestDi >= 0) {
          let accepted = true;
          if (uniqueness !== undefined) {
            let secondMin = Number.POSITIVE_INFINITY;
            for (let di = low; di <= high; di++) {
              if (Math.abs(di - bestDi) < 2) {
                continue;
              }
              const cost = data[base + di] as number;
              if (cost < secondMin) {
                secondMin = cost;
              }
            }
            if (!(bestCost * (1 + uniqueness) < secondMin)) {
              accepted = false;
            }
          }
          if (accepted) {
            value = minDisparity + bestDi;
            if (
              subpixel &&
              bestDi - 1 >= low &&
              bestDi + 1 <= high
            ) {
              const c0 = data[base + bestDi - 1] as number;
              const c1 = bestCost;
              const c2 = data[base + bestDi + 1] as number;
              const denominator = c0 - 2 * c1 + c2;
              if (
                Number.isFinite(c0) &&
                Number.isFinite(c2) &&
                Number.isFinite(denominator) &&
                denominator > 0
              ) {
                let offset = (0.5 * (c0 - c2)) / denominator;
                if (offset > 0.5) offset = 0.5;
                if (offset < -0.5) offset = -0.5;
                value += offset;
              }
            }
            value = Math.fround(value);
          }
        }
        output.data[output.index(x, y)] = value;
      }
    }
    return output;
  }

  rightView(): CostVolume {
    const { width, height, disparities: D, minDisparity, type, data, _fill: fill } = this;
    const result = new CostVolume({
      width,
      height,
      minDisparity,
      disparities: D,
      type,
      fill,
    });
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const rightBase = (y * width + x) * D;
        for (let di = 0; di < D; di++) {
          const disparity = minDisparity + di;
          const leftX = x + disparity;
          if (leftX < 0 || leftX >= width) {
            continue;
          }
          result.data[rightBase + di] = data[
            (y * width + leftX) * D + di
          ] as number;
        }
      }
    }
    return result;
  }

  validate(): true | string {
    if (!Number.isInteger(this.width) || this.width < 1) {
      return "width must be a positive integer";
    }
    if (!Number.isInteger(this.height) || this.height < 1) {
      return "height must be a positive integer";
    }
    if (!Number.isInteger(this.disparities) || this.disparities < 1) {
      return "disparities must be a positive integer";
    }
    if (!Number.isInteger(this.minDisparity)) {
      return "minDisparity must be an integer";
    }
    if (this.type !== "uint16" && this.type !== "float32") {
      return "type is invalid";
    }
    const expected = this.width * this.height * this.disparities;
    if (this.type === "uint16") {
      if (!(this.data instanceof Uint16Array)) {
        return "data must be a Uint16Array";
      }
    } else if (!(this.data instanceof Float32Array)) {
      return "data must be a Float32Array";
    }
    if (this.data.length !== expected) {
      return `data must have length ${expected}`;
    }
    for (let index = 0; index < expected; index++) {
      const value = this.data[index] as number;
      if (Number.isNaN(value)) {
        return `cost at index ${index} is NaN`;
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("CostVolume", {
      width: this.width,
      height: this.height,
      minDisparity: this.minDisparity,
      disparities: this.disparities,
      costType: this.type,
      fill: encodeCost(this._fill),
      values: Array.from(this.data, encodeCost),
    });
  }

  static deserialize(json: unknown): CostVolume {
    const record: SerializedRecord = parseSerialized(json, "CostVolume");
    const width = readInteger(record, "width");
    const height = readInteger(record, "height");
    const minDisparity = readInteger(record, "minDisparity");
    const disparities = readInteger(record, "disparities");
    const costType = readString(record, "costType");
    if (costType !== "uint16" && costType !== "float32") {
      throw new TypeError("costType must be uint16 or float32");
    }
    const fill = decodeCost(record.fill, "fill");
    const raw = readArray(record, "values");
    const expected = width * height * disparities;
    if (raw.length !== expected) {
      throw new TypeError(`values must have length ${expected}`);
    }
    const volume = new CostVolume({
      width,
      height,
      minDisparity,
      disparities,
      type: costType,
      fill,
    });
    for (let index = 0; index < expected; index++) {
      const value = decodeCost(raw[index], `values[${index}]`);
      volume.data[index] = checkCost(costType, value, `values[${index}]`);
    }
    if (volume.validate() !== true) {
      throw new TypeError("serialized cost volume is malformed");
    }
    return volume;
  }
}
