import {
  parseSerialized,
  readArray,
  readInteger,
  readNumberValue,
  readString,
  serializeRecord,
} from "../core/index.ts";
import {
  rasterDimensions,
  readRasterChannel,
  type RasterLike,
} from "../core/raster.ts";

export interface SparseTable2DOptions {
  channel?: number;
  operation?: "min" | "max";
}

interface SparseTable2DLevel {
  readonly values: Float64Array;
  readonly args: Int32Array;
  readonly width: number;
  readonly height: number;
}

const MAX_PIXELS = 2 ** 24;

function assertPositiveDimension(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < 1) {
    throw new RangeError(`${name} must be positive`);
  }
  return value;
}

function assertOperation(value: unknown): "min" | "max" {
  if (value === undefined) {
    return "min";
  }
  if (value !== "min" && value !== "max") {
    throw new TypeError("operation must be 'min' or 'max'");
  }
  return value;
}

export class SparseTable2D {
  readonly operation: "min" | "max";
  private readonly _width: number;
  private readonly _height: number;
  private readonly _sourceValues: Float64Array;
  private readonly _logWidth: number;
  private readonly _logHeight: number;
  private readonly _levels: SparseTable2DLevel[];

  constructor(source: RasterLike, options: SparseTable2DOptions = {}) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    const operation = assertOperation(options.operation);
    const channel = options.channel ?? 0;
    const dimensions = rasterDimensions(source);
    if (dimensions.width * dimensions.height > MAX_PIXELS) {
      throw new RangeError("raster is too large for a 2-D sparse table");
    }
    const { width, height, values } = readRasterChannel(source, channel);
    this.operation = operation;
    this._width = width;
    this._height = height;
    this._sourceValues = values.slice();
    this._logWidth = Math.floor(Math.log2(width)) + 1;
    this._logHeight = Math.floor(Math.log2(height)) + 1;
    this._levels = this._build(this._sourceValues);
  }

  private _better(
    valueA: number,
    indexA: number,
    valueB: number,
    indexB: number,
  ): boolean {
    if (valueA === valueB) {
      return indexA < indexB;
    }
    return this.operation === "min" ? valueA < valueB : valueA > valueB;
  }

  private _build(sourceValues: Float64Array): SparseTable2DLevel[] {
    const width = this._width;
    const height = this._height;
    const levels = new Array<SparseTable2DLevel>(this._logWidth * this._logHeight);
    for (let ky = 0; ky < this._logHeight; ky++) {
      const spanY = 1 << ky;
      const levelHeight = height - spanY + 1;
      for (let kx = 0; kx < this._logWidth; kx++) {
        const spanX = 1 << kx;
        const levelWidth = width - spanX + 1;
        const values = new Float64Array(levelWidth * levelHeight);
        const args = new Int32Array(levelWidth * levelHeight);
        const levelIndex = ky * this._logWidth + kx;
        if (kx === 0 && ky === 0) {
          for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
              const index = y * width + x;
              values[index] = sourceValues[index] as number;
              args[index] = index;
            }
          }
        } else if (ky === 0) {
          const previous = levels[levelIndex - 1] as SparseTable2DLevel;
          const half = spanX >> 1;
          for (let y = 0; y < levelHeight; y++) {
            const previousRow = y * previous.width;
            const row = y * levelWidth;
            for (let x = 0; x < levelWidth; x++) {
              const leftPosition = previousRow + x;
              const rightPosition = previousRow + x + half;
              const leftValue = previous.values[leftPosition] as number;
              const rightValue = previous.values[rightPosition] as number;
              const leftArg = previous.args[leftPosition] as number;
              const rightArg = previous.args[rightPosition] as number;
              const position = row + x;
              if (this._better(leftValue, leftArg, rightValue, rightArg)) {
                values[position] = leftValue;
                args[position] = leftArg;
              } else {
                values[position] = rightValue;
                args[position] = rightArg;
              }
            }
          }
        } else {
          const previous = levels[
            (ky - 1) * this._logWidth + kx
          ] as SparseTable2DLevel;
          const half = spanY >> 1;
          for (let y = 0; y < levelHeight; y++) {
            const topRow = y * previous.width;
            const bottomRow = (y + half) * previous.width;
            const row = y * levelWidth;
            for (let x = 0; x < levelWidth; x++) {
              const topPosition = topRow + x;
              const bottomPosition = bottomRow + x;
              const topValue = previous.values[topPosition] as number;
              const bottomValue = previous.values[bottomPosition] as number;
              const topArg = previous.args[topPosition] as number;
              const bottomArg = previous.args[bottomPosition] as number;
              const position = row + x;
              if (this._better(topValue, topArg, bottomValue, bottomArg)) {
                values[position] = topValue;
                args[position] = topArg;
              } else {
                values[position] = bottomValue;
                args[position] = bottomArg;
              }
            }
          }
        }
        levels[levelIndex] = {
          values,
          args,
          width: levelWidth,
          height: levelHeight,
        };
      }
    }
    return levels;
  }

  private _assertQuery(x0: number, y0: number, x1: number, y1: number): void {
    for (const [value, name] of [
      [x0, "x0"],
      [y0, "y0"],
      [x1, "x1"],
      [y1, "y1"],
    ] as const) {
      if (typeof value !== "number" || !Number.isInteger(value)) {
        throw new TypeError(`${name} must be an integer`);
      }
    }
    if (
      x0 < 0 ||
      y0 < 0 ||
      x1 >= this._width ||
      y1 >= this._height ||
      x0 > x1 ||
      y0 > y1
    ) {
      throw new RangeError("query box is out of range");
    }
  }

  private _best(
    x0: number,
    y0: number,
    x1: number,
    y1: number,
  ): { value: number; arg: number } {
    const spanX = x1 - x0 + 1;
    const spanY = y1 - y0 + 1;
    const kx = 31 - Math.clz32(spanX);
    const ky = 31 - Math.clz32(spanY);
    const table = this._levels[ky * this._logWidth + kx] as SparseTable2DLevel;
    const blockWidth = 1 << kx;
    const blockHeight = 1 << ky;
    const xs = [x0, x1 - blockWidth + 1];
    const ys = [y0, y1 - blockHeight + 1];
    let bestValue = Number.NaN;
    let bestArg = -1;
    let first = true;
    for (const y of ys) {
      for (const x of xs) {
        const position = y * table.width + x;
        const value = table.values[position] as number;
        const arg = table.args[position] as number;
        if (first || this._better(value, arg, bestValue, bestArg)) {
          bestValue = value;
          bestArg = arg;
          first = false;
        }
      }
    }
    return { value: bestValue, arg: bestArg };
  }

  query(x0: number, y0: number, x1: number, y1: number): number {
    this._assertQuery(x0, y0, x1, y1);
    return this._best(x0, y0, x1, y1).value;
  }

  argQuery(x0: number, y0: number, x1: number, y1: number): [number, number] {
    this._assertQuery(x0, y0, x1, y1);
    const arg = this._best(x0, y0, x1, y1).arg;
    return [arg % this._width, Math.floor(arg / this._width)];
  }

  validate(): true | string {
    if (!Number.isInteger(this._width) || this._width < 1) {
      return "width must be a positive integer";
    }
    if (!Number.isInteger(this._height) || this._height < 1) {
      return "height must be a positive integer";
    }
    if (this.operation !== "min" && this.operation !== "max") {
      return "operation is invalid";
    }
    if (this._sourceValues.length !== this._width * this._height) {
      return "source values length does not match dimensions";
    }
    if (
      this._logWidth !== Math.floor(Math.log2(this._width)) + 1 ||
      this._logHeight !== Math.floor(Math.log2(this._height)) + 1
    ) {
      return "level counts do not match dimensions";
    }
    if (this._levels.length !== this._logWidth * this._logHeight) {
      return "sparse table has the wrong number of levels";
    }
    const expected = this._build(this._sourceValues);
    for (let ky = 0; ky < this._logHeight; ky++) {
      const spanY = 1 << ky;
      const levelHeight = this._height - spanY + 1;
      for (let kx = 0; kx < this._logWidth; kx++) {
        const spanX = 1 << kx;
        const levelWidth = this._width - spanX + 1;
        const index = ky * this._logWidth + kx;
        const actual = this._levels[index];
        const wanted = expected[index] as SparseTable2DLevel;
        if (
          actual === undefined ||
          actual.width !== levelWidth ||
          actual.height !== levelHeight ||
          actual.values.length !== levelWidth * levelHeight ||
          actual.args.length !== levelWidth * levelHeight
        ) {
          return "a sparse table level has the wrong shape";
        }
        for (let position = 0; position < actual.values.length; position++) {
          if (
            !Object.is(actual.values[position], wanted.values[position]) ||
            actual.args[position] !== wanted.args[position]
          ) {
            return "a sparse table entry is stale";
          }
        }
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("SparseTable2D", {
      width: this._width,
      height: this._height,
      operation: this.operation,
      values: Array.from(this._sourceValues),
    });
  }

  static deserialize(json: unknown): SparseTable2D {
    const record = parseSerialized(json, "SparseTable2D");
    const width = assertPositiveDimension(readInteger(record, "width"), "width");
    const height = assertPositiveDimension(readInteger(record, "height"), "height");
    const operation = assertOperation(readString(record, "operation"));
    const raw = readArray(record, "values");
    if (raw.length !== width * height) {
      throw new TypeError(`values must have length ${width * height}`);
    }
    const data = new Float64Array(raw.length);
    for (let index = 0; index < raw.length; index++) {
      data[index] = readNumberValue(raw[index], `values[${index}]`);
    }
    const source = {
      width,
      height,
      channels: 1,
      data,
      get: (x: number, y: number) => data[y * width + x] as number,
    };
    return new SparseTable2D(source, { operation });
  }
}
