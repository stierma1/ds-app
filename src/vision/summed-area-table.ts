import {
  parseSerialized,
  readArray,
  readInteger,
  readNumberValue,
  serializeRecord,
  UnsupportedError,
} from "../core/index.ts";
import {
  readRasterChannel,
  resolveBorderIndex,
  resolveBorderMode,
  type BorderMode,
  type BorderOptions,
  type RasterLike,
} from "../core/raster.ts";
import { Raster } from "./raster.ts";

export interface SummedAreaTableOptions {
  channel?: number;
  squared?: boolean;
}

function buildIntegral(
  values: Float64Array,
  width: number,
  height: number,
): Float64Array {
  const stride = width + 1;
  const integral = new Float64Array(stride * (height + 1));
  for (let y = 0; y < height; y++) {
    let rowSum = 0;
    const sourceRow = y * width;
    const targetRow = (y + 1) * stride;
    const previousRow = y * stride;
    for (let x = 0; x < width; x++) {
      rowSum += values[sourceRow + x] as number;
      integral[targetRow + x + 1] =
        (integral[previousRow + x + 1] as number) + rowSum;
    }
  }
  return integral;
}

function rectSum(
  integral: Float64Array,
  stride: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
): number {
  const top = y0 * stride;
  const bottom = (y1 + 1) * stride;
  return (
    (integral[bottom + x1 + 1] as number) -
    (integral[top + x1 + 1] as number) -
    (integral[bottom + x0] as number) +
    (integral[top + x0] as number)
  );
}

function assertIntegerCoordinate(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  return value;
}

function assertRadius(value: unknown, name: string): number {
  const radius = assertIntegerCoordinate(value, name);
  if (radius < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return radius;
}

function assertBorderValue(value: unknown): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError("borderValue must be a finite number");
  }
  return value;
}

function paddedTable(
  values: Float64Array,
  width: number,
  height: number,
  radiusX: number,
  radiusY: number,
  mode: BorderMode,
): { integral: Float64Array; stride: number } {
  const paddedWidth = width + 2 * radiusX;
  const paddedHeight = height + 2 * radiusY;
  const padded = new Float64Array(paddedWidth * paddedHeight);
  for (let y = 0; y < paddedHeight; y++) {
    const sourceY = y - radiusY;
    const resolvedY =
      sourceY >= 0 && sourceY < height
        ? sourceY
        : resolveBorderIndex(sourceY, height, mode);
    for (let x = 0; x < paddedWidth; x++) {
      const sourceX = x - radiusX;
      const resolvedX =
        sourceX >= 0 && sourceX < width
          ? sourceX
          : resolveBorderIndex(sourceX, width, mode);
      padded[y * paddedWidth + x] =
        values[resolvedY * width + resolvedX] as number;
    }
  }
  return {
    integral: buildIntegral(padded, paddedWidth, paddedHeight),
    stride: paddedWidth + 1,
  };
}

export class SummedAreaTable {
  readonly width: number;
  readonly height: number;
  readonly hasSquared: boolean;
  private readonly _values: Float64Array;
  private readonly _integral: Float64Array;
  private readonly _squaredIntegral: Float64Array | undefined;

  constructor(source: RasterLike, options: SummedAreaTableOptions = {}) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    if (options.squared !== undefined && typeof options.squared !== "boolean") {
      throw new TypeError("squared must be a boolean");
    }
    const channel = assertIntegerCoordinate(
      options.channel === undefined ? 0 : options.channel,
      "channel",
    );
    const { width, height, values } = readRasterChannel(source, channel);
    this.width = width;
    this.height = height;
    this.hasSquared = options.squared === true;
    this._values = values.slice();
    this._integral = buildIntegral(this._values, width, height);
    if (this.hasSquared) {
      const squares = new Float64Array(values.length);
      for (let index = 0; index < values.length; index++) {
        const value = values[index] as number;
        squares[index] = value * value;
      }
      this._squaredIntegral = buildIntegral(squares, width, height);
    } else {
      this._squaredIntegral = undefined;
    }
  }

  private _clip(
    x0: number,
    y0: number,
    x1: number,
    y1: number,
  ):
    | { x0: number; y0: number; x1: number; y1: number; count: number }
    | undefined {
    const cx0 = Math.max(0, x0);
    const cy0 = Math.max(0, y0);
    const cx1 = Math.min(this.width - 1, x1);
    const cy1 = Math.min(this.height - 1, y1);
    if (cx0 > cx1 || cy0 > cy1) {
      return undefined;
    }
    return {
      x0: cx0,
      y0: cy0,
      x1: cx1,
      y1: cy1,
      count: (cx1 - cx0 + 1) * (cy1 - cy0 + 1),
    };
  }

  private _assertBox(
    x0: number,
    y0: number,
    x1: number,
    y1: number,
  ): { x0: number; y0: number; x1: number; y1: number } {
    return {
      x0: assertIntegerCoordinate(x0, "x0"),
      y0: assertIntegerCoordinate(y0, "y0"),
      x1: assertIntegerCoordinate(x1, "x1"),
      y1: assertIntegerCoordinate(y1, "y1"),
    };
  }

  private _sumTable(
    integral: Float64Array,
    x0: number,
    y0: number,
    x1: number,
    y1: number,
  ): number {
    const box = this._clip(x0, y0, x1, y1);
    if (box === undefined) {
      return 0;
    }
    return rectSum(
      integral,
      this.width + 1,
      box.x0,
      box.y0,
      box.x1,
      box.y1,
    );
  }

  sum(x0: number, y0: number, x1: number, y1: number): number {
    const box = this._assertBox(x0, y0, x1, y1);
    return this._sumTable(this._integral, box.x0, box.y0, box.x1, box.y1);
  }

  mean(x0: number, y0: number, x1: number, y1: number): number {
    const box = this._assertBox(x0, y0, x1, y1);
    const clipped = this._clip(box.x0, box.y0, box.x1, box.y1);
    if (clipped === undefined) {
      throw new RangeError("query box is empty");
    }
    return (
      rectSum(
        this._integral,
        this.width + 1,
        clipped.x0,
        clipped.y0,
        clipped.x1,
        clipped.y1,
      ) / clipped.count
    );
  }

  private _requireSquared(): Float64Array {
    if (this._squaredIntegral === undefined) {
      throw new UnsupportedError(
        "sumSquares and variance require squared: true",
      );
    }
    return this._squaredIntegral;
  }

  sumSquares(x0: number, y0: number, x1: number, y1: number): number {
    const box = this._assertBox(x0, y0, x1, y1);
    const squared = this._requireSquared();
    return this._sumTable(squared, box.x0, box.y0, box.x1, box.y1);
  }

  variance(x0: number, y0: number, x1: number, y1: number): number {
    const box = this._assertBox(x0, y0, x1, y1);
    const squared = this._requireSquared();
    const clipped = this._clip(box.x0, box.y0, box.x1, box.y1);
    if (clipped === undefined) {
      throw new RangeError("query box is empty");
    }
    const total = rectSum(
      this._integral,
      this.width + 1,
      clipped.x0,
      clipped.y0,
      clipped.x1,
      clipped.y1,
    );
    const totalSquares = rectSum(
      squared,
      this.width + 1,
      clipped.x0,
      clipped.y0,
      clipped.x1,
      clipped.y1,
    );
    const mean = total / clipped.count;
    const variance = totalSquares / clipped.count - mean * mean;
    return variance > 0 ? variance : 0;
  }

  private _boxSumClamp(
    x0: number,
    y0: number,
    x1: number,
    y1: number,
  ): number {
    const width = this.width;
    const height = this.height;
    const spanX = x1 - x0 + 1;
    const spanY = y1 - y0 + 1;
    const negX = Math.max(0, Math.min(x1, -1) - x0 + 1);
    const posX = Math.max(0, x1 - Math.max(x0, width) + 1);
    const inX = spanX - negX - posX;
    const negY = Math.max(0, Math.min(y1, -1) - y0 + 1);
    const posY = Math.max(0, y1 - Math.max(y0, height) + 1);
    const inY = spanY - negY - posY;
    const cx0 = Math.max(0, x0);
    const cy0 = Math.max(0, y0);
    const cx1 = Math.min(width - 1, x1);
    const cy1 = Math.min(height - 1, y1);
    const stride = width + 1;
    const valueAt = (x: number, y: number): number =>
      this._values[y * width + x] as number;
    let total = 0;
    if (inX > 0 && inY > 0) {
      total += rectSum(this._integral, stride, cx0, cy0, cx1, cy1);
    }
    if (negX > 0) {
      if (inY > 0) {
        total += negX * rectSum(this._integral, stride, 0, cy0, 0, cy1);
      }
      if (negY > 0) {
        total += negX * negY * valueAt(0, 0);
      }
      if (posY > 0) {
        total += negX * posY * valueAt(0, height - 1);
      }
    }
    if (posX > 0) {
      if (inY > 0) {
        total +=
          posX * rectSum(this._integral, stride, width - 1, cy0, width - 1, cy1);
      }
      if (negY > 0) {
        total += posX * negY * valueAt(width - 1, 0);
      }
      if (posY > 0) {
        total += posX * posY * valueAt(width - 1, height - 1);
      }
    }
    if (negY > 0 && inX > 0) {
      total += negY * rectSum(this._integral, stride, cx0, 0, cx1, 0);
    }
    if (posY > 0 && inX > 0) {
      total +=
        posY * rectSum(this._integral, stride, cx0, height - 1, cx1, height - 1);
    }
    return total;
  }

  boxFilter(
    radiusX: number,
    radiusY?: number,
    options: BorderOptions = {},
  ): Raster {
    const rx = assertRadius(radiusX, "radiusX");
    const ry =
      radiusY === undefined ? rx : assertRadius(radiusY, "radiusY");
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    const mode = resolveBorderMode(options.border);
    const borderValue =
      options.borderValue === undefined
        ? 0
        : assertBorderValue(options.borderValue);
    const width = this.width;
    const height = this.height;
    const area = (2 * rx + 1) * (2 * ry + 1);
    const output = new Raster({
      width,
      height,
      channels: 1,
      type: "float32",
    });
    if (mode === "constant") {
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const x0 = x - rx;
          const y0 = y - ry;
          const x1 = x + rx;
          const y1 = y + ry;
          const clipped = this._clip(x0, y0, x1, y1);
          let total = 0;
          let inside = 0;
          if (clipped !== undefined) {
            total = rectSum(
              this._integral,
              width + 1,
              clipped.x0,
              clipped.y0,
              clipped.x1,
              clipped.y1,
            );
            inside = clipped.count;
          }
          total += (area - inside) * borderValue;
          output.set(x, y, total / area, 0);
        }
      }
      return output;
    }
    if (mode === "clamp") {
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          output.set(
            x,
            y,
            this._boxSumClamp(x - rx, y - ry, x + rx, y + ry) / area,
            0,
          );
        }
      }
      return output;
    }
    const padded = paddedTable(
      this._values,
      width,
      height,
      rx,
      ry,
      mode,
    );
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const total = rectSum(
          padded.integral,
          padded.stride,
          x,
          y,
          x + 2 * rx,
          y + 2 * ry,
        );
        output.set(x, y, total / area, 0);
      }
    }
    return output;
  }

  validate(): true | string {
    if (!Number.isInteger(this.width) || this.width < 1) {
      return "width must be a positive integer";
    }
    if (!Number.isInteger(this.height) || this.height < 1) {
      return "height must be a positive integer";
    }
    if (typeof this.hasSquared !== "boolean") {
      return "hasSquared must be a boolean";
    }
    const expectedLength = this.width * this.height;
    if (
      !(this._values instanceof Float64Array) ||
      this._values.length !== expectedLength
    ) {
      return "source values length does not match dimensions";
    }
    const tableLength = (this.width + 1) * (this.height + 1);
    if (
      !(this._integral instanceof Float64Array) ||
      this._integral.length !== tableLength
    ) {
      return "integral table has the wrong shape";
    }
    const expected = buildIntegral(this._values, this.width, this.height);
    for (let index = 0; index < tableLength; index++) {
      if (this._integral[index] !== expected[index]) {
        return "an integral table entry is stale";
      }
    }
    if (this.hasSquared) {
      if (
        !(this._squaredIntegral instanceof Float64Array) ||
        this._squaredIntegral.length !== tableLength
      ) {
        return "squared integral table has the wrong shape";
      }
      const squares = new Float64Array(expectedLength);
      for (let index = 0; index < expectedLength; index++) {
        const value = this._values[index] as number;
        squares[index] = value * value;
      }
      const expectedSquared = buildIntegral(squares, this.width, this.height);
      for (let index = 0; index < tableLength; index++) {
        if (this._squaredIntegral[index] !== expectedSquared[index]) {
          return "a squared integral table entry is stale";
        }
      }
    } else if (this._squaredIntegral !== undefined) {
      return "unexpected squared integral table";
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("SummedAreaTable", {
      width: this.width,
      height: this.height,
      squared: this.hasSquared,
      values: Array.from(this._values),
    });
  }

  static deserialize(json: unknown): SummedAreaTable {
    const record = parseSerialized(json, "SummedAreaTable");
    const width = readInteger(record, "width");
    const height = readInteger(record, "height");
    if (width < 1 || height < 1) {
      throw new RangeError("dimensions must be positive integers");
    }
    const squared = record.squared;
    if (typeof squared !== "boolean") {
      throw new TypeError("squared must be a boolean");
    }
    const raw = readArray(record, "values");
    if (raw.length !== width * height) {
      throw new TypeError(`values must have length ${width * height}`);
    }
    const data = new Float64Array(raw.length);
    for (let index = 0; index < raw.length; index++) {
      data[index] = readNumberValue(raw[index], `values[${index}]`);
    }
    const source: RasterLike = {
      width,
      height,
      channels: 1,
      data,
      get: (x: number, y: number) => data[y * width + x] as number,
    };
    const table = new SummedAreaTable(source, { squared });
    if (table.validate() !== true) {
      throw new TypeError("serialized summed area table is malformed");
    }
    return table;
  }
}
