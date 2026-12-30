import {
  parseSerialized,
  readArray,
  readNumberValue,
  serializeRecord,
} from "../core/index.ts";
import {
  assertPixelType,
  assertRasterShape,
  rasterDimensions,
  readRasterValue,
  resolveBorderIndex,
  resolveBorderMode,
  type BorderMode,
  type BorderOptions,
  type PixelType,
  type RasterLike,
} from "../core/raster.ts";
import { Raster } from "./raster.ts";

export interface GaussianKernelOptions {
  truncate?: number;
}

export interface SeparableKernelApplyOptions extends BorderOptions {
  out?: Raster;
  type?: PixelType;
}

function assertSigma(value: unknown): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError("sigma must be a finite number");
  }
  if (value <= 0) {
    throw new RangeError("sigma must be positive");
  }
  return value;
}

function assertAxis(value: unknown): "x" | "y" {
  if (value !== "x" && value !== "y") {
    throw new TypeError("axis must be 'x' or 'y'");
  }
  return value;
}

function assertOddLength(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < 1) {
    throw new RangeError(`${name} must be positive`);
  }
  if (value % 2 === 0) {
    throw new RangeError(`${name} must be odd`);
  }
  return value;
}

function readTaps(values: ArrayLike<number>, name: string): Float64Array {
  if (
    values === null ||
    (typeof values !== "object" && typeof values !== "function") ||
    typeof (values as { length?: unknown }).length !== "number"
  ) {
    throw new TypeError(`${name} must be an array-like of numbers`);
  }
  const length = (values as { length: number }).length;
  if (!Number.isInteger(length)) {
    throw new TypeError(`${name} length must be an integer`);
  }
  if (length < 1) {
    throw new RangeError(`${name} must not be empty`);
  }
  if (length % 2 === 0) {
    throw new RangeError(`${name} must have odd length`);
  }
  const taps = new Float64Array(length);
  for (let index = 0; index < length; index++) {
    const value = values[index] as number;
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new TypeError(`${name} taps must be finite numbers`);
    }
    taps[index] = value;
  }
  return taps;
}

function gaussianTaps(sigma: number, radius: number): Float64Array {
  const length = 2 * radius + 1;
  const taps = new Float64Array(length);
  const denominator = 2 * sigma * sigma;
  let sum = 0;
  for (let index = 0; index < length; index++) {
    const offset = index - radius;
    const value = Math.exp(-(offset * offset) / denominator);
    taps[index] = value;
    sum += value;
  }
  for (let index = 0; index < length; index++) {
    taps[index] = (taps[index] as number) / sum;
  }
  return taps;
}

function gaussianDerivativeTaps(
  sigma: number,
  order: 1 | 2,
  radius: number,
): Float64Array {
  const gaussian = gaussianTaps(sigma, radius);
  const length = gaussian.length;
  const taps = new Float64Array(length);
  const sigma2 = sigma * sigma;
  if (order === 1) {
    for (let index = 0; index < length; index++) {
      const offset = index - radius;
      taps[index] = (offset / sigma2) * (gaussian[index] as number);
    }
    taps[radius] = 0;
    return taps;
  }
  const sigma4 = sigma2 * sigma2;
  let sum = 0;
  for (let index = 0; index < length; index++) {
    const offset = index - radius;
    const value =
      ((offset * offset) / sigma4 - 1 / sigma2) * (gaussian[index] as number);
    taps[index] = value;
    sum += value;
  }
  const correction = sum / length;
  for (let index = 0; index < length; index++) {
    taps[index] = (taps[index] as number) - correction;
  }
  return taps;
}

export class SeparableKernel {
  readonly horizontal: Float64Array;
  readonly vertical: Float64Array;

  constructor(horizontal: ArrayLike<number>, vertical?: ArrayLike<number>) {
    if (horizontal === undefined) {
      throw new TypeError("horizontal kernel is required");
    }
    this.horizontal = readTaps(horizontal, "horizontal");
    this.vertical =
      vertical === undefined
        ? Float64Array.from(this.horizontal)
        : readTaps(vertical, "vertical");
  }

  static gaussian(
    sigma: number,
    options: GaussianKernelOptions = {},
  ): SeparableKernel {
    const s = assertSigma(sigma);
    if (
      options === null ||
      typeof options !== "object" ||
      Array.isArray(options)
    ) {
      throw new TypeError("options must be an object");
    }
    const truncate = options.truncate === undefined ? 4 : options.truncate;
    if (typeof truncate !== "number" || !Number.isFinite(truncate)) {
      throw new TypeError("truncate must be a finite number");
    }
    if (truncate <= 0) {
      throw new RangeError("truncate must be positive");
    }
    const radius = Math.ceil(truncate * s);
    const taps = gaussianTaps(s, radius);
    return new SeparableKernel(taps, taps);
  }

  static gaussianDerivative(
    sigma: number,
    order: 1 | 2,
    axis: "x" | "y",
  ): SeparableKernel {
    const s = assertSigma(sigma);
    if (order !== 1 && order !== 2) {
      throw new TypeError("order must be 1 or 2");
    }
    const resolvedAxis = assertAxis(axis);
    const radius = Math.ceil(4 * s);
    const smoothing = gaussianTaps(s, radius);
    const derivative = gaussianDerivativeTaps(s, order, radius);
    return resolvedAxis === "x"
      ? new SeparableKernel(derivative, smoothing)
      : new SeparableKernel(smoothing, derivative);
  }

  static box(width: number, height?: number): SeparableKernel {
    const w = assertOddLength(width, "width");
    const h = height === undefined ? w : assertOddLength(height, "height");
    const horizontal = new Float64Array(w).fill(1 / w);
    const vertical = new Float64Array(h).fill(1 / h);
    return new SeparableKernel(horizontal, vertical);
  }

  static sobel(axis: "x" | "y"): SeparableKernel {
    const resolvedAxis = assertAxis(axis);
    const smoothing = Float64Array.from([1, 2, 1]);
    const derivative = Float64Array.from([-1, 0, 1]);
    return resolvedAxis === "x"
      ? new SeparableKernel(derivative, smoothing)
      : new SeparableKernel(smoothing, derivative);
  }

  static scharr(axis: "x" | "y"): SeparableKernel {
    const resolvedAxis = assertAxis(axis);
    const smoothing = Float64Array.from([3, 10, 3]);
    const derivative = Float64Array.from([-1, 0, 1]);
    return resolvedAxis === "x"
      ? new SeparableKernel(derivative, smoothing)
      : new SeparableKernel(smoothing, derivative);
  }

  apply(
    source: RasterLike,
    options: SeparableKernelApplyOptions = {},
  ): Raster {
    if (
      options === null ||
      typeof options !== "object" ||
      Array.isArray(options)
    ) {
      throw new TypeError("options must be an object");
    }
    const { width, height, channels } = rasterDimensions(source);
    const sourceBorder = (source as { border?: unknown }).border;
    const border: BorderMode =
      options.border === undefined
        ? sourceBorder === undefined
          ? "reflect101"
          : resolveBorderMode(sourceBorder)
        : resolveBorderMode(options.border);
    const sourceBorderValue = (source as { borderValue?: unknown }).borderValue;
    let borderValue = 0;
    if (options.borderValue !== undefined) {
      if (
        typeof options.borderValue !== "number" ||
        !Number.isFinite(options.borderValue)
      ) {
        throw new TypeError("borderValue must be a finite number");
      }
      borderValue = options.borderValue;
    } else if (typeof sourceBorderValue === "number") {
      borderValue = sourceBorderValue;
    }
    if (options.type !== undefined) {
      assertPixelType(options.type);
    }
    const horizontal = this.horizontal;
    const vertical = this.vertical;
    const horizontalRadius = horizontal.length >> 1;
    const verticalRadius = vertical.length >> 1;
    let horizontalSum = 0;
    for (let index = 0; index < horizontal.length; index++) {
      horizontalSum += horizontal[index] as number;
    }

    const data = source.data;
    const offset = source.offset ?? 0;
    const rowStride = source.rowStride ?? width * channels;
    const pixelStride = source.pixelStride ?? channels;
    const channelStride = source.channelStride ?? 1;
    const direct = data !== undefined;
    const readSource = (x: number, y: number, channel: number): number => {
      if (!direct) {
        return readRasterValue(source, x, y, channel);
      }
      const value = data[
        offset + y * rowStride + x * pixelStride + channel * channelStride
      ] as number;
      if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new TypeError(`raster value at (${x}, ${y}) must be finite`);
      }
      return value;
    };

    const intermediate = new Float64Array(width * height * channels);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        for (let channel = 0; channel < channels; channel++) {
          let sum = 0;
          for (let k = 0; k < horizontal.length; k++) {
            const sx = x + k - horizontalRadius;
            const tap = horizontal[k] as number;
            if (sx < 0 || sx >= width) {
              if (border === "constant") {
                sum += borderValue * tap;
              } else {
                const rx = resolveBorderIndex(sx, width, border);
                sum += readSource(rx, y, channel) * tap;
              }
            } else {
              sum += readSource(sx, y, channel) * tap;
            }
          }
          intermediate[(y * width + x) * channels + channel] = sum;
        }
      }
    }

    let output: Raster;
    if (options.out !== undefined) {
      assertRasterShape(options.out, width, height, channels, "out");
      output = options.out;
    } else {
      const outputType: PixelType =
        options.type === undefined ? "float32" : options.type;
      output = new Raster({
        width,
        height,
        channels,
        type: outputType,
      });
    }

    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        for (let channel = 0; channel < channels; channel++) {
          let sum = 0;
          for (let k = 0; k < vertical.length; k++) {
            const sy = y + k - verticalRadius;
            const tap = vertical[k] as number;
            if (sy < 0 || sy >= height) {
              if (border === "constant") {
                sum += borderValue * horizontalSum * tap;
              } else {
                const ry = resolveBorderIndex(sy, height, border);
                sum +=
                  (intermediate[(ry * width + x) * channels + channel] as number) *
                  tap;
              }
            } else {
              sum +=
                (intermediate[(sy * width + x) * channels + channel] as number) *
                tap;
            }
          }
          output.set(x, y, sum, channel);
        }
      }
    }
    return output;
  }

  validate(): true | string {
    if (!(this.horizontal instanceof Float64Array)) {
      return "horizontal must be a Float64Array";
    }
    if (!(this.vertical instanceof Float64Array)) {
      return "vertical must be a Float64Array";
    }
    if (this.horizontal.length < 1 || this.horizontal.length % 2 === 0) {
      return "horizontal must have positive odd length";
    }
    if (this.vertical.length < 1 || this.vertical.length % 2 === 0) {
      return "vertical must have positive odd length";
    }
    for (let index = 0; index < this.horizontal.length; index++) {
      if (!Number.isFinite(this.horizontal[index] as number)) {
        return `horizontal[${index}] is not finite`;
      }
    }
    for (let index = 0; index < this.vertical.length; index++) {
      if (!Number.isFinite(this.vertical[index] as number)) {
        return `vertical[${index}] is not finite`;
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("SeparableKernel", {
      horizontal: Array.from(this.horizontal),
      vertical: Array.from(this.vertical),
    });
  }

  static deserialize(json: unknown): SeparableKernel {
    const record = parseSerialized(json, "SeparableKernel");
    const horizontalRecord = readArray(record, "horizontal");
    const verticalRecord = readArray(record, "vertical");
    const horizontal = new Array<number>(horizontalRecord.length);
    for (let index = 0; index < horizontalRecord.length; index++) {
      horizontal[index] = readNumberValue(
        horizontalRecord[index],
        `horizontal[${index}]`,
      );
    }
    const vertical = new Array<number>(verticalRecord.length);
    for (let index = 0; index < verticalRecord.length; index++) {
      vertical[index] = readNumberValue(verticalRecord[index], `vertical[${index}]`);
    }
    if (horizontal.length === 0 || vertical.length === 0) {
      throw new TypeError("serialized kernel is empty");
    }
    if (horizontal.length % 2 === 0 || vertical.length % 2 === 0) {
      throw new TypeError("serialized kernel lengths must be odd");
    }
    const kernel = new SeparableKernel(horizontal, vertical);
    if (kernel.validate() !== true) {
      throw new TypeError("serialized separable kernel is malformed");
    }
    return kernel;
  }
}
