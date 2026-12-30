import { parseSerialized, readArray, readInteger, readString, serializeRecord } from "./serialization.ts";

export type PixelType =
  | "uint8"
  | "uint16"
  | "int16"
  | "int32"
  | "float32"
  | "float64";

export type PixelArray =
  | Uint8Array
  | Uint16Array
  | Int16Array
  | Int32Array
  | Float32Array
  | Float64Array;

export type BorderMode =
  | "constant"
  | "clamp"
  | "reflect"
  | "reflect101"
  | "wrap";

export interface BorderOptions {
  border?: BorderMode;
  borderValue?: number;
}

export type Interpolation = "nearest" | "bilinear" | "bicubic";

export interface RasterLike {
  readonly width: number;
  readonly height: number;
  readonly channels?: number;
  readonly type?: string;
  readonly data?: ArrayLike<number>;
  readonly offset?: number;
  readonly rowStride?: number;
  readonly pixelStride?: number;
  readonly channelStride?: number;
  get?(x: number, y: number, channel?: number): number;
  set?(x: number, y: number, value: number, channel?: number): unknown;
  at?(x: number, y: number, channel?: number, options?: BorderOptions): number;
  index?(x: number, y: number, channel?: number): number;
  clone?(): RasterLike;
  channel?(channel: number): RasterLike;
}

export interface RasterOutput {
  readonly width: number;
  readonly height: number;
  readonly channels: number;
  readonly type: string;
  readonly data: ArrayLike<number>;
  readonly offset: number;
  readonly rowStride: number;
  readonly pixelStride: number;
  readonly channelStride: number;
  index(x: number, y: number, channel?: number): number;
  get(x: number, y: number, channel?: number): number;
  set(x: number, y: number, value: number, channel?: number): unknown;
  at(x: number, y: number, channel?: number, options?: BorderOptions): number;
  sample(
    x: number,
    y: number,
    channel?: number,
    options?: BorderOptions & { interpolation?: Interpolation },
  ): number;
  view(x: number, y: number, width: number, height: number): RasterOutput;
  channel(channel: number): RasterOutput;
  isContiguous(): boolean;
  clone(): RasterOutput;
  convert(type: PixelType, options?: { scale?: number; shift?: number }): RasterOutput;
  toGray(weights?: readonly number[]): RasterOutput;
  fill(value: number, channel?: number): unknown;
  copyFrom(source: RasterLike): unknown;
  resize(
    width: number,
    height: number,
    options?: BorderOptions & { interpolation?: Interpolation | "area" },
  ): RasterOutput;
  downsample2(): RasterOutput;
  upsample2(options?: { interpolation?: Interpolation }): RasterOutput;
  validate(): true | string;
  serialize(): string;
}

const PIXEL_TYPES: readonly PixelType[] = [
  "uint8",
  "uint16",
  "int16",
  "int32",
  "float32",
  "float64",
];

const BORDER_MODES: readonly BorderMode[] = [
  "constant",
  "clamp",
  "reflect",
  "reflect101",
  "wrap",
];

export const TYPE_RANGES: Record<string, readonly [number, number]> = {
  uint8: [0, 255],
  uint16: [0, 65535],
  int16: [-32768, 32767],
  int32: [-2147483648, 2147483647],
};

export function assertPositiveInteger(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < 1) {
    throw new RangeError(`${name} must be positive`);
  }
  return value;
}

export function assertNonNegativeInteger(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return value;
}

export function assertPixelType(value: unknown): PixelType {
  if (typeof value !== "string" || !PIXEL_TYPES.includes(value as PixelType)) {
    throw new TypeError("pixel type is invalid");
  }
  return value as PixelType;
}

export function resolveBorderMode(value: unknown): BorderMode {
  if (value === undefined) {
    return "reflect101";
  }
  if (typeof value !== "string" || !BORDER_MODES.includes(value as BorderMode)) {
    throw new TypeError("border mode is invalid");
  }
  return value as BorderMode;
}

export function resolveBorderIndex(
  index: number,
  size: number,
  mode: BorderMode,
): number {
  if (size <= 1) {
    return 0;
  }
  if (mode === "clamp") {
    if (index < 0) {
      return 0;
    }
    return index >= size ? size - 1 : index;
  }
  if (mode === "wrap") {
    return ((index % size) + size) % size;
  }
  if (mode === "reflect") {
    const period = 2 * size;
    let value = index % period;
    if (value < 0) {
      value += period;
    }
    return value < size ? value : period - 1 - value;
  }
  const period = 2 * size - 2;
  let value = index % period;
  if (value < 0) {
    value += period;
  }
  return value < size ? value : period - value;
}

export function allocatePixelArray(type: PixelType, length: number): PixelArray {
  switch (type) {
    case "uint8":
      return new Uint8Array(length);
    case "uint16":
      return new Uint16Array(length);
    case "int16":
      return new Int16Array(length);
    case "int32":
      return new Int32Array(length);
    case "float32":
      return new Float32Array(length);
    case "float64":
      return new Float64Array(length);
  }
}

export function isIntegerType(type: PixelType): boolean {
  return type !== "float32" && type !== "float64";
}

export function checkStoredValue(type: PixelType, value: number, name: string): void {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  const range = TYPE_RANGES[type];
  if (range === undefined) {
    return;
  }
  if (!Number.isInteger(value)) {
    throw new RangeError(`${name} must be an integer for ${type}`);
  }
  if (value < range[0] || value > range[1]) {
    throw new RangeError(`${name} is outside the ${type} range`);
  }
}

export function roundHalfToEven(value: number): number {
  const floor = Math.floor(value);
  const difference = value - floor;
  if (difference > 0.5) {
    return floor + 1;
  }
  if (difference < 0.5) {
    return floor;
  }
  return floor % 2 === 0 ? floor : floor + 1;
}

function cubicWeight(distance: number): number {
  const a = -0.5;
  const d = Math.abs(distance);
  if (d <= 1) {
    return (a + 2) * d * d * d - (a + 3) * d * d + 1;
  }
  if (d < 2) {
    return a * d * d * d - 5 * a * d * d + 8 * a * d - 4 * a;
  }
  return 0;
}

export class RasterBuffer implements RasterOutput {
  readonly width: number;
  readonly height: number;
  readonly channels: number;
  readonly type: PixelType;
  readonly data: PixelArray;
  readonly offset: number;
  readonly rowStride: number;
  readonly pixelStride: number;
  readonly channelStride: number;

  constructor(
    width: number,
    height: number,
    channels = 1,
    type: PixelType = "float32",
    data?: PixelArray,
    layout?: {
      offset: number;
      rowStride: number;
      pixelStride: number;
      channelStride: number;
    },
  ) {
    this.width = assertPositiveInteger(width, "width");
    this.height = assertPositiveInteger(height, "height");
    this.channels = assertPositiveInteger(channels, "channels");
    if (this.channels > 4096) {
      throw new RangeError("channels must be at most 4096");
    }
    this.type = assertPixelType(type);
    const length = this.width * this.height * this.channels;
    if (data === undefined) {
      this.data = allocatePixelArray(this.type, length);
      this.offset = 0;
      this.rowStride = this.width * this.channels;
      this.pixelStride = this.channels;
      this.channelStride = 1;
    } else {
      if (!ArrayBuffer.isView(data)) {
        throw new TypeError("data must be a typed array");
      }
      this.data = data;
      if (layout === undefined) {
        this.offset = 0;
        this.rowStride = this.width * this.channels;
        this.pixelStride = this.channels;
        this.channelStride = 1;
      } else {
        this.offset = layout.offset;
        this.rowStride = layout.rowStride;
        this.pixelStride = layout.pixelStride;
        this.channelStride = layout.channelStride;
      }
    }
  }

  static from(
    width: number,
    height: number,
    values: ArrayLike<number>,
    options: { channels?: number; type?: PixelType } = {},
  ): RasterBuffer {
    const channels = options.channels ?? 1;
    const type = options.type ?? "float32";
    const raster = new RasterBuffer(width, height, channels, type);
    const length = width * height * channels;
    if (values.length !== length) {
      throw new RangeError(`values must have length ${length}`);
    }
    for (let index = 0; index < length; index++) {
      const value = values[index] as number;
      checkStoredValue(type, value, `values[${index}]`);
      raster.data[index] = value;
    }
    return raster;
  }

  static zeros(
    width: number,
    height: number,
    options: { channels?: number; type?: PixelType } = {},
  ): RasterBuffer {
    return new RasterBuffer(
      width,
      height,
      options.channels ?? 1,
      options.type ?? "float32",
    );
  }

  index(x: number, y: number, channel = 0): number {
    assertNonNegativeInteger(x, "x");
    assertNonNegativeInteger(y, "y");
    assertNonNegativeInteger(channel, "channel");
    if (x >= this.width || y >= this.height || channel >= this.channels) {
      throw new RangeError("coordinate is out of range");
    }
    return (
      this.offset +
      y * this.rowStride +
      x * this.pixelStride +
      channel * this.channelStride
    );
  }

  get(x: number, y: number, channel = 0): number {
    return this.data[this.index(x, y, channel)] as number;
  }

  set(x: number, y: number, value: number, channel = 0): this {
    const position = this.index(x, y, channel);
    checkStoredValue(this.type, value, "value");
    this.data[position] = value;
    return this;
  }

  private atPixel(x: number, y: number, channel: number, options: BorderOptions): number {
    const mode = resolveBorderMode(options.border);
    if (mode === "constant") {
      if (x < 0 || x >= this.width || y < 0 || y >= this.height) {
        return options.borderValue ?? 0;
      }
      return this.get(x, y, channel);
    }
    const rx = resolveBorderIndex(x, this.width, mode);
    const ry = resolveBorderIndex(y, this.height, mode);
    return this.get(rx, ry, channel);
  }

  at(x: number, y: number, channel = 0, options: BorderOptions = {}): number {
    if (typeof x !== "number" || !Number.isInteger(x)) {
      throw new TypeError("x must be an integer");
    }
    if (typeof y !== "number" || !Number.isInteger(y)) {
      throw new TypeError("y must be an integer");
    }
    assertNonNegativeInteger(channel, "channel");
    if (channel >= this.channels) {
      throw new RangeError("channel is out of range");
    }
    return this.atPixel(x, y, channel, options);
  }

  sample(
    x: number,
    y: number,
    channel = 0,
    options: BorderOptions & { interpolation?: Interpolation } = {},
  ): number {
    if (typeof x !== "number" || !Number.isFinite(x)) {
      throw new TypeError("x must be a finite number");
    }
    if (typeof y !== "number" || !Number.isFinite(y)) {
      throw new TypeError("y must be a finite number");
    }
    assertNonNegativeInteger(channel, "channel");
    if (channel >= this.channels) {
      throw new RangeError("channel is out of range");
    }
    const interpolation = options.interpolation ?? "bilinear";
    if (
      interpolation !== "nearest" &&
      interpolation !== "bilinear" &&
      interpolation !== "bicubic"
    ) {
      throw new TypeError("interpolation is invalid");
    }
    if (interpolation === "nearest") {
      return this.atPixel(Math.floor(x + 0.5), Math.floor(y + 0.5), channel, options);
    }
    if (interpolation === "bilinear") {
      const x0 = Math.floor(x);
      const y0 = Math.floor(y);
      const fx = x - x0;
      const fy = y - y0;
      const v00 = this.atPixel(x0, y0, channel, options);
      const v10 = this.atPixel(x0 + 1, y0, channel, options);
      const v01 = this.atPixel(x0, y0 + 1, channel, options);
      const v11 = this.atPixel(x0 + 1, y0 + 1, channel, options);
      return (
        v00 * (1 - fx) * (1 - fy) +
        v10 * fx * (1 - fy) +
        v01 * (1 - fx) * fy +
        v11 * fx * fy
      );
    }
    const baseX = Math.floor(x);
    const baseY = Math.floor(y);
    let result = 0;
    for (let j = -1; j <= 2; j++) {
      const wy = cubicWeight(y - (baseY + j));
      for (let i = -1; i <= 2; i++) {
        const wx = cubicWeight(x - (baseX + i));
        result += this.atPixel(baseX + i, baseY + j, channel, options) * wx * wy;
      }
    }
    return result;
  }

  view(x: number, y: number, width: number, height: number): RasterBuffer {
    assertNonNegativeInteger(x, "x");
    assertNonNegativeInteger(y, "y");
    const w = assertPositiveInteger(width, "width");
    const h = assertPositiveInteger(height, "height");
    if (x + w > this.width || y + h > this.height) {
      throw new RangeError("view is outside the raster");
    }
    return new RasterBuffer(w, h, this.channels, this.type, this.data, {
      offset: this.offset + y * this.rowStride + x * this.pixelStride,
      rowStride: this.rowStride,
      pixelStride: this.pixelStride,
      channelStride: this.channelStride,
    });
  }

  channel(channel: number): RasterBuffer {
    assertNonNegativeInteger(channel, "channel");
    if (channel >= this.channels) {
      throw new RangeError("channel is out of range");
    }
    return new RasterBuffer(this.width, this.height, 1, this.type, this.data, {
      offset: this.offset + channel * this.channelStride,
      rowStride: this.rowStride,
      pixelStride: this.pixelStride,
      channelStride: this.channelStride,
    });
  }

  isContiguous(): boolean {
    return (
      this.channelStride === 1 &&
      this.pixelStride === this.channels &&
      this.rowStride === this.width * this.channels
    );
  }

  clone(): RasterBuffer {
    const result = new RasterBuffer(this.width, this.height, this.channels, this.type);
    for (let y = 0; y < this.height; y++) {
      for (let x = 0; x < this.width; x++) {
        for (let c = 0; c < this.channels; c++) {
          result.data[result.index(x, y, c)] = this.get(x, y, c);
        }
      }
    }
    return result;
  }

  convert(
    type: PixelType,
    options: { scale?: number; shift?: number } = {},
  ): RasterBuffer {
    const targetType = assertPixelType(type);
    const scale = options.scale ?? 1;
    const shift = options.shift ?? 0;
    if (typeof scale !== "number" || !Number.isFinite(scale)) {
      throw new TypeError("scale must be a finite number");
    }
    if (typeof shift !== "number" || !Number.isFinite(shift)) {
      throw new TypeError("shift must be a finite number");
    }
    const result = new RasterBuffer(this.width, this.height, this.channels, targetType);
    const range = TYPE_RANGES[targetType];
    for (let y = 0; y < this.height; y++) {
      for (let x = 0; x < this.width; x++) {
        for (let c = 0; c < this.channels; c++) {
          let value = this.get(x, y, c) * scale + shift;
          if (range !== undefined) {
            value = Math.min(range[1], Math.max(range[0], roundHalfToEven(value)));
          } else if (!Number.isFinite(value)) {
            throw new RangeError("converted value must be finite");
          }
          result.data[result.index(x, y, c)] = value;
        }
      }
    }
    return result;
  }

  toGray(weights?: readonly number[]): RasterBuffer {
    if (this.channels === 1) {
      return this.clone();
    }
    let resolved: number[];
    if (weights === undefined) {
      if (this.channels === 3) {
        resolved = [0.299, 0.587, 0.114];
      } else if (this.channels === 4) {
        resolved = [0.299, 0.587, 0.114, 0];
      } else {
        throw new RangeError("weights must be supplied for this channel count");
      }
    } else {
      if (weights.length !== this.channels) {
        throw new RangeError("weights length must match channels");
      }
      resolved = [];
      for (let c = 0; c < this.channels; c++) {
        const weight = weights[c] as number;
        if (typeof weight !== "number" || !Number.isFinite(weight)) {
          throw new TypeError("weights must be finite numbers");
        }
        resolved.push(weight);
      }
    }
    const result = new RasterBuffer(this.width, this.height, 1, "float32");
    for (let y = 0; y < this.height; y++) {
      for (let x = 0; x < this.width; x++) {
        let value = 0;
        for (let c = 0; c < this.channels; c++) {
          value += this.get(x, y, c) * (resolved[c] as number);
        }
        result.set(x, y, value);
      }
    }
    return result;
  }

  fill(value: number, channel?: number): this {
    checkStoredValue(this.type, value, "value");
    if (channel !== undefined) {
      assertNonNegativeInteger(channel, "channel");
      if (channel >= this.channels) {
        throw new RangeError("channel is out of range");
      }
      for (let y = 0; y < this.height; y++) {
        for (let x = 0; x < this.width; x++) {
          this.data[this.index(x, y, channel)] = value;
        }
      }
      return this;
    }
    for (let y = 0; y < this.height; y++) {
      for (let x = 0; x < this.width; x++) {
        for (let c = 0; c < this.channels; c++) {
          this.data[this.index(x, y, c)] = value;
        }
      }
    }
    return this;
  }

  copyFrom(source: RasterLike): this {
    if (source.width !== this.width || source.height !== this.height) {
      throw new RangeError("raster shapes must match");
    }
    const sourceChannels = rasterChannels(source);
    if (sourceChannels !== this.channels) {
      throw new RangeError("raster channel counts must match");
    }
    for (let y = 0; y < this.height; y++) {
      for (let x = 0; x < this.width; x++) {
        for (let c = 0; c < this.channels; c++) {
          this.set(x, y, readRasterValue(source, x, y, c), c);
        }
      }
    }
    return this;
  }

  resize(
    width: number,
    height: number,
    options: BorderOptions & { interpolation?: Interpolation | "area" } = {},
  ): RasterBuffer {
    const targetWidth = assertPositiveInteger(width, "width");
    const targetHeight = assertPositiveInteger(height, "height");
    const interpolation = options.interpolation ?? "bilinear";
    if (interpolation === "area") {
      if (targetWidth > this.width || targetHeight > this.height) {
        throw new RangeError("area interpolation is only valid when downsizing");
      }
      const result = new RasterBuffer(targetWidth, targetHeight, this.channels, "float32");
      const scaleX = this.width / targetWidth;
      const scaleY = this.height / targetHeight;
      for (let ty = 0; ty < targetHeight; ty++) {
        const yStart = ty * scaleY;
        const yEnd = (ty + 1) * scaleY;
        for (let tx = 0; tx < targetWidth; tx++) {
          const xStart = tx * scaleX;
          const xEnd = (tx + 1) * scaleX;
          for (let c = 0; c < this.channels; c++) {
            let sum = 0;
            let weightSum = 0;
            for (let sy = Math.floor(yStart); sy < Math.ceil(yEnd); sy++) {
              const wy = Math.min(sy + 1, yEnd) - Math.max(sy, yStart);
              if (wy <= 0) {
                continue;
              }
              for (let sx = Math.floor(xStart); sx < Math.ceil(xEnd); sx++) {
                const wx = Math.min(sx + 1, xEnd) - Math.max(sx, xStart);
                if (wx <= 0) {
                  continue;
                }
                const weight = wx * wy;
                sum += this.get(sx, sy, c) * weight;
                weightSum += weight;
              }
            }
            result.set(tx, ty, sum / weightSum, c);
          }
        }
      }
      return result;
    }
    const result = new RasterBuffer(targetWidth, targetHeight, this.channels, this.type);
    const scaleX = this.width / targetWidth;
    const scaleY = this.height / targetHeight;
    for (let ty = 0; ty < targetHeight; ty++) {
      const sy = (ty + 0.5) * scaleY - 0.5;
      for (let tx = 0; tx < targetWidth; tx++) {
        const sx = (tx + 0.5) * scaleX - 0.5;
        for (let c = 0; c < this.channels; c++) {
          const value = this.sample(sx, sy, c, {
            border: options.border,
            borderValue: options.borderValue,
            interpolation,
          });
          if (isIntegerType(this.type)) {
            result.data[result.index(tx, ty, c)] = Math.min(
              TYPE_RANGES[this.type]![1],
              Math.max(TYPE_RANGES[this.type]![0], roundHalfToEven(value)),
            );
          } else {
            result.data[result.index(tx, ty, c)] = value;
          }
        }
      }
    }
    return result;
  }

  downsample2(): RasterBuffer {
    const result = new RasterBuffer(
      Math.ceil(this.width / 2),
      Math.ceil(this.height / 2),
      this.channels,
      this.type,
    );
    for (let y = 0; y < result.height; y++) {
      for (let x = 0; x < result.width; x++) {
        for (let c = 0; c < this.channels; c++) {
          result.data[result.index(x, y, c)] = this.get(x * 2, y * 2, c);
        }
      }
    }
    return result;
  }

  upsample2(options: { interpolation?: Interpolation } = {}): RasterBuffer {
    const interpolation = options.interpolation ?? "nearest";
    const result = new RasterBuffer(
      this.width * 2,
      this.height * 2,
      this.channels,
      "float32",
    );
    for (let y = 0; y < result.height; y++) {
      const sy = (y + 0.5) / 2 - 0.5;
      for (let x = 0; x < result.width; x++) {
        const sx = (x + 0.5) / 2 - 0.5;
        for (let c = 0; c < this.channels; c++) {
          result.set(x, y, this.sample(sx, sy, c, { interpolation }), c);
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
    if (!Number.isInteger(this.channels) || this.channels < 1 || this.channels > 4096) {
      return "channels must be between 1 and 4096";
    }
    if (!PIXEL_TYPES.includes(this.type)) {
      return "type is invalid";
    }
    if (
      !Number.isInteger(this.offset) ||
      !Number.isInteger(this.rowStride) ||
      !Number.isInteger(this.pixelStride) ||
      !Number.isInteger(this.channelStride) ||
      this.offset < 0 ||
      this.rowStride < 1 ||
      this.pixelStride < 1 ||
      this.channelStride < 1
    ) {
      return "layout fields must be non-negative or positive integers";
    }
    const maximum =
      this.offset +
      (this.height - 1) * this.rowStride +
      (this.width - 1) * this.pixelStride +
      (this.channels - 1) * this.channelStride;
    if (maximum >= this.data.length) {
      return "layout addresses elements beyond the backing array";
    }
    if (!isIntegerType(this.type)) {
      for (let y = 0; y < this.height; y++) {
        for (let x = 0; x < this.width; x++) {
          for (let c = 0; c < this.channels; c++) {
            if (!Number.isFinite(this.get(x, y, c))) {
              return `value at (${x}, ${y}) is not finite`;
            }
          }
        }
      }
    }
    return true;
  }

  serialize(): string {
    const values: number[] = [];
    for (let y = 0; y < this.height; y++) {
      for (let x = 0; x < this.width; x++) {
        for (let c = 0; c < this.channels; c++) {
          values.push(this.get(x, y, c));
        }
      }
    }
    return serializeRecord("Raster", {
      width: this.width,
      height: this.height,
      channels: this.channels,
      pixelType: this.type,
      values,
    });
  }

  static deserialize(json: unknown): RasterBuffer {
    const record = parseSerialized(json, "Raster");
    const width = readInteger(record, "width");
    const height = readInteger(record, "height");
    const channels = record.channels === undefined ? 1 : readInteger(record, "channels");
    const type = assertPixelType(readString(record, "pixelType"));
    const raw = readArray(record, "values");
    const expected = width * height * channels;
    if (raw.length !== expected) {
      throw new TypeError(`values must have length ${expected}`);
    }
    const raster = new RasterBuffer(width, height, channels, type);
    for (let index = 0; index < expected; index++) {
      const value = raw[index];
      checkStoredValue(type, value as number, `values[${index}]`);
      raster.data[index] = value as number;
    }
    return raster;
  }
}

export function rasterChannels(source: RasterLike): number {
  const channels = source.channels ?? 1;
  return assertPositiveInteger(channels, "channels");
}

export function rasterDimensions(source: RasterLike): {
  width: number;
  height: number;
  channels: number;
  type: string;
} {
  if (source === null || typeof source !== "object") {
    throw new TypeError("raster must be an object");
  }
  const width = assertPositiveInteger(source.width, "width");
  const height = assertPositiveInteger(source.height, "height");
  const channels = assertPositiveInteger(source.channels ?? 1, "channels");
  const type = source.type ?? "float32";
  if (typeof type !== "string") {
    throw new TypeError("raster type must be a string");
  }
  return { width, height, channels, type };
}

export function readRasterValue(
  source: RasterLike,
  x: number,
  y: number,
  channel = 0,
): number {
  if (typeof source.get === "function") {
    const value = source.get(x, y, channel);
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new TypeError(`raster value at (${x}, ${y}) must be finite`);
    }
    return value;
  }
  const { width, height, channels } = rasterDimensions(source);
  if (x < 0 || y < 0 || x >= width || y >= height || channel < 0 || channel >= channels) {
    throw new RangeError("coordinate is out of range");
  }
  const data = source.data;
  if (data === undefined) {
    throw new TypeError("raster must provide get() or data");
  }
  const offset = source.offset ?? 0;
  const rowStride = source.rowStride ?? width * channels;
  const pixelStride = source.pixelStride ?? channels;
  const channelStride = source.channelStride ?? 1;
  const index = offset + y * rowStride + x * pixelStride + channel * channelStride;
  const value = data[index];
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`raster value at (${x}, ${y}) must be finite`);
  }
  return value;
}

export function writeRasterValue(
  target: RasterLike,
  x: number,
  y: number,
  value: number,
  channel = 0,
): void {
  if (typeof target.set === "function") {
    target.set(x, y, value, channel);
    return;
  }
  const { width, height, channels } = rasterDimensions(target);
  if (x < 0 || y < 0 || x >= width || y >= height || channel < 0 || channel >= channels) {
    throw new RangeError("coordinate is out of range");
  }
  const data = target.data as PixelArray | undefined;
  if (data === undefined) {
    throw new TypeError("raster must provide set() or data");
  }
  const offset = target.offset ?? 0;
  const rowStride = target.rowStride ?? width * channels;
  const pixelStride = target.pixelStride ?? channels;
  const channelStride = target.channelStride ?? 1;
  data[offset + y * rowStride + x * pixelStride + channel * channelStride] = value;
}

export function readRasterChannel(
  source: RasterLike,
  channel = 0,
): { width: number; height: number; channels: number; values: Float64Array } {
  const { width, height, channels } = rasterDimensions(source);
  if (typeof channel !== "number" || !Number.isInteger(channel)) {
    throw new TypeError("channel must be an integer");
  }
  if (channel < 0 || channel >= channels) {
    throw new RangeError("channel is out of range");
  }
  const values = new Float64Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      values[y * width + x] = readRasterValue(source, x, y, channel);
    }
  }
  return { width, height, channels, values };
}

export function createLikeRaster(
  source: RasterLike,
  width: number,
  height: number,
  channels: number,
  type: PixelType,
): RasterOutput {
  const constructor = (source as { constructor?: unknown }).constructor as {
    zeros?: (w: number, h: number, options?: { channels?: number; type?: PixelType }) => RasterLike;
    from?: (
      w: number,
      h: number,
      data: ArrayLike<number>,
      options?: { channels?: number; type?: PixelType },
    ) => RasterLike;
  } | undefined;
  if (constructor && typeof constructor.zeros === "function") {
    try {
      const raster = constructor.zeros(width, height, { channels, type });
      if (
        raster !== null &&
        typeof raster === "object" &&
        raster.width === width &&
        raster.height === height &&
        (raster.channels ?? 1) === channels &&
        typeof raster.set === "function"
      ) {
        return raster as RasterOutput;
      }
    } catch {
      // Fall through to the internal buffer implementation.
    }
  }
  if (constructor && typeof constructor.from === "function" && type !== "float64") {
    try {
      const raster = constructor.from(
        width,
        height,
        new Float64Array(width * height * channels),
        { channels, type },
      );
      if (
        raster !== null &&
        typeof raster === "object" &&
        raster.width === width &&
        raster.height === height &&
        (raster.channels ?? 1) === channels &&
        typeof raster.set === "function"
      ) {
        return raster as RasterOutput;
      }
    } catch {
      // Fall through to the internal buffer implementation.
    }
  }
  return new RasterBuffer(width, height, channels, type);
}

export function createOutputRaster(
  source: RasterLike,
  width: number,
  height: number,
  channels: number,
  preferredType?: PixelType,
): RasterOutput {
  const { type } = rasterDimensions(source);
  let outputType: PixelType;
  if (preferredType !== undefined) {
    outputType = preferredType;
  } else if (type === "float64" || type === "int32") {
    outputType = "float64";
  } else if (
    type === "uint8" ||
    type === "uint16" ||
    type === "int16" ||
    type === "float32"
  ) {
    outputType = "float32";
  } else {
    outputType = "float64";
  }
  return createLikeRaster(source, width, height, channels, outputType);
}

export function assertRasterShape(
  raster: RasterLike,
  width: number,
  height: number,
  channels: number,
  name = "raster",
): void {
  const dimensions = rasterDimensions(raster);
  if (dimensions.width !== width || dimensions.height !== height) {
    throw new RangeError(`${name} shape must be ${width} x ${height}`);
  }
  if (dimensions.channels !== channels) {
    throw new RangeError(`${name} must have ${channels} channel(s)`);
  }
}
