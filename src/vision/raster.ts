import {
  RasterBuffer,
  allocatePixelArray,
  assertNonNegativeInteger,
  assertPixelType,
  assertPositiveInteger,
  checkStoredValue,
  resolveBorderMode,
  type BorderMode,
  type BorderOptions,
  type Interpolation,
  type PixelArray,
  type PixelType,
} from "../core/raster.ts";

export interface RasterOptions extends BorderOptions {
  width: number;
  height: number;
  channels?: number;
  type?: PixelType;
  data?: ArrayLike<number> | PixelArray;
  copy?: boolean;
}

interface RasterLayout {
  offset: number;
  rowStride: number;
  pixelStride: number;
  channelStride: number;
}

interface InternalRasterInfo extends RasterLayout {
  border: BorderMode;
  borderValue: number;
}

interface PreparedRaster {
  width: number;
  height: number;
  channels: number;
  type: PixelType;
  data: PixelArray | undefined;
  layout: RasterLayout | undefined;
  border: BorderMode;
  borderValue: number;
}

const PIXEL_ARRAY_CONSTRUCTORS: Record<PixelType, new (length: number) => PixelArray> = {
  uint8: Uint8Array,
  uint16: Uint16Array,
  int16: Int16Array,
  int32: Int32Array,
  float32: Float32Array,
  float64: Float64Array,
};

function assertOptions(options: unknown): RasterOptions {
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("options must be an object");
  }
  return options as RasterOptions;
}

function assertBorderValue(value: unknown): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError("borderValue must be a finite number");
  }
  return value;
}

function preparePublic(options: RasterOptions): PreparedRaster {
  const width = assertPositiveInteger(options.width, "width");
  const height = assertPositiveInteger(options.height, "height");
  const channels = options.channels === undefined ? 1 : options.channels;
  assertPositiveInteger(channels, "channels");
  if (channels > 4096) {
    throw new RangeError("channels must be at most 4096");
  }
  const type = assertPixelType(options.type === undefined ? "float32" : options.type);
  const border = resolveBorderMode(options.border);
  const borderValue =
    options.borderValue === undefined ? 0 : assertBorderValue(options.borderValue);
  const copy = options.copy === undefined ? true : options.copy;
  if (typeof copy !== "boolean") {
    throw new TypeError("copy must be a boolean");
  }
  const required = width * height * channels;
  if (!Number.isSafeInteger(required)) {
    throw new RangeError("raster dimensions are too large");
  }
  if (options.data === undefined) {
    return {
      width,
      height,
      channels,
      type,
      data: undefined,
      layout: undefined,
      border,
      borderValue,
    };
  }
  const source = options.data;
  if (
    source === null ||
    (typeof source !== "object" && typeof source !== "function") ||
    typeof (source as { length?: unknown }).length !== "number"
  ) {
    throw new TypeError("data must be an array-like of numbers");
  }
  const length = (source as { length: number }).length;
  if (!Number.isInteger(length) || length < 0) {
    throw new TypeError("data length must be a non-negative integer");
  }
  if (length !== required) {
    throw new RangeError(`data must have length ${required}`);
  }
  let data: PixelArray;
  if (copy === false) {
    if (!ArrayBuffer.isView(source)) {
      throw new TypeError("data must be a typed array when copy is false");
    }
    const expected = PIXEL_ARRAY_CONSTRUCTORS[type];
    if (!(source instanceof expected)) {
      throw new TypeError(`data must be a ${expected.name} for type ${type}`);
    }
    data = source as PixelArray;
    for (let index = 0; index < length; index++) {
      checkStoredValue(type, data[index] as number, `data[${index}]`);
    }
  } else {
    data = allocatePixelArray(type, length);
    for (let index = 0; index < length; index++) {
      const value = (source as ArrayLike<number>)[index] as number;
      checkStoredValue(type, value, `data[${index}]`);
      data[index] = value;
    }
  }
  return {
    width,
    height,
    channels,
    type,
    data,
    layout: undefined,
    border,
    borderValue,
  };
}

function prepareInternal(
  options: RasterOptions,
  info: InternalRasterInfo,
): PreparedRaster {
  const channels = options.channels === undefined ? 1 : options.channels;
  const type = options.type === undefined ? "float32" : options.type;
  const data = options.data as PixelArray;
  return {
    width: options.width,
    height: options.height,
    channels,
    type,
    data,
    layout: {
      offset: info.offset,
      rowStride: info.rowStride,
      pixelStride: info.pixelStride,
      channelStride: info.channelStride,
    },
    border: info.border,
    borderValue: info.borderValue,
  };
}

function wrapRaster(
  buffer: RasterBuffer,
  border: BorderMode,
  borderValue: number,
): Raster {
  if (buffer instanceof Raster) {
    return buffer;
  }
  const info: InternalRasterInfo = {
    offset: buffer.offset,
    rowStride: buffer.rowStride,
    pixelStride: buffer.pixelStride,
    channelStride: buffer.channelStride,
    border,
    borderValue,
  };
  const options: RasterOptions = {
    width: buffer.width,
    height: buffer.height,
    channels: buffer.channels,
    type: buffer.type,
    data: buffer.data,
    copy: false,
  };
  const InternalRaster = Raster as unknown as new (
    options: RasterOptions,
    info: InternalRasterInfo,
  ) => Raster;
  return new InternalRaster(options, info);
}

export class Raster extends RasterBuffer {
  readonly border: BorderMode;
  readonly borderValue: number;

  constructor(options: RasterOptions);
  constructor(options: RasterOptions, internal?: InternalRasterInfo) {
    const resolved = assertOptions(options);
    const prepared =
      internal === undefined
        ? preparePublic(resolved)
        : prepareInternal(resolved, internal);
    super(
      prepared.width,
      prepared.height,
      prepared.channels,
      prepared.type,
      prepared.data,
      prepared.layout,
    );
    this.border = prepared.border;
    this.borderValue = prepared.borderValue;
  }

  static override from(
    width: number,
    height: number,
    data: ArrayLike<number>,
    options: Omit<RasterOptions, "width" | "height" | "data"> = {},
  ): Raster {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    return new Raster({ ...options, width, height, data });
  }

  static override zeros(
    width: number,
    height: number,
    options: { channels?: number; type?: PixelType } = {},
  ): Raster {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    return new Raster({
      width,
      height,
      channels: options.channels,
      type: options.type,
    });
  }

  private _borderOptions(options: BorderOptions | undefined): BorderOptions {
    if (
      options !== undefined &&
      (options === null || typeof options !== "object" || Array.isArray(options))
    ) {
      throw new TypeError("options must be an object");
    }
    const border = options?.border;
    const borderValue = options?.borderValue;
    if (borderValue !== undefined) {
      assertBorderValue(borderValue);
    }
    return {
      border: border === undefined ? this.border : resolveBorderMode(border),
      borderValue: borderValue === undefined ? this.borderValue : borderValue,
    };
  }

  override at(
    x: number,
    y: number,
    channel = 0,
    options: BorderOptions = {},
  ): number {
    return super.at(x, y, channel, this._borderOptions(options));
  }

  override sample(
    x: number,
    y: number,
    channel = 0,
    options: BorderOptions & { interpolation?: Interpolation } = {},
  ): number {
    if (
      options !== undefined &&
      (options === null || typeof options !== "object" || Array.isArray(options))
    ) {
      throw new TypeError("options must be an object");
    }
    const merged = this._borderOptions(options);
    return super.sample(x, y, channel, {
      border: merged.border,
      borderValue: merged.borderValue,
      interpolation: options?.interpolation,
    });
  }

  override view(x: number, y: number, width: number, height: number): Raster {
    assertNonNegativeInteger(x, "x");
    assertNonNegativeInteger(y, "y");
    return wrapRaster(super.view(x, y, width, height), this.border, this.borderValue);
  }

  override channel(channel: number): Raster {
    assertNonNegativeInteger(channel, "channel");
    return wrapRaster(super.channel(channel), this.border, this.borderValue);
  }

  override clone(): Raster {
    return wrapRaster(super.clone(), this.border, this.borderValue);
  }

  override convert(
    type: PixelType,
    options: { scale?: number; shift?: number } = {},
  ): Raster {
    return wrapRaster(super.convert(type, options), this.border, this.borderValue);
  }

  override toGray(weights?: readonly number[]): Raster {
    return wrapRaster(super.toGray(weights), this.border, this.borderValue);
  }

  override resize(
    width: number,
    height: number,
    options: BorderOptions & { interpolation?: Interpolation | "area" } = {},
  ): Raster {
    return wrapRaster(
      super.resize(width, height, options),
      this.border,
      this.borderValue,
    );
  }

  override downsample2(): Raster {
    return wrapRaster(super.downsample2(), this.border, this.borderValue);
  }

  override upsample2(
    options: { interpolation?: Interpolation } = {},
  ): Raster {
    return wrapRaster(super.upsample2(options), this.border, this.borderValue);
  }

  static override deserialize(json: unknown): Raster {
    return wrapRaster(RasterBuffer.deserialize(json), "reflect101", 0);
  }
}
