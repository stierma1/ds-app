import {
  parseSerialized,
  readInteger,
  readString,
  serializeRecord,
} from "../core/index.ts";
import {
  createOutputRaster,
  rasterDimensions,
  readRasterChannel,
  writeRasterValue,
  type RasterLike,
  type RasterOutput,
} from "../core/raster.ts";
import { FFTPlan, nextPowerOfTwo } from "./fft.ts";
import { assertDimension, readFiniteArray } from "./support.ts";

export type FFTNormalization = "backward" | "ortho" | "forward";

export interface FFTPlan2DOptions {
  normalization?: FFTNormalization;
}

export interface FFTPlan2DOutput {
  real: Float64Array;
  imag: Float64Array;
}

function assertNormalization(value: unknown): FFTNormalization {
  if (value === undefined) {
    return "backward";
  }
  if (value !== "backward" && value !== "ortho" && value !== "forward") {
    throw new TypeError("normalization must be 'backward', 'ortho', or 'forward'");
  }
  return value;
}

function assertMode(value: unknown): "full" | "same" | "valid" {
  if (value === undefined) {
    return "full";
  }
  if (value !== "full" && value !== "same" && value !== "valid") {
    throw new TypeError("mode must be 'full', 'same', or 'valid'");
  }
  return value;
}

function cropAxis(
  imageSize: number,
  kernelSize: number,
  mode: "full" | "same" | "valid",
): { start: number; size: number } {
  if (mode === "full") {
    return { start: 0, size: imageSize + kernelSize - 1 };
  }
  if (mode === "same") {
    return { start: Math.floor((kernelSize - 1) / 2), size: imageSize };
  }
  return {
    start: kernelSize - 1,
    size: imageSize - kernelSize + 1,
  };
}

export class FFTPlan2D {
  readonly width: number;
  readonly height: number;
  readonly normalization: FFTNormalization;
  private readonly _rowPlan: FFTPlan;
  private readonly _columnPlan: FFTPlan;

  constructor(width: number, height: number, options: FFTPlan2DOptions = {}) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    this.width = assertDimension(width, "width");
    this.height = assertDimension(height, "height");
    if (!Number.isSafeInteger(this.width * this.height)) {
      throw new RangeError("plan dimensions are too large");
    }
    this.normalization = assertNormalization(options.normalization);
    this._rowPlan = new FFTPlan(this.width);
    this._columnPlan = new FFTPlan(this.height);
  }

  static forConvolution(image: RasterLike, kernel: RasterLike): FFTPlan2D {
    const imageDimensions = rasterDimensions(image);
    const kernelDimensions = rasterDimensions(kernel);
    const width = nextPowerOfTwo(
      imageDimensions.width + kernelDimensions.width - 1,
    );
    const height = nextPowerOfTwo(
      imageDimensions.height + kernelDimensions.height - 1,
    );
    return new FFTPlan2D(width, height);
  }

  private _forwardScale(): number {
    const count = this.width * this.height;
    if (count === 0) {
      return 0;
    }
    if (this.normalization === "backward") {
      return 1;
    }
    if (this.normalization === "ortho") {
      return 1 / Math.sqrt(count);
    }
    return 1 / count;
  }

  private _inverseScale(): number {
    const count = this.width * this.height;
    if (count === 0) {
      return 0;
    }
    if (this.normalization === "backward") {
      return 1 / count;
    }
    if (this.normalization === "ortho") {
      return 1 / Math.sqrt(count);
    }
    return 1;
  }

  private _rawForward(
    inputReal: Float64Array,
    inputImaginary: Float64Array,
  ): FFTPlan2DOutput {
    const width = this.width;
    const height = this.height;
    const count = width * height;
    if (count === 0) {
      return { real: new Float64Array(0), imag: new Float64Array(0) };
    }
    const middleReal = new Float64Array(count);
    const middleImaginary = new Float64Array(count);
    const rowReal = new Float64Array(width);
    const rowImaginary = new Float64Array(width);
    for (let y = 0; y < height; y++) {
      const rowStart = y * width;
      for (let x = 0; x < width; x++) {
        rowReal[x] = inputReal[rowStart + x] as number;
        rowImaginary[x] = inputImaginary[rowStart + x] as number;
      }
      const transformed = this._rowPlan.forwardSplit(rowReal, rowImaginary);
      for (let x = 0; x < width; x++) {
        middleReal[rowStart + x] = transformed.real[x] as number;
        middleImaginary[rowStart + x] = transformed.imaginary[x] as number;
      }
    }
    const outputReal = new Float64Array(count);
    const outputImaginary = new Float64Array(count);
    const columnReal = new Float64Array(height);
    const columnImaginary = new Float64Array(height);
    for (let x = 0; x < width; x++) {
      for (let y = 0; y < height; y++) {
        columnReal[y] = middleReal[y * width + x] as number;
        columnImaginary[y] = middleImaginary[y * width + x] as number;
      }
      const transformed = this._columnPlan.forwardSplit(
        columnReal,
        columnImaginary,
      );
      for (let y = 0; y < height; y++) {
        outputReal[y * width + x] = transformed.real[y] as number;
        outputImaginary[y * width + x] = transformed.imaginary[y] as number;
      }
    }
    return { real: outputReal, imag: outputImaginary };
  }

  private _rawInverse(
    inputReal: Float64Array,
    inputImaginary: Float64Array,
  ): FFTPlan2DOutput {
    const count = this.width * this.height;
    if (count === 0) {
      return { real: new Float64Array(0), imag: new Float64Array(0) };
    }
    const conjugatedImaginary = new Float64Array(count);
    for (let index = 0; index < count; index++) {
      conjugatedImaginary[index] = -(inputImaginary[index] as number);
    }
    const transformed = this._rawForward(inputReal, conjugatedImaginary);
    for (let index = 0; index < count; index++) {
      transformed.imag[index] = -(transformed.imag[index] as number);
    }
    return transformed;
  }

  private _readInput(
    real: ArrayLike<number>,
    imaginary: ArrayLike<number> | undefined,
    name: string,
  ): FFTPlan2DOutput {
    const count = this.width * this.height;
    const realValues = readFiniteArray(real, `${name}.real`, count);
    const imaginaryValues =
      imaginary === undefined
        ? new Float64Array(count)
        : readFiniteArray(imaginary, `${name}.imaginary`, count);
    return { real: realValues, imag: imaginaryValues };
  }

  private _writeOutput(
    result: FFTPlan2DOutput,
    out: FFTPlan2DOutput | undefined,
    name: string,
  ): FFTPlan2DOutput {
    if (out === undefined) {
      return result;
    }
    if (out === null || typeof out !== "object") {
      throw new TypeError(`${name} must be an object with real and imag arrays`);
    }
    const count = this.width * this.height;
    if (
      !(out.real instanceof Float64Array) ||
      !(out.imag instanceof Float64Array)
    ) {
      throw new TypeError(`${name}.real and ${name}.imag must be Float64Arrays`);
    }
    if (out.real.length !== count || out.imag.length !== count) {
      throw new RangeError(`${name} arrays must have length ${count}`);
    }
    out.real.set(result.real);
    out.imag.set(result.imag);
    return out;
  }

  private _scale(result: FFTPlan2DOutput, scale: number): FFTPlan2DOutput {
    if (scale !== 1) {
      for (let index = 0; index < result.real.length; index++) {
        result.real[index] = (result.real[index] as number) * scale;
        result.imag[index] = (result.imag[index] as number) * scale;
      }
    }
    return result;
  }

  forward(
    real: ArrayLike<number>,
    imag?: ArrayLike<number>,
    out?: FFTPlan2DOutput,
  ): FFTPlan2DOutput {
    const input = this._readInput(real, imag, "input");
    const result = this._scale(
      this._rawForward(input.real, input.imag),
      this._forwardScale(),
    );
    return this._writeOutput(result, out, "out");
  }

  inverse(
    real: ArrayLike<number>,
    imag: ArrayLike<number>,
    out?: FFTPlan2DOutput,
  ): FFTPlan2DOutput {
    const input = this._readInput(real, imag, "input");
    const result = this._scale(
      this._rawInverse(input.real, input.imag),
      this._inverseScale(),
    );
    return this._writeOutput(result, out, "out");
  }

  forwardRaster(
    source: RasterLike,
    channel = 0,
  ): FFTPlan2DOutput {
    const { width, height, values } = readRasterChannel(source, channel);
    if (width > this.width || height > this.height) {
      throw new RangeError("raster shape must not exceed the plan size");
    }
    const count = this.width * this.height;
    const real = new Float64Array(count);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        real[y * this.width + x] = values[y * width + x] as number;
      }
    }
    return this.forward(real);
  }

  private _convolveFull(
    imageValues: Float64Array,
    imageWidth: number,
    imageHeight: number,
    kernelValues: Float64Array,
    kernelWidth: number,
    kernelHeight: number,
    reverseKernel: boolean,
  ): FFTPlan2DOutput {
    const planWidth = this.width;
    const planHeight = this.height;
    const count = planWidth * planHeight;
    const imageReal = new Float64Array(count);
    const kernelReal = new Float64Array(count);
    for (let y = 0; y < imageHeight; y++) {
      for (let x = 0; x < imageWidth; x++) {
        imageReal[y * planWidth + x] = imageValues[y * imageWidth + x] as number;
      }
    }
    for (let y = 0; y < kernelHeight; y++) {
      for (let x = 0; x < kernelWidth; x++) {
        const sourceX = reverseKernel ? kernelWidth - 1 - x : x;
        const sourceY = reverseKernel ? kernelHeight - 1 - y : y;
        kernelReal[y * planWidth + x] = kernelValues[
          sourceY * kernelWidth + sourceX
        ] as number;
      }
    }
    const emptyImaginary = new Float64Array(count);
    const imageSpectrum = this._rawForward(imageReal, emptyImaginary);
    const kernelSpectrum = this._rawForward(kernelReal, emptyImaginary);
    const productReal = new Float64Array(count);
    const productImaginary = new Float64Array(count);
    for (let index = 0; index < count; index++) {
      const ar = imageSpectrum.real[index] as number;
      const ai = imageSpectrum.imag[index] as number;
      const br = kernelSpectrum.real[index] as number;
      const bi = kernelSpectrum.imag[index] as number;
      productReal[index] = ar * br - ai * bi;
      productImaginary[index] = ar * bi + ai * br;
    }
    const transformed = this._rawInverse(productReal, productImaginary);
    for (let index = 0; index < count; index++) {
      transformed.real[index] = (transformed.real[index] as number) / count;
      transformed.imag[index] = (transformed.imag[index] as number) / count;
    }
    return transformed;
  }

  private _assertConvolutionPlan(
    imageWidth: number,
    imageHeight: number,
    kernelWidth: number,
    kernelHeight: number,
  ): void {
    if (
      this.width < imageWidth + kernelWidth - 1 ||
      this.height < imageHeight + kernelHeight - 1
    ) {
      throw new RangeError(
        "plan size must be at least image + kernel - 1 in each dimension",
      );
    }
  }

  private _writeCropped(
    image: RasterLike,
    imageWidth: number,
    imageHeight: number,
    kernelWidth: number,
    kernelHeight: number,
    mode: "full" | "same" | "valid",
    values: Float64Array,
    planWidth: number,
  ): RasterOutput {
    const columns = cropAxis(imageWidth, kernelWidth, mode);
    const rows = cropAxis(imageHeight, kernelHeight, mode);
    if (columns.size < 1 || rows.size < 1) {
      throw new RangeError("valid convolution requires a kernel not larger than the image");
    }
    const output = createOutputRaster(
      image,
      columns.size,
      rows.size,
      1,
      "float64",
    );
    for (let y = 0; y < rows.size; y++) {
      const sourceRow = (rows.start + y) * planWidth;
      for (let x = 0; x < columns.size; x++) {
        const sourceX = columns.start + x;
        writeRasterValue(
          output,
          x,
          y,
          values[sourceRow + sourceX] as number,
        );
      }
    }
    return output;
  }

  convolve(
    image: RasterLike,
    kernel: RasterLike,
    options: { mode?: "full" | "same" | "valid"; channel?: number } = {},
  ): RasterOutput {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    const mode = assertMode(options.mode);
    const channel = options.channel ?? 0;
    const imageData = readRasterChannel(image, channel);
    const kernelData = readRasterChannel(kernel, 0);
    this._assertConvolutionPlan(
      imageData.width,
      imageData.height,
      kernelData.width,
      kernelData.height,
    );
    const transformed = this._convolveFull(
      imageData.values,
      imageData.width,
      imageData.height,
      kernelData.values,
      kernelData.width,
      kernelData.height,
      false,
    );
    return this._writeCropped(
      image,
      imageData.width,
      imageData.height,
      kernelData.width,
      kernelData.height,
      mode,
      transformed.real,
      this.width,
    );
  }

  private _correctedCorrelation(
    image: RasterLike,
    imageWidth: number,
    imageHeight: number,
    templateWidth: number,
    templateHeight: number,
    mode: "full" | "same" | "valid",
    rawCorrelation: Float64Array,
    imageValues: Float64Array,
    templateValues: Float64Array,
  ): RasterOutput {
    const columns = cropAxis(imageWidth, templateWidth, mode);
    const rows = cropAxis(imageHeight, templateHeight, mode);
    if (columns.size < 1 || rows.size < 1) {
      throw new RangeError("valid correlation requires a template not larger than the image");
    }
    const paddedWidth = imageWidth + 2 * (templateWidth - 1);
    const paddedHeight = imageHeight + 2 * (templateHeight - 1);
    const prefixStride = paddedWidth + 1;
    const sums = new Float64Array((paddedHeight + 1) * prefixStride);
    const sumSquares = new Float64Array((paddedHeight + 1) * prefixStride);
    for (let y = 0; y < imageHeight; y++) {
      for (let x = 0; x < imageWidth; x++) {
        const value = imageValues[y * imageWidth + x] as number;
        const position =
          (y + templateHeight - 1 + 1) * prefixStride + (x + templateWidth - 1 + 1);
        sums[position] = value;
        sumSquares[position] = value * value;
      }
    }
    for (let y = 1; y <= paddedHeight; y++) {
      let rowSum = 0;
      let rowSquareSum = 0;
      for (let x = 1; x <= paddedWidth; x++) {
        const position = y * prefixStride + x;
        rowSum += sums[position] as number;
        rowSquareSum += sumSquares[position] as number;
        sums[position] = rowSum + (sums[position - prefixStride] as number);
        sumSquares[position] =
          rowSquareSum + (sumSquares[position - prefixStride] as number);
      }
    }
    const boxSum = (table: Float64Array, x0: number, y0: number, x1: number, y1: number): number => {
      const a = (y1 + 1) * prefixStride + (x1 + 1);
      const b = y0 * prefixStride + (x1 + 1);
      const c = (y1 + 1) * prefixStride + x0;
      const d = y0 * prefixStride + x0;
      return (
        (table[a] as number) -
        (table[b] as number) -
        (table[c] as number) +
        (table[d] as number)
      );
    };
    const count = templateWidth * templateHeight;
    let templateSum = 0;
    let templateSquareSum = 0;
    for (let index = 0; index < templateValues.length; index++) {
      const value = templateValues[index] as number;
      templateSum += value;
      templateSquareSum += value * value;
    }
    const templateVariance = templateSquareSum - (templateSum * templateSum) / count;
    const output = createOutputRaster(
      image,
      columns.size,
      rows.size,
      1,
      "float64",
    );
    for (let y = 0; y < rows.size; y++) {
      const fullY = rows.start + y;
      for (let x = 0; x < columns.size; x++) {
        const fullX = columns.start + x;
        const correlation =
          rawCorrelation[fullY * this.width + fullX] as number;
        const localSum = boxSum(
          sums,
          fullX,
          fullY,
          fullX + templateWidth - 1,
          fullY + templateHeight - 1,
        );
        const localSquareSum = boxSum(
          sumSquares,
          fullX,
          fullY,
          fullX + templateWidth - 1,
          fullY + templateHeight - 1,
        );
        const localVariance = localSquareSum - (localSum * localSum) / count;
        const covariance = correlation - (localSum * templateSum) / count;
        const denominator = Math.sqrt(
          Math.max(0, localVariance) * Math.max(0, templateVariance),
        );
        let normalized = denominator > 0 ? covariance / denominator : 0;
        if (normalized > 1) {
          normalized = 1;
        } else if (normalized < -1) {
          normalized = -1;
        }
        writeRasterValue(output, x, y, normalized);
      }
    }
    return output;
  }

  correlate(
    image: RasterLike,
    template: RasterLike,
    options: {
      mode?: "full" | "same" | "valid";
      normalized?: boolean;
      channel?: number;
    } = {},
  ): RasterOutput {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    const mode = assertMode(options.mode);
    const channel = options.channel ?? 0;
    if (options.normalized !== undefined && typeof options.normalized !== "boolean") {
      throw new TypeError("normalized must be a boolean");
    }
    const imageData = readRasterChannel(image, channel);
    const templateData = readRasterChannel(template, 0);
    this._assertConvolutionPlan(
      imageData.width,
      imageData.height,
      templateData.width,
      templateData.height,
    );
    const transformed = this._convolveFull(
      imageData.values,
      imageData.width,
      imageData.height,
      templateData.values,
      templateData.width,
      templateData.height,
      true,
    );
    if (options.normalized === true) {
      return this._correctedCorrelation(
        image,
        imageData.width,
        imageData.height,
        templateData.width,
        templateData.height,
        mode,
        transformed.real,
        imageData.values,
        templateData.values,
      );
    }
    return this._writeCropped(
      image,
      imageData.width,
      imageData.height,
      templateData.width,
      templateData.height,
      mode,
      transformed.real,
      this.width,
    );
  }

  phaseCorrelate(a: RasterLike, b: RasterLike): { dx: number; dy: number; peak: number } {
    const first = readRasterChannel(a, 0);
    const second = readRasterChannel(b, 0);
    if (first.width !== second.width || first.height !== second.height) {
      throw new RangeError("phase correlation requires rasters of equal shape");
    }
    if (first.width > this.width || first.height > this.height) {
      throw new RangeError("raster shape must not exceed the plan size");
    }
    const planWidth = this.width;
    const planHeight = this.height;
    const count = planWidth * planHeight;
    const firstReal = new Float64Array(count);
    const secondReal = new Float64Array(count);
    for (let y = 0; y < first.height; y++) {
      for (let x = 0; x < first.width; x++) {
        firstReal[y * planWidth + x] = first.values[y * first.width + x] as number;
        secondReal[y * planWidth + x] = second.values[y * second.width + x] as number;
      }
    }
    const emptyImaginary = new Float64Array(count);
    const firstSpectrum = this._rawForward(firstReal, emptyImaginary);
    const secondSpectrum = this._rawForward(secondReal, emptyImaginary);
    const crossReal = new Float64Array(count);
    const crossImaginary = new Float64Array(count);
    for (let index = 0; index < count; index++) {
      const ar = firstSpectrum.real[index] as number;
      const ai = firstSpectrum.imag[index] as number;
      const br = secondSpectrum.real[index] as number;
      const bi = secondSpectrum.imag[index] as number;
      const real = ar * br + ai * bi;
      const imaginary = ar * bi - ai * br;
      const magnitude = Math.hypot(real, imaginary);
      if (magnitude > 0) {
        crossReal[index] = real / magnitude;
        crossImaginary[index] = imaginary / magnitude;
      }
    }
    const inverse = this._rawInverse(crossReal, crossImaginary);
    let peakIndex = 0;
    let peakValue = Number.NEGATIVE_INFINITY;
    for (let index = 0; index < count; index++) {
      const value = (inverse.real[index] as number) / count;
      if (value > peakValue) {
        peakValue = value;
        peakIndex = index;
      }
    }
    const peakX = peakIndex % planWidth;
    const peakY = Math.floor(peakIndex / planWidth);
    const valueAt = (x: number, y: number): number => {
      const wrappedX = ((x % planWidth) + planWidth) % planWidth;
      const wrappedY = ((y % planHeight) + planHeight) % planHeight;
      return (inverse.real[wrappedY * planWidth + wrappedX] as number) / count;
    };
    const center = valueAt(peakX, peakY);
    const left = valueAt(peakX - 1, peakY);
    const right = valueAt(peakX + 1, peakY);
    const top = valueAt(peakX, peakY - 1);
    const bottom = valueAt(peakX, peakY + 1);
    const denominatorX = left - 2 * center + right;
    const denominatorY = top - 2 * center + bottom;
    const deltaX =
      denominatorX !== 0 ? (0.5 * (left - right)) / denominatorX : 0;
    const deltaY =
      denominatorY !== 0 ? (0.5 * (top - bottom)) / denominatorY : 0;
    const wrappedPeakX = peakX > planWidth / 2 ? peakX - planWidth : peakX;
    const wrappedPeakY = peakY > planHeight / 2 ? peakY - planHeight : peakY;
    return {
      dx: wrappedPeakX + deltaX,
      dy: wrappedPeakY + deltaY,
      peak: peakValue,
    };
  }

  validate(): true | string {
    if (!Number.isInteger(this.width) || this.width < 0) {
      return "width must be a non-negative integer";
    }
    if (!Number.isInteger(this.height) || this.height < 0) {
      return "height must be a non-negative integer";
    }
    if (
      this.normalization !== "backward" &&
      this.normalization !== "ortho" &&
      this.normalization !== "forward"
    ) {
      return "normalization is invalid";
    }
    if (this._rowPlan.size !== this.width) {
      return "row plan size does not match width";
    }
    if (this._columnPlan.size !== this.height) {
      return "column plan size does not match height";
    }
    if (this._rowPlan.validate() !== true) {
      return "row plan is invalid";
    }
    if (this._columnPlan.validate() !== true) {
      return "column plan is invalid";
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("FFTPlan2D", {
      width: this.width,
      height: this.height,
      normalization: this.normalization,
    });
  }

  static deserialize(json: unknown): FFTPlan2D {
    const record = parseSerialized(json, "FFTPlan2D");
    const width = readInteger(record, "width");
    const height = readInteger(record, "height");
    if (width < 0 || height < 0) {
      throw new RangeError("plan dimensions must be non-negative");
    }
    const normalization = assertNormalization(
      record.normalization === undefined
        ? undefined
        : readString(record, "normalization"),
    );
    return new FFTPlan2D(width, height, { normalization });
  }
}

