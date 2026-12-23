import {
  parseSerialized,
  readString,
  serializeRecord,
} from "../core/index.ts";
import { FFTPlan, nextPowerOfTwo } from "./fft.ts";
import {
  assertDimension,
  prepareOutput,
  readFiniteArray,
  readSerializedDimension,
  readSerializedNumbers,
  serializeNumbers,
} from "./support.ts";

export type ConvolutionMode = "full" | "same" | "valid";
export type ConvolutionMethod = "fft" | "direct";

export interface ConvolutionOptions {
  readonly fftSize?: number;
  readonly size?: number;
  readonly method?: ConvolutionMethod;
  readonly mode?: ConvolutionMode;
}

export interface ConvolutionCallOptions {
  readonly mode?: ConvolutionMode;
}

function assertMode(value: unknown): ConvolutionMode {
  if (value !== "full" && value !== "same" && value !== "valid") {
    throw new TypeError("mode must be 'full', 'same', or 'valid'");
  }
  return value;
}

function assertMethod(value: unknown): ConvolutionMethod {
  if (value !== "fft" && value !== "direct") {
    throw new TypeError("method must be 'fft' or 'direct'");
  }
  return value;
}

function directConvolution(
  signal: Float64Array,
  kernel: Float64Array,
): Float64Array {
  const n = signal.length;
  const m = kernel.length;
  if (n === 0 || m === 0) {
    return new Float64Array(0);
  }
  const result = new Float64Array(n + m - 1);
  for (let i = 0; i < n; i++) {
    const value = signal[i] as number;
    if (value === 0) {
      continue;
    }
    for (let j = 0; j < m; j++) {
      result[i + j] += value * (kernel[j] as number);
    }
  }
  return result;
}

/**
 * FFT-based convolution plan with one fixed operand. The kernel transform is
 * computed once in the constructor; convolutions and correlations of arbitrary
 * length signals reuse it through overlap-add blocks.
 */
export class ConvolutionPlan {
  readonly kernelLength: number;
  readonly fftSize: number;
  readonly method: ConvolutionMethod;
  readonly mode: ConvolutionMode;
  readonly chunkSize: number;
  private readonly _kernel: Float64Array;
  private readonly _reversed: Float64Array;
  private readonly _plan: FFTPlan | undefined;
  private readonly _kernelSpectrumReal: Float64Array | undefined;
  private readonly _kernelSpectrumImaginary: Float64Array | undefined;
  private readonly _reversedSpectrumReal: Float64Array | undefined;
  private readonly _reversedSpectrumImaginary: Float64Array | undefined;

  constructor(kernel: ArrayLike<number>, options: ConvolutionOptions = {}) {
    this._kernel = readFiniteArray(kernel, "kernel");
    this.kernelLength = this._kernel.length;
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    this.method = assertMethod(options.method ?? "fft");
    this.mode = assertMode(options.mode ?? "full");
    const defaultFftSize = nextPowerOfTwo(
      Math.max(1, 2 * this.kernelLength - 1),
    );
    const requestedFftSize =
      options.fftSize === undefined ? options.size : options.fftSize;
    const fftSize =
      requestedFftSize === undefined
        ? defaultFftSize
        : assertDimension(requestedFftSize, "fftSize");
    if (fftSize < 1) {
      throw new RangeError("fftSize must be at least 1");
    }
    if (this.kernelLength > 0 && fftSize < this.kernelLength) {
      throw new RangeError("fftSize must be at least the kernel length");
    }
    this.fftSize = fftSize;
    this.chunkSize =
      this.kernelLength === 0
        ? fftSize
        : fftSize - this.kernelLength + 1;
    this._reversed = new Float64Array(this.kernelLength);
    for (let index = 0; index < this.kernelLength; index++) {
      this._reversed[index] = this._kernel[this.kernelLength - 1 - index] as number;
    }
    if (this.method === "fft" && this.kernelLength > 0) {
      const plan = new FFTPlan(fftSize);
      this._plan = plan;
      const paddedKernel = new Float64Array(fftSize);
      paddedKernel.set(this._kernel);
      const kernelTransform = plan.forwardSplit(paddedKernel);
      this._kernelSpectrumReal = kernelTransform.real;
      this._kernelSpectrumImaginary = kernelTransform.imaginary;
      const paddedReversed = new Float64Array(fftSize);
      paddedReversed.set(this._reversed);
      const reversedTransform = plan.forwardSplit(paddedReversed);
      this._reversedSpectrumReal = reversedTransform.real;
      this._reversedSpectrumImaginary = reversedTransform.imaginary;
    } else {
      this._plan = undefined;
      this._kernelSpectrumReal = undefined;
      this._kernelSpectrumImaginary = undefined;
      this._reversedSpectrumReal = undefined;
      this._reversedSpectrumImaginary = undefined;
    }
  }

  static forKernel(
    kernel: ArrayLike<number>,
    options?: ConvolutionOptions,
  ): ConvolutionPlan {
    return new ConvolutionPlan(kernel, options);
  }

  get kernel(): Float64Array {
    return this._kernel.slice();
  }

  get size(): number {
    return this.fftSize;
  }

  private convolveBlock(
    block: Float64Array,
    spectrumReal: Float64Array,
    spectrumImaginary: Float64Array,
  ): Float64Array {
    const plan = this._plan as FFTPlan;
    const padded = new Float64Array(this.fftSize);
    padded.set(block);
    const transformed = plan.forwardSplit(padded);
    for (let index = 0; index < this.fftSize; index++) {
      const ar = transformed.real[index] as number;
      const ai = transformed.imaginary[index] as number;
      const br = spectrumReal[index] as number;
      const bi = spectrumImaginary[index] as number;
      transformed.real[index] = ar * br - ai * bi;
      transformed.imaginary[index] = ar * bi + ai * br;
    }
    return plan.inverseSplit(transformed.real, transformed.imaginary).real;
  }

  private fftConvolutionFull(
    signal: Float64Array,
    correlation: boolean,
    blockSize = this.chunkSize,
  ): Float64Array {
    const n = signal.length;
    const m = this.kernelLength;
    if (n === 0 || m === 0) {
      return new Float64Array(0);
    }
    const spectrumReal = correlation
      ? (this._reversedSpectrumReal as Float64Array)
      : (this._kernelSpectrumReal as Float64Array);
    const spectrumImaginary = correlation
      ? (this._reversedSpectrumImaginary as Float64Array)
      : (this._kernelSpectrumImaginary as Float64Array);
    const total = n + m - 1;
    const result = new Float64Array(total);
    for (let start = 0; start < n; start += blockSize) {
      const length = Math.min(blockSize, n - start);
      const block = signal.subarray(start, start + length);
      const convolved = this.convolveBlock(block, spectrumReal, spectrumImaginary);
      const outputLength = length + m - 1;
      for (let index = 0; index < outputLength; index++) {
        result[start + index] += convolved[index] as number;
      }
    }
    return result;
  }

  private convolveFull(
    signal: Float64Array,
    correlation: boolean,
  ): Float64Array {
    if (signal.length === 0 || this.kernelLength === 0) {
      return new Float64Array(0);
    }
    const kernel = correlation ? this._reversed : this._kernel;
    if (this.method === "direct") {
      return directConvolution(signal, kernel);
    }
    return this.fftConvolutionFull(signal, correlation);
  }

  private applyMode(
    full: Float64Array,
    signalLength: number,
    mode: ConvolutionMode,
    out: Float64Array | undefined,
  ): Float64Array {
    if (signalLength === 0 || this.kernelLength === 0) {
      return prepareOutput(out, 0);
    }
    let start = 0;
    let length = full.length;
    if (mode === "same") {
      start = Math.floor((this.kernelLength - 1) / 2);
      length = signalLength;
    } else if (mode === "valid") {
      start = this.kernelLength - 1;
      length = Math.max(signalLength - this.kernelLength + 1, 0);
    }
    const destination = prepareOutput(out, length);
    if (length > 0) {
      destination.set(full.subarray(start, start + length));
    }
    return destination;
  }

  private execute(
    signal: ArrayLike<number>,
    correlation: boolean,
    outOrMode?: Float64Array | ConvolutionMode,
    optionsOrOut?: Float64Array | ConvolutionCallOptions,
  ): Float64Array {
    const values = readFiniteArray(signal, "signal");
    let mode = this.mode;
    let out: Float64Array | undefined;
    if (typeof outOrMode === "string") {
      mode = assertMode(outOrMode);
      if (optionsOrOut instanceof Float64Array) {
        out = optionsOrOut;
      } else if (optionsOrOut !== undefined) {
        if (
          optionsOrOut !== null &&
          typeof optionsOrOut === "object" &&
          optionsOrOut.mode !== undefined
        ) {
          mode = assertMode(optionsOrOut.mode);
        }
      }
    } else if (outOrMode !== undefined) {
      if (!(outOrMode instanceof Float64Array)) {
        throw new TypeError("out must be a Float64Array");
      }
      out = outOrMode;
      if (optionsOrOut !== undefined) {
        if (
          optionsOrOut !== null &&
          typeof optionsOrOut === "object" &&
          !(optionsOrOut instanceof Float64Array)
        ) {
          if (optionsOrOut.mode !== undefined) {
            mode = assertMode(optionsOrOut.mode);
          }
        }
      }
    }
    this.assertSignalModeValid(values.length, mode);
    const full = this.convolveFull(values, correlation);
    return this.applyMode(full, values.length, mode, out);
  }

  private assertSignalModeValid(signalLength: number, mode: ConvolutionMode): void {
    assertMode(mode);
    if (!Number.isInteger(signalLength) || signalLength < 0) {
      throw new RangeError("signal length must be a non-negative integer");
    }
  }

  convolve(signal: ArrayLike<number>, out?: Float64Array, options?: ConvolutionCallOptions): Float64Array;
  convolve(signal: ArrayLike<number>, mode: ConvolutionMode, out?: Float64Array): Float64Array;
  convolve(
    signal: ArrayLike<number>,
    outOrMode?: Float64Array | ConvolutionMode,
    optionsOrOut?: Float64Array | ConvolutionCallOptions,
  ): Float64Array {
    return this.execute(signal, false, outOrMode, optionsOrOut);
  }

  convolution(signal: ArrayLike<number>, out?: Float64Array, options?: ConvolutionCallOptions): Float64Array;
  convolution(signal: ArrayLike<number>, mode: ConvolutionMode, out?: Float64Array): Float64Array;
  convolution(
    signal: ArrayLike<number>,
    outOrMode?: Float64Array | ConvolutionMode,
    optionsOrOut?: Float64Array | ConvolutionCallOptions,
  ): Float64Array {
    return this.execute(signal, false, outOrMode, optionsOrOut);
  }

  apply(signal: ArrayLike<number>, out?: Float64Array, options?: ConvolutionCallOptions): Float64Array;
  apply(signal: ArrayLike<number>, mode: ConvolutionMode, out?: Float64Array): Float64Array;
  apply(
    signal: ArrayLike<number>,
    outOrMode?: Float64Array | ConvolutionMode,
    optionsOrOut?: Float64Array | ConvolutionCallOptions,
  ): Float64Array {
    return this.execute(signal, false, outOrMode, optionsOrOut);
  }

  correlate(signal: ArrayLike<number>, out?: Float64Array, options?: ConvolutionCallOptions): Float64Array;
  correlate(signal: ArrayLike<number>, mode: ConvolutionMode, out?: Float64Array): Float64Array;
  correlate(
    signal: ArrayLike<number>,
    outOrMode?: Float64Array | ConvolutionMode,
    optionsOrOut?: Float64Array | ConvolutionCallOptions,
  ): Float64Array {
    return this.execute(signal, true, outOrMode, optionsOrOut);
  }

  correlation(signal: ArrayLike<number>, out?: Float64Array, options?: ConvolutionCallOptions): Float64Array;
  correlation(signal: ArrayLike<number>, mode: ConvolutionMode, out?: Float64Array): Float64Array;
  correlation(
    signal: ArrayLike<number>,
    outOrMode?: Float64Array | ConvolutionMode,
    optionsOrOut?: Float64Array | ConvolutionCallOptions,
  ): Float64Array {
    return this.execute(signal, true, outOrMode, optionsOrOut);
  }

  full(signal: ArrayLike<number>, out?: Float64Array): Float64Array {
    return this.execute(signal, false, "full", out);
  }

  same(signal: ArrayLike<number>, out?: Float64Array): Float64Array {
    return this.execute(signal, false, "same", out);
  }

  valid(signal: ArrayLike<number>, out?: Float64Array): Float64Array {
    return this.execute(signal, false, "valid", out);
  }

  /** Full convolution computed by overlap-add block processing. */
  overlapAdd(signal: ArrayLike<number>, blockSize?: number): Float64Array {
    const values = readFiniteArray(signal, "signal");
    const length =
      blockSize === undefined
        ? this.chunkSize
        : assertDimension(blockSize, "blockSize");
    if (length < 1) {
      throw new RangeError("blockSize must be at least 1");
    }
    if (this.method === "direct") {
      return directConvolution(values, this._kernel);
    }
    if (length > this.chunkSize) {
      throw new RangeError(
        `blockSize must not exceed the convolution chunk size ${this.chunkSize}`,
      );
    }
    return this.fftConvolutionFull(values, false, length);
  }

  /** Full convolution computed by overlap-save block processing. */
  overlapSave(signal: ArrayLike<number>, blockSize?: number): Float64Array {
    const values = readFiniteArray(signal, "signal");
    const length =
      blockSize === undefined
        ? this.chunkSize
        : assertDimension(blockSize, "blockSize");
    if (length < 1) {
      throw new RangeError("blockSize must be at least 1");
    }
    if (this.method === "direct") {
      return directConvolution(values, this._kernel);
    }
    if (length > this.chunkSize) {
      throw new RangeError(
        `blockSize must not exceed the convolution chunk size ${this.chunkSize}`,
      );
    }
    const n = values.length;
    const m = this.kernelLength;
    if (n === 0 || m === 0) {
      return new Float64Array(0);
    }
    const total = n + m - 1;
    const result = new Float64Array(total);
    const spectrumReal = this._kernelSpectrumReal as Float64Array;
    const spectrumImaginary = this._kernelSpectrumImaginary as Float64Array;
    let history = new Float64Array(m - 1);
    for (let start = 0; start < total; start += length) {
      const emitted = Math.min(length, total - start);
      const input = new Float64Array(this.fftSize);
      for (let index = 0; index < m - 1; index++) {
        input[index] = history[index] as number;
      }
      const combined = new Float64Array(m - 1 + length);
      for (let index = 0; index < m - 1; index++) {
        combined[index] = history[index] as number;
      }
      for (let index = 0; index < length; index++) {
        const signalIndex = start + index;
        const sample = signalIndex < n ? (values[signalIndex] as number) : 0;
        input[m - 1 + index] = sample;
        combined[m - 1 + index] = sample;
      }
      const circular = this.convolveBlock(input, spectrumReal, spectrumImaginary);
      for (let index = 0; index < emitted; index++) {
        result[start + index] = circular[m - 1 + index] as number;
      }
      const nextHistory = new Float64Array(m - 1);
      for (let index = 0; index < m - 1; index++) {
        nextHistory[index] =
          combined[combined.length - (m - 1) + index] as number;
      }
      history = nextHistory;
    }
    return result;
  }

  validate(): true | string {
    if (this._kernel.length !== this.kernelLength) {
      return "kernel length mismatch";
    }
    for (let index = 0; index < this._kernel.length; index++) {
      if (!Number.isFinite(this._kernel[index])) {
        return `kernel[${index}] must be finite`;
      }
    }
    if (!Number.isInteger(this.fftSize) || this.fftSize < 1) {
      return "fftSize must be a positive integer";
    }
    if (this.method !== "fft" && this.method !== "direct") {
      return "method is invalid";
    }
    if (this.mode !== "full" && this.mode !== "same" && this.mode !== "valid") {
      return "mode is invalid";
    }
    if (this.kernelLength > 0 && this.fftSize < this.kernelLength) {
      return "fftSize must be at least kernelLength";
    }
    if (!Number.isInteger(this.chunkSize) || this.chunkSize < 1) {
      return "chunkSize must be positive";
    }
    if (this.method === "fft" && this.kernelLength > 0) {
      if (
        this._plan === undefined ||
        this._kernelSpectrumReal === undefined ||
        this._kernelSpectrumImaginary === undefined ||
        this._reversedSpectrumReal === undefined ||
        this._reversedSpectrumImaginary === undefined
      ) {
        return "missing convolution spectra";
      }
      if (this._plan.validate() !== true) {
        return "backing FFT plan is invalid";
      }
      if (
        this._kernelSpectrumReal.length !== this.fftSize ||
        this._kernelSpectrumImaginary.length !== this.fftSize ||
        this._reversedSpectrumReal.length !== this.fftSize ||
        this._reversedSpectrumImaginary.length !== this.fftSize
      ) {
        return "spectrum length mismatch";
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("ConvolutionPlan", {
      kernel: serializeNumbers(this._kernel),
      fftSize: this.fftSize,
      method: this.method,
      mode: this.mode,
    });
  }

  static deserialize(json: unknown): ConvolutionPlan {
    const record = parseSerialized(json, "ConvolutionPlan");
    const kernel = readSerializedNumbers(record, "kernel");
    const fftSize = readSerializedDimension(record, "fftSize");
    const method = assertMethod(readString(record, "method"));
    const mode = assertMode(readString(record, "mode"));
    return new ConvolutionPlan(kernel, { fftSize, method, mode });
  }
}

/** Convenience one-shot convolution. */
export function convolve(
  signal: ArrayLike<number>,
  kernel: ArrayLike<number>,
  options?: ConvolutionOptions & ConvolutionCallOptions,
): Float64Array {
  const plan = new ConvolutionPlan(kernel, options);
  return plan.convolve(signal);
}

/** Convenience one-shot cross-correlation. */
export function correlate(
  signal: ArrayLike<number>,
  kernel: ArrayLike<number>,
  options?: ConvolutionOptions & ConvolutionCallOptions,
): Float64Array {
  const plan = new ConvolutionPlan(kernel, options);
  return plan.correlate(signal);
}
