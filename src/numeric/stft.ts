import {
  parseSerialized,
  readString,
  serializeRecord,
} from "../core/index.ts";
import { DenseMatrix } from "./dense.ts";
import { Complex } from "./complex.ts";
import { RealFFTPlan } from "./real-fft.ts";
import {
  createWindow,
  Window,
  type WindowOptions,
  type WindowSymmetry,
  type WindowType,
} from "./windows.ts";
import {
  assertDimension,
  readFiniteArray,
  readSerializedDimension,
  readSerializedNumbers,
  serializeNumbers,
} from "./support.ts";

export type STFTWindow = WindowType | Window | ArrayLike<number>;

export interface STFTOptions {
  readonly frameSize?: number;
  readonly windowSize?: number;
  readonly fftSize?: number;
  readonly nFft?: number;
  readonly hopSize?: number;
  readonly hop?: number;
  readonly window?: STFTWindow;
  readonly windowOptions?: WindowOptions;
  readonly symmetry?: WindowSymmetry;
  readonly beta?: number;
  readonly twoSided?: boolean;
  readonly pad?: boolean;
}

function assertBoolean(value: unknown, name: string): boolean {
  if (typeof value !== "boolean") {
    throw new TypeError(`${name} must be a boolean`);
  }
  return value;
}

function assertWindowSymmetry(value: unknown): WindowSymmetry {
  if (value !== "periodic" && value !== "symmetric") {
    throw new TypeError("symmetry must be 'periodic' or 'symmetric'");
  }
  return value;
}

function isArrayLikeNumberWindow(value: unknown): value is ArrayLike<number> {
  return (
    value !== null &&
    typeof value === "object" &&
    !(value instanceof Window) &&
    typeof (value as { length?: unknown }).length === "number"
  );
}

function readWindowType(value: unknown): WindowType {
  if (
    value !== "rectangular" &&
    value !== "hann" &&
    value !== "hamming" &&
    value !== "blackman" &&
    value !== "kaiser"
  ) {
    throw new TypeError(
      "window type must be rectangular, hann, hamming, blackman, or kaiser",
    );
  }
  return value;
}

/**
 * Short-time Fourier transform plan. Frames are windowed, zero-padded to
 * `fftSize`, and transformed to a frame-by-frequency result. The default
 * output is one-sided (`floor(fftSize / 2) + 1` bins).
 */
export class ShortTimeFourierTransform {
  readonly frameSize: number;
  readonly fftSize: number;
  readonly hopSize: number;
  readonly twoSided: boolean;
  readonly pad: boolean;
  readonly windowType: WindowType | "custom";
  readonly windowSymmetry: WindowSymmetry;
  readonly beta: number | undefined;
  private readonly _window: Float64Array;
  private readonly _plan: RealFFTPlan;

  constructor(frameSize: number, options?: STFTOptions);
  constructor(options: STFTOptions);
  constructor(
    frameSizeOrOptions: number | STFTOptions,
    maybeOptions?: STFTOptions,
  ) {
    let rawFrameSize: number | undefined;
    let options: STFTOptions;
    if (typeof frameSizeOrOptions === "number") {
      rawFrameSize = frameSizeOrOptions;
      options = maybeOptions ?? {};
    } else if (
      frameSizeOrOptions !== null &&
      typeof frameSizeOrOptions === "object" &&
      !Array.isArray(frameSizeOrOptions)
    ) {
      options = frameSizeOrOptions;
      rawFrameSize = options.frameSize ?? options.windowSize;
      if (maybeOptions !== undefined) {
        throw new TypeError("options must not be supplied twice");
      }
    } else {
      throw new TypeError("frame size or options object is required");
    }
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    const windowOption = options.window;
    if (rawFrameSize === undefined) {
      if (windowOption instanceof Window) {
        rawFrameSize = windowOption.size;
      } else if (isArrayLikeNumberWindow(windowOption)) {
        rawFrameSize = windowOption.length;
      }
    }
    if (rawFrameSize === undefined) {
      throw new TypeError("frameSize is required");
    }
    this.frameSize = assertDimension(rawFrameSize, "frameSize");
    if (this.frameSize < 1) {
      throw new RangeError("frameSize must be at least 1");
    }
    const symmetry = assertWindowSymmetry(
      options.symmetry ??
        options.windowOptions?.symmetry ??
        (windowOption instanceof Window
          ? windowOption.symmetry
          : "periodic"),
    );
    const beta =
      options.beta ??
      options.windowOptions?.beta ??
      (windowOption instanceof Window ? windowOption.beta : undefined);
    if (windowOption instanceof Window) {
      if (windowOption.size !== this.frameSize) {
        throw new RangeError("window size must equal frameSize");
      }
      this.windowType = windowOption.type;
      this.windowSymmetry = windowOption.symmetry;
      this.beta = windowOption.beta;
      this._window = windowOption.toArray();
    } else if (isArrayLikeNumberWindow(windowOption)) {
      const samples = readFiniteArray(windowOption, "window", this.frameSize);
      this.windowType = "custom";
      this.windowSymmetry = symmetry;
      this.beta = beta;
      this._window = samples;
    } else {
      const type =
        windowOption === undefined
          ? "hann"
          : readWindowType(windowOption);
      const windowOptions: WindowOptions = { symmetry };
      if (beta !== undefined) {
        (windowOptions as { beta?: number }).beta = beta;
      }
      this.windowType = type;
      this.windowSymmetry = symmetry;
      this.beta = type === "kaiser" ? beta : undefined;
      this._window = createWindow(type, this.frameSize, windowOptions);
    }
    const requestedFftSize = options.fftSize ?? options.nFft;
    const fftSize =
      requestedFftSize === undefined
        ? this.frameSize
        : assertDimension(requestedFftSize, "fftSize");
    if (fftSize < this.frameSize) {
      throw new RangeError("fftSize must be at least frameSize");
    }
    if (fftSize < 1) {
      throw new RangeError("fftSize must be at least 1");
    }
    this.fftSize = fftSize;
    const requestedHop = options.hopSize ?? options.hop;
    const hopSize =
      requestedHop === undefined
        ? Math.max(1, Math.floor(this.frameSize / 2))
        : assertDimension(requestedHop, "hopSize");
    if (hopSize < 1) {
      throw new RangeError("hopSize must be at least 1");
    }
    this.hopSize = hopSize;
    this.twoSided = assertBoolean(options.twoSided ?? false, "twoSided");
    this.pad = assertBoolean(options.pad ?? false, "pad");
    this._plan = new RealFFTPlan(this.fftSize, { twoSided: this.twoSided });
  }

  static forFrameSize(frameSize: number, options?: STFTOptions): ShortTimeFourierTransform {
    return new ShortTimeFourierTransform(frameSize, options);
  }

  get binCount(): number {
    return this._plan.binCount;
  }

  get window(): Float64Array {
    return this._window.slice();
  }

  windowSamples(): Float64Array {
    return this._window.slice();
  }

  private computeFrameCount(length: number): number {
    if (length === 0) {
      return 0;
    }
    if (this.pad) {
      return Math.ceil(length / this.hopSize);
    }
    if (length < this.frameSize) {
      return 0;
    }
    return Math.floor((length - this.frameSize) / this.hopSize) + 1;
  }

  frameCount(signalOrLength: number | ArrayLike<number>): number {
    if (typeof signalOrLength === "number") {
      return this.computeFrameCount(assertDimension(signalOrLength, "length"));
    }
    if (
      signalOrLength === null ||
      typeof signalOrLength !== "object" ||
      typeof (signalOrLength as { length?: unknown }).length !== "number"
    ) {
      throw new TypeError("signal must be an array-like of numbers");
    }
    const length = signalOrLength.length;
    if (!Number.isInteger(length) || length < 0) {
      throw new TypeError("signal length must be a non-negative integer");
    }
    return this.computeFrameCount(length);
  }

  frameCountForLength(length: number): number {
    return this.computeFrameCount(assertDimension(length, "length"));
  }

  frames(signal: ArrayLike<number>): Float64Array[] {
    const values = readFiniteArray(signal, "signal");
    const count = this.frameCountForLength(values.length);
    const result: Float64Array[] = [];
    for (let frame = 0; frame < count; frame++) {
      const start = frame * this.hopSize;
      const windowed = new Float64Array(this.frameSize);
      for (let index = 0; index < this.frameSize; index++) {
        const signalIndex = start + index;
        const sample =
          signalIndex < values.length ? (values[signalIndex] as number) : 0;
        windowed[index] = sample * (this._window[index] as number);
      }
      result.push(windowed);
    }
    return result;
  }

  transform(signal: ArrayLike<number>): Complex[][] {
    const values = readFiniteArray(signal, "signal");
    const count = this.frameCountForLength(values.length);
    const result: Complex[][] = [];
    const buffer = new Float64Array(this.fftSize);
    const bins = this.binCount;
    for (let frame = 0; frame < count; frame++) {
      const start = frame * this.hopSize;
      buffer.fill(0);
      for (let index = 0; index < this.frameSize; index++) {
        const signalIndex = start + index;
        const sample =
          signalIndex < values.length ? (values[signalIndex] as number) : 0;
        buffer[index] = sample * (this._window[index] as number);
      }
      const split = this._plan.forwardSplit(buffer);
      const row = new Array<Complex>(bins);
      for (let bin = 0; bin < bins; bin++) {
        row[bin] = new Complex(
          split.real[bin] as number,
          split.imaginary[bin] as number,
        );
      }
      result.push(row);
    }
    return result;
  }

  stft(signal: ArrayLike<number>): Complex[][] {
    return this.transform(signal);
  }

  analyze(signal: ArrayLike<number>): Complex[][] {
    return this.transform(signal);
  }

  process(signal: ArrayLike<number>): Complex[][] {
    return this.transform(signal);
  }

  private spectralMatrix(
    signal: ArrayLike<number>,
    power: boolean,
  ): DenseMatrix {
    const values = readFiniteArray(signal, "signal");
    const count = this.frameCountForLength(values.length);
    const bins = this.binCount;
    const data = new Float64Array(count * bins);
    const buffer = new Float64Array(this.fftSize);
    for (let frame = 0; frame < count; frame++) {
      const start = frame * this.hopSize;
      buffer.fill(0);
      for (let index = 0; index < this.frameSize; index++) {
        const signalIndex = start + index;
        const sample =
          signalIndex < values.length ? (values[signalIndex] as number) : 0;
        buffer[index] = sample * (this._window[index] as number);
      }
      const split = this._plan.forwardSplit(buffer);
      const base = frame * bins;
      for (let bin = 0; bin < bins; bin++) {
        const real = split.real[bin] as number;
        const imaginary = split.imaginary[bin] as number;
        data[base + bin] = power
          ? real * real + imaginary * imaginary
          : Math.hypot(real, imaginary);
      }
    }
    return new DenseMatrix(count, bins, data);
  }

  magnitude(signal: ArrayLike<number>): DenseMatrix {
    return this.spectralMatrix(signal, false);
  }

  magnitudes(signal: ArrayLike<number>): DenseMatrix {
    return this.magnitude(signal);
  }

  magnitudeSpectrum(signal: ArrayLike<number>): DenseMatrix {
    return this.magnitude(signal);
  }

  power(signal: ArrayLike<number>): DenseMatrix {
    return this.spectralMatrix(signal, true);
  }

  powerSpectrum(signal: ArrayLike<number>): DenseMatrix {
    return this.power(signal);
  }

  frequencies(sampleRate = 1): Float64Array {
    if (
      typeof sampleRate !== "number" ||
      !Number.isFinite(sampleRate) ||
      sampleRate <= 0
    ) {
      throw new RangeError("sampleRate must be a positive finite number");
    }
    const bins = this.binCount;
    const result = new Float64Array(bins);
    for (let bin = 0; bin < bins; bin++) {
      result[bin] = (bin * sampleRate) / this.fftSize;
    }
    return result;
  }

  validate(): true | string {
    if (!Number.isInteger(this.frameSize) || this.frameSize < 1) {
      return "frameSize must be a positive integer";
    }
    if (!Number.isInteger(this.fftSize) || this.fftSize < this.frameSize) {
      return "fftSize must be an integer at least frameSize";
    }
    if (!Number.isInteger(this.hopSize) || this.hopSize < 1) {
      return "hopSize must be a positive integer";
    }
    if (this._window.length !== this.frameSize) {
      return "window length must equal frameSize";
    }
    for (let index = 0; index < this._window.length; index++) {
      if (!Number.isFinite(this._window[index])) {
        return `window[${index}] must be finite`;
      }
    }
    if (typeof this.twoSided !== "boolean" || typeof this.pad !== "boolean") {
      return "twoSided and pad must be booleans";
    }
    if (this._plan.validate() !== true) {
      return "backing real FFT plan is invalid";
    }
    return true;
  }

  serialize(): string {
    const payload: Record<string, unknown> = {
      frameSize: this.frameSize,
      fftSize: this.fftSize,
      hopSize: this.hopSize,
      twoSided: this.twoSided,
      pad: this.pad,
      windowType: this.windowType,
      symmetry: this.windowSymmetry,
    };
    if (this.beta !== undefined) {
      payload.beta = this.beta;
    }
    if (this.windowType === "custom") {
      payload.windowSamples = serializeNumbers(this._window);
    }
    return serializeRecord("ShortTimeFourierTransform", payload);
  }

  static deserialize(json: unknown): ShortTimeFourierTransform {
    const record = parseSerialized(json, "ShortTimeFourierTransform");
    const frameSize = readSerializedDimension(record, "frameSize");
    const fftSize = readSerializedDimension(record, "fftSize");
    const hopSize = readSerializedDimension(record, "hopSize");
    const twoSided = assertBoolean(record.twoSided, "twoSided");
    const pad = assertBoolean(record.pad, "pad");
    const symmetry = assertWindowSymmetry(record.symmetry);
    const windowType = readString(record, "windowType");
    const options: {
      frameSize: number;
      fftSize: number;
      hopSize: number;
      twoSided: boolean;
      pad: boolean;
      symmetry: WindowSymmetry;
      beta?: number;
      window?: STFTWindow;
    } = {
      frameSize,
      fftSize,
      hopSize,
      twoSided,
      pad,
      symmetry,
    };
    if (record.beta !== undefined) {
      if (typeof record.beta !== "number" || !Number.isFinite(record.beta)) {
        throw new TypeError("beta must be a finite number");
      }
      options.beta = record.beta;
    }
    if (windowType === "custom") {
      options.window = readSerializedNumbers(
        record,
        "windowSamples",
        frameSize,
      );
    } else {
      options.window = readWindowType(windowType);
    }
    return new ShortTimeFourierTransform(options);
  }
}

/** Convenience one-shot STFT returning frame-by-frequency complex values. */
export function stft(
  signal: ArrayLike<number>,
  options: STFTOptions,
): Complex[][] {
  return new ShortTimeFourierTransform(options).transform(signal);
}
