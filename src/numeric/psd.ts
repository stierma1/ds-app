import {
  parseSerialized,
  readNumber,
  readString,
  serializeRecord,
} from "../core/index.ts";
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
  prepareOutput,
  readFiniteArray,
  readSerializedDimension,
  readSerializedNumbers,
  serializeNumbers,
} from "./support.ts";

export type PSDScaling = "density" | "spectrum";
export type PSDDetrend = "none" | "constant";
export type PSDWindow = WindowType | Window | ArrayLike<number>;

export interface PSDOptions {
  readonly frameSize?: number;
  readonly windowSize?: number;
  readonly fftSize?: number;
  readonly nFft?: number;
  readonly hopSize?: number;
  readonly hop?: number;
  readonly window?: PSDWindow;
  readonly windowOptions?: WindowOptions;
  readonly symmetry?: WindowSymmetry;
  readonly beta?: number;
  readonly sampleRate?: number;
  readonly scaling?: PSDScaling;
  readonly detrend?: PSDDetrend;
  readonly twoSided?: boolean;
}

type PSDWindowSpec =
  | {
      readonly kind: "type";
      readonly type: WindowType;
      readonly symmetry: WindowSymmetry;
      readonly beta?: number;
    }
  | {
      readonly kind: "samples";
      readonly samples: Float64Array;
      readonly symmetry: WindowSymmetry;
      readonly beta?: number;
    };

interface PSDConfig {
  readonly frameSize?: number;
  readonly fftSize?: number;
  readonly hopSize?: number;
  readonly window: PSDWindowSpec;
  readonly sampleRate: number;
  readonly scaling: PSDScaling;
  readonly detrend: PSDDetrend;
  readonly twoSided: boolean;
}

function assertWindowType(value: unknown): WindowType {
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

function assertWindowSymmetry(value: unknown): WindowSymmetry {
  if (value !== "periodic" && value !== "symmetric") {
    throw new TypeError("symmetry must be 'periodic' or 'symmetric'");
  }
  return value;
}

function assertBoolean(value: unknown, name: string): boolean {
  if (typeof value !== "boolean") {
    throw new TypeError(`${name} must be a boolean`);
  }
  return value;
}

function assertScaling(value: unknown): PSDScaling {
  if (value !== "density" && value !== "spectrum") {
    throw new TypeError("scaling must be 'density' or 'spectrum'");
  }
  return value;
}

function assertDetrend(value: unknown): PSDDetrend {
  if (value !== "none" && value !== "constant") {
    throw new TypeError("detrend must be 'none' or 'constant'");
  }
  return value;
}

function isSampleWindow(value: unknown): value is ArrayLike<number> {
  return (
    value !== null &&
    typeof value === "object" &&
    !(value instanceof Window) &&
    typeof (value as { length?: unknown }).length === "number"
  );
}

function parseWindowSpec(options: PSDOptions): PSDWindowSpec {
  const optionWindow = options.window;
  if (optionWindow instanceof Window) {
    const symmetry = assertWindowSymmetry(
      options.symmetry ?? options.windowOptions?.symmetry ?? optionWindow.symmetry,
    );
    const beta =
      options.beta ?? options.windowOptions?.beta ?? optionWindow.beta;
    const betaOption = beta === undefined ? {} : { beta };
    createWindow(optionWindow.type, 1, { symmetry, ...betaOption });
    return beta === undefined
      ? { kind: "type", type: optionWindow.type, symmetry }
      : { kind: "type", type: optionWindow.type, symmetry, beta };
  }
  if (isSampleWindow(optionWindow)) {
    const samples = readFiniteArray(optionWindow, "window");
    const symmetry = assertWindowSymmetry(
      options.symmetry ?? options.windowOptions?.symmetry ?? "periodic",
    );
    return { kind: "samples", samples, symmetry };
  }
  const type =
    optionWindow === undefined
      ? "hann"
      : assertWindowType(optionWindow);
  const symmetry = assertWindowSymmetry(
    options.symmetry ?? options.windowOptions?.symmetry ?? "periodic",
  );
  const beta = options.beta ?? options.windowOptions?.beta;
  const betaOption = beta === undefined ? {} : { beta };
  createWindow(type, 1, { symmetry, ...betaOption });
  return beta === undefined
    ? { kind: "type", type, symmetry }
    : { kind: "type", type, symmetry, beta };
}

function parseConfig(options: PSDOptions = {}): PSDConfig {
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("options must be an object");
  }
  const rawFrameSize = options.frameSize ?? options.windowSize;
  let frameSize =
    rawFrameSize === undefined
      ? options.window instanceof Window
        ? assertDimension(options.window.size, "frameSize")
        : isSampleWindow(options.window)
          ? assertDimension(options.window.length, "frameSize")
          : undefined
      : assertDimension(rawFrameSize, "frameSize");
  if (frameSize !== undefined && frameSize < 1) {
    throw new RangeError("frameSize must be at least 1");
  }
  const rawFftSize = options.fftSize ?? options.nFft;
  const fftSize =
    rawFftSize === undefined
      ? undefined
      : assertDimension(rawFftSize, "fftSize");
  if (fftSize !== undefined && fftSize < 1) {
    throw new RangeError("fftSize must be at least 1");
  }
  if (frameSize !== undefined && fftSize !== undefined && fftSize < frameSize) {
    throw new RangeError("fftSize must be at least frameSize");
  }
  const rawHopSize = options.hopSize ?? options.hop;
  const hopSize =
    rawHopSize === undefined
      ? undefined
      : assertDimension(rawHopSize, "hopSize");
  if (hopSize !== undefined && hopSize < 1) {
    throw new RangeError("hopSize must be at least 1");
  }
  const sampleRate = options.sampleRate ?? 1;
  if (
    typeof sampleRate !== "number" ||
    !Number.isFinite(sampleRate) ||
    sampleRate <= 0
  ) {
    throw new RangeError("sampleRate must be a positive finite number");
  }
  const scaling = assertScaling(options.scaling ?? "density");
  const detrend = assertDetrend(options.detrend ?? "none");
  const twoSided = assertBoolean(options.twoSided ?? false, "twoSided");
  const window = parseWindowSpec(options);
  if (
    frameSize !== undefined &&
    window.kind === "samples" &&
    window.samples.length !== frameSize
  ) {
    throw new RangeError("window length must equal frameSize");
  }
  return {
    frameSize,
    fftSize,
    hopSize,
    window,
    sampleRate,
    scaling,
    detrend,
    twoSided,
  };
}

function mergeConfig(base: PSDConfig, overrides?: PSDOptions): PSDConfig {
  if (overrides === undefined) {
    return base;
  }
  if (
    overrides === null ||
    typeof overrides !== "object" ||
    Array.isArray(overrides)
  ) {
    throw new TypeError("options must be an object");
  }
  const overrideFrameSize = overrides.frameSize ?? overrides.windowSize;
  const frameSize =
    overrideFrameSize === undefined
      ? base.frameSize
      : assertDimension(overrideFrameSize, "frameSize");
  if (frameSize !== undefined && frameSize < 1) {
    throw new RangeError("frameSize must be at least 1");
  }
  const overrideFftSize = overrides.fftSize ?? overrides.nFft;
  const fftSize =
    overrideFftSize === undefined
      ? base.fftSize
      : assertDimension(overrideFftSize, "fftSize");
  if (fftSize !== undefined && fftSize < 1) {
    throw new RangeError("fftSize must be at least 1");
  }
  if (frameSize !== undefined && fftSize !== undefined && fftSize < frameSize) {
    throw new RangeError("fftSize must be at least frameSize");
  }
  const overrideHopSize = overrides.hopSize ?? overrides.hop;
  const hopSize =
    overrideHopSize === undefined
      ? base.hopSize
      : assertDimension(overrideHopSize, "hopSize");
  if (hopSize !== undefined && hopSize < 1) {
    throw new RangeError("hopSize must be at least 1");
  }
  const sampleRate = overrides.sampleRate ?? base.sampleRate;
  if (
    typeof sampleRate !== "number" ||
    !Number.isFinite(sampleRate) ||
    sampleRate <= 0
  ) {
    throw new RangeError("sampleRate must be a positive finite number");
  }
  const scaling =
    overrides.scaling === undefined
      ? base.scaling
      : assertScaling(overrides.scaling);
  const detrend =
    overrides.detrend === undefined
      ? base.detrend
      : assertDetrend(overrides.detrend);
  const twoSided =
    overrides.twoSided === undefined
      ? base.twoSided
      : assertBoolean(overrides.twoSided, "twoSided");
  let window = base.window;
  const touchesWindow =
    overrides.window !== undefined ||
    overrides.windowOptions !== undefined ||
    overrides.symmetry !== undefined ||
    overrides.beta !== undefined;
  if (touchesWindow) {
    const baseWindowValue =
      base.window.kind === "samples" ? base.window.samples : base.window.type;
    const nextWindow =
      overrides.window !== undefined ? overrides.window : baseWindowValue;
    const nextSymmetry =
      overrides.symmetry ??
      overrides.windowOptions?.symmetry ??
      (overrides.window instanceof Window
        ? overrides.window.symmetry
        : base.window.symmetry);
    const nextBeta =
      overrides.beta ??
      overrides.windowOptions?.beta ??
      (overrides.window instanceof Window
        ? overrides.window.beta
        : base.window.beta);
    window = parseWindowSpec({
      window: nextWindow,
      symmetry: nextSymmetry,
      ...(nextBeta === undefined ? {} : { beta: nextBeta }),
    });
  }
  if (
    frameSize !== undefined &&
    window.kind === "samples" &&
    window.samples.length !== frameSize
  ) {
    throw new RangeError("window length must equal frameSize");
  }
  return {
    frameSize,
    fftSize,
    hopSize,
    window,
    sampleRate,
    scaling,
    detrend,
    twoSided,
  };
}

function windowForLength(spec: PSDWindowSpec, length: number): Float64Array {
  if (spec.kind === "samples") {
    if (spec.samples.length !== length) {
      throw new RangeError(
        `custom window length ${spec.samples.length} does not match frame length ${length}`,
      );
    }
    return spec.samples;
  }
  const options: WindowOptions =
    spec.beta === undefined
      ? { symmetry: spec.symmetry }
      : { symmetry: spec.symmetry, beta: spec.beta };
  return createWindow(spec.type, length, options);
}

function resolveOutputArguments(
  outOrOptions?: Float64Array | PSDOptions,
  optionsOrOut?: Float64Array | PSDOptions,
): { out: Float64Array | undefined; overrides: PSDOptions | undefined } {
  let out: Float64Array | undefined;
  let overrides: PSDOptions | undefined;
  if (outOrOptions instanceof Float64Array) {
    out = outOrOptions;
    if (optionsOrOut !== undefined) {
      if (optionsOrOut instanceof Float64Array) {
        throw new TypeError("options must be an object");
      }
      overrides = optionsOrOut;
    }
  } else if (outOrOptions !== undefined) {
    if (
      outOrOptions === null ||
      typeof outOrOptions !== "object" ||
      Array.isArray(outOrOptions)
    ) {
      throw new TypeError("options must be an object");
    }
    overrides = outOrOptions;
    if (optionsOrOut instanceof Float64Array) {
      out = optionsOrOut;
    } else if (optionsOrOut !== undefined) {
      throw new TypeError("second option must be a Float64Array destination");
    }
  }
  return { out, overrides };
}

function validateConfig(config: PSDConfig): true | string {
  if (
    config.frameSize !== undefined &&
    (!Number.isInteger(config.frameSize) || config.frameSize < 1)
  ) {
    return "frameSize must be a positive integer";
  }
  if (
    config.fftSize !== undefined &&
    (!Number.isInteger(config.fftSize) || config.fftSize < 1)
  ) {
    return "fftSize must be a positive integer";
  }
  if (
    config.frameSize !== undefined &&
    config.fftSize !== undefined &&
    config.fftSize < config.frameSize
  ) {
    return "fftSize must be at least frameSize";
  }
  if (
    config.hopSize !== undefined &&
    (!Number.isInteger(config.hopSize) || config.hopSize < 1)
  ) {
    return "hopSize must be a positive integer";
  }
  if (
    !Number.isFinite(config.sampleRate) ||
    config.sampleRate <= 0
  ) {
    return "sampleRate must be a positive finite number";
  }
  if (config.scaling !== "density" && config.scaling !== "spectrum") {
    return "scaling is invalid";
  }
  if (config.detrend !== "none" && config.detrend !== "constant") {
    return "detrend is invalid";
  }
  if (typeof config.twoSided !== "boolean") {
    return "twoSided must be a boolean";
  }
  if (config.window.kind === "samples") {
    if (
      config.frameSize !== undefined &&
      config.window.samples.length !== config.frameSize
    ) {
      return "window length must equal frameSize";
    }
    for (let index = 0; index < config.window.samples.length; index++) {
      if (!Number.isFinite(config.window.samples[index])) {
        return `window[${index}] must be finite`;
      }
    }
  }
  return true;
}

/**
 * Periodogram and Welch power-spectral-density estimator. The plan owns the
 * window definition, frame geometry, sample rate, scaling, and detrending
 * choices; FFT plans are cached by padded frame size.
 */
export class PowerSpectralDensity {
  private readonly _config: PSDConfig;
  private readonly _plans = new Map<string, RealFFTPlan>();

  constructor(frameSize: number, options?: PSDOptions);
  constructor(options?: PSDOptions);
  constructor(
    frameSizeOrOptions?: number | PSDOptions,
    maybeOptions?: PSDOptions,
  ) {
    let options: PSDOptions;
    if (typeof frameSizeOrOptions === "number") {
      options = { ...(maybeOptions ?? {}), frameSize: frameSizeOrOptions };
    } else if (frameSizeOrOptions === undefined) {
      options = maybeOptions ?? {};
    } else if (
      frameSizeOrOptions !== null &&
      typeof frameSizeOrOptions === "object" &&
      !Array.isArray(frameSizeOrOptions)
    ) {
      options = frameSizeOrOptions;
      if (maybeOptions !== undefined) {
        throw new TypeError("options must not be supplied twice");
      }
    } else {
      throw new TypeError("options must be an object");
    }
    this._config = parseConfig(options);
  }

  get frameSize(): number | undefined {
    return this._config.frameSize;
  }

  get fftSize(): number | undefined {
    return this._config.fftSize ?? this._config.frameSize;
  }

  get hopSize(): number | undefined {
    return this._config.hopSize;
  }

  get sampleRate(): number {
    return this._config.sampleRate;
  }

  get scaling(): PSDScaling {
    return this._config.scaling;
  }

  get detrend(): PSDDetrend {
    return this._config.detrend;
  }

  get twoSided(): boolean {
    return this._config.twoSided;
  }

  get windowType(): WindowType | "custom" {
    return this._config.window.kind === "samples"
      ? "custom"
      : this._config.window.type;
  }

  private getPlan(fftSize: number, twoSided: boolean): RealFFTPlan {
    const key = `${fftSize}:${twoSided ? "two" : "one"}`;
    let plan = this._plans.get(key);
    if (plan === undefined) {
      plan = new RealFFTPlan(fftSize, { twoSided });
      this._plans.set(key, plan);
    }
    return plan;
  }

  private compute(
    signal: ArrayLike<number>,
    method: "periodogram" | "welch",
    overrides: PSDOptions | undefined,
    out: Float64Array | undefined,
  ): Float64Array {
    const config = mergeConfig(this._config, overrides);
    const validation = validateConfig(config);
    if (validation !== true) {
      throw new TypeError(validation);
    }
    const values = readFiniteArray(signal, "signal");
    const n = values.length;
    if (n === 0) {
      if (method === "welch") {
        const baseFrame =
          config.frameSize ??
          (config.window.kind === "samples"
            ? config.window.samples.length
            : undefined);
        if (baseFrame !== undefined || config.fftSize !== undefined) {
          const frameLength = baseFrame ?? (config.fftSize as number);
          const fftLength = config.fftSize ?? frameLength;
          const bins = config.twoSided
            ? fftLength
            : Math.floor(fftLength / 2) + 1;
          const destination = prepareOutput(out, bins);
          destination.fill(0);
          return destination;
        }
      }
      return prepareOutput(out, 0);
    }
    let frameLength: number;
    let fftLength: number;
    let hop: number;
    let frameStarts: number[];
    if (method === "periodogram") {
      frameLength = n;
      fftLength =
        config.fftSize !== undefined && config.fftSize >= frameLength
          ? config.fftSize
          : frameLength;
      hop = frameLength;
      frameStarts = [0];
    } else {
      frameLength =
        config.frameSize ??
        (config.window.kind === "samples"
          ? config.window.samples.length
          : Math.min(n, 256));
      if (frameLength < 1) {
        frameLength = 1;
      }
      fftLength = config.fftSize ?? frameLength;
      if (fftLength < frameLength) {
        throw new RangeError("fftSize must be at least frameSize");
      }
      hop = config.hopSize ?? Math.max(1, Math.floor(frameLength / 2));
      const count =
        n < frameLength
          ? 1
          : Math.floor((n - frameLength) / hop) + 1;
      frameStarts = new Array<number>(count);
      for (let frame = 0; frame < count; frame++) {
        frameStarts[frame] = frame * hop;
      }
    }
    const windowSamples = windowForLength(config.window, frameLength);
    let windowEnergy = 0;
    for (let index = 0; index < frameLength; index++) {
      const value = windowSamples[index] as number;
      windowEnergy += value * value;
    }
    if (!(windowEnergy > 0)) {
      throw new RangeError("window energy must be positive");
    }
    const denominator =
      config.scaling === "density"
        ? config.sampleRate * windowEnergy
        : windowEnergy;
    const plan = this.getPlan(fftLength, config.twoSided);
    const bins = plan.binCount;
    const accumulated = new Float64Array(bins);
    const buffer = new Float64Array(fftLength);
    for (const start of frameStarts) {
      const actual = Math.min(frameLength, Math.max(0, n - start));
      const frame = new Float64Array(frameLength);
      for (let index = 0; index < actual; index++) {
        frame[index] = values[start + index] as number;
      }
      if (config.detrend === "constant" && actual > 0) {
        let mean = 0;
        for (let index = 0; index < actual; index++) {
          mean += frame[index] as number;
        }
        mean /= actual;
        for (let index = 0; index < actual; index++) {
          frame[index] = (frame[index] as number) - mean;
        }
      }
      for (let index = 0; index < frameLength; index++) {
        frame[index] = (frame[index] as number) * (windowSamples[index] as number);
      }
      buffer.fill(0);
      buffer.set(frame);
      const split = plan.forwardSplit(buffer);
      for (let bin = 0; bin < bins; bin++) {
        const real = split.real[bin] as number;
        const imaginary = split.imaginary[bin] as number;
        let power = (real * real + imaginary * imaginary) / denominator;
        if (
          !config.twoSided &&
          bin > 0 &&
          !(fftLength % 2 === 0 && bin === fftLength / 2)
        ) {
          power *= 2;
        }
        accumulated[bin] += power;
      }
    }
    const scale = 1 / frameStarts.length;
    const destination = prepareOutput(out, bins);
    for (let bin = 0; bin < bins; bin++) {
      destination[bin] = (accumulated[bin] as number) * scale;
    }
    return destination;
  }

  periodogram(
    signal: ArrayLike<number>,
    out?: Float64Array,
    options?: PSDOptions,
  ): Float64Array;
  periodogram(
    signal: ArrayLike<number>,
    options?: PSDOptions,
    out?: Float64Array,
  ): Float64Array;
  periodogram(
    signal: ArrayLike<number>,
    outOrOptions?: Float64Array | PSDOptions,
    optionsOrOut?: Float64Array | PSDOptions,
  ): Float64Array {
    const { out, overrides } = resolveOutputArguments(outOrOptions, optionsOrOut);
    return this.compute(signal, "periodogram", overrides, out);
  }

  welch(
    signal: ArrayLike<number>,
    out?: Float64Array,
    options?: PSDOptions,
  ): Float64Array;
  welch(
    signal: ArrayLike<number>,
    options?: PSDOptions,
    out?: Float64Array,
  ): Float64Array;
  welch(
    signal: ArrayLike<number>,
    outOrOptions?: Float64Array | PSDOptions,
    optionsOrOut?: Float64Array | PSDOptions,
  ): Float64Array {
    const { out, overrides } = resolveOutputArguments(outOrOptions, optionsOrOut);
    return this.compute(signal, "welch", overrides, out);
  }

  frequencies(sampleRate = this._config.sampleRate, fftSize?: number): Float64Array {
    if (
      typeof sampleRate !== "number" ||
      !Number.isFinite(sampleRate) ||
      sampleRate <= 0
    ) {
      throw new RangeError("sampleRate must be a positive finite number");
    }
    const effectiveFftSize =
      fftSize ??
      this._config.fftSize ??
      this._config.frameSize ??
      (this._config.window.kind === "samples"
        ? this._config.window.samples.length
        : undefined);
    if (effectiveFftSize === undefined) {
      throw new RangeError("fftSize or frameSize is required to compute frequencies");
    }
    const size = assertDimension(effectiveFftSize, "fftSize");
    if (size < 1) {
      throw new RangeError("fftSize must be at least 1");
    }
    const bins = this._config.twoSided
      ? size
      : Math.floor(size / 2) + 1;
    const result = new Float64Array(bins);
    for (let bin = 0; bin < bins; bin++) {
      result[bin] = (bin * sampleRate) / size;
    }
    return result;
  }

  estimate(
    signal: ArrayLike<number>,
    method: "periodogram" | "welch" = "welch",
    options?: PSDOptions,
  ): Float64Array {
    if (method === "periodogram") {
      return this.periodogram(signal, options);
    }
    if (method === "welch") {
      return this.welch(signal, options);
    }
    throw new TypeError("method must be 'periodogram' or 'welch'");
  }

  validate(): true | string {
    const validation = validateConfig(this._config);
    if (validation !== true) {
      return validation;
    }
    if (this._config.window.kind === "type") {
      const window = this._config.window;
      const options: WindowOptions =
        window.beta === undefined
          ? { symmetry: window.symmetry }
          : { symmetry: window.symmetry, beta: window.beta };
      try {
        createWindow(window.type, 1, options);
      } catch (error) {
        return error instanceof Error ? error.message : "window is invalid";
      }
    }
    for (const plan of this._plans.values()) {
      if (plan.validate() !== true) {
        return "cached FFT plan is invalid";
      }
    }
    return true;
  }

  serialize(): string {
    const payload: Record<string, unknown> = {
      sampleRate: this._config.sampleRate,
      scaling: this._config.scaling,
      detrend: this._config.detrend,
      twoSided: this._config.twoSided,
      symmetry: this._config.window.symmetry,
    };
    if (this._config.frameSize !== undefined) {
      payload.frameSize = this._config.frameSize;
    }
    if (this._config.fftSize !== undefined) {
      payload.fftSize = this._config.fftSize;
    }
    if (this._config.hopSize !== undefined) {
      payload.hopSize = this._config.hopSize;
    }
    if (this._config.window.kind === "samples") {
      payload.windowType = "custom";
      payload.windowSamples = serializeNumbers(this._config.window.samples);
    } else {
      payload.windowType = this._config.window.type;
    }
    if (this._config.window.beta !== undefined) {
      payload.beta = this._config.window.beta;
    }
    return serializeRecord("PowerSpectralDensity", payload);
  }

  static deserialize(json: unknown): PowerSpectralDensity {
    const record = parseSerialized(json, "PowerSpectralDensity");
    const options: {
      frameSize?: number;
      fftSize?: number;
      hopSize?: number;
      window?: PSDWindow;
      symmetry: WindowSymmetry;
      beta?: number;
      sampleRate: number;
      scaling: PSDScaling;
      detrend: PSDDetrend;
      twoSided: boolean;
    } = {
      symmetry: assertWindowSymmetry(record.symmetry),
      sampleRate: readNumber(record, "sampleRate"),
      scaling: assertScaling(readString(record, "scaling")),
      detrend: assertDetrend(readString(record, "detrend")),
      twoSided: assertBoolean(record.twoSided, "twoSided"),
    };
    if (record.frameSize !== undefined) {
      options.frameSize = readSerializedDimension(record, "frameSize");
    }
    if (record.fftSize !== undefined) {
      options.fftSize = readSerializedDimension(record, "fftSize");
    }
    if (record.hopSize !== undefined) {
      options.hopSize = readSerializedDimension(record, "hopSize");
    }
    if (record.beta !== undefined) {
      if (typeof record.beta !== "number" || !Number.isFinite(record.beta)) {
        throw new TypeError("beta must be a finite number");
      }
      options.beta = record.beta;
    }
    const windowType = readString(record, "windowType");
    if (windowType === "custom") {
      options.window = readSerializedNumbers(record, "windowSamples");
    } else {
      options.window = assertWindowType(windowType);
    }
    return new PowerSpectralDensity(options);
  }
}

export function periodogram(
  signal: ArrayLike<number>,
  options?: PSDOptions,
): Float64Array {
  return new PowerSpectralDensity(options).periodogram(signal);
}

export function welch(
  signal: ArrayLike<number>,
  options?: PSDOptions,
): Float64Array {
  return new PowerSpectralDensity(options).welch(signal);
}

export function powerSpectrumFrequencies(
  fftSize: number,
  sampleRate = 1,
  twoSided = false,
): Float64Array {
  const size = assertDimension(fftSize, "fftSize");
  if (
    typeof sampleRate !== "number" ||
    !Number.isFinite(sampleRate) ||
    sampleRate <= 0
  ) {
    throw new RangeError("sampleRate must be a positive finite number");
  }
  assertBoolean(twoSided, "twoSided");
  if (size < 1) {
    throw new RangeError("fftSize must be at least 1");
  }
  const bins = twoSided ? size : Math.floor(size / 2) + 1;
  const result = new Float64Array(bins);
  for (let bin = 0; bin < bins; bin++) {
    result[bin] = (bin * sampleRate) / size;
  }
  return result;
}
