import { parseSerialized, serializeRecord } from "../core/index.ts";
import {
  assertDimension,
  assertIndexValue,
  readFiniteArray,
  readSerializedDimension,
} from "./support.ts";

export type WindowType =
  | "rectangular"
  | "hann"
  | "hamming"
  | "blackman"
  | "kaiser";

export type WindowSymmetry = "periodic" | "symmetric";

export interface WindowOptions {
  readonly symmetry?: WindowSymmetry;
  readonly beta?: number;
}

export interface WindowStats {
  readonly type: WindowType;
  readonly size: number;
  readonly symmetry: WindowSymmetry;
  readonly coherentGain: number;
  readonly energy: number;
  readonly beta?: number;
}

const WINDOW_TYPES: readonly WindowType[] = [
  "rectangular",
  "hann",
  "hamming",
  "blackman",
  "kaiser",
];

const DEFAULT_KAISER_BETA = 8.6;
const MAX_KAISER_BETA = 700;

function assertWindowType(value: unknown, name = "type"): WindowType {
  if (typeof value !== "string" || !WINDOW_TYPES.includes(value as WindowType)) {
    throw new TypeError(
      `${name} must be one of ${WINDOW_TYPES.join(", ")}`,
    );
  }
  return value as WindowType;
}

function assertSymmetry(value: unknown): WindowSymmetry {
  if (value !== "periodic" && value !== "symmetric") {
    throw new TypeError("symmetry must be 'periodic' or 'symmetric'");
  }
  return value;
}

function readBeta(value: unknown): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError("beta must be a finite number");
  }
  if (value < 0 || value > MAX_KAISER_BETA) {
    throw new RangeError(`beta must be between 0 and ${MAX_KAISER_BETA}`);
  }
  return value;
}

/** Modified Bessel function of the first kind, order zero. */
export function besselI0(value: number): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError("value must be a finite number");
  }
  const x = Math.abs(value);
  const scaled = (x * x) / 4;
  let sum = 1;
  let term = 1;
  for (let k = 1; k < 1000; k++) {
    term *= scaled / (k * k);
    sum += term;
    if (Math.abs(term) <= Math.abs(sum) * 1e-16) {
      break;
    }
  }
  return sum;
}

function cosineWindow(
  size: number,
  symmetry: WindowSymmetry,
  coefficients: readonly number[],
): Float64Array {
  const samples = new Float64Array(size);
  if (size === 0) {
    return samples;
  }
  if (size === 1) {
    samples[0] = coefficients.reduce((sum, value) => sum + value, 0);
    return samples;
  }
  const denominator =
    symmetry === "periodic" ? size : size - 1;
  for (let index = 0; index < size; index++) {
    let value = coefficients[0] as number;
    for (let term = 1; term < coefficients.length; term++) {
      const angle = (2 * Math.PI * term * index) / denominator;
      const sign = term % 2 === 1 ? -1 : 1;
      value += sign * (coefficients[term] as number) * Math.cos(angle);
    }
    samples[index] = value;
  }
  return samples;
}

function kaiserSamples(
  size: number,
  beta: number,
  symmetry: WindowSymmetry,
): Float64Array {
  const samples = new Float64Array(size);
  if (size === 0) {
    return samples;
  }
  if (size === 1) {
    samples[0] = 1;
    return samples;
  }
  const normalization = besselI0(beta);
  const denominator = symmetry === "periodic" ? size : size - 1;
  for (let index = 0; index < size; index++) {
    const x = (2 * index) / denominator - 1;
    const argument = Math.sqrt(Math.max(0, 1 - x * x));
    samples[index] = besselI0(beta * argument) / normalization;
  }
  return samples;
}

function generateWindow(
  type: WindowType,
  size: number,
  symmetry: WindowSymmetry,
  beta: number,
): Float64Array {
  switch (type) {
    case "rectangular": {
      const samples = new Float64Array(size);
      samples.fill(1);
      return samples;
    }
    case "hann":
      return cosineWindow(size, symmetry, [0.5, 0.5]);
    case "hamming":
      return cosineWindow(size, symmetry, [0.54, 0.46]);
    case "blackman":
      return cosineWindow(size, symmetry, [0.42, 0.5, 0.08]);
    case "kaiser":
      return kaiserSamples(size, beta, symmetry);
  }
}

function normalizeWindowOptions(
  options: WindowOptions | undefined,
): { symmetry: WindowSymmetry; beta: number } {
  if (options === undefined) {
    return { symmetry: "periodic", beta: DEFAULT_KAISER_BETA };
  }
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("options must be an object");
  }
  const symmetry = assertSymmetry(options.symmetry ?? "periodic");
  const beta =
    options.beta === undefined ? DEFAULT_KAISER_BETA : readBeta(options.beta);
  return { symmetry, beta };
}

function samplesForType(
  type: WindowType,
  size: number,
  options?: WindowOptions,
): Float64Array {
  const normalized = normalizeWindowOptions(options);
  return generateWindow(type, size, normalized.symmetry, normalized.beta);
}

/** Rectangular (boxcar) window of ones. */
export function rectangular(size: number, options?: WindowOptions): Float64Array {
  const n = assertDimension(size, "size");
  const normalized = normalizeWindowOptions(options);
  return generateWindow("rectangular", n, normalized.symmetry, normalized.beta);
}

/** Hann window; `periodic` (default) uses denominator `n`, symmetric uses `n - 1`. */
export function hann(size: number, options?: WindowOptions): Float64Array {
  const n = assertDimension(size, "size");
  const normalized = normalizeWindowOptions(options);
  return generateWindow("hann", n, normalized.symmetry, normalized.beta);
}

/** Hamming window. */
export function hamming(size: number, options?: WindowOptions): Float64Array {
  const n = assertDimension(size, "size");
  const normalized = normalizeWindowOptions(options);
  return generateWindow("hamming", n, normalized.symmetry, normalized.beta);
}

/** Blackman window. */
export function blackman(size: number, options?: WindowOptions): Float64Array {
  const n = assertDimension(size, "size");
  const normalized = normalizeWindowOptions(options);
  return generateWindow("blackman", n, normalized.symmetry, normalized.beta);
}

/** Kaiser window with optional `{ beta, symmetry }` or a numeric beta argument. */
export function kaiser(
  size: number,
  betaOrOptions?: number | WindowOptions,
): Float64Array {
  const n = assertDimension(size, "size");
  if (typeof betaOrOptions === "number") {
    const beta = readBeta(betaOrOptions);
    return generateWindow("kaiser", n, "periodic", beta);
  }
  const normalized = normalizeWindowOptions(betaOrOptions);
  return generateWindow("kaiser", n, normalized.symmetry, normalized.beta);
}

/** Generate window samples by type name. */
export function createWindow(
  type: WindowType,
  size: number,
  options?: WindowOptions,
): Float64Array {
  const windowType = assertWindowType(type);
  const n = assertDimension(size, "size");
  return samplesForType(windowType, n, options);
}

export const rectangularWindow = rectangular;
export const hannWindow = hann;
export const hammingWindow = hamming;
export const blackmanWindow = blackman;
export const kaiserWindow = kaiser;
export { createWindow as windowFunction };

export function windowCoherentGain(samples: ArrayLike<number>): number {
  const values = readFiniteArray(samples, "samples");
  if (values.length === 0) {
    return 0;
  }
  let sum = 0;
  for (let index = 0; index < values.length; index++) {
    sum += values[index] as number;
  }
  return sum / values.length;
}

export function windowEnergy(samples: ArrayLike<number>): number {
  const values = readFiniteArray(samples, "samples");
  let sum = 0;
  for (let index = 0; index < values.length; index++) {
    const value = values[index] as number;
    sum += value * value;
  }
  return sum;
}

export function windowStats(samples: ArrayLike<number>): {
  coherentGain: number;
  energy: number;
  size: number;
} {
  const values = readFiniteArray(samples, "samples");
  let sum = 0;
  let energy = 0;
  for (let index = 0; index < values.length; index++) {
    const value = values[index] as number;
    sum += value;
    energy += value * value;
  }
  return {
    size: values.length,
    coherentGain: values.length === 0 ? 0 : sum / values.length,
    energy,
  };
}

/** Reusable window definition with explicit symmetry and normalization statistics. */
export class Window {
  readonly type: WindowType;
  readonly size: number;
  readonly symmetry: WindowSymmetry;
  readonly beta: number | undefined;
  private readonly _samples: Float64Array;

  constructor(type: WindowType, size: number, options?: WindowOptions);
  constructor(size: number, type: WindowType, options?: WindowOptions);
  constructor(
    typeOrSize: WindowType | number,
    sizeOrType: number | WindowType,
    options?: WindowOptions,
  ) {
    if (typeof typeOrSize === "number" && typeof sizeOrType === "string") {
      this.type = assertWindowType(sizeOrType);
      this.size = assertDimension(typeOrSize, "size");
    } else {
      this.type = assertWindowType(typeOrSize);
      this.size = assertDimension(sizeOrType, "size");
    }
    const normalized = normalizeWindowOptions(options);
    this.symmetry = normalized.symmetry;
    this.beta = this.type === "kaiser" ? normalized.beta : undefined;
    this._samples = generateWindow(
      this.type,
      this.size,
      this.symmetry,
      normalized.beta,
    );
  }

  static rectangular(size: number, options?: WindowOptions): Window {
    return new Window("rectangular", size, options);
  }

  static hann(size: number, options?: WindowOptions): Window {
    return new Window("hann", size, options);
  }

  static hamming(size: number, options?: WindowOptions): Window {
    return new Window("hamming", size, options);
  }

  static blackman(size: number, options?: WindowOptions): Window {
    return new Window("blackman", size, options);
  }

  static kaiser(
    size: number,
    betaOrOptions?: number | WindowOptions,
  ): Window {
    if (typeof betaOrOptions === "number") {
      return new Window("kaiser", size, {
        symmetry: "periodic",
        beta: betaOrOptions,
      });
    }
    return new Window("kaiser", size, betaOrOptions);
  }

  get length(): number {
    return this.size;
  }

  get(index: number): number {
    const position = assertIndexValue(index, this.size, "index");
    return this._samples[position] as number;
  }

  sample(index: number): number {
    return this.get(index);
  }

  toArray(): Float64Array {
    return this._samples.slice();
  }

  samples(): Float64Array {
    return this._samples.slice();
  }

  coherentGain(): number {
    return windowCoherentGain(this._samples);
  }

  energy(): number {
    return windowEnergy(this._samples);
  }

  stats(): WindowStats {
    const stats = {
      type: this.type,
      size: this.size,
      symmetry: this.symmetry,
      coherentGain: this.coherentGain(),
      energy: this.energy(),
    };
    if (this.beta !== undefined) {
      return { ...stats, beta: this.beta };
    }
    return stats;
  }

  validate(): true | string {
    if (!WINDOW_TYPES.includes(this.type)) {
      return "type is invalid";
    }
    if (!Number.isInteger(this.size) || this.size < 0) {
      return "size must be a non-negative integer";
    }
    if (this.symmetry !== "periodic" && this.symmetry !== "symmetric") {
      return "symmetry is invalid";
    }
    if (this._samples.length !== this.size) {
      return "sample length must equal size";
    }
    for (let index = 0; index < this._samples.length; index++) {
      if (!Number.isFinite(this._samples[index])) {
        return `sample[${index}] must be finite`;
      }
    }
    if (this.type === "kaiser") {
      if (
        this.beta === undefined ||
        !Number.isFinite(this.beta) ||
        this.beta < 0 ||
        this.beta > MAX_KAISER_BETA
      ) {
        return "Kaiser beta is invalid";
      }
    }
    return true;
  }

  serialize(): string {
    const payload: Record<string, unknown> = {
      windowType: this.type,
      size: this.size,
      symmetry: this.symmetry,
    };
    if (this.beta !== undefined) {
      payload.beta = this.beta;
    }
    return serializeRecord("Window", payload);
  }

  static deserialize(json: unknown): Window {
    const record = parseSerialized(json, "Window");
    const type = assertWindowType(record.windowType);
    const size = readSerializedDimension(record, "size");
    const symmetry = assertSymmetry(record.symmetry);
    const beta =
      record.beta === undefined ? undefined : readBeta(record.beta);
    const options: WindowOptions =
      beta === undefined ? { symmetry } : { symmetry, beta };
    return new Window(type, size, options);
  }
}

export { Window as WindowDefinition };
