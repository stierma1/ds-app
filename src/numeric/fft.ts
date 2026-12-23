import {
  parseSerialized,
  readNumberValue,
  serializeRecord,
} from "../core/index.ts";
import { Complex } from "./complex.ts";
import {
  assertDimension,
  readFiniteArray,
  readSerializedDimension,
} from "./support.ts";

/** Numeric or complex-like element accepted by full complex transforms. */
export interface ComplexLike {
  readonly real?: number;
  readonly imaginary?: number;
  readonly re?: number;
  readonly im?: number;
}

export type FFTInputElement = number | Complex | ComplexLike;
export type FFTInput = ArrayLike<FFTInputElement>;
export type FFTAlgorithm = "trivial" | "radix-2" | "mixed-radix" | "bluestein";

interface MixedRadixNode {
  readonly size: number;
  readonly radix: number;
  readonly m: number;
  readonly child: MixedRadixNode | null;
  readonly twiddleReal: Float64Array;
  readonly twiddleImaginary: Float64Array;
  readonly smallReal: Float64Array;
  readonly smallImaginary: Float64Array;
}

interface BluesteinTables {
  readonly convolutionSize: number;
  readonly plan: FFTPlan;
  readonly chirpReal: Float64Array;
  readonly chirpImaginary: Float64Array;
  readonly kernelSpectrumReal: Float64Array;
  readonly kernelSpectrumImaginary: Float64Array;
}

export function isPowerOfTwo(value: number): boolean {
  return Number.isInteger(value) && value > 0 && (value & (value - 1)) === 0;
}

export function nextPowerOfTwo(value: number): number {
  if (!Number.isInteger(value) || value < 0) {
    throw new TypeError("value must be a non-negative integer");
  }
  if (value === 0) {
    return 1;
  }
  let result = 1;
  while (result < value) {
    result *= 2;
  }
  if (!Number.isSafeInteger(result)) {
    throw new RangeError("value is too large to round up to a power of two");
  }
  return result;
}

function smoothFactors(n: number): { smooth: boolean; factors: number[] } {
  let remainder = n;
  const factors: number[] = [];
  for (const radix of [2, 3, 5]) {
    while (remainder % radix === 0) {
      factors.push(radix);
      remainder /= radix;
    }
  }
  return { smooth: remainder === 1, factors };
}

function primeFactors(n: number): number[] {
  let remainder = n;
  const factors: number[] = [];
  for (let divisor = 2; divisor * divisor <= remainder; divisor++) {
    while (remainder % divisor === 0) {
      factors.push(divisor);
      remainder /= divisor;
    }
  }
  if (remainder > 1) {
    factors.push(remainder);
  }
  return factors;
}

function buildNode(n: number, factors: readonly number[], index: number): MixedRadixNode {
  if (n === 1) {
    return {
      size: 1,
      radix: 0,
      m: 1,
      child: null,
      twiddleReal: new Float64Array(0),
      twiddleImaginary: new Float64Array(0),
      smallReal: new Float64Array(0),
      smallImaginary: new Float64Array(0),
    };
  }
  const radix = factors[index] as number;
  const m = n / radix;
  const child = buildNode(m, factors, index + 1);
  const twiddleReal = new Float64Array((radix - 1) * m);
  const twiddleImaginary = new Float64Array((radix - 1) * m);
  for (let s = 1; s < radix; s++) {
    for (let t = 0; t < m; t++) {
      const remainder = (s * t) % n;
      const angle = (-2 * Math.PI * remainder) / n;
      const position = (s - 1) * m + t;
      twiddleReal[position] = Math.cos(angle);
      twiddleImaginary[position] = Math.sin(angle);
    }
  }
  const smallReal = new Float64Array(radix * radix);
  const smallImaginary = new Float64Array(radix * radix);
  for (let s = 0; s < radix; s++) {
    for (let l = 0; l < radix; l++) {
      const remainder = (s * l) % radix;
      const angle = (-2 * Math.PI * remainder) / radix;
      smallReal[s * radix + l] = Math.cos(angle);
      smallImaginary[s * radix + l] = Math.sin(angle);
    }
  }
  return {
    size: n,
    radix,
    m,
    child,
    twiddleReal,
    twiddleImaginary,
    smallReal,
    smallImaginary,
  };
}

function runNode(
  node: MixedRadixNode,
  inReal: Float64Array,
  inImaginary: Float64Array,
  outReal: Float64Array,
  outImaginary: Float64Array,
): void {
  if (node.radix === 0) {
    outReal[0] = inReal[0] as number;
    outImaginary[0] = inImaginary[0] as number;
    return;
  }
  const { radix, m, child } = node;
  const childNode = child as MixedRadixNode;
  const transformedReal = new Float64Array(node.size);
  const transformedImaginary = new Float64Array(node.size);
  const scratchInReal = new Float64Array(m);
  const scratchInImaginary = new Float64Array(m);
  const scratchOutReal = new Float64Array(m);
  const scratchOutImaginary = new Float64Array(m);
  for (let s = 0; s < radix; s++) {
    for (let q = 0; q < m; q++) {
      const inputIndex = q * radix + s;
      scratchInReal[q] = inReal[inputIndex] as number;
      scratchInImaginary[q] = inImaginary[inputIndex] as number;
    }
    runNode(childNode, scratchInReal, scratchInImaginary, scratchOutReal, scratchOutImaginary);
    const base = s * m;
    for (let t = 0; t < m; t++) {
      transformedReal[base + t] = scratchOutReal[t] as number;
      transformedImaginary[base + t] = scratchOutImaginary[t] as number;
    }
  }
  for (let t = 0; t < m; t++) {
    for (let l = 0; l < radix; l++) {
      let sumReal = 0;
      let sumImaginary = 0;
      for (let s = 0; s < radix; s++) {
        const source = s * m + t;
        let valueReal = transformedReal[source] as number;
        let valueImaginary = transformedImaginary[source] as number;
        if (s > 0) {
          const twiddleIndex = (s - 1) * m + t;
          const twiddleR = node.twiddleReal[twiddleIndex] as number;
          const twiddleI = node.twiddleImaginary[twiddleIndex] as number;
          const productR = valueReal * twiddleR - valueImaginary * twiddleI;
          const productI = valueReal * twiddleI + valueImaginary * twiddleR;
          valueReal = productR;
          valueImaginary = productI;
        }
        const smallIndex = s * radix + l;
        const smallR = node.smallReal[smallIndex] as number;
        const smallI = node.smallImaginary[smallIndex] as number;
        sumReal += valueReal * smallR - valueImaginary * smallI;
        sumImaginary += valueReal * smallI + valueImaginary * smallR;
      }
      const outputIndex = t + m * l;
      outReal[outputIndex] = sumReal;
      outImaginary[outputIndex] = sumImaginary;
    }
  }
}

function readNumberProperty(
  value: Record<string, unknown>,
  keys: readonly string[],
  name: string,
): number {
  for (const key of keys) {
    if (value[key] !== undefined) {
      return readNumberValue(value[key], `${name}.${key}`);
    }
  }
  throw new TypeError(`${name} must contain a finite real part`);
}

function readComplexElement(
  value: unknown,
  index: number,
): { real: number; imaginary: number } {
  if (typeof value === "number") {
    if (!Number.isFinite(value)) {
      throw new TypeError(`input[${index}] must be a finite number`);
    }
    return { real: value, imaginary: 0 };
  }
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError(`input[${index}] must be a number or complex value`);
  }
  const object = value as Record<string, unknown>;
  const real = readNumberProperty(object, ["real", "re"], `input[${index}]`);
  let imaginary = 0;
  for (const key of ["imaginary", "im", "imag"]) {
    if (object[key] !== undefined) {
      imaginary = readNumberValue(object[key], `input[${index}].${key}`);
      break;
    }
  }
  return { real, imaginary };
}

export function readComplexInput(
  input: FFTInput,
  expectedLength?: number,
  name = "input",
): { real: Float64Array; imaginary: Float64Array } {
  if (
    input === null ||
    typeof input !== "object" ||
    typeof (input as { length?: unknown }).length !== "number"
  ) {
    throw new TypeError(`${name} must be an array-like of numbers or complex values`);
  }
  const length = input.length;
  if (!Number.isInteger(length) || length < 0) {
    throw new TypeError(`${name} length must be a non-negative integer`);
  }
  if (expectedLength !== undefined && length !== expectedLength) {
    throw new RangeError(`${name} must have length ${expectedLength}`);
  }
  const real = new Float64Array(length);
  const imaginary = new Float64Array(length);
  for (let index = 0; index < length; index++) {
    const value = readComplexElement(input[index], index);
    real[index] = value.real;
    imaginary[index] = value.imaginary;
  }
  return { real, imaginary };
}

function readSplitInput(
  real: ArrayLike<number>,
  imaginary: ArrayLike<number> | undefined,
  expectedLength: number,
  name: string,
): { real: Float64Array; imaginary: Float64Array } {
  const realValues = readFiniteArray(real, `${name}.real`, expectedLength);
  const imaginaryValues =
    imaginary === undefined
      ? new Float64Array(expectedLength)
      : readFiniteArray(imaginary, `${name}.imaginary`, expectedLength);
  return { real: realValues, imaginary: imaginaryValues };
}

export function writeComplexOutput(
  real: Float64Array,
  imaginary: Float64Array,
  out?: Complex[],
): Complex[] {
  const length = real.length;
  if (out === undefined) {
    const result = new Array<Complex>(length);
    for (let index = 0; index < length; index++) {
      result[index] = new Complex(real[index] as number, imaginary[index] as number);
    }
    return result;
  }
  if (!Array.isArray(out)) {
    throw new TypeError("out must be an array of Complex values");
  }
  if (out.length !== length) {
    throw new RangeError(`out must have length ${length}`);
  }
  for (let index = 0; index < length; index++) {
    out[index] = new Complex(real[index] as number, imaginary[index] as number);
  }
  return out;
}

/**
 * Reusable complex FFT plan. Forward DFTs are unnormalized and inverse DFTs
 * divide by the transform length. Power-of-two and 5-smooth lengths use
 * mixed-radix Cooley-Tukey stages; all other lengths use Bluestein's
 * convolution algorithm.
 */
export class FFTPlan {
  readonly size: number;
  readonly algorithm: FFTAlgorithm;
  private readonly _factors: number[];
  private readonly _radices: number[];
  private readonly _bluesteinSize: number | undefined;
  private readonly _node: MixedRadixNode | undefined;
  private readonly _bluestein: BluesteinTables | undefined;

  constructor(size: number) {
    const n = assertDimension(size, "size");
    this.size = n;
    if (n === 0 || n === 1) {
      this.algorithm = "trivial";
      this._factors = [];
      this._radices = [];
      this._bluesteinSize = undefined;
      this._node = undefined;
      this._bluestein = undefined;
      return;
    }
    const smooth = smoothFactors(n);
    this._factors = primeFactors(n);
    if (smooth.smooth) {
      this._radices = smooth.factors.slice();
      this.algorithm = isPowerOfTwo(n) ? "radix-2" : "mixed-radix";
      this._node = buildNode(n, smooth.factors, 0);
      this._bluesteinSize = undefined;
      this._bluestein = undefined;
      return;
    }
    this.algorithm = "bluestein";
    this._radices = [];
    this._node = undefined;
    const convolutionSize = nextPowerOfTwo(2 * n - 1);
    this._bluesteinSize = convolutionSize;
    const plan = new FFTPlan(convolutionSize);
    const chirpReal = new Float64Array(n);
    const chirpImaginary = new Float64Array(n);
    const period = 2 * n;
    for (let index = 0; index < n; index++) {
      const remainder = (index * index) % period;
      const angle = (-Math.PI * remainder) / n;
      chirpReal[index] = Math.cos(angle);
      chirpImaginary[index] = Math.sin(angle);
    }
    const kernelReal = new Float64Array(convolutionSize);
    const kernelImaginary = new Float64Array(convolutionSize);
    for (let index = 0; index < n; index++) {
      kernelReal[index] = chirpReal[index] as number;
      kernelImaginary[index] = -(chirpImaginary[index] as number);
    }
    for (let index = 1; index < n; index++) {
      const position = convolutionSize - index;
      kernelReal[position] = chirpReal[index] as number;
      kernelImaginary[position] = -(chirpImaginary[index] as number);
    }
    const kernelSpectrum = plan.forwardSplit(kernelReal, kernelImaginary);
    this._bluestein = {
      convolutionSize,
      plan,
      chirpReal,
      chirpImaginary,
      kernelSpectrumReal: kernelSpectrum.real,
      kernelSpectrumImaginary: kernelSpectrum.imaginary,
    };
  }

  static forSize(size: number): FFTPlan {
    return new FFTPlan(size);
  }

  get length(): number {
    return this.size;
  }

  get factors(): number[] {
    return this._factors.slice();
  }

  get radices(): number[] {
    return this._radices.slice();
  }

  get bluesteinSize(): number | undefined {
    return this._bluesteinSize;
  }

  private runForwardRaw(
    inputReal: Float64Array,
    inputImaginary: Float64Array,
  ): { real: Float64Array; imaginary: Float64Array } {
    const n = this.size;
    if (n === 0) {
      return { real: new Float64Array(0), imaginary: new Float64Array(0) };
    }
    if (n === 1) {
      return {
        real: new Float64Array([inputReal[0] as number]),
        imaginary: new Float64Array([inputImaginary[0] as number]),
      };
    }
    if (this._node !== undefined) {
      const resultReal = new Float64Array(n);
      const resultImaginary = new Float64Array(n);
      runNode(this._node, inputReal, inputImaginary, resultReal, resultImaginary);
      return { real: resultReal, imaginary: resultImaginary };
    }
    const tables = this._bluestein as BluesteinTables;
    const m = tables.convolutionSize;
    const aReal = new Float64Array(m);
    const aImaginary = new Float64Array(m);
    for (let index = 0; index < n; index++) {
      const xr = inputReal[index] as number;
      const xi = inputImaginary[index] as number;
      const cr = tables.chirpReal[index] as number;
      const ci = tables.chirpImaginary[index] as number;
      aReal[index] = xr * cr - xi * ci;
      aImaginary[index] = xr * ci + xi * cr;
    }
    const transformed = tables.plan.forwardSplit(aReal, aImaginary);
    for (let index = 0; index < m; index++) {
      const ar = transformed.real[index] as number;
      const ai = transformed.imaginary[index] as number;
      const br = tables.kernelSpectrumReal[index] as number;
      const bi = tables.kernelSpectrumImaginary[index] as number;
      transformed.real[index] = ar * br - ai * bi;
      transformed.imaginary[index] = ar * bi + ai * br;
    }
    const convolved = tables.plan.inverseSplit(
      transformed.real,
      transformed.imaginary,
    );
    const resultReal = new Float64Array(n);
    const resultImaginary = new Float64Array(n);
    for (let index = 0; index < n; index++) {
      const vr = convolved.real[index] as number;
      const vi = convolved.imaginary[index] as number;
      const cr = tables.chirpReal[index] as number;
      const ci = tables.chirpImaginary[index] as number;
      resultReal[index] = vr * cr - vi * ci;
      resultImaginary[index] = vr * ci + vi * cr;
    }
    return { real: resultReal, imaginary: resultImaginary };
  }

  /** Forward complex transform using split real/imaginary input arrays. */
  forwardSplit(
    real: ArrayLike<number>,
    imaginary?: ArrayLike<number>,
  ): { real: Float64Array; imaginary: Float64Array } {
    const input = readSplitInput(real, imaginary, this.size, "input");
    return this.runForwardRaw(input.real, input.imaginary);
  }

  /** Inverse complex transform (scaled by 1/size) using split input arrays. */
  inverseSplit(
    real: ArrayLike<number>,
    imaginary?: ArrayLike<number>,
  ): { real: Float64Array; imaginary: Float64Array } {
    const input = readSplitInput(real, imaginary, this.size, "input");
    if (this.size === 0) {
      return { real: new Float64Array(0), imaginary: new Float64Array(0) };
    }
    for (let index = 0; index < this.size; index++) {
      input.imaginary[index] = -(input.imaginary[index] as number);
    }
    const transformed = this.runForwardRaw(input.real, input.imaginary);
    const scale = 1 / this.size;
    for (let index = 0; index < this.size; index++) {
      transformed.real[index] = (transformed.real[index] as number) * scale;
      transformed.imaginary[index] = -(transformed.imaginary[index] as number) * scale;
    }
    return transformed;
  }

  /** Unnormalized forward DFT. Numbers are treated as zero-imaginary values. */
  forward(input: FFTInput, out?: Complex[]): Complex[] {
    const values = readComplexInput(input, this.size);
    const result = this.runForwardRaw(values.real, values.imaginary);
    return writeComplexOutput(result.real, result.imaginary, out);
  }

  /** Inverse DFT, dividing every bin by the transform size. */
  inverse(input: FFTInput, out?: Complex[]): Complex[] {
    const values = readComplexInput(input, this.size);
    const result = this.inverseSplit(values.real, values.imaginary);
    return writeComplexOutput(result.real, result.imaginary, out);
  }

  transform(input: FFTInput, out?: Complex[]): Complex[] {
    return this.forward(input, out);
  }

  validate(): true | string {
    if (!Number.isInteger(this.size) || this.size < 0) {
      return "size must be a non-negative integer";
    }
    if (this.algorithm === "bluestein") {
      const tables = this._bluestein;
      if (tables === undefined) {
        return "missing Bluestein tables";
      }
      if (tables.convolutionSize < 2 * this.size - 1) {
        return "Bluestein convolution size is too small";
      }
      if (
        tables.chirpReal.length !== this.size ||
        tables.chirpImaginary.length !== this.size ||
        tables.kernelSpectrumReal.length !== tables.convolutionSize ||
        tables.kernelSpectrumImaginary.length !== tables.convolutionSize
      ) {
        return "Bluestein table length mismatch";
      }
      if (tables.plan.validate() !== true) {
        return "Bluestein inner plan is invalid";
      }
    } else if (this._node !== undefined) {
      if (this._node.size !== this.size) {
        return "mixed-radix tree size mismatch";
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("FFTPlan", { size: this.size });
  }

  static deserialize(json: unknown): FFTPlan {
    const record = parseSerialized(json, "FFTPlan");
    return new FFTPlan(readSerializedDimension(record, "size"));
  }
}

/** Convenience one-shot forward DFT using a fresh plan for the input length. */
export function fft(input: FFTInput): Complex[] {
  return new FFTPlan(input.length).forward(input);
}

/** Convenience one-shot inverse DFT using a fresh plan for the input length. */
export function ifft(input: FFTInput): Complex[] {
  return new FFTPlan(input.length).inverse(input);
}
