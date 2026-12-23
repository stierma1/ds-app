import { parseSerialized, serializeRecord } from "../core/index.ts";
import { Complex } from "./complex.ts";
import {
  FFTPlan,
  type FFTAlgorithm,
  type FFTInput,
  readComplexInput,
  writeComplexOutput,
} from "./fft.ts";
import {
  assertDimension,
  prepareOutput,
  readFiniteArray,
  readSerializedDimension,
} from "./support.ts";

export interface RealFFTOptions {
  readonly twoSided?: boolean;
}

/**
 * Real-input FFT plan. By default `forward` returns the packed
 * nonnegative-frequency spectrum of length `floor(n / 2) + 1`; set
 * `twoSided: true` to retain all `n` bins. `inverse` accepts either packing and
 * returns `n` real samples, scaling by `1 / n`.
 */
export class RealFFTPlan {
  readonly size: number;
  readonly twoSided: boolean;
  private readonly _fullPlan: FFTPlan;
  private readonly _halfPlan: FFTPlan | undefined;

  constructor(size: number, options: RealFFTOptions = {}) {
    this.size = assertDimension(size, "size");
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    const twoSided = options.twoSided ?? false;
    if (typeof twoSided !== "boolean") {
      throw new TypeError("twoSided must be a boolean");
    }
    this.twoSided = twoSided;
    this._fullPlan = new FFTPlan(this.size);
    this._halfPlan =
      this.size >= 2 && this.size % 2 === 0
        ? new FFTPlan(this.size / 2)
        : undefined;
  }

  static forSize(size: number, options?: RealFFTOptions): RealFFTPlan {
    return new RealFFTPlan(size, options);
  }

  get binCount(): number {
    if (this.size === 0) {
      return 0;
    }
    if (this.twoSided) {
      return this.size;
    }
    return Math.floor(this.size / 2) + 1;
  }

  get bins(): number {
    return this.binCount;
  }

  get oneSided(): boolean {
    return !this.twoSided;
  }

  get algorithm(): FFTAlgorithm {
    return this._fullPlan.algorithm;
  }

  /** Forward real transform in split real/imaginary arrays of length `binCount`. */
  forwardSplit(input: ArrayLike<number>): { real: Float64Array; imaginary: Float64Array } {
    const values = readFiniteArray(input, "input", this.size);
    const n = this.size;
    if (n === 0) {
      return { real: new Float64Array(0), imaginary: new Float64Array(0) };
    }
    if (n % 2 !== 0) {
      const transformed = this._fullPlan.forwardSplit(values);
      if (this.twoSided) {
        return transformed;
      }
      const bins = Math.floor(n / 2) + 1;
      return {
        real: transformed.real.slice(0, bins),
        imaginary: transformed.imaginary.slice(0, bins),
      };
    }
    const m = n / 2;
    const packedReal = new Float64Array(m);
    const packedImaginary = new Float64Array(m);
    for (let index = 0; index < m; index++) {
      packedReal[index] = values[2 * index] as number;
      packedImaginary[index] = values[2 * index + 1] as number;
    }
    const halfPlan = this._halfPlan as FFTPlan;
    const transformed = halfPlan.forwardSplit(packedReal, packedImaginary);
    const zReal = transformed.real;
    const zImaginary = transformed.imaginary;
    const outputReal = new Float64Array(this.binCount);
    const outputImaginary = new Float64Array(this.binCount);
    const twoPiOverN = (2 * Math.PI) / n;
    for (let k = 0; k < m; k++) {
      const mirror = (m - k) % m;
      const zr = zReal[k] as number;
      const zi = zImaginary[k] as number;
      const mr = zReal[mirror] as number;
      const mi = -(zImaginary[mirror] as number);
      const evenReal = (zr + mr) / 2;
      const evenImaginary = (zi + mi) / 2;
      const oddReal = (zi - mi) / 2;
      const oddImaginary = -(zr - mr) / 2;
      const angle = -twoPiOverN * k;
      const wr = Math.cos(angle);
      const wi = Math.sin(angle);
      outputReal[k] = evenReal + wr * oddReal - wi * oddImaginary;
      outputImaginary[k] = evenImaginary + wr * oddImaginary + wi * oddReal;
    }
    const nyquist = (zReal[0] as number) - (zImaginary[0] as number);
    outputReal[m] = nyquist;
    outputImaginary[m] = 0;
    if (this.twoSided) {
      for (let k = m + 1; k < n; k++) {
        const mirror = n - k;
        outputReal[k] = outputReal[mirror] as number;
        outputImaginary[k] = -(outputImaginary[mirror] as number);
      }
    }
    return { real: outputReal, imaginary: outputImaginary };
  }

  /** Forward real transform; numbers are real and output bins are `Complex` values. */
  forward(input: ArrayLike<number>, out?: Complex[]): Complex[] {
    const result = this.forwardSplit(input);
    return writeComplexOutput(result.real, result.imaginary, out);
  }

  /** Inverse transform from `binCount` complex bins to `size` real samples. */
  inverse(input: ArrayLike<Complex | number> | FFTInput, out?: Float64Array): Float64Array {
    const expectedBins = this.binCount;
    const values = readComplexInput(input as FFTInput, expectedBins, "input");
    const n = this.size;
    const destination = prepareOutput(out, n);
    if (n === 0) {
      return destination;
    }
    const fullReal = new Float64Array(n);
    const fullImaginary = new Float64Array(n);
    if (this.twoSided) {
      fullReal.set(values.real);
      fullImaginary.set(values.imaginary);
    } else {
      const bins = Math.floor(n / 2) + 1;
      for (let k = 0; k < bins; k++) {
        fullReal[k] = values.real[k] as number;
        fullImaginary[k] = values.imaginary[k] as number;
      }
      for (let k = 1; k < bins; k++) {
        const mirror = n - k;
        if (mirror === k) {
          continue;
        }
        fullReal[mirror] = values.real[k] as number;
        fullImaginary[mirror] = -(values.imaginary[k] as number);
      }
    }
    const inverse = this._fullPlan.inverseSplit(fullReal, fullImaginary);
    destination.set(inverse.real);
    return destination;
  }

  transform(input: ArrayLike<number>, out?: Complex[]): Complex[] {
    return this.forward(input, out);
  }

  inverseTransform(input: FFTInput, out?: Float64Array): Float64Array {
    return this.inverse(input, out);
  }

  validate(): true | string {
    if (!Number.isInteger(this.size) || this.size < 0) {
      return "size must be a non-negative integer";
    }
    if (typeof this.twoSided !== "boolean") {
      return "twoSided must be a boolean";
    }
    if (this._fullPlan.validate() !== true) {
      return "full FFT plan is invalid";
    }
    if (this._halfPlan !== undefined && this._halfPlan.validate() !== true) {
      return "half FFT plan is invalid";
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("RealFFTPlan", {
      size: this.size,
      twoSided: this.twoSided,
    });
  }

  static deserialize(json: unknown): RealFFTPlan {
    const record = parseSerialized(json, "RealFFTPlan");
    const size = readSerializedDimension(record, "size");
    const twoSided = record.twoSided;
    if (typeof twoSided !== "boolean") {
      throw new TypeError("twoSided must be a boolean");
    }
    return new RealFFTPlan(size, { twoSided });
  }
}
