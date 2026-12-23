import { parseSerialized, readString, serializeRecord } from "../core/index.ts";
import { FFTPlan } from "./fft.ts";
import {
  assertDimension,
  prepareOutput,
  readFiniteArray,
  readSerializedDimension,
} from "./support.ts";

export type DCTType = 1 | 2 | 3 | 4;
export type DCTNormalization = "orthonormal" | "unnormalized";

export interface DCTOptions {
  readonly type?: DCTType;
  readonly normalization?: DCTNormalization;
  readonly norm?: DCTNormalization;
  readonly orthonormal?: boolean;
}

function assertDCTType(value: unknown): DCTType {
  if (value !== 1 && value !== 2 && value !== 3 && value !== 4) {
    throw new TypeError("type must be 1, 2, 3, or 4");
  }
  return value;
}

function assertNormalization(value: unknown): DCTNormalization {
  if (value !== "orthonormal" && value !== "unnormalized") {
    throw new TypeError("normalization must be 'orthonormal' or 'unnormalized'");
  }
  return value;
}

function finish(values: Float64Array, out?: Float64Array): Float64Array {
  const destination = prepareOutput(out, values.length);
  destination.set(values);
  return destination;
}

/**
 * Reusable discrete cosine transform plan for DCT variants I–IV. The default
 * is the orthonormal DCT-II used by compression and spectral feature
 * extraction. Forward and inverse both accept an optional destination array.
 */
export class DCTPlan {
  readonly size: number;
  readonly type: DCTType;
  readonly normalization: DCTNormalization;
  private readonly _plan: FFTPlan | undefined;

  constructor(size: number, options: DCTOptions = {}) {
    this.size = assertDimension(size, "size");
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    this.type = assertDCTType(options.type ?? 2);
    const booleanNormalization =
      options.orthonormal === undefined
        ? undefined
        : typeof options.orthonormal === "boolean"
          ? options.orthonormal
            ? ("orthonormal" as const)
            : ("unnormalized" as const)
          : (() => {
              throw new TypeError("orthonormal must be a boolean");
            })();
    const normalizationOption =
      options.normalization ??
      options.norm ??
      booleanNormalization ??
      "orthonormal";
    this.normalization = assertNormalization(normalizationOption);
    if (this.type === 1) {
      if (this.size < 2) {
        throw new RangeError("DCT-I requires size at least 2");
      }
      this._plan = new FFTPlan(2 * (this.size - 1));
    } else if (this.type === 2 || this.type === 3) {
      this._plan = new FFTPlan(2 * this.size);
    } else {
      this._plan = new FFTPlan(4 * this.size);
    }
  }

  static forSize(size: number, options?: DCTOptions): DCTPlan {
    return new DCTPlan(size, options);
  }

  get norm(): DCTNormalization {
    return this.normalization;
  }

  private dct2Raw(values: Float64Array): Float64Array {
    const n = this.size;
    const result = new Float64Array(n);
    if (n === 0) {
      return result;
    }
    const padded = new Float64Array(2 * n);
    padded.set(values);
    const transformed = (this._plan as FFTPlan).forwardSplit(padded);
    for (let k = 0; k < n; k++) {
      const angle = (Math.PI * k) / (2 * n);
      const cosine = Math.cos(angle);
      const sine = Math.sin(angle);
      result[k] =
        cosine * (transformed.real[k] as number) +
        sine * (transformed.imaginary[k] as number);
    }
    return result;
  }

  private dct3FromWeights(weights: Float64Array): Float64Array {
    const n = this.size;
    const result = new Float64Array(n);
    if (n === 0) {
      return result;
    }
    const paddedReal = new Float64Array(2 * n);
    const paddedImaginary = new Float64Array(2 * n);
    for (let k = 0; k < n; k++) {
      const angle = (Math.PI * k) / (2 * n);
      const cosine = Math.cos(angle);
      const sine = Math.sin(angle);
      const value = weights[k] as number;
      paddedReal[k] = cosine * value;
      paddedImaginary[k] = -sine * value;
    }
    const transformed = (this._plan as FFTPlan).forwardSplit(
      paddedReal,
      paddedImaginary,
    );
    for (let m = 0; m < n; m++) {
      result[m] = transformed.real[m] as number;
    }
    return result;
  }

  private dct3Raw(values: Float64Array): Float64Array {
    const n = this.size;
    const weights = new Float64Array(n);
    for (let k = 0; k < n; k++) {
      weights[k] = (k === 0 ? 1 : 2) * (values[k] as number);
    }
    return this.dct3FromWeights(weights);
  }

  private dct3Orthonormal(values: Float64Array): Float64Array {
    const n = this.size;
    const weights = new Float64Array(n);
    const scale = Math.sqrt(2 / n);
    for (let k = 0; k < n; k++) {
      weights[k] = (k === 0 ? 1 / Math.sqrt(n) : scale) * (values[k] as number);
    }
    return this.dct3FromWeights(weights);
  }

  private dct1Raw(values: Float64Array): Float64Array {
    const n = this.size;
    const result = new Float64Array(n);
    const extensionLength = 2 * (n - 1);
    const extension = new Float64Array(extensionLength);
    for (let index = 0; index < n; index++) {
      extension[index] = values[index] as number;
    }
    for (let offset = 1; offset <= n - 2; offset++) {
      extension[n - 1 + offset] = values[n - 1 - offset] as number;
    }
    const transformed = (this._plan as FFTPlan).forwardSplit(extension);
    for (let k = 0; k < n; k++) {
      result[k] = transformed.real[k] as number;
    }
    return result;
  }

  private dct4Raw(values: Float64Array): Float64Array {
    const n = this.size;
    const result = new Float64Array(n);
    if (n === 0) {
      return result;
    }
    const padded = new Float64Array(4 * n);
    padded.set(values);
    const transformed = (this._plan as FFTPlan).forwardSplit(padded);
    const denominator = 4 * n;
    for (let k = 0; k < n; k++) {
      const bin = 2 * k + 1;
      const angle = (Math.PI * bin) / denominator;
      const cosine = Math.cos(angle);
      const sine = Math.sin(angle);
      result[k] =
        cosine * (transformed.real[bin] as number) +
        sine * (transformed.imaginary[bin] as number);
    }
    return result;
  }

  private forwardValues(values: Float64Array): Float64Array {
    const n = this.size;
    if (n === 0) {
      return new Float64Array(0);
    }
    const orthonormal = this.normalization === "orthonormal";
    switch (this.type) {
      case 1: {
        if (!orthonormal) {
          return this.dct1Raw(values);
        }
        const scaled = new Float64Array(n);
        for (let index = 0; index < n; index++) {
          const isEndpoint = index === 0 || index === n - 1;
          scaled[index] = (values[index] as number) * (isEndpoint ? 1 : Math.SQRT1_2);
        }
        const raw = this.dct1Raw(scaled);
        const normalization = 1 / Math.sqrt(2 * (n - 1));
        for (let k = 0; k < n; k++) {
          const isEndpoint = k === 0 || k === n - 1;
          const outputWeight = isEndpoint ? 1 : Math.SQRT2;
          raw[k] = (raw[k] as number) * outputWeight * normalization;
        }
        return raw;
      }
      case 2: {
        const raw = this.dct2Raw(values);
        if (!orthonormal) {
          return raw;
        }
        const scale = Math.sqrt(2 / n);
        for (let k = 0; k < n; k++) {
          raw[k] = (raw[k] as number) * (k === 0 ? 1 / Math.sqrt(n) : scale);
        }
        return raw;
      }
      case 3: {
        return orthonormal
          ? this.dct3Orthonormal(values)
          : this.dct3Raw(values);
      }
      case 4: {
        const raw = this.dct4Raw(values);
        if (!orthonormal) {
          return raw;
        }
        const scale = Math.sqrt(2 / n);
        for (let k = 0; k < n; k++) {
          raw[k] = (raw[k] as number) * scale;
        }
        return raw;
      }
    }
  }

  private inverseValues(values: Float64Array): Float64Array {
    const n = this.size;
    if (n === 0) {
      return new Float64Array(0);
    }
    const orthonormal = this.normalization === "orthonormal";
    switch (this.type) {
      case 1: {
        if (orthonormal) {
          const scaled = new Float64Array(n);
          for (let index = 0; index < n; index++) {
            const isEndpoint = index === 0 || index === n - 1;
            scaled[index] =
              (values[index] as number) * (isEndpoint ? 1 : Math.SQRT1_2);
          }
          const raw = this.dct1Raw(scaled);
          const normalization = 1 / Math.sqrt(2 * (n - 1));
          for (let k = 0; k < n; k++) {
            const isEndpoint = k === 0 || k === n - 1;
            const outputWeight = isEndpoint ? 1 : Math.SQRT2;
            raw[k] = (raw[k] as number) * outputWeight * normalization;
          }
          return raw;
        }
        const raw = this.dct1Raw(values);
        const scale = 1 / (2 * (n - 1));
        for (let k = 0; k < n; k++) {
          raw[k] = (raw[k] as number) * scale;
        }
        return raw;
      }
      case 2: {
        if (orthonormal) {
          return this.dct3Orthonormal(values);
        }
        const raw = this.dct3Raw(values);
        const scale = 1 / n;
        for (let k = 0; k < n; k++) {
          raw[k] = (raw[k] as number) * scale;
        }
        return raw;
      }
      case 3: {
        if (orthonormal) {
          const raw = this.dct2Raw(values);
          const scale = Math.sqrt(2 / n);
          for (let k = 0; k < n; k++) {
            raw[k] = (raw[k] as number) * (k === 0 ? 1 / Math.sqrt(n) : scale);
          }
          return raw;
        }
        const raw = this.dct2Raw(values);
        const scale = 1 / n;
        for (let k = 0; k < n; k++) {
          raw[k] = (raw[k] as number) * scale;
        }
        return raw;
      }
      case 4: {
        const raw = this.dct4Raw(values);
        if (orthonormal) {
          const scale = Math.sqrt(2 / n);
          for (let k = 0; k < n; k++) {
            raw[k] = (raw[k] as number) * scale;
          }
          return raw;
        }
        const scale = 2 / n;
        for (let k = 0; k < n; k++) {
          raw[k] = (raw[k] as number) * scale;
        }
        return raw;
      }
    }
  }

  forward(input: ArrayLike<number>, out?: Float64Array): Float64Array {
    const values = readFiniteArray(input, "input", this.size);
    return finish(this.forwardValues(values), out);
  }

  inverse(input: ArrayLike<number>, out?: Float64Array): Float64Array {
    const values = readFiniteArray(input, "input", this.size);
    return finish(this.inverseValues(values), out);
  }

  transform(input: ArrayLike<number>, out?: Float64Array): Float64Array {
    return this.forward(input, out);
  }

  validate(): true | string {
    if (!Number.isInteger(this.size) || this.size < 0) {
      return "size must be a non-negative integer";
    }
    if (this.type !== 1 && this.type !== 2 && this.type !== 3 && this.type !== 4) {
      return "type must be 1, 2, 3, or 4";
    }
    if (
      this.normalization !== "orthonormal" &&
      this.normalization !== "unnormalized"
    ) {
      return "normalization must be orthonormal or unnormalized";
    }
    if (this.type === 1 && this.size < 2) {
      return "DCT-I requires size at least 2";
    }
    if (this._plan !== undefined && this._plan.validate() !== true) {
      return "backing FFT plan is invalid";
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("DCTPlan", {
      size: this.size,
      dctType: this.type,
      normalization: this.normalization,
    });
  }

  static deserialize(json: unknown): DCTPlan {
    const record = parseSerialized(json, "DCTPlan");
    const size = readSerializedDimension(record, "size");
    const type = assertDCTType(record.dctType);
    const normalization = assertNormalization(readString(record, "normalization"));
    return new DCTPlan(size, { type, normalization });
  }
}

/** Convenience one-shot DCT. */
export function dct(input: ArrayLike<number>, options?: DCTOptions): Float64Array {
  return new DCTPlan(input.length, options).forward(input);
}

/** Convenience one-shot inverse DCT. */
export function idct(input: ArrayLike<number>, options?: DCTOptions): Float64Array {
  return new DCTPlan(input.length, options).inverse(input);
}
