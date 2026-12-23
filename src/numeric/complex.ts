import { parseSerialized, readNumber, serializeRecord } from "../core/index.ts";

/** Immutable double-precision complex number used by spectral and eigen query results. */
export class Complex {
  readonly real: number;
  readonly imaginary: number;

  constructor(real = 0, imaginary = 0) {
    if (typeof real !== "number" || !Number.isFinite(real)) {
      throw new TypeError("real must be a finite number");
    }
    if (typeof imaginary !== "number" || !Number.isFinite(imaginary)) {
      throw new TypeError("imaginary must be a finite number");
    }
    this.real = real;
    this.imaginary = imaginary;
  }

  static from(real: number, imaginary = 0): Complex {
    return new Complex(real, imaginary);
  }

  get re(): number {
    return this.real;
  }

  get im(): number {
    return this.imaginary;
  }

  add(other: Complex): Complex {
    return new Complex(this.real + other.real, this.imaginary + other.imaginary);
  }

  sub(other: Complex): Complex {
    return new Complex(this.real - other.real, this.imaginary - other.imaginary);
  }

  mul(other: Complex): Complex {
    return new Complex(
      this.real * other.real - this.imaginary * other.imaginary,
      this.real * other.imaginary + this.imaginary * other.real,
    );
  }

  div(other: Complex): Complex {
    const denominator = other.real * other.real + other.imaginary * other.imaginary;
    if (denominator === 0) {
      throw new RangeError("complex division by zero");
    }
    return new Complex(
      (this.real * other.real + this.imaginary * other.imaginary) / denominator,
      (this.imaginary * other.real - this.real * other.imaginary) / denominator,
    );
  }

  scale(factor: number): Complex {
    if (typeof factor !== "number" || !Number.isFinite(factor)) {
      throw new TypeError("factor must be a finite number");
    }
    return new Complex(this.real * factor, this.imaginary * factor);
  }

  neg(): Complex {
    return new Complex(-this.real, -this.imaginary);
  }

  conjugate(): Complex {
    return new Complex(this.real, -this.imaginary);
  }

  abs(): number {
    return Math.hypot(this.real, this.imaginary);
  }

  arg(): number {
    return Math.atan2(this.imaginary, this.real);
  }

  isReal(tolerance = 0): boolean {
    if (typeof tolerance !== "number" || !Number.isFinite(tolerance) || tolerance < 0) {
      throw new RangeError("tolerance must be a non-negative finite number");
    }
    return Math.abs(this.imaginary) <= tolerance;
  }

  equals(other: Complex, tolerance = 0): boolean {
    return (
      Math.abs(this.real - other.real) <= tolerance &&
      Math.abs(this.imaginary - other.imaginary) <= tolerance
    );
  }

  toString(): string {
    if (this.imaginary === 0) {
      return String(this.real);
    }
    const sign = this.imaginary < 0 ? "-" : "+";
    return `${this.real}${sign}${Math.abs(this.imaginary)}i`;
  }

  serialize(): string {
    return serializeRecord("Complex", {
      real: this.real,
      imaginary: this.imaginary,
    });
  }

  static deserialize(json: unknown): Complex {
    const record = parseSerialized(json, "Complex");
    return new Complex(readNumber(record, "real"), readNumber(record, "imaginary"));
  }
}
