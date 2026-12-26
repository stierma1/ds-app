import {
  parseSerialized,
  readNumber,
  serializeRecord,
} from "../core/index.ts";
import {
  assertFiniteNumber,
  assertNonNegativeFinite,
  type DerivativeReport,
} from "./support.ts";

export type DualOperand = number | Dual;

function coerceOperand(value: DualOperand, name = "other"): Dual {
  if (value instanceof Dual) {
    return value;
  }
  return new Dual(assertFiniteNumber(value, name), 0);
}

/**
 * Dual number `value + derivative · ε` with `ε² = 0`. Arithmetic follows the
 * chain rule in one forward pass and is exact up to floating-point rounding.
 */
export class Dual {
  readonly value: number;
  readonly derivative: number;

  constructor(value: number, derivative = 0) {
    const checkedValue = assertFiniteNumber(value, "value");
    const checkedDerivative = assertFiniteNumber(derivative, "derivative");
    this.value = checkedValue === 0 ? 0 : checkedValue;
    this.derivative = checkedDerivative === 0 ? 0 : checkedDerivative;
  }

  static constant(value: number): Dual {
    return new Dual(assertFiniteNumber(value, "value"), 0);
  }

  static variable(value: number, derivative = 1): Dual {
    return new Dual(value, derivative);
  }

  static from(value: number, derivative = 0): Dual {
    return new Dual(value, derivative);
  }

  static of(value: number, derivative = 0): Dual {
    return new Dual(value, derivative);
  }

  static deserialize(json: unknown): Dual {
    const record = parseSerialized(json, "Dual");
    return new Dual(readNumber(record, "value"), readNumber(record, "derivative"));
  }

  get val(): number {
    return this.value;
  }

  get deriv(): number {
    return this.derivative;
  }

  get d(): number {
    return this.derivative;
  }

  clone(): Dual {
    return new Dual(this.value, this.derivative);
  }

  add(other: DualOperand): Dual {
    const right = coerceOperand(other);
    return new Dual(
      this.value + right.value,
      this.derivative + right.derivative,
    );
  }

  plus(other: DualOperand): Dual {
    return this.add(other);
  }

  sub(other: DualOperand): Dual {
    const right = coerceOperand(other);
    return new Dual(
      this.value - right.value,
      this.derivative - right.derivative,
    );
  }

  minus(other: DualOperand): Dual {
    return this.sub(other);
  }

  mul(other: DualOperand): Dual {
    const right = coerceOperand(other);
    return new Dual(
      this.value * right.value,
      this.derivative * right.value + this.value * right.derivative,
    );
  }

  times(other: DualOperand): Dual {
    return this.mul(other);
  }

  multiply(other: DualOperand): Dual {
    return this.mul(other);
  }

  div(other: DualOperand): Dual {
    const right = coerceOperand(other);
    if (right.value === 0) {
      throw new RangeError("Dual division by zero");
    }
    const denominator = right.value * right.value;
    return new Dual(
      this.value / right.value,
      (this.derivative * right.value - this.value * right.derivative) /
        denominator,
    );
  }

  divide(other: DualOperand): Dual {
    return this.div(other);
  }

  neg(): Dual {
    return new Dual(-this.value, -this.derivative);
  }

  negate(): Dual {
    return this.neg();
  }

  scale(factor: number): Dual {
    const checked = assertFiniteNumber(factor, "factor");
    return new Dual(this.value * checked, this.derivative * checked);
  }

  reciprocal(): Dual {
    if (this.value === 0) {
      throw new RangeError("Dual reciprocal is undefined at zero");
    }
    const squared = this.value * this.value;
    return new Dual(1 / this.value, -this.derivative / squared);
  }

  inverse(): Dual {
    return this.reciprocal();
  }

  pow(exponent: DualOperand): Dual {
    if (exponent instanceof Dual) {
      if (this.value <= 0) {
        throw new RangeError("Dual dual-exponent power requires a positive base");
      }
      return exponent.mul(this.log()).exp();
    }
    const power = assertFiniteNumber(exponent, "exponent");
    if (power === 0) {
      return new Dual(1, 0);
    }
    if (Number.isInteger(power)) {
      if (power < 0 && this.value === 0) {
        throw new RangeError("Dual negative power is undefined at zero");
      }
      if (power === 1) {
        return this.clone();
      }
      const result = Math.pow(this.value, power);
      const derivative =
        power === 1
          ? this.derivative
          : power * Math.pow(this.value, power - 1) * this.derivative;
      return new Dual(result, derivative);
    }
    if (this.value <= 0) {
      throw new RangeError(
        "Dual non-integer power requires a positive base",
      );
    }
    const result = Math.pow(this.value, power);
    return new Dual(
      result,
      power * Math.pow(this.value, power - 1) * this.derivative,
    );
  }

  power(exponent: DualOperand): Dual {
    return this.pow(exponent);
  }

  sqrt(): Dual {
    if (this.value < 0) {
      throw new RangeError("Dual sqrt requires a non-negative value");
    }
    if (this.value === 0) {
      if (this.derivative !== 0) {
        throw new RangeError("Dual sqrt derivative is undefined at zero");
      }
      return new Dual(0, 0);
    }
    const result = Math.sqrt(this.value);
    return new Dual(result, this.derivative / (2 * result));
  }

  cbrt(): Dual {
    if (this.value === 0) {
      if (this.derivative !== 0) {
        throw new RangeError("Dual cbrt derivative is undefined at zero");
      }
      return new Dual(0, 0);
    }
    const result = Math.cbrt(this.value);
    return new Dual(result, this.derivative / (3 * result * result));
  }

  exp(): Dual {
    const result = Math.exp(this.value);
    return new Dual(result, result * this.derivative);
  }

  log(): Dual {
    if (this.value <= 0) {
      throw new RangeError("Dual log requires a positive value");
    }
    return new Dual(Math.log(this.value), this.derivative / this.value);
  }

  ln(): Dual {
    return this.log();
  }

  log2(): Dual {
    if (this.value <= 0) {
      throw new RangeError("Dual log2 requires a positive value");
    }
    return new Dual(
      Math.log2(this.value),
      this.derivative / (this.value * Math.LN2),
    );
  }

  log10(): Dual {
    if (this.value <= 0) {
      throw new RangeError("Dual log10 requires a positive value");
    }
    return new Dual(
      Math.log10(this.value),
      this.derivative / (this.value * Math.LN10),
    );
  }

  sin(): Dual {
    return new Dual(
      Math.sin(this.value),
      Math.cos(this.value) * this.derivative,
    );
  }

  cos(): Dual {
    return new Dual(
      Math.cos(this.value),
      -Math.sin(this.value) * this.derivative,
    );
  }

  tan(): Dual {
    const cosine = Math.cos(this.value);
    if (cosine === 0) {
      throw new RangeError("Dual tan is undefined at this point");
    }
    return new Dual(
      Math.tan(this.value),
      this.derivative / (cosine * cosine),
    );
  }

  asin(): Dual {
    if (this.value < -1 || this.value > 1) {
      throw new RangeError("Dual asin requires a value in [-1, 1]");
    }
    const scale = Math.sqrt(1 - this.value * this.value);
    if (scale === 0) {
      if (this.derivative !== 0) {
        throw new RangeError("Dual asin derivative is undefined at an endpoint");
      }
      return new Dual(Math.asin(this.value), 0);
    }
    return new Dual(Math.asin(this.value), this.derivative / scale);
  }

  acos(): Dual {
    if (this.value < -1 || this.value > 1) {
      throw new RangeError("Dual acos requires a value in [-1, 1]");
    }
    const scale = Math.sqrt(1 - this.value * this.value);
    if (scale === 0) {
      if (this.derivative !== 0) {
        throw new RangeError("Dual acos derivative is undefined at an endpoint");
      }
      return new Dual(Math.acos(this.value), 0);
    }
    return new Dual(Math.acos(this.value), -this.derivative / scale);
  }

  atan(): Dual {
    return new Dual(
      Math.atan(this.value),
      this.derivative / (1 + this.value * this.value),
    );
  }

  sinh(): Dual {
    return new Dual(
      Math.sinh(this.value),
      Math.cosh(this.value) * this.derivative,
    );
  }

  cosh(): Dual {
    return new Dual(
      Math.cosh(this.value),
      Math.sinh(this.value) * this.derivative,
    );
  }

  tanh(): Dual {
    const cosine = Math.cosh(this.value);
    return new Dual(
      Math.tanh(this.value),
      this.derivative / (cosine * cosine),
    );
  }

  asinh(): Dual {
    return new Dual(
      Math.asinh(this.value),
      this.derivative / Math.sqrt(1 + this.value * this.value),
    );
  }

  acosh(): Dual {
    if (this.value < 1) {
      throw new RangeError("Dual acosh requires a value >= 1");
    }
    const scale = Math.sqrt(this.value * this.value - 1);
    if (scale === 0) {
      if (this.derivative !== 0) {
        throw new RangeError("Dual acosh derivative is undefined at one");
      }
      return new Dual(0, 0);
    }
    return new Dual(Math.acosh(this.value), this.derivative / scale);
  }

  atanh(): Dual {
    if (this.value <= -1 || this.value >= 1) {
      throw new RangeError("Dual atanh requires a value in (-1, 1)");
    }
    return new Dual(
      Math.atanh(this.value),
      this.derivative / (1 - this.value * this.value),
    );
  }

  abs(): Dual {
    const sign = this.value > 0 ? 1 : this.value < 0 ? -1 : 0;
    return new Dual(Math.abs(this.value), sign * this.derivative);
  }

  equals(other: DualOperand, tolerance = 0): boolean {
    const checked = assertNonNegativeFinite(tolerance, "tolerance");
    return (
      this.equalsNumber(other, checked) &&
      Math.abs(this.derivative - coerceOperand(other).derivative) <=
        checked *
          Math.max(1, Math.abs(this.derivative), Math.abs(coerceOperand(other).derivative))
    );
  }

  private equalsNumber(other: DualOperand, tolerance: number): boolean {
    const right = coerceOperand(other);
    return (
      Math.abs(this.value - right.value) <=
      tolerance * Math.max(1, Math.abs(this.value), Math.abs(right.value))
    );
  }

  toNumber(): number {
    return this.value;
  }

  valueOf(): number {
    return this.value;
  }

  toString(): string {
    return `${this.value}+${this.derivative}ε`;
  }

  validate(): true | string {
    if (!Number.isFinite(this.value)) {
      return "value must be finite";
    }
    if (!Number.isFinite(this.derivative)) {
      return "derivative must be finite";
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("Dual", {
      value: this.value,
      derivative: this.derivative,
    });
  }

  static add(left: DualOperand, right: DualOperand): Dual {
    return coerceOperand(left, "left").add(coerceOperand(right, "right"));
  }

  static sub(left: DualOperand, right: DualOperand): Dual {
    return coerceOperand(left, "left").sub(coerceOperand(right, "right"));
  }

  static mul(left: DualOperand, right: DualOperand): Dual {
    return coerceOperand(left, "left").mul(coerceOperand(right, "right"));
  }

  static div(left: DualOperand, right: DualOperand): Dual {
    return coerceOperand(left, "left").div(coerceOperand(right, "right"));
  }

  static scale(value: DualOperand, factor: number): Dual {
    return coerceOperand(value).scale(factor);
  }

  static pow(base: DualOperand, exponent: DualOperand): Dual {
    return coerceOperand(base, "base").pow(exponent);
  }

  static sqrt(value: DualOperand): Dual {
    return coerceOperand(value).sqrt();
  }

  static cbrt(value: DualOperand): Dual {
    return coerceOperand(value).cbrt();
  }

  static exp(value: DualOperand): Dual {
    return coerceOperand(value).exp();
  }

  static log(value: DualOperand): Dual {
    return coerceOperand(value).log();
  }

  static ln(value: DualOperand): Dual {
    return coerceOperand(value).ln();
  }

  static log2(value: DualOperand): Dual {
    return coerceOperand(value).log2();
  }

  static log10(value: DualOperand): Dual {
    return coerceOperand(value).log10();
  }

  static sin(value: DualOperand): Dual {
    return coerceOperand(value).sin();
  }

  static cos(value: DualOperand): Dual {
    return coerceOperand(value).cos();
  }

  static tan(value: DualOperand): Dual {
    return coerceOperand(value).tan();
  }

  static asin(value: DualOperand): Dual {
    return coerceOperand(value).asin();
  }

  static acos(value: DualOperand): Dual {
    return coerceOperand(value).acos();
  }

  static atan(value: DualOperand): Dual {
    return coerceOperand(value).atan();
  }

  static sinh(value: DualOperand): Dual {
    return coerceOperand(value).sinh();
  }

  static cosh(value: DualOperand): Dual {
    return coerceOperand(value).cosh();
  }

  static tanh(value: DualOperand): Dual {
    return coerceOperand(value).tanh();
  }

  static asinh(value: DualOperand): Dual {
    return coerceOperand(value).asinh();
  }

  static acosh(value: DualOperand): Dual {
    return coerceOperand(value).acosh();
  }

  static atanh(value: DualOperand): Dual {
    return coerceOperand(value).atanh();
  }

  static abs(value: DualOperand): Dual {
    return coerceOperand(value).abs();
  }
}

export function dual(value: number, derivative = 0): Dual {
  return new Dual(value, derivative);
}

/** Evaluates a callback written against the `Dual` API. */
export function evaluateDual(
  f: (x: Dual) => DualOperand,
  x: number,
): Dual {
  if (typeof f !== "function") {
    throw new TypeError("f must be a function");
  }
  const point = new Dual(assertFiniteNumber(x, "x"), 1);
  const result = f(point);
  if (result instanceof Dual) {
    return result;
  }
  return new Dual(assertFiniteNumber(result, "f(x)"), 0);
}

/** First derivative of a callback written against the `Dual` API. */
export function dualDerivative(
  f: (x: Dual) => DualOperand,
  x: number,
): number {
  return evaluateDual(f, x).derivative;
}

/** Derivative report for a callback written against the `Dual` API. */
export function differentiateDual(
  f: (x: Dual) => DualOperand,
  x: number,
): DerivativeReport {
  const result = evaluateDual(f, x);
  return {
    value: result.derivative,
    derivative: result.derivative,
    step: 0,
    errorEstimate: Number.EPSILON * Math.max(1, Math.abs(result.derivative)),
    evaluations: 1,
    status: "converged",
  };
}
