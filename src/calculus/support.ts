import { readNumberValue } from "../core/index.ts";

/** Scalar real-valued callback. */
export type RealFunction = (x: number) => number;

/** Scalar autonomous/vector-field callback for one-dimensional ODEs. */
export type ScalarField = (t: number, y: number) => number;

/** Vector field callback using the same `Float64Array` convention as Part 39. */
export type VectorField = (t: number, y: Float64Array) => ArrayLike<number>;

/** Shared termination status for calculus operations. */
export type CalculusStatus =
  | "converged"
  | "maxIterations"
  | "breakdown"
  | "stagnated";

/** Common result envelope used by calculus operations. */
export interface CalculusReport<T> {
  readonly value: T;
  readonly status: CalculusStatus;
  readonly iterations: number;
  readonly evaluations: number;
  readonly errorEstimate: number;
}

/** Result returned by point-derivative plans and helpers. */
export interface DerivativeReport {
  readonly value: number | Float64Array;
  readonly derivative?: number | Float64Array;
  readonly step: number;
  readonly errorEstimate: number | null;
  readonly evaluations: number;
  readonly status: CalculusStatus;
}

export function assertFiniteNumber(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return value;
}

export function assertPositiveFinite(value: unknown, name: string): number {
  const number = assertFiniteNumber(value, name);
  if (number <= 0) {
    throw new RangeError(`${name} must be positive`);
  }
  return number;
}

export function assertNonNegativeFinite(value: unknown, name: string): number {
  const number = assertFiniteNumber(value, name);
  if (number < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return number;
}

export function assertPositiveInteger(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value <= 0) {
    throw new RangeError(`${name} must be positive`);
  }
  return value;
}

export function assertNonNegativeInteger(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return value;
}

export function isArrayLike(value: unknown): value is ArrayLike<number> {
  return (
    value !== null &&
    typeof value === "object" &&
    typeof (value as { length?: unknown }).length === "number"
  );
}

export function readFiniteArray(
  values: unknown,
  name: string,
  expectedLength?: number,
): Float64Array {
  if (!isArrayLike(values)) {
    throw new TypeError(`${name} must be an array-like of numbers`);
  }
  const length = values.length;
  if (!Number.isInteger(length) || length < 0) {
    throw new TypeError(`${name} length must be a non-negative integer`);
  }
  if (expectedLength !== undefined && length !== expectedLength) {
    throw new RangeError(`${name} must have length ${expectedLength}`);
  }
  const result = new Float64Array(length);
  for (let index = 0; index < length; index++) {
    const value = values[index];
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new TypeError(`${name}[${index}] must be a finite number`);
    }
    result[index] = value;
  }
  return result;
}

export function serializeNumbers(values: ArrayLike<number>): number[] {
  return Array.from(values);
}

export function readSerializedNumbers(
  value: unknown,
  name: string,
  expectedLength?: number,
): Float64Array {
  if (!Array.isArray(value)) {
    throw new TypeError(`${name} must be an array`);
  }
  if (expectedLength !== undefined && value.length !== expectedLength) {
    throw new TypeError(`${name} must have length ${expectedLength}`);
  }
  const result = new Float64Array(value.length);
  for (let index = 0; index < value.length; index++) {
    result[index] = readNumberValue(value[index], `${name}[${index}]`);
  }
  return result;
}

export function assertOptionsObject(
  value: unknown,
  name = "options",
): Record<string, unknown> {
  if (value === undefined) {
    return {};
  }
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError(`${name} must be an object`);
  }
  return value as Record<string, unknown>;
}

export function readOptionalPositiveInteger(
  value: unknown,
  name: string,
  fallback: number,
): number {
  if (value === undefined) {
    return fallback;
  }
  return assertPositiveInteger(value, name);
}

export function readOptionalNonNegativeInteger(
  value: unknown,
  name: string,
  fallback: number,
): number {
  if (value === undefined) {
    return fallback;
  }
  return assertNonNegativeInteger(value, name);
}

export function readOptionalPositive(
  value: unknown,
  name: string,
  fallback: number,
): number {
  if (value === undefined) {
    return fallback;
  }
  return assertPositiveFinite(value, name);
}

export function readOptionalNonNegative(
  value: unknown,
  name: string,
  fallback: number,
): number {
  if (value === undefined) {
    return fallback;
  }
  return assertNonNegativeFinite(value, name);
}

export function readOptionalBoolean(
  value: unknown,
  name: string,
  fallback: boolean,
): boolean {
  if (value === undefined) {
    return fallback;
  }
  if (typeof value !== "boolean") {
    throw new TypeError(`${name} must be a boolean`);
  }
  return value;
}

export function clamp(value: number, low: number, high: number): number {
  if (value < low) {
    return low;
  }
  if (value > high) {
    return high;
  }
  return value;
}

export function prepareOutput(
  out: Float64Array | undefined,
  length: number,
  name = "out",
): Float64Array {
  if (out === undefined) {
    return new Float64Array(length);
  }
  if (!(out instanceof Float64Array)) {
    throw new TypeError(`${name} must be a Float64Array`);
  }
  if (out.length !== length) {
    throw new RangeError(`${name} must have length ${length}`);
  }
  return out;
}

export function prepareAliasedOutput(
  input: ArrayLike<number>,
  out: Float64Array | undefined,
  length: number,
): { result: Float64Array; copyTo: Float64Array | undefined } {
  if (out === undefined) {
    return { result: new Float64Array(length), copyTo: undefined };
  }
  if (!(out instanceof Float64Array)) {
    throw new TypeError("out must be a Float64Array");
  }
  if (out.length !== length) {
    throw new RangeError(`out must have length ${length}`);
  }
  if ((out as unknown) === (input as unknown)) {
    return { result: new Float64Array(length), copyTo: out };
  }
  return { result: out, copyTo: undefined };
}

export function finishAliasedOutput(
  result: Float64Array,
  copyTo: Float64Array | undefined,
): Float64Array {
  if (copyTo !== undefined) {
    copyTo.set(result);
    return copyTo;
  }
  return result;
}

export function factorial(value: number): number {
  let result = 1;
  for (let index = 2; index <= value; index++) {
    result *= index;
  }
  return result;
}

/**
 * Solves a dense square linear system with partial pivoting. The matrix is
 * given row-major and is copied before elimination.
 */
export function solveLinearSystem(
  matrix: ArrayLike<number>,
  rhs: ArrayLike<number>,
  size: number,
  name = "matrix",
): Float64Array {
  if (size <= 0) {
    throw new RangeError(`${name} size must be positive`);
  }
  if (matrix.length !== size * size) {
    throw new RangeError(`${name} must have ${size * size} entries`);
  }
  if (rhs.length !== size) {
    throw new RangeError("right-hand side must match system size");
  }
  const a = new Float64Array(matrix);
  const b = new Float64Array(rhs);
  for (let column = 0; column < size; column++) {
    let pivotRow = column;
    let pivotMagnitude = Math.abs(a[column * size + column] as number);
    for (let row = column + 1; row < size; row++) {
      const magnitude = Math.abs(a[row * size + column] as number);
      if (magnitude > pivotMagnitude) {
        pivotMagnitude = magnitude;
        pivotRow = row;
      }
    }
    if (pivotMagnitude === 0) {
      throw new RangeError(`${name} is singular`);
    }
    if (pivotRow !== column) {
      for (let k = column; k < size; k++) {
        const left = column * size + k;
        const right = pivotRow * size + k;
        const temporary = a[left] as number;
        a[left] = a[right] as number;
        a[right] = temporary;
      }
      const temporary = b[column] as number;
      b[column] = b[pivotRow] as number;
      b[pivotRow] = temporary;
    }
    const pivot = a[column * size + column] as number;
    for (let row = column + 1; row < size; row++) {
      const factor = (a[row * size + column] as number) / pivot;
      if (factor === 0) {
        continue;
      }
      a[row * size + column] = 0;
      for (let k = column + 1; k < size; k++) {
        a[row * size + k] =
          (a[row * size + k] as number) -
          factor * (a[column * size + k] as number);
      }
      b[row] = (b[row] as number) - factor * (b[column] as number);
    }
  }
  const result = new Float64Array(size);
  for (let row = size - 1; row >= 0; row--) {
    let sum = b[row] as number;
    for (let k = row + 1; k < size; k++) {
      sum -= (a[row * size + k] as number) * (result[k] as number);
    }
    result[row] = sum / (a[row * size + row] as number);
  }
  return result;
}
