import { readArray, readInteger, readNumberValue } from "../core/index.ts";

const MAX_INT32 = 0x7fffffff;

export function assertDimension(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return value;
}

export function assertSparseDimension(value: unknown, name: string): number {
  const dimension = assertDimension(value, name);
  if (dimension > MAX_INT32) {
    throw new RangeError(`${name} must fit in a signed 32-bit index`);
  }
  return dimension;
}

export function checkedLength(rows: number, columns: number, name = "matrix"): number {
  const length = rows * columns;
  if (!Number.isSafeInteger(length)) {
    throw new RangeError(`${name} dimensions are too large`);
  }
  return length;
}

export function assertFiniteNumber(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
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

export function readIndexArray(
  values: unknown,
  name: string,
  expectedLength?: number,
): Int32Array {
  if (!isArrayLike(values)) {
    throw new TypeError(`${name} must be an array-like of integers`);
  }
  const length = values.length;
  if (!Number.isInteger(length) || length < 0) {
    throw new TypeError(`${name} length must be a non-negative integer`);
  }
  if (expectedLength !== undefined && length !== expectedLength) {
    throw new RangeError(`${name} must have length ${expectedLength}`);
  }
  const result = new Int32Array(length);
  for (let index = 0; index < length; index++) {
    const value = values[index];
    if (
      typeof value !== "number" ||
      !Number.isInteger(value) ||
      value < 0 ||
      value > MAX_INT32
    ) {
      throw new TypeError(`${name}[${index}] must be a non-negative 32-bit integer`);
    }
    result[index] = value;
  }
  return result;
}

export function assertIndexValue(value: unknown, limit: number, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < 0 || value >= limit) {
    throw new RangeError(`${name} out of range`);
  }
  return value;
}

export function assertMatrixIndex(
  row: unknown,
  column: unknown,
  rows: number,
  columns: number,
): void {
  assertIndexValue(row, rows, "row");
  assertIndexValue(column, columns, "column");
}

export function assertFiniteVector(
  x: ArrayLike<number>,
  expectedLength: number,
  name = "x",
): void {
  if (!isArrayLike(x)) {
    throw new TypeError(`${name} must be an array-like of numbers`);
  }
  const length = x.length;
  if (!Number.isInteger(length)) {
    throw new TypeError(`${name} length must be an integer`);
  }
  if (length !== expectedLength) {
    throw new RangeError(`${name} must have length ${expectedLength}`);
  }
  for (let index = 0; index < length; index++) {
    const value = x[index];
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new TypeError(`${name}[${index}] must be a finite number`);
    }
  }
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

export function prepareMatvecOutput(
  x: ArrayLike<number>,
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
  if ((out as unknown) === (x as unknown)) {
    return { result: new Float64Array(length), copyTo: out };
  }
  return { result: out, copyTo: undefined };
}

export function finishMatvecOutput(
  result: Float64Array,
  copyTo: Float64Array | undefined,
): Float64Array {
  if (copyTo !== undefined) {
    copyTo.set(result);
    return copyTo;
  }
  return result;
}

export function serializeNumbers(values: ArrayLike<number>): number[] {
  return Array.from(values);
}

export function readSerializedDimension(
  record: Record<string, unknown>,
  key: string,
): number {
  const value = readInteger(record, key);
  if (value < 0) {
    throw new TypeError(`${key} must be non-negative`);
  }
  return value;
}

export function readSerializedNumbers(
  record: Record<string, unknown>,
  key: string,
  expectedLength?: number,
): Float64Array {
  const raw = readArray(record, key);
  if (expectedLength !== undefined && raw.length !== expectedLength) {
    throw new TypeError(`${key} must have length ${expectedLength}`);
  }
  const result = new Float64Array(raw.length);
  for (let index = 0; index < raw.length; index++) {
    result[index] = readNumberValue(raw[index], `${key}[${index}]`);
  }
  return result;
}

export function readSerializedIndexArray(
  record: Record<string, unknown>,
  key: string,
  expectedLength?: number,
): Int32Array {
  const raw = readArray(record, key);
  if (expectedLength !== undefined && raw.length !== expectedLength) {
    throw new TypeError(`${key} must have length ${expectedLength}`);
  }
  const result = new Int32Array(raw.length);
  for (let index = 0; index < raw.length; index++) {
    const value = readNumberValue(raw[index], `${key}[${index}]`);
    if (!Number.isInteger(value) || value < 0 || value > MAX_INT32) {
      throw new TypeError(`${key}[${index}] must be a non-negative 32-bit integer`);
    }
    result[index] = value;
  }
  return result;
}

export function sameArray(a: ArrayLike<number>, b: ArrayLike<number>): boolean {
  if (a.length !== b.length) {
    return false;
  }
  for (let index = 0; index < a.length; index++) {
    if (a[index] !== b[index]) {
      return false;
    }
  }
  return true;
}
