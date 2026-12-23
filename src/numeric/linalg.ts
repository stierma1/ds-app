import type { DenseMatrix } from "./dense.ts";
import { DenseMatrix as DenseMatrixClass } from "./dense.ts";
import type { NumericMatrix } from "./types.ts";
import { NotSymmetricMatrixError } from "./errors.ts";
import {
  assertDimension,
  assertFiniteVector,
  checkedLength,
  isArrayLike,
  prepareMatvecOutput,
  finishMatvecOutput,
} from "./support.ts";

export type MatrixInput = NumericMatrix | ArrayLike<ArrayLike<number>>;

export interface DenseData {
  rows: number;
  columns: number;
  values: Float64Array;
}

function isNumericMatrix(value: unknown): value is NumericMatrix {
  return (
    value !== null &&
    typeof value === "object" &&
    typeof (value as NumericMatrix).rows === "number" &&
    typeof (value as NumericMatrix).columns === "number" &&
    typeof (value as NumericMatrix).get === "function"
  );
}

export function readMatrixInput(input: unknown, name = "matrix"): DenseData {
  if (isNumericMatrix(input)) {
    const rows = assertDimension(input.rows, `${name}.rows`);
    const columns = assertDimension(input.columns, `${name}.columns`);
    const length = checkedLength(rows, columns, name);
    const values = new Float64Array(length);
    for (let row = 0; row < rows; row++) {
      const base = row * columns;
      for (let column = 0; column < columns; column++) {
        const value = input.get(row, column);
        if (typeof value !== "number" || !Number.isFinite(value)) {
          throw new TypeError(`${name} entries must be finite numbers`);
        }
        values[base + column] = value;
      }
    }
    return { rows, columns, values };
  }
  if (!isArrayLike(input)) {
    throw new TypeError(`${name} must be a matrix or an array of rows`);
  }
  const rows = input.length;
  if (!Number.isInteger(rows) || rows < 0) {
    throw new TypeError(`${name} length must be a non-negative integer`);
  }
  if (rows === 0) {
    return { rows: 0, columns: 0, values: new Float64Array(0) };
  }
  const first = input[0];
  if (!isArrayLike(first)) {
    throw new TypeError(`${name}[0] must be an array-like of numbers`);
  }
  const columns = first.length;
  if (!Number.isInteger(columns) || columns < 0) {
    throw new TypeError(`${name} row length must be a non-negative integer`);
  }
  const values = new Float64Array(checkedLength(rows, columns, name));
  for (let row = 0; row < rows; row++) {
    const current = input[row];
    if (!isArrayLike(current)) {
      throw new TypeError(`${name}[${row}] must be an array-like of numbers`);
    }
    if (current.length !== columns) {
      throw new RangeError("all rows must have the same length");
    }
    const base = row * columns;
    for (let column = 0; column < columns; column++) {
      const value = current[column];
      if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new TypeError(`${name}[${row}][${column}] must be a finite number`);
      }
      values[base + column] = value;
    }
  }
  return { rows, columns, values };
}

export function requireSquare(data: DenseData, name = "matrix"): number {
  if (data.rows !== data.columns) {
    throw new RangeError(`${name} must be square`);
  }
  return data.rows;
}

export function defaultTolerance(
  rows: number,
  columns: number,
  scale = 1,
): number {
  return Math.max(rows, columns) * Number.EPSILON * scale;
}

export function maxAbs(values: ArrayLike<number>): number {
  let maximum = 0;
  for (let index = 0; index < values.length; index++) {
    const magnitude = Math.abs(values[index] as number);
    if (magnitude > maximum) {
      maximum = magnitude;
    }
  }
  return maximum;
}

export function isSymmetricData(data: DenseData, tolerance: number): boolean {
  if (tolerance < 0 || !Number.isFinite(tolerance)) {
    throw new RangeError("symmetryTolerance must be a non-negative finite number");
  }
  const n = data.rows;
  for (let row = 0; row < n; row++) {
    for (let column = row + 1; column < n; column++) {
      const lower = data.values[row * n + column] as number;
      const upper = data.values[column * n + row] as number;
      if (Math.abs(lower - upper) > tolerance) {
        return false;
      }
    }
  }
  return true;
}

export function assertSymmetricData(
  data: DenseData,
  tolerance: number,
  name = "matrix",
): void {
  if (!isSymmetricData(data, tolerance)) {
    for (let row = 0; row < data.rows; row++) {
      for (let column = row + 1; column < data.columns; column++) {
        const lower = data.values[row * data.columns + column] as number;
        const upper = data.values[column * data.columns + row] as number;
        if (Math.abs(lower - upper) > tolerance) {
          throw new NotSymmetricMatrixError(
            `${name} is not symmetric at (${row}, ${column})`,
          );
        }
      }
    }
  }
}

export function symmetryToleranceFor(data: DenseData): number {
  return 64 * defaultTolerance(data.rows, data.columns, maxAbs(data.values));
}

export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let sum = 0;
  for (let index = 0; index < a.length; index++) {
    sum += (a[index] as number) * (b[index] as number);
  }
  return sum;
}

export function norm2(vector: ArrayLike<number>): number {
  let scale = 0;
  let sumSquares = 1;
  for (let index = 0; index < vector.length; index++) {
    const value = Math.abs(vector[index] as number);
    if (value === 0) {
      continue;
    }
    if (scale < value) {
      const ratio = scale / value;
      sumSquares = 1 + sumSquares * ratio * ratio;
      scale = value;
    } else {
      const ratio = value / scale;
      sumSquares += ratio * ratio;
    }
  }
  return scale * Math.sqrt(sumSquares);
}

export function matrixValuesToDense(data: DenseData): DenseMatrix {
  return new DenseMatrixClass(data.rows, data.columns, data.values);
}

export function residualOf(
  matrix: MatrixInput,
  b: ArrayLike<number>,
  x: ArrayLike<number>,
): number {
  const data = readMatrixInput(matrix, "A");
  assertFiniteVector(b, data.rows, "b");
  assertFiniteVector(x, data.columns, "x");
  const product = new Float64Array(data.rows);
  for (let row = 0; row < data.rows; row++) {
    let sum = 0;
    const base = row * data.columns;
    for (let column = 0; column < data.columns; column++) {
      sum += (data.values[base + column] as number) * (x[column] as number);
    }
    product[row] = sum;
  }
  let differenceSquared = 0;
  for (let row = 0; row < data.rows; row++) {
    const difference = (b[row] as number) - (product[row] as number);
    differenceSquared += difference * difference;
  }
  return Math.sqrt(differenceSquared) / Math.max(norm2(b), 1);
}

export function prepareSolveOutput(
  b: ArrayLike<number>,
  out: Float64Array | undefined,
  length: number,
): { result: Float64Array; copyTo: Float64Array | undefined } {
  return prepareMatvecOutput(b, out, length);
}

export function finishSolveOutput(
  result: Float64Array,
  copyTo: Float64Array | undefined,
): Float64Array {
  return finishMatvecOutput(result, copyTo);
}

export function completeOrthonormalBasis(
  existing: Float64Array,
  existingColumns: number,
  totalColumns: number,
  dimension: number,
): Float64Array {
  const result = new Float64Array(dimension * totalColumns);
  result.set(existing);
  for (let column = existingColumns; column < totalColumns; column++) {
    let added = false;
    for (let candidate = 0; candidate < dimension && !added; candidate++) {
      const vector = new Float64Array(dimension);
      vector[candidate] = 1;
      for (let pass = 0; pass < 2; pass++) {
        for (let other = 0; other < column; other++) {
          let projection = 0;
          const otherBase = other * dimension;
          for (let row = 0; row < dimension; row++) {
            projection += vector[row] * result[otherBase + row];
          }
          for (let row = 0; row < dimension; row++) {
            vector[row] -= projection * result[otherBase + row];
          }
        }
      }
      let length = 0;
      for (let row = 0; row < dimension; row++) {
        length += vector[row] * vector[row];
      }
      length = Math.sqrt(length);
      if (length > 1e-8) {
        const base = column * dimension;
        for (let row = 0; row < dimension; row++) {
          result[base + row] = vector[row] / length;
        }
        added = true;
      }
    }
    if (!added) {
      throw new RangeError("unable to complete an orthonormal basis");
    }
  }
  return result;
}
