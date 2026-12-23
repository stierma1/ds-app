import { parseSerialized, serializeRecord } from "../core/index.ts";
import { DenseMatrix } from "./dense.ts";
import type { NumericMatrix } from "./types.ts";
import {
  assertDimension,
  assertFiniteVector,
  assertMatrixIndex,
  checkedLength,
  finishMatvecOutput,
  prepareMatvecOutput,
  readFiniteArray,
  readSerializedDimension,
  readSerializedNumbers,
  serializeNumbers,
} from "./support.ts";

export type FactorMatrixInput =
  | NumericMatrix
  | ArrayLike<ArrayLike<number>>;

interface LowRankFactorData {
  rows: number;
  columns: number;
  rank: number;
  u: Float64Array;
  v: Float64Array;
}

function toNumericFactor(input: unknown, name: string): NumericMatrix {
  if (
    input !== null &&
    typeof input === "object" &&
    typeof (input as NumericMatrix).rows === "number" &&
    typeof (input as NumericMatrix).columns === "number" &&
    typeof (input as NumericMatrix).get === "function"
  ) {
    return input as NumericMatrix;
  }
  if (
    input !== null &&
    typeof input === "object" &&
    typeof (input as { length?: unknown }).length === "number"
  ) {
    return DenseMatrix.fromRows(input);
  }
  throw new TypeError(`${name} must be a matrix or an array of rows`);
}

function factorsFromMatrices(
  uInput: FactorMatrixInput,
  vInput: FactorMatrixInput,
): LowRankFactorData {
  const u = toNumericFactor(uInput, "u");
  const v = toNumericFactor(vInput, "v");
  const rows = assertDimension(u.rows, "u.rows");
  const columns = assertDimension(v.rows, "v.rows");
  const rank = assertDimension(u.columns, "u.columns");
  const vRank = assertDimension(v.columns, "v.columns");
  if (vRank !== rank) {
    throw new RangeError("U and V factors must have the same rank");
  }
  const uValues = new Float64Array(checkedLength(rows, rank, "U factor"));
  for (let row = 0; row < rows; row++) {
    for (let k = 0; k < rank; k++) {
      uValues[row * rank + k] = u.get(row, k);
    }
  }
  const vValues = new Float64Array(checkedLength(columns, rank, "V factor"));
  for (let row = 0; row < columns; row++) {
    for (let k = 0; k < rank; k++) {
      vValues[row * rank + k] = v.get(row, k);
    }
  }
  return { rows, columns, rank, u: uValues, v: vValues };
}

/**
 * Matrix represented by factors `U` (rows x rank) and `V` (columns x rank),
 * with entry `(i, j) = sum_k U[i, k] * V[j, k]`; both factors are row-major.
 */
export class LowRankMatrix implements NumericMatrix {
  readonly rows: number;
  readonly columns: number;
  readonly rank: number;
  readonly format = "low-rank" as const;
  private readonly _u: Float64Array;
  private readonly _v: Float64Array;

  constructor(u: FactorMatrixInput, v: FactorMatrixInput);
  constructor(
    rows: number,
    columns: number,
    rank: number,
    u: ArrayLike<number>,
    v: ArrayLike<number>,
  );
  constructor(
    rowsOrU: number | FactorMatrixInput,
    columnsOrV: number | FactorMatrixInput,
    rank?: number,
    u?: ArrayLike<number>,
    v?: ArrayLike<number>,
  ) {
    if (typeof rowsOrU === "number") {
      this.rows = assertDimension(rowsOrU, "rows");
      this.columns = assertDimension(columnsOrV, "columns");
      this.rank = assertDimension(rank, "rank");
      const expectedU = checkedLength(this.rows, this.rank, "U factor");
      const expectedV = checkedLength(this.columns, this.rank, "V factor");
      this._u = readFiniteArray(u, "u", expectedU);
      this._v = readFiniteArray(v, "v", expectedV);
    } else {
      const data = factorsFromMatrices(
        rowsOrU,
        columnsOrV as FactorMatrixInput,
      );
      this.rows = data.rows;
      this.columns = data.columns;
      this.rank = data.rank;
      this._u = readFiniteArray(
        data.u,
        "u",
        checkedLength(this.rows, this.rank, "U factor"),
      );
      this._v = readFiniteArray(
        data.v,
        "v",
        checkedLength(this.columns, this.rank, "V factor"),
      );
    }
  }

  static fromFactorMatrices(
    u: FactorMatrixInput,
    v: FactorMatrixInput,
  ): LowRankMatrix {
    return new LowRankMatrix(u, v);
  }

  toFactors(): { u: Float64Array; v: Float64Array } {
    return { u: this._u.slice(), v: this._v.slice() };
  }

  get(row: number, column: number): number {
    assertMatrixIndex(row, column, this.rows, this.columns);
    let sum = 0;
    const rowBase = row * this.rank;
    const columnBase = column * this.rank;
    for (let k = 0; k < this.rank; k++) {
      sum +=
        (this._u[rowBase + k] as number) *
        (this._v[columnBase + k] as number);
    }
    return sum;
  }

  matvec(x: ArrayLike<number>, out?: Float64Array): Float64Array {
    assertFiniteVector(x, this.columns);
    const { result, copyTo } = prepareMatvecOutput(x, out, this.rows);
    if (this.rank === 0) {
      result.fill(0);
      return finishMatvecOutput(result, copyTo);
    }
    const projected = new Float64Array(this.rank);
    for (let column = 0; column < this.columns; column++) {
      const xValue = x[column] as number;
      const base = column * this.rank;
      for (let k = 0; k < this.rank; k++) {
        projected[k] =
          (projected[k] as number) +
          (this._v[base + k] as number) * xValue;
      }
    }
    for (let row = 0; row < this.rows; row++) {
      const base = row * this.rank;
      let sum = 0;
      for (let k = 0; k < this.rank; k++) {
        sum += (this._u[base + k] as number) * (projected[k] as number);
      }
      result[row] = sum;
    }
    return finishMatvecOutput(result, copyTo);
  }

  toDense(): DenseMatrix {
    const values = new Float64Array(checkedLength(this.rows, this.columns));
    for (let k = 0; k < this.rank; k++) {
      for (let row = 0; row < this.rows; row++) {
        const uValue = this._u[row * this.rank + k] as number;
        if (uValue === 0) {
          continue;
        }
        const rowBase = row * this.columns;
        for (let column = 0; column < this.columns; column++) {
          values[rowBase + column] =
            (values[rowBase + column] as number) +
            uValue * (this._v[column * this.rank + k] as number);
        }
      }
    }
    return new DenseMatrix(this.rows, this.columns, values);
  }

  transpose(): LowRankMatrix {
    return new LowRankMatrix(
      this.columns,
      this.rows,
      this.rank,
      this._v,
      this._u,
    );
  }

  validate(): true | string {
    for (const [value, name] of [
      [this.rows, "rows"],
      [this.columns, "columns"],
      [this.rank, "rank"],
    ] as const) {
      if (!Number.isInteger(value) || value < 0) {
        return `${name} must be a non-negative integer`;
      }
    }
    if (!Number.isSafeInteger(this.rows * this.rank)) {
      return "rows and rank are too large";
    }
    if (!Number.isSafeInteger(this.columns * this.rank)) {
      return "columns and rank are too large";
    }
    if (this._u.length !== this.rows * this.rank) {
      return "U factor length must equal rows * rank";
    }
    if (this._v.length !== this.columns * this.rank) {
      return "V factor length must equal columns * rank";
    }
    for (let index = 0; index < this._u.length; index++) {
      if (!Number.isFinite(this._u[index])) {
        return `u[${index}] must be finite`;
      }
    }
    for (let index = 0; index < this._v.length; index++) {
      if (!Number.isFinite(this._v[index])) {
        return `v[${index}] must be finite`;
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("LowRankMatrix", {
      rows: this.rows,
      columns: this.columns,
      rank: this.rank,
      u: serializeNumbers(this._u),
      v: serializeNumbers(this._v),
    });
  }

  static deserialize(json: unknown): LowRankMatrix {
    const record = parseSerialized(json, "LowRankMatrix");
    const rows = readSerializedDimension(record, "rows");
    const columns = readSerializedDimension(record, "columns");
    const rank = readSerializedDimension(record, "rank");
    if (
      !Number.isSafeInteger(rows * rank) ||
      !Number.isSafeInteger(columns * rank)
    ) {
      throw new TypeError("serialized dimensions are too large");
    }
    const u = readSerializedNumbers(record, "u", rows * rank);
    const v = readSerializedNumbers(record, "v", columns * rank);
    return new LowRankMatrix(rows, columns, rank, u, v);
  }
}
