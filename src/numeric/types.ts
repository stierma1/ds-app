import type { Serializable } from "../core/index.ts";
import type { DenseMatrix } from "./dense.ts";

/** Storage layouts and structured families exposed by the numeric matrix module. */
export type MatrixFormat =
  | "dense"
  | "view"
  | "banded"
  | "csr"
  | "csc"
  | "symmetric"
  | "diagonal"
  | "permutation"
  | "toeplitz"
  | "hankel"
  | "circulant"
  | "vandermonde"
  | "low-rank"
  | "block-sparse";

/** Coordinate/value entry used by sparse constructors, builders, and iterators. */
export interface MatrixEntry {
  row: number;
  column: number;
  value: number;
}

/** Accepted sparse input forms: an object entry or a `[row, column, value]` triple. */
export type MatrixEntryInput = MatrixEntry | readonly [number, number, number];

/**
 * Shared contract for numeric matrices. Indexing is zero-based and row-major in
 * logical coordinates; concrete classes choose their own storage layout.
 */
export interface NumericMatrix extends Serializable {
  readonly rows: number;
  readonly columns: number;
  readonly format: MatrixFormat;
  get(row: number, column: number): number;
  matvec(x: ArrayLike<number>, out?: Float64Array): Float64Array;
  transpose(): NumericMatrix;
  toDense(): DenseMatrix;
  validate(): true | string;
}
