export { BandedMatrix } from "./banded.ts";
export { DenseMatrix, DenseMatrixView, DenseVector } from "./dense.ts";
export { LowRankMatrix } from "./low-rank.ts";
export type { FactorMatrixInput } from "./low-rank.ts";
export {
  SparseMatrix,
  SparseMatrixBuilder,
} from "./sparse.ts";
export type { SparseFormat } from "./sparse.ts";
export {
  CirculantMatrix,
  DiagonalMatrix,
  HankelMatrix,
  PermutationMatrix,
  ToeplitzMatrix,
  VandermondeMatrix,
} from "./structured.ts";
export {
  SymmetricMatrix,
} from "./symmetric.ts";
export type {
  SymmetricFromDenseOptions,
  SymmetricMatrixOptions,
  SymmetricStorage,
} from "./symmetric.ts";
export type {
  MatrixEntry,
  MatrixEntryInput,
  MatrixFormat,
  NumericMatrix,
} from "./types.ts";
