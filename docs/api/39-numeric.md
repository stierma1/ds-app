# Part 39 — Numeric: matrices, decompositions, and Krylov state

**Module:** `ds-app/numeric` · **Source:** `src/numeric/` · **Status:** matrix containers, dense/sparse decompositions (LU, QR, Cholesky, SVD, symmetric eigen, Schur, generalized eigen), and Krylov subspaces implemented; FFT plans, polynomials, root finders, and iterative solvers planned

## Scope

The Part 39 numeric data-structure layer:

- matrix containers: dense vectors/matrices and strided views, banded matrices,
  canonical sparse CSR/CSC matrices with a COO builder, symmetric matrices
  (dense and banded lower-triangle storage), structured matrices (diagonal,
  permutation, Toeplitz, Hankel, circulant, Vandermonde), and low-rank factored
  matrices;
- reusable dense decompositions: `LUFactorization`, `CholeskyFactorization`,
  `QRFactorization`, `SVDFactorization`, `SymmetricEigen`,
  `SchurDecomposition`, and `GeneralizedEigen` for symmetric positive definite
  `B`;
- reusable Krylov state: `KrylovSubspace` with Arnoldi/Lanczos bases, projected
  matrices, Ritz pairs, and GMRES least-squares state;
- `Complex`, typed numeric errors, and deterministic JSON serialization.

FFT plans, polynomial arithmetic and root finding, adaptive quadrature, ODE
integrators, and iterative linear solvers remain documented in the
[Part 39 proposal](../proposals/39-numeric.md). The module-level guide is
[`src/numeric/README.md`](../../src/numeric/README.md).

## Common API

```ts
export type MatrixFormat =
  | 'dense' | 'view' | 'banded' | 'csr' | 'csc'
  | 'symmetric' | 'diagonal' | 'permutation'
  | 'toeplitz' | 'hankel' | 'circulant' | 'vandermonde' | 'low-rank';

export interface NumericMatrix {
  readonly rows: number;
  readonly columns: number;
  readonly format: MatrixFormat;
  get(row: number, column: number): number;
  matvec(x: ArrayLike<number>, out?: Float64Array): Float64Array;
  transpose(): NumericMatrix;
  toDense(): DenseMatrix;
  validate(): true | string;
  serialize(): string;
}

export interface MatrixEntry {
  row: number;
  column: number;
  value: number;
}

export type MatrixEntryInput = MatrixEntry | readonly [number, number, number];

export type MatrixInput = NumericMatrix | ArrayLike<ArrayLike<number>>;
```

All matrices use zero-based indexing, store IEEE-754 doubles, reject
non-finite values, and copy array-like construction inputs. `get` throws
`RangeError` for out-of-range coordinates and `TypeError` for non-integer
coordinates. `matvec` checks `x.length === columns` and an optional
`out.length === rows`; it returns `out` when supplied, and detects the
`out === x` alias by computing into a temporary array. `transpose()` returns a
matrix of the same family wherever the family is closed under transposition;
`VandermondeMatrix.transpose()` materializes a dense matrix. `toDense()` always
returns an independent `DenseMatrix`.

Every class implements `serialize()` and a static `deserialize(json)` using the
core `{ type, version, ... }` envelope. Malformed payloads throw `TypeError`
(or `RangeError` for invalid numeric invariants). Parameterized structures
serialize parameters rather than entries; `DenseMatrix` and `DenseMatrixView`
serialize row-major values.

## Matrix implementations and complexity

Definitions: `m = rows`, `n = columns`, `r = rank`, `s` stored band entries,
`b = lowerBandwidth + upperBandwidth + 1`, `nnz` stored sparse entries,
`deg` entries in the queried sparse row/column.

| Structure | Constructor / exposure | Space | `get` | `matvec` | `transpose` | `toDense` |
|-----------|------------------------|-------|-------|----------|-------------|-----------|
| `DenseMatrix` | `rows, columns, values?`; `from`/`fromRows`, `zeros`, `identity`, `diagonal`, `view`, `toArray`, `toRows`, `clone`, `fill` | `mn` | `O(1)` | `O(mn)` | `O(1)` `DenseMatrixView` | `O(mn)` |
| `DenseMatrixView` | `(storage, rows, columns, rowStride?, columnStride?, offset?)` or `DenseMatrix.view(...)` | borrows | `O(1)` | `O(mn)` | `O(1)` view | `O(mn)` |
| `DenseVector` | `(length, values?)`; `fromValues` | `O(n)` | `O(1)` | — | — | `dot` `O(n)`, `norm` `O(n)` |
| `BandedMatrix` | `(rows, columns, lowerBandwidth, upperBandwidth, values?)`; `fromDense`, `tridiagonal` | `O(s)` | `O(1)` | `O(mb)` | `O(s)` | `O(mn + s)` |
| `SparseMatrix` | `(rows, columns, format, indptr, indices, values)`; `fromCOO`/`fromTriplets`, `fromDense`, `fromCSR`, `fromCSC` | `O(m + n + nnz)` | `O(log deg)` | `O(nnz)` | `O(nnz)` | `O(mn + nnz)` |
| `SparseMatrixBuilder` | `(rows, columns)`; `add`, `addEntry`, `set`, `build(format?)`, `clear` | `O(contributions)` | — | — | — | — |
| `SymmetricMatrix` | `(size, { storage?, bandwidth?, data? })`; `fromDense` | `O(n²)` dense / `O(nb)` banded | `O(1)` | `O(n²)` / `O(nb)` | `O(1)` same object | `O(n²)` |
| `DiagonalMatrix` | `(size, diagonal?)` or `(diagonal)`; `fromValues` | `O(n)` | `O(1)` | `O(n)` | `O(1)` same object | `O(n²)` |
| `PermutationMatrix` | `(permutation)` or `(size, permutation?)`; `identity`, `inverse`, `sign` | `O(n)` | `O(1)` | `O(n)` | `O(n)` inverse | `O(n²)` |
| `ToeplitzMatrix` | `(rows, columns, firstColumn, firstRow)` or `(firstColumn, firstRow)` | `O(m + n)` | `O(1)` | `O(mn)` | `O(m + n)` | `O(mn)` |
| `HankelMatrix` | `(rows, columns, sequence)` | `O(m + n)` | `O(1)` | `O(mn)` | `O(m + n)` | `O(mn)` |
| `CirculantMatrix` | `(firstColumn)` or `(size, firstColumn?)`; `fromFirstRow` | `O(n)` | `O(1)` | `O(n²)` | `O(n)` | `O(n²)` |
| `VandermondeMatrix` | `(nodes, columns?)` | `O(m + n)` | `O(1)` | `O(mn)` Horner | `O(mn)` dense | `O(mn)` |
| `LowRankMatrix` | `(rows, columns, rank, u, v)` or `(U, V)`; `fromFactorMatrices`, `toFactors` | `O((m + n)r)` | `O(r)` | `O((m + n)r)` | `O((m + n)r)` | `O(mnr)` |

`validate()` and serialization are linear in the stored representation (dense
shape for views); `DenseMatrixView` validation also scans the referenced
stride cells for finite values.

### Matrix semantics and invariants

- **Dense views.** `DenseMatrix.view(startRow, startColumn, rows, columns)` and
  `transpose()` return `DenseMatrixView` objects sharing the owning
  `Float64Array`; writes through a view mutate the source matrix. Views carry
  explicit `offset`, `rowStride`, and `columnStride` and reject configurations
  that exceed backing storage. `DenseMatrixView.deserialize` materializes a
  view over its own storage.
- **Banded storage.** Diagonals `-lowerBandwidth..upperBandwidth` are packed
  consecutively in one array, each in increasing row order; zero-length corner
  diagonals are allowed. Entries outside the band read as zero; `set` rejects a
  non-zero write outside the band (zero is a no-op). `fromDense(matrix, lower,
  upper, { tolerance })` rejects entries outside the band whose magnitude
  exceeds `tolerance`.
- **Sparse canonical form.** `SparseMatrix` is immutable CSR or CSC:
  `indptr` has `majorDimension + 1` entries, indices are strictly increasing in
  every slice, duplicate coordinates are absent, and explicit zeros are not
  stored. The constructor and `fromCSR`/`fromCSC` reject non-canonical input.
  `fromCOO`/`fromTriplets` and `SparseMatrixBuilder.build` sum duplicate
  coordinates, drop entries that cancel to zero, and sort/compress into the
  requested format; `SparseMatrixBuilder.set` overwrites pending contributions
  at one coordinate. `fromDense` keeps entries with `|value| > tolerance`
  (default `0`). `toCSR()`/`toCSC()` preserve the pattern and reorder values;
  `transpose()` flips CSR/CSC and swaps dimensions without changing stored
  values. The serialization tag is `NumericSparseMatrix` (distinct from the
  teaching `SparseMatrix` in `lists`).
- **Symmetric storage.** `storage: 'dense'` packs the lower triangle by rows
  (row `i` holds columns `0..i`); `storage: 'banded'` packs lower diagonals
  `0..bandwidth`. `fromDense` checks squareness and
  `|A[i,j] - A[j,i]| <= tolerance`, copies the lower triangle, and infers
  `bandwidth` from non-zeros when omitted. `transpose()` returns the same
  object because the matrix is symmetric.
- **Structured parameters.** `PermutationMatrix` maps row `i` to column
  `permutation[i]`; `matvec(x)[i] = x[permutation[i]]` and `sign()` returns
  `det(P)`. `ToeplitzMatrix` requires `firstColumn[0] === firstRow[0]` for
  non-empty shapes. `HankelMatrix` has sequence length `rows + columns - 1` for
  non-empty shapes. `CirculantMatrix` uses `firstColumn[(i - j) mod n]`;
  `fromFirstRow` converts from the row convention. `VandermondeMatrix` has
  entry `nodes[i]^j` and `matvec` is Horner evaluation.
- **Low-rank factors.** `LowRankMatrix(rows, columns, rank, u, v)` stores
  row-major `U` (`rows × rank`) and `V` (`columns × rank`), with
  `A[i,j] = Σ_k U[i,k] V[j,k]`. `rank` is the retained factor dimension
  supplied by the caller (for example from a truncated SVD). `transpose()`
  swaps factors; `fromFactorMatrices` accepts any two `NumericMatrix` factors
  with matching column counts.

## Decomposition and Krylov API

```ts
export type MatrixInput = NumericMatrix | ArrayLike<ArrayLike<number>>;

export class Complex {
  readonly real: number;
  readonly imaginary: number;
  readonly re: number;
  readonly im: number;
  constructor(real?: number, imaginary?: number);
  add(other: Complex): Complex;
  sub(other: Complex): Complex;
  mul(other: Complex): Complex;
  div(other: Complex): Complex;
  scale(factor: number): Complex;
  conjugate(): Complex;
  abs(): number;
  arg(): number;
  isReal(tolerance?: number): boolean;
  serialize(): string;
}

export class SingularMatrixError extends RangeError {}
export class NotPositiveDefiniteError extends RangeError {}
export class NotSymmetricMatrixError extends RangeError {}
export class ConvergenceError extends Error {}

export interface LUOptions { tolerance?: number }
export interface CholeskyOptions {
  symmetryTolerance?: number;
  tolerance?: number;
}
export interface QROptions {
  columnPivoting?: boolean;
  rankTolerance?: number;
}
export interface SVDOptions {
  full?: boolean;
  tolerance?: number;
  maxSweeps?: number;
  rankTolerance?: number;
}
export interface SymmetricEigenOptions {
  order?: 'ascending' | 'descending';
  tolerance?: number;
  maxSweeps?: number;
  symmetryTolerance?: number;
}
export interface SchurOptions { maxIterations?: number }
export interface GeneralizedEigenOptions {
  order?: 'ascending' | 'descending';
  tolerance?: number;
  maxIterations?: number;
  symmetryTolerance?: number;
}
export type KrylovMode = 'auto' | 'arnoldi' | 'lanczos';
export type SolveStatus =
  | 'converged' | 'maxIterations' | 'breakdown' | 'stagnated';
export interface KrylovOptions {
  start?: ArrayLike<number>;
  dimension?: number;
  mode?: KrylovMode;
  reorthogonalize?: boolean;
  breakdownTolerance?: number;
  symmetryTolerance?: number;
  symmetric?: boolean;
  seed?: number;
}
```

All decompositions accept `MatrixInput` in their constructor (and expose
`fromMatrix` / `decompose` factories). `solve(b, out?)` validates shapes,
supports an optional `Float64Array` destination, and handles `out === b`
without aliasing corruption. `residual(A, b, x)` on a factorization returns
`‖b − Ax‖₂ / max(‖b‖₂, 1)` after checking matrix dimensions.

### Decomposition implementations and complexity

Definitions: `n` square dimension for LU/Cholesky/symmetric eigen/Schur/
generalized eigen; `m × n` with `k = min(m, n)` for QR/SVD; `d` Krylov basis
dimension; `S` number of Jacobi/Francis sweeps (bounded by options).

| Type | Constructor / preprocessing | Space | Key reusable queries |
|------|-----------------------------|-------|----------------------|
| `LUFactorization` | partial-pivoting LU, `O(n³)` | `O(n²)` | `solve`/`solveMatrix` `O(n²)` per RHS, `inverse` `O(n³)`, `determinant`/`logDeterminant` `O(n)`, `lower`/`upper`/`permuted` `O(n²)`, `permutation`, `sign`. Exact zero pivot (or `<= tolerance`) throws `SingularMatrixError`. |
| `CholeskyFactorization` | SPD `A = L Lᵀ`, `O(n³)` | `O(n²/2)` packed | `solve`/`solveMatrix` `O(n²)` per RHS, `inverse` `O(n³)`, `determinant`/`logDeterminant` `O(n)`, `lower`/`diagonal`/`packedLower`. Non-symmetric throws `NotSymmetricMatrixError`; non-positive pivot throws `NotPositiveDefiniteError`. |
| `QRFactorization` | Householder QR, optional column pivoting, `O(m n²)` | `O(mn)` | `solve`/`leastSquares`/`solveMatrix` `O(mn + n²)` per RHS (throws on rank deficiency), `applyQ`/`applyQt` `O(mk)`, `applyQMatrix` `O(mk · columns)`, `q` `O(m² k)`, `r`/`thinR`/`thinQ` copies, `rank`/`rankEstimate`, `determinant` (square), `permutation`. |
| `SVDFactorization` | one-sided Jacobi SVD, `O(S m n k)` | `O((m+n)k)` thin, `O(m²+n²)` full | `singularValues` copies, `singularValue`, `u`/`v` copies, `reconstruct(r)` `O(m n r)`, `rank(tol?)`, `conditionNumber`, `pseudoinverse` `O(m n k)`, `solve`/`leastSquares` `O(mn)`, `fromFactors` (flat row-major factor arrays). |
| `SymmetricEigen` | cyclic Jacobi, `O(S n³)` | `O(n²)` | `eigenvalues`/`eigenvalue` sorted `Float64Array`, `eigenvectors`/`eigenvector`, `reconstruct` `O(n³)`, `spectralProjector(i)`/`spectralProjectorForValue(v, tol?)`, `isPositiveDefinite`/`isPositiveSemidefinite`, `determinant`, `solve` `O(n²)`. Non-symmetric throws `NotSymmetricMatrixError`. |
| `SchurDecomposition` | Hessenberg reduction + Francis double-shift QR, `O(n³)` | `O(n²)` | `t`/`schurForm` and `q` copies, `eigenvalues`/`eigenvalue` as `Complex`, `invariantSubspace(k)`/`leadingInvariantSubspace(k)`, `reconstruct` `O(n³)`, `spectralAbscissa`, `isStable(tol?)`. Exceeded iteration budget throws `ConvergenceError`. |
| `GeneralizedEigen` | Cholesky reduction of SPD `B`, then symmetric eigen or Schur, `O(n³)` | `O(n²)` | `kind` (`"symmetric"` or `"general"`), `eigenvalues`/`eigenvalue` `Complex`, `realEigenvalues`, `eigenvectors`/`realEigenvector` (real `A`/SPD `B`), `complexEigenvectors`/`complexEigenvector` (general `A`), `validate` checks B-orthonormality on the symmetric path. Invalid `B` throws typed symmetry/positive-definiteness failures. |
| `KrylovSubspace` | Arnoldi or Lanczos with orthonormal basis, `O(d · matvec + n d²)` | `O(n d + d²)` | `basis`/`basisVector`, `projectedMatrix`/`arnoldiMatrix`, `hessenberg`/`extendedProjectedMatrix`, `lastSubdiagonal`, `realRitzPairs(count?, order?)` (Lanczos), `complexRitzPairs`/`ritzPairs`/`ritzValues`, `gmresState(tol?)` returning `{ solution, coefficients, residual, absoluteResidual, iterations, status }`, `breakdown`, `mode`. |

### Decomposition semantics and invariants

- **Factorization shape checks.** LU, Cholesky, symmetric eigen, Schur, and
  generalized eigen require square matrices (and matching `A`/`B` shapes for
  generalized eigen). QR/SVD accept rectangular matrices. All constructors
  reject non-finite entries.
- **Pivoting and singularity.** `LUFactorization` uses partial pivoting and
  stores the combined `L`/`U` array plus the row permutation; `P A = L U`.
  `sign` is the permutation sign. A pivot magnitude at or below `tolerance`
  (default zero) throws `SingularMatrixError`. `CholeskyFactorization` raises
  `NotPositiveDefiniteError` for a pivot at or below its `tolerance` (default
  zero).
- **Rank and conditioning thresholds.** QR rank counts pivots above
  `max(m,n) · ε · max|R_ii|` unless `rankTolerance` is supplied. SVD rank and
  pseudoinverse threshold singular values above `max(m,n) · ε · σ_0` unless a
  tolerance is supplied. `conditionNumber()` is `σ_0 / σ_{min(m,n)}` and
  returns `Infinity` for an exact zero smallest singular value. Chosen
  thresholds are observable through the `rank`/`rankEstimate` methods and
  options.
- **Orthogonality and ordering.** `SymmetricEigen` eigenvectors are orthonormal
  columns; eigenvalues are sorted ascending by default (descending when
  requested). SVD singular values are nonnegative and sorted descending;
  thin factors are `m × k` and `n × k`, full factors are `m × m` and `n × n`.
  `SchurDecomposition` produces `A = Q T Qᵀ` with orthogonal `Q` and
  quasi-upper-triangular `T` whose 1×1 and 2×2 diagonal blocks are exposed in
  `t()`; `invariantSubspace(k)` rejects dimensions that split a 2×2 block.
  `GeneralizedEigen` symmetric-path eigenvectors satisfy `Xᵀ B X = I` and
  `A X = B X Λ`; general-path complex eigenvectors are unit-norm and sorted by
  `(real, imaginary)`.
- **Krylov basis and Ritz state.** `mode: 'auto'` detects symmetry and selects
  Lanczos or Arnoldi; forcing `mode: 'lanczos'` on a non-symmetric matrix throws
  `NotSymmetricMatrixError`. Without an explicit `start`, a deterministic
  seeded pseudo-random vector (controlled by `seed`, default `0x39`) is
  normalized; an explicit zero start is rejected. The basis is orthonormal
  within validation tolerance; `projectedMatrix()` is the leading `d × d`
  projected matrix and
  `hessenberg()` includes the extra subdiagonal row. `realRitzPairs` requires
  Lanczos mode and returns real `{ value, vector, residual }` sorted descending
  by default; `complexRitzPairs` works for either mode and returns `Complex`
  values and `Complex[]` vectors with residual estimates
  `|lastSubdiagonal · y_{d-1}|`. GMRES state uses the initial vector as the
  right-hand side, solves the projected least-squares problem, and reports
  `status: 'converged' | 'maxIterations' | 'breakdown' | 'stagnated'`;
  `residual` is normalized by `max(startNorm, 1)`.
- **Tolerances.** Symmetry checks use a size- and scale-scaled epsilon default
  and accept an explicit `symmetryTolerance`. Numerical inputs are scaled
  internally in SVD and Schur to prevent overflow/underflow. Callers can
  override iteration (`maxSweeps`, `maxIterations`), convergence (`tolerance`),
  breakdown (`breakdownTolerance`), and rank thresholds; no direct
  factorization silently regularizes.

## Serialization

Each class has `serialize()` and a static `deserialize(json)` using the core
`{ type, version, ... }` envelope. Type tags are `LUFactorization`,
`CholeskyFactorization`, `QRFactorization`, `SVDFactorization`,
`SymmetricEigen`, `SchurDecomposition`, `GeneralizedEigen`, `KrylovSubspace`,
and `Complex`. Deserialization validates field shapes, finite values,
permutation structure, triangularity/orthogonality, and eigen ordering, and
throws `TypeError` on malformed payloads. Serialized factors store the compact
stored arrays (including packed Cholesky factors, QR reflectors and pivots,
SVD singular values and factors, Schur `T`/`Q`, generalized Cholesky factor and
eigen data, and Krylov basis/projected matrix) rather than the source matrix.
