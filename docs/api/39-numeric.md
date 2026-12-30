# Part 39 — Numeric: matrices, polynomials, decompositions, Krylov, spectral state, solvers, quadrature, and ODEs

**Module:** `ds-app/numeric` · **Source:** `src/numeric/` · **Status:** matrix containers, dense/sparse decompositions (LU, QR, Cholesky, SVD, symmetric eigen, Schur, generalized eigen), Krylov subspaces, FFT/spectral plans, power-spectral-density helpers, polynomials, Chebyshev series, subproduct trees, Sturm sequences, root finders, sparse iterative solvers, adaptive quadrature, and ODE integrators implemented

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
- FFT plans and spectral helpers: `FFTPlan` (arbitrary-length mixed-radix and
  Bluestein), `RealFFTPlan`, `ConvolutionPlan`, `DCTPlan`, window definitions
  (`rectangular`, `hann`, `hamming`, `blackman`, `kaiser`, `Window`),
  `ShortTimeFourierTransform`, `PowerSpectralDensity`, and periodogram/Welch
  helpers;
- polynomials and multipoint evaluation: `Polynomial` arithmetic/calculus,
  `ChebyshevSeries`, and `SubproductTree` for multipoint evaluation and
  interpolation;
- root finders: `SturmSequence`, closed-form quadratics, `aberth`,
  `durandKerner`, balanced companion-matrix + Schur roots, `bairstow`,
  `polynomialRoots`, and scalar `bisection`, `brent`, `ridders`, `secant`,
  `newton`, and `halley`;
- sparse iterative linear solvers: preconditioned `ConjugateGradient`,
  restarted `GMRES`, `BiCGSTAB`, `JacobiPreconditioner`, and shared solve
  reports;
- adaptive quadrature: reusable `GaussLegendreRule` and `GaussKronrodRule`
  rules plus `AdaptiveQuadrature` / `adaptiveQuadrature`;
- ODE integrators: fixed-step `RK4Integrator`, adaptive
  `DormandPrinceIntegrator`, and implicit `ImplicitEulerIntegrator` with a
  dense Newton solver;
- `Complex`, typed numeric errors, and deterministic JSON serialization.

The module-level guide is [`src/numeric/README.md`](../../src/numeric/README.md).
The original design note is [`docs/proposals/39-numeric.md`](../proposals/39-numeric.md).

**Part 41 extension (implemented):** `FFTPlan2D` lives in this module and is
specified in [Part 41](./41-vision.md#fftplan2d--ds-appnumeric-part-39).

## Common API

```ts
export type MatrixFormat =
  | 'dense' | 'view' | 'banded' | 'csr' | 'csc'
  | 'symmetric' | 'diagonal' | 'permutation'
  | 'toeplitz' | 'hankel' | 'circulant' | 'vandermonde' | 'low-rank'
  | 'block-sparse';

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

## FFT plans and spectral helpers

```ts
export type FFTInputElement = number | Complex | ComplexLike;
export type FFTInput = ArrayLike<FFTInputElement>;

export class FFTPlan {
  readonly size: number;
  readonly length: number;
  readonly algorithm: 'trivial' | 'radix-2' | 'mixed-radix' | 'bluestein';
  readonly factors: number[];
  readonly radices: number[];
  readonly bluesteinSize: number | undefined;
  constructor(size: number);
  static forSize(size: number): FFTPlan;
  forward(input: FFTInput, out?: Complex[]): Complex[];
  inverse(input: FFTInput, out?: Complex[]): Complex[];
  transform(input: FFTInput, out?: Complex[]): Complex[];
  forwardSplit(real: ArrayLike<number>, imaginary?: ArrayLike<number>): {
    real: Float64Array;
    imaginary: Float64Array;
  };
  inverseSplit(real: ArrayLike<number>, imaginary?: ArrayLike<number>): {
    real: Float64Array;
    imaginary: Float64Array;
  };
}

export class RealFFTPlan {
  readonly size: number;
  readonly twoSided: boolean;
  readonly oneSided: boolean;
  readonly binCount: number;
  readonly bins: number;
  readonly algorithm: 'trivial' | 'radix-2' | 'mixed-radix' | 'bluestein';
  constructor(size: number, options?: { twoSided?: boolean });
  static forSize(size: number, options?: { twoSided?: boolean }): RealFFTPlan;
  forward(input: ArrayLike<number>, out?: Complex[]): Complex[];
  transform(input: ArrayLike<number>, out?: Complex[]): Complex[];
  forwardSplit(input: ArrayLike<number>): {
    real: Float64Array;
    imaginary: Float64Array;
  };
  inverse(input: FFTInput, out?: Float64Array): Float64Array;
  inverseTransform(input: FFTInput, out?: Float64Array): Float64Array;
}

export type ConvolutionMode = 'full' | 'same' | 'valid';
export type ConvolutionMethod = 'fft' | 'direct';
export interface ConvolutionOptions {
  fftSize?: number;
  size?: number;
  method?: ConvolutionMethod;
  mode?: ConvolutionMode;
}
export class ConvolutionPlan {
  readonly kernelLength: number;
  readonly fftSize: number;
  readonly size: number;
  readonly method: ConvolutionMethod;
  readonly mode: ConvolutionMode;
  readonly chunkSize: number;
  constructor(kernel: ArrayLike<number>, options?: ConvolutionOptions);
  get kernel(): Float64Array;
  convolve(signal: ArrayLike<number>, out?: Float64Array, options?: { mode?: ConvolutionMode }): Float64Array;
  convolve(signal: ArrayLike<number>, mode: ConvolutionMode, out?: Float64Array): Float64Array;
  convolution(...same overloads...): Float64Array;
  apply(...same overloads...): Float64Array;
  correlate(...same overloads...): Float64Array;
  correlation(...same overloads...): Float64Array;
  full(signal: ArrayLike<number>, out?: Float64Array): Float64Array;
  same(signal: ArrayLike<number>, out?: Float64Array): Float64Array;
  valid(signal: ArrayLike<number>, out?: Float64Array): Float64Array;
  overlapAdd(signal: ArrayLike<number>, blockSize?: number): Float64Array;
  overlapSave(signal: ArrayLike<number>, blockSize?: number): Float64Array;
}

export type DCTType = 1 | 2 | 3 | 4;
export type DCTNormalization = 'orthonormal' | 'unnormalized';
export interface DCTOptions {
  type?: DCTType;
  normalization?: DCTNormalization;
  norm?: DCTNormalization;
  orthonormal?: boolean;
}
export class DCTPlan {
  readonly size: number;
  readonly type: DCTType;
  readonly normalization: DCTNormalization;
  readonly norm: DCTNormalization;
  constructor(size: number, options?: DCTOptions);
  static forSize(size: number, options?: DCTOptions): DCTPlan;
  forward(input: ArrayLike<number>, out?: Float64Array): Float64Array;
  inverse(input: ArrayLike<number>, out?: Float64Array): Float64Array;
  transform(input: ArrayLike<number>, out?: Float64Array): Float64Array;
}

export type WindowType = 'rectangular' | 'hann' | 'hamming' | 'blackman' | 'kaiser';
export type WindowSymmetry = 'periodic' | 'symmetric';
export interface WindowOptions { symmetry?: WindowSymmetry; beta?: number }
export interface WindowStats {
  type: WindowType;
  size: number;
  symmetry: WindowSymmetry;
  coherentGain: number;
  energy: number;
  beta?: number;
}
export class Window {
  readonly type: WindowType;
  readonly size: number;
  readonly symmetry: WindowSymmetry;
  readonly beta: number | undefined;
  constructor(type: WindowType, size: number, options?: WindowOptions);
  constructor(size: number, type: WindowType, options?: WindowOptions);
  static rectangular(size: number, options?: WindowOptions): Window;
  static hann(size: number, options?: WindowOptions): Window;
  static hamming(size: number, options?: WindowOptions): Window;
  static blackman(size: number, options?: WindowOptions): Window;
  static kaiser(size: number, betaOrOptions?: number | WindowOptions): Window;
  get length(): number;
  get(index: number): number;
  sample(index: number): number;
  toArray(): Float64Array;
  samples(): Float64Array;
  coherentGain(): number;
  energy(): number;
  stats(): WindowStats;
}
export function rectangular(size: number, options?: WindowOptions): Float64Array;
export function hann(size: number, options?: WindowOptions): Float64Array;
export function hamming(size: number, options?: WindowOptions): Float64Array;
export function blackman(size: number, options?: WindowOptions): Float64Array;
export function kaiser(size: number, betaOrOptions?: number | WindowOptions): Float64Array;
export function createWindow(type: WindowType, size: number, options?: WindowOptions): Float64Array;
export function windowCoherentGain(samples: ArrayLike<number>): number;
export function windowEnergy(samples: ArrayLike<number>): number;
export function windowStats(samples: ArrayLike<number>): WindowStats;
export function besselI0(value: number): number;

export interface STFTOptions {
  frameSize?: number;
  windowSize?: number;
  fftSize?: number;
  nFft?: number;
  hopSize?: number;
  hop?: number;
  window?: WindowType | Window | ArrayLike<number>;
  windowOptions?: WindowOptions;
  symmetry?: WindowSymmetry;
  beta?: number;
  twoSided?: boolean;
  pad?: boolean;
}
export class ShortTimeFourierTransform {
  readonly frameSize: number;
  readonly fftSize: number;
  readonly hopSize: number;
  readonly twoSided: boolean;
  readonly pad: boolean;
  readonly windowType: WindowType | 'custom';
  readonly windowSymmetry: WindowSymmetry;
  readonly beta: number | undefined;
  readonly binCount: number;
  constructor(frameSize: number, options?: STFTOptions);
  constructor(options: STFTOptions);
  static forFrameSize(frameSize: number, options?: STFTOptions): ShortTimeFourierTransform;
  get window(): Float64Array;
  windowSamples(): Float64Array;
  frameCount(signalOrLength: number | ArrayLike<number>): number;
  frameCountForLength(length: number): number;
  frames(signal: ArrayLike<number>): Float64Array[];
  transform(signal: ArrayLike<number>): Complex[][];
  stft(signal: ArrayLike<number>): Complex[][];
  magnitude(signal: ArrayLike<number>): DenseMatrix;
  power(signal: ArrayLike<number>): DenseMatrix;
  frequencies(sampleRate?: number): Float64Array;
}

export type PSDScaling = 'density' | 'spectrum';
export type PSDDetrend = 'none' | 'constant';
export interface PSDOptions {
  frameSize?: number;
  windowSize?: number;
  fftSize?: number;
  nFft?: number;
  hopSize?: number;
  hop?: number;
  window?: WindowType | Window | ArrayLike<number>;
  windowOptions?: WindowOptions;
  symmetry?: WindowSymmetry;
  beta?: number;
  sampleRate?: number;
  scaling?: PSDScaling;
  detrend?: PSDDetrend;
  twoSided?: boolean;
}
export class PowerSpectralDensity {
  constructor(frameSize: number, options?: PSDOptions);
  constructor(options?: PSDOptions);
  readonly frameSize: number | undefined;
  readonly fftSize: number | undefined;
  readonly hopSize: number | undefined;
  readonly sampleRate: number;
  readonly scaling: PSDScaling;
  readonly detrend: PSDDetrend;
  readonly twoSided: boolean;
  readonly windowType: WindowType | 'custom';
  periodogram(signal: ArrayLike<number>, out?: Float64Array, options?: PSDOptions): Float64Array;
  periodogram(signal: ArrayLike<number>, options?: PSDOptions, out?: Float64Array): Float64Array;
  welch(signal: ArrayLike<number>, out?: Float64Array, options?: PSDOptions): Float64Array;
  welch(signal: ArrayLike<number>, options?: PSDOptions, out?: Float64Array): Float64Array;
  estimate(signal: ArrayLike<number>, method?: 'periodogram' | 'welch', options?: PSDOptions): Float64Array;
  frequencies(sampleRate?: number, fftSize?: number): Float64Array;
}
export function periodogram(signal: ArrayLike<number>, options?: PSDOptions): Float64Array;
export function welch(signal: ArrayLike<number>, options?: PSDOptions): Float64Array;
export function powerSpectrumFrequencies(fftSize: number, sampleRate?: number, twoSided?: boolean): Float64Array;
export function fft(input: FFTInput): Complex[];
export function ifft(input: FFTInput): Complex[];
export function convolve(signal: ArrayLike<number>, kernel: ArrayLike<number>, options?: ConvolutionOptions & { mode?: ConvolutionMode }): Float64Array;
export function correlate(signal: ArrayLike<number>, kernel: ArrayLike<number>, options?: ConvolutionOptions & { mode?: ConvolutionMode }): Float64Array;
export function dct(input: ArrayLike<number>, options?: DCTOptions): Float64Array;
export function idct(input: ArrayLike<number>, options?: DCTOptions): Float64Array;
export function stft(signal: ArrayLike<number>, options: STFTOptions): Complex[][];
```

All spectral plans are read-only after construction, reject non-finite inputs,
and expose `validate()` plus `{ type, version, ... }` serialization. Forward
complex transforms are unnormalized and inverse transforms divide by `n`; real
transforms default to `floor(n / 2) + 1` nonnegative bins (or all `n` with
`twoSided: true`). Plans rebuild twiddle/chirp tables on deserialization instead
of storing derived tables.

### Spectral implementations and complexity

Definitions: `n` transform size, `F = fftSize` convolution/padded frame length,
`M` kernel length, `N` signal length, `L = F - M + 1` overlap-add chunk size,
`frames` number of STFT/Welch frames, `bins` output bin count.

| Type | Constructor / preprocessing | Space | Key queries |
|------|-----------------------------|-------|-------------|
| `FFTPlan` | `O(n log n)` mixed-radix (2,3,5) or Bluestein setup | `O(n)` tables (`O(M)` Bluestein buffers, `M >= 2n-1` power of two) | `forward`/`inverse`/`transform` `O(n log n)`, `forwardSplit`/`inverseSplit` `O(n log n)`, `factors`/`radices` copies |
| `RealFFTPlan` | inner complex plan(s), `O(n log n)` | `O(n)` | `forward`/`forwardSplit` `O(n log n)` packed output, `inverse` `O(n log n)` scaled by `1/n` |
| `ConvolutionPlan` | precompute padded kernel and reversed-kernel spectra once, `O(F log F)` | `O(F)` spectra | `convolve`/`correlate`/`apply` FFT `O((N/L + 1) F log F)` or direct `O(NM)`; `overlapAdd`/`overlapSave` full result using `1 <= blockSize <= L` on FFT plans; `full`/`same`/`valid` slice offsets fixed |
| `DCTPlan` | cached FFT plan of length `2n`, `4n`, or `2(n-1)` | `O(n)` tables | `forward`/`inverse` `O(n log n)` for modes I–IV and both normalizations; DCT-I requires `n >= 2` |
| `Window` / window functions | generate samples `O(n)` | `O(n)` | `get`/`sample` `O(1)`, `toArray`/`samples` `O(n)`, `coherentGain`/`energy`/`stats` `O(n)`; periodic default, symmetric uses `n - 1` |
| `ShortTimeFourierTransform` | one cached `RealFFTPlan(F)` | `O(F)` plan + `O(frames · bins)` result | `frameCount` `O(1)`, `frames`/`transform`/`magnitude`/`power` `O(frames · F log F)`, `frequencies` `O(bins)` |
| `PowerSpectralDensity` | caches `RealFFTPlan` by `(fftSize, twoSided)` | `O(bins + F)` per cached plan | `periodogram` `O(N + F log F)` over the whole signal; `welch` `O(frames · (frameSize + F log F))`; `frequencies` `O(bins)` |

### Spectral semantics and invariants

- **FFT lengths.** `size` may be `0`, `1`, any power of two (`radix-2`), any
  5-smooth size (`mixed-radix` using factors 2, 3, 5), or any other integer
  (`bluestein`). `factors` is the prime factorization of `size`; `radices` is
  empty for non-smooth/trivial plans; `bluesteinSize` is the power-of-two
  convolution length `>= 2n - 1`. Forward/inverse round-trips are within
  floating-point tolerance for all supported lengths.
- **Real packing.** `RealFFTPlan.forward` returns nonnegative bins by default
  and all bins when `twoSided`; `inverse` accepts the same packing and returns
  `n` real samples. One-sided inverse reconstructs the Hermitian mirror
  internally.
- **Convolution modes.** `full` length is `N + M - 1`; `same` has length `N`
  starting at `floor((M - 1) / 2)`; `valid` has length `max(N - M + 1, 0)`
  starting at `M - 1`. Correlation is convolution with the kernel reversed.
  Empty signals or kernels return a zero-length result. FFT and direct methods
  agree to tolerance; overlap-add and overlap-save return the full result and
  require positive `blockSize <= chunkSize` on FFT plans.
- **DCT conventions.** Default is orthonormal DCT-II; `unnormalized` uses the
  explicit cosine sums documented in `src/numeric/README.md`. DCT-II and
  DCT-III are inverse pairs (orthonormal, or scaled by `1/n` unnormalized);
  DCT-I and DCT-IV use endpoint/interior and `sqrt(2/n)` weights as documented.
- **Window normalization.** Every window function/`Window` reports coherent gain
  (`sum / n`) and energy (`sum of squared samples`). `periodic` is the default
  (DFT-even denominator `n`; Kaiser uses `2i/n - 1`), `symmetric` uses `n - 1`.
  Size `0` is empty, size `1` is `[1]`; Kaiser beta must be finite in `[0, 700]`
  (default `8.6`).
- **STFT.** Frames start at `0, hopSize, ...`. Without `pad`, frames exist only
  while a full `frameSize` fits; with `pad`, starts continue while `start <
  signal.length` with a zero-filled tail. Frames are windowed, zero-padded to
  `fftSize`, transformed; output bin count is one-sided by default. The window
  is recorded on the plan and serialized with it.
- **PSD scaling.** Periodogram uses the entire signal as one frame; Welch
  segments by `frameSize` with `hopSize` and mean-averages bins. `density`
  divides by `sampleRate * Σw²`, `spectrum` by `Σw²`; one-sided output doubles
  positive bins except Nyquist, DC/Nyquist are not doubled, and two-sided output
  is unchanged. `detrend: 'constant'` removes the mean of actual samples before
  windowing. Custom window sample arrays must match `frameSize`.

## Polynomial, multipoint, and root-finding API

```ts
export type PolynomialInput = Polynomial | ArrayLike<number>;

export interface DivisionResult extends Iterable<Polynomial> {
  readonly quotient: Polynomial;
  readonly remainder: Polynomial;
}
export interface PolynomialGcdOptions { tolerance?: number }
export interface SquareFreeFactor {
  readonly polynomial: Polynomial;
  readonly multiplicity: number;
}

export class Polynomial {
  constructor(coefficients?: ArrayLike<number>);
  static zero(): Polynomial;
  static one(): Polynomial;
  static constant(value: number): Polynomial;
  static monomial(degree: number, coefficient?: number): Polynomial;
  static fromRoots(roots: ArrayLike<number>, leading?: number): Polynomial;
  static fromCoefficients(coefficients: ArrayLike<number>): Polynomial;
  readonly coefficients: Float64Array;
  readonly degree: number;
  readonly length: number;
  readonly isZero: boolean;
  readonly isConstant: boolean;
  readonly leadingCoefficient: number;
  readonly constantTerm: number;
  coefficient(degree: number): number;
  toArray(): Float64Array;
  evaluate(x: number): number;
  evaluateComplex(z: Complex | ComplexLike | number): Complex;
  evaluateWithDerivative(x: number): { value: number; derivative: number };
  evaluateWithDerivativeComplex(z: Complex | ComplexLike | number): {
    value: Complex; derivative: Complex;
  };
  derivative(order?: number): Polynomial;
  integral(constant?: number): Polynomial;
  clone(): Polynomial;
  monic(): Polynomial;
  scale(factor: number): Polynomial;
  neg(): Polynomial;
  add(other: PolynomialInput): Polynomial;
  sub(other: PolynomialInput): Polynomial;
  multiply(other: PolynomialInput): Polynomial;
  divideAndRemainder(divisor: PolynomialInput): DivisionResult;
  divide(divisor: PolynomialInput): Polynomial;
  remainder(divisor: PolynomialInput): Polynomial;
  gcd(other: PolynomialInput, options?: PolynomialGcdOptions): Polynomial;
  lcm(other: PolynomialInput): Polynomial;
  squareFreePart(options?: PolynomialGcdOptions): Polynomial;
  squareFreeDecomposition(options?: PolynomialGcdOptions): SquareFreeFactor[];
  compose(other: PolynomialInput): Polynomial;
  power(exponent: number): Polynomial;
  companionMatrix(): DenseMatrix;
  roots(options?: PolynomialRootsOptions): PolynomialRootList;
  equals(other: PolynomialInput, tolerance?: number): boolean;
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): Polynomial;
}
export function evaluatePolynomial(coefficients: ArrayLike<number>, x: number): number;
export function derivativePolynomial(coefficients: ArrayLike<number>): Float64Array;
export function addPolynomials(a: ArrayLike<number>, b: ArrayLike<number>): Float64Array;
export function subtractPolynomials(a: ArrayLike<number>, b: ArrayLike<number>): Float64Array;
export function multiplyPolynomials(a: ArrayLike<number>, b: ArrayLike<number>): Float64Array;
export function polynomialDegree(coefficients: ArrayLike<number>): number;
export function trimPolynomialCoefficients(
  coefficients: ArrayLike<number>, tolerance?: number,
): Float64Array;
export function companionMatrix(input: PolynomialInput): DenseMatrix;

export class ChebyshevSeries {
  constructor(coefficients?: ArrayLike<number>);
  static zero(): ChebyshevSeries;
  static constant(value: number): ChebyshevSeries;
  static nodes(size: number): Float64Array;
  static fromPowerBasis(polynomial: PolynomialInput): ChebyshevSeries;
  static fromPolynomial(polynomial: PolynomialInput): ChebyshevSeries;
  static interpolate(values: ArrayLike<number>): ChebyshevSeries;
  static interpolate(nodes: ArrayLike<number>, values: ArrayLike<number>): ChebyshevSeries;
  static fromValues(values: ArrayLike<number>): ChebyshevSeries;
  readonly coefficients: Float64Array;
  readonly degree: number;
  readonly length: number;
  readonly isZero: boolean;
  evaluate(x: number): number;
  derivative(): ChebyshevSeries;
  integral(constant?: number): ChebyshevSeries;
  toPowerBasis(): Polynomial;
  equals(other: ChebyshevSeries | ArrayLike<number>, tolerance?: number): boolean;
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): ChebyshevSeries;
}
export function chebyshevNodes(size: number): Float64Array;

export class SubproductTree {
  constructor(points: ArrayLike<number>);
  static from(points: ArrayLike<number>): SubproductTree;
  readonly size: number;
  readonly count: number;
  readonly height: number;
  readonly nodeCount: number;
  readonly points: Float64Array;
  readonly root: Polynomial;
  rootPolynomial(): Polynomial;
  product(): Polynomial;
  levels(): Float64Array[][];
  evaluate(polynomial: PolynomialInput): Float64Array;
  evaluateAll(polynomial: PolynomialInput): Float64Array;
  valuesAt(polynomial: PolynomialInput): Float64Array;
  multipointEvaluate(polynomial: PolynomialInput): Float64Array;
  barycentricWeights(): Float64Array;
  interpolate(values: ArrayLike<number>): Polynomial;
  interpolatePolynomial(values: ArrayLike<number>): Polynomial;
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): SubproductTree;
}

export interface SturmOptions {
  tolerance?: number;
  evaluationTolerance?: number;
}
export interface SturmIsolationOptions {
  precision?: number;
  tolerance?: number;
  maxIterations?: number;
}
export interface SturmInterval { readonly low: number; readonly high: number; }
export class SturmSequence {
  constructor(polynomial: PolynomialInput, options?: SturmOptions);
  static from(polynomial: PolynomialInput, options?: SturmOptions): SturmSequence;
  readonly polynomial: Polynomial;
  readonly degree: number;
  readonly length: number;
  readonly tolerance: number;
  sequence(): Polynomial[];
  terms(): Polynomial[];
  signVariations(x: number): number;
  variationsAt(x: number): number;
  signChanges(x: number): number;
  countRoots(low: number, high: number): number;
  countRootsInInterval(low: number, high: number): number;
  rootBound(): number;
  isolate(options?: SturmIsolationOptions): SturmInterval[];
  isolatingIntervals(options?: SturmIsolationOptions): SturmInterval[];
  isolateRoots(options?: SturmIsolationOptions): SturmInterval[];
  realRoots(options?: SturmIsolationOptions): Float64Array;
  roots(options?: SturmIsolationOptions): Float64Array;
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): SturmSequence;
}

export interface PolynomialRoot {
  readonly value: Complex;
  readonly multiplicity: number | null;
  readonly residual: number;
}
export interface PolynomialRootReport {
  readonly status: SolveStatus;
  readonly iterations: number;
  readonly residual: number;
  readonly roots: PolynomialRoot[];
}
export type PolynomialRootList = PolynomialRoot[] & PolynomialRootReport;
export type PolynomialRootMethod =
  | 'auto' | 'closed-form' | 'aberth' | 'durand-kerner'
  | 'companion' | 'bairstow' | 'sturm';
export interface PolynomialRootsOptions {
  method?: PolynomialRootMethod;
  tolerance?: number;
  maxIterations?: number;
  seed?: number;
  distinct?: boolean;
  polish?: boolean;
  coefficientTolerance?: number;
  precision?: number;
}
export interface PolynomialRealRootOptions {
  coefficientTolerance?: number;
  evaluationTolerance?: number;
  precision?: number;
  tolerance?: number;
  maxIterations?: number;
}
export function quadraticRoots(a: number, b: number, c: number): PolynomialRootList;
export function closedFormRoots(input: PolynomialInput): PolynomialRootList;
export function aberth(input: PolynomialInput, options?: PolynomialRootsOptions): PolynomialRootList;
export const aberthEhrlich: typeof aberth;
export function durandKerner(input: PolynomialInput, options?: PolynomialRootsOptions): PolynomialRootList;
export function balancedCompanionMatrix(input: PolynomialInput): DenseMatrix;
export function companionMatrixRoots(input: PolynomialInput, options?: PolynomialRootsOptions): PolynomialRootList;
export function companionRoots(input: PolynomialInput, options?: PolynomialRootsOptions): PolynomialRootList;
export function bairstow(input: PolynomialInput, options?: PolynomialRootsOptions): PolynomialRootList;
export function sturmRoots(input: PolynomialInput, options?: PolynomialRootsOptions): PolynomialRootList;
export function sturmRealRoots(input: PolynomialInput, options?: PolynomialRealRootOptions): Float64Array;
export function polynomialRoots(input: PolynomialInput, options?: PolynomialRootsOptions): PolynomialRootList;
export function findPolynomialRoots(input: PolynomialInput, options?: PolynomialRootsOptions): PolynomialRootList;

export interface ScalarRootOptions {
  tolerance?: number;
  residualTolerance?: number;
  functionTolerance?: number;
  maxIterations?: number;
  derivative?: (x: number) => number;
  secondDerivative?: (x: number) => number;
  derivativeStep?: number;
}
export interface RootBracket { readonly low: number; readonly high: number; }
export interface ScalarRootResult {
  readonly value: number;
  readonly root: number;
  readonly status: SolveStatus;
  readonly iterations: number;
  readonly residual: number;
  readonly converged: boolean;
  readonly bracket?: RootBracket;
}
export function bisection(f: (x: number) => number, low: number, high: number, options?: ScalarRootOptions): ScalarRootResult;
export function brent(f: (x: number) => number, low: number, high: number, options?: ScalarRootOptions): ScalarRootResult;
export function ridders(f: (x: number) => number, low: number, high: number, options?: ScalarRootOptions): ScalarRootResult;
export function secant(f: (x: number) => number, x0: number, x1: number, options?: ScalarRootOptions): ScalarRootResult;
export function newton(f: (x: number) => number, x0: number, options?: ScalarRootOptions): ScalarRootResult;
export function newton(f: (x: number) => number, x0: number, derivative: (x: number) => number, options?: ScalarRootOptions): ScalarRootResult;
export function newton(f: (x: number) => number, derivative: (x: number) => number, x0: number, options?: ScalarRootOptions): ScalarRootResult;
export function halley(f: (x: number) => number, x0: number, options?: ScalarRootOptions): ScalarRootResult;
export function halley(f: (x: number) => number, x0: number, derivative: (x: number) => number, options?: ScalarRootOptions): ScalarRootResult;
export function halley(f: (x: number) => number, x0: number, derivative: (x: number) => number, secondDerivative: (x: number) => number, options?: ScalarRootOptions): ScalarRootResult;
export function halley(f: (x: number) => number, derivative: (x: number) => number, secondDerivative: (x: number) => number, x0: number, options?: ScalarRootOptions): ScalarRootResult;
export const bisectionRoot: typeof bisection;
export const brentRoot: typeof brent;
export const riddersRoot: typeof ridders;
export const secantRoot: typeof secant;
export const newtonRoot: typeof newton;
export const halleyRoot: typeof halley;
```

### Polynomial-layer implementations and complexity

Definitions: `n` polynomial degree, `m` divisor degree, `k` point count,
`M(n)` polynomial multiplication cost, `d` iteration count for simultaneous
root solvers, `b` Cauchy bound, `ε` target tolerance.

| Type | Representation / preprocessing | Space | Key queries |
|------|--------------------------------|-------|-------------|
| `Polynomial` | ASCENDING real coefficients, trailing zeros trimmed, zero = empty (`degree -1`); immutable | `O(n)` | `evaluate`/calculus `O(n)`; add/scale `O(n)`; multiply `O(n²)` naive or safe FFT/ConvolutionPlan path; division `O(nm)` long form or reversal + Newton series fast path; gcd/square-free repeated divisions; `companionMatrix` `O(n²)`; `roots` delegates to `polynomialRoots` |
| `ChebyshevSeries` | ASCENDING Chebyshev coefficients `c_k` for `Σ c_k T_k`; Clenshaw evaluation | `O(n)` (+ `O(n²)` temporary tables for conversion) | `evaluate`/`derivative`/`integral` `O(n)`; `toPowerBasis`/`fromPowerBasis` `O(n²)`; canonical interpolation `O(n²)`; arbitrary-node interpolation via Newton `O(n²)` |
| `SubproductTree` | Balanced leaves `(x - x_i)` with internal node products | `O(k log k)` coefficients | build/evaluate/interpolate `O(M(k) log k)`; `barycentricWeights` one multipoint derivative evaluation; duplicate nodes throw on interpolation |
| `SturmSequence` | Monic square-free chain `p_0, p_1 = p_0', p_{i+1} = -rem(p_{i-1}, p_i)`, terms scaled by positive constants | `O(n²)` | build `O(n²)` divisions; `signVariations` `O(n²)`; `countRoots` one query; `isolate` splits/bisects with sign-variation queries; `realRoots` refines with bisection |
| Polynomial root finders | Closed form (`degree <= 2`), Aberth, Durand–Kerner, balanced companion + Schur, Bairstow, Sturm | `O(n)` to `O(n²)` | closed form `O(1)`; iterative `O(n²)` per iteration up to `maxIterations`; companion `O(n³)`; Bairstow deflation `O(n³)` worst case; Sturm cost plus isolation |
| Scalar root finders | Stateless function/derivative evaluators | `O(1)` | `bisection` `O(log((b-a)/ε))`; `brent`/`ridders` superlinear with bracket; `secant`/`newton`/`halley` local iterations, finite-difference derivatives when omitted |

### Polynomial and root-finding semantics

- **Canonical coefficients.** `Polynomial` and `ChebyshevSeries` trim trailing
  zeros, normalize `-0`, reject non-finite inputs, and serialize canonical
  coefficients; deserialization rejects trailing zeros. Coefficients are
  ascending (constant term first). `evaluateComplex` accepts `Complex`, numbers,
  or complex-like objects.
- **Safe fast paths.** Polynomial multiplication switches to the FFT
  convolution path only above the direct threshold and after a scale/condition
  guard and edge-coefficient check; it falls back to direct convolution when
  FFT rounding or overflow would be unsafe. Large division uses reversal plus a
  Newton series inverse with the same guarded multiplication; high dynamic
  range or ill-conditioning can still limit power-basis accuracy, and division
  by zero throws `RangeError`. `divideAndRemainder` returns an iterable
  `{ quotient, remainder }`.
- **GCD and square-free.** `gcd` returns monic results and cleans remainders
  with a scaled epsilon tolerance unless `tolerance` is given.
  `squareFreeDecomposition` uses Yun's algorithm and returns monic factors in
  increasing multiplicity order; `squareFreePart` returns the monic square-free
  part. Constants and zero have no square-free factors.
- **Chebyshev conventions.** Clenshaw evaluation is `O(n)`. Power-basis
  conversion is `O(n²)` and lossy at high degree. `integral(constant)` returns
  an antiderivative with value `constant` at `x = 0`; differentiating recovers
  the series. Canonical interpolation uses first-kind nodes
  `cos((2i + 1)π / (2n))` in decreasing order; arbitrary nodes must be distinct.
- **Subproduct tree.** Evaluation and interpolation return results in input
  point order / degree `< k`. Repeated points make interpolation throw
  `RangeError`. `validate()` checks leaf factors and every internal product.
  Serialization stores points only and rebuilds node polynomials.
- **Sturm chains.** Repeated roots are removed through the square-free part, so
  `countRoots`, `isolate`, and `realRoots` report distinct real roots;
  complex roots are ignored. `countRoots(low, high)` counts in `(low, high]`,
  throws `RangeError` for `low > high`, and returns `0` when `low === high`.
  Isolation returns sorted disjoint intervals of width at most `precision`
  (default `1e-10 · max(1, bound)`). The zero polynomial throws `RangeError`.
  `validate()` checks term degrees and remainder relations.
- **Polynomial roots.** `PolynomialRoot` carries `value` (`Complex`),
  `multiplicity` (`number | null`), and absolute residual `|p(z)|` on the
  original coefficients. `PolynomialRootList` is an array augmented with
  non-enumerable `status`, `iterations`, `residual`, and `roots` report fields.
  `auto` uses `closedFormRoots` through degree two and Aberth with
  companion-matrix fallback above; `closed-form` rejects degree > 2. With
  `distinct: true` (default), square-free decomposition returns one entry per
  distinct root with its multiplicity (simple roots multiplicity `1`);
  `distinct: false` returns one raw solver entry per degree. `method: 'sturm'`
  returns certified real roots only. Roots are sorted by real then imaginary
  part and near-zero imaginary parts are snapped to zero. `quadraticRoots`
  uses the cancellation-free formula and reports double roots with
  multiplicity `2`. Companion roots use Osborne diagonal balancing + Schur;
  Bairstow extraction reports `maxIterations` on failure; iterative methods
  report `maxIterations`/`breakdown`/`stagnated` instead of throwing. The zero
  polynomial throws `RangeError`; constants yield an empty list. Default seed
  `0x39` makes Aberth/Durand–Kerner deterministic.
- **Scalar roots.** `ScalarRootResult` exposes `value` and `root` aliases,
  `status`, `iterations`, absolute residual `|f(root)|`, `converged`, and an
  optional `bracket` for `bisection`/`brent`/`ridders`. Bracket methods require
  `low < high` and a sign change (or an endpoint root), returning `iterations:
  0` for an endpoint root; invalid brackets throw `RangeError`. `newton`
  accepts `(f, x0, options?)`, `(f, x0, df, options?)`, or `(f, df, x0,
  options?)`; `halley` adds optional second-derivative positions, and both
  support `options.derivative`/`secondDerivative` with finite-difference
  fallbacks. Non-finite `f`/derivative values throw `TypeError`. Exhausting
  `maxIterations` returns `status: 'maxIterations'` with `converged: false`;
  zero derivatives/denominators return `breakdown`; no-progress steps return
  `stagnated`.

## Sparse iterative solvers, adaptive quadrature, and ODE integrators

```ts
export type IterativeMatrixInput =
  | NumericMatrix
  | ArrayLike<ArrayLike<number>>
  | {
      readonly rows: number;
      readonly columns: number;
      matvec(x: ArrayLike<number>, out?: Float64Array): ArrayLike<number>;
      get?(row: number, column: number): number;
      validate?(): true | string;
    };

export type PreconditionerName = 'none' | 'jacobi' | 'diagonal';
export type PreconditionerFunction = (
  x: ArrayLike<number>, out?: Float64Array,
) => ArrayLike<number>;
export type PreconditionerInput =
  | PreconditionerName
  | PreconditionerFunction
  | { apply(x: ArrayLike<number>, out?: Float64Array): ArrayLike<number> }
  | { solve(x: ArrayLike<number>, out?: Float64Array): ArrayLike<number> };

export interface IterativeSolverOptions {
  tolerance?: number;
  relativeTolerance?: number;
  absoluteTolerance?: number;
  residualTolerance?: number;
  atol?: number;
  maxIterations?: number;
  initialGuess?: ArrayLike<number>;
  x0?: ArrayLike<number>;
  initial?: ArrayLike<number>;
  preconditioner?: PreconditionerInput;
}
export interface GMRESOptions extends IterativeSolverOptions {
  restart?: number;
  reorthogonalize?: boolean;
}
export interface IterativeSolveResult {
  readonly value: Float64Array;
  readonly solution: Float64Array;
  readonly x: Float64Array;
  readonly status: SolveStatus;
  readonly iterations: number;
  readonly residual: number;
  readonly absoluteResidual: number;
  readonly converged: boolean;
  readonly method: 'cg' | 'gmres' | 'bicgstab';
  readonly restarts: number;
  readonly history: Float64Array;
}
export class JacobiPreconditioner {
  constructor(matrix: IterativeMatrixInput);
  static fromDiagonal(diagonal: ArrayLike<number>): JacobiPreconditioner;
  readonly size: number;
  inverseDiagonal(): Float64Array;
  apply(x: ArrayLike<number>, out?: Float64Array): Float64Array;
  solve(x: ArrayLike<number>, out?: Float64Array): Float64Array;
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): JacobiPreconditioner;
}
export class ConjugateGradient {
  constructor(matrix: IterativeMatrixInput, options?: IterativeSolverOptions);
  static fromMatrix(matrix: IterativeMatrixInput, options?: IterativeSolverOptions): ConjugateGradient;
  solve(b: ArrayLike<number>, options?: IterativeSolverOptions, out?: Float64Array): IterativeSolveResult;
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): ConjugateGradient;
}
export class GMRES {
  constructor(matrix: IterativeMatrixInput, options?: GMRESOptions);
  static fromMatrix(matrix: IterativeMatrixInput, options?: GMRESOptions): GMRES;
  solve(b: ArrayLike<number>, options?: GMRESOptions, out?: Float64Array): IterativeSolveResult;
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): GMRES;
}
export class BiCGSTAB {
  constructor(matrix: IterativeMatrixInput, options?: IterativeSolverOptions);
  static fromMatrix(matrix: IterativeMatrixInput, options?: IterativeSolverOptions): BiCGSTAB;
  solve(b: ArrayLike<number>, options?: IterativeSolverOptions, out?: Float64Array): IterativeSolveResult;
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): BiCGSTAB;
}
export function conjugateGradient(matrix: IterativeMatrixInput, b: ArrayLike<number>, options?: IterativeSolverOptions & { out?: Float64Array }): IterativeSolveResult;
export function gmres(matrix: IterativeMatrixInput, b: ArrayLike<number>, options?: GMRESOptions & { out?: Float64Array }): IterativeSolveResult;
export function bicgstab(matrix: IterativeMatrixInput, b: ArrayLike<number>, options?: IterativeSolverOptions & { out?: Float64Array }): IterativeSolveResult;
export const cg: typeof conjugateGradient;
export const biCGSTAB: typeof bicgstab;

export interface QuadratureInterval {
  readonly low: number;
  readonly high: number;
  readonly value: number;
  readonly error: number;
  readonly depth: number;
  readonly evaluations: number;
}
export interface QuadratureResult {
  readonly value: number;
  readonly integral: number;
  readonly estimate: number;
  readonly error: number;
  readonly estimatedError: number;
  readonly status: SolveStatus;
  readonly iterations: number;
  readonly refinements: number;
  readonly evaluations: number;
  readonly converged: boolean;
  readonly intervals: readonly QuadratureInterval[];
}
export interface QuadratureOptions {
  tolerance?: number;
  tol?: number;
  absoluteTolerance?: number;
  atol?: number;
  relativeTolerance?: number;
  rtol?: number;
  maxIterations?: number;
  maxRefinements?: number;
  maxIntervals?: number;
  maxEvaluations?: number;
  initialSubdivisions?: number;
  subdivisions?: number;
}
export class GaussLegendreRule {
  constructor(order: number);
  static forOrder(order: number): GaussLegendreRule;
  readonly order: number;
  readonly n: number;
  readonly nodeCount: number;
  readonly exactDegree: number;
  readonly nodes: Float64Array;
  readonly weights: Float64Array;
  apply(f: (x: number) => number, low: number, high: number): number;
  integrate(f: (x: number) => number, low: number, high: number): QuadratureResult;
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): GaussLegendreRule;
}
export interface QuadratureRuleEvaluation {
  readonly value: number;
  readonly error: number;
  readonly evaluations: number;
}
export class GaussKronrodRule {
  constructor();
  readonly order: number;       // 15
  readonly gaussOrder: number; // 7
  readonly nodeCount: number;
  readonly nodes: Float64Array;
  readonly weights: Float64Array;
  readonly gaussNodes: Float64Array;
  readonly gaussWeights: Float64Array;
  evaluate(f: (x: number) => number, low: number, high: number): QuadratureRuleEvaluation;
  integrate(f: (x: number) => number, low: number, high: number): QuadratureResult;
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): GaussKronrodRule;
}
export class AdaptiveQuadrature {
  constructor(options?: QuadratureOptions);
  static fromOptions(options?: QuadratureOptions): AdaptiveQuadrature;
  integrate(f: (x: number) => number, low: number, high: number, options?: QuadratureOptions): QuadratureResult;
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): AdaptiveQuadrature;
}
export function gaussLegendreRule(order: number): GaussLegendreRule;
export function gaussLegendre(order: number): GaussLegendreRule;
export function gaussLegendre(f: (x: number) => number, low: number, high: number, orderOrOptions?: number | { order?: number }): QuadratureResult;
export function gaussKronrodRule(): GaussKronrodRule;
export function gaussKronrod(): GaussKronrodRule;
export function gaussKronrod(f: (x: number) => number, low: number, high: number): QuadratureResult;
export function adaptiveQuadrature(f: (x: number) => number, low: number, high: number, options?: QuadratureOptions): QuadratureResult;
export const adaptiveGaussKronrod: typeof adaptiveQuadrature;
export const quadrature: typeof adaptiveQuadrature;
export const integrate: typeof adaptiveQuadrature;

export type ODEState = number | Float64Array;
export type ODEInitialValue = number | ArrayLike<number>;
export type ScalarODEFunction = (t: number, y: number) => number;
export type SystemODEFunction = (t: number, y: Float64Array) => ArrayLike<number>;
export type ODEFunction = ScalarODEFunction | SystemODEFunction;
export type ODEJacobianInput = number | MatrixInput;
export interface ODEResult {
  readonly t: number;
  readonly time: number;
  readonly y: ODEState;
  readonly times: Float64Array;
  readonly states: Float64Array[];
  readonly status: SolveStatus;
  readonly steps: number;
  readonly acceptedSteps: number;
  readonly rejectedSteps: number;
  readonly iterations: number;
  readonly evaluations: number;
  readonly newtonIterations: number;
  readonly converged: boolean;
}
export interface RK4Options {
  step?: number; h?: number; steps?: number; n?: number; maxSteps?: number;
}
export interface DormandPrinceOptions {
  tolerance?: number;
  relativeTolerance?: number; rtol?: number;
  absoluteTolerance?: number; atol?: number;
  initialStep?: number; step?: number; h?: number; h0?: number;
  maxStep?: number; minStep?: number;
  maxSteps?: number; maxIterations?: number;
  safety?: number; minScale?: number; maxScale?: number;
  maxRejectedSteps?: number;
}
export interface ImplicitEulerOptions extends RK4Options {
  newtonTolerance?: number; newtonTol?: number;
  newtonMaxIterations?: number; maxNewtonIterations?: number;
  jacobian?: (t: number, y: ODEState) => ODEJacobianInput;
}
export class RK4Integrator {
  constructor(options?: RK4Options | number);
  static fromOptions(options?: RK4Options | number): RK4Integrator;
  integrate(f: ScalarODEFunction | SystemODEFunction, t0: number, y0: ODEInitialValue, t1: number, options?: RK4Options | number): ODEResult;
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): RK4Integrator;
}
export class DormandPrinceIntegrator {
  constructor(options?: DormandPrinceOptions | number);
  static fromOptions(options?: DormandPrinceOptions | number): DormandPrinceIntegrator;
  integrate(f: ScalarODEFunction | SystemODEFunction, t0: number, y0: ODEInitialValue, t1: number, options?: DormandPrinceOptions | number): ODEResult;
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): DormandPrinceIntegrator;
}
export class ImplicitEulerIntegrator {
  constructor(options?: ImplicitEulerOptions | number);
  static fromOptions(options?: ImplicitEulerOptions | number): ImplicitEulerIntegrator;
  integrate(f: ScalarODEFunction | SystemODEFunction, t0: number, y0: ODEInitialValue, t1: number, options?: ImplicitEulerOptions | number): ODEResult;
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): ImplicitEulerIntegrator;
}
export function rk4(f: ODEFunction, t0: number, y0: ODEInitialValue, t1: number, options?: RK4Options | number): ODEResult;
export function dormandPrince(f: ODEFunction, t0: number, y0: ODEInitialValue, t1: number, options?: DormandPrinceOptions | number): ODEResult;
export function implicitEuler(f: ODEFunction, t0: number, y0: ODEInitialValue, t1: number, options?: ImplicitEulerOptions | number): ODEResult;
```

### Iterative, quadrature, and ODE implementations and complexity

Definitions: `n` system size, `nnz` sparse nonzeros, `m` GMRES restart length,
`R` quadrature refinements (live intervals `initialSubdivisions + R`),
`k` accepted ODE steps, `s` rejected ODE attempts, `J` Newton updates.

| Type / function | Preprocessing / algorithm | Space | Key queries |
|-----------------|---------------------------|-------|-------------|
| `JacobiPreconditioner` | diagonal inverse `O(nnz)` from matrix or `O(n)` from diagonal | `O(n)` | `apply`/`solve` `O(n)`, `validate` `O(n)` |
| `ConjugateGradient` / `conjugateGradient` | preconditioned CG on SPD system; Jacobi default | `O(n + nnz)` working storage | each iteration one matvec `O(nnz)` plus preconditioner; convergence checked against true residual at completion |
| `GMRES` / `gmres` | restarted GMRES with right preconditioning, modified Gram–Schmidt (optional reorthogonalization), Givens least squares | `O((m + 1)n + m²)` per restart cycle | inner Arnoldi step `O(nnz + n·j)`; `iterations` total Arnoldi steps; `restarts` cycles |
| `BiCGSTAB` / `bicgstab` | right-preconditioned BiCGSTAB | `O(n)` working vectors | two matvecs per iteration `O(nnz)` plus preconditioner |
| `GaussLegendreRule` | Newton Legendre nodes/weights, order ≤ 512 | `O(order)` | build `O(order²)`; `apply`/`integrate` `O(order)` |
| `GaussKronrodRule` | fixed G7/K15 constants | `O(1)` | `evaluate`/`integrate` 15 function evaluations |
| `AdaptiveQuadrature` / `adaptiveQuadrature` | binary max-heap over intervals keyed by embedded error; split worst interval at midpoint | `O(initialSubdivisions + R)` live intervals plus heap | each refinement two 15-point evaluations plus `O(log intervals)` heap work; total evaluations `15(initialSubdivisions + 2R)` |
| `RK4Integrator` / `rk4` | fixed-step classical RK4 | `O(n + k)` state/history | 4 evaluations per step, `O(n)` per evaluation; `maxIterations` if capped |
| `DormandPrinceIntegrator` / `dormandPrince` | adaptive Dormand–Prince 5(4), weighted error norm, safety-scaled step control | `O(n + k + s)` state/history | 7 stage evaluations per attempted step plus `O(n)` norm; `maxIterations` on step cap, `stagnated` if step cannot shrink |
| `ImplicitEulerIntegrator` / `implicitEuler` | fixed-step implicit Euler, Newton iteration with `LUFactorization(I - hJ)`, optional analytic Jacobian | `O(n + k)` state/history plus `O(n²)` dense Newton matrix | per step at least one residual evaluation; finite-difference Jacobian costs `n` extra evaluations; each Newton update `O(n³)` LU plus `O(n²)` triangular solve |

### Iterative, quadrature, and ODE semantics and invariants

- **Iterative solver contract.** All three solvers require a square matrix or
  operator and a finite right-hand side of length `n`. `value`, `solution`, and
  `x` alias the returned solution; `out` is returned unchanged when supplied
  and `out === b` is handled without corruption. `residual` is the true
  unpreconditioned normalized residual `||b - Ax||₂ / max(||b||₂, 1)`;
  `absoluteResidual` is the unnormalized 2-norm. `tolerance`/`relativeTolerance`
  defaults to `1e-10`, `absoluteTolerance` defaults to `0`, and
  `maxIterations` defaults to `1000`; a non-converged run returns
  `status: 'maxIterations'` with `converged: false`, never claiming success.
  CG reports `breakdown` on non-positive curvature or `rᵀMr`, GMRES on a zero
  least-squares diagonal or invariant-subspace failure that still misses
  tolerance, and BiCGSTAB on zero `rho`, denominator, or `omega`. GMRES counts
  total inner Arnoldi steps in `iterations` and restart cycles in `restarts`.
  `history` has one normalized residual estimate per completed iteration.
- **Preconditioning.** `preconditioner` accepts `'none'`, `'jacobi'`/
  `'diagonal'`, or a solve callback/object; CG defaults to Jacobi, GMRES and
  BiCGSTAB default to none. Jacobi uses `1/diag(A)` with `1` for zero diagonal
  entries. Right preconditioning keeps the GMRES/BiCGSTAB residual consistent
  with the original system; all convergence decisions use the true residual.
  Custom preconditioners cannot be serialized by solver classes.
- **Quadrature rules.** `GaussLegendreRule` nodes are strictly increasing and
  symmetric in `[-1, 1]`, weights positive and summing to `2`; `order` must be
  a positive integer up to `512`. `GaussKronrodRule` exposes the 15 Kronrod
  nodes/weights and embedded 7 Gauss nodes/weights; its evaluation is
  `|K15 - G7|` scaled to `[low, high]`. `low > high` throws `RangeError`;
  `low === high` returns zero with no evaluations; non-finite `f` values throw
  `TypeError`. Fixed-rule `integrate` reports `error: 0` because no embedded
  estimate exists (except `GaussKronrodRule`, which reports its G7/K15 gap).
- **Adaptive quadrature.** The default absolute and relative tolerances are
  `1e-10`; supplying only `tolerance` sets absolute tolerance and zero relative
  tolerance. Refinement stops when `error <= max(absoluteTolerance,
  relativeTolerance · |value|)`. Budgets (`maxIterations`/`maxRefinements`,
  `maxIntervals`, `maxEvaluations`) return `status: 'maxIterations'` with the
  current best estimate; an interval that cannot be bisected in floating point
  reports `stagnated`. `iterations` equals `refinements`; `evaluations` counts
  all 15-point interval evaluations; `intervals` lists the live intervals sorted
  by position.
- **ODE contract.** `f(t, y)` returns a finite number for scalar problems or a
  finite vector of the initial length for systems; mismatched lengths throw
  `RangeError` and non-finite outputs/states throw `TypeError`. `t0 === t1`
  returns the initial state with zero steps. Backward spans (`t1 < t0`) reverse
  the step direction. `times` and `states` include the initial state and each
  accepted step; `y` is a number for scalar problems and a copy
  `Float64Array` for systems; `states` always stores length-one vectors for
  scalar problems. `steps === acceptedSteps === iterations`; rejected attempts
  are reported separately in `rejectedSteps`. RK4 defaults to `100` equal steps
  and four evaluations per step; a numeric final option is interpreted as a
  step size. Dormand–Prince defaults to relative tolerance `1e-8`, absolute
  tolerance `1e-10`, initial step `span / 10`, `maxSteps = 100_000`, safety
  `0.9`, scale bounds `[0.2, 5]`, and `maxRejectedSteps = 10_000`; `tolerance`
  sets both relative and absolute defaults. Implicit Euler uses Newton
  tolerance `1e-10` and `50` Newton iterations per step by default; analytic
  `jacobian(t, y)` may return a scalar/1×1 matrix for scalar problems or any
  `MatrixInput` for systems, otherwise forward-difference Jacobians are built.
  Failure to converge a Newton step reports `maxIterations` and stops before
  accepting that step.
- **Serialization boundaries.** Solver classes serialize their matrix densely
  plus options; quadrature rules/plans serialize their order or resolved
  configuration; ODE integrator classes serialize configuration. Callbacks
  (custom preconditioners and Jacobians) are not stateful data and throw
  `TypeError` if serialization is attempted.

## Serialization

Each class has `serialize()` and a static `deserialize(json)` using the core
`{ type, version, ... }` envelope. Type tags are `LUFactorization`,
`CholeskyFactorization`, `QRFactorization`, `SVDFactorization`,
`SymmetricEigen`, `SchurDecomposition`, `GeneralizedEigen`, `KrylovSubspace`,
`Complex`, `FFTPlan`, `RealFFTPlan`, `ConvolutionPlan`, `DCTPlan`, `Window`,
`ShortTimeFourierTransform`, `PowerSpectralDensity`, `Polynomial`,
`ChebyshevSeries`, `SubproductTree`, `SturmSequence`, `JacobiPreconditioner`,
`ConjugateGradient`, `GMRES`, `BiCGSTAB`, `GaussLegendreRule`,
`GaussKronrodRule`, `AdaptiveQuadrature`, `RK4Integrator`,
`DormandPrinceIntegrator`, and `ImplicitEulerIntegrator`. `Polynomial` and
`ChebyshevSeries` serialize canonical coefficient arrays (no trailing zeros);
`SubproductTree` serializes points and rebuilds its product tree;
`SturmSequence` serializes its effective square-free polynomial and options and
rebuilds its chain. Deserialization
validates field shapes, finite values, permutation structure,
triangularity/orthogonality, eigen ordering, plan sizes, window lengths, and
option domains, and throws `TypeError` on malformed payloads. Serialized factors
store the compact stored arrays (including packed Cholesky factors, QR
reflectors and pivots, SVD singular values and factors, Schur `T`/`Q`,
generalized Cholesky factor and eigen data, and Krylov basis/projected matrix)
rather than the source matrix. FFT/DCT plans serialize only their size and
options; convolution plans serialize their kernel and options; STFT/PSD plans
serialize frame geometry and their window definition (or explicit window
samples). Iterative solver classes serialize their matrix entries and options
(custom preconditioners throw on serialization); quadrature rules serialize
their order or configuration; ODE integrator classes serialize their options
(custom Jacobian callbacks throw on serialization).
