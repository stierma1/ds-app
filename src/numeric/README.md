# numeric — matrix, factorization, and Krylov data structures

Numeric data structures for Part 39. The folder contains two layers that share
one accuracy and serialization contract:

- **Matrix containers:** dense (including zero-copy views), banded, canonical
  sparse (CSR/CSC), symmetric, structured, and low-rank matrices, all
  implementing `NumericMatrix`.
- **Reusable decompositions and Krylov state:** LU, QR, Cholesky, SVD,
  symmetric eigendecomposition, real Schur form, generalized eigendecomposition
  for symmetric positive definite `B`, and Arnoldi/Lanczos Krylov subspaces
  with Ritz pairs and GMRES state.

FFT plans, polynomials, root finders, and iterative linear solvers are later
layers and are not in this folder yet.

```js
import {
  BandedMatrix,
  CholeskyFactorization,
  DenseMatrix,
  GeneralizedEigen,
  KrylovSubspace,
  LUFactorization,
  QRFactorization,
  SchurDecomposition,
  SparseMatrixBuilder,
  SVDFactorization,
  SymmetricEigen,
  SymmetricMatrix,
  ToeplitzMatrix,
  VandermondeMatrix,
} from 'ds-app/numeric';

const dense = DenseMatrix.fromRows([[2, 0], [0, 3]]);
const view = dense.transpose();       // zero-copy DenseMatrixView
dense.matvec([1, 2]);                 // Float64Array [2, 6]

const banded = BandedMatrix.tridiagonal([-1, -1], [2, 2, 2], [-1, -1]);
banded.get(1, 0);                     // -1

const builder = new SparseMatrixBuilder(3, 3);
builder.add(0, 0, 2).add(2, 1, 4).add(2, 1, 1); // duplicates sum
const csr = builder.build('csr');
csr.nnz;                              // 2
csr.toCSC().transpose().get(1, 2);    // 5

const sym = SymmetricMatrix.fromDense(dense, { storage: 'banded' });
sym.get(1, 0);                        // 0

const toeplitz = new ToeplitzMatrix(3, 3, [1, 2, 3], [1, 4, 5]);
const vandermonde = new VandermondeMatrix([0, 1, 2]); // evaluates polynomials
vandermonde.matvec([1, 2, 3]);        // 1, 6, 17

const lu = new LUFactorization(DenseMatrix.fromRows([[4, 3], [6, 3]]));
lu.solve([10, 12]);                   // [1, 2]
lu.determinant();                     // -6

const qr = new QRFactorization(DenseMatrix.fromRows([[1, 1], [1, 2], [1, 3]]));
qr.solve([2, 3, 5]);                  // least-squares solution
qr.rank;                              // 2

const cholesky = new CholeskyFactorization(
  DenseMatrix.fromRows([[4, 12], [12, 37]]),
);
cholesky.solve([16, 49]);             // [1, 1]
cholesky.logDeterminant();            // log(4)

const svd = new SVDFactorization(DenseMatrix.fromRows([[1, 2], [3, 4]]));
svd.singularValues();                 // descending nonnegative values
svd.pseudoinverse();                  // DenseMatrix

const eigen = new SymmetricEigen(DenseMatrix.fromRows([[2, 1], [1, 2]]));
eigen.eigenvalues();                  // Float64Array [1, 3]

const schur = new SchurDecomposition(DenseMatrix.fromRows([[1, 2], [0, 3]]));
schur.eigenvalues();                  // Complex[]

const generalized = new GeneralizedEigen(
  DenseMatrix.fromRows([[2, 0], [0, 3]]),
  DenseMatrix.fromRows([[1, 0], [0, 4]]),
);
generalized.realEigenvalues();        // Float64Array [0.75, 2]

const krylov = new KrylovSubspace(
  DenseMatrix.fromRows([[2, 1], [1, 2]]),
  { start: [1, 0], dimension: 2 },
);
krylov.mode;                          // "lanczos"
krylov.realRitzPairs();               // Ritz values and vectors
```

## Common matrix contract

Every matrix implements `NumericMatrix`:

| Member | Semantics |
|--------|-----------|
| `rows`, `columns` | Logical shape; zero-based indexing. |
| `format` | Storage tag: `dense`, `view`, `banded`, `csr`, `csc`, `symmetric`, `diagonal`, `permutation`, `toeplitz`, `hankel`, `circulant`, `vandermonde`, or `low-rank`. |
| `get(row, column)` | Entry read; out-of-range coordinates throw `RangeError` and non-integer coordinates throw `TypeError`. |
| `matvec(x, out?)` | `A x` in `Float64Array`; verifies `x.length === columns` and an optional `out.length === rows`. Inputs and stored values must be finite. |
| `transpose()` | Transposed matrix; dense, banded, sparse, symmetric, diagonal, permutation, Toeplitz, Hankel, Circulant, and low-rank results stay in their family. Vandermonde transpose materializes a dense matrix. |
| `toDense()` | Independent row-major `DenseMatrix` copy. |
| `validate()` | `true` or a string describing the first invariant violation. |
| `serialize()` / `deserialize(json)` | JSON round-trip with a `{ type, version, ... }` record. Matrices with stable parameters serialize their parameters; views serialize materialized values. |

All constructors reject non-finite numbers and copy their array-like inputs.
Mutable classes (`DenseMatrix`, `DenseMatrixView`, `BandedMatrix`,
`SymmetricMatrix`, `DiagonalMatrix`) validate `set` writes; sparse and
permutation data are immutable and rebuilt through builders or constructors.

## Matrix storage layouts

### Dense (`dense.ts`)

- `DenseMatrix` owns one contiguous `Float64Array` of `rows * columns` entries
  in row-major order. `DenseMatrix.fromRows`, `zeros`, `identity`, `diagonal`,
  `view`, `transpose` (zero-copy view), `toArray`, `clone`, and `fill` are
  provided.
- `DenseMatrixView` borrows a `Float64Array` with explicit `offset`,
  `rowStride`, and `columnStride`. `DenseMatrix.view(startRow, startColumn,
  rows, columns)` and `transpose()` return views that write through to the
  original matrix. Arbitrary submatrix and transposed submatrix combinations
  remain `O(1)` to construct; `get`/`set` are `O(1)` and `matvec` walks the
  strides in `O(rows * columns)`.
- `DenseVector` is a contiguous `Float64Array` with `get`, `set`, `dot`,
  `norm`, `toArray`, validation, and serialization.

### Banded (`banded.ts`)

`BandedMatrix(rows, columns, lowerBandwidth, upperBandwidth, values?)` stores
only diagonals `-lowerBandwidth..upperBandwidth`. Diagonals are packed head to
tail in one `Float64Array`; within a diagonal entries are ordered by increasing
row. Zero-length corners are allowed so rectangular bands and bandwidths up to
the dimension bounds work uniformly. The stored length is `Σ length(d)`, and an
offset table maps diagonal `d` to its slice.

- `get` is `O(1)` and returns `0` outside the band.
- `set` writes within the band; setting a non-zero outside the band throws
  `RangeError`, while setting `0` is a no-op.
- `matvec` costs `O(rows * (lowerBandwidth + upperBandwidth + 1))`.
- `transpose` swaps dimensions and bandwidths, keeping diagonals packed.
- `BandedMatrix.fromDense(matrix, lower, upper, { tolerance? })` rejects
  entries outside the band. `BandedMatrix.tridiagonal(lower, main, upper)`
  builds a tridiagonal matrix.

### Sparse (`sparse.ts`)

`SparseMatrix` is immutable and canonical in either CSR or CSC form:
`indptr` has one more entry than the major dimension, `indices` are strictly
increasing within every row/column slice, duplicate coordinates are absent, and
explicit zeros are never stored. `format` is `"csr"` or `"csc"`.

- Raw construction: `new SparseMatrix(rows, columns, format, indptr, indices,
  values)`, plus `fromCSR` / `fromCSC`. Non-canonical input (unsorted or
  duplicate indices, out-of-range indices, explicit zeros, wrong `indptr`
  length or endpoints) is rejected.
- `fromCOO(rows, columns, entries, { format? })` (alias `fromTriplets`) accepts
  entry objects `{ row, column, value }` or `[row, column, value]` triples, sums
  duplicate coordinates, drops entries that cancel to zero, sorts, and
  compresses.
- `fromDense(matrix, { format?, tolerance? })` extracts entries with
  `|value| > tolerance` (default `0`).
- `SparseMatrixBuilder(rows, columns)` accumulates `add(row, column, value)`
  (default value `1`) / `addEntry` calls and builds CSR or CSC; `set`
  overwrites pending contributions at one coordinate. Its `size` is the number
  of pending contributions, not the final `nnz`.
- `get` is `O(log nnz_per_slice)` by binary search; `matvec` is `O(nnz)` (CSR
  uses row dot products, CSC scatters column updates). `toCSR`/`toCSC` preserve
  the pattern and reorder without changing values; `transpose` swaps dimensions
  and flips CSR/CSC while keeping arrays in canonical order. `nnz`, `indptr`,
  `indices`, `values` (copies), and `entries()` expose the stored pattern.
- The serialization tag is `NumericSparseMatrix` to distinguish it from the
  teaching-oriented sparse list in `lists`.

### Symmetric (`symmetric.ts`)

`SymmetricMatrix(size, { storage?, bandwidth?, data? })` stores one triangle
and reflects it on read. `storage: "dense"` (default) packs the lower triangle
row by row: row `i` holds columns `0..i`. `storage: "banded"` packs lower
diagonals `0..bandwidth`; entries with `|i - j| > bandwidth` read as `0` and
reject non-zero writes. `transpose()` returns the same matrix because it is
symmetric. `SymmetricMatrix.fromDense(matrix, { storage?, bandwidth?,
tolerance? })` verifies squareness and `|A[i][j] - A[j][i]| <= tolerance`,
copies the lower triangle, and can infer a banded storage bandwidth from the
non-zeros.

### Structured (`structured.ts`)

| Type | Parameters | Entry `(i, j)` | Notes |
|------|------------|----------------|-------|
| `DiagonalMatrix` | `size`, optional diagonal vector | `i === j ? d[i] : 0` | `O(n)` storage; `matvec` and `transpose` in `O(n)`; `transpose()` returns itself. Off-diagonal `set` only accepts zero. |
| `PermutationMatrix` | permutation of `0..n-1` | `1` when `permutation[i] === j` | `matvec(x)[i] = x[permutation[i]]`; `transpose()`/`inverse()` return the inverse permutation; `sign()` gives the determinant sign; `identity(n)` helper. |
| `ToeplitzMatrix` | `rows`, `columns`, first column, first row | `i >= j ? column[i-j] : row[j-i]` | Parameter lengths must match dimensions and `(0,0)` entries must agree; `transpose()` swaps column/row parameters and shape. |
| `HankelMatrix` | `rows`, `columns`, sequence | `sequence[i + j]` | Sequence length `rows + columns - 1` for non-empty shapes; `transpose()` swaps shape with the same sequence. |
| `CirculantMatrix` | first column vector | `firstColumn[(i - j) mod n]` | `fromFirstRow(row)` converts the opposite convention; `transpose()` reverses the generator. `matvec` is the direct `O(n²)` circulant product until the FFT layer lands. |
| `VandermondeMatrix` | row nodes, optional `columns` (default node count) | `nodes[i]^j` | Polynomial evaluation map; `matvec` evaluates by Horner in `O(rows * columns)`; `transpose()` materializes a dense matrix. |

### Low-rank (`low-rank.ts`)

`LowRankMatrix(rows, columns, rank, u, v)` stores row-major factors `U`
(`rows × rank`) and `V` (`columns × rank`) with `A[i,j] = Σ_k U[i,k] V[j,k]`.
It also accepts `new LowRankMatrix(U, V)` with two matrices or row arrays.
`rank` is the factor dimension supplied by the caller (for example the retained
rank of a truncated SVD). `format` is `"low-rank"`.

- `get` is `O(rank)`; `matvec` projects through `Vᵀ` and expands through `U`
  in `O((rows + columns) * rank)` without forming the dense matrix.
- `toDense` reconstructs the product in `O(rows * columns * rank)`.
- `transpose()` swaps `U` and `V` and returns a `LowRankMatrix`.
- `fromFactorMatrices(U, V)` accepts two `NumericMatrix` factors whose column
  counts match; `toFactors()` returns copies of the packed arrays.

## Factorizations, spectral decompositions, and Krylov state

All decompositions accept either a `NumericMatrix` or an array of equal-length
row arrays (`MatrixInput`). The input is copied during preprocessing; the source
matrix is not retained. Every decomposition has `validate()` and
`serialize()`/`deserialize()` through the core `{ type, version, ... }`
envelope. `Complex` is a small immutable value type used for complex
eigenvalues and eigenvectors.

### Errors (`errors.ts`)

- `SingularMatrixError` (extends `RangeError`): LU zero pivot or rank-deficient
  direct solve.
- `NotPositiveDefiniteError` (extends `RangeError`): non-positive Cholesky
  pivot, or non-SPD `B` in a generalized problem.
- `NotSymmetricMatrixError` (extends `RangeError`): symmetric-only decomposition
  received a non-symmetric matrix.
- `ConvergenceError` (extends `Error`): Schur QR iteration exceeded its
  per-deflation iteration budget.

### Complex (`complex.ts`)

`Complex(real, imaginary = 0)` exposes `real`, `imaginary` and the aliases `re`,
`im`, plus `add`, `sub`, `mul`, `div`, `scale`, `neg`, `conjugate`, `abs`,
`arg`, `isReal`, `equals`, `toString`, and serialization. Division by zero
throws `RangeError`; non-finite components throw `TypeError`.

### Shared factorization queries

The dense factorizations expose the same query vocabulary where it applies:

- `solve(b, out?)` returns a `Float64Array`; an optional `out` must be a
  `Float64Array` of the solution length. If `out` aliases `b`, the solve is
  computed into a temporary and copied back.
- `solveMatrix(B)` solves for every column of a right-hand-side matrix and
  returns a `DenseMatrix`; `inverse()` is `solveMatrix(I)`.
- `residual(A, b, x)` returns `‖b − A x‖₂ / max(‖b‖₂, 1)` and checks shape
  conformance with the factorization.
- `validate()` checks shape metadata, factor lengths, finiteness, triangularity
  or permutation invariants, and orthogonality where applicable.

### `LUFactorization` (`lu.ts`)

Partial-pivoting LU of a square matrix: `P A = L U`, with unit lower triangular
`L` and upper triangular `U` stored together. Construction throws
`SingularMatrixError` when the selected pivot has magnitude `<= tolerance`
(default `0`, so only an exact zero pivot is singular by default).

| Query | Complexity |
|-------|------------|
| Construction | `O(n³)` time, `O(n²)` space |
| `solve` / `inverse` | `O(n²)` / `O(n³)` |
| `determinant`, `logDeterminant` | `O(n)` |
| `lower()`, `upper()`, `permuted(M)`, `permutation()` | `O(n²)` copies |

`sign` is the determinant sign of the row permutation; `determinant()` is
`sign · Π U[i,i]` and `logDeterminant()` is `Σ log |U[i,i]|`.

### `CholeskyFactorization` (`cholesky.ts`)

Cholesky factorization `A = L Lᵀ` for symmetric positive-definite matrices,
with the lower triangle stored packed by rows (`n(n+1)/2` entries). Symmetry is
checked with `symmetryTolerance` (default scaled epsilon); a pivot `<= tolerance`
(default `0`) throws `NotPositiveDefiniteError`.

| Query | Complexity |
|-------|------------|
| Construction | `O(n³)` time, `O(n²/2)` space |
| `solve` / `inverse` | `O(n²)` / `O(n³)` |
| `determinant`, `logDeterminant` | `O(n)` |
| `lower()`, `diagonal()`, `packedLower()` | `O(n²)` / `O(n)` copies |

### `QRFactorization` (`qr.ts`)

Householder QR for an `m × n` matrix, with optional `columnPivoting` for
rank-revealing factorizations. For `k = min(m, n)`, `A[:, perm] = Q R`, where
`Q` is `m × m` (`thinQ()` is `m × k`) and `R` is `m × n` upper trapezoidal
(`thinR()` is `k × n`). Reflectors are stored in place and `Q` is applied
without forming it when only a matrix-vector product is needed.

- `applyQ(x)`, `applyQt(x)`, and `applyQMatrix(M)` apply the orthogonal factor
  or its transpose.
- `rank` and `rankEstimate(tolerance?)` count diagonal entries of `R` whose
  magnitude exceeds the scaled-epsilon threshold (or an explicit
  `rankTolerance`).
- `solve(b, out?)` is least squares for `m >= n`; it throws
  `SingularMatrixError` when `R` is numerically rank deficient. `leastSquares`
  is an alias; `solveMatrix(B)` solves several right-hand sides.
- `determinant()` is available for square inputs and includes the permutation
  and Householder-reflection signs; `permutation()` returns the column
  permutation.

Construction is `O(m n²)`, solve is `O(mn + n²)`, `q()` is `O(m² k)`, and
`r()`/`thinR()` are `O(mn)`. Storage is `O(mn)`.

### `SVDFactorization` (`svd.ts`)

One-sided Jacobi SVD `A = U Σ Vᵀ`. Singular values are nonnegative and sorted
in descending order. Thin factors are stored by default (`U` is `m × k`, `V`
is `n × k`); `{ full: true }` extends them to `m × m` and `n × n`.
`fromFactors(rows, columns, singularValues, u, v)` rebuilds a factorization
from already stored factors supplied as flat row-major arrays (matching
`u().toArray()` and `v().toArray()`).

| Query | Behavior |
|-------|----------|
| `singularValues()`, `singularValue(i)` | Copies / indexed value |
| `u()`, `v()` | `DenseMatrix` copies with singular vectors as columns |
| `reconstruct(rank?)` | Full or truncated reconstruction `U_r Σ_r V_rᵀ` |
| `rank(tolerance?)` | Counts `σ_i > max(m,n) · ε · σ_0` (or explicit threshold) |
| `conditionNumber()` | `σ_0 / σ_{min(m,n)}`; `Infinity` when the smallest value is zero |
| `pseudoinverse(tolerance?)` | `V Σ⁺ Uᵀ` with thresholded reciprocal singular values |
| `solve(b, out?)` / `leastSquares` | Minimum-norm least-squares solution for any shape |

Preprocessing is `O(m n min(m,n))` per sweep with small Jacobi sweeps; storage
is `O(mk + nk)` thin or `O(m² + n²)` full. Inputs are scaled by their maximum
magnitude internally to avoid overflow/underflow.

### `SymmetricEigen` (`symmetric-eigen.ts`)

Cyclic Jacobi eigendecomposition `A = Q Λ Qᵀ` for symmetric matrices.
Non-symmetric input throws `NotSymmetricMatrixError` after checking
`|A[i,j] - A[j,i]| <= symmetryTolerance` (default scaled epsilon). Eigenvalues
are real and sorted `ascending` (default) or `descending`; eigenvectors are
orthonormal columns of `Q`.

| Query | Behavior |
|-------|----------|
| `eigenvalues()`, `eigenvalue(i)` | `Float64Array` copy / indexed value |
| `eigenvectors()`, `eigenvector(i)` | `DenseMatrix` (columns) / vector copy |
| `reconstruct()` | `Q Λ Qᵀ` |
| `spectralProjector(i)`, `spectralProjectorForValue(v, tol?)` | Sum of `v_j v_jᵀ` for matching eigenpairs |
| `isPositiveDefinite(tol?)`, `isPositiveSemidefinite(tol?)` | Eigenvalue sign tests |
| `determinant()`, `solve(b, out?)` | Product of eigenvalues; solve via `Q Λ⁻¹ Qᵀ`, throwing `SingularMatrixError` on a zero eigenvalue |

Preprocessing is `O(n³)` per Jacobi sweep set with `O(n²)` storage; queries are
`O(n²)` except projectors/reconstruction and solve.

### `SchurDecomposition` (`schur.ts`)

Real Schur decomposition `A = Q T Qᵀ`: `Q` is orthogonal and `T` is
quasi-upper-triangular with 1×1 real diagonal blocks and 2×2 blocks for complex
conjugate pairs. The constructor reduces to Hessenberg form by Householder
similarity and runs Francis double-shift QR iteration. Exceeding
`maxIterations` (default `100` per deflation) throws `ConvergenceError`.

| Query | Behavior |
|-------|----------|
| `t()`, `schurForm()` | `DenseMatrix` copy of `T` |
| `q()` | `DenseMatrix` copy of orthogonal `Q` |
| `eigenvalues()`, `eigenvalue(i)` | `Complex[]` / indexed eigenvalue |
| `invariantSubspace(k)`, `leadingInvariantSubspace(k)` | First `k` columns of `Q`; rejects `k` that splits a 2×2 block |
| `reconstruct()` | `Q T Qᵀ` |
| `spectralAbscissa()`, `isStable(tolerance?)` | Maximum real part; stable when the abscissa is below the tolerance (strictly negative by default) |

Preprocessing is `O(n³)` with `O(n²)` storage; `t()`/`q()` copies are `O(n²)`
and `reconstruct()` is `O(n³)` by the straightforward triple product.

### `GeneralizedEigen` (`generalized-eigen.ts`)

Generalized eigenproblem `A x = λ B x`, requiring `B` symmetric positive
definite. `B` is checked for symmetry and factored by Cholesky (`B = L Lᵀ`, or
throws `NotSymmetricMatrixError` / `NotPositiveDefiniteError`), and the pair is
reduced to `C = L⁻¹ A L⁻ᵀ`.

- When `A` is symmetric, `C` is symmetric and is solved with `SymmetricEigen`;
  `eigenvalues()` returns real `Complex` values in the configured
  `ascending`/`descending` order, `realEigenvalues()` returns the underlying
  `Float64Array`, and `eigenvectors()` returns real columns that are
  B-orthonormal (`Xᵀ B X = I`).
- When `A` is not symmetric (`kind === "general"`), `C` is solved with
  `SchurDecomposition` and the resulting real Schur form is converted to
  complex upper-triangular form for eigenvalues and eigenvectors. Eigenvalues
  are `Complex` sorted by real then imaginary part; `complexEigenvectors()`
  returns unit-norm complex columns in the same order. `eigenvectors()` and
  `realEigenvalues()` throw `UnsupportedError` if the spectrum is not real.

Supported queries: `eigenvalues()`, `eigenvalue(i)`, `realEigenvalues()`,
`eigenvectors()`, `realEigenvector(i)`, `complexEigenvectors()`,
`complexEigenvector(i)`, plus `validate()` and serialization. Reduction and
solve are `O(n³)` with `O(n²)` storage; `validate()` also checks
B-orthonormality for the symmetric path using the stored Cholesky factor.

### `KrylovSubspace` (`krylov.ts`)

Stored orthonormal Arnoldi or Lanczos basis built from a square matrix and a
starting vector. Construction accepts `new KrylovSubspace(matrix, options)` or
the positional form `new KrylovSubspace(matrix, start, dimension?, options?)`.
`options` supports `start`, `dimension` (default `min(n, 32)`), `mode`
(`"auto"`, `"arnoldi"`, or `"lanczos"`), `reorthogonalize` (default `true`),
`breakdownTolerance` (default `1e-12`), `symmetryTolerance`, an explicit
`symmetric` override, and `seed` for the default start vector (default `0x39`).
`"auto"` chooses Lanczos for symmetric inputs and Arnoldi otherwise; forcing
`"lanczos"` on a non-symmetric matrix throws `NotSymmetricMatrixError`. When no
start is supplied, a deterministic seeded pseudo-random vector is normalized;
an explicitly zero start vector is rejected. `NumericMatrix` inputs are
multiplied through `matvec` without
materializing a dense matrix; row-array inputs are stored densely.

The basis stops early on breakdown (`breakdown === true`). State queries:

| Query | Behavior |
|-------|----------|
| `basis()`, `basisVector(i)` | `rows × dimension` `DenseMatrix` / column copy |
| `projectedMatrix()`, `arnoldiMatrix()` | Leading `dimension × dimension` `H_m` |
| `hessenberg()`, `extendedProjectedMatrix()` | `(dimension + 1) × dimension` projected matrix |
| `lastSubdiagonal()` | Extra subdiagonal entry used for Ritz residual estimates |
| `realRitzPairs(count?, order?)` | Lanczos/symmetric only; returns `{ value, vector, residual }` with ordering `"descending"` (default), `"ascending"`, or `"magnitude"` |
| `complexRitzPairs(count?)`, `ritzPairs(count?)` | Ritz pairs of the projected matrix for either mode, sorted by descending magnitude; vectors are `Complex[]` |
| `ritzValues()` | Ritz values from `complexRitzPairs()` |
| `gmresState(tolerance?)` | Least-squares GMRES state for the initial vector: `{ solution, coefficients, residual, absoluteResidual, iterations, status }`; `residual` is normalized by `max(startNorm, 1)` and `status` is `"converged"`, `"maxIterations"`, `"breakdown"`, or `"stagnated"` |

Building takes `O(k · matvec + n k²)` orthogonalization with full
reorthogonalization (or `O(n k²)` without it for Arnoldi/Lanczos recurrence),
space is `O(n k + k²)`, and `gmresState()` solves a small dense least-squares
problem over the projected matrix.

## Accuracy and tolerance conventions

- All arithmetic is IEEE-754 double precision. Constructors reject non-finite
  entries.
- Symmetry checks use `symmetryTolerance`, defaulting to a size- and
  scale-scaled epsilon, and can be overridden per call. A non-symmetric matrix
  to `SymmetricEigen`, `CholeskyFactorization`, or `GeneralizedEigen` fails
  immediately with `NotSymmetricMatrixError`.
- Direct singular failures (LU zero pivot, rank-deficient QR solve,
  zero-eigenvalue symmetric solve) throw `SingularMatrixError`. Cholesky throws
  `NotPositiveDefiniteError`. Nothing silently regularizes, and direct
  factorizations do not use tiny-pivot heuristics unless the caller sets
  `tolerance`.
- Rank and pseudoinverse queries use thresholds relative to the largest pivot
  or singular value (`max(rows, columns) · ε · scale`) unless an explicit
  threshold is provided. The rank is reported rather than hidden.
- `residual(A, b, x)` always reports the 2-norm residual normalized by
  `max(‖b‖₂, 1)`.
- Iterative/direct decomposition convergence that cannot finish throws
  `ConvergenceError` or returns an explicit status rather than claiming success.
- Randomized algorithms in later layers accept seeded PRNGs; the Krylov
  implementation here is deterministic for a given start vector.

## Serialization

Each class has `serialize()` and a static `deserialize(json)` that validates the
type tag, version, fields, and invariants through `parseSerialized` from `core`.
Serialized parameter matrices (`BandedMatrix`, `SparseMatrix`,
`SymmetricMatrix`, structured matrices, `LowRankMatrix`) store only their
parameters; dense matrices and views store row-major values. Factorizations
store their compact factors, permutations, thresholds, and factors needed to
rebuild queries (`LUFactorization`, `CholeskyFactorization`, `QRFactorization`,
`SVDFactorization`, `SymmetricEigen`, `SchurDecomposition`, `GeneralizedEigen`,
`KrylovSubspace`); `Complex` stores its two components. Malformed or
non-canonical payloads throw `TypeError`/`RangeError`.

## Complexity summary

Let `m = rows`, `n = columns`, `k = min(m, n)` for factorizations (or Krylov
dimension where noted), `r = rank`, `nnz = stored non-zeros`,
`b = lowerBandwidth + upperBandwidth + 1`, and `s` be the stored band count.

| Structure | Space | Construction / key query | `validate` |
|-----------|-------|--------------------------|------------|
| `DenseMatrix` | `mn` | `get`/`set` `O(1)`, `matvec` `O(mn)`, transpose view `O(1)` | `O(mn)` |
| `DenseMatrixView` | borrows | `get`/`set` `O(1)`, `matvec` `O(mn)`, transpose view `O(1)` | `O(mn)` |
| `BandedMatrix` | `O(s)` | `get` `O(1)`, `matvec` `O(mb)` | `O(s)` |
| `SparseMatrix` (CSR/CSC) | `O(m + n + nnz)` | `get` `O(log deg)`, `matvec` `O(nnz)` | `O(m + n + nnz)` |
| `SymmetricMatrix` | `O(n²)` or `O(nb)` | `get` `O(1)`, `matvec` `O(n²)`/`O(nb)` | `O(n²)`/`O(nb)` |
| Structured matrices | `O(n)` to `O(m+n)` | `matvec` `O(n²)` (diagonal/permutation `O(n)`) | linear in parameters |
| `LowRankMatrix` | `O((m+n)r)` | `get` `O(r)`, `matvec` `O((m+n)r)` | `O((m+n)r)` |
| `LUFactorization` | `O(n²)` | `O(n³)` factor, `O(n²)` solve, `O(n)` det | `O(n²)` |
| `CholeskyFactorization` | `O(n²/2)` | `O(n³)` factor, `O(n²)` solve, `O(n)` logdet | `O(n²)` |
| `QRFactorization` | `O(mn)` | `O(m n²)` factor, `O(mn)` apply/solve, `O(m²k)` full `Q` | `O(mn)` |
| `SVDFactorization` | `O((m+n)k)` thin / `O(m²+n²)` full | Jacobi sweeps `O(m n k)` per sweep, `O(m n r)` reconstruct | `O(m k² + n k²)` |
| `SymmetricEigen` | `O(n²)` | Jacobi sweeps `O(n³)`, `O(n²)` solve/projector | `O(n³)` orthogonality scan |
| `SchurDecomposition` | `O(n²)` | `O(n³)` factor, `O(n²)` copies, `O(n³)` reconstruct | `O(n³)` orthogonality scan |
| `GeneralizedEigen` | `O(n²)` | `O(n³)` reduction and solve | `O(n³)` for symmetric path |
| `KrylovSubspace` | `O(n k_dim + k_dim²)` | build `O(k_dim · matvec + n k_dim²)`, Ritz `O(n k_dim²)` | `O(n k_dim²)` |

`validate()` is linear in the stored representation unless orthogonality or
residual invariants require a dense scan as noted; `serialize()` and
`deserialize()` are linear in the payload. FFT plans, polynomial roots, and
iterative solvers are documented in the [Part 39 proposal](../../docs/proposals/39-numeric.md).
