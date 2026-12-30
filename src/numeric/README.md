# numeric — matrix, polynomial, root-finding, Krylov, spectral, solver, quadrature, and ODE data structures

Numeric data structures for Part 39. The folder contains eight layers that
share one accuracy and serialization contract:

- **Matrix containers:** dense (including zero-copy views), banded, canonical
  sparse (CSR/CSC), symmetric, structured, and low-rank matrices, all
  implementing `NumericMatrix`.
- **Reusable decompositions and Krylov state:** LU, QR, Cholesky, SVD,
  symmetric eigendecomposition, real Schur form, generalized eigendecomposition
  for symmetric positive definite `B`, and Arnoldi/Lanczos Krylov subspaces
  with Ritz pairs and GMRES state.
- **FFT plans and spectral helpers:** arbitrary-length complex FFT plans
  (mixed radix and Bluestein), real FFTs, fast convolution and correlation
  (including overlap-add and overlap-save), DCT I–IV, window definitions, STFT
  frames, and periodogram/Welch power-spectral-density estimation.
- **Polynomials and multipoint evaluation:** immutable `Polynomial` arithmetic
  and calculus, `ChebyshevSeries` in the Chebyshev basis, and the balanced
  `SubproductTree` for multipoint evaluation and interpolation.
- **Root finders:** certified `SturmSequence` counting/isolation, all-roots
  methods (closed form, Aberth–Ehrlich, Durand–Kerner, balanced companion
  matrix + Schur, Bairstow, Sturm), and scalar finders (bisection, Brent,
  Ridders, secant, Newton, and Halley).
- **Sparse iterative solvers:** preconditioned conjugate gradient for SPD
  systems, restarted GMRES, and BiCGSTAB for general square systems, with
  Jacobi/diagonal or callback preconditioners and explicit solve reports.
- **Adaptive quadrature:** reusable Gauss–Legendre rules, the embedded 15-point
  Gauss–Kronrod rule, and adaptive Gauss–Kronrod integration that refines the
  interval with the largest error first.
- **ODE integrators:** fixed-step RK4, adaptive Dormand–Prince 5(4), and
  fixed-step implicit Euler with a dense Newton solver for scalar and vector
  initial-value problems.

```js
import {
  AdaptiveQuadrature,
  BandedMatrix,
  BiCGSTAB,
  ChebyshevSeries,
  CholeskyFactorization,
  ConjugateGradient,
  ConvolutionPlan,
  DCTPlan,
  DenseMatrix,
  DormandPrinceIntegrator,
  FFTPlan,
  GaussKronrodRule,
  GaussLegendreRule,
  GeneralizedEigen,
  GMRES,
  ImplicitEulerIntegrator,
  KrylovSubspace,
  LUFactorization,
  Polynomial,
  PowerSpectralDensity,
  QRFactorization,
  RK4Integrator,
  RealFFTPlan,
  SchurDecomposition,
  ShortTimeFourierTransform,
  SparseMatrixBuilder,
  SturmSequence,
  SubproductTree,
  SVDFactorization,
  SymmetricEigen,
  SymmetricMatrix,
  ToeplitzMatrix,
  VandermondeMatrix,
  Window,
  adaptiveQuadrature,
  bicgstab,
  brent,
  conjugateGradient,
  dormandPrince,
  gaussKronrod,
  gmres,
  hann,
  implicitEuler,
  newton,
  polynomialRoots,
  rk4,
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

const fft = new FFTPlan(1000);        // 2^3 * 5^3 mixed radix
fft.forward([1, 2, 3]);               // Complex[] spectrum
fft.inverse(fft.forward([1, 2, 3]));  // Float64Array-like round-trip

const real = new RealFFTPlan(16);     // one-sided by default
real.forward(signal);                 // floor(16 / 2) + 1 = 9 Complex bins
real.inverse(real.forward(signal));   // 16 real samples

const conv = new ConvolutionPlan([1, 0.5, -0.25]);
conv.convolve(signal, 'same');        // fixed-kernel FFT convolution
conv.correlate(signal);               // full cross-correlation

const dct = new DCTPlan(8);           // orthonormal DCT-II
dct.forward(frame);                   // cosine coefficients

const stft = new ShortTimeFourierTransform({ frameSize: 64, hopSize: 32, window: hann(64) });
stft.magnitude(signal);               // frames × bins DenseMatrix
stft.power(signal);                   // power matrix

const psd = new PowerSpectralDensity({ frameSize: 64, hopSize: 32, sampleRate: 8000 });
psd.periodogram(signal);              // Float64Array bins
psd.welch(signal);                    // averaged frames

const polynomial = Polynomial.fromRoots([1, 2, 3]); // x^3 - 6x^2 + 11x - 6
polynomial.evaluate(2);               // 0
polynomial.derivative();              // 11 - 12x + 3x^2
polynomial.divideAndRemainder(new Polynomial([-3, 1])); // x^2 - 3x + 2 exactly

const roots = polynomialRoots(polynomial); // [{ value: Complex, multiplicity, residual }, ...]
const chebyshev = ChebyshevSeries.fromPowerBasis(polynomial);
chebyshev.evaluate(0.5);              // Clenshaw evaluation
chebyshev.integral(0).derivative();   // recovers the series

const tree = new SubproductTree([-1, 0, 1, 2]);
tree.evaluate(polynomial);            // values at the four points
tree.interpolate([1, 0, 1, 4]);       // interpolating Polynomial

const sturm = new SturmSequence(polynomial);
sturm.countRoots(0, 4);               // distinct real roots in (0, 4]
sturm.realRoots();                    // ascending Float64Array

brent((x) => x * x - 2, 0, 2).root;   // 1.414213562373...
newton((x) => x * x - 2, (x) => 2 * x, 1).root;

const cgResult = conjugateGradient(dense, dense.matvec([1, 2]), {
  tolerance: 1e-10,
});
cgResult.status;                      // "converged"
cgResult.residual;                    // normalized ||b - Ax||
const gmresResult = gmres(dense, dense.matvec([1, 2]), { restart: 10 });

const gl = new GaussLegendreRule(8);  // reusable nodes and weights
gl.apply(Math.exp, 0, 1);             // 1.718281828...
const quadrature = adaptiveQuadrature((x) => 1 / (1 + x * x), 0, 1, {
  tolerance: 1e-12,
});
quadrature.value;                     // pi / 4
quadrature.error;                     // estimated absolute error

const rk = rk4((t, y) => -y, 0, 1, 1, { steps: 100 });
rk.y;                                 // 0.367879441...
const adaptive = dormandPrince((t, y) => -y, 0, 1, 1, { tolerance: 1e-9 });
adaptive.steps;                       // accepted adaptive steps
const implicit = implicitEuler((t, y) => -y, 0, 1, 1, { steps: 100 });
```

## Common matrix contract

Every matrix implements `NumericMatrix`:

| Member | Semantics |
|--------|-----------|
| `rows`, `columns` | Logical shape; zero-based indexing. |
| `format` | Storage tag: `dense`, `view`, `banded`, `csr`, `csc`, `symmetric`, `diagonal`, `permutation`, `toeplitz`, `hankel`, `circulant`, `vandermonde`, `low-rank`, or `block-sparse` (Part 41 `BlockSparseMatrix`). |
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

## FFT plans and spectral helpers

Spectral objects follow the same conventions as matrices and factorizations:
read-only plans after construction, typed validation errors, `validate(): true |
string`, and `serialize()`/`deserialize(json)` through the core `{ type, version,
... }` envelope. A plan recomputes its derived tables from its size and options
during deserialization; it does **not** serialize twiddle or bit-reversal tables.
Transform methods accept finite input values and never expose or alias a plan's
internal tables.

Unless stated otherwise, forward transforms are unnormalized and inverse
transforms divide by the transform size `n`. Real inputs produce the
nonnegative-frequency packing of length `floor(n / 2) + 1` by default, with a
`twoSided` option that returns all `n` bins. Full complex transforms accept
numbers or complex-like values (`Complex`, or objects with `real`/`re` and
`imaginary`/`im`/`imag`) and return `Complex[]`. Optional destination arrays are
supported where noted; an output aliasing an input is safe.

### `FFTPlan` (`fft.ts`)

`FFTPlan(size)` is the reusable complex Fourier transform plan. Its size may be
empty (`0`), size one, any power of two, any 5-smooth mixed-radix size
(factors 2, 3, and 5), or any other integer length, which is handled by
Bluestein's convolution algorithm.

| Member | Semantics |
|--------|-----------|
| `size`, `length` | Transform length. |
| `algorithm` | `"trivial"` for 0/1, `"radix-2"` for powers of two, `"mixed-radix"` for other 5-smooth sizes, `"bluestein"` otherwise. |
| `factors` | Prime factorization of `size` (copy). |
| `radices` | Chosen mixed-radix stage factors for smooth sizes; empty for trivial/Bluestein plans (copy). |
| `bluesteinSize` | Power-of-two convolution length `M >= 2n - 1` for Bluestein plans, otherwise `undefined`. |
| `forward(input, out?)`, `transform(input, out?)` | Forward DFT; `out` is an optional `Complex[]` destination of length `size`. |
| `inverse(input, out?)` | Inverse DFT scaled by `1 / n`, accepting either numbers or complex values. |
| `forwardSplit(real, imaginary?)` | Forward DFT on split `Float64Array` arrays; returns fresh `{ real, imaginary }` arrays. |
| `inverseSplit(real, imaginary?)` | Inverse DFT on split arrays; returns fresh arrays scaled by `1 / n`. |
| `validate()`, `serialize()`, `deserialize(json)` | Check plan invariants / round-trip from `{ size }`. |

Smooth lengths use recursive Cooley–Tukey stages. A stage with radix `r ∈
{2, 3, 5}` splits the input into `r` interleaved subsequences, transforms each
subsequence of length `m = n / r`, multiplies by stored twiddle factors
`W_n^{s t}`, and combines them with a small `r`-point DFT. The plan stores twiddle
tables for each stage. Non-smooth sizes use Bluestein's identity to reduce the
length-`n` transform to a power-of-two convolution of size `M`: the chirp
sequence and the transformed, zero-padded kernel are precomputed once. Forward
and inverse both reuse the same tables (the inverse conjugates input/output and
scales by `1 / n`).

Construction is `O(n log n)` time for twiddle/Bluestein precomputation and
`O(n log n)` stored tables for Bluestein (power-of-two convolution buffers).
Each transform is `O(n log n)` time, uses `O(n)` scratch space, and returns new
output arrays. `validate()` checks metadata and table lengths. One-shot helpers
`fft(input)` and `ifft(input)` create a fresh plan of `input.length` and run the
corresponding transform.

### `RealFFTPlan` (`real-fft.ts`)

`RealFFTPlan(size, { twoSided? })` transforms real sequences. With the default
`twoSided: false`, `forward` returns `binCount = floor(size / 2) + 1` complex
bins; with `twoSided: true`, `binCount = size`. `inverse` accepts either packing
and returns `size` real samples scaled by `1 / n`.

| Member | Semantics |
|--------|-----------|
| `size`, `twoSided`, `oneSided` | Plan geometry. |
| `binCount`, `bins` | Number of bins present in `forward` output. |
| `algorithm` | Algorithm of the underlying full complex plan. |
| `forward(input, out?)`, `transform(input, out?)` | Real input (finite length `size`) to `Complex[]` bins. |
| `forwardSplit(input)` | Same forward transform as fresh `{ real, imaginary }` arrays. |
| `inverse(input, out?)`, `inverseTransform(input, out?)` | `binCount` complex bins to `size` real samples; accepts an optional `Float64Array` destination. |
| `validate()`, `serialize()`, `deserialize(json)` | Serialized as `{ size, twoSided }`. |

For even `size = 2m`, the plan packs even samples into the real part and odd
samples into the imaginary part of the length-`m` complex plan, unpacks the
nonnegative bins, and reconstructs the Nyquist bin from the packed DC term.
Odd sizes use the full complex plan. Forward costs `O(n log n)` with `O(n)`
space; inverse reconstructs the conjugate-symmetric full spectrum and uses the
inverse complex transform in `O(n log n)`.

### `ConvolutionPlan` (`convolution.ts`)

`ConvolutionPlan(kernel, options?)` fixes one operand for repeated linear
convolution or cross-correlation. Options are `fftSize` (alias `size`),
`method: "fft" | "direct"` (default `"fft"`), and default `mode: "full" |
"same" | "valid"` (default `"full"`). The default FFT length is the smallest
power of two at least `2 * kernelLength - 1`; an explicit `fftSize` must be a
positive integer and at least `kernelLength`.

| Member | Semantics |
|--------|-----------|
| `kernelLength`, `kernel` | Kernel length / copy of kernel values. |
| `fftSize`, `size`, `chunkSize` | Convolution FFT length and overlap-add input chunk capacity `fftSize - kernelLength + 1` (or `fftSize` for an empty kernel). |
| `method`, `mode` | Resolved construction options. |
| `convolve(signal, out?, { mode? }?)`, `convolution(...)`, `apply(...)` | Linear convolution. Also accepts `(signal, mode, out?)`. Returns `signal.length + kernelLength - 1` entries for `full`, `signal.length` entries for `same` starting at `floor((M - 1) / 2)`, and `max(N - M + 1, 0)` entries for `valid` starting at `M - 1`. |
| `correlate(...)`, `correlation(...)` | Cross-correlation, implemented as convolution with the reversed kernel and sliced by the same modes. |
| `full(signal, out?)`, `same(signal, out?)`, `valid(signal, out?)` | Mode-specific conveniences. |
| `overlapAdd(signal, blockSize?)`, `overlapSave(signal, blockSize?)` | Full convolution computed by block processing; FFT plans require `1 <= blockSize <= chunkSize`. For direct plans these return the direct result. |
| `validate()`, `serialize()`, `deserialize(json)` | Serialized with the kernel and `{ fftSize, method, mode }`. |

The constructor precomputes the padded kernel spectrum (and reversed-kernel
spectrum for correlation) once and reuses it for every signal block. With
`N` signal samples and kernel length `M`, FFT convolution costs
`O((N / chunkSize + 1) * fftSize log fftSize)` time and `O(fftSize)` working
space after `O(fftSize log fftSize)` preprocessing; direct convolution costs
`O(N M)` time. Empty signals or empty kernels produce a zero-length result.
Same/valid lengths and offsets are deterministic, and overlapping chunk results
are accumulated with overlap-add semantics. Plans do not retain the signal.
One-shot helpers `convolve(signal, kernel, options?)` and
`correlate(signal, kernel, options?)` build a plan and apply the requested
mode once.

### `DCTPlan` (`dct.ts`)

`DCTPlan(size, { type?, normalization?, norm? })` supports cosine transforms
I, II, III, and IV. Options default to `type: 2` (DCT-II) and
`normalization: "orthonormal"`; `norm` is an alias for `normalization`. The
unnormalized and orthonormal conventions are explicit:

- **DCT-I:** `X[k] = x[0] + (-1)^k x[n-1] + 2 Σ_{i=1}^{n-2} x[i]
  cos(π i k / (n - 1))`; requires `n >= 2`. Orthonormal DCT-I uses endpoint
  weights `1` and interior weights `√2` with factor `1 / √(2(n - 1))`; it is
  symmetric and orthogonal. Unnormalized DCT-I is self-inverse up to
  `1 / (2(n - 1))`.
- **DCT-II:** `X[k] = Σ_i x[i] cos(π k (i + 1/2) / n)`. Orthonormal scaling is
  `1 / √n` for `k = 0` and `√(2/n)` otherwise; its inverse is orthonormal
  DCT-III (or unnormalized DCT-III scaled by `1 / n`).
- **DCT-III:** `X[k] = x[0] + 2 Σ_{i=1}^{n-1} x[i] cos(π i (k + 1/2) / n)`;
  inverse is DCT-II scaled by `1 / n` (orthonormal DCT-III is self-consistent
  with orthonormal DCT-II).
- **DCT-IV:** `X[k] = Σ_i x[i] cos(π (i + 1/2)(k + 1/2) / n)`. Orthonormal
  scaling is `√(2/n)` and is self-inverse; unnormalized inverse is scaled by
  `2 / n`.

| Member | Semantics |
|--------|-----------|
| `size`, `type`, `normalization`, `norm` | Plan geometry and convention. |
| `forward(input, out?)`, `transform(input, out?)` | DCT of finite length-`size` real input, optional `Float64Array` destination. |
| `inverse(input, out?)` | Matching inverse transform of the same type/normalization, optional destination. |
| `validate()`, `serialize()`, `deserialize(json)` | Serialized as `{ size, dctType, normalization }`. |

Types II/III are computed from a length-`2n` FFT with a half-bin phase; DCT-IV
uses a length-`4n` FFT; DCT-I uses a symmetric extension of length `2(n - 1)`.
All are `O(n log n)` time with `O(n)` working space after plan construction (the
backing FFT plans are built once and cached in the DCT plan). Empty size is
allowed for types II–IV; type I rejects size below 2. One-shot helpers
`dct(input, options?)` and `idct(input, options?)` construct a plan of
`input.length`.

### Windows (`windows.ts`)

Window helpers make the periodic-versus-symmetric choice explicit and report
normalization statistics. `WindowType` is `"rectangular" | "hann" | "hamming" |
"blackman" | "kaiser"`; `WindowSymmetry` is `"periodic" | "symmetric"`.
`periodic` is the default (DFT-even for spectral frames), using denominator `n`
for cosine windows and `x = 2i / n - 1` for Kaiser; `symmetric` uses `n - 1`.
Size 0 returns an empty array; size 1 returns `[1]` for every window type.
Kaiser's default `beta` is `8.6`, and `beta` must be finite and between `0` and
`700`.

| Export | Behavior |
|--------|----------|
| `rectangular(size, options?)`, `hann(...)`, `hamming(...)`, `blackman(...)`, `kaiser(size, betaOrOptions?)` | Return fresh `Float64Array` samples. Kaiser accepts a numeric beta or `{ beta, symmetry }`. |
| `createWindow(type, size, options?)`, `windowFunction(...)` | Generate samples by type name. |
| `rectangularWindow`, `hannWindow`, `hammingWindow`, `blackmanWindow`, `kaiserWindow` | Aliases for the corresponding function. |
| `windowCoherentGain(samples)`, `windowEnergy(samples)`, `windowStats(samples)` | Coherent gain (`sum / n`), energy (`sum of squares`), and both plus length. |
| `besselI0(x)` | Modified Bessel function `I_0` used by Kaiser samples. |
| `Window` (also exported as `WindowDefinition`) | Reusable window object: `new Window(type, size, options?)` (or `(size, type, options?)`), static `rectangular`/`hann`/`hamming`/`blackman`/`kaiser`, `type`, `size`, `symmetry`, `beta`, `length`, `get(index)`/`sample(index)`, `toArray()`/`samples()`, `coherentGain()`, `energy()`, `stats()`, `validate()`, `serialize()`/`deserialize()`. Serialized as `{ windowType, size, symmetry, beta? }`. |

Channels, coherent gain, and energy are computed over the generated samples.
The STFT and PSD helpers use `periodic` windows by default; pass `symmetry:
"symmetric"` when the window is meant as a filter-design kernel rather than an
analysis frame. No samples are aliased to callers.

### `ShortTimeFourierTransform` (`stft.ts`)

`new ShortTimeFourierTransform(frameSize | options, maybeOptions?)` is a plan for
framed real analysis. Options are `frameSize` (alias `windowSize`), `fftSize`
(alias `nFft`), `hopSize` (alias `hop`), `window`, `windowOptions`, `symmetry`,
`beta`, `twoSided`, and `pad`. `frameSize` may be inferred from a `Window`
instance or explicit sample array when omitted; otherwise it is required. The
window defaults to periodic Hann of length `frameSize`; an explicit sample
array must have length `frameSize`. `fftSize` defaults to `frameSize` and must
be at least `frameSize`; frames longer than the input are never truncated, and
shorter frames are zero-padded to `fftSize` for the transform. `hopSize`
defaults to `max(1, floor(frameSize / 2))`. `pad` defaults to `false`; when
`true`, additional starts are emitted while `start < signal.length`, with the
tail zero-filled. `twoSided` defaults to `false`.

| Member | Semantics |
|--------|-----------|
| `frameSize`, `fftSize`, `hopSize`, `binCount` | Frame geometry and output bin count (`floor(fftSize / 2) + 1` one-sided, `fftSize` two-sided). |
| `window`, `windowSamples()`, `windowType`, `windowSymmetry`, `beta` | Window definition (`windowType` is `"custom"` for explicit sample arrays). `window`/`windowSamples()` return copies. |
| `twoSided`, `pad` | Resolved options. |
| `frameCount(signalOrLength)`, `frameCountForLength(length)` | Number of frames. Without padding: `0` when `n < frameSize`, else `floor((n - frameSize) / hopSize) + 1`. With `pad`: `ceil(n / hopSize)` for `n > 0`. |
| `frames(signal)` | Time-domain windowed frames, each a length-`frameSize` `Float64Array`. |
| `transform(signal)`, `stft(signal)`, `analyze(signal)`, `process(signal)` | `Complex[][]` of shape `frameCount × binCount`. |
| `magnitude(signal)`, `magnitudes(signal)`, `magnitudeSpectrum(signal)` | `DenseMatrix` of magnitudes `abs(X)` with that shape. |
| `power(signal)`, `powerSpectrum(signal)` | `DenseMatrix` of `abs(X)^2`. |
| `frequencies(sampleRate?)` | Bin frequencies `k * sampleRate / fftSize` for each bin; `sampleRate` defaults to `1` and must be positive finite. |
| `validate()`, `serialize()`, `deserialize(json)` | Serialized with frame geometry, flags, window type/symmetry/beta; explicit sample windows also serialize their samples. |

Frames are multiplied by the window, padded to `fftSize`, and transformed with
a cached `RealFFTPlan`. Each frame costs `O(fftSize log fftSize)` time; memory
is `O(frameCount * binCount)` for a materialized result. Inputs are validated
finite. Results never alias the plan's window or FFT tables. The one-shot
`stft(signal, options)` helper returns the complex frame matrix directly.

### `PowerSpectralDensity` (`psd.ts`)

`new PowerSpectralDensity(frameSize | options, maybeOptions?)` owns window,
frame, sample-rate, scaling, and detrending defaults for periodogram and Welch
estimation. Options are `frameSize` (alias `windowSize`), `fftSize` (alias
`nFft`), `hopSize` (alias `hop`), `window`, `windowOptions`, `symmetry`, `beta`,
`sampleRate` (default `1`), `scaling: "density" | "spectrum"` (default
`"density"`), `detrend: "none" | "constant"` (default `"none"`), and `twoSided`
(default `false`). A `Window` instance or custom sample array can supply the
default frame length when `frameSize` is omitted. Every field can be overridden
per call by passing an options object.

| Member | Semantics |
|--------|-----------|
| `frameSize`, `fftSize`, `hopSize`, `sampleRate`, `scaling`, `detrend`, `twoSided`, `windowType` | Resolved plan defaults. |
| `periodogram(signal, out?, options?)` / `periodogram(signal, options?, out?)` | One-frame periodogram of the **entire** signal (`frameLength = signal.length`). The configured window definition is regenerated at the signal length (a custom sample window must match that length). `fftSize` is used when it is at least the signal length, otherwise the signal length is used. Returns `Float64Array` bins. |
| `welch(signal, out?, options?)` / `welch(signal, options?, out?)` | Averages periodograms over frames of `frameSize`, starting at `0, hopSize, ...`; there are `floor((N - frameSize) / hopSize) + 1` frames when `N >= frameSize`, or one zero-padded frame when `0 < N < frameSize`. Empty signals return a zero-length array (or configured zero bins for Welch). `fftSize` defaults to `frameSize` and must be at least `frameSize`. |
| `estimate(signal, method?, options?)` | Convenience dispatcher: `"welch"` (default) or `"periodogram"`. |
| `frequencies(sampleRate?, fftSize?)` | Bin frequencies for the default/configured `fftSize` (or frame/window length), one-sided unless `twoSided`. |
| `validate()`, `serialize()`, `deserialize(json)` | Serialized with the resolved options and window definition/samples. |

For each frame, `detrend: "constant"` subtracts the mean of the actual (non-
padded) samples before windowing. The windowed frame is zero-padded to
`fftSize`, transformed by a cached `RealFFTPlan`, and scaled by the window
energy `S_2 = Σ w[i]^2`:

- `scaling: "density"` divides `|X[k]|^2` by `sampleRate * S_2`.
- `scaling: "spectrum"` divides `|X[k]|^2` by `S_2`.
- One-sided output doubles every positive bin except the Nyquist bin when
  `fftSize` is even; DC and Nyquist are never doubled. Two-sided output uses no
  doubling.
- Welch sums frame values and divides by the frame count (mean averaging).

`frequencies()` returns `k * sampleRate / fftSize` for natural DFT bin order.
Windowing/FFT costs `O(frameSize + fftSize log fftSize)` per frame; Welch memory
is `O(binCount)` plus the cached FFT plan. Plans are cached by
`fftSize`/`twoSided` and never alias caller arrays.

Standalone helpers mirror the class defaults:

- `periodogram(signal, options?)`
- `welch(signal, options?)`
- `powerSpectrumFrequencies(fftSize, sampleRate = 1, twoSided = false)`

## Polynomials, multipoint evaluation, and root finding

Polynomials use coefficients in ascending degree order `[c0, c1, c2, ...]`,
matching the trajectory convention in `kinetic`. The zero polynomial is the
empty coefficient list with degree `-1`; trailing zeros are always trimmed.
`Polynomial`, `ChebyshevSeries`, and `SubproductTree` are immutable value-like
objects with `validate()` and core-envelope serialization. Root results carry a
`residual` that is the absolute polynomial residual `|p(z)|` on the original
coefficients; it measures backward error and does not promise forward accuracy
for ill-conditioned or repeated roots.

### `Polynomial` (`polynomial.ts`)

`new Polynomial(coefficients?)` validates finite coefficients, copies its
input, trims trailing zeros, and normalizes `-0` to `0`. Static factories are
`zero()`, `one()`, `constant(value)`, `monomial(degree, coefficient?)`,
`fromRoots(roots, leading?)`, and `fromCoefficients(values)`. Accessors are
`coefficients` and `toArray()` copies, `degree`, `length`, `isZero`,
`isConstant`, `leadingCoefficient`, `constantTerm`, and `coefficient(degree)`
(out-of-range degrees return `0`, negative degrees throw).

| Operation | Members | Complexity |
|-----------|---------|------------|
| Evaluation | `evaluate(x)` (Horner), `evaluateComplex(z)`, `evaluateWithDerivative(x)`, `evaluateWithDerivativeComplex(z)` | `O(degree)` |
| Calculus | `derivative(order?)`, `integral(constant = 0)` (power-basis constant term) | `O(degree)` per derivative order |
| Arithmetic | `add`/`plus`, `sub`/`subtract`/`minus`, `neg`/`negate`, `scale(factor)`, `multiply`/`mul`/`times`, `power`/`pow` | `O(n)` add/scale, `O(nm)` naive or FFT product, `O(log k)` products for power |
| Division | `divideAndRemainder`/`divmod` returning iterable `{ quotient, remainder }`, `divide`/`div`, `remainder`/`mod` | `O(nm)` long division for small inputs; reversal + Newton-series fast path for large inputs |
| GCD and square-free | `gcd(other, { tolerance? })`, `lcm`, `monic`, `squareFreePart`, `squareFreeDecomposition`/`squareFree` | Euclidean `O(n²)` divisions; Yun factors `{ polynomial, multiplicity }` |
| Composition and roots | `compose(other)`, `companionMatrix()`, `roots(options?)` | Horner composition; companion `O(n²)` storage; `roots` delegates to `polynomialRoots` |
| Comparison / utility | `equals(other, tolerance?)`, `clone()`, `toString()`, `validate()`, `serialize()`, `deserialize()` | linear in stored coefficients |

- Division by the zero polynomial throws `RangeError`. Quotient and remainder
  satisfy `A = B·Q + R` with `deg R < deg B` (up to floating-point rounding).
  Large products switch to the `ConvolutionPlan` FFT path only when a
  coefficient-scale guard predicts acceptable error; otherwise they use direct
  convolution. High dynamic-range polynomials can still lose tiny coefficients
  under rounding in both paths, as in any power-basis division.
- `gcd` returns the monic greatest common divisor (zero for two zero inputs)
  and cleans remainder coefficients below a size- and scale-scaled tolerance
  by default. `squareFreePart()` returns the monic `f / gcd(f, f')`;
  `squareFreeDecomposition()` applies Yun's algorithm and returns monic
  pairwise-coprime factors with multiplicities (empty for constants and zero).
- `companionMatrix()` returns the `n × n` matrix with subdiagonal ones and last
  column `-c_i / c_n`; its eigenvalues are the roots. The zero polynomial has no
  companion matrix (`RangeError`); constants produce an empty `0 × 0` matrix.
- Top-level coefficient helpers `evaluatePolynomial`, `derivativePolynomial`,
  `addPolynomials`, `subtractPolynomials`, `multiplyPolynomials`,
  `polynomialDegree`, `trimPolynomialCoefficients`, and `companionMatrix`
  accept either a `Polynomial` or a coefficient array-like.
- `validate()` checks finiteness and absence of trailing zeros. Serialization
  stores `{ coefficients }` and rejects trailing zeros on deserialization.

### `ChebyshevSeries` (`chebyshev.ts`)

`ChebyshevSeries` represents `Σ c_k T_k(x)` with low-degree cosine coefficients,
evaluated by Clenshaw recurrence. `ChebyshevSeries.nodes(n)` /
`chebyshevNodes(n)` return first-kind nodes `cos((2k + 1)π / (2n))` in
decreasing order.

- `fromPowerBasis(polynomial)` / `fromPolynomial` and `toPowerBasis()` convert
  to and from the power basis in `O(n²)` using `T_k` recurrence tables. The
  conversion is inherently lossy at high degree; round-off grows with the
  power-basis dynamic range.
- `interpolate(values)` (also `fromValues`, `fromValuesAtChebyshevNodes`)
  builds the degree `< n` interpolant at the canonical Chebyshev nodes using
  the discrete cosine formula. `interpolate(nodes, values)` accepts arbitrary
  distinct real nodes via Newton divided differences; repeated nodes throw
  `RangeError`.
- `derivative()` and `integral(constant = 0)` use direct Chebyshev recurrences.
  `integral` returns an antiderivative whose value at `x = 0` is `constant`;
  differentiating it recovers the original series (up to round-off).
- `evaluate(x)` is `O(n)`; `derivative`/`integral` are `O(n)`; conversions and
  interpolation are `O(n²)` time with `O(n²)` temporary power tables. `equals`,
  `validate`, and serialization (`{ coefficients }`) follow the same canonical
  trimming rules as `Polynomial`.

### `SubproductTree` (`multipoint.ts`)

`new SubproductTree(points)` builds a balanced binary tree whose leaves are
`(x - x_i)` and whose internal nodes store the product polynomials.
`root`/`rootPolynomial()`/`product()` expose the root product (or the constant
polynomial `1` when empty); `size`/`count`, `height`, `nodeCount`, `points`,
and `levels()` expose the geometry and level-by-level coefficient copies.

- `evaluate(polynomial)` (aliases `evaluateAll`, `valuesAt`,
  `multipointEvaluate`) runs a remainder tree and returns values in input point
  order. It costs `O(M(n) log n)` for degree `n` after `O(M(n) log n)` tree
  construction, where `M(n)` is polynomial multiplication cost.
- `barycentricWeights()` computes `w_i = 1 / P'(x_i)` by evaluating the root's
  derivative; repeated points throw `RangeError`.
- `interpolate(values)` (alias `interpolatePolynomial`) combines weighted leaf
  constants bottom-up as `f_node = f_left · P_right + f_right · P_left` in
  `O(M(n) log n)`. Empty trees return the zero polynomial for an empty value
  list and reject non-empty values. Repeated nodes or mismatched lengths throw.
- `validate()` checks points, leaf factors, and every node's child product.
  Serialization stores only `{ points }`; deserialization rebuilds the tree.

### `SturmSequence` (`sturm.ts`)

`new SturmSequence(polynomial, { tolerance?, evaluationTolerance? })` builds
the Sturm chain of the monic square-free part, so repeated roots are counted
once. The zero polynomial throws `RangeError`; a non-zero constant has chain
`[1]` and no roots. `polynomial`, `degree`, `length`, `sequence()`/`terms()`,
and `tolerance` expose the effective chain.

- `signVariations(x)` (aliases `variationsAt`, `signChanges`) evaluates every
  chain term at `x`, skips zeros, and counts sign changes. Terms within a
  dynamic evaluation threshold are treated as zero; `evaluationTolerance`
  overrides that threshold.
- `countRoots(low, high)` / `countRootsInInterval` follows the standard Sturm
  convention and counts distinct real roots in `(low, high]`. `low > high`
  throws `RangeError`; `low === high` returns `0`. `rootBound()` returns the
  Cauchy bound used for isolation.
- `isolate(options)` (aliases `isolatingIntervals`, `isolateRoots`) returns
  sorted disjoint `{ low, high }` intervals, each containing one distinct real
  root and refined to width `precision` (default `1e-10 · max(1, bound)`).
  `maxIterations` bounds bisection refinement per interval (default `200`).
- `realRoots(options)` (alias `roots`) returns the distinct real roots in
  ascending order as a `Float64Array`, refining each isolating interval with
  bisection to floating-point precision.
- Construction is `O(n²)` polynomial long divisions; one sign-variation query
  evaluates `O(n²)` coefficients; isolation costs one or several sign-variation
  queries per interval split/bisection step. `validate()` checks strictly
  decreasing degrees and that each term is the negative remainder of the
  previous pair (within tolerance). Serialization stores the effective
  square-free polynomial and evaluation/cleanup options; deserialization
  rebuilds the chain.

### Root finders (`polynomial-roots.ts`, `root-finding.ts`)

`PolynomialRoot` is `{ value: Complex, multiplicity: number | null,
residual: number }`. All polynomial root functions return a
`PolynomialRootList`, an array of `PolynomialRoot` augmented with
non-enumerable report properties `status`, `iterations`, `residual` (maximum
root residual), and `roots` (the array itself). `status` uses the shared
`SolveStatus` values `converged`, `maxIterations`, `breakdown`, `stagnated`.
Roots are sorted by real part and then imaginary part; near-zero imaginary
parts within `4·tolerance·max(1, |real|)` are snapped to zero.

`PolynomialRootsOptions`: `method` (`auto` default, `closed-form`, `aberth`,
`durand-kerner`, `companion`, `bairstow`, `sturm`), `tolerance` (default
`1e-12`), `maxIterations` (default `500`), `seed` (default `0x39`, deterministic
xoshiro128** guesses), `distinct` (default `true`), `polish` (default `true`,
complex Newton polishing), `coefficientTolerance` (square-free cleanup), and
`precision` (Sturm isolation width).

| Method / export | Behavior | Accuracy / complexity |
|-----------------|----------|----------------------|
| `quadraticRoots(a, b, c)`, `closedFormRoots(poly)` | Stable cancellation-free quadratic formula; complex conjugate pairs; double root has multiplicity `2`; linear/constant handled. Higher degrees throw `RangeError`. | `O(1)`; scale coefficients by max magnitude |
| `aberth(poly, options?)` / `aberthEhrlich` | Aberth–Ehrlich simultaneous complex iteration for degrees `>= 3`. | `O(n²)` per iteration, up to `maxIterations` |
| `durandKerner(poly, options?)` | Durand–Kerner simultaneous iteration (reference method). | `O(n²)` per iteration |
| `companionMatrixRoots(poly, options?)` / `companionRoots` | Eigenvalues of the Osborne-diagonally-balanced companion matrix via `SchurDecomposition`; `balancedCompanionMatrix(poly)` exposes the balanced matrix. | `O(n³)` Schur; `O(n²)` matrix |
| `bairstow(poly, options?)` | Iterative extraction of real quadratic factors; returns `maxIterations` report if factor extraction fails. | Teaching/reference; fragile on clustered roots |
| `sturmRoots(poly, options?)`, `sturmRealRoots(poly, options?)` | Certified distinct real roots; `sturmRealRoots` returns an ascending `Float64Array` and accepts `precision`/`tolerance` isolation width plus `coefficientTolerance`/`evaluationTolerance` and `maxIterations`. | Sturm chain cost; ignores non-real roots |
| `polynomialRoots(poly, options?)` / `findPolynomialRoots`, `Polynomial.roots` | Unified dispatcher. `auto` uses closed forms through degree two and Aberth (with balanced-companion fallback on non-convergence) above. | Result includes status/iterations/residual |

- With `distinct: true` (default) `polynomialRoots` decomposes repeated roots
  through `squareFreeDecomposition` and returns one entry per distinct root
  with its multiplicity; simple roots carry multiplicity `1`. With
  `distinct: false`, a single raw solver call returns one entry per degree
  (repeated roots appear as separate entries with `multiplicity: null`).
  `method: "sturm"` returns only real roots and still reports multiplicities
  for them through the square-free factors.
- The zero polynomial throws `RangeError` (no finite root list); non-zero
  constants return an empty list. The residual is computed on the original
  coefficients after polishing. Repeated and clustered roots remain
  ill-conditioned; use `distinct`/multiplicity or a square-free decomposition
  when a cluster is expected.
- `SchurDecomposition` failure still throws its typed `ConvergenceError` from
  the companion-matrix path; iterative methods themselves report a non-converged
  `status` rather than throwing.

Scalar finders accept `(f, ...)` and return `ScalarRootResult`:
`{ value, root, status, iterations, residual, converged, bracket? }`, where
`value` and `root` are aliases and `residual` is `|f(root)|`. Options are
`tolerance` (step/width, default `1e-12`), `residualTolerance` (alias
`functionTolerance`, default `0` so only exact zero or step convergence stops),
`maxIterations` (default `200`), `derivative`, `secondDerivative`, and
`derivativeStep` (default `√ε` scaled by `max(1, |x|)`).

| Finder | Signature notes | Behavior |
|--------|-----------------|----------|
| `bisection(f, low, high, options?)` | Requires `f(low)·f(high) <= 0` and `low < high`; returns `bracket` | Guaranteed linear convergence; `RangeError` when no sign change |
| `brent(f, low, high, options?)` | Same bracket policy; returns `bracket` | Default bracketed finder; inverse quadratic interpolation with bisection safeguard |
| `ridders(f, low, high, options?)` | Same bracket policy; returns `bracket` | Exponential midpoint interpolation with brackets |
| `secant(f, x0, x1, options?)` | Two initial points | Derivative-free local iteration; `breakdown` on zero denominator |
| `newton(f, ...)` | `(f, x0, options?)`, `(f, x0, df, options?)`, or `(f, df, x0, options?)`; derivative may come from `options.derivative`; finite-difference fallback when omitted | Quadratic local convergence; `breakdown` on zero derivative |
| `halley(f, ...)` | `(f, x0, options?)`, `(f, x0, df, options?)`, `(f, x0, df, d2f, options?)`, or `(f, df, d2f, x0, options?)`; second derivative optional with finite-difference fallback | Cubic local convergence with guarded denominator |

Aliases `bisectionRoot`, `brentRoot`, `riddersRoot`, `secantRoot`,
`newtonRoot`, and `halleyRoot` mirror the function names. Endpoint roots return
immediately with `iterations = 0`. Non-finite function/derivative values throw
`TypeError`; invalid brackets (including `low > high` or no sign change) throw
`RangeError`; exceeding `maxIterations` returns `status: "maxIterations"` and
`converged: false` rather than throwing. All scalar finders are deterministic
and allocation-light; `bisection` is `O(log((b − a)/ε))`, `brent` and `ridders`
are superlinear in the bracket, and local methods cost one or two function
evaluations per iteration.

## Sparse iterative solvers (`iterative.ts`)

`MatrixInput`-style matrices and linear operators are accepted by the solvers:
a `NumericMatrix` (including canonical `SparseMatrix` without densifying), a
two-dimensional array of rows, or an object with `rows`, `columns`, and
`matvec(x)`. All iterative solvers require a square system, reject non-finite
right-hand sides and guesses, and report the normalized residual
`||b - Ax||_2 / max(||b||_2, 1)` on the original (unpreconditioned) system.

`IterativeSolveResult` is `{ value, solution, x, status, iterations, residual,
absoluteResidual, converged, method, restarts, history }`; `value`, `solution`,
and `x` are the same `Float64Array`, `status` is the shared `SolveStatus`
(`converged`, `maxIterations`, `breakdown`, `stagnated`), and `history` holds the
normalized residual estimate after each completed iteration. A small residual
estimate is verified against the true residual before reporting `converged`.

| Type / function | Algorithm | Options | Notes |
|-----------------|-----------|---------|-------|
| `ConjugateGradient(matrix, options?)`, `conjugateGradient(matrix, b, options?)`, alias `cg` | Preconditioned CG for SPD systems | `tolerance`/`relativeTolerance` (default `1e-10`), `absoluteTolerance`/`residualTolerance`/`atol`, `maxIterations` (default `1000`), `initialGuess`/`x0`/`initial`, `preconditioner` | Default preconditioner is Jacobi (`"jacobi"`/`"diagonal"`). Non-positive curvature or non-positive `rᵀMr` reports `breakdown`. |
| `GMRES(matrix, options?)`, `gmres(matrix, b, options?)`, alias `GMRESSolver` | Restarted GMRES with right preconditioning, modified Gram–Schmidt with optional reorthogonalization, Givens least squares | Adds `restart` (default `min(30, n)`) and `reorthogonalize` (default `true`) | `iterations` counts total Arnoldi steps across restart cycles; `restarts` counts cycles. A happy breakdown only reports `converged` if the true residual passes. |
| `BiCGSTAB(matrix, options?)`, `bicgstab(matrix, b, options?)`, aliases `biCGSTAB`, `bicgStab` | Stabilized BiCG with right preconditioning | Shared iterative options | Zero `rho`, denominator, or `omega` reports `breakdown`. |
| `JacobiPreconditioner(matrix)` / `fromDiagonal(diagonal)` | Stores `diag(A)⁻¹` | `.apply(x)`, `.solve(x)`, `.inverseDiagonal()`, `.size` | Zero diagonal entries use a factor of `1`; `validate()` checks finiteness. |

`preconditioner` may be `"none"`, `"jacobi"`/`"diagonal"`, a callback
`(x) => M⁻¹x`, or an object with `apply`/`solve`. Custom preconditioners work
with every solver but cannot be serialized by the solver classes. `solve(b, out?)`
supports an optional `Float64Array` destination (with `out === b` handled by
copying through a temporary), and per-call options override constructor
defaults. Each solver class exposes `fromMatrix`, `validate()`, `serialize()`,
and static `deserialize(json)`; serialized matrices are stored densely in
row-major form. A converged residual is always tested on `b - Ax`, even when a
preconditioner is in use.

## Adaptive quadrature (`quadrature.ts`)

`GaussLegendreRule(order)` precomputes symmetric nodes and positive weights by
Newton iteration on Legendre polynomials, up to order 512. It exposes `order`,
`n`, `nodeCount`, `exactDegree = 2·order - 1`, copied `nodes`/`weights`, and
`apply(f, low, high)` / `integrate(f, low, high)`. `GaussKronrodRule` is the
fixed 15-point Kronrod rule with the embedded 7-point Gauss weights; it exposes
`nodes`, `weights`, `gaussNodes`, `gaussWeights`, `evaluate(f, low, high)` (15
evaluations), and `integrate(f, low, high)` with `error = |K15 - G7|`.

`QuadratureResult` is `{ value, integral, estimate, error, estimatedError,
status, iterations, refinements, evaluations, converged, intervals }`, where
each `QuadratureInterval` is `{ low, high, value, error, depth, evaluations }`.
Adaptive integration evaluates each interval with the 15-point Kronrod rule,
keeps live intervals in a max-heap ordered by descending error estimate (using
the library `BinaryHeap`), and always splits the worst interval until the total
error passes `error <= max(absoluteTolerance, relativeTolerance · |value|)`.
`intervals` contains the final live intervals sorted by position.

| Entry point | Behavior |
|-------------|----------|
| `gaussLegendreRule(order)` / `gaussLegendre(order)` | Construct a reusable `GaussLegendreRule`. `gaussLegendre(f, low, high, orderOrOptions?)` is a one-shot fixed-rule integration returning a `QuadratureResult` (default order `8`, `error` is `0` because there is no embedded estimate). |
| `gaussKronrodRule()` / `gaussKronrod()` | Construct the fixed `GaussKronrodRule`. `gaussKronrod(f, low, high)` integrates one interval and returns its result and Gauss/Kronrod error estimate. |
| `AdaptiveQuadrature(options?)`, `.integrate(f, low, high, options?)`, `adaptiveQuadrature(f, low, high, options?)`, aliases `adaptiveGaussKronrod`, `quadrature`, `integrate` | Adaptive Gauss–Kronrod refinement. Options: `tolerance`/`tol` (absolute shortcut), `absoluteTolerance`/`atol` (default `1e-10`), `relativeTolerance`/`rtol` (default `1e-10`, or `0` when only `tolerance` is supplied), `maxIterations`/`maxRefinements` (default `1000`), `maxIntervals`, `maxEvaluations`, and `initialSubdivisions`/`subdivisions` (default `1`). |

`low > high` throws `RangeError`; `low === high` returns zero with no
evaluations. Non-finite function values throw `TypeError`. Reaching a
refinement/interval/evaluation budget reports `status: "maxIterations"` with
the current estimate; inability to bisect an interval reports `stagnated`.
Reusable rules and the `AdaptiveQuadrature` plan implement `validate()` and
serialization.

## ODE integrators (`ode.ts`)

Integrators accept a scalar function `f(t, y: number) => number` with scalar
initial value `y0: number`, or a system function `f(t, y: Float64Array) =>
ArrayLike<number>` with array-like `y0`. The canonical argument order is
`(f, t0, y0, t1, options?)`; a vector initial value may also be placed before
`t0` and is normalized consistently. Backward integration (`t1 < t0`) works by
reversing the step direction. Function outputs are checked for finiteness and
dimension on every evaluation.

`ODEResult` is `{ t, time, y, times, states, status, steps, acceptedSteps,
rejectedSteps, iterations, evaluations, newtonIterations, converged }`. `y` is
a number for scalar problems and a `Float64Array` for systems; `times` and
`states` record the initial point and every accepted step (`states` are always
`Float64Array` vectors, with scalar states stored in length-one vectors).
`iterations` aliases `steps`; `newtonIterations` is the total Newton update
count for implicit methods (zero otherwise).

| Integrator | Signature / options | Algorithm and accuracy |
|------------|---------------------|------------------------|
| `RK4Integrator`, `rk4(f, t0, y0, t1, options?)`, alias `RK4` | `step`/`h`, `steps`/`n` (default `100`, overrides step when both given), `maxSteps` (default `1_000_000`); a numeric final argument is treated as `step` | Classical fixed-step fourth-order Runge–Kutta; four evaluations per accepted step; clipping the final step to hit `t1` exactly. Reports `maxIterations` if capped before `t1`. |
| `DormandPrinceIntegrator`, `dormandPrince(f, t0, y0, t1, options?)`, aliases `dopri5`, `dormandPrince54`, `DormandPrince` | `tolerance` shortcut; `relativeTolerance`/`rtol` (default `1e-8`); `absoluteTolerance`/`atol` (default `1e-10`); `initialStep`/`step`/`h`/`h0` (default `span / 10`); `maxStep`, `minStep`, `maxSteps`/`maxIterations` (default `100_000`), `maxRejectedSteps` (default `10_000`), `safety` (default `0.9`), `minScale` (default `0.2`), `maxScale` (default `5`) | Adaptive Dormand–Prince 5(4) with embedded error estimate, RMS weighted error norm, accepted/rejected step accounting, and step-size growth/shrinkage. A numeric final argument is treated as `initialStep`. Exhausting `maxSteps` reports `maxIterations`; an unshrinkable step reports `stagnated`. |
| `ImplicitEulerIntegrator`, `implicitEuler(f, t0, y0, t1, options?)`, alias `backwardEuler`, `ImplicitEuler` | Fixed-step options plus `newtonTolerance`/`newtonTol` (default `1e-10`), `newtonMaxIterations`/`maxNewtonIterations` (default `50`), and optional `jacobian: (t, y) => number | MatrixInput` | Fixed-step implicit Euler. Each step solves `y_{n+1} = y_n + h f(t_{n+1}, y_{n+1})` with Newton iteration using `LUFactorization` of `I - h J`; finite-difference Jacobians are built when no callback is supplied. A step whose Newton iteration fails reports `maxIterations` and stops before accepting that step; `newtonIterations` counts total updates. |

Each integrator class validates options, serializes its configuration, and
`deserialize(json)` rebuilds it. A custom `jacobian` callback cannot be
serialized (`TypeError`). `t0 === t1` returns the initial state with zero steps
and `converged`. Non-finite `f` results or non-finite updated states throw
`TypeError`; mismatched derivative dimensions throw `RangeError`.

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
- Randomized algorithms accept seeded PRNGs: Krylov's default start vector
  uses seed `0x39`, and polynomial simultaneous root finders use deterministic
  xoshiro128** initial guesses (seed `0x39` by default, overridable with
  `seed`). Scalar finders and Sturm isolation are deterministic.
- Polynomial root residuals are absolute `|p(z)|`; repeated roots are reported
  with multiplicities through square-free decomposition by default, and
  high-degree power-basis roots can be ill-conditioned even when residuals are
  small. Chebyshev series use Clenshaw evaluation on and near `[-1, 1]` and
  document lossy power-basis conversion. `SturmSequence` counts distinct real
  roots and treats values below a dynamic evaluation threshold as zero.
- Scalar root results report absolute `|f(root)|`; bracket methods throw on a
  missing sign change, while crossing the iteration budget returns an explicit
  `maxIterations` status rather than claiming convergence.

- Iterative solvers report residual convergence only after evaluating the true
  residual `b - Ax`; residual estimates are normalized by `max(||b||₂, 1)`.
  Preconditioner convergence is never accepted on the preconditioned residual
  alone, and zero-curvature/breakdown conditions report `breakdown` rather than
  claiming success.
- Adaptive quadrature's reported error is the sum of per-interval
  `|K15 - G7|` estimates; convergence is tested against
  `max(absoluteTolerance, relativeTolerance · |value|)`. Fixed
  `GaussLegendreRule` integrations have no embedded error estimate and report
  `error = 0`.
- ODE adaptive error is an RMS norm of `error_i / (atol + rtol · max(|y_i|,
  |y_{n+1,i}|))`; `steps` counts accepted steps and `rejectedSteps` counts
  rejected attempts. Implicit Euler's Newton residual uses the same scaled
  tolerance with the step's previous and current state magnitudes.
## Serialization

Each class has `serialize()` and a static `deserialize(json)` that validates the
type tag, version, fields, and invariants through `parseSerialized` from `core`.
Polynomial-layer tags are `Polynomial` (`{ coefficients }`, canonical no
trailing zeros), `ChebyshevSeries` (`{ coefficients }`), `SubproductTree`
(`{ points }`, tree rebuilt on load), and `SturmSequence` (effective square-free
`polynomial` coefficients plus optional `tolerance`/`evaluationTolerance`,
chain rebuilt on load). Root-finding results are plain value objects
(`PolynomialRoot.value` is a serializable `Complex` and `ScalarRootResult` is
JSON-compatible), not stateful containers.
Serialized parameter matrices (`BandedMatrix`, `SparseMatrix`,
`SymmetricMatrix`, structured matrices, `LowRankMatrix`) store only their
parameters; dense matrices and views store row-major values. Factorizations
store their compact factors, permutations, thresholds, and factors needed to
rebuild queries (`LUFactorization`, `CholeskyFactorization`, `QRFactorization`,
`SVDFactorization`, `SymmetricEigen`, `SchurDecomposition`, `GeneralizedEigen`,
`KrylovSubspace`); `Complex` stores its two components. Spectral plans rebuild
derived tables from their parameters: `FFTPlan` stores `{ size }`,
`RealFFTPlan` stores `{ size, twoSided }`, `DCTPlan` stores
`{ size, dctType, normalization }`, `Window` stores its window definition,
`ConvolutionPlan` stores its kernel and options, `ShortTimeFourierTransform`
stores frame geometry and the window definition/samples, and
`PowerSpectralDensity` stores its resolved options and window definition/samples.
Solver classes serialize their matrix densely plus options (`ConjugateGradient`,
`GMRES`, `BiCGSTAB`, `JacobiPreconditioner`), quadrature classes serialize
configuration or rule order (`GaussLegendreRule`, `GaussKronrodRule`,
`AdaptiveQuadrature`), and ODE integrator classes serialize their
configuration (`RK4Integrator`, `DormandPrinceIntegrator`,
`ImplicitEulerIntegrator`); custom preconditioners/Jacobians are intentionally
not serializable. Malformed or non-canonical payloads throw
`TypeError`/`RangeError`.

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
| `FFTPlan` | `O(n)` tables (`O(M)` Bluestein buffers) | build `O(n log n)`, transform `O(n log n)`, `O(n)` scratch | metadata/table check |
| `RealFFTPlan` | `O(n)` (+ inner complex plan) | forward/inverse `O(n log n)` | plan checks |
| `ConvolutionPlan` | `O(F)` spectra | build `O(F log F)`, signal `O((N/L) F log F)` or direct `O(NM)` | plan/spectrum checks |
| `DCTPlan` | `O(n)` FFT tables | forward/inverse `O(n log n)` | plan checks |
| `Window` | `O(n)` samples | build/stats `O(n)` | `O(n)` |
| `ShortTimeFourierTransform` | `O(fftSize)` plan + result `O(frames · bins)` | frame `O(fftSize log fftSize)` | `O(frameSize)` + plan |
| `PowerSpectralDensity` | `O(bins)` + cached FFT plans | periodogram `O(N + F log F)`; Welch `O(frames · (frame + F log F))` | config + cached plans |
| `Polynomial` | `O(n)` coefficients | `O(n)` eval/calculus/add; `O(n²)` or FFT multiply; division `O(n²)` / reversal fast path; gcd/square-free repeated divisions | `O(n)` |
| `ChebyshevSeries` | `O(n)` | `O(n)` eval/derivative/integral; `O(n²)` basis conversion and interpolation | `O(n)` |
| `SubproductTree` | `O(n log n)` coefficients in nodes | build/evaluate/interpolate `O(M(n) log n)`; `barycentricWeights` one multipoint evaluation | `O(n log n)` product checks |
| `SturmSequence` | `O(n²)` chain coefficients | build `O(n²)` divisions; `signVariations` `O(n²)`; `countRoots` one query; `isolate`/`realRoots` repeated queries plus bisection | `O(n²)` |
| Polynomial root finders | `O(n)` to `O(n²)` working state | closed form `O(1)`; Aberth/Durand–Kerner `O(n²)` per iteration; companion `O(n³)`; Bairstow deflation `O(n³)` worst case; Sturm `O(n²)`+isolation | result-dependent |
| Scalar root finders | `O(1)` | `O(log((b−a)/ε))` bisection; superlinear Brent/Ridders/local Newton/Halley/secant | — |
| `ConjugateGradient` | `O(n)` working vectors | build `O(nnz + n)` with Jacobi; each iteration `O(nnz)` plus preconditioner; `O(n)` Jacobi apply | source matrix check |
| `GMRES` | `O((restart + 1)n + restart²)` basis and Hessenberg per cycle | each inner step `O(nnz + n·j)` orthogonalization; total `O(iterations · (nnz + n·restart))` | source matrix check |
| `BiCGSTAB` | `O(n)` working vectors | each iteration two matvecs `O(nnz)` plus preconditioner | source matrix check |
| `JacobiPreconditioner` | `O(n)` | build `O(n)`, `apply` `O(n)` | `O(n)` |
| `GaussLegendreRule` | `O(order)` nodes/weights | build `O(order²)` Newton evaluations; `apply`/`integrate` `O(order)` | `O(order)` |
| `GaussKronrodRule` | `O(1)` (15 nodes) | `evaluate`/`integrate` 15 evaluations | `O(1)` |
| `AdaptiveQuadrature` | `O(input + refinements)` live intervals plus heap | each refinement evaluates two 15-point intervals and heap updates `O(log intervals)`; total evaluations `15 · (initialSubdivisions + 2·refinements)` | config check |
| `RK4Integrator` | `O(n)` state plus `O(steps)` history | `4` evaluations per step, `O(n)` work per evaluation | config check |
| `DormandPrinceIntegrator` | `O(n)` state plus `O(steps)` history | `7` stage evaluations per attempted step plus `O(n)` error norm | config check |
| `ImplicitEulerIntegrator` | `O(n)` state plus `O(n²)` dense Newton system | per step: Newton evaluations, finite-difference Jacobian `O(n)` extra evaluations when analytic callback omitted, `O(n³)` LU per Newton update | config check |

`validate()` is linear in the stored representation unless orthogonality or
residual invariants require a dense scan as noted; `serialize()` and
`deserialize()` are linear in the payload. The Part 39 layers described in the
[Part 39 proposal](../../docs/proposals/39-numeric.md) are implemented in this
folder.
