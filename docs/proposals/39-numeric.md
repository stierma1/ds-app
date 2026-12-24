# Part 39 — Numeric: matrix, spectral, and numerical data structures

**Status:** implemented — the matrix container layer (dense, banded, sparse
CSR/CSC, structured, and low-rank matrices), reusable decompositions (LU, QR,
Cholesky, SVD, symmetric eigen, real Schur, generalized eigen with SPD `B`),
Krylov subspaces, FFT/spectral plans (arbitrary-length FFT, real FFT,
convolution, DCT, windows, STFT, periodogram/Welch PSD), polynomials, Chebyshev
series, subproduct trees, Sturm sequences, root finders, sparse iterative
solvers (preconditioned CG, restarted GMRES, BiCGSTAB), adaptive quadrature
(Gauss–Legendre/Gauss–Kronrod rules and heap-driven adaptive refinement), and
ODE integrators (fixed RK4, adaptive Dormand–Prince 5(4), implicit Euler with
Newton) are implemented in `ds-app/numeric` · **Proposed module:**
`ds-app/numeric` · **Builds on:** `core`; intended to compose with `graphs`,
`heaps`, `spatial`, `interval-trees`, and `r-trees`

This is a proposed extension beyond the Handbook's 38 structure parts. It is not
a NumPy replacement. The aim is a small, dependency-free set of reusable
numeric containers and derived structures: matrices and sparse/structured
matrix formats, precomputed FFT plans, matrix factorizations, polynomial and
root-finding structures, and a few iterative solvers. Each one should be
justified by more than one use, have an explicit storage layout and accuracy
contract, and compose with the existing library.

The library is already strong in discrete structures: graphs, strings, spatial
indexes, priority queues, and kinetic events. The missing layer is the numeric
kernel those structures need when an application moves from "which points?" to
"what is the least-squares fit through those points?", "what are the
eigenmodes of this graph or mesh?", or "which frequency bins contain the
peaks?". A factorization and an FFT plan are data structures in the same sense
as a suffix array: preprocessing is the expensive part, and the stored result
makes later queries cheap.

## Scope

**In scope for the module**

- Dense, banded, sparse, and structured matrices; vectors and views.
- Dense factorizations and the decompositions that callers actually ask for:
  LU, QR, Cholesky, SVD, symmetric eigendecomposition, Schur, and the
  generalized eigenproblem.
- FFT plans, real FFTs, fast convolution/correlation, windows, DCT, and the
  matrix-producing helpers (STFT, Welch PSD) built on those plans.
- Polynomials, multipoint evaluation/interpolation, root finding, and
  square-free/GCD support.
- Sparse iterative linear solvers, scalar root finders, adaptive quadrature,
  ODE integrators, interpolation, and linear/nonlinear least squares.
- Optional extensions: Krylov subspaces, randomized low-rank approximations,
  Toeplitz/circulant/Vandermonde operators, and matrix functions such as the
  exponential.

**Deliberately out of scope initially**

- An N-dimensional tensor/ndarray type. Matrices are two-dimensional until a
  concrete use requires more.
- Symbolic algebra, arbitrary-precision arithmetic, interval arithmetic, and
  automatic differentiation.
- GPU, WebAssembly, shared-memory parallelism, and out-of-core matrices.
- A full optimization or PDE framework. Solvers such as Levenberg–Marquardt
  and ODE integrators are the useful bridge; a constrained optimization suite
  is not.
- A binary-compatible BLAS/LAPACK API. The public API should describe the task
  ("solve", "least squares", "top-k eigenpairs") rather than mirror low-level
  kernels.

## Common contract

Numeric objects are not generic `Container<T>` instances: a matrix has two
axes and a factorization is a derived object rather than a collection. They
should nevertheless follow the library's existing conventions for validated
construction, typed errors, deterministic behavior, and `validate(): true |
string`. Stable, meaningful representations (matrices, polynomials,
factorizations) should round-trip through JSON; plans can be rebuilt from their
size and options instead of serializing derived tables.

The conventions below need to be fixed once, documented, and used everywhere:

| Convention | Proposed choice |
|------------|-----------------|
| Scalars | IEEE-754 double precision (`number`). `Complex` is a small value type for transforms and roots; hot loops use unboxed arrays internally. |
| Indexing | Zero-based. Matrices are logically row-major; dense views use explicit row and column strides so transposes and submatrices can be zero-copy. |
| Vectors | `Float64Array` or another `ArrayLike<number>`. Hot APIs accept an optional destination array to avoid repeated allocation. |
| Polynomials | Coefficients low degree first: `[c0, c1, c2, ...]`. This matches the trajectory convention already used by `kinetic`. |
| FFT scaling | Forward transform is unnormalized; inverse divides by `n`. A real transform returns the nonnegative-frequency bins (`floor(n / 2) + 1`), with a two-sided option where useful. |
| Residuals | Measured in the 2-norm and reported as `‖b − Ax‖₂ / max(‖b‖₂, 1)`. A small step or a small residual is not by itself a convergence proof; the report says which test passed. |
| Tolerances | Defaults scale with machine epsilon, matrix size, and norm; callers can override them. Any chosen rank/condition threshold is reported with the result. |
| Randomness | Randomized algorithms take an optional seed and use the library's seeded PRNG. Results are reproducible for a given seed. |
| Errors | Shape and domain violations throw immediately. A mathematically singular factorization or an indefinite Cholesky input throws a typed failure; an iteration that has not converged returns a report. Nothing silently regularizes. |

An illustrative common shape (names are provisional):

```ts
interface NumericMatrix {
  readonly rows: number;
  readonly columns: number;
  get(row: number, column: number): number;
  matvec(x: ArrayLike<number>, out?: Float64Array): Float64Array;
  transpose(): NumericMatrix;
  validate(): true | string;
}

interface Factorization {
  solve(b: ArrayLike<number>, out?: Float64Array): Float64Array;
  residual(
    A: NumericMatrix,
    b: ArrayLike<number>,
    x: ArrayLike<number>,
  ): number;
}
```

Iterative algorithms should return a report rather than only a vector:

```ts
type SolveStatus =
  | "converged"
  | "maxIterations"
  | "breakdown"
  | "stagnated";

interface SolveReport<T> {
  readonly value: T;
  readonly status: SolveStatus;
  readonly iterations: number;
  readonly residual: number;
}
```

That distinction matters: a direct factorization that finds a zero pivot is a
structural failure, while an iterative method that has not reached its tolerance
after a budget is an ordinary result the caller may choose to continue or
retry.

## Proposed data structures

### Matrix containers

| Type | Representation | Why it exists |
|------|----------------|---------------|
| `DenseVector`, `DenseMatrix`, `DenseMatrixView` | One contiguous `Float64Array` with explicit strides; a view borrows storage | General dense algebra, least-squares design matrices, spectrogram frames, blocks for cache-friendly multiplication |
| `BandedMatrix` | Lower and upper bandwidths, with diagonals stored contiguously | Tridiagonal/banded finite-difference systems, cubic splines, small-band preconditioners |
| `SparseMatrix` (CSR and CSC), `SparseMatrixBuilder` | Canonical compressed rows or columns; a COO builder that sums duplicate coordinates and drops explicit zeros | Graph Laplacians, finite-element assembly, constraints, PageRank, large least-squares problems |
| `SymmetricMatrix` | One triangle, with dense and banded variants | Cholesky/eigen inputs without storing the redundant half |
| `DiagonalMatrix`, `PermutationMatrix`, `ToeplitzMatrix`, `HankelMatrix`, `CirculantMatrix`, `VandermondeMatrix` | O(n) or O(n log n)-relevant parameters rather than O(n²) entries | Diagonal preconditioning, pivoting, convolution, spectral estimation, multipoint evaluation |
| `LowRankMatrix` | Factors `U` and `V` with `A ≈ U·Vᵀ`, plus the numerical rank | Truncated SVD, randomized low-rank approximation, covariance sketches, model reduction |

The structured matrices are not just conveniences. A circulant matrix is
diagonalized by an FFT; a Toeplitz matrix represents convolution; a Vandermonde
matrix is exactly the map used by multipoint evaluation; and a companion matrix
turns polynomial roots into an eigenvalue problem. They also give the library
small, testable kernels with much better storage than a dense matrix.

The sparse formats should be canonical: sorted indices, no duplicate
coordinates after construction, and a reported `nnz`. Conversion between CSR
and CSC is allowed and should preserve the pattern. Assembly can use a hash map
internally when duplicate `(row, column)` contributions are common, because
the final sort-and-compress step is cheaper than an incremental sorted insert
for every contribution.

### Factorizations and reusable decompositions

A factorization is the central reusable object of the module. It is computed
once and then answers solves and diagnostics without repeating the expensive
work. The source matrix is not retained; the factor records its shape and
enough metadata to check conformability. `validate()` can check the internal
factor invariants (triangularity, orthogonality, ordering, pivots), while
reconstruction tests compare it with the original matrix.

| Object | Preprocessing | Reusable queries | Notes |
|--------|---------------|------------------|-------|
| `LUFactorization` | O(n³) general square matrix, partial pivoting | Solve O(n²), determinant, inverse-by-solve | General nonsymmetric systems. A zero pivot is an explicit singular/rank failure, not a tiny-number heuristic. |
| `CholeskyFactorization` | O(n³), symmetric positive definite | Solve O(n²), log-determinant, solve with many right-hand sides | Half the storage of an LU factor. Throws on a non-positive pivot. |
| `QRFactorization` | O(mn²) | Least squares, rank estimate, apply `Q`/`Qᵀ`, solve | Householder for production; modified Gram–Schmidt for a simple reference. Column pivoting when rank is requested. |
| `SVDFactorization` | O(mn·min(m,n)) | Singular values, left/right singular vectors, rank, condition number, pseudoinverse, least squares, truncated reconstruction | Thin and full forms. This is the reliable route for rank-deficient least squares. |
| `SymmetricEigen` | O(n³) | Eigenvalues/vectors, spectral projectors, positive-definiteness tests | Symmetric inputs only, with an explicit symmetry check. Eigenvectors are orthonormal; ordering is specified. |
| `SchurDecomposition` | O(n³) | Eigenvalues, invariant subspaces, stability tests | Real Schur form; the general fallback for nonsymmetric eigenvalues and the basis for polynomial roots. |
| `GeneralizedEigen` | O(n³) | Solve `A x = λ B x` | Modal/FEM analysis. An SPD `B` can be reduced through Cholesky; general `B` needs a QZ-style method and can come later. |
| `KrylovSubspace` | O(k·nnz) plus orthogonalization | Arnoldi/Lanczos basis, projected matrix, Ritz pairs, GMRES state | Top-k eigenpairs and iterative solves without forming a dense matrix. A restarted plan owns the basis and the restart policy. |

Production choices should favor stable algorithms: Golub–Kahan bidiagonalization
and implicit QR for SVD, with one-sided Jacobi as the small, accurate reference
implementation; Householder QR rather than normal equations; and a balanced
companion matrix before applying Schur. Least squares should be able to choose
QR or SVD and report which was used. Normal equations may be offered as an
explicitly labeled diagnostic, never as the default.

### FFT plans and spectral helpers

`FFTPlan` stores the size, factorization of that size, twiddle tables, and
bit-reversal or digit-reversal permutation. Forward and inverse transforms use
the same plan. Supported sizes should start with powers of two, extend to
mixed radix (2, 3, 5), and handle arbitrary sizes through Bluestein's algorithm,
which reduces a length-`n` transform to a convolution. This makes the common
"my signal is 1000 samples" case work without forcing a power-of-two pad.

- `RealFFTPlan` computes a real input's packed nonnegative-frequency spectrum.
- `ConvolutionPlan` fixes one operand (for example, an FIR kernel, an image
  filter, or a polynomial factor) and reuses its transform for many other
  operands. It also supports correlation and overlap-add/overlap-save for
  streaming use.
- `DCTPlan` covers the cosine transforms used in compression and spectral
  feature extraction.
- Window definitions (`rectangular`, `Hann`, `Hamming`, `Blackman`, `Kaiser`)
  should make the periodic-versus-symmetric choice explicit and report coherent
  gain/energy when normalization matters.
- `ShortTimeFourierTransform` produces a frame-by-frequency result, naturally a
  dense matrix, with the hop size and window recorded alongside it.
  `PowerSpectralDensity` can provide periodogram and Welch averaging on top of
  those frames.

FFT is an algorithm, but the plan is the data structure: callers that process
thousands of equal-sized frames should pay for twiddle generation and input
reordering once. The plan is read-only after construction; results must not
alias its tables.

### Polynomials, root finding, and their auxiliary trees

`Polynomial` stores finite coefficients in ascending degree order, trims
trailing zeros, and defines the zero polynomial explicitly. Operations should
cover evaluation (Horner), derivative, integral, add/subtract, multiply,
division/remainder, GCD, square-free decomposition, and composition. Large
products should switch to FFT-based multiplication; small products should stay
naive. Division and remainder should use a numerically sensible fast path for
large degrees and a simple reference path for small ones.

`ChebyshevSeries` is a separate representation because high-degree power-basis
polynomials are poorly conditioned. It should support conversion to and from
the power basis, evaluation, differentiation, integration, and interpolation at
Chebyshev nodes. Conversion is inherently lossy in floating point; tests should
state the achievable conditioning rather than assuming exact round-trips.

Two auxiliary structures are worth treating as first-class API:

- **`SubproductTree`** for multipoint evaluation and interpolation. A balanced
  product tree of `(x - xᵢ)` factors, combined with remainder trees, gives
  `O(M(n) log n)` evaluation and interpolation, where `M(n)` is polynomial
  multiplication cost. The naive O(n²) path remains the reference.
- **`SturmSequence`** for counting and isolating real roots. It turns the
  square-free part of a polynomial into a sequence whose sign variations answer
  "how many real roots are in this interval?" This is the certified option when
  a user needs every real root rather than a heuristic list.

Root finding should offer several methods, because no single method handles
every case. The proposed menu is:

| Method | Finds | Best use | Limitation |
|--------|-------|----------|------------|
| Stable linear/quadratic formulas | One or two roots, in closed form | Degree ≤ 2 | Near-double roots still lose precision; use the cancellation-free quadratic expression |
| Bisection | One real root in a bracket | Guaranteed fallback when the sign changes | Linear convergence; needs a bracket |
| Brent | One real root in a bracket | Default for a real root when a bracket exists | Still needs a sign change; not an all-roots method |
| Newton / Halley | One root near a guess | Fast polishing after another method | Needs derivatives; can diverge or be badly attracted by multiple roots |
| Secant | One real root near a guess | Derivative-free local iteration | Less reliable than a bracketed method |
| Sturm sequence | All distinct real roots, with isolating intervals | Certified real-root enumeration | Requires square-free handling and repeated evaluations |
| Aberth–Ehrlich | All complex roots simultaneously | Default iterative all-roots method for moderate degree | Needs initial guesses and polishing; repeated roots slow it down |
| Durand–Kerner | All complex roots simultaneously | Small, simple reference implementation | Slower and less robust than Aberth |
| Companion matrix + Schur | All roots as eigenvalues | Robust general fallback, especially when coefficient conditioning is acceptable | O(n³); balancing matters; repeated roots remain sensitive |
| Bairstow | Real quadratic factors | Teaching/reference only | Fragile; its iterative factor extraction can fail on clustered roots |

A useful root result is more than a number:

```ts
interface PolynomialRoot {
  readonly value: Complex;
  readonly multiplicity: number | null;
  readonly residual: number;
}
```

Multiplicity can be known from a square-free decomposition or from a GCD with
the derivative; otherwise it is `null`. Repeated roots are inherently
ill-conditioned under coefficient perturbation, so the API should report them
as clusters when appropriate rather than promise more digits than the input
justifies. A small residual is necessary but describes the backward error; it
is not a promise about the forward error.

The generic coefficient helpers currently in `kinetic/polynomial.ts` — trimming,
degree, evaluation, differentiation, and floating real-root hints — belong in
this module. The exact dyadic sign tests and certificate-time semantics are
kinetic-specific and should stay there. `kinetic` can then import the generic
polynomial code instead of maintaining a second copy. That is an implementation
refactor for a later phase, not an edit made by this proposal.

### Numerical solvers built on the containers

Direct dense solves already live in the factorizations above. The rest of the
"numerical methods" layer is deliberately modest and reuses those objects:

| Layer | Recommended first release | Later additions |
|-------|---------------------------|-----------------|
| Sparse linear systems | Jacobi/diagonal preconditioned CG for SPD, GMRES and BiCGSTAB for general matrices; restart and residual reporting | SSOR/ILU preconditioners, algebraic multigrid, sparse direct factorizations with fill control |
| Scalar nonlinear equations | Bisection, Brent, secant, and Newton with explicit bracket/derivative policies | Broyden and system Newton built on LU/QR |
| Quadrature | Gauss–Legendre rules and adaptive Gauss–Kronrod refinement | Tanh–sinh and specialized oscillatory rules |
| ODEs | Fixed-step RK4, adaptive Dormand–Prince, and implicit Euler with a Newton solver | BDF for stiff systems, dense output, event location |
| Interpolation | Barycentric interpolation, Chebyshev interpolation, and cubic splines | Bivariate interpolation |
| Least squares / optimization | QR-based linear least squares, Gauss–Newton, Levenberg–Marquardt via QR/SVD | L-BFGS and trust-region methods |

Adaptive quadrature is a good example of a data-structure connection: each
interval carries an estimate and an error estimate, and a max-heap (or the
library's binary heap) always refines the worst interval first. GMRES and
Lanczos keep a growing orthonormal basis, so the Krylov subspace is the stored
state rather than a temporary array. Both should expose iteration counts and
termination reasons; neither should report success merely because it ran out
of iterations.

## Suggested uses

These are the kinds of products the module makes possible. They are recipes
that compose numeric pieces with existing parts, not new modules.

| Idea | Numeric pieces | Existing parts | Sketch |
|------|----------------|----------------|--------|
| Audio spectrogram and peak tracking | `RealFFTPlan`, windows, STFT frames, dense magnitude matrices | `BinaryHeap` for top-k bins per frame; `IntervalTree`/segment trees for time-frequency tracks | Detect dominant frequencies, pitch, transients, and noise floors; index detected bands over time for later range queries |
| Spectral graph analysis | Sparse graph Laplacian, Lanczos/symmetric eigen, sparse linear solves | `graphs` adjacency, `sets` for partitions, `heaps` for top-k eigenpairs | Fiedler-vector partitioning, spectral layout, PageRank/heat diffusion, and community detection |
| Vibration and modal analysis | Banded/sparse mass and stiffness matrices, Cholesky, generalized eigen | `hash-tables` (`HashMap`) for summing duplicate matrix entries; `heaps` for sorting modes | Natural frequencies and mode shapes for frames, mesh nodes, and mechanical systems |
| Local geometry and point clouds | SVD, symmetric eigen, linear least squares | `spatial` kd/ball trees, `r-trees`, and the existing geometry applications | PCA frames, normal/plane fitting, local surface quadrics, and rigid alignment from point correspondences |
| Time series and control | QR least squares, FFT spectra, polynomial roots, Cholesky | `core` for deterministic PRNG in tests/simulations | Fit AR models, check stability from polynomial roots, estimate spectra, and run Kalman-filter updates with Cholesky |
| Image and signal filtering | `ConvolutionPlan`, DCT, SVD, low-rank matrices | `succinct` for compact coefficient storage, if quantized data is indexed | Blur and matched filtering via FFT, compression via cosine transforms, and low-rank denoising |
| Physical simulation | Sparse assembly, iterative solvers, ODE integrators, quadrature, spectral derivatives | `heaps` for adaptive refinement queues where applicable | Heat/diffusion on a mesh or graph, finite-element systems, and FFT-based spectral PDE solvers |
| Geometry and robotics | Polynomial root finders, Brent/Newton, Levenberg–Marquardt | `applications/collision` and `applications/graphics` for intersection and curve workloads; `kinetic` for exact event times | Ray–surface intersections, inverse kinematics, camera calibration, and curve/surface fitting |
| Inverse problems and low-rank data | Randomized SVD, CGLS, sparse matrices, FFT/DCT sparsity | `core` PRNG, `hash-tables` for sparse assembly | Compressed sensing, tomographic reconstruction, matrix completion, and approximate PCA |

The common thread is that the numeric object is reused: one factorization for
many right-hand sides, one FFT plan for many frames, one subproduct tree for
many evaluation points, or one Krylov basis for eigenvalues and solves. That is
what keeps this a data-structures module rather than a bag of one-shot
functions.

## Validation, testing, and benchmarks

The library's test style should carry over, with numerical tolerances chosen
from the problem rather than hidden in matchers.

- **Reference implementations:** naive matrix multiply, direct DFT, naive
  polynomial arithmetic, normal-equation least squares, and brute-force root
  products for small cases. Test production paths against them and against
  analytic identities.
- **Structural identities:** FFT round-trips, Parseval's identity, convolution
  versus direct convolution, `PA = LU`, `A = QR`, and `A = LLᵀ`
  reconstruction, orthogonality of `Q`/`U`/`V`, SVD reconstruction and
  singular-value ordering, and eigenvector residuals. Test prime, composite,
  empty, and size-one transform lengths.
- **Difficult inputs:** singular and nearly singular matrices, rank deficiency,
  repeated and clustered roots, high-degree power-basis polynomials, wide
  dynamic range, and ill-conditioned least-squares problems. The test may
  assert an accurate residual and status while acknowledging that forward
  error is limited by conditioning.
- **No false success:** force an iteration cap and check that the report says
  `maxIterations`; corrupt a factorization and check that `validate()` detects
  it; pass a non-SPD matrix to Cholesky and require a typed failure.
- **Determinism:** randomized SVD and randomized Krylov tests use fixed seeds.
  Randomized algorithms should also be tested against fixed, non-random
  references on small inputs.
- **Performance:** benchmark dense multiplication, repeated FFTs with plan
  reuse, sparse matrix-vector multiply, factorization scaling, and allocation
  counts. Report the chosen algorithm and dimensions with each measurement.

## Delivery order and open decisions

A sensible build order is:

1. `Complex`, dense vector/matrix and views, FFT plans (power-of-two,
   mixed-radix, Bluestein), real FFT, DCT, convolution, window and STFT
   helpers, polynomial arithmetic, and low-degree roots. This is already enough
   for audio/spectral applications.
2. LU, QR, Cholesky, SVD, symmetric eigen, Schur, generalized eigen, Sturm and
   companion/Aberth roots, Chebyshev interpolation, and multipoint evaluation.
3. Sparse CSR/CSC, Krylov subspaces, CG/GMRES/BiCGSTAB, adaptive quadrature,
   RK/Dormand–Prince ODE integration, and scalar function root finding.
4. Randomized SVD, structured matrix classes, nonlinear least squares,
   Toeplitz/Hankel fast paths, and matrix functions such as `expm`.

Two decisions are worth making before code starts. First, keep one subpath,
`ds-app/numeric`, with named exports and tree-shaking; split into multiple
subpaths only if bundle measurements show a real problem. Second, make real
matrices the first-class matrix containers and use `Complex` for transform
outputs and roots; a complex matrix container can follow once a concrete use
requires one. A good initial cut is dense + FFT + LU/QR/Cholesky + SVD/eigen +
polynomials/roots. That covers the examples that motivated this proposal
without committing to the full sparse/ODE/optimization tail.
