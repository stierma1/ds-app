# numeric — matrix data structures

Numeric matrix containers shared by the numeric layer (Part 39). They provide
one `NumericMatrix` contract over five storage families: dense (including
zero-copy views), banded, sparse compressed (CSR/CSC), structured, and
low-rank. Matrix factorizations, FFT plans, polynomials, and solvers are not
part of this batch yet.

```js
import {
  BandedMatrix,
  DenseMatrix,
  LowRankMatrix,
  SparseMatrixBuilder,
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

const lowRank = LowRankMatrix.fromFactorMatrices(
  DenseMatrix.fromRows([[1], [2]]),
  DenseMatrix.fromRows([[3, 4]]),
);
lowRank.toDense();                    // [[3, 4], [6, 8]]
```

## Common contract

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

## Storage layouts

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

## Serialization

Each class has `serialize()` and a static `deserialize(json)` that validates the
type tag, version, fields, and invariants through `parseSerialized` from `core`.
Serialized parameter matrices (`BandedMatrix`, `SparseMatrix`,
`SymmetricMatrix`, structured matrices, `LowRankMatrix`) store only their
parameters; dense matrices and views store row-major values. Malformed or
non-canonical payloads throw `TypeError`/`RangeError`.

## Complexity summary

Let `m = rows`, `n = columns`, `r = rank`, `nnz = stored non-zeros`,
`b = lowerBandwidth + upperBandwidth + 1`, and `k` be the stored band count.

| Structure | Space | `get` | `matvec` | `transpose` | `toDense` |
|-----------|-------|-------|----------|-------------|-----------|
| `DenseMatrix` | `mn` | `O(1)` | `O(mn)` | `O(1)` view | `O(mn)` |
| `DenseMatrixView` | borrows | `O(1)` | `O(mn)` | `O(1)` view | `O(mn)` |
| `BandedMatrix` | `O(k)` | `O(1)` | `O(mb)` | `O(k)` | `O(mn + k)` |
| `SparseMatrix` (CSR/CSC) | `O(m+n+nnz)` | `O(log deg)` | `O(nnz)` | `O(nnz)` | `O(mn + nnz)` |
| `SymmetricMatrix` | `O(n²)` dense or `O(nb)` banded | `O(1)` | `O(n²)` dense / `O(nb)` banded | `O(1)` same object | `O(n²)` |
| Structured (`n` params) | `O(n)` | `O(1)` | `O(n²)` (except diagonal/permutation `O(n)`) | `O(n)` | `O(n²)` |
| `LowRankMatrix` | `O((m+n)r)` | `O(r)` | `O((m+n)r)` | `O((m+n)r)` | `O(mnr)` |

`validate()` is linear in the stored entries (and dense shape for dense views);
`serialize()`/`deserialize()` are linear in the serialized payload. Randomized
algorithms and approximate rank thresholds are outside this container layer.
