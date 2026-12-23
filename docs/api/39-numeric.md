# Part 39 — Numeric: matrix containers

**Module:** `ds-app/numeric` · **Source:** `src/numeric/` · **Status:** matrix containers implemented; remaining numeric layers planned

## Scope

The numeric storage layer for Part 39: dense vectors/matrices and strided
views, banded matrices, canonical sparse CSR/CSC matrices with a COO builder,
symmetric matrices (dense and banded lower-triangle storage), structured
matrices (diagonal, permutation, Toeplitz, Hankel, circulant, Vandermonde), and
low-rank factored matrices. Factorizations, FFT plans, polynomials, root
finders, and iterative solvers are not part of this batch and remain documented
in the [Part 39 proposal](../proposals/39-numeric.md).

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

## Implementations and complexity

Definitions: `m = rows`, `n = columns`, `r = rank`, `k` stored band entries,
`b = lowerBandwidth + upperBandwidth + 1`, `nnz` stored sparse entries,
`deg` entries in the queried sparse row/column.

| Structure | Constructor / exposure | Space | `get` | `matvec` | `transpose` | `toDense` |
|-----------|------------------------|-------|-------|----------|-------------|-----------|
| `DenseMatrix` | `rows, columns, values?`; `from`/`fromRows`, `zeros`, `identity`, `diagonal`, `view`, `toArray`, `toRows`, `clone`, `fill` | `mn` | `O(1)` | `O(mn)` | `O(1)` `DenseMatrixView` | `O(mn)` |
| `DenseMatrixView` | `(storage, rows, columns, rowStride?, columnStride?, offset?)` or `DenseMatrix.view(...)` | borrows | `O(1)` | `O(mn)` | `O(1)` view | `O(mn)` |
| `DenseVector` | `(length, values?)`; `fromValues` | `O(n)` | `O(1)` | — | — | `dot` `O(n)`, `norm` `O(n)` |
| `BandedMatrix` | `(rows, columns, lowerBandwidth, upperBandwidth, values?)`; `fromDense`, `tridiagonal` | `O(k)` | `O(1)` | `O(mb)` | `O(k)` | `O(mn + k)` |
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

### Semantics and invariants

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
  at one coordinate.
  `fromDense` keeps entries with `|value| > tolerance` (default `0`).
  `toCSR()`/`toCSC()` preserve the pattern and reorder values; `transpose()`
  flips CSR/CSC and swaps dimensions without changing stored values. The
  serialization tag is `NumericSparseMatrix` (distinct from the teaching
  `SparseMatrix` in `lists`).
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
  with matching column counts. Randomized or SVD rank truncation is a later
  layer.
