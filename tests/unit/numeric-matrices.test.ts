import test from "node:test";
import assert from "node:assert/strict";

import {
  BandedMatrix,
  CirculantMatrix,
  DenseMatrix,
  DenseMatrixView,
  DenseVector,
  DiagonalMatrix,
  HankelMatrix,
  LowRankMatrix,
  PermutationMatrix,
  SparseMatrix,
  SparseMatrixBuilder,
  SymmetricMatrix,
  ToeplitzMatrix,
  VandermondeMatrix,
} from "../../src/numeric/index.ts";
import type { NumericMatrix } from "../../src/numeric/index.ts";

function assertVectorClose(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  tolerance = 1e-12,
): void {
  assert.equal(actual.length, expected.length);
  for (let index = 0; index < actual.length; index++) {
    const a = actual[index] as number;
    const e = expected[index] as number;
    assert.ok(
      Math.abs(a - e) <= tolerance * Math.max(1, Math.abs(e)),
      `index ${index}: ${a} vs ${e}`,
    );
  }
}

function assertMatrixClose(
  actual: NumericMatrix,
  expected: NumericMatrix,
  tolerance = 1e-12,
): void {
  assert.equal(actual.rows, expected.rows);
  assert.equal(actual.columns, expected.columns);
  for (let row = 0; row < expected.rows; row++) {
    for (let column = 0; column < expected.columns; column++) {
      const a = actual.get(row, column);
      const e = expected.get(row, column);
      assert.ok(
        Math.abs(a - e) <= tolerance * Math.max(1, Math.abs(e)),
        `(${row}, ${column}): ${a} vs ${e}`,
      );
    }
  }
}

function denseReference(matrix: NumericMatrix): number[][] {
  const rows: number[][] = [];
  for (let row = 0; row < matrix.rows; row++) {
    const entries: number[] = [];
    for (let column = 0; column < matrix.columns; column++) {
      entries.push(matrix.get(row, column));
    }
    rows.push(entries);
  }
  return rows;
}

test("DenseMatrix construction, access, copies, and basic helpers", () => {
  const matrix = DenseMatrix.fromRows([
    [1, 2, 3],
    [4, 5, 6],
  ]);
  assert.equal(matrix.rows, 2);
  assert.equal(matrix.columns, 3);
  assert.equal(matrix.format, "dense");
  assert.equal(matrix.get(0, 0), 1);
  assert.equal(matrix.get(1, 2), 6);
  assert.deepEqual([...matrix.toArray()], [1, 2, 3, 4, 5, 6]);
  assert.equal(matrix.validate(), true);

  matrix.set(1, 1, 50);
  assert.equal(matrix.get(1, 1), 50);

  const copy = matrix.toDense();
  copy.set(0, 0, 99);
  assert.equal(matrix.get(0, 0), 1);

  const clone = matrix.clone();
  clone.fill(-1);
  assert.equal(clone.get(0, 2), -1);
  assert.equal(matrix.get(0, 2), 3);

  assertMatrixClose(DenseMatrix.zeros(2, 3), DenseMatrix.fromRows([[0, 0, 0], [0, 0, 0]]));
  assertMatrixClose(DenseMatrix.identity(3), DenseMatrix.fromRows([[1, 0, 0], [0, 1, 0], [0, 0, 1]]));
  assertMatrixClose(DenseMatrix.diagonal([2, 5]), DenseMatrix.fromRows([[2, 0], [0, 5]]));

  assert.throws(() => matrix.get(2, 0), RangeError);
  assert.throws(() => matrix.get(0, 3), RangeError);
  assert.throws(() => matrix.get(0.5, 0), TypeError);
  assert.throws(() => matrix.set(0, 0, Number.NaN), TypeError);
  assert.throws(() => new DenseMatrix(2, 2, [1, 2, 3]), RangeError);
  assert.throws(() => DenseMatrix.fromRows([[1, 2], [3]]), RangeError);
  assert.throws(() => DenseMatrix.fromRows([[1, Number.POSITIVE_INFINITY]]), TypeError);
});

test("DenseMatrix matvec and serialization", () => {
  const matrix = DenseMatrix.fromRows([
    [1, 2],
    [3, 4],
    [5, 6],
  ]);
  assertVectorClose(matrix.matvec([2, -1]), [0, 2, 4]);
  const out = new Float64Array(3);
  const returned = matrix.matvec([1, 1], out);
  assert.equal(returned, out);
  assertVectorClose(out, [3, 7, 11]);
  assert.throws(() => matrix.matvec([1]), RangeError);
  assert.throws(() => matrix.matvec([1, Number.NaN]), TypeError);
  assert.throws(() => matrix.matvec([1, 2], new Float64Array(2)), RangeError);

  const roundTripped = DenseMatrix.deserialize(matrix.serialize());
  assertMatrixClose(roundTripped, matrix);
  assert.throws(() => DenseMatrix.deserialize('{"type":"BandedMatrix"}'), TypeError);
});

test("DenseMatrix views share storage and transpose without copying", () => {
  const matrix = DenseMatrix.fromRows([
    [1, 2, 3],
    [4, 5, 6],
  ]);
  const transposed = matrix.transpose();
  assert.ok(transposed instanceof DenseMatrixView);
  assert.equal(transposed.rows, 3);
  assert.equal(transposed.columns, 2);
  assert.equal(transposed.format, "view");
  assert.equal(transposed.get(2, 1), 6);
  transposed.set(1, 0, 40);
  assert.equal(matrix.get(0, 1), 40);

  const view = matrix.view(1, 1, 1, 2);
  assert.equal(view.rows, 1);
  assert.equal(view.columns, 2);
  assertVectorClose([...view.toArray()], [5, 6]);
  view.set(0, 1, 60);
  assert.equal(matrix.get(1, 2), 60);

  const empty = matrix.view(2, 3, 0, 0);
  assert.equal(empty.validate(), true);
  assert.throws(() => matrix.view(0, 0, 3, 1), RangeError);
  assert.throws(() => matrix.view(-1, 0, 1, 1), RangeError);

  const materialized = transposed.toDense();
  assert.deepEqual(denseReference(materialized), denseReference(transposed));
  materialized.set(0, 0, -1);
  assert.equal(matrix.get(0, 0), 1);

  const viewRoundTrip = DenseMatrixView.deserialize(transposed.serialize());
  assert.deepEqual(denseReference(viewRoundTrip), denseReference(transposed));
  assert.equal(viewRoundTrip.validate(), true);

  const raw = new Float64Array([1, 2, 3, 4, 5, 6, 7, 8, 9]);
  const strided = new DenseMatrixView(raw, 2, 2, 3, 1, 0);
  assert.equal(strided.get(1, 1), 5);
  strided.set(0, 0, 10);
  assert.equal(raw[0], 10);
  assert.equal(strided.validate(), true);
  assert.throws(
    () => new DenseMatrixView(new Float64Array(8), 3, 3, 3, 1, 0),
    RangeError,
  );

  raw[0] = Number.NaN;
  assert.equal(typeof strided.validate(), "string");
});

test("DenseVector operations", () => {
  const vector = new DenseVector(3, [3, 4, 0]);
  assert.equal(vector.length, 3);
  assert.equal(vector.get(1), 4);
  vector.set(2, 12);
  assert.equal(vector.get(2), 12);
  assert.equal(vector.norm(), 13);
  assert.equal(vector.dot([1, 2, 0]), 11);
  assert.deepEqual([...vector.toArray()], [3, 4, 12]);
  assert.equal(vector.validate(), true);
  assert.throws(() => vector.get(3), RangeError);
  assert.throws(() => vector.set(0, Number.NaN), TypeError);
  assert.throws(() => vector.dot([1]), RangeError);

  const fromValues = DenseVector.fromValues([1, 2]);
  assert.deepEqual([...fromValues.toArray()], [1, 2]);
  const roundTripped = DenseVector.deserialize(vector.serialize());
  assert.deepEqual([...roundTripped.toArray()], [3, 4, 12]);
});

test("DenseMatrix aliases and matvec output aliasing", () => {
  const matrix = DenseMatrix.from([
    [2, 1],
    [1, 3],
  ]);
  assert.deepEqual(matrix.toRows(), [
    [2, 1],
    [1, 3],
  ]);
  const aliased = new Float64Array([1, 2]);
  const result = matrix.matvec(aliased, aliased);
  assert.equal(result, aliased);
  assertVectorClose(aliased, [4, 7]);
});

test("BandedMatrix stores diagonals and supports rectangular shapes", () => {
  const banded = new BandedMatrix(3, 5, 1, 2);
  banded.set(0, 0, 1);
  banded.set(0, 1, 2);
  banded.set(0, 2, 3);
  banded.set(1, 0, 4);
  banded.set(1, 1, 5);
  banded.set(1, 2, 6);
  banded.set(1, 3, 7);
  banded.set(2, 1, 8);
  banded.set(2, 2, 9);
  banded.set(2, 3, 10);
  banded.set(2, 4, 11);

  const expected = DenseMatrix.fromRows([
    [1, 2, 3, 0, 0],
    [4, 5, 6, 7, 0],
    [0, 8, 9, 10, 11],
  ]);
  assert.equal(banded.format, "banded");
  assert.equal(banded.lowerBandwidth, 1);
  assert.equal(banded.upperBandwidth, 2);
  assert.equal(banded.get(0, 2), 3);
  assert.equal(banded.get(2, 4), 11);
  assert.equal(banded.get(0, 3), 0);
  assert.equal(banded.get(2, 0), 0);
  assertMatrixClose(banded, expected);
  assertMatrixClose(banded.toDense(), expected);
  assertVectorClose(banded.matvec([1, 2, 3, 4, 5]), expected.matvec([1, 2, 3, 4, 5]));
  assert.throws(() => banded.set(0, 4, 1), RangeError);
  banded.set(0, 4, 0);
  assert.throws(() => banded.get(3, 0), RangeError);
  assert.equal(banded.validate(), true);

  const transposed = banded.transpose();
  assert.equal(transposed.rows, 5);
  assert.equal(transposed.columns, 3);
  assert.equal(transposed.lowerBandwidth, 2);
  assert.equal(transposed.upperBandwidth, 1);
  assertMatrixClose(transposed, expected.transpose());

  const serialized = BandedMatrix.deserialize(banded.serialize());
  assertMatrixClose(serialized, expected);
  assert.equal(serialized.validate(), true);
});

test("BandedMatrix tridiagonal, dense conversion, and compact storage", () => {
  const tridiagonal = BandedMatrix.tridiagonal([-1, -1], [2, 2, 2], [-1, -1]);
  const expected = DenseMatrix.fromRows([
    [2, -1, 0],
    [-1, 2, -1],
    [0, -1, 2],
  ]);
  assertMatrixClose(tridiagonal, expected);
  assertVectorClose(tridiagonal.matvec([1, 2, 3]), expected.matvec([1, 2, 3]));
  const payload = JSON.parse(tridiagonal.serialize()) as { values: number[] };
  assert.equal(payload.values.length, 7);
  assert.equal(tridiagonal.validate(), true);

  const dense = DenseMatrix.fromRows([
    [1, 2, 0],
    [3, 4, 5],
    [0, 6, 7],
  ]);
  const converted = BandedMatrix.fromDense(dense, 1, 1);
  assertMatrixClose(converted, dense);
  assert.throws(() => BandedMatrix.fromDense(dense, 1, 0), RangeError);

  const withTiny = new DenseMatrix(2, 2, [1, 2, 1e-12, 3]);
  const tolerant = BandedMatrix.fromDense(withTiny, 0, 1, { tolerance: 1e-9 });
  assert.equal(tolerant.get(1, 0), 0);
  assert.throws(() => BandedMatrix.fromDense(withTiny, 0, 1), RangeError);

  const empty = new BandedMatrix(0, 0, 0, 0);
  assert.equal(empty.validate(), true);
  assert.equal(empty.toDense().rows, 0);
  assert.throws(() => new BandedMatrix(2, 2, 2, 0), RangeError);
});

test("SparseMatrixBuilder builds canonical CSR and CSC matrices", () => {
  const builder = new SparseMatrixBuilder(3, 4);
  builder.add(0, 0, 2);
  builder.add(0, 0, 3);
  builder.add(0, 2, -4);
  builder.add(1, 1, 5);
  builder.add(1, 3, 0);
  builder.add(2, 0, 1);
  builder.add(2, 0, -1);
  builder.add(2, 3, 6);
  assert.equal(builder.size, 8);
  assert.equal(builder.validate(), true);

  const csr = builder.build("csr");
  assert.equal(csr.format, "csr");
  assert.equal(csr.rows, 3);
  assert.equal(csr.columns, 4);
  assert.equal(csr.nnz, 4);
  assert.deepEqual([...csr.indptr], [0, 2, 3, 4]);
  assert.deepEqual([...csr.indices], [0, 2, 1, 3]);
  assert.deepEqual([...csr.values], [5, -4, 5, 6]);
  assert.equal(csr.get(0, 0), 5);
  assert.equal(csr.get(0, 2), -4);
  assert.equal(csr.get(2, 0), 0);
  assert.equal(csr.get(1, 3), 0);
  assert.equal(csr.validate(), true);

  const csc = builder.build("csc");
  assert.equal(csc.format, "csc");
  assert.equal(csc.nnz, 4);
  assert.deepEqual([...csc.indptr], [0, 1, 2, 3, 4]);
  assert.deepEqual([...csc.indices], [0, 1, 0, 2]);
  assert.deepEqual([...csc.values], [5, 5, -4, 6]);
  assert.equal(csc.validate(), true);
  assertMatrixClose(csc.toDense(), csr.toDense());

  const expected = DenseMatrix.fromRows([
    [5, 0, -4, 0],
    [0, 5, 0, 0],
    [0, 0, 0, 6],
  ]);
  assertMatrixClose(csr, expected);
  assertVectorClose(csr.matvec([1, 2, 3, 4]), expected.matvec([1, 2, 3, 4]));
  assertVectorClose(csc.matvec([1, 2, 3, 4]), expected.matvec([1, 2, 3, 4]));

  const out = new Float64Array(3);
  csr.matvec([1, 0, 0, 0], out);
  assertVectorClose(out, [5, 0, 0]);

  const serializer = SparseMatrixBuilder.deserialize(builder.serialize());
  assertMatrixClose(serializer.build("csr"), csr);
  const overwritten = new SparseMatrixBuilder(2, 2)
    .add(0, 0, 1)
    .add(0, 0, 2)
    .set(0, 0, 9);
  assert.equal(overwritten.build().get(0, 0), 9);
  assert.equal(
    SparseMatrix.fromTriplets(2, 2, [[1, 1, 4]]).get(1, 1),
    4,
  );
  builder.clear();
  assert.equal(builder.size, 0);
  assert.equal(builder.build().nnz, 0);
});

test("SparseMatrix conversions, transpose, entries, and construction", () => {
  const csr = SparseMatrix.fromCOO(
    3,
    3,
    [
      { row: 0, column: 1, value: 2 },
      [2, 0, 4],
      { row: 2, column: 2, value: 5 },
    ],
    { format: "csr" },
  );
  const csc = csr.toCSC();
  const back = csc.toCSR();
  assertMatrixClose(back, csr);
  assert.deepEqual([...csc.entries()], [
    { row: 2, column: 0, value: 4 },
    { row: 0, column: 1, value: 2 },
    { row: 2, column: 2, value: 5 },
  ]);
  assert.deepEqual([...csr.entries()], [
    { row: 0, column: 1, value: 2 },
    { row: 2, column: 0, value: 4 },
    { row: 2, column: 2, value: 5 },
  ]);

  const transposed = csr.transpose();
  assert.equal(transposed.format, "csc");
  assert.equal(transposed.rows, 3);
  assert.equal(transposed.columns, 3);
  assertMatrixClose(transposed, csr.toDense().transpose());

  const fromDense = SparseMatrix.fromDense(csr.toDense(), { format: "csc" });
  assertMatrixClose(fromDense, csr);
  const thresholded = SparseMatrix.fromDense(
    new DenseMatrix(2, 2, [1, 1e-8, 2, 0]),
    { tolerance: 1e-6 },
  );
  assert.equal(thresholded.nnz, 2);
  assert.equal(thresholded.get(0, 1), 0);

  const roundTripped = SparseMatrix.deserialize(csr.serialize());
  assertMatrixClose(roundTripped, csr);
  assert.equal(roundTripped.validate(), true);

  const empty = SparseMatrix.fromCOO(0, 0, []);
  assert.equal(empty.nnz, 0);
  assert.equal(empty.validate(), true);
  assert.equal(empty.matvec([]).length, 0);

  assert.throws(
    () => SparseMatrix.fromCSR(2, 2, [0, 2, 2], [1, 0], [1, 2]),
    RangeError,
  );
  assert.throws(
    () => SparseMatrix.fromCSR(2, 2, [0, 1, 1], [0, 0], [1, 2]),
    RangeError,
  );
  assert.throws(
    () => SparseMatrix.fromCSR(2, 2, [0, 1, 1], [2], [1]),
    RangeError,
  );
  assert.throws(
    () => SparseMatrix.fromCSR(2, 2, [0, 1, 1], [0], [0]),
    RangeError,
  );
  assert.throws(
    () => SparseMatrix.fromCSR(2, 2, [0, 1], [0], [1]),
    RangeError,
  );
  assert.throws(() => csr.get(3, 0), RangeError);
  const indptrCopy = csr.indptr;
  indptrCopy[0] = 99;
  assert.equal(csr.indptr[0], 0);
});

test("SymmetricMatrix dense and banded storage", () => {
  const symmetric = new SymmetricMatrix(3);
  symmetric.set(0, 0, 4);
  symmetric.set(1, 0, 1);
  symmetric.set(1, 1, 5);
  symmetric.set(2, 0, 2);
  symmetric.set(2, 1, -1);
  symmetric.set(2, 2, 6);

  const expected = DenseMatrix.fromRows([
    [4, 1, 2],
    [1, 5, -1],
    [2, -1, 6],
  ]);
  assert.equal(symmetric.format, "symmetric");
  assertMatrixClose(symmetric, expected);
  assertMatrixClose(symmetric.toDense(), expected);
  assertVectorClose(symmetric.matvec([1, 2, 3]), expected.matvec([1, 2, 3]));
  assert.equal(symmetric.transpose(), symmetric);
  assert.equal(symmetric.validate(), true);

  const roundTripped = SymmetricMatrix.deserialize(symmetric.serialize());
  assertMatrixClose(roundTripped, expected);
  assert.equal(roundTripped.validate(), true);

  const fromDense = SymmetricMatrix.fromDense(expected);
  assertMatrixClose(fromDense, expected);
  assert.equal(fromDense.storage, "dense");

  const asymmetric = DenseMatrix.fromRows([
    [1, 2],
    [3, 4],
  ]);
  assert.throws(() => SymmetricMatrix.fromDense(asymmetric), RangeError);
  assert.ok(SymmetricMatrix.fromDense(asymmetric, { tolerance: 1 }));

  const banded = SymmetricMatrix.fromDense(expected, {
    storage: "banded",
  });
  assert.equal(banded.storage, "banded");
  assert.equal(banded.bandwidth, 2);
  assertMatrixClose(banded, expected);
  assert.equal(banded.validate(), true);

  const compact = SymmetricMatrix.fromDense(
    DenseMatrix.fromRows([
      [2, 1, 0],
      [1, 3, 0],
      [0, 0, 4],
    ]),
    { storage: "banded", bandwidth: 1 },
  );
  assert.equal(compact.bandwidth, 1);
  assert.equal(compact.get(0, 2), 0);
  assert.equal(compact.get(2, 2), 4);
  assert.throws(() => compact.set(0, 2, 1), RangeError);
  compact.set(0, 2, 0);
  assertMatrixClose(
    SymmetricMatrix.deserialize(compact.serialize()),
    compact,
  );
  assert.equal(compact.validate(), true);

  const empty = new SymmetricMatrix(0);
  assert.equal(empty.validate(), true);
  assert.equal(new SymmetricMatrix(0, { storage: "banded" }).validate(), true);
});

test("DiagonalMatrix and PermutationMatrix", () => {
  const diagonal = new DiagonalMatrix(3, [2, -1, 4]);
  assertMatrixClose(
    diagonal,
    DenseMatrix.fromRows([
      [2, 0, 0],
      [0, -1, 0],
      [0, 0, 4],
    ]),
  );
  assertVectorClose(diagonal.matvec([1, 2, 3]), [2, -2, 12]);
  assert.equal(diagonal.transpose(), diagonal);
  assert.deepEqual([...diagonal.toDiagonal()], [2, -1, 4]);
  assert.throws(() => diagonal.set(0, 1, 1), RangeError);
  diagonal.set(0, 1, 0);
  assert.equal(diagonal.validate(), true);
  assertMatrixClose(
    DiagonalMatrix.deserialize(diagonal.serialize()),
    diagonal,
  );
  assert.equal(DiagonalMatrix.fromValues([5]).get(0, 0), 5);
  assertMatrixClose(new DiagonalMatrix([2, 7]), new DiagonalMatrix(2, [2, 7]));
  assert.equal(new PermutationMatrix(3).get(1, 1), 1);

  const permutation = new PermutationMatrix([2, 0, 1]);
  const densePermutation = DenseMatrix.fromRows([
    [0, 0, 1],
    [1, 0, 0],
    [0, 1, 0],
  ]);
  assertMatrixClose(permutation, densePermutation);
  assertVectorClose(permutation.matvec([10, 20, 30]), [30, 10, 20]);
  assertMatrixClose(permutation.transpose(), densePermutation.transpose());
  assertMatrixClose(
    permutation.inverse().toDense(),
    permutation.transpose().toDense(),
  );
  assert.equal(permutation.sign(), 1);
  assert.equal(new PermutationMatrix([1, 0, 2]).sign(), -1);
  assertMatrixClose(PermutationMatrix.identity(3), DenseMatrix.identity(3));
  assert.equal(permutation.validate(), true);
  assert.deepEqual([...permutation.permutation], [2, 0, 1]);
  assertMatrixClose(
    PermutationMatrix.deserialize(permutation.serialize()),
    permutation,
  );
  assert.throws(() => new PermutationMatrix([1, 1]), RangeError);
  assert.throws(() => new PermutationMatrix([0, 2]), RangeError);
});

test("Toeplitz and Hankel matrices", () => {
  const toeplitz = new ToeplitzMatrix(
    3,
    4,
    [5, 1, 2],
    [5, 3, 4, 6],
  );
  const expectedToeplitz = DenseMatrix.fromRows([
    [5, 3, 4, 6],
    [1, 5, 3, 4],
    [2, 1, 5, 3],
  ]);
  assertMatrixClose(toeplitz, expectedToeplitz);
  assertVectorClose(
    toeplitz.matvec([1, 2, 3, 4]),
    expectedToeplitz.matvec([1, 2, 3, 4]),
  );
  assertMatrixClose(toeplitz.transpose(), expectedToeplitz.transpose());
  assert.equal(toeplitz.validate(), true);
  assertMatrixClose(
    ToeplitzMatrix.deserialize(toeplitz.serialize()),
    toeplitz,
  );
  assert.throws(() => new ToeplitzMatrix(2, 2, [1, 2], [3, 4]), RangeError);
  assert.throws(() => new ToeplitzMatrix(2, 2, [1], [1, 2]), RangeError);
  assertMatrixClose(new ToeplitzMatrix([5, 1, 2], [5, 3, 4, 6]), toeplitz);

  const hankel = new HankelMatrix(2, 3, [1, 2, 3, 4]);
  const expectedHankel = DenseMatrix.fromRows([
    [1, 2, 3],
    [2, 3, 4],
  ]);
  assertMatrixClose(hankel, expectedHankel);
  assertVectorClose(
    hankel.matvec([1, 2, 3]),
    expectedHankel.matvec([1, 2, 3]),
  );
  assertMatrixClose(hankel.transpose(), expectedHankel.transpose());
  assert.equal(hankel.validate(), true);
  assertMatrixClose(HankelMatrix.deserialize(hankel.serialize()), hankel);
  assert.throws(() => new HankelMatrix(2, 3, [1, 2, 3]), RangeError);
});

test("Circulant and Vandermonde matrices", () => {
  const circulant = new CirculantMatrix([1, 2, 3]);
  const expectedCirculant = DenseMatrix.fromRows([
    [1, 3, 2],
    [2, 1, 3],
    [3, 2, 1],
  ]);
  assertMatrixClose(circulant, expectedCirculant);
  assertVectorClose(
    circulant.matvec([1, 2, 3]),
    expectedCirculant.matvec([1, 2, 3]),
  );
  assertMatrixClose(circulant.transpose(), expectedCirculant.transpose());
  assertMatrixClose(CirculantMatrix.fromFirstRow([1, 3, 2]), circulant);
  assert.deepEqual([...circulant.toFirstColumn()], [1, 2, 3]);
  assertMatrixClose(new CirculantMatrix(3, [1, 2, 3]), circulant);
  assert.equal(circulant.validate(), true);
  assertMatrixClose(
    CirculantMatrix.deserialize(circulant.serialize()),
    circulant,
  );

  const vandermonde = new VandermondeMatrix([0, 1, 2]);
  const expectedVandermonde = DenseMatrix.fromRows([
    [1, 0, 0],
    [1, 1, 1],
    [1, 2, 4],
  ]);
  assertMatrixClose(vandermonde, expectedVandermonde);
  assertVectorClose(vandermonde.matvec([1, 2, 3]), [1, 6, 17]);
  assertMatrixClose(
    vandermonde.transpose(),
    expectedVandermonde.transpose(),
  );
  assert.equal(vandermonde.validate(), true);
  assertMatrixClose(
    VandermondeMatrix.deserialize(vandermonde.serialize()),
    vandermonde,
  );
  assert.deepEqual([...vandermonde.toNodes()], [0, 1, 2]);

  const rectangular = new VandermondeMatrix([2, 3], 4);
  assert.equal(rectangular.rows, 2);
  assert.equal(rectangular.columns, 4);
  assert.deepEqual(denseReference(rectangular), [
    [1, 2, 4, 8],
    [1, 3, 9, 27],
  ]);
  assertVectorClose(rectangular.toDense().matvec([1, 1, 1, 1]), [15, 40]);
});

test("LowRankMatrix factors, matvec, transpose, and serialization", () => {
  const u = DenseMatrix.fromRows([
    [1, 2],
    [3, 0],
    [0, 4],
  ]);
  const v = DenseMatrix.fromRows([
    [2, 1],
    [0, 3],
  ]);
  const lowRank = LowRankMatrix.fromFactorMatrices(u, v);
  assertMatrixClose(new LowRankMatrix(u, v), lowRank);
  assertMatrixClose(
    new LowRankMatrix(
      [
        [1, 2],
        [3, 0],
        [0, 4],
      ],
      [
        [2, 1],
        [0, 3],
      ],
    ),
    lowRank,
  );
  const expected = DenseMatrix.zeros(3, 2);
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 2; column++) {
      let sum = 0;
      for (let k = 0; k < 2; k++) {
        sum += u.get(row, k) * v.get(column, k);
      }
      expected.set(row, column, sum);
    }
  }
  assert.equal(lowRank.rank, 2);
  assert.equal(lowRank.format, "low-rank");
  assertMatrixClose(lowRank, expected);
  assertMatrixClose(lowRank.toDense(), expected);
  assertVectorClose(lowRank.matvec([1, 2]), expected.matvec([1, 2]));
  assertMatrixClose(lowRank.transpose(), expected.transpose());
  assert.equal(lowRank.validate(), true);

  const factors = lowRank.toFactors();
  assert.deepEqual([...factors.u], [...u.toArray()]);
  assert.deepEqual([...factors.v], [...v.toArray()]);
  const roundTripped = LowRankMatrix.deserialize(lowRank.serialize());
  assertMatrixClose(roundTripped, expected);
  assert.equal(roundTripped.validate(), true);

  const rankZero = new LowRankMatrix(2, 3, 0, [], []);
  assert.equal(rankZero.get(1, 1), 0);
  assertVectorClose(rankZero.matvec([1, 2, 3]), [0, 0]);
  assert.equal(rankZero.validate(), true);

  assert.throws(
    () => LowRankMatrix.fromFactorMatrices(u, DenseMatrix.zeros(2, 3)),
    RangeError,
  );
  assert.throws(() => new LowRankMatrix(2, 2, 1, [1], [1, 2]), RangeError);
});

test("shared NumericMatrix contract across all families", () => {
  const matrices: NumericMatrix[] = [
    DenseMatrix.fromRows([
      [2, 1],
      [0, 3],
    ]),
    new DenseMatrixView(new Float64Array([2, 1, 0, 3]), 2, 2),
    new BandedMatrix(2, 2, 1, 1, [2, 0, 3, 1]),
    SparseMatrix.fromCOO(2, 2, [
      [0, 0, 2],
      [0, 1, 1],
      [1, 1, 3],
    ]),
    SymmetricMatrix.fromDense(
      DenseMatrix.fromRows([
        [2, 1],
        [1, 3],
      ]),
    ),
    new DiagonalMatrix(2, [2, 3]),
    new PermutationMatrix([1, 0]),
    new ToeplitzMatrix(2, 2, [2, 1], [2, 1]),
    new HankelMatrix(2, 2, [2, 1, 3]),
    new CirculantMatrix([2, 1]),
    new VandermondeMatrix([1, 2], 2),
    new LowRankMatrix(2, 2, 1, [1, 2], [2, 3]),
  ];
  for (const matrix of matrices) {
    assert.equal(matrix.validate(), true);
    const dense = matrix.toDense();
    assertMatrixClose(matrix, dense);
    assertVectorClose(
      matrix.matvec([1, 2]),
      dense.matvec([1, 2]),
    );
    assertMatrixClose(
      matrix.transpose(),
      dense.transpose(),
    );
    const serialized = JSON.parse(matrix.serialize()) as { type: string };
    assert.equal(typeof serialized.type, "string");
  }
});
