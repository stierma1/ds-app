import test from "node:test";
import assert from "node:assert/strict";

import { UnsupportedError } from "../../src/core/index.ts";
import {
  BandedMatrix,
  CholeskyFactorization,
  Complex,
  ConvergenceError,
  DenseMatrix,
  GeneralizedEigen,
  LUFactorization,
  NotPositiveDefiniteError,
  NotSymmetricMatrixError,
  QRFactorization,
  SchurDecomposition,
  SingularMatrixError,
  SparseMatrix,
  SVDFactorization,
  SymmetricEigen,
  SymmetricMatrix,
} from "../../src/numeric/index.ts";
import type { NumericMatrix } from "../../src/numeric/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x1_0000_0000 - 0.5;
  };
}

function assertVectorClose(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  tolerance = 1e-9,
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

function assertVectorRelative(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  tolerance = 1e-9,
): void {
  assert.equal(actual.length, expected.length);
  for (let index = 0; index < actual.length; index++) {
    const a = actual[index] as number;
    const e = expected[index] as number;
    const scale = Math.max(Math.abs(a), Math.abs(e), Number.MIN_VALUE);
    assert.ok(
      Math.abs(a - e) <= tolerance * scale || a === e,
      `index ${index}: ${a} vs ${e}`,
    );
  }
}

function assertMatrixClose(
  actual: NumericMatrix,
  expected: NumericMatrix,
  tolerance = 1e-9,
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

function assertMatrixRelative(
  actual: NumericMatrix,
  expected: NumericMatrix,
  tolerance = 1e-9,
): void {
  assert.equal(actual.rows, expected.rows);
  assert.equal(actual.columns, expected.columns);
  for (let row = 0; row < expected.rows; row++) {
    for (let column = 0; column < expected.columns; column++) {
      const a = actual.get(row, column);
      const e = expected.get(row, column);
      const scale = Math.max(Math.abs(a), Math.abs(e), Number.MIN_VALUE);
      assert.ok(
        Math.abs(a - e) <= tolerance * scale || a === e,
        `(${row}, ${column}): ${a} vs ${e}`,
      );
    }
  }
}

function assertComplexClose(
  actual: Complex,
  expected: Complex,
  tolerance = 1e-9,
): void {
  assert.ok(
    actual.sub(expected).abs() <= tolerance * Math.max(1, expected.abs()),
    `${actual.toString()} vs ${expected.toString()}`,
  );
}

function multiply(a: NumericMatrix, b: NumericMatrix): DenseMatrix {
  assert.equal(a.columns, b.rows);
  const values = new Float64Array(a.rows * b.columns);
  for (let row = 0; row < a.rows; row++) {
    for (let column = 0; column < b.columns; column++) {
      let sum = 0;
      for (let middle = 0; middle < a.columns; middle++) {
        sum += a.get(row, middle) * b.get(middle, column);
      }
      values[row * b.columns + column] = sum;
    }
  }
  return new DenseMatrix(a.rows, b.columns, values);
}

function transpose(a: NumericMatrix): DenseMatrix {
  return a.transpose().toDense();
}

function diagonal(values: ArrayLike<number>): DenseMatrix {
  return DenseMatrix.diagonal(values);
}

function identity(size: number): DenseMatrix {
  return DenseMatrix.identity(size);
}

function permuteColumns(a: NumericMatrix, permutation: Int32Array): DenseMatrix {
  const values = new Float64Array(a.rows * a.columns);
  for (let row = 0; row < a.rows; row++) {
    for (let column = 0; column < a.columns; column++) {
      values[row * a.columns + column] = a.get(
        row,
        permutation[column] as number,
      );
    }
  }
  return new DenseMatrix(a.rows, a.columns, values);
}

function assertSerializationRejected(build: () => unknown): void {
  assert.throws(build, (error: unknown) =>
    error instanceof TypeError || error instanceof RangeError,
  );
}

test("edge: empty and zero-dimension decompositions", () => {
  const empty = new DenseMatrix(0, 0);
  const lu = new LUFactorization(empty);
  assert.deepEqual([...lu.solve([])], []);
  assert.equal(lu.determinant(), 1);
  assert.equal(lu.logDeterminant(), 0);
  assert.equal(lu.inverse().rows, 0);
  assert.equal(lu.validate(), true);

  const cholesky = new CholeskyFactorization(empty);
  assert.deepEqual([...cholesky.solve([])], []);
  assert.equal(cholesky.determinant(), 1);
  assert.equal(cholesky.logDeterminant(), 0);
  assert.equal(cholesky.validate(), true);

  const qr = new QRFactorization(empty);
  assert.equal(qr.rank, 0);
  assert.deepEqual([...qr.solve([])], []);
  assert.equal(qr.q().rows, 0);
  assert.equal(qr.r().columns, 0);
  assert.equal(qr.validate(), true);

  const svd = new SVDFactorization(empty);
  assert.deepEqual([...svd.singularValues()], []);
  assert.equal(svd.reconstruct().rows, 0);
  assert.deepEqual([...svd.solve([])], []);
  assert.equal(svd.pseudoinverse().rows, 0);
  assert.equal(svd.rank(), 0);
  assert.equal(svd.conditionNumber(), 1);
  assert.equal(svd.validate(), true);

  const eigen = new SymmetricEigen(empty);
  assert.deepEqual([...eigen.eigenvalues()], []);
  assert.equal(eigen.reconstruct().rows, 0);
  assert.equal(eigen.validate(), true);

  const schur = new SchurDecomposition(empty);
  assert.deepEqual(schur.eigenvalues(), []);
  assert.equal(schur.validate(), true);
  assert.equal(schur.spectralAbscissa(), 0);
  assert.equal(schur.isStable(), false);

  const generalized = new GeneralizedEigen(empty, empty);
  assert.deepEqual(generalized.eigenvalues(), []);
  assert.equal(generalized.eigenvectors().rows, 0);
  assert.equal(generalized.validate(), true);
});

test("edge: zero-dimension rectangular QR and SVD shapes", () => {
  const emptyRows = new DenseMatrix(0, 3);
  const qr0x3 = new QRFactorization(emptyRows);
  assert.equal(qr0x3.rank, 0);
  assert.equal(qr0x3.q().rows, 0);
  assert.equal(qr0x3.r().rows, 0);
  assert.equal(qr0x3.r().columns, 3);
  assert.equal(qr0x3.validate(), true);

  const emptyColumns = new DenseMatrix(3, 0);
  const qr3x0 = new QRFactorization(emptyColumns);
  assert.equal(qr3x0.rank, 0);
  assertMatrixClose(qr3x0.q(), identity(3), 1e-12);
  assert.equal(qr3x0.r().rows, 3);
  assert.equal(qr3x0.r().columns, 0);
  assert.deepEqual([...qr3x0.solve([1, 2, 3])], []);
  assert.equal(qr3x0.validate(), true);

  const svd0x3 = new SVDFactorization(emptyRows);
  assert.deepEqual([...svd0x3.singularValues()], []);
  assert.equal(svd0x3.u().rows, 0);
  assert.equal(svd0x3.u().columns, 0);
  assert.equal(svd0x3.v().rows, 3);
  assert.equal(svd0x3.v().columns, 0);
  assert.equal(svd0x3.reconstruct().rows, 0);
  assert.equal(svd0x3.reconstruct().columns, 3);
  assertVectorClose(svd0x3.solve([]), [0, 0, 0]);
  assert.equal(svd0x3.pseudoinverse().rows, 3);
  assert.equal(svd0x3.pseudoinverse().columns, 0);
  assert.equal(svd0x3.validate(), true);

  const svd0x3Full = new SVDFactorization(emptyRows, { full: true });
  assert.equal(svd0x3Full.u().rows, 0);
  assert.equal(svd0x3Full.u().columns, 0);
  assert.equal(svd0x3Full.v().rows, 3);
  assert.equal(svd0x3Full.v().columns, 3);
  assertMatrixClose(multiply(transpose(svd0x3Full.v()), svd0x3Full.v()), identity(3), 1e-12);
  assert.equal(svd0x3Full.validate(), true);

  const svd3x0 = new SVDFactorization(emptyColumns);
  assert.deepEqual([...svd3x0.singularValues()], []);
  assert.equal(svd3x0.u().rows, 3);
  assert.equal(svd3x0.u().columns, 0);
  assert.equal(svd3x0.v().rows, 0);
  assert.equal(svd3x0.v().columns, 0);
  assert.equal(svd3x0.reconstruct().rows, 3);
  assert.equal(svd3x0.reconstruct().columns, 0);
  assert.deepEqual([...svd3x0.solve([1, 2, 3])], []);
  assert.equal(svd3x0.pseudoinverse().rows, 0);
  assert.equal(svd3x0.pseudoinverse().columns, 3);
  assert.equal(svd3x0.validate(), true);

  const svd3x0Full = new SVDFactorization(emptyColumns, { full: true });
  assert.equal(svd3x0Full.u().rows, 3);
  assert.equal(svd3x0Full.u().columns, 3);
  assertMatrixClose(multiply(transpose(svd3x0Full.u()), svd3x0Full.u()), identity(3), 1e-12);
  assert.equal(svd3x0Full.validate(), true);
});

test("edge: scalar 1x1 and 2x2 corner decompositions", () => {
  assert.throws(() => new LUFactorization([[0]]), SingularMatrixError);
  const luPositive = new LUFactorization([[4]]);
  assertVectorClose(luPositive.solve([8]), [2]);
  assert.equal(luPositive.determinant(), 4);
  assert.equal(luPositive.logDeterminant(), Math.log(4));
  const luNegative = new LUFactorization([[-2]]);
  assertVectorClose(luNegative.solve([4]), [-2]);
  assert.equal(luNegative.determinant(), -2);
  assert.ok(Math.abs(luNegative.logDeterminant() - Math.log(2)) < 1e-12);

  assert.throws(() => new CholeskyFactorization([[0]]), NotPositiveDefiniteError);
  assert.throws(() => new CholeskyFactorization([[-1]]), NotPositiveDefiniteError);
  const cholesky = new CholeskyFactorization([[9]]);
  assertVectorClose(cholesky.solve([18]), [2]);
  assert.equal(cholesky.determinant(), 9);
  assert.ok(Math.abs(cholesky.logDeterminant() - Math.log(9)) < 1e-12);

  const qrZero = new QRFactorization([[0]]);
  assert.equal(qrZero.rank, 0);
  assert.throws(() => qrZero.solve([1]), SingularMatrixError);
  const qr = new QRFactorization([[-2]]);
  assert.equal(qr.determinant(), -2);
  assertVectorClose(qr.solve([4]), [-2]);
  const qrZeroPivot = new QRFactorization([[0]], { columnPivoting: true });
  assert.equal(qrZeroPivot.rank, 0);
  assert.throws(() => qrZeroPivot.solve([1]), SingularMatrixError);

  const svdZero = new SVDFactorization([[0]]);
  assertVectorClose(svdZero.singularValues(), [0]);
  assert.equal(svdZero.rank(), 0);
  assert.equal(svdZero.conditionNumber(), Number.POSITIVE_INFINITY);
  assertVectorClose(svdZero.solve([5]), [0]);
  assertMatrixClose(svdZero.pseudoinverse(), new DenseMatrix(1, 1, [0]));

  const svdNegative = new SVDFactorization([[-3]]);
  assertVectorClose(svdNegative.singularValues(), [3]);
  assertMatrixClose(svdNegative.pseudoinverse(), new DenseMatrix(1, 1, [-1 / 3]), 1e-12);
  assertVectorClose(svdNegative.solve([6]), [-2]);
  assertMatrixClose(svdNegative.reconstruct(), new DenseMatrix(1, 1, [-3]));

  const eigenZero = new SymmetricEigen([[0]]);
  assertVectorClose(eigenZero.eigenvalues(), [0]);
  assert.equal(eigenZero.isPositiveDefinite(), false);
  assert.equal(eigenZero.isPositiveSemidefinite(), true);
  assert.throws(() => eigenZero.solve([1]), SingularMatrixError);
  const eigenNegative = new SymmetricEigen([[-2]]);
  assertVectorClose(eigenNegative.eigenvalues(), [-2]);
  assertVectorClose(eigenNegative.solve([4]), [-2]);
  assert.equal(eigenNegative.determinant(), -2);

  const schurZero = new SchurDecomposition([[0]]);
  assert.equal(schurZero.reconstruct().get(0, 0), 0);
  assertComplexClose(schurZero.eigenvalue(0), new Complex(0, 0));
  const schurNegative = new SchurDecomposition([[-2]]);
  assert.equal(schurNegative.isStable(), true);
  assert.equal(schurNegative.spectralAbscissa(), -2);

  const generalizedZero = new GeneralizedEigen([[0]], [[2]]);
  assertVectorClose(generalizedZero.realEigenvalues(), [0]);
  assert.equal(generalizedZero.kind, "symmetric");
  const generalized = new GeneralizedEigen([[-4]], [[2]]);
  assertVectorClose(generalized.realEigenvalues(), [-2]);
});

test("edge: solve output aliasing, validation, and residuals", () => {
  const a = DenseMatrix.fromRows([
    [4, 1],
    [1, 3],
  ]);
  const b = new Float64Array([5, 4]);

  const lu = new LUFactorization(a);
  const luAlias = new Float64Array([5, 4]);
  assert.equal(lu.solve(luAlias, luAlias), luAlias);
  assertVectorClose(luAlias, [1, 1]);
  assert.throws(() => lu.solve([1]), RangeError);
  assert.throws(() => lu.solve([1, Number.NaN]), TypeError);
  assert.throws(() => lu.solve([1, 2], new Uint8Array(2) as unknown as Float64Array), TypeError);
  assert.throws(() => lu.solve([1, 2], new Float64Array(1)), RangeError);
  assert.throws(() => lu.solveMatrix([[1, 2]]), RangeError);
  assert.throws(() => lu.residual(new DenseMatrix(3, 3), [1, 2], [1, 1]), RangeError);
  assert.throws(() => lu.residual(a, [1, 2], [1]), RangeError);

  const cholesky = new CholeskyFactorization(a);
  const choleskyAlias = new Float64Array([5, 4]);
  cholesky.solve(choleskyAlias, choleskyAlias);
  assertVectorClose(choleskyAlias, [1, 1]);
  assert.throws(() => cholesky.solve([1, Number.POSITIVE_INFINITY]), TypeError);
  assert.throws(() => cholesky.solveMatrix([[1], [2], [3]]), RangeError);
  assert.throws(() => cholesky.residual(new DenseMatrix(1, 1), [1, 2], [1, 1]), RangeError);

  const tall = DenseMatrix.fromRows([
    [1, 0],
    [0, 1],
    [1, 1],
  ]);
  const qr = new QRFactorization(tall);
  const qrOut = new Float64Array(2);
  assert.equal(qr.solve(new Float64Array([2, 3, 5]), qrOut), qrOut);
  assertVectorClose(qrOut, [2, 3]);
  const squareQr = new QRFactorization([
    [4, 1],
    [1, 3],
  ]);
  const qrAlias = new Float64Array([5, 4]);
  assert.equal(squareQr.solve(qrAlias, qrAlias), qrAlias);
  assertVectorClose(qrAlias, [1, 1]);
  assert.throws(() => qr.solve([1, 2]), RangeError);
  assert.throws(() => qr.solve([1, 2, Number.NaN]), TypeError);
  assert.throws(() => qr.solve([1, 2, 3], new Float64Array(3)), RangeError);
  assert.throws(() => qr.applyQ([1, 2]), RangeError);
  assert.throws(() => qr.applyQt(new Float64Array([1, 2, 3]), new Float64Array(2)), RangeError);
  assert.throws(() => qr.applyQMatrix([[1, 2]]), RangeError);
  assert.throws(() => qr.residual(new DenseMatrix(2, 2), [1, 2, 3], [1, 1]), RangeError);

  const svd = new SVDFactorization(a);
  const svdAlias = new Float64Array([5, 4]);
  svd.solve(svdAlias, svdAlias);
  assertVectorClose(svdAlias, [1, 1]);
  assert.throws(() => svd.solve([1]), RangeError);
  assert.throws(() => svd.solve([1, 2], new Float64Array(3)), RangeError);
  assert.throws(() => svd.residual(new DenseMatrix(3, 3), [1, 2], [1, 1]), RangeError);

  const eigen = new SymmetricEigen(a);
  const eigenAlias = new Float64Array([5, 4]);
  eigen.solve(eigenAlias, eigenAlias);
  assertVectorClose(eigenAlias, [1, 1]);
  assert.throws(() => eigen.solve([1]), RangeError);
  assert.throws(() => eigen.solve([1, 2], new Float64Array(1)), RangeError);
  assert.throws(() => eigen.residual(new DenseMatrix(1, 1), [1, 2], [1, 1]), RangeError);

  assertVectorClose(lu.solve(b), [1, 1]);
});

test("edge: option validation and invalid matrix shapes", () => {
  const square = [[1, 0], [0, 1]];
  assert.throws(() => LUFactorization.fromMatrix(square, { tolerance: -1 }), RangeError);
  assert.throws(() => LUFactorization.fromMatrix(square, { tolerance: Number.NaN }), TypeError);
  assert.throws(() => LUFactorization.fromMatrix(square, { tolerance: "1" as unknown as number }), TypeError);
  assert.throws(() => CholeskyFactorization.fromMatrix(square, { symmetryTolerance: -1 }), RangeError);
  assert.throws(() => CholeskyFactorization.fromMatrix(square, { symmetryTolerance: Number.NaN }), TypeError);
  assert.throws(() => CholeskyFactorization.fromMatrix(square, { tolerance: -1 }), RangeError);
  assert.throws(() => QRFactorization.fromMatrix(square, { columnPivoting: "yes" as unknown as boolean }), TypeError);
  assert.throws(() => QRFactorization.fromMatrix(square, { rankTolerance: -1 }), RangeError);
  assert.throws(() => QRFactorization.fromMatrix(square, { rankTolerance: Number.NaN }), TypeError);
  assert.throws(() => SVDFactorization.fromMatrix(square, { full: 1 as unknown as boolean }), TypeError);
  assert.throws(() => SVDFactorization.fromMatrix(square, { tolerance: -1 }), RangeError);
  assert.throws(() => SVDFactorization.fromMatrix(square, { tolerance: Number.NaN }), TypeError);
  assert.throws(() => SVDFactorization.fromMatrix(square, { maxSweeps: 0 }), RangeError);
  assert.throws(() => SVDFactorization.fromMatrix(square, { maxSweeps: 1.5 }), TypeError);
  assert.throws(() => SVDFactorization.fromMatrix(square, { rankTolerance: -1 }), RangeError);
  assert.throws(() => SymmetricEigen.fromMatrix(square, { order: "up" as unknown as "ascending" }), TypeError);
  assert.throws(() => SymmetricEigen.fromMatrix(square, { tolerance: -1 }), RangeError);
  assert.throws(() => SymmetricEigen.fromMatrix(square, { maxSweeps: 0 }), RangeError);
  assert.throws(() => SymmetricEigen.fromMatrix(square, { maxSweeps: 1.2 }), TypeError);
  assert.throws(() => SymmetricEigen.fromMatrix(square, { symmetryTolerance: -1 }), RangeError);
  assert.throws(() => SchurDecomposition.fromMatrix(square, { maxIterations: 0 }), RangeError);
  assert.throws(() => SchurDecomposition.fromMatrix(square, { maxIterations: 1.5 }), TypeError);
  assert.throws(() => SchurDecomposition.fromMatrix(square, { maxIterations: Number.NaN }), TypeError);
  assert.throws(
    () => GeneralizedEigen.fromMatrices(square, square, { order: "down" as unknown as "ascending" }),
    TypeError,
  );
  assert.throws(() => GeneralizedEigen.fromMatrices(square, square, { maxIterations: 0 }), RangeError);
  assert.throws(() => GeneralizedEigen.fromMatrices(square, square, { maxIterations: 1.2 }), TypeError);
  assert.throws(() => GeneralizedEigen.fromMatrices(square, square, { tolerance: -1 }), RangeError);
  assert.throws(() => GeneralizedEigen.fromMatrices(square, square, { symmetryTolerance: -1 }), RangeError);

  const rectangular = new DenseMatrix(2, 3);
  assert.throws(() => new LUFactorization(rectangular), RangeError);
  assert.throws(() => new CholeskyFactorization(rectangular), RangeError);
  assert.throws(() => new SymmetricEigen(rectangular), RangeError);
  assert.throws(() => new SchurDecomposition(rectangular), RangeError);
  assert.throws(() => new GeneralizedEigen(rectangular, rectangular), RangeError);
  assert.throws(() => new GeneralizedEigen(identity(2), identity(3)), RangeError);

  const withNaN = [
    [1, Number.NaN],
    [0, 1],
  ];
  for (const build of [
    () => new LUFactorization(withNaN),
    () => new CholeskyFactorization(withNaN),
    () => new QRFactorization(withNaN),
    () => new SVDFactorization(withNaN),
    () => new SymmetricEigen(withNaN),
    () => new SchurDecomposition(withNaN),
    () => new GeneralizedEigen(withNaN, identity(2)),
    () => new GeneralizedEigen(identity(2), withNaN),
  ]) {
    assert.throws(build, TypeError);
  }
  assert.throws(() => new LUFactorization([[1, 2], [3]]), RangeError);
  assert.throws(() => new SVDFactorization([[1, 2], [3]]), RangeError);
  assert.throws(() => new SchurDecomposition([[1, 2], [3]]), RangeError);
});

test("edge: LU pivoting, parity, tolerance, and scale extremes", () => {
  const swap = new LUFactorization([
    [0, 1],
    [1, 0],
  ]);
  assert.equal(swap.sign, -1);
  assert.equal(swap.determinant(), -1);
  assertVectorClose(swap.solve([3, 5]), [5, 3]);
  assertMatrixClose(
    multiply(swap.lower(), swap.upper()),
    swap.permuted([[0, 1], [1, 0]]),
    1e-12,
  );

  const reversal = new LUFactorization([
    [0, 0, 1],
    [0, 1, 0],
    [1, 0, 0],
  ]);
  assert.equal(reversal.sign, -1);
  assert.equal(reversal.determinant(), -1);
  assertVectorClose(reversal.solve([1, 2, 3]), [3, 2, 1]);
  assert.deepEqual([...reversal.permutation()], [2, 1, 0]);

  assert.throws(
    () =>
      new LUFactorization([
        [1, 2, 3],
        [2, 4, 6],
        [1, 1, 1],
      ]),
    SingularMatrixError,
  );
  assert.throws(
    () =>
      new LUFactorization([
        [0, 0],
        [0, 0],
      ]),
    SingularMatrixError,
  );
  assert.throws(
    () =>
      new LUFactorization([
        [1, 0],
        [2, 0],
      ]),
    SingularMatrixError,
  );

  const tinyPivot = [
    [1e-8, 0],
    [0, 1],
  ];
  assert.throws(
    () => new LUFactorization(tinyPivot, { tolerance: 1e-7 }),
    SingularMatrixError,
  );
  assert.equal(new LUFactorization(tinyPivot, { tolerance: 1e-9 }).size, 2);
  assertVectorClose(
    new LUFactorization(tinyPivot, { tolerance: 1e-9 }).solve([1e-8, 2]),
    [1, 2],
    1e-9,
  );

  const negative = new LUFactorization([
    [-2, 1],
    [0, 3],
  ]);
  assert.equal(negative.determinant(), -6);
  assert.ok(Math.abs(negative.logDeterminant() - Math.log(6)) < 1e-12);
  assertVectorClose(negative.solve([-3, 3]), [2, 1]);

  const scaled = new LUFactorization([
    [1e-200, 0],
    [0, 1e-200],
  ]);
  assertVectorRelative(scaled.solve([1e-200, 2e-200]), [1, 2], 1e-12);
  const large = new LUFactorization([
    [1e200, 0],
    [0, 1e200],
  ]);
  assertVectorRelative(large.solve([1e200, 2e200]), [1, 2], 1e-12);

  const nearSingular = new LUFactorization([
    [1, 1],
    [1, 1 + 1e-12],
  ]);
  assertVectorClose(nearSingular.solve([2, 2]), [2, 0], 1e-3);
});

test("edge: Cholesky symmetry tolerance, definiteness, and scale boundaries", () => {
  const nearSymmetric = [
    [2, 1],
    [1 + 1e-15, 2],
  ];
  assert.equal(new CholeskyFactorization(nearSymmetric).validate(), true);
  assert.throws(
    () => new CholeskyFactorization(nearSymmetric, { symmetryTolerance: 0 }),
    NotSymmetricMatrixError,
  );
  assert.throws(
    () =>
      new CholeskyFactorization(
        [
          [2, 1],
          [3, 2],
        ],
        { symmetryTolerance: 1 },
      ),
    NotSymmetricMatrixError,
  );

  assert.throws(
    () =>
      new CholeskyFactorization(
        [
          [1, 1],
          [1, 1],
        ],
      ),
    NotPositiveDefiniteError,
  );
  assert.throws(
    () =>
      new CholeskyFactorization(
        [
          [1, 2],
          [2, 1],
        ],
      ),
    NotPositiveDefiniteError,
  );
  assert.throws(
    () =>
      new CholeskyFactorization(
        [
          [0, 0],
          [0, 0],
        ],
      ),
    NotPositiveDefiniteError,
  );
  assert.throws(
    () =>
      new CholeskyFactorization(
        [
          [1, 0],
          [0, 2],
        ],
        { tolerance: 1 },
      ),
    NotPositiveDefiniteError,
  );
  assert.equal(
    new CholeskyFactorization(
      [
        [1, 0],
        [0, 2],
      ],
      { tolerance: 0.5 },
    ).validate(),
    true,
  );

  const tiny = new CholeskyFactorization(
    [
      [2e-200, 1e-200],
      [1e-200, 2e-200],
    ],
    { symmetryTolerance: 1e-201 },
  );
  assert.equal(tiny.validate(), true);
  assertMatrixRelative(
    multiply(tiny.lower(), transpose(tiny.lower())),
    new DenseMatrix(2, 2, [2e-200, 1e-200, 1e-200, 2e-200]),
    1e-10,
  );
  assertVectorRelative(
    tiny.solve([2e-200, 2e-200]),
    [2 / 3, 2 / 3],
    1e-10,
  );

  const large = new CholeskyFactorization([
    [2e200, 0],
    [0, 3e200],
  ]);
  assertVectorRelative(large.solve([2e200, 6e200]), [1, 2], 1e-12);
  assert.ok(Number.isFinite(large.logDeterminant()));
  assert.ok(
    Math.abs(large.logDeterminant() - (Math.log(6) + 400 * Math.log(10))) <
      1e-12,
  );

  const symmetricInput = SymmetricMatrix.fromDense(
    DenseMatrix.fromRows([
      [4, 1],
      [1, 3],
    ]),
  );
  const fromSymmetric = new CholeskyFactorization(symmetricInput);
  assertVectorClose(fromSymmetric.solve([5, 4]), [1, 1]);
});

test("edge: QR rank thresholds, pivoted reconstruction, wide shapes, and scales", () => {
  const zero = new QRFactorization(new DenseMatrix(2, 2));
  assert.equal(zero.rank, 0);
  assert.equal(zero.rankEstimate(0), 0);
  assert.throws(() => zero.solve([1, 2]), SingularMatrixError);
  assert.equal(zero.determinant(), 0);
  assertMatrixClose(multiply(zero.q(), zero.r()), new DenseMatrix(2, 2), 1e-12);
  const zeroPivoted = new QRFactorization(new DenseMatrix(2, 2), {
    columnPivoting: true,
  });
  assert.equal(zeroPivoted.rank, 0);
  assert.deepEqual([...zeroPivoted.permutation()], [0, 1]);

  const nearRank = new QRFactorization([
    [1, 0],
    [0, 1e-12],
  ]);
  assert.equal(nearRank.rank, 2);
  assert.equal(nearRank.rankEstimate(1e-11), 1);
  assertVectorClose(nearRank.solve([1, 1e-12]), [1, 1], 1e-9);
  const relaxedRank = new QRFactorization(
    [
      [1, 0],
      [0, 1e-12],
    ],
    { rankTolerance: 1e-11 },
  );
  assert.equal(relaxedRank.rank, 1);
  assert.throws(() => relaxedRank.solve([1, 1]), SingularMatrixError);

  const pivotedMatrix = DenseMatrix.fromRows([
    [0, 2],
    [3, 4],
  ]);
  const pivoted = new QRFactorization(pivotedMatrix, {
    columnPivoting: true,
  });
  const permuted = permuteColumns(pivotedMatrix, pivoted.permutation());
  assertMatrixClose(multiply(pivoted.q(), pivoted.r()), permuted, 1e-12);
  assertVectorClose(pivoted.solve([4, 11]), [1, 2]);
  assert.ok(Math.abs(pivoted.determinant() + 6) < 1e-10);

  const wide = DenseMatrix.fromRows([
    [1, 2, 3, 4, 5],
    [2, 0, 1, 3, 2],
    [1, 1, 1, 1, 1],
  ]);
  const wideQr = new QRFactorization(wide, { columnPivoting: true });
  assertMatrixClose(
    multiply(wideQr.q(), wideQr.r()),
    permuteColumns(wide, wideQr.permutation()),
    1e-10,
  );
  assert.equal(wideQr.thinQ().rows, 3);
  assert.equal(wideQr.thinQ().columns, 3);
  assert.equal(wideQr.thinR().rows, 3);
  assert.equal(wideQr.thinR().columns, 5);
  assert.throws(() => wideQr.solve([1, 2, 3]), RangeError);
  assert.throws(() => wideQr.solveMatrix([[1], [2], [3]]), RangeError);
  assert.throws(() => wideQr.determinant(), RangeError);
  assert.equal(wideQr.validate(), true);

  const tiny = DenseMatrix.fromRows([
    [1e-200, 2e-200],
    [3e-200, 4e-200],
  ]);
  const tinyQr = new QRFactorization(tiny);
  assert.equal(tinyQr.rank, 2);
  assertMatrixRelative(multiply(tinyQr.q(), tinyQr.r()), tiny, 1e-10);
  assert.equal(tinyQr.validate(), true);

  const huge = DenseMatrix.fromRows([
    [1e200, 2e200],
    [3e200, 4e200],
  ]);
  const hugeQr = new QRFactorization(huge);
  assert.equal(hugeQr.rank, 2);
  assertMatrixRelative(multiply(hugeQr.q(), hugeQr.r()), huge, 1e-10);
  assert.equal(hugeQr.validate(), true);

  const vector = new Float64Array([1, -2, 3]);
  const alias = new Float64Array([1, -2, 3]);
  assert.equal(wideQr.applyQ(alias, alias), alias);
  assertVectorClose(wideQr.applyQt(wideQr.applyQ(vector)), vector, 1e-10);
  assert.throws(() => wideQr.applyQ([1, Number.NaN, 3]), TypeError);
  assert.throws(
    () => wideQr.applyQ([1, 2, 3], new Uint8Array(3) as unknown as Float64Array),
    TypeError,
  );
  assert.throws(() => wideQr.applyQ([1, 2, 3], new Float64Array(2)), RangeError);
  assert.equal(wideQr.applyQMatrix(new DenseMatrix(3, 0)).columns, 0);
});

test("edge: SVD repeated, zero, rank-deficient, truncated, and extreme cases", () => {
  const repeated = new SVDFactorization(
    DenseMatrix.fromRows([
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ]),
  );
  assertVectorClose(repeated.singularValues(), [1, 1, 1]);
  assert.equal(repeated.rank(), 3);
  assert.ok(Math.abs(repeated.conditionNumber() - 1) < 1e-12);
  assertMatrixClose(repeated.reconstruct(), identity(3), 1e-12);
  assertMatrixClose(repeated.pseudoinverse(), identity(3), 1e-12);

  const negative = new SVDFactorization(
    DenseMatrix.fromRows([
      [-2, 0],
      [0, -2],
    ]),
  );
  assertVectorClose(negative.singularValues(), [2, 2]);
  assertMatrixClose(
    negative.pseudoinverse(),
    DenseMatrix.fromRows([
      [-0.5, 0],
      [0, -0.5],
    ]),
    1e-12,
  );
  assertVectorClose(negative.solve([2, 4]), [-1, -2]);

  const underdetermined = new SVDFactorization([[1, 1]]);
  assertVectorClose(underdetermined.solve([2]), [1, 1], 1e-10);
  assertMatrixClose(
    underdetermined.reconstruct(0),
    new DenseMatrix(1, 2),
    1e-12,
  );
  assert.throws(() => underdetermined.reconstruct(-1), RangeError);
  assert.throws(() => underdetermined.reconstruct(1.5), TypeError);
  assert.throws(() => underdetermined.reconstruct(2), RangeError);

  const rankDeficient = new SVDFactorization(
    DenseMatrix.fromRows([
      [1, 0, 0],
      [0, 0, 0],
    ]),
  );
  assertVectorClose(rankDeficient.singularValues(), [1, 0]);
  assert.equal(rankDeficient.rank(), 1);
  assertVectorClose(rankDeficient.solve([2, 0]), [2, 0, 0]);
  assert.throws(() => rankDeficient.reconstruct(3), RangeError);

  const nearRank = new SVDFactorization(
    DenseMatrix.fromRows([
      [1, 0],
      [0, 1e-15],
    ]),
  );
  assert.equal(nearRank.rank(), 2);
  assert.equal(nearRank.rank(1e-14), 1);
  const tightened = new SVDFactorization(
    DenseMatrix.fromRows([
      [1, 0],
      [0, 1e-15],
    ]),
    { rankTolerance: 1e-14 },
  );
  assert.equal(tightened.rank(), 1);
  assert.equal(tightened.reconstruct(1).get(1, 1), 0);

  const zero = new SVDFactorization(new DenseMatrix(3, 2));
  assertVectorClose(zero.singularValues(), [0, 0]);
  assert.equal(zero.rank(), 0);
  assert.equal(zero.conditionNumber(), Number.POSITIVE_INFINITY);
  assertVectorClose(zero.solve([1, 2, 3]), [0, 0]);
  assertMatrixClose(zero.pseudoinverse(), new DenseMatrix(2, 3), 1e-12);
  assert.equal(new SVDFactorization(new DenseMatrix(3, 2), { full: true }).validate(), true);

  const tallMatrix = DenseMatrix.fromRows([
    [1, 2],
    [3, 4],
    [5, 6],
    [7, 8],
    [9, 10],
  ]);
  const tallFull = new SVDFactorization(tallMatrix, { full: true });
  assert.equal(tallFull.u().rows, 5);
  assert.equal(tallFull.u().columns, 5);
  assert.equal(tallFull.v().columns, 2);
  assertMatrixClose(multiply(transpose(tallFull.u()), tallFull.u()), identity(5), 1e-8);
  assertMatrixRelative(tallFull.reconstruct(), tallMatrix, 1e-8);
  assert.equal(tallFull.validate(), true);

  const wideFull = new SVDFactorization(
    DenseMatrix.fromRows([
      [1, 2, 3, 4, 5],
      [6, 7, 8, 9, 10],
    ]),
    { full: true },
  );
  assert.equal(wideFull.u().columns, 2);
  assert.equal(wideFull.v().rows, 5);
  assert.equal(wideFull.v().columns, 5);
  assertMatrixClose(multiply(transpose(wideFull.v()), wideFull.v()), identity(5), 1e-8);
  assert.equal(wideFull.validate(), true);

  const tiny = new SVDFactorization(
    DenseMatrix.fromRows([
      [1e-200, 2e-200],
      [3e-200, 4e-200],
    ]),
  );
  assertVectorRelative(tiny.singularValues(), [
    5.464985704219043e-200,
    3.659661906262575e-201,
  ], 1e-9);
  assertMatrixRelative(tiny.reconstruct(), new DenseMatrix(2, 2, [1e-200, 2e-200, 3e-200, 4e-200]), 1e-10);
  assert.equal(tiny.validate(), true);

  const huge = new SVDFactorization(
    DenseMatrix.fromRows([
      [1e200, 2e200],
      [3e200, 4e200],
    ]),
  );
  assertVectorRelative(huge.singularValues(), [
    5.464985704219043e200,
    3.659661906262575e199,
  ], 1e-9);
  assert.ok(huge.singularValues()[0] > huge.singularValues()[1]);
  assertMatrixRelative(huge.reconstruct(), new DenseMatrix(2, 2, [1e200, 2e200, 3e200, 4e200]), 1e-10);
  assert.equal(huge.validate(), true);

  const factors = new SVDFactorization(
    DenseMatrix.fromRows([
      [1, 2],
      [3, 4],
    ]),
  );
  const u = factors.u().toArray();
  const v = factors.v().toArray();
  const rebuilt = SVDFactorization.fromFactors(
    2,
    2,
    factors.singularValues(),
    u,
    v,
  );
  assertMatrixClose(rebuilt.reconstruct(), factors.reconstruct(), 1e-12);
  assert.throws(
    () => SVDFactorization.fromFactors(2, 2, [1, 2], u, v),
    TypeError,
  );
  assert.throws(
    () => SVDFactorization.fromFactors(2, 2, [1, 2, 3], u, v),
    TypeError,
  );
  assert.throws(
    () => SVDFactorization.fromFactors(2, 2, [1, 2], new Float64Array(4), v),
    TypeError,
  );
});

test("edge: SymmetricEigen repeated eigenvalues, projectors, and singular/indefinite solves", () => {
  const repeated = new SymmetricEigen(
    DenseMatrix.fromRows([
      [2, 1, 1],
      [1, 2, 1],
      [1, 1, 2],
    ]),
  );
  assertVectorClose(repeated.eigenvalues(), [1, 1, 4], 1e-10);
  assert.equal(repeated.validate(), true);
  const projectOne = repeated.spectralProjectorForValue(1, 1e-8);
  const projectFour = repeated.spectralProjectorForValue(4, 1e-8);
  assertMatrixClose(multiply(projectOne, projectOne), projectOne, 1e-9);
  assertMatrixClose(
    multiply(projectOne, projectFour),
    new DenseMatrix(3, 3),
    1e-9,
  );
  assertMatrixClose(
    DenseMatrix.fromRows(projectOne.toRows().map((row, rowIndex) =>
      row.map((value, columnIndex) =>
        value + projectFour.get(rowIndex, columnIndex),
      ),
    )),
    identity(3),
    1e-9,
  );
  let trace = 0;
  for (let index = 0; index < 3; index++) {
    trace += projectOne.get(index, index);
  }
  assert.ok(Math.abs(trace - 2) < 1e-9);
  assertMatrixClose(
    repeated.spectralProjectorForValue(7, 1e-8),
    new DenseMatrix(3, 3),
    1e-9,
  );

  const descending = new SymmetricEigen(
    DenseMatrix.fromRows([
      [2, 1, 1],
      [1, 2, 1],
      [1, 1, 2],
    ]),
    { order: "descending" },
  );
  assertVectorClose(descending.eigenvalues(), [4, 1, 1], 1e-10);
  assertMatrixClose(descending.reconstruct(), repeated.reconstruct(), 1e-10);
  const roundTrip = SymmetricEigen.deserialize(descending.serialize());
  assertVectorClose(roundTrip.eigenvalues(), [4, 1, 1], 1e-10);
  assert.equal(roundTrip.order, "descending");

  const zero = new SymmetricEigen(new DenseMatrix(3, 3));
  assertVectorClose(zero.eigenvalues(), [0, 0, 0]);
  assert.equal(zero.isPositiveDefinite(), false);
  assert.equal(zero.isPositiveSemidefinite(), true);
  assert.equal(zero.determinant(), 0);
  assert.throws(() => zero.solve([1, 2, 3]), SingularMatrixError);
  const zeroProjector = zero.spectralProjectorForValue(0, 0);
  assertMatrixClose(zeroProjector, identity(3), 1e-10);

  const indefinite = new SymmetricEigen(
    DenseMatrix.fromRows([
      [2, 0],
      [0, -1],
    ]),
  );
  assert.equal(indefinite.isPositiveDefinite(), false);
  assert.equal(indefinite.isPositiveSemidefinite(), false);
  assert.equal(indefinite.determinant(), -2);
  assertVectorClose(indefinite.solve([4, 3]), [2, -3]);
  assert.equal(indefinite.validate(), true);

  const boundary = new SymmetricEigen(
    DenseMatrix.fromRows([
      [0, 0],
      [0, -1e-12],
    ]),
  );
  assert.equal(boundary.isPositiveSemidefinite(1e-9), true);
  assert.equal(boundary.isPositiveSemidefinite(), false);
  assert.equal(boundary.isPositiveDefinite(1e-9), false);

  const near = [
    [2, 1],
    [1 + 1e-15, 2],
  ];
  assert.equal(new SymmetricEigen(near).validate(), true);
  assert.throws(
    () => new SymmetricEigen(near, { symmetryTolerance: 0 }),
    NotSymmetricMatrixError,
  );

  const tiny = new SymmetricEigen(
    DenseMatrix.fromRows([
      [2e-200, 1e-200],
      [1e-200, 2e-200],
    ]),
  );
  assertVectorRelative(tiny.eigenvalues(), [1e-200, 3e-200], 1e-9);
  assertMatrixRelative(
    tiny.reconstruct(),
    new DenseMatrix(2, 2, [2e-200, 1e-200, 1e-200, 2e-200]),
    1e-10,
  );
  const large = new SymmetricEigen(
    DenseMatrix.fromRows([
      [2e200, 1e200],
      [1e200, 2e200],
    ]),
  );
  assertVectorRelative(large.eigenvalues(), [1e200, 3e200], 1e-9);
  assertMatrixRelative(
    large.reconstruct(),
    new DenseMatrix(2, 2, [2e200, 1e200, 1e200, 2e200]),
    1e-10,
  );

  assert.throws(() => repeated.eigenvalue(-1), RangeError);
  assert.throws(() => repeated.eigenvalue(0.5), TypeError);
  assert.throws(() => repeated.eigenvector(3), RangeError);
  assert.throws(() => repeated.spectralProjector(-1), RangeError);
  assert.throws(() => repeated.spectralProjectorForValue(Number.NaN), TypeError);
  assert.throws(() => repeated.spectralProjectorForValue(1, -1), RangeError);
});

test("edge: Schur Jordan blocks, complex blocks, invariant subspaces, and extremes", () => {
  const jordan = new SchurDecomposition(
    DenseMatrix.fromRows([
      [1, 1, 0],
      [0, 1, 1],
      [0, 0, 1],
    ]),
  );
  assertMatrixClose(jordan.reconstruct(), DenseMatrix.fromRows([
    [1, 1, 0],
    [0, 1, 1],
    [0, 0, 1],
  ]), 1e-9);
  assert.equal(jordan.eigenvalues().length, 3);
  for (const value of jordan.eigenvalues()) {
    assertComplexClose(value, new Complex(1, 0), 1e-9);
  }
  assert.equal(jordan.validate(), true);

  const rotation = new SchurDecomposition(
    DenseMatrix.fromRows([
      [0, -1],
      [1, 0],
    ]),
  );
  assert.throws(() => rotation.invariantSubspace(1), RangeError);
  assert.equal(rotation.invariantSubspace(0).columns, 0);
  assertMatrixClose(rotation.invariantSubspace(2), rotation.q(), 1e-12);
  assert.equal(rotation.isStable(), false);

  const stableRotation = new SchurDecomposition(
    DenseMatrix.fromRows([
      [-1, -2],
      [2, -1],
    ]),
  );
  assert.equal(stableRotation.spectralAbscissa(), -1);
  assert.equal(stableRotation.isStable(), true);
  const rotationEigen = stableRotation.eigenvalues();
  assertComplexClose(rotationEigen[0], new Complex(-1, 2), 1e-9);
  assertComplexClose(rotationEigen[1], new Complex(-1, -2), 1e-9);

  const nilpotent = new SchurDecomposition(
    DenseMatrix.fromRows([
      [0, 1, 0],
      [0, 0, 1],
      [0, 0, 0],
    ]),
  );
  assertMatrixClose(nilpotent.reconstruct(), DenseMatrix.fromRows([
    [0, 1, 0],
    [0, 0, 1],
    [0, 0, 0],
  ]), 1e-10);
  for (const value of nilpotent.eigenvalues()) {
    assertComplexClose(value, new Complex(0, 0), 1e-10);
  }

  const blockDiagonal = DenseMatrix.fromRows([
    [-2, 0, 0],
    [0, 0, -1],
    [0, 1, 0],
  ]);
  const blockSchur = new SchurDecomposition(blockDiagonal);
  assertMatrixClose(blockSchur.reconstruct(), blockDiagonal, 1e-9);
  const subspaceDimension = 1;
  let splitting = false;
  try {
    blockSchur.invariantSubspace(subspaceDimension);
  } catch {
    splitting = true;
  }
  const t = blockSchur.t();
  assert.equal(
    splitting,
    Math.abs(t.get(subspaceDimension, subspaceDimension - 1)) > 1e-12,
  );
  for (let dimension = 0; dimension <= 3; dimension++) {
    let allowed = true;
    try {
      blockSchur.invariantSubspace(dimension);
    } catch {
      allowed = false;
    }
    const shouldAllow =
      dimension === 0 ||
      dimension === 3 ||
      Math.abs(t.get(dimension, dimension - 1)) <= 1e-12;
    assert.equal(allowed, shouldAllow);
  }

  const upper = new SchurDecomposition(
    DenseMatrix.fromRows([
      [1, 2, 3],
      [0, 4, 5],
      [0, 0, 6],
    ]),
  );
  const upperQ = upper.q();
  const leading = upper.invariantSubspace(2);
  const upperT = upper.t();
  assertMatrixClose(
    multiply(upperQ, upperT),
    multiply(
      DenseMatrix.fromRows([
        [1, 2, 3],
        [0, 4, 5],
        [0, 0, 6],
      ]),
      upperQ,
    ),
    1e-9,
  );
  assert.equal(leading.rows, 3);
  assert.equal(leading.columns, 2);
  const source = DenseMatrix.fromRows([
    [1, 2, 3],
    [0, 4, 5],
    [0, 0, 6],
  ]);
  const restricted = new DenseMatrix(2, 2, [
    upperT.get(0, 0),
    upperT.get(0, 1),
    upperT.get(1, 0),
    upperT.get(1, 1),
  ]);
  assertMatrixClose(multiply(source, leading), multiply(leading, restricted), 1e-9);

  const tiny = new SchurDecomposition(
    DenseMatrix.fromRows([
      [1e-200, 2e-200],
      [3e-200, 4e-200],
    ]),
  );
  assertMatrixRelative(
    tiny.reconstruct(),
    new DenseMatrix(2, 2, [1e-200, 2e-200, 3e-200, 4e-200]),
    1e-9,
  );
  const large = new SchurDecomposition(
    DenseMatrix.fromRows([
      [1e200, 2e200],
      [3e200, 4e200],
    ]),
  );
  assertMatrixRelative(
    large.reconstruct(),
    new DenseMatrix(2, 2, [1e200, 2e200, 3e200, 4e200]),
    1e-9,
  );

  const random = seeded(0x5c40);
  for (let trial = 0; trial < 6; trial++) {
    const size = 5;
    const values = new Float64Array(size * size);
    for (let index = 0; index < values.length; index++) {
      values[index] = (random() as number) * 6;
    }
    const matrix = new DenseMatrix(size, size, values);
    const schur = new SchurDecomposition(matrix);
    assertMatrixClose(schur.reconstruct(), matrix, 1e-7);
    assertMatrixClose(
      multiply(transpose(schur.q()), schur.q()),
      identity(size),
      1e-8,
    );
    const eigenvalues = schur.eigenvalues();
    let traceSum = 0;
    for (const value of eigenvalues) {
      traceSum += value.real;
    }
    let trace = 0;
    for (let index = 0; index < size; index++) {
      trace += matrix.get(index, index);
    }
    assert.ok(Math.abs(traceSum - trace) < 1e-6);
    let product = new Complex(1, 0);
    for (const value of eigenvalues) {
      product = product.mul(value);
    }
    const determinant = new LUFactorization(matrix).determinant();
    assert.ok(Math.abs(product.real - determinant) < 1e-4);
    assert.ok(Math.abs(product.imaginary) < 1e-4);
    assert.equal(schur.validate(), true);
  }

  const copies = new SchurDecomposition(identity(2));
  const firstT = copies.t();
  firstT.set(0, 1, 99);
  assert.equal(copies.t().get(0, 1), 0);
  assert.throws(() => copies.invariantSubspace(-1), RangeError);
  assert.throws(() => copies.invariantSubspace(1.2), RangeError);
  assert.throws(() => copies.invariantSubspace(3), RangeError);
});

test("edge: GeneralizedEigen SPD, singular, general, and serialization behavior", () => {
  const singularA = DenseMatrix.fromRows([
    [0, 0],
    [0, 2],
  ]);
  const diagonalB = DenseMatrix.fromRows([
    [1, 0],
    [0, 4],
  ]);
  const singular = new GeneralizedEigen(singularA, diagonalB);
  assert.equal(singular.kind, "symmetric");
  assertVectorClose(singular.realEigenvalues(), [0, 0.5]);
  assert.equal(singular.validate(), true);
  const zeroVector = singular.realEigenvector(0);
  assertVectorClose(singularA.matvec(zeroVector), [0, 0], 1e-10);

  const denseB = DenseMatrix.fromRows([
    [4, 1],
    [1, 2],
  ]);
  const denseA = DenseMatrix.fromRows([
    [2, 1],
    [1, 3],
  ]);
  const pair = new GeneralizedEigen(denseA, denseB);
  assert.equal(pair.kind, "symmetric");
  assert.equal(pair.validate(), true);
  const pairValues = pair.realEigenvalues();
  const pairVectors = pair.eigenvectors();
  assertMatrixClose(
    multiply(multiply(transpose(pairVectors), denseB), pairVectors),
    identity(2),
    1e-9,
  );
  for (let column = 0; column < 2; column++) {
    const vector = [pairVectors.get(0, column), pairVectors.get(1, column)];
    assertVectorClose(
      denseA.matvec(vector),
      denseB.matvec(vector).map((value) => value * (pairValues[column] as number)),
      1e-9,
    );
  }
  const detA = new LUFactorization(denseA).determinant();
  const detB = new LUFactorization(denseB).determinant();
  const product = (pairValues[0] as number) * (pairValues[1] as number);
  assert.ok(Math.abs(product - detA / detB) < 1e-9);
  const descending = new GeneralizedEigen(denseA, denseB, {
    order: "descending",
  });
  assertVectorClose(
    descending.realEigenvalues(),
    [...pairValues].reverse(),
    1e-9,
  );
  const roundTrip = GeneralizedEigen.deserialize(pair.serialize());
  assertVectorClose(roundTrip.realEigenvalues(), pairValues, 1e-10);
  assert.equal(roundTrip.validate(), true);

  const scaledGeneral = new GeneralizedEigen(
    DenseMatrix.fromRows([
      [0, -2],
      [2, 0],
    ]),
    DenseMatrix.fromRows([
      [1, 0],
      [0, 4],
    ]),
  );
  assert.equal(scaledGeneral.kind, "general");
  const scaledValues = scaledGeneral.eigenvalues();
  assert.equal(scaledValues.length, 2);
  assert.ok(scaledValues.every((value) => Math.abs(value.abs() - 1) < 1e-9));
  assert.ok(scaledValues.every((value) => Math.abs(value.real) < 1e-9));
  const scaledVectors = scaledGeneral.complexEigenvectors();
  for (let index = 0; index < 2; index++) {
    const value = scaledValues[index] as Complex;
    const vector = scaledVectors[index] as Complex[];
    for (let row = 0; row < 2; row++) {
      let left = new Complex(0, 0);
      let right = new Complex(0, 0);
      for (let column = 0; column < 2; column++) {
        left = left.add(
          (vector[column] as Complex).scale(
            DenseMatrix.fromRows([
              [0, -2],
              [2, 0],
            ]).get(row, column),
          ),
        );
        right = right.add(
          (vector[column] as Complex).scale(
            DenseMatrix.fromRows([
              [1, 0],
              [0, 4],
            ]).get(row, column),
          ),
        );
      }
      right = right.mul(value);
      assert.ok(left.sub(right).abs() < 1e-8);
    }
  }
  assert.throws(() => scaledGeneral.realEigenvalues(), UnsupportedError);
  assert.throws(() => scaledGeneral.eigenvectors(), UnsupportedError);
  assert.throws(() => scaledGeneral.realEigenvector(0), UnsupportedError);
  assert.equal(scaledGeneral.validate(), true);
  const generalRoundTrip = GeneralizedEigen.deserialize(scaledGeneral.serialize());
  assert.equal(
    generalRoundTrip.eigenvalues().length,
    2,
  );
  assert.equal(generalRoundTrip.validate(), true);

  const realGeneral = new GeneralizedEigen(
    DenseMatrix.fromRows([
      [1, 2],
      [0, 3],
    ]),
    DenseMatrix.fromRows([
      [2, 0],
      [0, 4],
    ]),
  );
  assert.equal(realGeneral.kind, "general");
  assertVectorClose(realGeneral.realEigenvalues(), [0.5, 0.75]);
  const realVectors = realGeneral.eigenvectors();
  for (let column = 0; column < 2; column++) {
    const vector = [realVectors.get(0, column), realVectors.get(1, column)];
    assertVectorClose(
      DenseMatrix.fromRows([[1, 2], [0, 3]]).matvec(vector),
      DenseMatrix.fromRows([[2, 0], [0, 4]])
        .matvec(vector)
        .map((value) => value * (realGeneral.realEigenvalues()[column] as number)),
      1e-9,
    );
  }
  assert.equal(realGeneral.validate(), true);

  assert.throws(
    () =>
      new GeneralizedEigen(
        denseA,
        DenseMatrix.fromRows([
          [4, 1],
          [0, 2],
        ]),
      ),
    NotSymmetricMatrixError,
  );
  assert.throws(
    () =>
      new GeneralizedEigen(
        denseA,
        DenseMatrix.fromRows([
          [1, 0],
          [0, 0],
        ]),
      ),
    NotPositiveDefiniteError,
  );
  assert.throws(
    () =>
      new GeneralizedEigen(
        denseA,
        DenseMatrix.fromRows([
          [-1, 0],
          [0, -2],
        ]),
      ),
    NotPositiveDefiniteError,
  );
  assert.throws(
    () =>
      new GeneralizedEigen(
        denseA,
        DenseMatrix.fromRows([
          [0, 0],
          [0, 0],
        ]),
      ),
    NotPositiveDefiniteError,
  );

  const nearSymmetricB = [
    [2, 1],
    [1 + 1e-15, 2],
  ];
  assert.equal(new GeneralizedEigen(identity(2), nearSymmetricB).validate(), true);
  assert.throws(
    () =>
      new GeneralizedEigen(identity(2), nearSymmetricB, {
        symmetryTolerance: 0,
      }),
    NotSymmetricMatrixError,
  );

  const scaled = new GeneralizedEigen(
    DenseMatrix.fromRows([
      [2e200, 0],
      [0, 2e200],
    ]),
    DenseMatrix.fromRows([
      [4e200, 0],
      [0, 4e200],
    ]),
  );
  assertVectorRelative(scaled.realEigenvalues(), [0.5, 0.5], 1e-10);

  assert.throws(() => scaledGeneral.eigenvalue(-1), RangeError);
  assert.throws(() => scaledGeneral.eigenvalue(2), RangeError);
  assert.throws(() => scaledGeneral.complexEigenvector(2), RangeError);
  assert.throws(() => pair.realEigenvector(2), RangeError);
});

test("edge: malformed serialization is rejected by every decomposition", () => {
  const lu = new LUFactorization([
    [2, 1],
    [1, 3],
  ]);
  const luRecord = JSON.parse(lu.serialize()) as Record<string, unknown>;
  for (const mutate of [
    (record: Record<string, unknown>) => {
      record.type = "Wrong";
    },
    (record: Record<string, unknown>) => {
      record.version = 99;
    },
    (record: Record<string, unknown>) => {
      record.rows = 3;
    },
    (record: Record<string, unknown>) => {
      record.pivot = [0, 0];
    },
    (record: Record<string, unknown>) => {
      record.pivot = [0, 2];
    },
    (record: Record<string, unknown>) => {
      record.lu = [1, 0, 0, 0];
    },
    (record: Record<string, unknown>) => {
      record.tolerance = -1;
    },
  ]) {
    const copy = structuredClone(luRecord);
    mutate(copy);
    assertSerializationRejected(() => LUFactorization.deserialize(copy));
  }

  const cholesky = new CholeskyFactorization([
    [4, 1],
    [1, 3],
  ]);
  const choleskyRecord = JSON.parse(cholesky.serialize()) as Record<string, unknown>;
  for (const mutate of [
    (record: Record<string, unknown>) => {
      record.lower = [0, 0, 0];
    },
    (record: Record<string, unknown>) => {
      record.lower = [-2, 0, 1];
    },
    (record: Record<string, unknown>) => {
      record.lower = [2, 0];
    },
    (record: Record<string, unknown>) => {
      record.rows = 3;
    },
  ]) {
    const copy = structuredClone(choleskyRecord);
    mutate(copy);
    assertSerializationRejected(() => CholeskyFactorization.deserialize(copy));
  }

  const qr = new QRFactorization(
    DenseMatrix.fromRows([
      [1, 2],
      [3, 4],
      [5, 6],
    ]),
    { columnPivoting: true },
  );
  const qrRecord = JSON.parse(qr.serialize()) as Record<string, unknown>;
  for (const mutate of [
    (record: Record<string, unknown>) => {
      record.tau = [-1, 0];
    },
    (record: Record<string, unknown>) => {
      record.permutation = [0, 0];
    },
    (record: Record<string, unknown>) => {
      record.permutation = [0, 2];
    },
    (record: Record<string, unknown>) => {
      record.qr = [1, 2, 3];
    },
    (record: Record<string, unknown>) => {
      record.qr = [1, Number.NaN, 0, 0, 0, 0];
    },
    (record: Record<string, unknown>) => {
      record.columnPivoting = "yes";
    },
  ]) {
    const copy = structuredClone(qrRecord);
    mutate(copy);
    assertSerializationRejected(() => QRFactorization.deserialize(copy));
  }

  const svd = new SVDFactorization([
    [1, 2],
    [3, 4],
  ]);
  const svdRecord = JSON.parse(svd.serialize()) as Record<string, unknown>;
  for (const mutate of [
    (record: Record<string, unknown>) => {
      record.singularValues = [0.3659662, 5.4649857];
    },
    (record: Record<string, unknown>) => {
      record.singularValues = [-1, 0.5];
    },
    (record: Record<string, unknown>) => {
      record.u = [1, 1, 0, 0];
    },
    (record: Record<string, unknown>) => {
      record.full = "yes";
    },
  ]) {
    const copy = structuredClone(svdRecord);
    mutate(copy);
    assertSerializationRejected(() => SVDFactorization.deserialize(copy));
  }

  const eigen = new SymmetricEigen([
    [2, 1],
    [1, 2],
  ]);
  const eigenRecord = JSON.parse(eigen.serialize()) as Record<string, unknown>;
  for (const mutate of [
    (record: Record<string, unknown>) => {
      record.eigenvalues = [3, 1];
    },
    (record: Record<string, unknown>) => {
      record.order = "descending";
      record.eigenvalues = [1, 3];
    },
    (record: Record<string, unknown>) => {
      record.eigenvectors = [1, 1, 0, 0];
    },
    (record: Record<string, unknown>) => {
      record.order = "sideways";
    },
    (record: Record<string, unknown>) => {
      record.size = 3;
    },
  ]) {
    const copy = structuredClone(eigenRecord);
    mutate(copy);
    assertSerializationRejected(() => SymmetricEigen.deserialize(copy));
  }

  const schur = new SchurDecomposition(identity(3));
  const schurRecord = JSON.parse(schur.serialize()) as Record<string, unknown>;
  for (const mutate of [
    (record: Record<string, unknown>) => {
      record.t = [1, 0, 0, 0, 1, 0, 1, 0, 1];
    },
    (record: Record<string, unknown>) => {
      record.q = [1, 1, 0, 0, 0, 0, 0, 0, 0];
    },
    (record: Record<string, unknown>) => {
      record.t = [1, 0, 0, 0, 1, 0, 1, 0];
    },
    (record: Record<string, unknown>) => {
      record.maxIterations = 0;
    },
  ]) {
    const copy = structuredClone(schurRecord);
    mutate(copy);
    assertSerializationRejected(() => SchurDecomposition.deserialize(copy));
  }

  const overlappingRecord = JSON.parse(schur.serialize()) as Record<string, unknown>;
  overlappingRecord.t = [1, 0, 0, 1, 1, 0, 0, 1, 1];
  assertSerializationRejected(() =>
    SchurDecomposition.deserialize(overlappingRecord),
  );

  const generalized = new GeneralizedEigen(
    [
      [2, 0],
      [0, 3],
    ],
    [
      [1, 0],
      [0, 4],
    ],
  );
  const generalizedRecord = JSON.parse(
    generalized.serialize(),
  ) as Record<string, unknown>;
  for (const mutate of [
    (record: Record<string, unknown>) => {
      record.kind = "unknown";
    },
    (record: Record<string, unknown>) => {
      record.valueReal = [2, 0.75];
    },
    (record: Record<string, unknown>) => {
      record.lower = [0, 0, 0];
    },
    (record: Record<string, unknown>) => {
      record.vectorReal = [0, 1, 1, 0];
    },
    (record: Record<string, unknown>) => {
      record.size = 3;
    },
    (record: Record<string, unknown>) => {
      record.lower = [1, 0, -2];
    },
  ]) {
    const copy = structuredClone(generalizedRecord);
    mutate(copy);
    assertSerializationRejected(() => GeneralizedEigen.deserialize(copy));
  }

  const generalizedGeneral = new GeneralizedEigen(
    [
      [0, -1],
      [1, 0],
    ],
    [
      [1, 0],
      [0, 1],
    ],
  );
  const generalRecord = JSON.parse(
    generalizedGeneral.serialize(),
  ) as Record<string, unknown>;
  const badGeneral = structuredClone(generalRecord);
  badGeneral.valueReal = [1, -1];
  assertSerializationRejected(() => GeneralizedEigen.deserialize(badGeneral));
});

test("edge: query results are defensive copies", () => {
  const lu = new LUFactorization([
    [2, 1],
    [1, 3],
  ]);
  const luLower = lu.lower();
  luLower.set(0, 0, 99);
  assert.equal(lu.lower().get(0, 0), 1);
  const luUpper = lu.upper();
  luUpper.set(0, 0, 99);
  assert.ok(Math.abs(lu.upper().get(0, 0) - 2) < 1e-10);
  const permutation = lu.permutation();
  permutation[0] = 99;
  assert.deepEqual([...lu.permutation()], [0, 1]);

  const cholesky = new CholeskyFactorization([
    [4, 1],
    [1, 3],
  ]);
  const diagonal = cholesky.diagonal();
  diagonal[0] = 99;
  assert.ok(Math.abs(cholesky.diagonal()[0] - 2) < 1e-10);
  const packed = cholesky.packedLower();
  packed[0] = 99;
  assert.ok(Math.abs(cholesky.packedLower()[0] - 2) < 1e-10);
  const lower = cholesky.lower();
  lower.set(0, 0, 99);
  assert.ok(Math.abs(cholesky.lower().get(0, 0) - 2) < 1e-10);

  const qr = new QRFactorization([
    [1, 2],
    [3, 4],
    [5, 6],
  ]);
  const originalQ = qr.q().get(0, 0);
  const q = qr.q();
  q.set(0, 0, 99);
  assert.equal(qr.q().get(0, 0), originalQ);
  const originalR = qr.r().get(0, 0);
  const r = qr.r();
  r.set(0, 0, 99);
  assert.equal(qr.r().get(0, 0), originalR);
  const originalThinQ = qr.thinQ().get(0, 0);
  const thinQ = qr.thinQ();
  thinQ.set(0, 0, 99);
  assert.equal(qr.thinQ().get(0, 0), originalThinQ);
  const originalThinR = qr.thinR().get(0, 0);
  const thinR = qr.thinR();
  thinR.set(0, 0, 99);
  assert.equal(qr.thinR().get(0, 0), originalThinR);
  const permutationQr = qr.permutation();
  permutationQr[0] = 99;
  assert.deepEqual([...qr.permutation()], [0, 1]);

  const svd = new SVDFactorization([
    [1, 2],
    [3, 4],
  ]);
  const originalValues = svd.singularValues().slice();
  const values = svd.singularValues();
  values[0] = 99;
  assertVectorClose(svd.singularValues(), originalValues);
  const originalU = svd.u().get(0, 0);
  const u = svd.u();
  u.set(0, 0, 99);
  assert.equal(svd.u().get(0, 0), originalU);
  const originalV = svd.v().get(0, 0);
  const v = svd.v();
  v.set(0, 0, 99);
  assert.equal(svd.v().get(0, 0), originalV);

  const eigen = new SymmetricEigen([
    [2, 1],
    [1, 2],
  ]);
  const eigenvalues = eigen.eigenvalues();
  eigenvalues[0] = 99;
  assertVectorClose(eigen.eigenvalues(), [1, 3]);
  const originalEigenvector = eigen.eigenvector(0).slice();
  const eigenvector = eigen.eigenvector(0);
  eigenvector[0] = 99;
  assertVectorClose(eigen.eigenvector(0), originalEigenvector);
  const originalEigenvectors = eigen.eigenvectors().get(0, 0);
  const eigenvectors = eigen.eigenvectors();
  eigenvectors.set(0, 0, 99);
  assert.equal(eigen.eigenvectors().get(0, 0), originalEigenvectors);

  const schur = new SchurDecomposition([
    [1, 2],
    [3, 4],
  ]);
  const originalT = schur.t().get(0, 0);
  const t = schur.t();
  t.set(0, 0, 99);
  assert.equal(schur.t().get(0, 0), originalT);
  const originalSchurQ = schur.q().get(0, 0);
  const schurQ = schur.q();
  schurQ.set(0, 0, 99);
  assert.equal(schur.q().get(0, 0), originalSchurQ);
  const subspace = schur.invariantSubspace(2);
  subspace.set(0, 0, 99);
  assert.equal(schur.q().get(0, 0), originalSchurQ);

  const generalized = new GeneralizedEigen(
    [
      [2, 0],
      [0, 3],
    ],
    [
      [1, 0],
      [0, 4],
    ],
  );
  const generalizedValues = generalized.realEigenvalues();
  generalizedValues[0] = 99;
  assertVectorClose(generalized.realEigenvalues(), [0.75, 2]);
  const originalGeneralizedVector = generalized.eigenvectors().get(0, 0);
  const generalizedVectors = generalized.eigenvectors();
  generalizedVectors.set(0, 0, 99);
  assert.equal(generalized.eigenvectors().get(0, 0), originalGeneralizedVector);
  const originalComplexVector = (
    generalized.complexEigenvectors()[0] as Complex[]
  )[0] as Complex;
  const complexVectors = generalized.complexEigenvectors();
  (complexVectors[0] as Complex[])[0] = new Complex(99, 99);
  const freshComplexVector = (
    generalized.complexEigenvectors()[0] as Complex[]
  )[0] as Complex;
  assertComplexClose(freshComplexVector, originalComplexVector, 1e-12);
});

test("edge: repeated spectra, defective generalized pairs, and convergence limits", () => {
  const repeatedSvd = new SVDFactorization([
    [1, 1],
    [1, -1],
  ]);
  assertVectorClose(
    repeatedSvd.singularValues(),
    [Math.SQRT2, Math.SQRT2],
    1e-10,
  );
  assertMatrixClose(repeatedSvd.reconstruct(), DenseMatrix.fromRows([
    [1, 1],
    [1, -1],
  ]), 1e-10);
  assertMatrixClose(
    repeatedSvd.pseudoinverse(),
    DenseMatrix.fromRows([
      [0.5, 0.5],
      [0.5, -0.5],
    ]),
    1e-10,
  );
  assert.equal(repeatedSvd.validate(), true);

  const zeroRowSvd = new SVDFactorization(
    DenseMatrix.fromRows([
      [0, 0, 0],
      [1, 0, 2],
    ]),
    { full: true },
  );
  assert.equal(zeroRowSvd.singularValues().length, 2);
  assert.equal(zeroRowSvd.u().columns, 2);
  assert.equal(zeroRowSvd.v().columns, 3);
  assertMatrixClose(zeroRowSvd.reconstruct(0), new DenseMatrix(2, 3), 1e-12);
  assertMatrixClose(
    zeroRowSvd.reconstruct(1),
    DenseMatrix.fromRows([
      [0, 0, 0],
      [1, 0, 2],
    ]),
    1e-10,
  );
  assert.equal(zeroRowSvd.validate(), true);

  const permutation = new SchurDecomposition(
    DenseMatrix.fromRows([
      [0, 0, 1],
      [1, 0, 0],
      [0, 1, 0],
    ]),
  );
  assertMatrixClose(permutation.reconstruct(), DenseMatrix.fromRows([
    [0, 0, 1],
    [1, 0, 0],
    [0, 1, 0],
  ]), 1e-9);
  const permutationEigen = permutation.eigenvalues();
  assert.equal(permutationEigen.length, 3);
  assert.ok(permutationEigen.some((value) =>
    value.sub(new Complex(1, 0)).abs() < 1e-9,
  ));
  for (const value of permutationEigen) {
    assert.ok(Math.abs(value.abs() - 1) < 1e-9);
  }
  assert.ok(
    Math.abs(
      permutationEigen.reduce(
        (sum, value) => sum + value.real,
        0,
      ),
    ) < 1e-9,
  );
  assert.equal(permutation.validate(), true);

  const nonConverging = [
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [2, 1, 0, 3],
    [4, 3, 2, 1],
  ];
  assert.throws(
    () => new SchurDecomposition(nonConverging, { maxIterations: 1 }),
    ConvergenceError,
  );

  const defective = new GeneralizedEigen(
    [
      [1, 1],
      [0, 1],
    ],
    identity(2),
  );
  assert.equal(defective.kind, "general");
  assertVectorClose(defective.realEigenvalues(), [1, 1]);
  const defectiveVectors = defective.complexEigenvectors();
  for (let index = 0; index < 2; index++) {
    const value = defective.eigenvalues()[index] as Complex;
    const vector = defectiveVectors[index] as Complex[];
    for (let row = 0; row < 2; row++) {
      let left = new Complex(0, 0);
      for (let column = 0; column < 2; column++) {
        left = left.add(
          (vector[column] as Complex).scale(
            DenseMatrix.fromRows([
              [1, 1],
              [0, 1],
            ]).get(row, column),
          ),
        );
      }
      assert.ok(left.sub((vector[row] as Complex).mul(value)).abs() < 1e-9);
    }
  }
  assert.equal(defective.validate(), true);

  const repeatedB = DenseMatrix.fromRows([
    [2, 1],
    [1, 2],
  ]);
  const repeatedGeneralized = new GeneralizedEigen(
    multiply(repeatedB, new DenseMatrix(2, 2, [2, 0, 0, 2])),
    repeatedB,
  );
  assert.equal(repeatedGeneralized.kind, "symmetric");
  assertVectorClose(repeatedGeneralized.realEigenvalues(), [2, 2], 1e-9);
  const repeatedVectors = repeatedGeneralized.eigenvectors();
  assertMatrixClose(
    multiply(multiply(transpose(repeatedVectors), repeatedB), repeatedVectors),
    identity(2),
    1e-9,
  );
  assert.equal(repeatedGeneralized.validate(), true);
});