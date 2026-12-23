import test from "node:test";
import assert from "node:assert/strict";

import {
  CholeskyFactorization,
  Complex,
  ConvergenceError,
  DenseMatrix,
  GeneralizedEigen,
  KrylovSubspace,
  LUFactorization,
  NotPositiveDefiniteError,
  NotSymmetricMatrixError,
  QRFactorization,
  SchurDecomposition,
  SingularMatrixError,
  SparseMatrix,
  SVDFactorization,
  SymmetricEigen,
} from "../../src/numeric/index.ts";
import type { NumericMatrix } from "../../src/numeric/index.ts";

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

test("Complex arithmetic and serialization", () => {
  const a = new Complex(1, 2);
  const b = new Complex(3, -4);
  assert.equal(a.re, 1);
  assert.equal(a.im, 2);
  assert.equal(a.add(b).real, 4);
  assert.equal(a.add(b).imaginary, -2);
  assert.equal(a.sub(b).real, -2);
  assert.equal(a.sub(b).imaginary, 6);
  assert.equal(a.mul(b).real, 11);
  assert.equal(a.mul(b).imaginary, 2);
  const quotient = a.div(b);
  assert.ok(Math.abs(quotient.real + 0.2) < 1e-12);
  assert.ok(Math.abs(quotient.imaginary - 0.4) < 1e-12);
  assert.equal(a.abs(), Math.sqrt(5));
  assert.equal(a.conjugate().imaginary, -2);
  assert.equal(a.isReal(), false);
  assert.equal(Complex.deserialize(a.serialize()).equals(a), true);
  assert.throws(() => a.div(new Complex(0, 0)), RangeError);
  assert.throws(() => new Complex(Number.NaN, 0), TypeError);
});

test("LUFactorization solves, reconstructs, and handles singular matrices", () => {
  const a = DenseMatrix.fromRows([
    [4, 3],
    [6, 3],
  ]);
  const lu = new LUFactorization(a);
  assert.equal(lu.size, 2);
  assert.equal(lu.sign, -1);
  assert.equal(lu.determinant(), -6);
  assert.ok(Math.abs(lu.logDeterminant() - Math.log(6)) < 1e-12);
  assertVectorClose(lu.solve([10, 12]), [1, 2]);
  const out = new Float64Array(2);
  const returned = lu.solve([10, 12], out);
  assert.equal(returned, out);
  assertVectorClose(out, [1, 2]);
  const identityResult = multiply(lu.inverse(), a);
  assertMatrixClose(identityResult, identity(2), 1e-9);
  assertMatrixClose(lu.permuted(a), multiply(lu.lower(), lu.upper()), 1e-9);
  assert.deepEqual([...lu.permutation()], [1, 0]);
  assert.ok(lu.residual(a, [10, 12], [1, 2]) < 1e-12);
  assert.equal(lu.validate(), true);

  const many = lu.solveMatrix(DenseMatrix.fromRows([[10, 4], [12, 3]]));
  assertMatrixClose(many, DenseMatrix.fromRows([[1, -0.5], [2, 2]]), 1e-9);

  const roundTripped = LUFactorization.deserialize(lu.serialize());
  assertMatrixClose(roundTripped.inverse(), lu.inverse(), 1e-9);
  assert.equal(roundTripped.validate(), true);
  assertMatrixClose(LUFactorization.fromMatrix(a).inverse(), lu.inverse());

  const singular = DenseMatrix.fromRows([
    [1, 2],
    [2, 4],
  ]);
  assert.throws(() => new LUFactorization(singular), SingularMatrixError);
  assert.throws(
    () => new LUFactorization(DenseMatrix.zeros(1, 2)),
    RangeError,
  );
});

test("CholeskyFactorization factors SPD matrices and rejects invalid inputs", () => {
  const a = DenseMatrix.fromRows([
    [4, 12, -16],
    [12, 37, -43],
    [-16, -43, 98],
  ]);
  const cholesky = new CholeskyFactorization(a);
  assert.equal(cholesky.size, 3);
  assert.equal(cholesky.validate(), true);
  assertMatrixClose(
    cholesky.lower(),
    DenseMatrix.fromRows([
      [2, 0, 0],
      [6, 1, 0],
      [-8, 5, 3],
    ]),
    1e-12,
  );
  const reconstructed = multiply(cholesky.lower(), transpose(cholesky.lower()));
  assertMatrixClose(reconstructed, a, 1e-10);
  assert.ok(Math.abs(cholesky.determinant() - 36) < 1e-9);
  assert.ok(Math.abs(cholesky.logDeterminant() - Math.log(36)) < 1e-12);

  const b = new Float64Array([1, 2, 3]);
  const x = cholesky.solve(b);
  assertVectorClose(a.matvec(x), b, 1e-9);
  assert.ok(cholesky.residual(a, b, x) < 1e-10);
  const inverse = cholesky.inverse();
  assertMatrixClose(multiply(inverse, a), identity(3), 1e-9);
  const many = cholesky.solveMatrix(DenseMatrix.fromRows([[1, 0], [2, 0], [3, 1]]));
  assert.equal(many.columns, 2);
  assertVectorClose(
    a.matvec(Array.from({ length: 3 }, (_, index) => many.get(index, 1))),
    [0, 0, 1],
    1e-9,
  );

  const roundTripped = CholeskyFactorization.deserialize(cholesky.serialize());
  assertMatrixClose(roundTripped.lower(), cholesky.lower(), 1e-12);
  assert.equal(roundTripped.validate(), true);

  assert.throws(
    () =>
      new CholeskyFactorization(
        DenseMatrix.fromRows([
          [1, 2],
          [2, 1],
        ]),
      ),
    NotPositiveDefiniteError,
  );
  assert.throws(
    () =>
      new CholeskyFactorization(
        DenseMatrix.fromRows([
          [1, 2],
          [0, 1],
        ]),
      ),
    NotSymmetricMatrixError,
  );
});

test("QRFactorization reconstructs, solves least squares, and reports rank", () => {
  const tall = DenseMatrix.fromRows([
    [1, 1],
    [1, 2],
    [1, 3],
    [1, 4],
  ]);
  const qr = new QRFactorization(tall);
  assert.equal(qr.rows, 4);
  assert.equal(qr.columns, 2);
  assert.equal(qr.rank, 2);
  assert.equal(qr.validate(), true);
  const q = qr.q();
  const r = qr.r();
  assertMatrixClose(multiply(q, r), tall, 1e-10);
  assertMatrixClose(multiply(transpose(q), q), identity(4), 1e-10);
  assertMatrixClose(qr.thinQ(), q.view(0, 0, 4, 2), 1e-10);
  assertMatrixClose(
    multiply(qr.applyQMatrix(tall), identity(2)),
    multiply(q, tall),
    1e-10,
  );
  const vector = new Float64Array([1, -2, 3, 4]);
  const transformed = qr.applyQ(vector);
  assertVectorClose(qr.applyQt(transformed), vector, 1e-10);

  const b = new Float64Array([2, 3, 5, 6]);
  const solution = qr.solve(b);
  const normal = multiply(transpose(tall), multiply(tall, DenseMatrix.fromRows([[solution[0]], [solution[1]]])));
  const rhs = multiply(transpose(tall), DenseMatrix.fromRows([[2], [3], [5], [6]]));
  assertMatrixClose(normal, rhs, 1e-9);
  assert.ok(qr.residual(tall, b, solution) < 0.06);
  assertVectorClose(qr.leastSquares(b), solution);

  const square = DenseMatrix.fromRows([
    [2, 1],
    [1, 3],
  ]);
  const squareQr = new QRFactorization(square);
  assertVectorClose(squareQr.solve([3, 4]), [1, 1]);
  assert.ok(Math.abs(squareQr.determinant() - 5) < 1e-10);

  const rankDeficient = DenseMatrix.fromRows([
    [1, 2, 3],
    [2, 4, 6],
    [1, 2, 3],
  ]);
  const pivoted = new QRFactorization(rankDeficient, { columnPivoting: true });
  assert.equal(pivoted.rankEstimate(), 1);
  assert.equal(pivoted.rank, 1);
  assert.notDeepEqual([...pivoted.permutation()], [0, 1, 2]);
  assert.throws(() => pivoted.solve([1, 2, 3]), SingularMatrixError);

  const wide = DenseMatrix.fromRows([
    [1, 2, 3],
    [4, 5, 7],
  ]);
  const wideQr = new QRFactorization(wide);
  assertMatrixClose(multiply(wideQr.q(), wideQr.r()), wide, 1e-10);
  assert.equal(wideQr.thinR().rows, 2);

  const roundTripped = QRFactorization.deserialize(qr.serialize());
  assertMatrixClose(multiply(roundTripped.q(), roundTripped.r()), tall, 1e-10);
  assert.equal(roundTripped.validate(), true);
});

test("SVDFactorization handles square, rectangular, rank-deficient, and full forms", () => {
  const a = DenseMatrix.fromRows([
    [1, 2],
    [3, 4],
  ]);
  const svd = new SVDFactorization(a);
  assert.equal(svd.validate(), true);
  const values = svd.singularValues();
  assert.ok(values[0] > values[1]);
  assert.ok(Math.abs(values[0] - 5.464985704219043) < 1e-10);
  assert.ok(Math.abs(values[1] - 0.3659661906262575) < 1e-10);
  assert.equal(svd.rank(), 2);
  assert.ok(svd.conditionNumber() > 14 && svd.conditionNumber() < 16);
  assertMatrixClose(svd.reconstruct(), a, 1e-10);
  assertMatrixClose(multiply(transpose(svd.u()), svd.u()), identity(2), 1e-10);
  assertMatrixClose(multiply(transpose(svd.v()), svd.v()), identity(2), 1e-10);
  assertMatrixClose(
    multiply(multiply(svd.u(), diagonal(values)), transpose(svd.v())),
    a,
    1e-10,
  );

  const pseudo = svd.pseudoinverse();
  assertMatrixClose(multiply(pseudo, a), identity(2), 1e-10);
  assertVectorClose(svd.solve([5, 11]), [1, 2]);
  assert.ok(svd.residual(a, [5, 11], [1, 2]) < 1e-10);

  const tall = DenseMatrix.fromRows([
    [1, 2],
    [3, 4],
    [5, 6],
  ]);
  const tallSvd = new SVDFactorization(tall);
  assertMatrixClose(tallSvd.reconstruct(), tall, 1e-10);
  assert.equal(tallSvd.u().rows, 3);
  assert.equal(tallSvd.u().columns, 2);
  assert.equal(tallSvd.v().rows, 2);
  assert.equal(tallSvd.v().columns, 2);
  const tallFull = new SVDFactorization(tall, { full: true });
  assert.equal(tallFull.u().rows, 3);
  assert.equal(tallFull.u().columns, 3);
  assert.equal(tallFull.validate(), true);
  assertMatrixClose(multiply(transpose(tallFull.u()), tallFull.u()), identity(3), 1e-10);

  const wide = DenseMatrix.fromRows([
    [1, 2, 3],
    [4, 5, 6],
  ]);
  const wideSvd = new SVDFactorization(wide);
  assertMatrixClose(wideSvd.reconstruct(), wide, 1e-10);
  assert.equal(wideSvd.u().rows, 2);
  assert.equal(wideSvd.u().columns, 2);
  assert.equal(wideSvd.v().rows, 3);
  assert.equal(wideSvd.v().columns, 2);
  const wideFull = new SVDFactorization(wide, { full: true });
  assert.equal(wideFull.v().rows, 3);
  assert.equal(wideFull.v().columns, 3);
  assert.equal(wideFull.validate(), true);

  const rankDeficient = DenseMatrix.fromRows([
    [3, 0, 0],
    [0, 0, 0],
    [0, 0, 2],
  ]);
  const deficientSvd = new SVDFactorization(rankDeficient);
  assertVectorClose(deficientSvd.singularValues(), [3, 2, 0], 1e-10);
  assert.equal(deficientSvd.rank(), 2);
  assert.equal(deficientSvd.conditionNumber(), Number.POSITIVE_INFINITY);
  assertMatrixClose(deficientSvd.reconstruct(1), diagonal([3, 0, 0]), 1e-10);
  assertMatrixClose(deficientSvd.reconstruct(), rankDeficient, 1e-10);
  const pseudoDeficient = deficientSvd.pseudoinverse();
  assertMatrixClose(
    pseudoDeficient,
    DenseMatrix.fromRows([
      [1 / 3, 0, 0],
      [0, 0, 0],
      [0, 0, 1 / 2],
    ]),
    1e-10,
  );
  assertVectorClose(deficientSvd.solve([3, 0, 2]), [1, 0, 1], 1e-9);

  const zero = new SVDFactorization(new DenseMatrix(2, 3));
  assert.deepEqual([...zero.singularValues()], [0, 0]);
  assert.equal(zero.rank(), 0);
  assertMatrixClose(zero.reconstruct(), new DenseMatrix(2, 3), 1e-12);

  const roundTripped = SVDFactorization.deserialize(svd.serialize());
  assertMatrixClose(roundTripped.reconstruct(), a, 1e-10);
  assert.equal(roundTripped.validate(), true);
});

test("SymmetricEigen computes orthonormal eigenpairs and projectors", () => {
  const a = DenseMatrix.fromRows([
    [2, 1],
    [1, 2],
  ]);
  const eigen = new SymmetricEigen(a);
  assertVectorClose(eigen.eigenvalues(), [1, 3], 1e-10);
  const q = eigen.eigenvectors();
  assertMatrixClose(multiply(transpose(q), q), identity(2), 1e-10);
  assertMatrixClose(
    multiply(multiply(q, diagonal(eigen.eigenvalues())), transpose(q)),
    a,
    1e-10,
  );
  assertMatrixClose(eigen.reconstruct(), a, 1e-10);
  assert.equal(eigen.validate(), true);
  assert.equal(eigen.isPositiveDefinite(), true);
  assert.equal(eigen.isPositiveSemidefinite(), true);
  assert.ok(Math.abs(eigen.determinant() - 3) < 1e-10);
  assertVectorClose(eigen.solve([3, 3]), [1, 1], 1e-10);
  const vector = eigen.eigenvector(1);
  assertVectorClose(a.matvec(vector), [3 * vector[0], 3 * vector[1]], 1e-10);

  const projector = eigen.spectralProjector(1);
  assertMatrixClose(projector, multiply(projector, projector), 1e-10);
  assertMatrixClose(projector.toDense(), projector, 1e-10);
  const all = eigen.spectralProjectorForValue(3, 1e-8);
  assertMatrixClose(all.toDense(), projector, 1e-10);

  const descending = new SymmetricEigen(a, { order: "descending" });
  assertVectorClose(descending.eigenvalues(), [3, 1], 1e-10);
  assertMatrixClose(descending.reconstruct(), a, 1e-10);

  const rotated = DenseMatrix.fromRows([
    [4, 1, 2],
    [1, 5, -1],
    [2, -1, 6],
  ]);
  const rotatedEigen = new SymmetricEigen(rotated);
  assertMatrixClose(rotatedEigen.reconstruct(), rotated, 1e-9);
  assert.equal(rotatedEigen.eigenvalues().length, 3);
  const roundTripped = SymmetricEigen.deserialize(rotatedEigen.serialize());
  assertVectorClose(roundTripped.eigenvalues(), rotatedEigen.eigenvalues(), 1e-12);
  assert.equal(roundTripped.validate(), true);

  const indefinite = new SymmetricEigen(
    DenseMatrix.fromRows([
      [1, 0],
      [0, -1],
    ]),
  );
  assert.equal(indefinite.isPositiveDefinite(), false);
  assert.equal(indefinite.isPositiveSemidefinite(), false);

  assert.throws(
    () =>
      new SymmetricEigen(
        DenseMatrix.fromRows([
          [1, 2],
          [0, 1],
        ]),
      ),
    NotSymmetricMatrixError,
  );
});

test("SchurDecomposition produces real Schur form for real and complex spectra", () => {
  const a = DenseMatrix.fromRows([
    [1, 2, 3],
    [0, 4, 5],
    [0, 0, 6],
  ]);
  const schur = new SchurDecomposition(a);
  assert.equal(schur.validate(), true);
  assertMatrixClose(schur.reconstruct(), a, 1e-9);
  const q = schur.q();
  assertMatrixClose(multiply(transpose(q), q), identity(3), 1e-9);
  const values = schur.eigenvalues();
  assert.equal(values.length, 3);
  const sortedReals = [...values]
    .map((value) => value.real)
    .sort((left, right) => left - right);
  assertVectorClose(sortedReals, [1, 4, 6], 1e-9);
  assert.equal(schur.isStable(), false);
  assert.equal(schur.spectralAbscissa(), 6);
  assert.equal(schur.invariantSubspace(2).columns, 2);
  const t = schur.t();
  for (let row = 2; row < 3; row++) {
    for (let column = 0; column < row - 1; column++) {
      assert.ok(Math.abs(t.get(row, column)) < 1e-10);
    }
  }

  const rotation = DenseMatrix.fromRows([
    [0, -1],
    [1, 0],
  ]);
  const rotationSchur = new SchurDecomposition(rotation);
  assertMatrixClose(rotationSchur.reconstruct(), rotation, 1e-10);
  const complexValues = rotationSchur.eigenvalues();
  assert.equal(complexValues.length, 2);
  assert.ok(Math.abs(complexValues[0].abs() - 1) < 1e-10);
  assert.ok(Math.abs(complexValues[1].abs() - 1) < 1e-10);
  assert.ok(Math.abs(complexValues[0].real) < 1e-10);
  assert.ok(Math.abs(complexValues[1].real) < 1e-10);
  assert.equal(rotationSchur.validate(), true);

  const random = DenseMatrix.fromRows([
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [2, 1, 0, 3],
    [4, 3, 2, 1],
  ]);
  const randomSchur = new SchurDecomposition(random);
  assertMatrixClose(randomSchur.reconstruct(), random, 1e-8);
  assertMatrixClose(
    multiply(transpose(randomSchur.q()), randomSchur.q()),
    identity(4),
    1e-8,
  );
  assert.equal(randomSchur.validate(), true);
  const roundTripped = SchurDecomposition.deserialize(randomSchur.serialize());
  assertMatrixClose(roundTripped.reconstruct(), random, 1e-8);
  assert.equal(roundTripped.validate(), true);

  const stable = new SchurDecomposition(
    DenseMatrix.fromRows([
      [-2, 1],
      [0, -3],
    ]),
  );
  assert.equal(stable.isStable(), true);
  assert.ok(Math.abs(stable.spectralAbscissa() + 2) < 1e-10);
});

test("GeneralizedEigen solves symmetric and general pairs", () => {
  const a = DenseMatrix.fromRows([
    [2, 0],
    [0, 3],
  ]);
  const b = DenseMatrix.fromRows([
    [1, 0],
    [0, 4],
  ]);
  const generalized = new GeneralizedEigen(a, b);
  assert.equal(generalized.kind, "symmetric");
  assertVectorClose(generalized.realEigenvalues(), [0.75, 2], 1e-10);
  assert.equal(generalized.validate(), true);
  const x = generalized.eigenvectors();
  assert.equal(x.rows, 2);
  assert.equal(x.columns, 2);
  const xT = transpose(x);
  assertMatrixClose(multiply(multiply(xT, b), x), identity(2), 1e-10);
  const values = generalized.realEigenvalues();
  for (let column = 0; column < 2; column++) {
    const vector = [x.get(0, column), x.get(1, column)];
    const left = a.matvec(vector);
    const right = b.matvec(vector).map((entry) => entry * (values[column] as number));
    assertVectorClose(left, right, 1e-10);
  }
  const roundTripped = GeneralizedEigen.deserialize(generalized.serialize());
  assertVectorClose(roundTripped.realEigenvalues(), values, 1e-12);
  assert.equal(roundTripped.validate(), true);

  const rotation = DenseMatrix.fromRows([
    [0, -1],
    [1, 0],
  ]);
  const complexGeneralized = new GeneralizedEigen(rotation, identity(2));
  assert.equal(complexGeneralized.kind, "general");
  const complexValues = complexGeneralized.eigenvalues();
  assert.equal(complexValues.length, 2);
  assert.ok(Math.abs(complexValues[0].abs() - 1) < 1e-9);
  assert.ok(Math.abs(complexValues[1].abs() - 1) < 1e-9);
  const vectors = complexGeneralized.complexEigenvectors();
  for (let index = 0; index < 2; index++) {
    const value = complexValues[index] as Complex;
    const vector = vectors[index] as Complex[];
    for (let row = 0; row < 2; row++) {
      let product = new Complex(0, 0);
      for (let column = 0; column < 2; column++) {
        product = product.add(
          (vector[column] as Complex).scale(rotation.get(row, column)),
        );
      }
      const expected = (vector[row] as Complex).mul(value);
      assert.ok(
        product.sub(expected).abs() < 1e-8,
        `row ${row}: ${product.toString()} vs ${expected.toString()}`,
      );
    }
  }
  assert.throws(() => complexGeneralized.realEigenvalues(), Error);
  assert.equal(complexGeneralized.validate(), true);

  const realGeneral = new GeneralizedEigen(
    DenseMatrix.fromRows([
      [1, 2],
      [0, 3],
    ]),
    identity(2),
  );
  assert.equal(realGeneral.kind, "general");
  assertVectorClose(realGeneral.realEigenvalues(), [1, 3], 1e-9);
  assert.equal(realGeneral.validate(), true);

  assert.throws(
    () =>
      new GeneralizedEigen(
        a,
        DenseMatrix.fromRows([
          [1, 2],
          [2, 1],
        ]),
      ),
    NotPositiveDefiniteError,
  );
});

test("KrylovSubspace builds Lanczos and Arnoldi data, Ritz pairs, and GMRES states", () => {
  const symmetric = DenseMatrix.fromRows([
    [2, 1],
    [1, 2],
  ]);
  const lanczos = new KrylovSubspace(symmetric, {
    start: [1, 0],
    dimension: 2,
  });
  assert.equal(lanczos.mode, "lanczos");
  assert.equal(lanczos.dimension, 2);
  assert.equal(lanczos.requestedDimension, 2);
  assert.equal(lanczos.validate(), true);
  const basis = lanczos.basis();
  assertMatrixClose(multiply(transpose(basis), basis), identity(2), 1e-10);
  const projected = lanczos.projectedMatrix();
  assertMatrixClose(projected.transpose().toDense(), projected, 1e-10);
  assert.equal(lanczos.hessenberg().rows, 3);
  assert.equal(lanczos.hessenberg().columns, 2);
  const pairs = lanczos.realRitzPairs();
  assert.equal(pairs.length, 2);
  assert.ok(Math.abs((pairs[0]?.value as number) - 3) < 1e-9);
  assert.ok(Math.abs((pairs[1]?.value as number) - 1) < 1e-9);
  for (const pair of pairs) {
    const product = symmetric.matvec(pair.vector);
    const residual = product.map(
      (entry, index) => entry - pair.value * (pair.vector[index] as number),
    );
    assertVectorClose(residual, [0, 0], 1e-9);
  }
  const complexPairs = lanczos.complexRitzPairs();
  assert.equal(complexPairs.length, 2);
  assert.ok(complexPairs.every((pair) => pair.residual < 1e-9));

  const gmres = lanczos.gmresState();
  assert.equal(gmres.status, "converged");
  assert.ok(gmres.residual < 1e-9);
  const b = new Float64Array([1, 0]);
  assert.ok(
    Math.hypot(
      ...symmetric.matvec(gmres.solution).map((entry, index) => entry - (b[index] as number)),
    ) < 1e-9,
  );

  const nonsymmetric = DenseMatrix.fromRows([
    [1, 2, 3],
    [0, 4, 5],
    [0, 0, 6],
  ]);
  const arnoldi = new KrylovSubspace(nonsymmetric, {
    start: [1, 1, 1],
    dimension: 3,
  });
  assert.equal(arnoldi.mode, "arnoldi");
  assert.equal(arnoldi.validate(), true);
  const arnoldiBasis = arnoldi.basis();
  assertMatrixClose(
    multiply(transpose(arnoldiBasis), arnoldiBasis),
    identity(3),
    1e-9,
  );
  const arnoldiH = arnoldi.hessenberg();
  assert.equal(arnoldiH.rows, 4);
  assert.equal(arnoldiH.columns, 3);
  const projectedArnoldi = arnoldi.projectedMatrix();
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < row - 1; column++) {
      assert.ok(Math.abs(projectedArnoldi.get(row, column)) < 1e-9);
    }
  }
  const arnoldiPairs = arnoldi.complexRitzPairs();
  assert.equal(arnoldiPairs.length, 3);
  assert.ok(arnoldiPairs.every((pair) => pair.residual < 1e-8));

  const sparse = SparseMatrix.fromCOO(2, 2, [
    [0, 0, 2],
    [0, 1, 1],
    [1, 0, 1],
    [1, 1, 2],
  ]);
  const sparseKrylov = new KrylovSubspace(sparse, {
    start: [1, 0],
    dimension: 2,
  });
  assert.equal(sparseKrylov.mode, "lanczos");
  assert.equal(sparseKrylov.validate(), true);

  const identityKrylov = new KrylovSubspace(identity(2), {
    start: [1, 0],
    dimension: 2,
  });
  assert.equal(identityKrylov.dimension, 1);
  assert.equal(identityKrylov.breakdown, true);
  assert.equal(identityKrylov.validate(), true);
  const onePair = identityKrylov.realRitzPairs();
  assert.equal(onePair.length, 1);
  assert.ok(Math.abs((onePair[0]?.value as number) - 1) < 1e-10);

  const positional = new KrylovSubspace(symmetric, [1, 0], 1);
  assert.equal(positional.dimension, 1);
  assert.equal(positional.validate(), true);

  const roundTripped = KrylovSubspace.deserialize(arnoldi.serialize());
  assertMatrixClose(roundTripped.basis(), arnoldi.basis(), 1e-12);
  assertMatrixClose(roundTripped.hessenberg(), arnoldi.hessenberg(), 1e-12);
  assert.equal(roundTripped.validate(), true);

  assert.throws(
    () =>
      new KrylovSubspace(nonsymmetric, {
        start: [1, 0, 0],
        dimension: 2,
        mode: "lanczos",
      }),
    NotSymmetricMatrixError,
  );
  assert.throws(
    () =>
      new KrylovSubspace(symmetric, {
        start: [0, 0],
        dimension: 2,
      }),
    RangeError,
  );
  assert.throws(
    () =>
      new KrylovSubspace(symmetric, {
        start: [1, 0],
        dimension: 3,
      }),
    RangeError,
  );
});
