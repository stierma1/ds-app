import test from "node:test";
import assert from "node:assert/strict";
import {
  BlockSparseMatrix,
  SchurComplementSolver,
  SE3,
  SO3,
} from "../../src/vision/index.ts";
import { DenseMatrix } from "../../src/numeric/dense.ts";
import { LUFactorization } from "../../src/numeric/lu.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function maxAbsDifference(a: ArrayLike<number>, b: ArrayLike<number>): number {
  assert.equal(a.length, b.length);
  let maximum = 0;
  for (let index = 0; index < a.length; index++) {
    maximum = Math.max(
      maximum,
      Math.abs((a[index] as number) - (b[index] as number)),
    );
  }
  return maximum;
}

function multiply4x4(a: ArrayLike<number>, b: ArrayLike<number>): Float64Array {
  const result = new Float64Array(16);
  for (let row = 0; row < 4; row++) {
    for (let column = 0; column < 4; column++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) {
        sum +=
          (a[row * 4 + k] as number) * (b[k * 4 + column] as number);
      }
      result[row * 4 + column] = sum;
    }
  }
  return result;
}

function multiply6(matrix: ArrayLike<number>, vector: ArrayLike<number>): Float64Array {
  const result = new Float64Array(6);
  for (let row = 0; row < 6; row++) {
    let sum = 0;
    for (let column = 0; column < 6; column++) {
      sum +=
        (matrix[row * 6 + column] as number) * (vector[column] as number);
    }
    result[row] = sum;
  }
  return result;
}

test("SO3 exp/log, composition, inverse, matrix, interpolation, and serialization", () => {
  const identity = SO3.identity();
  assert.deepEqual(identity.quaternion, [1, 0, 0, 0]);
  assert.deepEqual(identity.log(), [0, 0, 0]);
  assert.ok(identity.equals(SO3.exp([0, 0, 0])));
  assert.equal(identity.validate(), true);

  const omegas = [
    [0, 0, 0],
    [1e-10, -2e-10, 3e-10],
    [0.3, -0.4, 0.5],
    [Math.PI, 0, 0],
    [0, Math.PI, 0],
    [0.5, 0.5, 0.5],
  ] as const;
  for (const omega of omegas) {
    const rotation = SO3.exp(omega);
    assert.equal(rotation.validate(), true);
    const length = Math.hypot(omega[0], omega[1], omega[2]);
    if (length === 0) {
      assert.deepEqual(rotation.log(), [0, 0, 0]);
    } else {
      const recovered = rotation.log();
      if (Math.abs(length - Math.PI) < 1e-12) {
        assert.ok(Math.abs(Math.hypot(...recovered) - Math.PI) < 1e-12);
        const firstNonZero = recovered.find((value) => Math.abs(value) > 1e-12);
        assert.ok((firstNonZero ?? 0) > 0);
      } else {
        assert.ok(maxAbsDifference(recovered, omega) < 1e-10);
      }
      assert.ok(SO3.exp(recovered).angleTo(rotation) < 1e-9);
    }
  }

  const negativePi = SO3.exp([-Math.PI, 0, 0]).log();
  assert.ok(negativePi[0] > 0);
  assert.ok(Math.abs(negativePi[0] - Math.PI) < 1e-12);

  const a = SO3.exp([0.2, -0.3, 0.4]);
  const b = SO3.exp([-0.5, 0.1, 0.2]);
  const c = SO3.exp([0.7, 0.2, -0.1]);
  const abc = a.compose(b).compose(c);
  const aBC = a.compose(b.compose(c));
  assert.ok(abc.equals(aBC, 1e-9));
  assert.ok(a.compose(a.inverse()).equals(SO3.identity(), 1e-12));
  assert.ok(a.inverse().compose(a).equals(SO3.identity(), 1e-12));

  const point = [1, -2, 3] as const;
  const rotated = a.apply(point);
  const matrix = a.matrix();
  const byMatrix = [
    matrix[0] * point[0] + matrix[1] * point[1] + matrix[2] * point[2],
    matrix[3] * point[0] + matrix[4] * point[1] + matrix[5] * point[2],
    matrix[6] * point[0] + matrix[7] * point[1] + matrix[8] * point[2],
  ];
  assert.ok(maxAbsDifference(rotated, byMatrix) < 1e-12);
  assert.ok(maxAbsDifference(a.adjoint(), matrix) === 0);

  const midpoint = a.interpolate(b, 0.5);
  const separation = a.angleTo(b);
  assert.ok(Math.abs(midpoint.angleTo(a) - separation / 2) < 1e-9);
  assert.ok(Math.abs(midpoint.angleTo(b) - separation / 2) < 1e-9);
  assert.ok(a.angleTo(b) < Math.PI + 1e-12);
  assert.ok(a.interpolate(b, 0).equals(a, 1e-12));
  assert.ok(a.interpolate(b, 1).equals(b, 1e-12));

  const noisy = new Float64Array([
    1.02, 0.01, -0.02,
    -0.01, 0.99, 0.03,
    0.02, -0.03, 1.01,
  ]);
  const projected = SO3.fromMatrix(noisy, { project: true });
  assert.equal(projected.validate(), true);
  const projectedMatrix = projected.matrix();
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 3; column++) {
      assert.ok(Math.abs(projectedMatrix[row * 3 + column] - noisy[row * 3 + column]) < 0.1);
    }
  }
  assert.throws(() => SO3.fromMatrix(noisy), RangeError);
  const reflection = new Float64Array([
    1, 0, 0,
    0, 1, 0,
    0, 0, -1,
  ]);
  assert.throws(() => SO3.fromMatrix(reflection), RangeError);
  assert.equal(SO3.fromMatrix(reflection, { project: true }).validate(), true);

  const restored = SO3.deserialize(a.serialize());
  assert.ok(restored.equals(a, 1e-12));
  assert.equal(restored.validate(), true);
  assert.throws(
    () => SO3.deserialize({ type: "SO3", version: 1, quaternion: [2, 0, 0, 0] }),
    TypeError,
  );

  const corrupt = SO3.identity();
  (corrupt.quaternion as unknown as number[])[0] = 2;
  assert.notEqual(corrupt.validate(), true);
});

test("SE3 exp/log, composition, matrix, adjoint, interpolation, and serialization", () => {
  const identity = SE3.identity();
  assert.equal(identity.validate(), true);
  assert.deepEqual(identity.log(), [0, 0, 0, 0, 0, 0]);

  const xis = [
    [0, 0, 0, 0, 0, 0],
    [1e-10, -2e-10, 5e-10, 3e-10, -1e-10, 2e-10],
    [0.1, -0.2, 0.3, 0.2, 0.3, -0.1],
    [2, -1, 0.5, Math.PI, 0, 0],
  ] as const;
  for (const xi of xis) {
    const pose = SE3.exp(xi);
    assert.equal(pose.validate(), true);
    const recovered = pose.log();
    assert.ok(maxAbsDifference(recovered, xi) < 1e-8 || Math.hypot(xi[3], xi[4], xi[5]) === Math.PI);
    assert.ok(SE3.exp(recovered).equals(pose, 1e-8));
  }

  const a = SE3.exp([0.3, -0.4, 0.5, 0.2, -0.1, 0.3]);
  const b = SE3.exp([-0.2, 0.5, 0.1, -0.4, 0.2, 0.1]);
  const c = SE3.exp([0.1, 0.2, -0.3, 0.5, 0.1, -0.2]);
  assert.ok(a.compose(b).compose(c).equals(a.compose(b.compose(c)), 1e-9));
  assert.ok(a.compose(a.inverse()).equals(SE3.identity(), 1e-10));
  assert.ok(a.inverse().compose(a).equals(SE3.identity(), 1e-10));

  const point = [1, 2, -3] as const;
  const applied = a.apply(point);
  const matrix = a.matrix();
  const byMatrix = [
    matrix[0] * point[0] + matrix[1] * point[1] + matrix[2] * point[2] + matrix[3],
    matrix[4] * point[0] + matrix[5] * point[1] + matrix[6] * point[2] + matrix[7],
    matrix[8] * point[0] + matrix[9] * point[1] + matrix[10] * point[2] + matrix[11],
  ];
  assert.ok(maxAbsDifference(applied, byMatrix) < 1e-12);

  const recovered = SE3.fromMatrix(matrix);
  assert.ok(recovered.equals(a, 1e-10));
  assert.ok(SE3.fromMatrix(matrix.slice(0, 12)).equals(a, 1e-10));
  const fromDense = SE3.fromMatrix(new DenseMatrix(4, 4, matrix));
  assert.ok(fromDense.equals(a, 1e-10));
  const badBottom = new Float64Array(matrix);
  badBottom[15] = 2;
  assert.throws(() => SE3.fromMatrix(badBottom), RangeError);

  const epsilon = 1e-6;
  const xi = [0.2, -0.1, 0.3, 0.4, -0.2, 0.1] as const;
  const adjointTwist = multiply6(a.adjoint(), xi);
  const conjugated = a
    .compose(SE3.exp([
      xi[0] * epsilon,
      xi[1] * epsilon,
      xi[2] * epsilon,
      xi[3] * epsilon,
      xi[4] * epsilon,
      xi[5] * epsilon,
    ]))
    .compose(a.inverse())
    .log();
  const scaled = conjugated.map((value) => value / epsilon);
  assert.ok(maxAbsDifference(adjointTwist, scaled) < 1e-6);

  const matrixComposition = multiply4x4(a.matrix(), b.matrix());
  assert.ok(maxAbsDifference(a.compose(b).matrix(), matrixComposition) < 1e-12);

  assert.ok(a.interpolate(b, 0).equals(a, 1e-10));
  assert.ok(a.interpolate(b, 1).equals(b, 1e-10));

  assert.ok(SE3.exp(identity.log()).equals(identity, 1e-12));

  const restored = SE3.deserialize(a.serialize());
  assert.ok(restored.equals(a, 1e-12));
  assert.throws(
    () => SE3.deserialize({ type: "SE3", version: 1, quaternion: [1, 0, 0, 0] }),
    TypeError,
  );
  const corrupt = SE3.identity();
  (corrupt.translation as unknown as number[])[0] = Number.NaN;
  assert.notEqual(corrupt.validate(), true);
});

test("BlockSparseMatrix blocks, matvec, transpose, conversions, normal equations, validation, and serialization", () => {
  const matrix = new BlockSparseMatrix([2, 1], [3, 2]);
  assert.equal(matrix.rows, 3);
  assert.equal(matrix.columns, 5);
  assert.equal(matrix.format, "block-sparse");
  assert.equal(matrix.blockRows, 2);
  assert.equal(matrix.blockColumns, 2);
  const values = [1, 2, 3, 4, 5, 6];
  matrix.addBlock(0, 0, values);
  matrix.addBlock(0, 0, values);
  assert.deepEqual(Array.from(matrix.block(0, 0) as Float64Array), [2, 4, 6, 8, 10, 12]);
  assert.equal(matrix.block(1, 1), undefined);
  assert.deepEqual(Array.from(matrix.blocksInRow(0)), [0]);
  assert.deepEqual(Array.from(matrix.blocksInRow(1)), []);
  assert.equal(matrix.get(1, 2), 12);
  assert.equal(matrix.get(2, 4), 0);
  assert.throws(() => matrix.get(3, 0), RangeError);
  assert.throws(() => matrix.addBlock(0, 0, [1, 2]), RangeError);

  const second = [10, 20, 30];
  matrix.addBlock(1, 0, second);
  const point = [1, -1, 2, 0.5, 3];
  const expected = new Float64Array(3);
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 5; column++) {
      expected[row] = (expected[row] as number) + matrix.get(row, column) * (point[column] as number);
    }
  }
  assert.ok(maxAbsDifference(matrix.matvec(point), expected) < 1e-12);
  const out = new Float64Array(3);
  assert.equal(matrix.matvec(point, out), out);
  assert.ok(maxAbsDifference(out, expected) < 1e-12);

  const transposed = matrix.transpose();
  assert.equal(transposed.rows, 5);
  assert.equal(transposed.columns, 3);
  const transposedPoint = [1, 2, -1];
  const expectedTransposePoint = new Float64Array(5);
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 5; column++) {
      const value = matrix.get(row, column);
      expectedTransposePoint[column] =
        (expectedTransposePoint[column] as number) +
        value * (transposedPoint[row] as number);
    }
  }
  assert.ok(maxAbsDifference(matrix.transposeMatvec(transposedPoint), expectedTransposePoint) < 1e-12);
  assert.ok(maxAbsDifference(transposed.matvec(transposedPoint), expectedTransposePoint) < 1e-12);
  const dense = matrix.toDense();
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 5; column++) {
      const value = dense.get(row, column);
      const sparseValue = matrix.toSparse().get(row, column);
      const transposedValue = transposed.get(column, row);
      assert.equal(value, matrix.get(row, column));
      assert.equal(sparseValue, matrix.get(row, column));
      assert.equal(transposedValue, matrix.get(row, column));
    }
  }
  assert.equal(matrix.validate(), true);
  const restored = BlockSparseMatrix.deserialize(matrix.serialize());
  assert.equal(restored.validate(), true);
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 5; column++) {
      assert.equal(restored.get(row, column), matrix.get(row, column));
    }
  }

  const random = seeded(13);
  const jacobian = new BlockSparseMatrix([2, 2, 2, 2], [2, 2, 2]);
  for (let br = 0; br < 4; br++) {
    for (let bc = 0; bc < 3; bc++) {
      if ((br + bc) % 2 === 0 || br === bc) {
        const block = new Float64Array(4);
        for (let index = 0; index < 4; index++) {
          block[index] = Math.round((random() * 4 - 2) * 4) / 4;
        }
        jacobian.addBlock(br, bc, block);
      }
    }
  }
  const normal = jacobian.normalEquations();
  assert.equal(normal.format, "block-sparse");
  assert.equal(normal.rows, 6);
  assert.equal(normal.columns, 6);
  const jacobianDense = jacobian.toDense();
  const expectedNormal = new Float64Array(36);
  for (let row = 0; row < 6; row++) {
    for (let column = 0; column < 6; column++) {
      let sum = 0;
      for (let k = 0; k < 8; k++) {
        sum += jacobianDense.get(k, row) * jacobianDense.get(k, column);
      }
      expectedNormal[row * 6 + column] = sum;
    }
  }
  const normalDense = normal.toDense().toArray();
  assert.ok(maxAbsDifference(normalDense, expectedNormal) < 1e-9);
  assert.equal(normal.validate(), true);
  const normalRestored = BlockSparseMatrix.deserialize(normal.serialize());
  assert.equal(normalRestored.validate(), true);
  assert.ok(maxAbsDifference(normalRestored.toDense().toArray(), expectedNormal) < 1e-9);
  assert.ok(
    maxAbsDifference(
      normal.matvec([1, 2, 3, 4, 5, 6]),
      normalRestored.matvec([1, 2, 3, 4, 5, 6]),
    ) < 1e-9,
  );

  const corruptBlock = matrix.block(0, 0) as Float64Array;
  corruptBlock[0] = Number.NaN;
  assert.notEqual(matrix.validate(), true);

  const asymmetric = normal.block(0, 0) as Float64Array;
  asymmetric[1] = (asymmetric[1] as number) + 100;
  assert.notEqual(normal.validate(), true);

  const structured = new BlockSparseMatrix([6, 6, 3, 3], [6, 6, 3, 3]);
  structured.addBlock(0, 0, new Float64Array(36).fill(1));
  structured.addBlock(0, 1, new Float64Array(36).fill(0.5));
  structured.addBlock(1, 1, new Float64Array(36).fill(2));
  structured.addBlock(0, 2, new Float64Array(18).fill(0.1));
  structured.addBlock(2, 2, new Float64Array(9).fill(3));
  structured.addBlock(2, 3, new Float64Array(9).fill(0.2));
  structured.addBlock(3, 3, new Float64Array(9).fill(4));
  assert.throws(
    () =>
      new SchurComplementSolver({ eliminatedFrom: 2 }).solve(
        structured,
        new Float64Array(18),
      ),
    RangeError,
  );
});

test("SchurComplementSolver matches a dense LU solve for dense and CG methods", () => {
  const random = seeded(21);
  const rows = 12;
  const cameraSizes = [6, 6];
  const pointSizes = [3, 3, 3];
  const jacobian = new BlockSparseMatrix(
    new Array<number>(rows).fill(3),
    [...cameraSizes, ...pointSizes],
  );
  for (let observation = 0; observation < rows; observation++) {
    const camera = observation % 2;
    const point = observation % 3;
    const cameraBlock = new Float64Array(18);
    const pointBlock = new Float64Array(9);
    for (let index = 0; index < cameraBlock.length; index++) {
      cameraBlock[index] = random() - 0.5;
    }
    for (let index = 0; index < pointBlock.length; index++) {
      pointBlock[index] = random() - 0.5;
    }
    jacobian.addBlock(observation, camera, cameraBlock);
    jacobian.addBlock(observation, 2 + point, pointBlock);
  }
  const normal = jacobian.normalEquations();
  const gradient = new Float64Array(normal.rows);
  for (let index = 0; index < gradient.length; index++) {
    gradient[index] = random() - 0.5;
  }
  const total = normal.rows;

  for (const dampingMode of ["additive", "multiplicative"] as const) {
    const damping = 0.05;
    const dense = normal.toDense().toArray();
    for (let index = 0; index < total; index++) {
      const position = index * total + index;
      dense[position] =
        dampingMode === "multiplicative"
          ? (dense[position] as number) * (1 + damping)
          : (dense[position] as number) + damping;
    }
    const expected = new LUFactorization(
      new DenseMatrix(total, total, dense),
    ).solve(gradient);

    for (const method of ["dense-cholesky", "conjugate-gradient"] as const) {
      const solver = new SchurComplementSolver({
        eliminatedFrom: 2,
        method,
        tolerance: 1e-12,
        maxIterations: 2000,
      });
      const result = solver.solve(normal, gradient, { damping, dampingMode });
      assert.equal(result.status, "converged");
      assert.equal(result.reducedSize, 12);
      assert.equal(result.step.length, total);
      assert.ok(
        maxAbsDifference(result.step, expected) < 1e-6,
        `${method} ${dampingMode} step mismatch: ${maxAbsDifference(result.step, expected)}`,
      );
    }
  }

  const singular = new BlockSparseMatrix([1, 1], [1, 1]);
  singular.addBlock(0, 0, [1]);
  singular.addBlock(1, 1, [0]);
  const failed = new SchurComplementSolver({ eliminatedFrom: 1 }).solve(
    singular,
    [1, 1],
  );
  assert.equal(failed.status, "breakdown");
  assert.ok(maxAbsDifference(failed.step, [0, 0]) === 0);

  const diagonalOnly = new BlockSparseMatrix([2, 1], [2, 1]);
  diagonalOnly.addBlock(0, 0, [4, 1, 1, 5]);
  diagonalOnly.addBlock(0, 1, [1, 2]);
  diagonalOnly.addBlock(1, 1, [3]);
  const direct = new SchurComplementSolver({ eliminatedFrom: 1 });
  const result = direct.solve(diagonalOnly, [1, 2, 3]);
  assert.equal(result.status, "converged");
  const check = diagonalOnly.toDense().matvec(result.step);
  assert.ok(maxAbsDifference(check, [1, 2, 3]) < 1e-10);
});
