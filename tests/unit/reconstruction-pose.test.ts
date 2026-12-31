import test from "node:test";
import assert from "node:assert/strict";
import {
  decomposeEssential,
  fivePointEssential,
  selectPoseByCheirality,
  sevenPointFundamental,
  triangulate,
} from "../../src/reconstruction/index.ts";
import { SE3 } from "../../src/vision/se3.ts";
import { SO3 } from "../../src/vision/so3.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function randomNormal(random: () => number): number {
  let u = 0;
  let v = 0;
  while (u === 0) {
    u = random();
  }
  while (v === 0) {
    v = random();
  }
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function essentialFromPose(pose: SE3): Float64Array {
  const inverse = pose.inverse();
  const rotation = inverse.rotation.matrix();
  const translation = inverse.translation;
  const tx = translation[0];
  const ty = translation[1];
  const tz = translation[2];
  const skew = [0, -tz, ty, tz, 0, -tx, -ty, tx, 0];
  const essential = new Float64Array(9);
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 3; column++) {
      let sum = 0;
      for (let k = 0; k < 3; k++) {
        sum += (skew[row * 3 + k] as number) *
          (rotation[k * 3 + column] as number);
      }
      essential[row * 3 + column] = sum;
    }
  }
  const norm = Math.hypot(...essential);
  const target = Math.SQRT2 / norm;
  for (let index = 0; index < 9; index++) {
    essential[index] = (essential[index] as number) * target;
  }
  return essential;
}

function essentialDistance(a: Float64Array, b: Float64Array): number {
  let same = 0;
  let opposite = 0;
  for (let index = 0; index < 9; index++) {
    same += ((a[index] as number) - (b[index] as number)) ** 2;
    opposite += ((a[index] as number) + (b[index] as number)) ** 2;
  }
  return Math.sqrt(Math.min(same, opposite));
}

function epipolarResidual(
  matrix: Float64Array,
  a: Float64Array,
  b: Float64Array,
): number {
  let maximum = 0;
  for (let index = 0; index < a.length / 2; index++) {
    const ax = a[index * 2] as number;
    const ay = a[index * 2 + 1] as number;
    const bx = b[index * 2] as number;
    const by = b[index * 2 + 1] as number;
    const value =
      bx *
        ((matrix[0] as number) * ax +
          (matrix[1] as number) * ay +
          (matrix[2] as number)) +
      by *
        ((matrix[3] as number) * ax +
          (matrix[4] as number) * ay +
          (matrix[5] as number)) +
      (matrix[6] as number) * ax +
      (matrix[7] as number) * ay +
      (matrix[8] as number);
    maximum = Math.max(maximum, Math.abs(value));
  }
  return maximum;
}

function checkEssential(matrix: Float64Array): void {
  const norm = Math.hypot(...matrix);
  assert.ok(Math.abs(norm - Math.SQRT2) < 1e-9);
  const determinant =
    (matrix[0] as number) *
      ((matrix[4] as number) * (matrix[8] as number) -
        (matrix[5] as number) * (matrix[7] as number)) -
    (matrix[1] as number) *
      ((matrix[3] as number) * (matrix[8] as number) -
        (matrix[5] as number) * (matrix[6] as number)) +
    (matrix[2] as number) *
      ((matrix[3] as number) * (matrix[7] as number) -
        (matrix[4] as number) * (matrix[6] as number));
  assert.ok(Math.abs(determinant) < 1e-9);
  const trace =
    (matrix[0] as number) ** 2 +
    (matrix[1] as number) ** 2 +
    (matrix[2] as number) ** 2 +
    (matrix[3] as number) ** 2 +
    (matrix[4] as number) ** 2 +
    (matrix[5] as number) ** 2 +
    (matrix[6] as number) ** 2 +
    (matrix[7] as number) ** 2 +
    (matrix[8] as number) ** 2;
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 3; column++) {
      let value = 0;
      for (let k = 0; k < 3; k++) {
        for (let l = 0; l < 3; l++) {
          value +=
            (matrix[row * 3 + k] as number) *
            (matrix[l * 3 + k] as number) *
            (matrix[l * 3 + column] as number);
        }
      }
      assert.ok(
        Math.abs(2 * value - trace * (matrix[row * 3 + column] as number)) <
          1e-9,
      );
    }
  }
}

function makeCorrespondences(
  pose: SE3,
  count: number,
  random: () => number,
  inFrontOnly = true,
): { a: Float64Array; b: Float64Array; points: number[][] } {
  const inverse = pose.inverse();
  const a: number[] = [];
  const b: number[] = [];
  const points: number[][] = [];
  while (points.length < count) {
    const point = [
      randomNormal(random) * 2,
      randomNormal(random) * 2,
      1 + random() * 4,
    ];
    const second = inverse.apply(point as [number, number, number]);
    if (
      (inFrontOnly && (point[2] as number) <= 0.1) ||
      second[2] <= 0.1
    ) {
      continue;
    }
    points.push(point);
    a.push((point[0] as number) / (point[2] as number));
    a.push((point[1] as number) / (point[2] as number));
    b.push(second[0] / second[2]);
    b.push(second[1] / second[2]);
  }
  return { a: new Float64Array(a), b: new Float64Array(b), points };
}

test("fivePointEssential recovers ground truth and both solvers agree", () => {
  const random = seeded(2026);
  for (let trial = 0; trial < 60; trial++) {
    const pose = new SE3(
      SO3.exp([
        randomNormal(random) * 0.4,
        randomNormal(random) * 0.4,
        randomNormal(random) * 0.4,
      ]),
      [randomNormal(random), randomNormal(random), randomNormal(random)],
    );
    const truth = essentialFromPose(pose);
    const { a, b } = makeCorrespondences(pose, 5, random);
    const sturm = fivePointEssential.solve({ a, b });
    const action = fivePointEssential.solve(
      { a, b },
      undefined,
      { method: "action-matrix" },
    );
    assert.equal(sturm.status, "converged");
    assert.equal(action.status, "converged");
    assert.ok(sturm.models.length > 0);
    assert.ok(sturm.models.length <= 10);
    assert.equal(sturm.models.length, action.models.length);
    assert.ok(
      sturm.models.some((model) => essentialDistance(model, truth) < 1e-8),
      `trial ${trial} did not recover the true essential matrix`,
    );
    for (const model of sturm.models) {
      checkEssential(model);
      assert.ok(epipolarResidual(model, a, b) <= 1e-9);
      assert.ok(
        action.models.some(
          (other) => essentialDistance(model, other) <= 1e-8,
        ),
      );
    }
    for (const model of action.models) {
      checkEssential(model);
      assert.ok(epipolarResidual(model, a, b) <= 1e-9);
      assert.ok(
        sturm.models.some(
          (other) => essentialDistance(model, other) <= 1e-8,
        ),
      );
    }
  }
});

test("fivePointEssential sample selection, polish off, and validation", () => {
  const random = seeded(42);
  const pose = new SE3(SO3.exp([0.2, -0.3, 0.1]), [0.5, 0.1, 0.2]);
  const truth = essentialFromPose(pose);
  const { a, b } = makeCorrespondences(pose, 8, random);
  const solveWithSample = fivePointEssential.solve(
    { a, b },
    [7, 5, 3, 1, 0],
    { polish: false },
  );
  assert.equal(solveWithSample.status, "converged");
  assert.ok(
    solveWithSample.models.some(
      (model) => essentialDistance(model, truth) < 1e-8,
    ),
  );
  assert.equal(fivePointEssential.sampleSize, 5);
  assert.equal(fivePointEssential.maxSolutions, 10);

  assert.throws(() => fivePointEssential.solve({ a: new Float64Array(8), b: new Float64Array(8) }), RangeError);
  assert.throws(
    () => fivePointEssential.solve({ a: new Float64Array([NaN, 0, 1, 0, 0, 1, 1, 1, 2, 2]), b }),
    TypeError,
  );
  assert.throws(() => fivePointEssential.solve({ a, b }, [0, 1, 2, 3, 3]), RangeError);
  assert.throws(() => fivePointEssential.solve({ a, b }, [0, 1, 2, 3]), RangeError);
  assert.throws(() => fivePointEssential.solve({ a, b }, [0, 1, 2, 3, 8]), RangeError);
  assert.throws(
    () => fivePointEssential.solve({ a, b }, [0, 1, 2, 3, 4], { method: "bad" as "sturm" }),
    TypeError,
  );

  const degenerate = fivePointEssential.solve({
    a: new Float64Array(10).fill(0.25),
    b: new Float64Array(10).fill(0.5),
  });
  assert.equal(degenerate.status, "degenerate");
  assert.deepEqual(degenerate.models, []);
});

test("sevenPointFundamental recovers the true fundamental matrix", () => {
  const random = seeded(77);
  for (let trial = 0; trial < 30; trial++) {
    const pose = new SE3(
      SO3.exp([
        randomNormal(random) * 0.4,
        randomNormal(random) * 0.4,
        randomNormal(random) * 0.4,
      ]),
      [randomNormal(random) * 0.5, randomNormal(random) * 0.5, randomNormal(random) * 0.5],
    );
    const { a, b } = makeCorrespondences(pose, 7, random);
    const truth = essentialFromPose(pose);
    const truthNorm = Math.hypot(...truth);
    const normalizedTruth = truth.map((value) => value / truthNorm);
    const result = sevenPointFundamental.solve({ a, b });
    assert.equal(result.status, "converged");
    assert.ok(result.models.length === 1 || result.models.length === 3);
    let found = false;
    for (const matrix of result.models) {
      assert.ok(Math.abs(Math.hypot(...matrix) - 1) < 1e-9);
      assert.ok(epipolarResidual(matrix, a, b) < 1e-9);
      let same = 0;
      let opposite = 0;
      for (let index = 0; index < 9; index++) {
        same += ((matrix[index] as number) - (normalizedTruth[index] as number)) ** 2;
        opposite += ((matrix[index] as number) + (normalizedTruth[index] as number)) ** 2;
      }
      if (Math.sqrt(Math.min(same, opposite)) < 1e-8) {
        found = true;
      }
    }
    assert.ok(found);
  }
  assert.equal(sevenPointFundamental.sampleSize, 7);
  assert.equal(sevenPointFundamental.maxSolutions, 3);
  const degenerate = sevenPointFundamental.solve({
    a: new Float64Array(14),
    b: new Float64Array(14),
  });
  assert.equal(degenerate.status, "degenerate");
});

test("decomposeEssential, cheirality selection, and triangulation", () => {
  const random = seeded(123);
  const pose = new SE3(SO3.exp([0.15, -0.2, 0.08]), [0.6, 0.15, -0.25]);
  const essential = essentialFromPose(pose);
  const { a, b, points } = makeCorrespondences(pose, 12, random);
  const candidates = decomposeEssential(essential);
  assert.equal(candidates.length, 4);
  for (const candidate of candidates) {
    assert.ok(
      Math.abs(Math.hypot(...candidate.translation) - 1) < 1e-12,
    );
    const rotation = candidate.rotation.matrix();
    const determinant =
      (rotation[0] as number) *
        ((rotation[4] as number) * (rotation[8] as number) -
          (rotation[5] as number) * (rotation[7] as number)) -
      (rotation[1] as number) *
        ((rotation[3] as number) * (rotation[8] as number) -
          (rotation[5] as number) * (rotation[6] as number)) +
      (rotation[2] as number) *
        ((rotation[3] as number) * (rotation[7] as number) -
          (rotation[4] as number) * (rotation[6] as number));
    assert.ok(Math.abs(determinant - 1) < 1e-9);
  }

  const selected = selectPoseByCheirality(essential, { a, b });
  assert.equal(selected.status, "converged");
  assert.ok(selected.inFront >= 6);
  const trueTranslation = pose.translation;
  const trueLength = Math.hypot(...trueTranslation);
  for (let index = 0; index < 3; index++) {
    assert.ok(
      Math.abs(
        (selected.pose.translation[index] as number) -
          (trueTranslation[index] as number) / trueLength,
      ) < 1e-7,
    );
  }
  const q1 = selected.pose.rotation.quaternion;
  const q2 = pose.rotation.quaternion;
  const dot = Math.abs(
    q1[0] * q2[0] + q1[1] * q2[1] + q1[2] * q2[2] + q1[3] * q2[3],
  );
  assert.ok(2 * Math.acos(Math.min(1, dot)) < 1e-7);

  for (const method of ["dlt", "midpoint"] as const) {
    const result = triangulate(pose, { a, b }, undefined, { method });
    assert.equal(result.points.length, 36);
    assert.equal(result.depths1.length, 12);
    assert.equal(result.depths2.length, 12);
    for (let index = 0; index < 12; index++) {
      const expected = points[index] as number[];
      assert.ok(
        Math.hypot(
          (result.points[index * 3] as number) - (expected[0] as number),
          (result.points[index * 3 + 1] as number) - (expected[1] as number),
          (result.points[index * 3 + 2] as number) - (expected[2] as number),
        ) < 1e-8,
      );
      assert.ok((result.depths1[index] as number) > 0);
      assert.ok((result.depths2[index] as number) > 0);
    }
  }

  const subset = triangulate(pose, { a, b }, [3, 1]);
  assert.equal(subset.points.length, 6);
  assert.equal(subset.depths1.length, 2);
  const optionsOnly = triangulate(pose, { a, b }, { method: "midpoint" });
  assert.equal(optionsOnly.points.length, 36);

  const parallel = triangulate(new SE3(SO3.identity(), [1, 0, 0]), {
    a: new Float64Array([0, 0]),
    b: new Float64Array([0, 0]),
  });
  assert.deepEqual(Array.from(parallel.points), [Infinity, Infinity, Infinity]);
  assert.deepEqual(Array.from(parallel.depths1), [Infinity]);
  assert.deepEqual(Array.from(parallel.depths2), [Infinity]);

  const degenerateSelection = selectPoseByCheirality(essential, { a, b }, []);
  assert.equal(degenerateSelection.status, "degenerate");
});
