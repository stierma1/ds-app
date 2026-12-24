import test from "node:test";
import assert from "node:assert/strict";

import {
  AdaptiveQuadrature,
  BiCGSTAB,
  ConjugateGradient,
  DormandPrinceIntegrator,
  GaussKronrodRule,
  GaussLegendreRule,
  GMRES,
  ImplicitEulerIntegrator,
  JacobiPreconditioner,
  RK4Integrator,
  SparseMatrix,
  SparseMatrixBuilder,
  adaptiveQuadrature,
  bicgstab,
  conjugateGradient,
  dormandPrince,
  gaussKronrod,
  gaussKronrodRule,
  gaussLegendre,
  gaussLegendreRule,
  gmres,
  implicitEuler,
  rk4,
} from "../../src/numeric/index.ts";

function assertClose(
  actual: number,
  expected: number,
  tolerance = 1e-9,
  label = "",
): void {
  assert.ok(
    Math.abs(actual - expected) <= tolerance * Math.max(1, Math.abs(expected)),
    `${label}: ${actual} vs ${expected}`,
  );
}

function poisson1D(n: number): { matrix: SparseMatrix; exact: Float64Array } {
  const builder = new SparseMatrixBuilder(n, n);
  for (let index = 0; index < n; index++) {
    builder.add(index, index, 2);
    if (index > 0) builder.add(index, index - 1, -1);
    if (index + 1 < n) builder.add(index, index + 1, -1);
  }
  const exact = new Float64Array(n);
  for (let index = 0; index < n; index++) {
    exact[index] = Math.sin(((index + 1) * Math.PI) / (n + 1));
  }
  return { matrix: builder.build("csr"), exact };
}

function multiply(matrix: SparseMatrix, vector: Float64Array): Float64Array {
  return matrix.matvec(vector);
}

test("ConjugateGradient solves SPD sparse systems and reports residuals", () => {
  const n = 24;
  const { matrix, exact } = poisson1D(n);
  const b = multiply(matrix, exact);
  const result = conjugateGradient(matrix, b, { tolerance: 1e-12 });
  assert.equal(result.status, "converged");
  assert.equal(result.converged, true);
  assert.equal(result.method, "cg");
  assert.equal(result.value, result.solution);
  assert.equal(result.value, result.x);
  assert.equal(result.restarts, 0);
  assert.ok(result.iterations > 0 && result.iterations <= n + 2);
  assert.ok(result.residual <= 1e-12);
  assert.equal(result.history.length, result.iterations);
  for (let index = 0; index < n; index++) {
    assertClose(result.value[index], exact[index], 1e-8, `x[${index}]`);
  }
  const residual = multiply(matrix, result.value);
  assert.ok(Math.abs(residual[0] - b[0]) < 1e-8);

  const out = new Float64Array(n);
  const withOut = new ConjugateGradient(matrix).solve(b, out);
  assert.equal(withOut.value, out);
  const exactGuess = new ConjugateGradient(matrix).solve(b, {
    initialGuess: exact,
    tolerance: 1e-12,
  });
  assert.equal(exactGuess.status, "converged");
  assert.ok(exactGuess.iterations <= 1);

  const limited = conjugateGradient(matrix, b, {
    tolerance: 1e-14,
    maxIterations: 1,
  });
  assert.equal(limited.status, "maxIterations");
  assert.equal(limited.converged, false);
  assert.equal(limited.iterations, 1);
  assert.ok(limited.residual > 1e-14);
});

test("CG handles options, breakdown, validation, preconditioners, and serialization", () => {
  const { matrix, exact } = poisson1D(8);
  const b = multiply(matrix, exact);
  const jacobi = new JacobiPreconditioner(matrix);
  assert.equal(jacobi.validate(), true);
  assert.equal(jacobi.size, 8);
  const preconditioned = conjugateGradient(matrix, b, {
    preconditioner: "jacobi",
    tolerance: 1e-12,
  });
  assert.equal(preconditioned.status, "converged");
  assert.ok(preconditioned.residual <= 1e-12);
  const applied = jacobi.apply(new Float64Array(8).fill(2));
  for (let index = 0; index < 8; index++) {
    assertClose(applied[index], 1, 1e-14);
  }
  const restoredJacobi = JacobiPreconditioner.deserialize(jacobi.serialize());
  assert.equal(restoredJacobi.validate(), true);
  assert.equal(restoredJacobi.size, jacobi.size);
  const fromDiagonal = JacobiPreconditioner.fromDiagonal([2, 4, 0]);
  assert.equal(fromDiagonal.validate(), true);
  assert.deepEqual([...fromDiagonal.apply([2, 4, 5])], [1, 1, 5]);

  const custom = conjugateGradient(matrix, b, {
    preconditioner: (x) => {
      const out = new Float64Array(x.length);
      for (let index = 0; index < x.length; index++) {
        out[index] = (x[index] as number) / 2;
      }
      return out;
    },
  });
  assert.equal(custom.status, "converged");
  const objectPreconditioner = conjugateGradient(matrix, b, {
    preconditioner: { apply: (x) => x },
  });
  assert.equal(objectPreconditioner.status, "converged");

  const solver = ConjugateGradient.fromMatrix(matrix, { tolerance: 1e-11 });
  assert.equal(solver.validate(), true);
  assert.equal(solver.tolerance, 1e-11);
  const restored = ConjugateGradient.deserialize(solver.serialize());
  assert.equal(restored.validate(), true);
  assert.equal(restored.solve(b).status, "converged");
  const customSolver = new ConjugateGradient(matrix, { preconditioner: (x) => x });
  assert.throws(() => customSolver.serialize(), TypeError);

  const indefinite = SparseMatrix.fromCOO(2, 2, [
    [0, 0, 1],
    [0, 1, 2],
    [1, 0, 2],
    [1, 1, 1],
  ]);
  const broken = conjugateGradient(indefinite, [1, -1], { maxIterations: 10 });
  assert.equal(broken.status, "breakdown");
  assert.equal(broken.converged, false);

  assert.throws(() => conjugateGradient(SparseMatrix.fromCOO(2, 3, []), [1, 2]), RangeError);
  assert.throws(() => conjugateGradient(matrix, new Array(7).fill(1)), RangeError);
  assert.throws(
    () => conjugateGradient(matrix, new Array(8).fill(Number.NaN)),
    TypeError,
  );
  assert.throws(
    () => conjugateGradient(matrix, b, { initialGuess: [1, 2] }),
    RangeError,
  );
  assert.throws(() => conjugateGradient(matrix, b, { tolerance: -1 }), RangeError);
  assert.throws(() => conjugateGradient(matrix, b, { maxIterations: 0 }), RangeError);
  assert.throws(
    () => conjugateGradient(matrix, b, { preconditioner: "bogus" as "jacobi" }),
    TypeError,
  );

  const operator = {
    rows: 2,
    columns: 2,
    matvec: (x: ArrayLike<number>) => [2 * (x[0] as number), 3 * (x[1] as number)],
    get: (row: number, column: number) =>
      row === column ? (row === 0 ? 2 : 3) : 0,
  };
  const operatorResult = conjugateGradient(operator, [4, 9]);
  assert.equal(operatorResult.status, "converged");
  assertClose(operatorResult.x[0], 2, 1e-12);
  assertClose(operatorResult.x[1], 3, 1e-12);
});

test("GMRES solves general systems with restarts and reports status", () => {
  const n = 14;
  const entries: Array<[number, number, number]> = [];
  for (let row = 0; row < n; row++) {
    entries.push([row, row, 4]);
    if (row > 0) entries.push([row, row - 1, -1]);
    if (row + 1 < n) entries.push([row, row + 1, 2]);
    if (row > 2) entries.push([row, row - 3, 0.25]);
  }
  const matrix = SparseMatrix.fromCOO(n, n, entries);
  const exact = Float64Array.from({ length: n }, (_, index) => Math.cos(index + 1));
  const b = matrix.matvec(exact);
  const result = gmres(matrix, b, {
    tolerance: 1e-10,
    restart: 4,
    maxIterations: 200,
  });
  assert.equal(result.status, "converged");
  assert.equal(result.converged, true);
  assert.equal(result.method, "gmres");
  assert.ok(result.restarts >= 1);
  assert.ok(result.residual <= 1e-10);
  assert.equal(result.history.length, result.iterations);
  for (let index = 0; index < n; index++) {
    assertClose(result.value[index], exact[index], 1e-7, `x[${index}]`);
  }

  const preconditioned = gmres(matrix, b, {
    preconditioner: "jacobi",
    restart: 3,
    tolerance: 1e-10,
  });
  assert.equal(preconditioned.status, "converged");

  const limited = gmres(matrix, b, {
    restart: 2,
    maxIterations: 2,
    tolerance: 1e-14,
  });
  assert.equal(limited.status, "maxIterations");
  assert.equal(limited.iterations, 2);
  assert.equal(limited.converged, false);

  const solver = new GMRES(matrix, { restart: 5, tolerance: 1e-9 });
  assert.equal(solver.validate(), true);
  assert.equal(solver.restart, 5);
  const restored = GMRES.deserialize(solver.serialize());
  assert.equal(restored.validate(), true);
  assert.equal(restored.solve(b).status, "converged");
  const out = new Float64Array(n);
  assert.equal(solver.solve(b, out).value, out);

  assert.throws(
    () => gmres(matrix, b, { restart: 0 }),
    RangeError,
  );
  assert.throws(
    () => gmres(matrix, b, { reorthogonalize: "yes" as unknown as boolean }),
    TypeError,
  );
});

test("BiCGSTAB solves general systems and handles budget and breakdown", () => {
  const n = 16;
  const entries: Array<[number, number, number]> = [];
  for (let row = 0; row < n; row++) {
    entries.push([row, row, 5]);
    if (row > 0) entries.push([row, row - 1, -2]);
    if (row + 1 < n) entries.push([row, row + 1, 1.5]);
    if (row % 3 === 0) entries.push([row, (row + 5) % n, 0.4]);
  }
  const matrix = SparseMatrix.fromCOO(n, n, entries);
  const exact = Float64Array.from({ length: n }, (_, index) => Math.sin(index * 0.7 + 0.2));
  const b = matrix.matvec(exact);
  const result = bicgstab(matrix, b, { tolerance: 1e-11, maxIterations: 200 });
  assert.equal(result.status, "converged");
  assert.equal(result.converged, true);
  assert.equal(result.method, "bicgstab");
  assert.ok(result.residual <= 1e-11);
  for (let index = 0; index < n; index++) {
    assertClose(result.value[index], exact[index], 1e-7, `x[${index}]`);
  }
  const preconditioned = bicgstab(matrix, b, {
    preconditioner: "jacobi",
    tolerance: 1e-11,
  });
  assert.equal(preconditioned.status, "converged");

  const limited = bicgstab(matrix, b, { tolerance: 1e-15, maxIterations: 1 });
  assert.equal(limited.status, "maxIterations");
  assert.equal(limited.converged, false);
  assert.equal(limited.iterations, 1);

  const solver = new BiCGSTAB(matrix, { tolerance: 1e-9 });
  assert.equal(solver.validate(), true);
  const restored = BiCGSTAB.deserialize(solver.serialize());
  assert.equal(restored.validate(), true);
  assert.equal(restored.solve(b).status, "converged");

  const zero = SparseMatrix.fromCOO(2, 2, []);
  const broken = bicgstab(zero, [1, 2], { maxIterations: 5 });
  assert.equal(broken.status, "breakdown");
  assert.equal(broken.converged, false);
});

test("GaussLegendreRule provides accurate reusable nodes and weights", () => {
  for (let order = 1; order <= 8; order++) {
    const rule = gaussLegendreRule(order);
    assert.equal(rule.validate(), true);
    assert.equal(rule.order, order);
    assert.equal(rule.nodeCount, order);
    assert.equal(rule.exactDegree, 2 * order - 1);
    const nodes = rule.nodes;
    const weights = rule.weights;
    assert.equal(nodes.length, order);
    assert.equal(weights.length, order);
    for (let index = 1; index < order; index++) {
      assert.ok(nodes[index] > nodes[index - 1]);
    }
    let sum = 0;
    for (const weight of weights) sum += weight;
    assertClose(sum, 2, 1e-12, `weight sum ${order}`);
    const degree = 2 * order - 1;
    const exact = 1 / (degree + 1);
    assertClose(rule.apply((x) => x ** degree, 0, 1), exact, 1e-11, `degree ${degree}`);
  }
  const rule = new GaussLegendreRule(6);
  assertClose(rule.apply(Math.sin, 0, Math.PI), 2, 1e-8, "sin");
  const integrated = rule.integrate(Math.exp, 0, 1);
  assert.equal(integrated.status, "converged");
  assertClose(integrated.value, Math.E - 1, 1e-8, "exp");
  assert.equal(integrated.evaluations, 6);
  assert.equal(integrated.error, 0);
  assert.equal(integrated.intervals.length, 1);
  assert.equal(gaussLegendre(4).order, 4);
  const overload = gaussLegendre((x) => x ** 6, 0, 1, 4);
  assertClose(overload.value, 1 / 7, 1e-12, "overload");
  assert.equal(gaussLegendre((x) => x ** 2, 0, 1, { order: 2 }).status, "converged");
  const restored = GaussLegendreRule.deserialize(rule.serialize());
  assert.equal(restored.validate(), true);
  assert.equal(restored.order, 6);
  assert.equal(rule.integrate((x) => x, 2, 2).value, 0);
  assert.throws(() => new GaussLegendreRule(0), RangeError);
  assert.throws(() => new GaussLegendreRule(1.5), TypeError);
  assert.throws(() => new GaussLegendreRule(1000), RangeError);
  assert.throws(() => rule.apply((x) => Number.NaN, 0, 1), TypeError);
  assert.throws(() => rule.apply((x) => x, 2, 1), RangeError);
});

test("GaussKronrodRule embeds the Gauss estimate and reports errors", () => {
  const rule = gaussKronrodRule();
  assert.equal(rule.validate(), true);
  assert.equal(rule.order, 15);
  assert.equal(rule.gaussOrder, 7);
  assert.equal(rule.nodeCount, 15);
  assert.equal(rule.nodes.length, 15);
  assert.equal(rule.weights.length, 15);
  assert.equal(rule.gaussNodes.length, 7);
  assert.equal(rule.gaussWeights.length, 7);
  const evaluation = rule.evaluate(Math.exp, 0, 1);
  assert.equal(evaluation.evaluations, 15);
  assertClose(evaluation.value, Math.E - 1, 1e-14, "exp");
  assert.ok(evaluation.error < 1e-14);
  const integrated = rule.integrate((x) => x ** 20, 0, 1);
  assertClose(integrated.value, 1 / 21, 1e-12, "x^20");
  assert.ok(integrated.error > 0);
  assert.equal(integrated.status, "converged");
  assert.equal(gaussKronrod().order, 15);
  const overload = gaussKronrod(Math.sin, 0, Math.PI);
  assertClose(overload.value, 2, 1e-14, "sin");
  const restored = GaussKronrodRule.deserialize(rule.serialize());
  assert.equal(restored.validate(), true);
  assert.throws(() => rule.evaluate((x) => x, 2, 1), RangeError);
});

test("AdaptiveQuadrature refines the worst intervals and respects budgets", () => {
  const result = adaptiveQuadrature((x) => 1 / (1 + x * x), 0, 1, {
    tolerance: 1e-12,
  });
  assert.equal(result.status, "converged");
  assert.equal(result.converged, true);
  assert.ok(result.error <= 1e-12);
  assertClose(result.value, Math.PI / 4, 1e-12, "atan");
  assert.equal(result.iterations, result.refinements);
  assert.equal(result.evaluations % 15, 0);
  assert.ok(result.iterations > 0);
  let cursor = 0;
  let valueSum = 0;
  for (const interval of result.intervals) {
    assertClose(interval.low, cursor, 1e-15, "interval continuity");
    assert.ok(interval.high > interval.low);
    cursor = interval.high;
    valueSum += interval.value;
  }
  assertClose(cursor, 1, 1e-15, "covers right endpoint");
  assertClose(valueSum, result.value, 1e-12, "interval values sum");

  const discontinuous = adaptiveQuadrature(
    (x) => (x < 0.37 ? 1 : 3),
    0,
    1,
    { tolerance: 1e-10, maxIterations: 5000, maxIntervals: 20000 },
  );
  assert.equal(discontinuous.status, "converged");
  assertClose(discontinuous.value, 1 * 0.37 + 3 * 0.63, 1e-6, "step");

  const limited = adaptiveQuadrature(Math.exp, 0, 5, {
    tolerance: 1e-14,
    maxIterations: 2,
  });
  assert.equal(limited.status, "maxIterations");
  assert.equal(limited.converged, false);
  assert.equal(limited.iterations, 2);

  const budgeted = adaptiveQuadrature(Math.exp, 0, 5, {
    tolerance: 1e-14,
    maxEvaluations: 60,
  });
  assert.equal(budgeted.status, "maxIterations");
  assert.ok(budgeted.evaluations <= 60);

  const subdivided = adaptiveQuadrature((x) => x * x, 0, 2, {
    initialSubdivisions: 4,
    tolerance: 1e-12,
  });
  assert.equal(subdivided.status, "converged");
  assertClose(subdivided.value, 8 / 3, 1e-12, "x^2");
  assert.equal(subdivided.evaluations, 60);

  const plan = new AdaptiveQuadrature({
    absoluteTolerance: 1e-12,
    relativeTolerance: 1e-12,
    maxIterations: 400,
    initialSubdivisions: 2,
  });
  assert.equal(plan.validate(), true);
  const planResult = plan.integrate((x) => Math.cos(x), 0, Math.PI / 2);
  assert.equal(planResult.status, "converged");
  assertClose(planResult.value, 1, 1e-12, "cos");
  const restored = AdaptiveQuadrature.deserialize(plan.serialize());
  assert.equal(restored.validate(), true);
  assert.equal(restored.absoluteTolerance, 1e-12);
  assert.equal(restored.initialSubdivisions, 2);
  assert.equal(plan.integrate((x) => x, 1, 1).value, 0);
  assert.throws(() => plan.integrate((x) => x, 2, 1), RangeError);
  assert.throws(
    () => adaptiveQuadrature((x) => Number.POSITIVE_INFINITY, 0, 1),
    TypeError,
  );
});

test("RK4 integrates scalar and vector systems forward and backward", () => {
  const scalar = rk4((t, y) => y, 0, 1, 1, { steps: 10 });
  assert.equal(scalar.status, "converged");
  assert.equal(scalar.steps, 10);
  assert.equal(scalar.acceptedSteps, 10);
  assert.equal(scalar.iterations, 10);
  assert.equal(scalar.rejectedSteps, 0);
  assert.equal(scalar.evaluations, 40);
  assert.equal(scalar.times.length, 11);
  assert.equal(scalar.states.length, 11);
  assertClose(scalar.t, 1);
  assert.equal(typeof scalar.y, "number");
  assertClose(scalar.y as number, Math.E, 1e-4, "rk4 scalar");
  const fine = rk4((t, y) => y, 0, 1, 1, { steps: 40 });
  assertClose(fine.y as number, Math.E, 1e-7, "rk4 fine");
  assert.ok(
    Math.abs((fine.y as number) - Math.E) <
      Math.abs((scalar.y as number) - Math.E) / 10,
    "fourth-order improvement",
  );
  const stepOption = rk4((t, y) => y, 0, 1, 1, 0.25);
  assert.equal(stepOption.steps, 4);
  assertClose(stepOption.y as number, Math.E, 1e-4, "rk4 step option");

  const system = rk4(
    (t, y) => [-y[1] as number, y[0] as number],
    0,
    [1, 0],
    Math.PI / 2,
    { steps: 200 },
  );
  assert.equal(system.status, "converged");
  assert.ok(system.y instanceof Float64Array);
  const y = system.y as Float64Array;
  assertClose(y[0] as number, 0, 1e-9, "cos");
  assertClose(y[1] as number, 1, 1e-9, "sin");
  assert.equal(system.states[system.states.length - 1]?.length, 2);

  const backward = rk4((t, y) => y, 1, Math.E, 0, { steps: 20 });
  assert.equal(backward.status, "converged");
  assertClose(backward.t, 0);
  assertClose(backward.y as number, 1, 1e-6, "backward");
  // A vector initial value can also be passed before t0.
  const swapped = rk4(
    (t, y) => [y[0] as number],
    [1],
    0,
    1,
    { steps: 10 },
  );
  assert.equal(swapped.status, "converged");

  const zeroSpan = rk4((t, y) => y, 0.5, 2, 0.5);
  assert.equal(zeroSpan.steps, 0);
  assert.equal(zeroSpan.y, 2);
  assert.equal(zeroSpan.times.length, 1);

  const capped = rk4((t, y) => y, 0, 1, 1, { steps: 10, maxSteps: 2 });
  assert.equal(capped.status, "maxIterations");
  assert.equal(capped.converged, false);
  assert.equal(capped.steps, 2);

  assert.throws(() => rk4((t, y) => Number.NaN, 0, 1, 1), TypeError);
  assert.throws(
    () => rk4((t, y) => [y[0] as number], 0, [1, 2], 1),
    RangeError,
  );

  const integrator = new RK4Integrator({ steps: 10 });
  assert.equal(integrator.validate(), true);
  assert.equal(integrator.integrate((t, y) => y, 0, 1, 1).steps, 10);
  const restored = RK4Integrator.deserialize(integrator.serialize());
  assert.equal(restored.validate(), true);
  assert.equal(restored.integrate((t, y) => y, 0, 1, 1).steps, 10);
  assert.equal(integrator.integrate((t, y) => y, 0, 1, 1, { step: 0.25 }).steps, 4);
});

test("DormandPrince adapts its step size and honors tolerances", () => {
  const result = dormandPrince((t, y) => y, 0, 1, 1, {
    relativeTolerance: 1e-10,
    absoluteTolerance: 1e-12,
  });
  assert.equal(result.status, "converged");
  assert.equal(result.converged, true);
  assertClose(result.t, 1);
  assert.ok(Math.abs((result.y as number) - Math.E) < 1e-9);
  assert.ok(result.steps > 0);
  assert.ok(result.evaluations >= result.steps * 6);
  assert.equal(result.times[0], 0);
  assert.equal(result.times[result.times.length - 1], 1);
  assert.equal(result.states.length, result.times.length);

  const system = dormandPrince(
    (t, y) => [-y[1] as number, y[0] as number],
    0,
    [1, 0],
    Math.PI / 2,
    { tolerance: 1e-10 },
  );
  assert.equal(system.status, "converged");
  const y = system.y as Float64Array;
  assertClose(y[0] as number, 0, 1e-9, "cos");
  assertClose(y[1] as number, 1, 1e-9, "sin");

  const loose = dormandPrince((t, y) => y, 0, 1, 1, {
    tolerance: 1e-3,
  });
  assert.equal(loose.status, "converged");
  assert.ok(loose.steps < result.steps);
  assert.ok(loose.rejectedSteps >= 0);

  const backward = dormandPrince((t, y) => y, 1, Math.E, 0, { tolerance: 1e-10 });
  assert.equal(backward.status, "converged");
  assertClose(backward.y as number, 1, 1e-8, "backward");

  const capped = dormandPrince((t, y) => y, 0, 1, 1, {
    tolerance: 1e-14,
    maxSteps: 2,
    initialStep: 1,
  });
  assert.equal(capped.status, "maxIterations");
  assert.equal(capped.converged, false);
  assert.equal(capped.steps, 2);
  assert.ok(capped.t < 1);

  const rejected = dormandPrince((t, y) => y, 0, 1, 1, {
    tolerance: 1e-12,
    initialStep: 1,
  });
  assert.equal(rejected.status, "converged");
  assert.ok(rejected.rejectedSteps >= 1);

  const zeroSpan = dormandPrince((t, y) => y, 2, 3, 2);
  assert.equal(zeroSpan.steps, 0);
  assert.equal(zeroSpan.y, 3);

  const integrator = new DormandPrinceIntegrator({ tolerance: 1e-9 });
  assert.equal(integrator.validate(), true);
  assert.equal(integrator.integrate((t, y) => y, 0, 1, 1).status, "converged");
  const restored = DormandPrinceIntegrator.deserialize(integrator.serialize());
  assert.equal(restored.validate(), true);
  assert.equal(restored.relativeTolerance, 1e-9);
  assert.equal(restored.integrate((t, y) => y, 0, 1, 1).status, "converged");
  assert.equal(integrator.integrate((t, y) => y, 0, 1, 1, 0.5).status, "converged");

  assert.throws(
    () => dormandPrince((t, y) => y, 0, 1, 1, { minScale: 2, maxScale: 1 }),
    RangeError,
  );
  assert.throws(
    () => dormandPrince((t, y) => y, 0, 1, 1, { minStep: 2, maxStep: 1 }),
    RangeError,
  );
  assert.throws(
    () => dormandPrince((t, y) => Number.POSITIVE_INFINITY, 0, 1, 1),
    TypeError,
  );
});

test("ImplicitEuler solves scalar and vector systems with Newton", () => {
  const result = implicitEuler((t, y) => -2 * y, 0, 1, 1, { steps: 100 });
  assert.equal(result.status, "converged");
  assert.equal(result.steps, 100);
  assert.ok(result.newtonIterations >= 100);
  const expectedFirstOrder = (1 / (1 + 2 * 0.01)) ** 100;
  assertClose(result.y as number, expectedFirstOrder, 1e-10, "implicit euler");
  assert.ok(Math.abs((result.y as number) - Math.exp(-2)) < 0.01);

  const analytic = implicitEuler((t, y) => -2 * y, 0, 1, 1, {
    steps: 20,
    jacobian: () => -2,
  });
  assert.equal(analytic.status, "converged");
  assertClose(
    analytic.y as number,
    (1 / (1 + 2 * 0.05)) ** 20,
    1e-10,
    "analytic jacobian",
  );

  const stiff = implicitEuler((t, y) => -100 * y, 0, 1, 1, {
    steps: 100,
    jacobian: () => -100,
  });
  assert.equal(stiff.status, "converged");
  assertClose(stiff.y as number, 0.5 ** 100, 1e-10, "stiff damping");

  const system = implicitEuler(
    (t, y) => [-y[1] as number, y[0] as number],
    0,
    [1, 0],
    Math.PI / 2,
    {
      steps: 100,
      jacobian: () =>
        [
          [0, -1],
          [1, 0],
        ],
    },
  );
  assert.equal(system.status, "converged");
  const y = system.y as Float64Array;
  assert.ok(Math.abs((y[1] as number) - 1) < 0.05);
  const finiteDiff = implicitEuler(
    (t, y) => [-y[1] as number, y[0] as number],
    0,
    [1, 0],
    Math.PI / 2,
    { steps: 100 },
  );
  assert.equal(finiteDiff.status, "converged");
  assertClose(
    (finiteDiff.y as Float64Array)[1] as number,
    y[1] as number,
    1e-9,
    "finite difference jacobian",
  );

  const backward = implicitEuler((t, y) => y, 1, Math.E, 0, { steps: 100 });
  assert.equal(backward.status, "converged");
  assertClose(backward.y as number, 1, 0.1, "backward implicit euler");

  const zeroSpan = implicitEuler((t, y) => y, 1, 2, 1);
  assert.equal(zeroSpan.steps, 0);
  assert.equal(zeroSpan.y, 2);

  const integrator = new ImplicitEulerIntegrator({
    steps: 20,
    jacobian: () => -2,
  });
  assert.equal(integrator.validate(), true);
  assert.equal(integrator.integrate((t, y) => -2 * y, 0, 1, 1).status, "converged");
  assert.throws(() => integrator.serialize(), TypeError);
  const plain = new ImplicitEulerIntegrator({
    step: 0.1,
    newtonTolerance: 1e-12,
  });
  const restored = ImplicitEulerIntegrator.deserialize(plain.serialize());
  assert.equal(restored.validate(), true);
  assert.equal(restored.newtonTolerance, 1e-12);
  assert.equal(restored.integrate((t, y) => -y, 0, 1, 1).status, "converged");
  assert.equal(restored.integrate((t, y) => -y, 0, 1, 1, { steps: 4 }).steps, 4);

  assert.throws(
    () => implicitEuler((t, y) => y, 0, 1, 1, { newtonMaxIterations: 0 }),
    RangeError,
  );
  assert.throws(
    () =>
      implicitEuler((t, y) => [y[0] as number, y[1] as number], 0, [1, 2], 1, {
        steps: 1,
        jacobian: () => [[1, 0, 0], [0, 1, 0]],
      }),
    RangeError,
  );
});
