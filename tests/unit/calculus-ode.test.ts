import test from "node:test";
import assert from "node:assert/strict";

import {
  BUTCHER_TABLEAUX,
  ButcherTableau,
  DenseOutput,
  EventDetector,
  ImplicitRungeKutta,
  ImplicitRungeKuttaIntegrator,
  ODEProblem,
  ODEEventRecord,
  ODESolution,
  RungeKuttaIntegrator,
  StepSizeController,
  bogackiShampineSolve,
  bogackiShampineTableau,
  cashKarpSolve,
  cashKarpTableau,
  classicalRK4Tableau,
  dormandPrinceSolve,
  dormandPrinceTableau,
  fehlbergSolve,
  fehlbergTableau,
  forwardEulerTableau,
  hermiteCoefficients,
  heunTableau,
  implicitEulerSolve,
  implicitEulerTableau,
  implicitMidpointTableau,
  integrateODE,
  midpointTableau,
  rk4Solve,
  rk4Tableau,
  solveODE,
  solveWithTableau,
  tableauByName,
  trapezoidalTableau,
  truncatePolynomial,
} from "../../src/calculus/index.ts";
import {
  RK4Integrator as NumericRK4Integrator,
  DormandPrinceIntegrator as NumericDormandPrinceIntegrator,
  ImplicitEulerIntegrator as NumericImplicitEulerIntegrator,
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

test("ButcherTableau stores, validates, and round-trips named tableaux", () => {
  const tableaux = [
    { tableau: forwardEulerTableau(), order: 1, stages: 1, explicit: true, embedded: false },
    { tableau: heunTableau(), order: 2, stages: 2, explicit: true, embedded: false },
    { tableau: midpointTableau(), order: 2, stages: 2, explicit: true, embedded: false },
    { tableau: rk4Tableau(), order: 4, stages: 4, explicit: true, embedded: false },
    { tableau: classicalRK4Tableau(), order: 4, stages: 4, explicit: true, embedded: false },
    { tableau: bogackiShampineTableau(), order: 3, stages: 4, explicit: true, embedded: true },
    { tableau: dormandPrinceTableau(), order: 5, stages: 7, explicit: true, embedded: true },
    { tableau: cashKarpTableau(), order: 5, stages: 6, explicit: true, embedded: true },
    { tableau: fehlbergTableau(), order: 5, stages: 6, explicit: true, embedded: true },
    { tableau: implicitEulerTableau(), order: 1, stages: 1, explicit: false, embedded: false },
    { tableau: implicitMidpointTableau(), order: 2, stages: 1, explicit: false, embedded: false },
    { tableau: trapezoidalTableau(), order: 2, stages: 2, explicit: false, embedded: false },
  ];
  for (const { tableau, order, stages, explicit, embedded } of tableaux) {
    assert.equal(tableau.validate(), true, tableau.name);
    assert.equal(tableau.order, order, tableau.name);
    assert.equal(tableau.p, order, tableau.name);
    assert.equal(tableau.stages, stages, tableau.name);
    assert.equal(tableau.s, stages, tableau.name);
    assert.equal(tableau.explicit, explicit, tableau.name);
    assert.equal(tableau.implicit, !explicit, tableau.name);
    assert.equal(tableau.embedded, embedded, tableau.name);
    assert.equal(tableau.hasErrorEstimate, embedded, tableau.name);
    assert.equal(tableau.c.length, stages);
    assert.equal(tableau.b.length, stages);
    assert.equal(tableau.a.length, stages);
    assert.equal(tableau.matrix.length, stages * stages);
    const c = tableau.c;
    c[0] = 99;
    assert.notEqual(tableau.c[0], 99, "array getters return copies");
    const bHat = tableau.bHat;
    if (embedded) {
      assert.ok(bHat instanceof Float64Array);
      const error = tableau.errorCoefficients as Float64Array;
      for (let index = 0; index < stages; index++) {
        assertClose(error[index] as number, (tableau.b[index] as number) - (tableau.bHat![index] as number), 1e-14);
      }
    } else {
      assert.equal(tableau.bHat, undefined);
      assert.equal(tableau.errorCoefficients, undefined);
    }
    const restored = ButcherTableau.deserialize(tableau.serialize());
    assert.equal(restored.validate(), true, tableau.name);
    assert.equal(restored.order, order);
    assert.equal(restored.name, tableau.name);
    assert.deepEqual([...restored.c], [...tableau.c]);
    assert.deepEqual([...restored.b], [...tableau.b]);
    assert.equal(restored.a.length, stages);
  }

  assert.equal(ButcherTableau.rk4().validate(), true);
  assert.equal(ButcherTableau.dormandPrince().validate(), true);
  assert.equal(ButcherTableau.bogackiShampine().embedded, true);
  assert.equal(ButcherTableau.cashKarp().order, 5);
  assert.equal(ButcherTableau.fehlberg().order, 5);
  assert.equal(ButcherTableau.implicitEuler().implicit, true);
  assert.equal(ButcherTableau.implicitMidpoint().order, 2);
  assert.equal(ButcherTableau.trapezoidal().implicit, true);
  assert.equal(ButcherTableau.fromName("dopri5").name, "dormand-prince-5(4)");
  assert.equal(ButcherTableau.byName("bs23").name, "bogacki-shampine-3(2)");
  assert.equal(tableauByName("ck54")?.name, "cash-karp-5(4)");
  assert.equal(tableauByName("rkf45")?.name, "fehlberg-5(4)");
  assert.equal(tableauByName("crank-nicolson")?.implicit, true);
  assert.equal(tableauByName("unknown"), null);
  assert.throws(() => ButcherTableau.fromName("unknown"), TypeError);
  assert.equal(BUTCHER_TABLEAUX.rk4, "rk4");

  const custom = new ButcherTableau({
    c: [0, 1],
    a: [[0, 0], [1, 0]],
    b: [0.5, 0.5],
    order: 2,
    name: "heun-custom",
  });
  assert.equal(custom.validate(), true);
  assert.equal(custom.name, "heun-custom");
  const positional = new ButcherTableau(
    [0, 1],
    [[0, 0], [1, 0]],
    [0.5, 0.5],
    undefined,
    { order: 2 },
  );
  assert.equal(positional.validate(), true);

  const badRowSum = new ButcherTableau({
    c: [0, 1],
    a: [[0, 0], [2, 0]],
    b: [0.5, 0.5],
    order: 2,
  });
  assert.equal(typeof badRowSum.validate(), "string");
  const badOrder = new ButcherTableau({
    c: [0, 1],
    a: [[0, 0], [1, 0]],
    b: [0.5, 0.4],
    order: 2,
  });
  assert.equal(typeof badOrder.validate(), "string");
  assert.throws(() => new ButcherTableau({ c: [0, 1], a: [[0, 0], [1, 0]] } as never), TypeError);
  assert.throws(
    () =>
      new ButcherTableau({
        c: [0, 1],
        a: [[0, 0], [1]],
        b: [0.5, 0.5],
      }),
    RangeError,
  );
  assert.throws(
    () =>
      new ButcherTableau({
        c: [0, 1],
        a: [[0, 0], [1, 0]],
        b: [0.5, 0.5],
        explicit: true,
        implicit: true,
      }),
    RangeError,
  );
  assert.throws(() => ButcherTableau.deserialize("not-json"), TypeError);
  assert.throws(
    () =>
      ButcherTableau.deserialize(
        JSON.stringify({
          type: "ButcherTableau",
          version: 1,
          name: "bad",
          order: 2,
          explicit: true,
          c: [0, 1],
          a: [[0, 0], [1, 0]],
          b: [0.5, 0.6],
        }),
      ),
    TypeError,
  );
});

test("RungeKuttaIntegrator covers explicit methods, fixed steps, and order", () => {
  assert.notEqual(NumericRK4Integrator, RungeKuttaIntegrator);
  assert.notEqual(NumericDormandPrinceIntegrator, RungeKuttaIntegrator);
  assert.notEqual(NumericImplicitEulerIntegrator, ImplicitRungeKutta);

  const problem = new ODEProblem({ f: (_t, y) => y, y0: 1, t0: 0, t1: 1 });
  const expectedOrder: Array<[string, number]> = [
    ["forward-euler", 1],
    ["heun", 2],
    ["midpoint", 2],
    ["rk4", 4],
    ["bogacki-shampine-3(2)", 3],
    ["dormand-prince-5(4)", 5],
    ["cash-karp-5(4)", 5],
    ["fehlberg-5(4)", 5],
  ];
  for (const [method, order] of expectedOrder) {
    const tableau = tableauByName(method) as ButcherTableau;
    const coarse = new RungeKuttaIntegrator(tableau, {
      steps: 20,
      adaptive: false,
    }).solve(problem);
    const fine = new RungeKuttaIntegrator(tableau, {
      steps: 40,
      adaptive: false,
    }).solve(problem);
    assert.equal(coarse.status, "converged", method);
    assert.equal(coarse.steps, 20, method);
    assert.equal(coarse.acceptedSteps, 20, method);
    assert.equal(coarse.rejectedSteps, 0, method);
    assert.equal(coarse.validate(), true, method);
    const errorCoarse = Math.abs((coarse.y as number) - Math.E);
    const errorFine = Math.abs((fine.y as number) - Math.E);
    const observed = Math.log2(errorCoarse / errorFine);
    assert.ok(
      Math.abs(observed - order) < 0.35,
      `${method}: observed order ${observed}, expected ${order}`,
    );
    assert.ok(coarse.evaluations >= coarse.steps * tableau.stages, method);
    assert.equal(coarse.denseOutput.kind, tableau.name.includes("dormand") ? "dormand-prince" : "hermite");
    assertClose(coarse.at(0)[0], 1, 1e-14, `${method} start`);
    assertClose(coarse.at(1)[0], coarse.y as number, 1e-12, `${method} endpoint`);
    assert.equal(coarse.derivativeAt(0)[0], 1, `${method} start slope`);
  }

  const rk4 = new RungeKuttaIntegrator(rk4Tableau(), {
    steps: 10,
    adaptive: false,
  }).solve(problem);
  assert.equal(rk4.tableauName, "rk4");
  assert.equal(rk4.order, 4);
  assert.equal(rk4.evaluations, 41);
  assert.equal(rk4.at(0.5)[0], 1.6487206385968383);
  const out = new Float64Array(1);
  assert.equal(rk4.at(0.5, out), out);
  assertClose(out[0] as number, rk4.at(0.5)[0], 1e-15);
  assert.throws(() => rk4.at(0.5, new Float64Array(2)), RangeError);

  const byStep = solveODE(problem, {
    method: "rk4",
    step: 0.25,
    adaptive: false,
  });
  assert.equal(byStep.steps, 4);
  const byName = solveODE(problem, { method: "rk4", steps: 8 });
  assert.equal(byName.steps, 8);
  assert.equal(solveODE(problem, { tableau: "heun", steps: 4 }).steps, 4);
  assert.equal(new RungeKuttaIntegrator("rk4", { steps: 5 }).solve(problem).steps, 5);
  assert.equal(
    new RungeKuttaIntegrator({ method: "rk4", steps: 5 }).solve(problem).steps,
    5,
  );
  assert.equal(rk4Solve(problem, { steps: 6 }).steps, 6);
  assert.equal(solveWithTableau("rk4", problem, { steps: 7 }).steps, 7);
  assert.equal(
    new RungeKuttaIntegrator(rk4Tableau()).integrate(
      (_t, y) => y,
      0,
      1,
      1,
      { steps: 9, adaptive: false },
    ).steps,
    9,
  );
  assert.equal(integrateODE((_t, y) => y, 0, 1, 1, { method: "heun", steps: 4 }).steps, 4);
});

test("RungeKuttaIntegrator adapts tolerances, handles systems, backward, and limits", () => {
  const scalar = new ODEProblem((_t, y) => y, 0, 1, 1);
  const tight = dormandPrinceSolve(scalar, { tolerance: 1e-10 });
  assert.equal(tight.status, "converged");
  assert.ok(tight.steps > 1);
  assert.ok(tight.rejectedSteps >= 0);
  assertClose(tight.y as number, Math.E, 1e-9, "dp tight");
  assert.equal(tight.denseOutput.kind, "dormand-prince");
  assert.ok(tight.evaluations >= tight.steps * 6);
  assert.ok(tight.errorEstimate >= 0);
  const loose = dormandPrinceSolve(scalar, { tolerance: 1e-4 });
  assert.ok(loose.steps < tight.steps, "loose tolerance uses fewer steps");
  const explicitFixed = solveODE(scalar, {
    method: "dormand-prince",
    steps: 10,
  });
  assert.equal(explicitFixed.steps, 10, "steps selects fixed stepping");
  assert.equal(explicitFixed.denseOutput.kind, "dormand-prince");
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    assertClose(explicitFixed.at(t)[0], Math.exp(t), 1e-7, `dp dense ${t}`);
  }
  assertClose(
    explicitFixed.derivativeAt(0.5)[0],
    Math.exp(0.5),
    1e-7,
    "dp dense derivative",
  );

  const cash = cashKarpSolve(scalar, { tolerance: 1e-8 });
  assert.equal(cash.status, "converged");
  assertClose(cash.y as number, Math.E, 1e-7, "cash-karp");
  assert.equal(cash.denseOutput.kind, "hermite");
  assertClose(cash.at(0.5)[0], Math.exp(0.5), 1e-4, "cash dense");
  assertClose(cash.derivativeAt(cash.t)[0], cash.y as number, 1e-6, "cash end derivative");

  const bs = bogackiShampineSolve(scalar, { tolerance: 1e-8 });
  assert.equal(bs.status, "converged");
  assertClose(bs.y as number, Math.E, 1e-6, "bogacki-shampine");
  const feh = fehlbergSolve(scalar, { tolerance: 1e-8 });
  assertClose(feh.y as number, Math.E, 1e-1, "fehlberg");

  const harmonic = new ODEProblem(
    (_t, y) => [-y[1] as number, y[0] as number],
    0,
    [1, 0],
    Math.PI / 2,
  );
  const orbit = dormandPrinceSolve(harmonic, { tolerance: 1e-10 });
  assert.equal(orbit.dimension, 2);
  assert.equal(orbit.scalar, false);
  assert.equal(orbit.validate(), true);
  const end = orbit.at(Math.PI / 2);
  assertClose(end[0] as number, 0, 1e-8, "orbit x");
  assertClose(end[1] as number, 1, 1e-8, "orbit y");
  assertClose(orbit.derivativeAt(Math.PI / 2)[0] as number, -1, 1e-7, "orbit dx");
  assert.ok(orbit.serialize().length > 0);

  const backward = dormandPrinceSolve(
    new ODEProblem((_t, y) => y, 1, Math.E, 0),
    { tolerance: 1e-10 },
  );
  assert.equal(backward.status, "converged");
  assertClose(backward.y as number, 1, 1e-9, "backward y");
  assert.ok(backward.times[1] < backward.times[0]);
  assertClose(backward.at(0.5)[0], Math.exp(0.5), 1e-8, "backward dense");
  assert.equal(backward.validate(), true);

  const zero = solveODE(new ODEProblem((_t, y) => y, 2, 3, 2), {
    method: "rk4",
  });
  assert.equal(zero.status, "converged");
  assert.equal(zero.steps, 0);
  assert.equal(zero.evaluations, 0);
  assert.equal(zero.y, 3);
  assert.equal(zero.terminationReason, "zeroSpan");
  assert.equal(zero.at(2)[0], 3);
  assert.equal(zero.derivativeAt(2)[0], 3);
  assert.equal(zero.validate(), true);
  assert.equal(ODESolution.deserialize(zero.serialize()).steps, 0);

  const capped = solveODE(scalar, {
    method: "rk4",
    steps: 10,
    adaptive: false,
    maxSteps: 2,
  });
  assert.equal(capped.status, "maxIterations");
  assert.equal(capped.steps, 2);
  assert.equal(capped.terminationReason, "maxIterations");
  assert.equal(capped.validate(), true);
  const cappedAdaptive = dormandPrinceSolve(scalar, {
    tolerance: 1e-14,
    maxSteps: 2,
  });
  assert.equal(cappedAdaptive.status, "maxIterations");
  assert.equal(cappedAdaptive.steps, 2);

  const stagnated = dormandPrinceSolve(
    new ODEProblem((_t, y) => y * y, 0, 1, 1),
    { tolerance: 1e-16, minStep: 1e-3, maxStep: 1, maxSteps: 10_000 },
  );
  assert.equal(stagnated.status, "stagnated");
  assert.equal(stagnated.terminationReason, "stagnated");
  assert.equal(stagnated.validate(), true);

  const integrator = new RungeKuttaIntegrator(dormandPrinceTableau(), {
    tolerance: 1e-9,
  });
  const firstRun = integrator.solve(scalar);
  const secondRun = integrator.solve(scalar);
  assert.equal(firstRun.steps, secondRun.steps);
  assert.equal(firstRun.evaluations, secondRun.evaluations);
  assert.equal(firstRun.y, secondRun.y);
  assert.equal(integrator.controller.acceptedSteps, secondRun.steps);
  assert.equal(integrator.validate(), true);
  const restored = RungeKuttaIntegrator.deserialize(integrator.serialize());
  assert.equal(restored.validate(), true);
  assert.equal(restored.tableau.name, "dormand-prince-5(4)");
  assertClose(restored.solve(scalar).y as number, Math.E, 1e-8);
  assert.throws(
    () =>
      new RungeKuttaIntegrator(implicitEulerTableau()),
    TypeError,
  );
  assert.throws(() => new RungeKuttaIntegrator("unknown-method"), TypeError);
  assert.throws(
    () => new RungeKuttaIntegrator(rk4Tableau(), { adaptive: true }),
    RangeError,
  );
});

test("StepSizeController implements elementary, PI, and PID steps", () => {
  const elementary = new StepSizeController({
    safety: 0.9,
    minScale: 0.2,
    maxScale: 5,
  });
  assert.equal(elementary.validate(), true);
  assert.equal(elementary.safetyFactor, 0.9);
  assert.equal(elementary.mode, "elementary");
  assertClose(elementary.factor(1, 5), 0.9, 1e-12);
  assertClose(elementary.factor(0.5, 5), 0.9 * Math.pow(0.5, -0.2), 1e-12);
  assertClose(elementary.scale(2, 5), 0.9 * Math.pow(2, -0.2), 1e-12);
  assert.equal(elementary.factor(0, 5), 5);
  assert.equal(elementary.factor(Number.POSITIVE_INFINITY, 5, false), 0.2);
  assertClose(elementary.factor(1000, 5), 0.9 * Math.pow(1000, -0.2), 1e-12);
  assert.equal(elementary.factor(1e9, 5), 0.2);
  assert.equal(elementary.factor(1e-9, 5), 5);

  const next = elementary.nextStep(0.1, 0.5, 5, true);
  assertClose(next, 0.1 * 0.9 * Math.pow(0.5, -0.2), 1e-12);
  assert.equal(elementary.acceptedSteps, 1);
  assert.equal(elementary.previousError, 0.5);
  assert.equal(elementary.lastError, 0.5);
  const shrunk = elementary.nextStep(0.1, 4, 5, false);
  assert.ok(shrunk < 0.1);
  assert.equal(elementary.rejectedSteps, 1);
  assert.equal(elementary.history.length, 2);
  assert.equal(elementary.history[1]?.accepted, false);
  elementary.reset();
  assert.equal(elementary.acceptedSteps, 0);
  assert.equal(elementary.previousError, undefined);

  const pi = new StepSizeController({ mode: "pi" });
  assert.equal(pi.mode, "pi");
  assert.equal(pi.validate(), true);
  const first = pi.factor(0.5, 5);
  pi.record(0.5, true, 0.1);
  const second = pi.factor(0.2, 5);
  assert.ok(Number.isFinite(first) && Number.isFinite(second));
  assert.notEqual(first, elementary.factor(0.5, 5));
  const pid = new StepSizeController({ mode: "pid", gamma: 0.1 });
  assert.equal(pid.mode, "pid");
  assert.equal(pid.validate(), true);
  assert.ok(Number.isFinite(pid.factor(0.5, 5)));

  const bounded = new StepSizeController({ minStep: 0.01, maxStep: 0.2 });
  assertClose(bounded.nextStep(0.1, 0.5, 5, true), 0.1 * 0.9 * Math.pow(0.5, -0.2), 1e-12);
  assert.equal(bounded.nextStep(0.001, 0.5, 5, true), 0.01);
  assert.equal(bounded.nextStep(0.1, 1e-12, 5, true), 0.2);
  assert.equal(bounded.validate(), true);

  const restored = StepSizeController.deserialize(pi.serialize());
  assert.equal(restored.validate(), true);
  assert.equal(restored.mode, "pi");
  assertClose(restored.factor(0.5, 5), first, 1e-14);

  assert.throws(() => new StepSizeController({ safety: 0 }), RangeError);
  assert.throws(() => new StepSizeController({ safety: 2 }), RangeError);
  assert.throws(() => new StepSizeController({ minScale: 2, maxScale: 1 }), RangeError);
  assert.throws(() => new StepSizeController({ minStep: 2, maxStep: 1 }), RangeError);
  assert.throws(() => new StepSizeController({ mode: "nope" as never }), TypeError);
  assert.throws(() => StepSizeController.deserialize("bad"), TypeError);
});

test("ImplicitRungeKutta solves implicit Euler, midpoint, and trapezoidal rules", () => {
  const problem = new ODEProblem((_t, y) => y, 0, 1, 1);
  for (const [tableau, expectedOrder] of [
    [implicitEulerTableau(), 1],
    [implicitMidpointTableau(), 2],
    [trapezoidalTableau(), 2],
  ] as const) {
    const coarse = new ImplicitRungeKutta(tableau, { steps: 20 }).solve(problem);
    const fine = new ImplicitRungeKutta(tableau, { steps: 40 }).solve(problem);
    assert.equal(coarse.status, "converged", tableau.name);
    assert.equal(coarse.steps, 20, tableau.name);
    assert.ok(coarse.newtonIterations >= 20, tableau.name);
    assert.equal(coarse.validate(), true, tableau.name);
    assert.equal(coarse.denseOutput.kind, "hermite");
    const observed = Math.log2(
      Math.abs((coarse.y as number) - Math.E) / Math.abs((fine.y as number) - Math.E),
    );
    assert.ok(
      Math.abs(observed - expectedOrder) < 0.25,
      `${tableau.name} order ${observed}`,
    );
    assertClose(coarse.at(0)[0], 1, 1e-14, `${tableau.name} start`);
    assertClose(coarse.at(1)[0], coarse.y as number, 1e-12, `${tableau.name} end`);
  }

  const implicit = solveODE(problem, {
    method: "trapezoidal",
    steps: 20,
  });
  assert.equal(implicit.tableauName, "trapezoidal");
  assertClose(implicit.y as number, Math.E, 1e-3, "trapezoidal");

  const scalarJacobian = new ODEProblem({
    f: (_t, y) => -2 * y,
    y0: 1,
    t0: 0,
    t1: 1,
    jacobian: () => -2,
  });
  const analytic = implicitEulerSolve(scalarJacobian, { steps: 50 });
  assert.equal(analytic.status, "converged");
  assertClose(analytic.y as number, Math.exp(-2), 1e-1, "analytic jac");

  const system = new ODEProblem({
    f: (_t, y) => [-y[0] as number, -3 * (y[1] as number)],
    y0: [1, 2],
    t0: 0,
    t1: 1,
    jacobian: () => [
      [-1, 0],
      [0, -3],
    ],
  });
  const solvedSystem = implicitEulerSolve(system, { steps: 50 });
  assert.equal(solvedSystem.status, "converged");
  assert.equal(solvedSystem.validate(), true);
  assertClose((solvedSystem.y as Float64Array)[0] as number, Math.exp(-1), 1e-1);
  assertClose((solvedSystem.y as Float64Array)[1] as number, 2 * Math.exp(-3), 1e-1);
  const matrixJacobian = solveODE(system, {
    method: "trapezoidal",
    steps: 20,
    jacobian: () => new Float64Array([-1, 0, 0, -3]),
  });
  assert.equal(matrixJacobian.status, "converged");

  const custom = new ImplicitRungeKutta({
    method: "implicit-midpoint",
    steps: 30,
  }).solve(problem);
  assert.equal(custom.tableauName, "implicit-midpoint");
  assert.equal(custom.steps, 30);
  assert.equal(ImplicitRungeKutta.deserialize(new ImplicitRungeKutta(implicitEulerTableau(), { steps: 10 }).serialize()).solve(problem).steps, 10);
  assert.equal(ImplicitRungeKuttaIntegrator, ImplicitRungeKutta);
  assert.equal(
    new ImplicitRungeKutta(implicitEulerTableau()).integrate(
      (_t, y) => y,
      0,
      1,
      1,
      { steps: 4 },
    ).steps,
    4,
  );

  const breakdown = solveODE(
    new ODEProblem((_t, y) => y * y, 0, 1, 1),
    { method: "implicit-euler", steps: 1 },
  );
  assert.notEqual(breakdown.status, "converged");
  assert.ok(["breakdown", "maxIterations"].includes(breakdown.status));
  assert.equal(breakdown.validate(), true);

  assert.throws(() => new ImplicitRungeKutta(rk4Tableau()), TypeError);
  assert.throws(
    () => new ImplicitRungeKutta(new ButcherTableau({ c: [0], a: [[0]], b: [1], order: 1 })),
    TypeError,
  );
});

test("DenseOutput stores polynomials, truncates, evaluates, and serializes", () => {
  const y0 = new Float64Array([1]);
  const y1 = new Float64Array([Math.E]);
  const f0 = new Float64Array([1]);
  const f1 = new Float64Array([Math.E]);
  const coefficients = hermiteCoefficients(y0, y1, f0, f1, 1);
  assert.equal(coefficients.length, 4);
  const output = new DenseOutput({
    times: [0, 1],
    states: [y0, y1],
    coefficients: [coefficients],
    degrees: [3],
    dimension: 1,
  });
  assert.equal(output.validate(), true);
  assert.equal(output.stepCount, 1);
  assert.equal(output.degree, 3);
  assert.equal(output.kind, "hermite");
  assertClose(output.at(0)[0], 1, 1e-14);
  assertClose(output.at(1)[0], Math.E, 1e-14);
  assertClose(output.at(0.5)[0], Math.exp(0.5), 5e-3);
  assertClose(output.derivativeAt(0)[0], 1, 1e-12);
  assertClose(output.derivativeAt(1)[0], Math.E, 1e-12);
  assert.equal(output.direction, 1);

  const fromHermite = DenseOutput.fromHermite(
    [0, 1],
    [1, Math.E],
    [1, Math.E],
  );
  assert.equal(fromHermite.validate(), true);
  assertClose(fromHermite.at(0.5)[0], output.at(0.5)[0], 1e-14);

  const positional = new DenseOutput(
    [0, 1],
    [new Float64Array([1]), new Float64Array([Math.E])],
    [new Float64Array([1]), new Float64Array([Math.E])],
  );
  assertClose(positional.at(0.5)[0], output.at(0.5)[0], 1e-14);

  const truncated = truncatePolynomial(coefficients, 3, 1, 0.5);
  assertClose(truncated[0] as number, 1, 1e-14);
  assertClose(
    ((truncated[3] as number) * 1 + (truncated[2] as number)) * 1 + (truncated[1] as number) + (truncated[0] as number),
    output.at(0.5)[0],
    1e-14,
  );

  const restored = DenseOutput.deserialize(output.serialize());
  assert.equal(restored.validate(), true);
  assertClose(restored.at(0.5)[0], output.at(0.5)[0], 1e-14);
  assertClose(restored.derivativeAt(0.5)[0], output.derivativeAt(0.5)[0], 1e-14);

  const backward = new DenseOutput({
    times: [1, 0],
    states: [Math.E, 1],
    derivatives: [Math.E, 1],
  });
  assert.equal(backward.direction, -1);
  assert.equal(backward.validate(), true);
  assertClose(backward.at(0.5)[0], Math.exp(0.5), 5e-3);
  assertClose(backward.derivativeAt(0.5)[0], backward.at(0.5)[0], 1e-2);

  const single = new DenseOutput({
    times: [2],
    states: [[3]],
    dimension: 1,
    pointDerivative: [5],
  });
  assert.equal(single.validate(), true);
  assert.equal(single.at(2)[0], 3);
  assert.equal(single.derivativeAt(2)[0], 5);
  assert.throws(() => single.at(3), RangeError);
  assert.throws(() => output.at(2), RangeError);
  assert.throws(
    () =>
      new DenseOutput({
        times: [0, 1],
        states: [[1], [2]],
      }),
    TypeError,
  );
  assert.throws(
    () =>
      new DenseOutput({
        times: [0, 1],
        states: [[1], [2]],
        derivatives: [[1], [2]],
      }).at(Number.NaN),
    TypeError,
  );
  assert.equal(
    typeof new DenseOutput({
      times: [0, 1],
      states: [[1], [2]],
      derivatives: [[1], [3]],
      coefficients: [[1, 1, -1, 0]],
    }).validate(),
    "string",
  );

  const corrupt = JSON.parse(output.serialize());
  corrupt.coefficients[0][0] = 99;
  assert.throws(() => DenseOutput.deserialize(JSON.stringify(corrupt)), TypeError);
});

test("ODEProblem captures scalar/vector fields, parameters, Jacobians, and validation", () => {
  const scalar = new ODEProblem((_t, y) => y, 0, 1, 1);
  assert.equal(scalar.scalar, true);
  assert.equal(scalar.dimension, 1);
  assert.equal(scalar.t0, 0);
  assert.equal(scalar.t1, 1);
  assert.deepEqual(scalar.tSpan, [0, 1]);
  assert.equal(scalar.span, 1);
  assert.equal(scalar.y0, 1);
  assert.equal(scalar.validate(), true);
  assert.equal(scalar.evaluate(0, 1), 1);
  assert.equal(scalar.derivative(0, 1), 1);
  const out = new Float64Array(1);
  assert.equal(scalar.evaluate(0, 1, out), out);
  assert.equal(out[0], 1);

  const parameterized = new ODEProblem({
    f: (_t, y, k) => (k as number) * (y as number),
    y0: 1,
    t0: 0,
    t1: 1,
    parameters: 3,
    name: "growth",
  });
  assert.equal(parameterized.name, "growth");
  assert.equal(parameterized.parameters, 3);
  assert.equal((solveODE(parameterized, { method: "rk4", steps: 50, adaptive: false }).y as number) > Math.E ** 3 - 1, true);
  assertClose(
    rk4Solve(parameterized, { steps: 100, parameters: 0 }).y as number,
    1,
    1e-12,
    "solve parameter override",
  );

  const fromConfig = new ODEProblem({
    rhs: (t, y) => [-y[0] as number, -2 * (y[1] as number)],
    initial: [1, 2],
    interval: [0, 1],
    jacobian: () => [
      [-1, 0],
      [0, -2],
    ],
  });
  assert.equal(fromConfig.scalar, false);
  assert.equal(fromConfig.dimension, 2);
  assert.deepEqual([...fromConfig.initialState], [1, 2]);
  assert.deepEqual([...fromConfig.tSpan], [0, 1]);
  assert.deepEqual(fromConfig.jacobianAt(0, [1, 2]), new Float64Array([-1, 0, 0, -2]));
  assert.deepEqual(fromConfig.evaluate(0, [1, 2]), new Float64Array([-1, -4]));

  const noJacobian = new ODEProblem({
    f: (t, y) => [-2 * (y[0] as number), -3 * (y[1] as number)],
    y0: [1, 1],
    t0: 0,
    t1: 1,
  });
  const finiteJacobian = noJacobian.jacobianAt(0, [1, 1]) as Float64Array;
  assertClose(finiteJacobian[0] as number, -2, 1e-6);
  assertClose(finiteJacobian[3] as number, -3, 1e-6);

  const scalarJacobian = new ODEProblem({
    f: (_t, y) => -2 * y,
    y0: 1,
    t0: 0,
    t1: 1,
    jacobian: () => -2,
  });
  assert.equal(scalarJacobian.jacobianAt(0, 1), -2);

  const scalarArray = new ODEProblem((t, y) => (y as unknown as Float64Array)[0], 0, 1, 1);
  assertClose(rk4Solve(scalarArray, { steps: 10 }).y as number, Math.E, 1e-5);

  const secondStyle = new ODEProblem((t, y) => y, { t0: 0, y0: 1, t1: 1 });
  assert.equal(secondStyle.scalar, true);
  assert.throws(() => secondStyle.serialize(), TypeError);
  assert.throws(() => new ODEProblem(42 as never, 0, 1, 1), TypeError);
  assert.throws(() => new ODEProblem({ f: (_t: number, y: number) => y } as never), TypeError);
  assert.throws(() => new ODEProblem({ f: "no" as never, y0: 1, t0: 0, t1: 1 }), TypeError);
  assert.throws(() => new ODEProblem({ f: (_t, y) => y, y0: 1, t0: 0, t1: Number.NaN }), TypeError);
  assert.throws(() => new ODEProblem({ f: (_t, y) => y, y0: Number.POSITIVE_INFINITY, t0: 0, t1: 1 }), TypeError);
  assert.throws(() => new ODEProblem({ f: (_t, y) => y, y0: 1, t0: 0, t1: 1, jacobian: 5 as never }), TypeError);
});

test("ODEEvents detect crossings, filter direction, order records, and terminate", () => {
  const problem = new ODEProblem((_t, y) => Math.cos(_t), 0, 0, 3);
  const up = new EventDetector({
    event: (_t, y) => y - 0.5,
    direction: "positive",
    name: "up",
  });
  const down = new EventDetector({
    event: (_t, y) => (y as number) - 0.5,
    direction: "negative",
    name: "down",
    terminal: false,
  });
  const both = dormandPrinceSolve(problem, {
    tolerance: 1e-11,
    events: [up, down],
  });
  assert.equal(both.events.length, 2);
  assert.equal(both.events[0]?.name, "up");
  assert.equal(both.events[0]?.direction, "positive");
  assert.equal(both.events[1]?.name, "down");
  assert.equal(both.events[1]?.direction, "negative");
  assert.ok((both.events[0]?.t as number) < (both.events[1]?.t as number));
  assertClose(both.events[0]?.t as number, Math.PI / 6, 1e-8, "up event");
  assertClose(both.events[1]?.t as number, (5 * Math.PI) / 6, 1e-8, "down event");
  assertClose(both.events[1]?.y[0] as number, 0.5, 1e-10, "event state");
  assert.ok((both.events[0]?.residual as number) <= 1e-8);
  assert.equal(both.events[0]?.policy, "positive");
  assert.equal(both.events[0]?.terminal, false);
  assert.equal(both.events[0]?.event, "up");
  assert.equal(both.events[0]?.time, both.events[0]?.t);
  assert.equal(both.events[0]?.eventIndex, 0);
  assert.equal(both.events[0]?.value, both.events[0]?.g);

  const filtered = dormandPrinceSolve(problem, {
    tolerance: 1e-11,
    events: [down],
  });
  assert.equal(filtered.events.length, 1);
  assertClose(filtered.events[0]?.t as number, (5 * Math.PI) / 6, 1e-8);

  const tangent = dormandPrinceSolve(problem, {
    tolerance: 1e-11,
    events: [new EventDetector({ event: (_t, y) => y - 1, name: "tangent" })],
  });
  assert.equal(tangent.events.length, 0);

  const linear = new ODEProblem((_t, _y) => 1, 0, 0, 1);
  const early = new EventDetector({
    event: (_t, y) => y - 0.2,
    direction: "positive",
    name: "early",
  });
  const terminal = new EventDetector({
    event: (_t, y) => y - 0.8,
    direction: "positive",
    name: "stop",
    terminal: true,
  });
  const stopped = rk4Solve(linear, { steps: 1, events: [terminal, early] });
  assert.equal(stopped.terminationReason, "event");
  assert.equal(stopped.terminatedByEvent, true);
  assert.equal(stopped.status, "converged");
  assert.equal(stopped.events.length, 2);
  assert.deepEqual(stopped.events.map((event) => event.name), ["early", "stop"]);
  assertClose(stopped.t, 0.8, 1e-12);
  assertClose(stopped.y as number, 0.8, 1e-12);
  assertClose(stopped.at(0.3)[0], 0.3, 1e-12);
  assert.equal(stopped.validate(), true);
  assert.equal(stopped.serialize().length > 0, true);

  const noRecord = rk4Solve(linear, {
    steps: 10,
    events: [
      new EventDetector({
        event: (_t, y) => y - 0.5,
        terminal: true,
        record: false,
      }),
    ],
  });
  assert.equal(noRecord.events.length, 0);
  assert.equal(noRecord.terminationReason, "event");
  assertClose(noRecord.t, 0.5, 1e-12);

  const inactive = rk4Solve(linear, {
    steps: 10,
    events: [new EventDetector({ event: (_t, y) => y - 0.5, active: false })],
  });
  assert.equal(inactive.events.length, 0);
  assert.equal(inactive.terminationReason, "target");

  const plainFunction = rk4Solve(linear, {
    steps: 10,
    events: [(_t: number, y: number) => y - 0.5],
  });
  assert.equal(plainFunction.events.length, 1);
  assertClose(plainFunction.events[0]?.t as number, 0.5, 1e-10);
  const optionsEvent = rk4Solve(linear, {
    steps: 10,
    events: [{ g: (_t: number, y: number) => y - 0.25, name: "quarter" }],
  });
  assert.equal(optionsEvent.events[0]?.name, "quarter");

  const backward = new ODEProblem((_t, _y) => 1, 1, 1, 0);
  const backwardEvents = rk4Solve(backward, {
    steps: 10,
    events: [early],
  });
  assert.equal(backwardEvents.events.length, 1);
  assertClose(backwardEvents.events[0]?.t as number, 0.2, 1e-10);
  assert.equal(backwardEvents.events[0]?.direction, "positive");

  const initialIgnored = rk4Solve(linear, {
    steps: 10,
    events: [new EventDetector({ event: (_t, y) => y - 0, name: "zero" })],
  });
  assert.equal(initialIgnored.events.length, 0);
  const initialRecorded = rk4Solve(linear, {
    steps: 10,
    events: [new EventDetector({ event: (_t, y) => y, name: "zero" })],
    initialEventPolicy: "record",
  });
  assert.equal(initialRecorded.events.length, 1);
  assert.equal(initialRecorded.events[0]?.t, 0);
  assert.equal(initialRecorded.steps, 10);
  const initialTerminal = rk4Solve(linear, {
    steps: 10,
    events: [
      new EventDetector({ event: (_t, y) => y, name: "zero", terminal: true }),
    ],
    initialTimePolicy: "terminal",
  });
  assert.equal(initialTerminal.terminationReason, "event");
  assert.equal(initialTerminal.steps, 0);
  assert.equal(initialTerminal.t, 0);
  assert.equal(initialTerminal.validate(), true);

  const restored = ODESolution.deserialize(both.serialize());
  assert.equal(restored.validate(), true);
  assert.equal(restored.events.length, 2);
  assert.equal(restored.events[0]?.name, "up");
  assertClose(restored.events[0]?.t as number, both.events[0]?.t as number, 1e-14);

  assert.equal(up.matches(-1, 1), true);
  assert.equal(up.matches(1, -1), false);
  assert.equal(down.matches(1, -1), true);
  assert.equal(up.matches(1, 2), false);
  assert.equal(up.matches(0, 1), false);
  assert.equal(up.validate(), true);
  assert.throws(() => up.serialize(), TypeError);
  assert.throws(() => new EventDetector(42 as never), TypeError);
  assert.throws(
    () => new EventDetector({ event: (_t, y) => y, direction: "sideways" as never }),
    TypeError,
  );
  assert.throws(
    () => new EventDetector({ event: () => Number.NaN }).evaluate(0, 1),
    TypeError,
  );

  const recordRestored = ODEEventRecord.deserialize(
    both.events[0]!.serialize(),
  );
  assert.equal(recordRestored.validate(), true);
  assert.equal(recordRestored.name, "up");
  assertClose(recordRestored.t, both.events[0]!.t, 1e-14);

  assert.throws(
    () =>
      rk4Solve(linear, {
        steps: 10,
        events: [new EventDetector({ event: () => Number.NaN })],
      }),
    TypeError,
  );
});

test("ODESolution continues, serializes, and rejects non-finite or malformed input", () => {
  const problem = new ODEProblem((_t, y) => y, 0, 1, 0.5);
  const partial = dormandPrinceSolve(problem, { tolerance: 1e-10 });
  const continued = partial.continue(1);
  assert.equal(continued.t, 1);
  assertClose(continued.y as number, Math.E, 1e-8, "continued");
  assert.equal(continued.tableauName, partial.tableauName);
  assert.equal(continued.validate(), true);
  const continuedWithMethod = partial.continue(1, {
    method: "rk4",
    steps: 20,
    adaptive: false,
  });
  assert.equal(continuedWithMethod.tableauName, "rk4");
  assertClose(continuedWithMethod.y as number, Math.E, 1e-5);
  assert.equal(partial.t, 0.5, "continue leaves original unchanged");

  const solution = solveODE(new ODEProblem((_t, y) => y, 0, 1, 1), {
    method: "dormand-prince",
    tolerance: 1e-9,
  });
  const serialized = solution.serialize();
  const restored = ODESolution.deserialize(serialized);
  assert.equal(restored.validate(), true);
  assert.equal(restored.steps, solution.steps);
  assert.equal(restored.evaluations, solution.evaluations);
  assertClose(restored.y as number, solution.y as number, 1e-14);
  assertClose(restored.at(0.5)[0], solution.at(0.5)[0], 1e-14);
  assert.equal(ODESolution.deserialize(JSON.parse(serialized)).validate(), true);
  const restoredTwice = ODESolution.deserialize(restored.serialize());
  assert.equal(restoredTwice.validate(), true);
  assert.throws(() => restored.continue(2), TypeError);

  const corrupt = JSON.parse(serialized);
  corrupt.times[1] = corrupt.times[0];
  assert.throws(
    () => ODESolution.deserialize(JSON.stringify(corrupt)),
    Error,
  );
  assert.throws(() => ODESolution.deserialize("not-json"), TypeError);
  assert.throws(
    () =>
      ODESolution.deserialize(
        JSON.stringify({
          ...JSON.parse(serialized),
          status: "bogus",
        }),
      ),
    TypeError,
  );

  assert.throws(
    () => solveODE(new ODEProblem(() => Number.NaN, 0, 1, 1), { method: "rk4", steps: 2 }),
    TypeError,
  );
  assert.throws(
    () =>
      solveODE(
        new ODEProblem((_t, y) => [y[0] as number], 0, [1, 2], 1),
        { method: "rk4", steps: 2 },
      ),
    RangeError,
  );
  assert.throws(
    () =>
      solveODE(
        new ODEProblem((_t, y) => [Number.POSITIVE_INFINITY, 0], 0, [1, 0], 1),
        { method: "rk4", steps: 2 },
      ),
    TypeError,
  );
  assert.throws(
    () => solveODE(problem, { method: "rk4", steps: 0 }),
    RangeError,
  );
  assert.throws(
    () => solveODE(problem, { method: "rk4", step: -1 }),
    RangeError,
  );
  assert.throws(
    () => solveODE(problem, { method: "rk4", tolerance: -1 }),
    RangeError,
  );
  assert.throws(
    () => solveODE(problem, { method: "rk4", steps: 2, jacobian: 5 as never }),
    TypeError,
  );
  assert.throws(
    () =>
      new RungeKuttaIntegrator(rk4Tableau(), {
        events: [(_t: number, y: number) => y],
      }).serialize(),
    TypeError,
  );
  assert.throws(() => RungeKuttaIntegrator.deserialize("bad"), TypeError);
  assert.throws(() => ImplicitRungeKutta.deserialize("bad"), TypeError);
});
