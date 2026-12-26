import test from "node:test";
import assert from "node:assert/strict";

import {
  CumulativeIntegral,
  Dual,
  FiniteDifferencePlan,
  FiniteDifferenceStencil,
  RichardsonTable,
  SampledCurve,
  SpectralDerivative,
  TaylorSeries,
  chebyshevLobattoNodes,
  differentiateDual,
  dualDerivative,
  evaluateDual,
  fornbergWeights,
  richardsonDerivative,
} from "../../src/calculus/index.ts";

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

test("Dual carries first derivatives through arithmetic and elementary functions", () => {
  const x = new Dual(2, 1);
  assert.equal(x.value, 2);
  assert.equal(x.derivative, 1);
  assert.ok(x.validate() === true);
  assert.equal(Dual.constant(5).derivative, 0);
  assert.equal(Dual.variable(3).derivative, 1);

  const polynomial = x.mul(x).mul(x).sub(x.scale(2)).add(4);
  assert.equal(polynomial.value, 8);
  assert.equal(polynomial.derivative, 10);

  assertClose(dualDerivative((t) => t.sin().mul(t.exp()), 1.3), Math.exp(1.3) * (Math.sin(1.3) + Math.cos(1.3)), 1e-12);
  assertClose(dualDerivative((t) => t.log().div(t.add(1)), 2), (1 / 2) / 3 - Math.log(2) / 9, 1e-12);
  assertClose(dualDerivative((t) => t.pow(3).sqrt(), 4), 3, 1e-12);
  assertClose(
    dualDerivative((t) => t.atan().tanh().acos(), 0.2),
    (1 / 1.04) *
      (1 - Math.tanh(Math.atan(0.2)) ** 2) *
      (-1 / Math.sqrt(1 - Math.tanh(Math.atan(0.2)) ** 2)),
    1e-11,
  );

  const evaluated = evaluateDual((t) => t.mul(t), 3);
  assert.equal(evaluated.value, 9);
  assert.equal(evaluated.derivative, 6);
  const report = differentiateDual((t) => t.cos(), 0);
  assert.equal(report.value, 0);
  assert.ok(report.errorEstimate !== null);

  assert.throws(() => x.div(new Dual(0, 1)), RangeError);
  assert.throws(() => new Dual(-1, 1).sqrt(), RangeError);
  assert.throws(() => new Dual(0, 1).log(), RangeError);
  assert.throws(() => new Dual(1, 2).asin(), RangeError);

  const restored = Dual.deserialize(x.serialize());
  assert.ok(restored.equals(x));
});

test("TaylorSeries jets support arithmetic, calculus, transcendental functions, and composition", () => {
  const series = new TaylorSeries([1, 2, 3]);
  assert.equal(series.degree, 2);
  assert.equal(series.order, 2);
  assert.equal(series.evaluate(2), 17);
  assert.deepEqual([...series.derivative().coefficients], [2, 6]);
  assert.deepEqual([...series.derivative(2).coefficients], [6]);
  assert.deepEqual([...series.integral(5).coefficients], [5, 1, 1, 1]);
  assert.deepEqual([...series.derivativeValues()], [1, 2, 6]);
  assert.deepEqual([...series.derivatives()], [1, 2, 6]);
  assert.equal(series.derivativeValue(2), 6);
  assert.equal(series.derivativeAt(2), 14);

  assert.deepEqual([...new TaylorSeries([-1, 0, 1]).add([1, 0, 1]).coefficients], [0, 0, 2]);
  assert.deepEqual([...new TaylorSeries([1, 2, 3]).mul([1, 1]).coefficients], [1, 3, 5]);
  assert.deepEqual([...new TaylorSeries([1, 2, 3]).div([1, 1]).coefficients], [1, 1, 2]);
  assert.deepEqual([...new TaylorSeries([2, 1]).pow(2).coefficients], [4, 4]);
  assert.deepEqual([...new TaylorSeries([4, 4, 1]).sqrt().coefficients], [2, 1, 0]);
  assert.deepEqual([...new TaylorSeries([1, 2]).reciprocal().coefficients], [1, -2]);

  assertClose(TaylorSeries.fromFunction((t) => t.exp(), 0, 5).coefficient(4), 1 / 24, 1e-12);
  assertClose(TaylorSeries.fromFunction((t) => t.log(), 1, 4).coefficient(3), 1 / 3, 1e-12);
  assertClose(TaylorSeries.fromFunction((t) => t.sin().mul(t.cos()), 0.4, 4).derivativeValue(1), Math.cos(0.8), 1e-11);
  assertClose(TaylorSeries.fromFunction((t) => t.tan(), 0.3, 4).derivativeValue(2), 2 * Math.tan(0.3) / Math.cos(0.3) ** 2, 1e-10);
  assertClose(TaylorSeries.fromFunction((t) => t.atan(), 0.5, 4).derivativeValue(1), 0.8, 1e-12);
  assertClose(TaylorSeries.fromFunction((t) => t.asin(), 0.2, 4).derivativeValue(1), 1 / Math.sqrt(1 - 0.04), 1e-11);
  assertClose(TaylorSeries.fromFunction((t) => t.sinh(), 0.6, 4).derivativeValue(2), Math.sinh(0.6), 1e-12);
  assertClose(TaylorSeries.fromFunction((t) => t.tanh(), 0.4, 4).derivativeValue(2), -2 * Math.tanh(0.4) / Math.cosh(0.4) ** 2, 1e-11);
  assertClose(TaylorSeries.fromFunction((t) => t.abs(), -2, 2).value, 2, 1e-12);

  const centered = TaylorSeries.fromFunction((t) => t.mul(t), 2, 3);
  assert.deepEqual([...centered.coefficients], [4, 4, 1, 0]);
  assert.equal(centered.center, 2);
  const shifted = centered.shift(0);
  assertClose(shifted.evaluate(3), 9, 1e-12);
  assertClose(centered.evaluate(5), 25, 1e-12);

  const composed = TaylorSeries.fromFunction((t) => t.exp(), 0, 4).compose(
    new TaylorSeries([0, 1, 1, 0, 0], 0),
  );
  assertClose(composed.evaluate(0.05), Math.exp(0.05 + 0.05 * 0.05), 1e-6);
  assertClose(composed.derivativeAt(0.05), (1 + 0.1) * Math.exp(0.05 + 0.05 * 0.05), 1e-4);

  assert.throws(() => new TaylorSeries([1, 2], 0).add(new TaylorSeries([1, 2], 1)), RangeError);
  assert.throws(() => new TaylorSeries([0, 1]).log(), RangeError);
  assert.throws(() => new TaylorSeries([1, 1]).div([0, 0]), RangeError);
  assert.throws(() => new TaylorSeries([0, 1]).sqrt(), RangeError);

  const restored = TaylorSeries.deserialize(centered.serialize());
  assert.ok(restored.equals(centered));
  assert.ok(centered.validate() === true);
});

test("FiniteDifferenceStencil builds exact classic weights and validates moment conditions", () => {
  const central = FiniteDifferenceStencil.central(1, 2);
  assert.deepEqual([...central.offsets], [-1, 0, 1]);
  assert.deepEqual([...central.weights], [-0.5, 0, 0.5]);
  assert.equal(central.derivativeOrder, 1);
  assert.equal(central.accuracyOrder, 2);
  assert.equal(central.nodePosition, 1);
  assert.ok(central.validate() === true);

  const second = FiniteDifferenceStencil.central(2, 2);
  assert.deepEqual([...second.offsets], [-1, 0, 1]);
  assert.deepEqual([...second.weights], [1, -2, 1]);
  assert.ok(second.validate() === true);

  const fourth = FiniteDifferenceStencil.central(1, 4);
  assert.deepEqual([...fourth.offsets], [-2, -1, 0, 1, 2]);
  assert.deepEqual([...fourth.weights], [1 / 12, -2 / 3, 0, 2 / 3, -1 / 12]);
  assert.ok(fourth.validate() === true);

  const forward = FiniteDifferenceStencil.forward(1, 2);
  assert.deepEqual([...forward.offsets], [0, 1, 2]);
  assert.deepEqual([...forward.weights], [-1.5, 2, -0.5]);
  assert.equal(forward.nodePosition, 0);
  assert.ok(forward.validate() === true);

  const backward = FiniteDifferenceStencil.backward(2, 1);
  assert.deepEqual([...backward.offsets], [-2, -1, 0]);
  assert.deepEqual([...backward.weights], [1, -2, 1]);
  assert.equal(backward.nodePosition, 2);

  const oneSided = FiniteDifferenceStencil.oneSided({ derivativeOrder: 1, accuracyOrder: 2, side: "forward" });
  assert.ok(oneSided.validate() === true);

  const fitted = FiniteDifferenceStencil.fromOffsets([0, 2, 5], 1);
  assert.ok(fitted.validate() === true);
  const h = 1e-4;
  assertClose(fitted.apply((x) => x * x + 3 * x, 0, 1), 3, 1e-10);
  assertClose(central.apply(Math.sin, 1, h), Math.cos(1), 1e-8);
  assertClose(fourth.apply(Math.sin, 1, h), Math.cos(1), 1e-10);

  const scaled = central.scaled(1e-4);
  assertClose(scaled.applyFunction(Math.sin, 1), Math.cos(1), 1e-8);

  const values = [0, 1, 4, 9, 16];
  assertClose(central.apply(values, 2, 1), 4, 1e-12);
  assertClose(second.apply(values, 2, 1), 2, 1e-12);
  assert.throws(() => central.apply(values, 0, 1), RangeError);
  assert.throws(() => new FiniteDifferenceStencil([0, 0, 1], [0, 0, 1]), RangeError);
  assert.equal(
    typeof new FiniteDifferenceStencil([-1, 0, 1], [1, 0, 1], { derivativeOrder: 1, accuracyOrder: 2 }).validate(),
    "string",
  );

  const restored = FiniteDifferenceStencil.deserialize(central.serialize());
  assert.ok(restored.validate() === true);
  assert.deepEqual([...restored.weights], [...central.weights]);
});

test("FiniteDifferencePlan differentiates uniform, boundary, periodic, and explicit grids", () => {
  const h = 0.05;
  const size = 9;
  const plan = new FiniteDifferencePlan({ spacing: h, size, derivativeOrder: 1, accuracyOrder: 2 });
  assert.ok(plan.validate() === true);
  assert.equal(plan.nodes.length, size);
  const values = Float64Array.from({ length: size }, (_, index) => Math.sin(index * h));
  const derivative = plan.apply(values);
  assert.equal(derivative.length, size);
  for (let index = 0; index < size; index++) {
    assertClose(derivative[index], Math.cos(index * h), 5e-3, `node ${index}`);
  }
  const out = new Float64Array(size);
  assert.equal(plan.apply(values, out), out);
  assertClose(out[4], derivative[4], 1e-12);
  const copy = new Float64Array(values);
  assert.equal(plan.applyInPlace(copy), copy);
  assertClose(copy[4], derivative[4], 1e-12);
  assertClose(plan.differentiate(values)[4], derivative[4], 1e-12);

  const second = new FiniteDifferencePlan({ spacing: 0.1, derivativeOrder: 2, accuracyOrder: 2 });
  const quadratic = Float64Array.from({ length: 7 }, (_, index) => (index * 0.1) ** 2);
  const secondValues = second.apply(quadratic);
  for (const value of secondValues) {
    assertClose(value, 2, 1e-10);
  }

  const periodicSize = 64;
  const periodStep = (2 * Math.PI) / periodicSize;
  const periodic = FiniteDifferencePlan.periodic(periodStep, { size: periodicSize });
  const periodicValues = Float64Array.from({ length: periodicSize }, (_, index) => Math.sin(index * periodStep));
  const periodicDerivative = periodic.apply(periodicValues);
  for (let index = 0; index < periodicSize; index++) {
    assertClose(periodicDerivative[index], Math.cos(index * periodStep), 2e-3);
  }
  assert.ok(periodic.validate() === true);

  const nodes = [0, 0.1, 0.3, 0.7, 1.2];
  const explicit = new FiniteDifferencePlan(nodes, { derivativeOrder: 1, accuracyOrder: 2 });
  assert.ok(explicit.validate() === true);
  const squares = nodes.map((x) => x * x);
  const explicitDerivative = explicit.apply(squares);
  for (let index = 0; index < nodes.length; index++) {
    assertClose(explicitDerivative[index], 2 * (nodes[index] as number), 1e-10);
  }
  assert.equal(explicit.stencilAt(0).validate(), true);
  assert.equal(explicit.stencils.length, nodes.length);
  assert.throws(() => new FiniteDifferencePlan({}), TypeError);
  assert.throws(() => new FiniteDifferencePlan([0, 1, 1], { derivativeOrder: 1 }), RangeError);
  assert.throws(() => new FiniteDifferencePlan({ spacing: 1, periodic: true }).apply([1, 2]), RangeError);

  const restored = FiniteDifferencePlan.deserialize(explicit.serialize());
  assert.ok(restored.validate() === true);
  assertClose(restored.apply(squares)[2], explicitDerivative[2], 1e-12);
  const restoredPeriodic = FiniteDifferencePlan.deserialize(periodic.serialize());
  assert.ok(restoredPeriodic.validate() === true);
  assertClose(restoredPeriodic.apply(periodicValues)[0], periodicDerivative[0], 1e-12);
});

test("RichardsonTable extrapolates error expansions and drives point derivatives", () => {
  const table = new RichardsonTable([1.01, 1.0025, 1.000625], { order: 2, factor: 2 });
  assert.equal(table.rows, 3);
  assert.equal(table.levels, 3);
  assertClose(table.value, 1, 1e-12);
  assertClose(table.get(2, 2), 1, 1e-12);
  assertClose(table.at(1, 1) as number, 1, 1e-12);
  assert.equal(table.at(0, 1), undefined);
  assert.deepEqual(table.toArray().map((row) => row.length), [1, 2, 3]);
  assert.equal(table.diagonals.length, 3);
  assert.ok(table.validate() === true);
  assert.throws(() => table.get(1, 2), RangeError);
  assert.throws(() => new RichardsonTable([1, 2], { factor: 1 }), RangeError);

  const mutable = new RichardsonTable({ order: 2, factor: 2 });
  mutable.add(1.01).add(1.0025).add(1.000625);
  assertClose(mutable.value, 1, 1e-12);

  const fromFunction = RichardsonTable.fromFunction((step) => 1 + 3 * step ** 2, {
    step: 0.2,
    levels: 4,
    factor: 2,
  });
  assertClose(fromFunction.value, 1, 1e-12);

  const derivative = RichardsonTable.derivative(Math.sin, 1, { step: 0.1, levels: 6 });
  assert.ok(derivative.validate() === true);
  assertClose(derivative.value, Math.cos(1), 1e-10);
  const report = richardsonDerivative(Math.exp, 0.5, { step: 0.1, levels: 5 });
  assertClose(Number(report.value), Math.exp(0.5), 1e-10);
  assert.ok(report.evaluations === 5);

  const restored = RichardsonTable.deserialize(table.serialize());
  assert.ok(restored.validate() === true);
  assertClose(restored.value, table.value, 1e-14);
});

test("SpectralDerivative builds Chebyshev-Lobatto differentiation and integration operators", () => {
  const nodes = chebyshevLobattoNodes(8);
  assertClose(nodes[0], -1, 1e-14);
  assertClose(nodes[nodes.length - 1], 1, 1e-14);
  for (let index = 1; index < nodes.length; index++) {
    assert.ok((nodes[index] as number) > (nodes[index - 1] as number));
  }
  const spectral = new SpectralDerivative(8);
  assert.equal(spectral.size, 8);
  assert.equal(spectral.degree, 7);
  assert.equal(spectral.matrix.rows, 8);
  assert.equal(spectral.matrix.columns, 8);
  assert.ok(spectral.validate() === true);
  assertClose(spectral.integrationWeights.reduce((a, b) => a + b, 0), 2, 1e-12);

  const linear = spectral.apply(spectral.nodes);
  for (const value of linear) {
    assertClose(value, 1, 1e-9);
  }
  const quadratic = spectral.nodes.map((x) => x * x);
  const dQuadratic = spectral.apply(quadratic);
  for (let index = 0; index < nodes.length; index++) {
    assertClose(dQuadratic[index], 2 * (nodes[index] as number), 1e-9);
  }
  const sine = spectral.applyFunction(Math.sin);
  for (let index = 0; index < nodes.length; index++) {
    assertClose(sine[index], Math.cos(nodes[index] as number), 1e-3);
  }
  assertClose(spectral.integrateFunction((x) => x * x), 2 / 3, 1e-12);
  assertClose(spectral.integrate(quadratic), 2 / 3, 1e-12);

  const shifted = new SpectralDerivative(12, { low: 0, high: 2 });
  assert.equal(shifted.low, 0);
  assert.equal(shifted.high, 2);
  const shiftedQuadratic = shifted.nodes.map((x) => x * x);
  const shiftedDerivative = shifted.apply(shiftedQuadratic);
  for (let index = 0; index < shifted.size; index++) {
    assertClose(shiftedDerivative[index], 2 * (shifted.nodes[index] as number), 1e-8);
  }
  assertClose(shifted.integrateFunction((x) => x * x), 8 / 3, 1e-10);
  assert.ok(shifted.validate() === true);

  const explicit = new SpectralDerivative([-1, -0.3, 0.2, 1]);
  assert.ok(explicit.validate() === true);
  assertClose(explicit.integrateFunction((x) => x * x), 2 / 3, 1e-12);

  const restored = SpectralDerivative.deserialize(spectral.serialize());
  assert.ok(restored.validate() === true);
  assertClose(restored.applyFunction(Math.sin)[3], sine[3], 1e-12);
  assert.throws(() => new SpectralDerivative(1), RangeError);
  assert.throws(() => new SpectralDerivative([-1, 0, -1]), RangeError);
});

test("SampledCurve differentiates, integrates, and answers cumulative range queries", () => {
  const nodes = [0, 1, 2, 3, 4];
  const values = nodes.map((x) => x * x);
  const curve = new SampledCurve(nodes, values);
  assert.ok(curve.validate() === true);
  assert.equal(curve.size, 5);
  assert.deepEqual([...curve], values);
  assert.deepEqual(curve.nodes, new Float64Array(nodes));
  assert.equal(curve.isUniform(), true);
  assert.equal(curve.uniformSpacing(), 1);
  assert.deepEqual([...curve.derivative().values], [0, 2, 4, 6, 8]);
  assert.deepEqual([...curve.derivativeValues()], [0, 2, 4, 6, 8]);
  assert.deepEqual([...curve.derivative({ derivativeOrder: 2 }).values], [2, 2, 2, 2, 2]);
  assert.equal(curve.derivative()[2], 4);
  assertClose(curve.integral(), curve.integral("trapezoid"), 1e-12);
  assertClose(curve.integral(), 22, 1e-12);
  assertClose(curve.integral("simpson"), 64 / 3, 1e-12);
  assertClose(curve.integral({ method: "simpson" }), 64 / 3, 1e-12);
  assertClose(curve.integrate("simpson"), 64 / 3, 1e-12);
  assertClose(curve.integral(1, 3), 9, 1e-12);
  assertClose(curve.integral(2, 2), 0, 1e-12);
  assert.throws(() => curve.integral(3, 1), RangeError);
  assert.throws(() => curve.integral(-1, 2), RangeError);

  const uniform = SampledCurve.uniform([0, 1, 4, 9], 0.5, 1);
  assert.deepEqual([...uniform.nodes], [1, 1.5, 2, 2.5]);
  const fromFunction = SampledCurve.fromFunction((x) => x * x, 0, 2, 5);
  assertClose(fromFunction.integral("simpson"), 8 / 3, 1e-12);

  const nonuniform = new SampledCurve([0, 0.5, 1.7, 2], [0, 1, 3, 2]);
  assert.equal(nonuniform.isUniform(), false);
  assert.ok(nonuniform.derivative().validate() === true);
  assert.ok(nonuniform.integral() > 0);

  const cumulative = curve.cumulativeIntegral();
  assert.ok(cumulative.validate() === true);
  assert.equal(cumulative.method, "trapezoid");
  assert.deepEqual([...cumulative.prefix], [0, 0.5, 3, 9.5, 22]);
  assert.deepEqual([...cumulative.prefixIntegrals], [...cumulative.cumulative]);
  assertClose(cumulative.total, curve.integral(), 1e-12);
  assertClose(cumulative.value, cumulative.total, 1e-12);
  assert.equal(cumulative.at(2), 3);
  assert.equal(cumulative.at(9), undefined);
  assert.equal(cumulative.prefixAt(3), 9.5);
  assertClose(cumulative.range(1, 3), 9, 1e-12);
  assertClose(cumulative.rangeIntegral(0, 4), 22, 1e-12);
  assertClose(cumulative.integral(), 22, 1e-12);
  assertClose(cumulative.integral(1, 3), 9, 1e-12);
  assertClose(cumulative.integralBetween(1, 3), 9, 1e-12);
  assertClose(cumulative.cumulativeAt(1.5), 0.5 + 0.875, 1e-12);
  assert.throws(() => cumulative.range(3, 1), RangeError);
  assert.throws(() => cumulative.prefixAt(5), RangeError);

  const simpsonCumulative = new CumulativeIntegral(curve, { method: "simpson" });
  assert.ok(simpsonCumulative.validate() === true);
  assertClose(simpsonCumulative.total, 64 / 3, 1e-12);
  assertClose(simpsonCumulative.integral(1, 3), 26 / 3, 1e-12);
  const extended = cumulative.extended(5, 25);
  assertClose(extended.total, 22 + 20.5, 1e-12);

  const restoredCurve = SampledCurve.deserialize(curve.serialize());
  assert.ok(restoredCurve.validate() === true);
  const restoredCumulative = CumulativeIntegral.deserialize(
    simpsonCumulative.serialize(),
  );
  assert.ok(restoredCumulative.validate() === true);
  assertClose(restoredCumulative.total, simpsonCumulative.total, 1e-12);
  assert.throws(() => new SampledCurve([0, 1, 1], [1, 2, 3]), RangeError);
  assert.throws(() => new SampledCurve([0, 1], [1]), RangeError);
});
