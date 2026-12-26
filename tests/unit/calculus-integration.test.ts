import test from "node:test";
import assert from "node:assert/strict";

import {
  AdaptiveQuadrature,
  CompositeQuadrature,
  GaussKronrodRule,
  GaussLegendreRule,
  NewtonCotesRule,
  RombergTable,
  SampledCurve,
  SampledIntegration,
  adaptiveQuadrature,
  compositeQuadrature,
  compositeSimpson,
  compositeTrapezoid,
  gaussKronrod,
  isQuadratureRule,
  newtonCotes,
  newtonCotesRule,
  quadratureRule,
  romberg,
  rombergTable,
  sampledIntegration,
} from "../../src/calculus/index.ts";
import {
  AdaptiveQuadrature as NumericAdaptiveQuadrature,
  GaussKronrodRule as NumericGaussKronrodRule,
  GaussLegendreRule as NumericGaussLegendreRule,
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

test("unified quadrature rules expose nodes, weights, exactness, apply, and validation", () => {
  assert.equal(AdaptiveQuadrature, NumericAdaptiveQuadrature);
  assert.equal(GaussLegendreRule, NumericGaussLegendreRule);
  assert.equal(GaussKronrodRule, NumericGaussKronrodRule);

  const rules = [
    { rule: new GaussLegendreRule(4), degree: 7 },
    { rule: new GaussKronrodRule(), degree: 22 },
    { rule: new NewtonCotesRule(3), degree: 3 },
    { rule: new NewtonCotesRule(5), degree: 5 },
  ];
  for (const { rule, degree } of rules) {
    assert.ok(isQuadratureRule(rule));
    assert.equal(rule.validate(), true);
    assert.equal(rule.order, rule.nodes.length);
    assert.equal(rule.order, rule.weights.length);
    assert.equal(rule.n, rule.order);
    assert.equal(rule.nodeCount, rule.order);
    assert.equal(rule.exactDegree, degree);
    const power = Math.min(degree, 6);
    const expected = 1 / (power + 1);
    assertClose(
      rule.apply((x) => x ** power, 0, 1),
      expected,
      1e-12,
      `${rule.constructor.name} degree ${power}`,
    );
    const nodes = rule.nodes;
    nodes[0] = 99;
    assert.notEqual(rule.nodes[0], 99, "nodes getter returns a copy");
    const restored = (rule.constructor as typeof GaussLegendreRule).deserialize(
      rule.serialize(),
    );
    assert.equal(restored.validate(), true);
  }

  const trapezoid = new NewtonCotesRule(2);
  assert.deepEqual([...trapezoid.nodes], [-1, 1]);
  assert.deepEqual([...trapezoid.weights], [1, 1]);
  const midpoint = new NewtonCotesRule(1);
  assert.deepEqual([...midpoint.nodes], [0]);
  assert.deepEqual([...midpoint.weights], [2]);
  const simpson = newtonCotesRule(3);
  assert.deepEqual([...simpson.nodes], [-1, 0, 1]);
  assertClose(simpson.weights[0] as number, 1 / 3, 1e-12);
  assertClose(simpson.weights[1] as number, 4 / 3, 1e-12);
  assertClose(simpson.weights[2] as number, 1 / 3, 1e-12);

  const integrated = newtonCotes((x) => x ** 3, 0, 1, 3);
  assert.equal(integrated.status, "converged");
  assertClose(integrated.value, 1 / 4, 1e-12, "simpson cubic");
  assert.equal(integrated.evaluations, 3);
  assert.equal(newtonCotes(4).order, 4);

  assert.equal(quadratureRule("gaussLegendre", 5).order, 5);
  assert.equal(quadratureRule("gaussKronrod").order, 15);
  assert.equal(quadratureRule("trapezoid").order, 2);
  assert.equal(quadratureRule("simpson").order, 3);
  assert.ok(quadratureRule("newtonCotes", 4) instanceof NewtonCotesRule);
  assert.ok(quadratureRule(new NewtonCotesRule(3)) instanceof NewtonCotesRule);
  assert.equal(quadratureRule("legendre").exactDegree, 15);
  assert.throws(() => quadratureRule("unknown-rule"), TypeError);

  assert.throws(() => new NewtonCotesRule(0), RangeError);
  assert.throws(() => new NewtonCotesRule(1.5), TypeError);
  assert.throws(() => new NewtonCotesRule(11), RangeError);
  assert.throws(() => new NewtonCotesRule(3).apply((x) => x, 2, 1), RangeError);
  assert.throws(
    () => new NewtonCotesRule(3).apply(() => Number.NaN, 0, 1),
    TypeError,
  );
  assert.throws(() => GaussKronrodRule.deserialize("not-json"), TypeError);
});

test("Newton-Cotes moments validate and high-order weights are finite", () => {
  for (let order = 1; order <= 10; order++) {
    const rule = new NewtonCotesRule(order);
    assert.equal(rule.validate(), true, `order ${order}`);
    assert.equal(rule.exactDegree, order % 2 === 1 ? order : order - 1);
    const degree = rule.exactDegree;
    const expected = degree % 2 === 0 ? 2 / (degree + 1) : 0;
    let sum = 0;
    for (let index = 0; index < rule.order; index++) {
      sum +=
        (rule.weights[index] as number) *
        (rule.nodes[index] as number) ** degree;
    }
    assertClose(sum, expected, 1e-7, `moment ${order}`);
  }
});

test("CompositeQuadrature applies one rule across fixed equal panels", () => {
  const composite = new CompositeQuadrature({
    rule: new NewtonCotesRule(3),
    panels: 4,
  });
  assert.equal(composite.validate(), true);
  assert.equal(composite.panels, 4);
  assert.equal(composite.panelCount, 4);
  assert.equal(composite.subdivisions, 4);
  assert.equal(composite.order, 3);
  assert.equal(composite.exactDegree, 3);

  const result = composite.integrate((x) => x * x, 0, 1);
  assert.equal(result.status, "converged");
  assert.equal(result.converged, true);
  assertClose(result.value, 1 / 3, 1e-12, "composite simpson x^2");
  assert.equal(result.iterations, 4);
  assert.equal(result.evaluations, 12);
  assert.equal(result.intervals.length, 4);
  assertClose(result.intervals[0]?.low as number, 0, 1e-15);
  for (let index = 1; index < result.intervals.length; index++) {
    assertClose(
      result.intervals[index]?.low as number,
      result.intervals[index - 1]?.high as number,
      1e-15,
    );
  }
  assertClose(
    result.intervals[result.intervals.length - 1]?.high as number,
    1,
    1e-15,
  );
  let intervalSum = 0;
  for (const interval of result.intervals) {
    intervalSum += interval.value;
  }
  assertClose(intervalSum, result.value, 1e-12);

  const bypass = new CompositeQuadrature(new GaussLegendreRule(5), 2);
  assertClose(bypass.apply((x) => Math.exp(x), 0, 1), Math.E - 1, 1e-12);
  const named = compositeQuadrature({ rule: "simpson", ruleOrder: 3, panels: 2 });
  assertClose(named.apply((x) => x ** 3, 0, 2), 4, 1e-12);
  const stringForm = compositeQuadrature("trapezoid", 10);
  assertClose(stringForm.apply((x) => x, 0, 1), 0.5, 1e-12);
  assertClose(
    compositeTrapezoid((x) => x * x, 0, 1, 100).value,
    1 / 3,
    1e-4,
  );
  assertClose(compositeSimpson((x) => x * x, 0, 1, 2).value, 1 / 3, 1e-12);

  const quarterly = new CompositeQuadrature({
    rule: new GaussKronrodRule(),
    panels: 2,
  }).integrate((x) => x ** 20, 0, 1);
  assert.ok(quarterly.error > 0);
  assert.equal(quarterly.evaluations, 30);
  assertClose(quarterly.value, 1 / 21, 1e-12);

  const deserialized = CompositeQuadrature.deserialize(composite.serialize());
  assert.equal(deserialized.validate(), true);
  assert.equal(deserialized.panels, 4);
  assert.equal(deserialized.rule.order, 3);
  assertClose(deserialized.apply((x) => x * x, 0, 1), 1 / 3, 1e-12);

  const zero = composite.integrate((x) => x, 2, 2);
  assert.equal(zero.value, 0);
  assert.equal(zero.evaluations, 0);
  assert.equal(zero.intervals.length, 0);
  assert.throws(() => composite.integrate((x) => x, 2, 1), RangeError);
  assert.throws(() => new CompositeQuadrature({ panels: 0 }), RangeError);
  assert.throws(() => new CompositeQuadrature({ panels: 1.5 }), TypeError);
  assert.throws(
    () => composite.apply(() => Number.POSITIVE_INFINITY, 0, 1),
    TypeError,
  );
});

test("RombergTable builds repeated trapezoid levels and Richardson diagonals", () => {
  const table = new RombergTable(Math.exp, 0, 1, { levels: 8 });
  assert.equal(table.validate(), true);
  assert.equal(table.rows, 8);
  assert.equal(table.levels, 8);
  assert.equal(table.order, 2);
  assert.equal(table.factor, 2);
  assert.equal(table.low, 0);
  assert.equal(table.high, 1);
  assertClose(table.value, Math.E - 1, 1e-12, "romberg exp");
  assertClose(table.best, table.value, 1e-15);
  assertClose(table.integral, table.value, 1e-15);
  assert.equal(table.diagonals.length, 8);
  assert.equal(table.table.length, 8);
  assert.equal(table.table[3]?.length, 4);
  assertClose(table.get(0, 0), (Math.E ** 1 + Math.E ** 0) / 2, 1e-15);
  assertClose(table.trapezoids[1] as number, 1.7539310924648253, 1e-12);
  assertClose(table.get(7, 0), table.trapezoids[7] as number, 1e-15);
  assert.ok(table.richardson.validate() === true);
  assertClose(table.richardson.value, table.value, 1e-15);
  assert.equal(table.evaluations, 129);
  assert.equal(table.status, "converged");
  assert.equal(table.converged, true);
  assert.ok(table.error <= 1e-12);

  const limited = new RombergTable(Math.exp, 0, 1, {
    levels: 2,
    tolerance: 1e-14,
  });
  assert.equal(limited.rows, 2);
  assert.equal(limited.status, "maxIterations");
  assert.equal(limited.converged, false);

  const early = new RombergTable(Math.exp, 0, 1, { tolerance: 1e-12 });
  assert.ok(early.rows < 8);
  assert.equal(early.status, "converged");
  assert.ok(early.evaluations < 65);

  const sin = romberg(Math.sin, 0, Math.PI, { levels: 8 });
  assertClose(sin.value, 2, 1e-12, "romberg sin");
  assert.equal(rombergTable(Math.exp, 0, 1, { levels: 5 }).value, table.get(4, 4));

  const fromValues = new RombergTable(table.trapezoids, { factor: 2 });
  assert.equal(fromValues.validate(), true);
  assertClose(fromValues.value, table.value, 1e-15);
  assertClose(
    rombergTable(table.trapezoids, { factor: 2 }).value,
    table.value,
    1e-15,
  );

  const deserialized = RombergTable.deserialize(table.serialize());
  assert.equal(deserialized.validate(), true);
  assert.equal(deserialized.rows, 8);
  assertClose(deserialized.value, table.value, 1e-14);

  const zero = new RombergTable((x) => x, 2, 2, { levels: 4 });
  assert.equal(zero.value, 0);
  assert.equal(zero.evaluations, 0);
  assert.equal(zero.status, "converged");
  assert.throws(() => new RombergTable(Math.exp, 1, 0), RangeError);
  assert.throws(
    () => new RombergTable(() => Number.POSITIVE_INFINITY, 0, 1),
    TypeError,
  );
  assert.throws(() => new RombergTable(Math.exp, 0, 1, { factor: 1 }), RangeError);
  assert.throws(
    () => new RombergTable([1, 2], { order: 3 }),
    RangeError,
  );
});

test("SampledIntegration records rule and grid assumptions over nonuniform samples", () => {
  const nodes = [0, 0.25, 0.75, 1.5, 2];
  const values = nodes.map((x) => x * x);
  const curve = new SampledCurve(nodes, values);

  const trapezoid = new SampledIntegration(curve, { method: "trapezoid" });
  assert.equal(trapezoid.validate(), true);
  assert.equal(trapezoid.method, "trapezoid");
  assert.equal(trapezoid.rule, "trapezoid");
  assert.equal(trapezoid.size, 5);
  assert.equal(trapezoid.panels, 4);
  assert.equal(trapezoid.uniform, false);
  assert.equal(trapezoid.gridAssumption, "nonuniform");
  assert.equal(trapezoid.gridAssumptions.ascending, true);
  assert.equal(trapezoid.gridAssumptions.uniform, false);
  assert.equal(trapezoid.gridAssumptions.spacing, null);
  assert.equal(curve.integral("trapezoid"), trapezoid.total);
  assertClose(trapezoid.integral(), trapezoid.total, 1e-15);
  assertClose(trapezoid.apply(), trapezoid.total, 1e-15);
  assertClose(trapezoid.integral(0.25, 1.5), trapezoid.integralBetween(0.25, 1.5), 1e-15);
  assertClose(trapezoid.range(1, 3), trapezoid.prefixIntegrals[3] - trapezoid.prefixIntegrals[1], 1e-15);

  const simpson = new SampledIntegration(nodes, values, "simpson");
  assert.equal(simpson.validate(), true);
  assert.equal(simpson.method, "simpson");
  assertClose(simpson.total, curve.integral("simpson"), 1e-12);
  assert.equal(sampledIntegration(curve, "simpson").total, simpson.total);
  assert.equal(
    SampledIntegration.fromArrays(nodes, values, { method: "simpson" }).total,
    simpson.total,
  );

  const uniform = new SampledIntegration({ nodes: [0, 1, 2], values: [0, 1, 4] });
  assert.equal(uniform.uniform, true);
  assert.equal(uniform.spacing, 1);
  assert.equal(uniform.gridAssumption, "uniform");
  assert.equal(uniform.assumptions.panels, 2);

  const extended = uniform.extended(3, 9);
  assert.equal(extended.size, 4);
  assert.equal(uniform.size, 3);
  uniform.push(3, 9);
  assert.equal(uniform.size, 4);
  assertClose(uniform.total, extended.total, 1e-15);

  const restored = SampledIntegration.deserialize(simpson.serialize());
  assert.equal(restored.validate(), true);
  assert.equal(restored.method, "simpson");
  assertClose(restored.total, simpson.total, 1e-15);
  assert.throws(() => new SampledIntegration([0, 1, 1], [1, 2, 3]), RangeError);
  assert.throws(
    () => new SampledIntegration([0, 1, 2], [0, 1, 2], { method: "boole" as never }),
    TypeError,
  );
});

test("calculus reuses the heap-driven AdaptiveQuadrature from numeric", () => {
  const result = adaptiveQuadrature((x) => 1 / (1 + x * x), 0, 1, {
    tolerance: 1e-12,
  });
  assert.equal(result.status, "converged");
  assertClose(result.value, Math.PI / 4, 1e-12);
  const plan = new AdaptiveQuadrature({ tolerance: 1e-12 });
  assert.equal(plan.validate(), true);
  const planned = plan.integrate((x) => 1 / (1 + x * x), 0, 1);
  assertClose(planned.value, Math.PI / 4, 1e-12);
  const restored = AdaptiveQuadrature.deserialize(plan.serialize());
  assert.equal(restored.validate(), true);
  assertClose(
    restored.integrate((x) => 1 / (1 + x * x), 0, 1).value,
    Math.PI / 4,
    1e-12,
  );
  assert.ok(planned.iterations > 0);
  assert.ok(planned.evaluations % 15 === 0);
  assert.throws(
    () => adaptiveQuadrature((x) => Number.NaN, 0, 1),
    TypeError,
  );
});
