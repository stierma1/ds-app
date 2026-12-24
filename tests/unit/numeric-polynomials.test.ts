import test from "node:test";
import assert from "node:assert/strict";

import {
  ChebyshevSeries,
  Complex,
  Polynomial,
  SturmSequence,
  SubproductTree,
  aberth,
  bairstow,
  balancedCompanionMatrix,
  bisection,
  brent,
  chebyshevNodes,
  closedFormRoots,
  companionMatrix,
  companionMatrixRoots,
  durandKerner,
  halley,
  newton,
  polynomialRoots,
  quadraticRoots,
  ridders,
  secant,
  sturmRealRoots,
  sturmRoots,
} from "../../src/numeric/index.ts";
import type { PolynomialRootList } from "../../src/numeric/index.ts";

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

function assertComplexClose(
  actual: Complex,
  real: number,
  imaginary: number,
  tolerance = 1e-7,
  label = "",
): void {
  assert.ok(
    Math.abs(actual.real - real) <= tolerance * Math.max(1, Math.abs(real)),
    `${label} re: ${actual.real} vs ${real}`,
  );
  assert.ok(
    Math.abs(actual.imaginary - imaginary) <=
      tolerance * Math.max(1, Math.abs(imaginary)),
    `${label} im: ${actual.imaginary} vs ${imaginary}`,
  );
}

function compareRootSets(
  actual: PolynomialRootList,
  expected: Array<[number, number]>,
  tolerance = 1e-6,
  label = "",
): void {
  assert.equal(actual.length, expected.length, `${label} count`);
  const remaining = new Set(expected.map((_, index) => index));
  for (const root of actual) {
    let bestIndex = -1;
    let bestDistance = Number.POSITIVE_INFINITY;
    for (const index of remaining) {
      const [real, imaginary] = expected[index] as [number, number];
      const distance = Math.hypot(
        root.value.real - real,
        root.value.imaginary - imaginary,
      );
      if (distance < bestDistance) {
        bestDistance = distance;
        bestIndex = index;
      }
    }
    assert.ok(bestIndex >= 0, `${label} unmatched root ${root.value.toString()}`);
    const [real, imaginary] = expected[bestIndex] as [number, number];
    assert.ok(
      bestDistance <= tolerance * Math.max(1, Math.hypot(real, imaginary)),
      `${label} ${root.value.toString()} vs (${real}, ${imaginary}); distance ${bestDistance}`,
    );
    remaining.delete(bestIndex);
  }
}

test("Polynomial construction, evaluation, calculus, and serialization", () => {
  const polynomial = new Polynomial([1, 2, 3, 0, 0]);
  assert.equal(polynomial.degree, 2);
  assert.equal(polynomial.length, 3);
  assert.equal(polynomial.leadingCoefficient, 3);
  assert.equal(polynomial.constantTerm, 1);
  assert.equal(polynomial.coefficient(2), 3);
  assert.equal(polynomial.coefficient(5), 0);
  assert.deepEqual([...polynomial.coefficients], [1, 2, 3]);
  assert.equal(polynomial.evaluate(2), 17);
  const { value, derivative } = polynomial.evaluateWithDerivative(2);
  assert.equal(value, 17);
  assert.equal(derivative, 14);

  const complexValue = polynomial.evaluateComplex(new Complex(0, 1));
  assertComplexClose(complexValue, -2, 2);
  assertComplexClose(polynomial.evaluateComplex({ re: 1, im: 0 }), 6, 0);

  assert.deepEqual([...polynomial.derivative().coefficients], [2, 6]);
  assert.deepEqual(
    [...polynomial.derivative(2).coefficients],
    [6],
  );
  assert.deepEqual([...polynomial.derivative(3).coefficients], []);
  assert.deepEqual(
    [...polynomial.integral(5).coefficients],
    [5, 1, 1, 1],
  );

  assert.equal(polynomial.clone().validate(), true);
  assert.ok(polynomial.equals(polynomial.clone()));
  assert.ok(!polynomial.equals([1, 2, 4]));
  const serialized = polynomial.serialize();
  const restored = Polynomial.deserialize(serialized);
  assert.ok(restored.equals(polynomial));
  assert.equal(restored.serialize(), serialized);
  assert.throws(
    () => Polynomial.deserialize('{"type":"Polynomial","version":1,"coefficients":[1,0]}'),
    TypeError,
  );

  const zero = Polynomial.zero();
  assert.equal(zero.degree, -1);
  assert.equal(zero.isZero, true);
  assert.equal(zero.coefficient(0), 0);
  assert.equal(zero.evaluate(9), 0);
  assert.equal(zero.validate(), true);
  assert.equal(Polynomial.constant(7).evaluate(3), 7);
  assert.deepEqual([...Polynomial.monomial(3, 2).coefficients], [0, 0, 0, 2]);
  assert.equal(Polynomial.one().constantTerm, 1);
  assert.throws(() => polynomial.coefficient(-1), RangeError);
  assert.throws(() => polynomial.evaluate(Number.NaN), TypeError);
  assert.throws(() => new Polynomial([1, Number.POSITIVE_INFINITY]), TypeError);
});

test("Polynomial arithmetic, composition, powers, and roots factory", () => {
  const a = new Polynomial([-1, 0, 1]); // x^2 - 1
  const b = new Polynomial([1, 1]); // x + 1
  assert.deepEqual([...a.add(b).coefficients], [0, 1, 1]);
  assert.deepEqual([...a.sub(b).coefficients], [-2, -1, 1]);
  assert.deepEqual([...a.neg().coefficients], [1, 0, -1]);
  assert.deepEqual([...b.scale(3).coefficients], [3, 3]);
  assert.deepEqual([...a.multiply(b).coefficients], [-1, -1, 1, 1]);
  assert.deepEqual([...a.multiply(Polynomial.zero()).coefficients], []);
  assert.deepEqual([...new Polynomial([1, 1]).power(4).coefficients], [1, 4, 6, 4, 1]);
  assert.deepEqual([...new Polynomial([1, 1]).power(0).coefficients], [1]);
  assert.deepEqual([...a.monic().coefficients], [-1, 0, 1]);
  assert.equal(new Polynomial([2, 4]).monic().leadingCoefficient, 1);
  assert.throws(() => Polynomial.zero().monic(), RangeError);

  const composed = new Polynomial([1, 0, 1]).compose([1, 1]); // (x+1)^2 + 1
  assert.deepEqual([...composed.coefficients], [2, 2, 1]);
  assert.equal(composed.evaluate(2), 10);

  const fromRoots = Polynomial.fromRoots([1, 2, 3]);
  assert.deepEqual([...fromRoots.coefficients], [-6, 11, -6, 1]);
  assert.equal(fromRoots.evaluate(1), 0);
  assert.equal(fromRoots.evaluate(2), 0);
  assert.equal(fromRoots.evaluate(3), 0);
  assert.equal(Polynomial.fromRoots([1, 2], 2).leadingCoefficient, 2);
  assert.throws(() => Polynomial.fromRoots([1], 0), RangeError);
});

test("Polynomial division, GCD, square-free decomposition, and fast paths", () => {
  const dividend = new Polynomial([-6, 11, -6, 1]); // (x-1)(x-2)(x-3)
  const divisor = new Polynomial([-3, 1]); // x - 3
  const { quotient, remainder } = dividend.divideAndRemainder(divisor);
  assert.deepEqual([...quotient.coefficients], [2, -3, 1]);
  assert.equal(remainder.isZero, true);
  assert.deepEqual([...dividend.divide(divisor).coefficients], [2, -3, 1]);
  assert.equal(dividend.remainder(divisor).isZero, true);
  assert.deepEqual(
    [...new Polynomial([1, 2]).divideAndRemainder([1, 1, 1]).quotient.coefficients],
    [],
  );
  assert.throws(() => dividend.divideAndRemainder(Polynomial.zero()), RangeError);

  const gcd = new Polynomial([-1, 0, 1]).gcd(new Polynomial([1, -2, 1]));
  assert.deepEqual([...gcd.coefficients], [-1, 1]);
  assert.equal(new Polynomial([-1, 0, 1]).gcd([1, 0, 1]).degree, 0);
  assert.equal(Polynomial.zero().gcd(Polynomial.zero()).isZero, true);
  assert.deepEqual(
    [...new Polynomial([1, 0, 1]).lcm(new Polynomial([1, 1])).coefficients],
    [1, 1, 1, 1],
  );

  const repeated = Polynomial.fromRoots([1, 1, 1, 2, 2, 3]);
  const factors = repeated.squareFreeDecomposition();
  assert.equal(factors.length, 3);
  const byMultiplicity = new Map(
    factors.map((factor) => [factor.multiplicity, factor.polynomial]),
  );
  assert.ok((byMultiplicity.get(3) as Polynomial).equals([-1, 1], 1e-9));
  assert.ok((byMultiplicity.get(2) as Polynomial).equals([-2, 1], 1e-9));
  assert.ok((byMultiplicity.get(1) as Polynomial).equals([-3, 1], 1e-9));
  assert.ok(repeated.squareFreePart().equals([-6, 11, -6, 1], 1e-9));
  assert.equal(Polynomial.zero().squareFreeDecomposition().length, 0);
  assert.equal(Polynomial.constant(4).squareFreeDecomposition().length, 0);
  assert.throws(() => Polynomial.zero().squareFreePart(), RangeError);

  const big = Polynomial.fromRoots(
    Array.from({ length: 90 }, (_, index) => Math.cos(index * 1.7) * 0.5),
  );
  const bigDivisor = new Polynomial(
    Array.from({ length: 35 }, (_, index) => Math.sin(index * 2.3) * 0.1 + 0.2),
  );
  const result = big.divideAndRemainder(bigDivisor);
  assert.ok(result.remainder.degree < bigDivisor.degree);
  const reconstructed = result.quotient.multiply(bigDivisor).add(result.remainder);
  for (let index = 0; index <= big.degree; index++) {
    assertClose(
      reconstructed.coefficient(index),
      big.coefficient(index),
      1e-9,
      `reconstructed coefficient ${index}`,
    );
  }
  const product = Polynomial.fromRoots(
    Array.from({ length: 45 }, (_, index) => (index + 1) * 0.05),
  ).multiply(
    Polynomial.fromRoots(
      Array.from({ length: 47 }, (_, index) => -(index + 2) * 0.05),
    ),
  );
  assert.equal(product.degree, 92);
  assert.equal(product.validate(), true);
  assert.ok(Math.abs(product.evaluate(0.05)) < 1e-6);
});

test("Polynomial companion matrix and roots method", () => {
  const polynomial = new Polynomial([-6, 11, -6, 1]);
  const matrix = companionMatrix(polynomial);
  assert.equal(matrix.rows, 3);
  assert.equal(matrix.columns, 3);
  assert.equal(matrix.get(0, 2), 6);
  assert.equal(matrix.get(1, 0), 1);
  assert.equal(matrix.get(2, 2), 6);
  assert.equal(matrix.validate(), true);
  const balanced = balancedCompanionMatrix(polynomial);
  assert.equal(balanced.validate(), true);
  const roots = polynomial.roots();
  compareRootSets(roots, [[1, 0], [2, 0], [3, 0]]);
  assert.equal(roots.status, "converged");
  assert.equal(roots.roots, roots);
  assert.ok(roots.every((root) => root.multiplicity === 1));
  assert.ok(roots.every((root) => root.residual < 1e-9));
  assert.throws(() => Polynomial.zero().companionMatrix(), RangeError);
});

test("ChebyshevSeries evaluation, conversion, calculus, and interpolation", () => {
  const nodes4 = chebyshevNodes(4);
  for (let index = 0; index < 4; index++) {
    assertClose(
      nodes4[index] as number,
      Math.cos(((2 * index + 1) * Math.PI) / 8),
      1e-12,
    );
  }

  const power = new Polynomial([1, 2, -1, 0.5, 3, -2, 1]);
  const series = ChebyshevSeries.fromPowerBasis(power);
  const roundTrip = series.toPowerBasis();
  for (let index = 0; index <= power.degree; index++) {
    assertClose(roundTrip.coefficient(index), power.coefficient(index), 1e-9);
  }
  for (let x = -1; x <= 1.0001; x += 0.25) {
    assertClose(series.evaluate(x), power.evaluate(x), 1e-9, `evaluate ${x}`);
  }

  const derivative = series.derivative();
  for (let x = -1; x <= 1.0001; x += 0.25) {
    assertClose(
      derivative.evaluate(x),
      power.derivative().evaluate(x),
      1e-7,
      `derivative ${x}`,
    );
  }
  const integral = series.integral(2);
  assertClose(integral.evaluate(0), 2, 1e-9);
  for (let x = -1; x <= 1.0001; x += 0.25) {
    assertClose(
      integral.evaluate(x),
      power.integral(2).evaluate(x),
      1e-7,
      `integral ${x}`,
    );
    assertClose(
      integral.derivative().evaluate(x),
      power.evaluate(x),
      1e-7,
      `integral derivative ${x}`,
    );
  }

  const nodes = ChebyshevSeries.nodes(5);
  const sampledPolynomial = new Polynomial([1, 0.5, 0, -2, 1]);
  const sampled = Array.from(nodes, (x) => sampledPolynomial.evaluate(x));
  const interpolated = ChebyshevSeries.interpolate(sampled);
  for (const x of [nodes[0] as number, nodes[2] as number, 0.2]) {
    assertClose(
      interpolated.evaluate(x),
      sampledPolynomial.evaluate(x),
      1e-7,
      `canonical interpolation ${x}`,
    );
  }
  const arbitrary = ChebyshevSeries.interpolate([0, 1, 2, 3], [0, 1, 4, 9]);
  for (const x of [0, 1, 2, 3, 1.5]) {
    assertClose(arbitrary.evaluate(x), x * x, 1e-8);
  }
  assert.throws(
    () => ChebyshevSeries.interpolate([1, 1], [1, 2]),
    RangeError,
  );
  const restored = ChebyshevSeries.deserialize(series.serialize());
  assert.ok(restored.equals(series, 1e-12));
  assert.equal(restored.validate(), true);
  assert.equal(ChebyshevSeries.zero().evaluate(3), 0);
  assert.equal(ChebyshevSeries.constant(4).evaluate(3), 4);
});

test("SubproductTree multipoint evaluation and interpolation", () => {
  const points = [-2, -0.5, 0, 0.7, 3, 4];
  const tree = new SubproductTree(points);
  assert.equal(tree.size, 6);
  assert.equal(tree.count, 6);
  assert.equal(tree.height, 4);
  assert.equal(tree.nodeCount, 11);
  assert.equal(tree.validate(), true);
  assert.deepEqual([...tree.points], points);
  assert.equal(tree.root.evaluate(0), 0);
  assert.equal(tree.root.degree, 6);
  assert.deepEqual(tree.levels().map((level) => level.length), [1, 2, 4, 4]);

  const polynomial = new Polynomial([1, -2, 0.5, 1]);
  const values = tree.evaluate(polynomial);
  for (let index = 0; index < points.length; index++) {
    assertClose(values[index] as number, polynomial.evaluate(points[index] as number), 1e-8);
  }
  const values2 = tree.evaluateAll(polynomial);
  assert.deepEqual([...values2], [...values]);

  const sampleValues = points.map(
    (x) => Math.sin(x) + 0.3 * x * x - 0.1 * x * x * x,
  );
  const interpolation = tree.interpolate(sampleValues);
  assert.equal(interpolation.degree, 5);
  for (let index = 0; index < points.length; index++) {
    assertClose(
      interpolation.evaluate(points[index] as number),
      sampleValues[index] as number,
      1e-8,
    );
  }
  const reevaluated = tree.evaluate(interpolation);
  assert.equal(reevaluated.length, points.length);
  for (let index = 0; index < points.length; index++) {
    assertClose(
      reevaluated[index] as number,
      sampleValues[index] as number,
      1e-8,
    );
  }
  const weights = tree.barycentricWeights();
  let weightedSum = 0;
  for (let index = 0; index < points.length; index++) {
    weightedSum += (weights[index] as number) * interpolation.evaluate(points[index] as number);
  }
  assertClose(weightedSum, interpolation.leadingCoefficient, 1e-7);

  const empty = new SubproductTree([]);
  assert.equal(empty.size, 0);
  assert.equal(empty.height, 0);
  assert.equal(empty.validate(), true);
  assert.deepEqual([...empty.root.coefficients], [1]);
  assert.equal(empty.evaluate(polynomial).length, 0);
  assert.equal(empty.interpolate([]).isZero, true);
  assert.throws(() => empty.interpolate([1]), RangeError);

  assert.throws(
    () => new SubproductTree([1, 1]).interpolate([2, 3]),
    RangeError,
  );
  const restored = SubproductTree.deserialize(tree.serialize());
  assert.deepEqual([...restored.points], points);
  assert.equal(restored.validate(), true);
  assert.throws(() => new SubproductTree([1, Number.NaN]), TypeError);
});

test("SturmSequence counts, isolates, and refines distinct real roots", () => {
  const polynomial = Polynomial.fromRoots([-2, -1, 0, 1, 2]);
  const sturm = new SturmSequence(polynomial);
  assert.equal(sturm.validate(), true);
  assert.equal(sturm.degree, 5);
  assert.equal(sturm.countRoots(-10, 10), 5);
  assert.equal(sturm.countRoots(0, 10), 2);
  assert.equal(sturm.countRoots(-10, 0), 3);
  assert.equal(sturm.countRoots(-10, -2), 1);
  assert.equal(sturm.countRoots(-10, -2.5), 0);
  assert.equal(sturm.countRoots(-10, -1.5), 1);
  assert.equal(sturm.countRoots(-10, -1), 2);
  assert.throws(() => sturm.countRoots(5, 4), RangeError);
});

test("SturmSequence isolation, repeated roots, complex roots, and serialization", () => {
  // Real roots -1 and 3 plus a repeated root at 2, with a complex pair.
  const mixed = Polynomial.fromRoots([-1, 2, 2, 3]).multiply(
    new Polynomial([1, 0, 1]),
  );
  const sturm = new SturmSequence(mixed);
  assert.equal(sturm.validate(), true);
  assert.equal(sturm.countRoots(-10, 10), 3);
  const intervals = sturm.isolate({ precision: 1e-6 });
  assert.equal(intervals.length, 3);
  for (let index = 1; index < intervals.length; index++) {
    assert.ok(
      (intervals[index] as { low: number }).low >=
        (intervals[index - 1] as { high: number }).high,
    );
  }
  const real = sturm.realRoots({ precision: 1e-8 });
  assert.equal(real.length, 3);
  assertClose(real[0] as number, -1, 1e-7);
  assertClose(real[1] as number, 2, 1e-7);
  assertClose(real[2] as number, 3, 1e-7);
  assert.deepEqual([...sturmRealRoots(mixed, { precision: 1e-8 })], [...real]);
  const rootList = sturmRoots(mixed, { precision: 1e-8 });
  assert.equal(rootList.length, 3);
  assert.ok(rootList.some((root) => root.multiplicity === 2));
  assert.ok(rootList.every((root) => root.multiplicity !== null));

  const restored = SturmSequence.deserialize(sturm.serialize());
  assert.equal(restored.validate(), true);
  assert.equal(restored.countRoots(-10, 10), 3);
  assert.throws(() => new SturmSequence(Polynomial.zero()), RangeError);
  assert.equal(new SturmSequence(Polynomial.constant(4)).countRoots(-1, 1), 0);
  assert.throws(
    () => sturm.countRoots(2, 1),
    RangeError,
  );
});

test("Root finders: closed forms, Aberth, Durand-Kerner, companion, Bairstow", () => {
  const quadratic = quadraticRoots(1, -1e8 - 1, 1e8);
  assert.equal(quadratic.status, "converged");
  const realRoots = quadratic.map((root) => root.value.real).sort((a, b) => a - b);
  assertClose(realRoots[0] as number, 1, 1e-8);
  assertClose(realRoots[1] as number, 1e8, 1e-8);
  const complexQuadratic = quadraticRoots(1, 0, 1);
  compareRootSets(complexQuadratic, [[0, 1], [0, -1]]);
  const doubleRoot = quadraticRoots(1, -2, 1);
  assert.equal(doubleRoot.length, 1);
  assert.equal(doubleRoot[0]?.multiplicity, 2);
  assertClose(doubleRoot[0]?.value.real as number, 1);
  assert.throws(() => closedFormRoots(new Polynomial([0, 0, 0, 1])), RangeError);
  assert.throws(() => quadraticRoots(0, 0, 0), RangeError);

  const rounded = new Polynomial([1, 0, 0, 0, 1]); // x^4 + 1
  const expectedQuartic: Array<[number, number]> = [
    [-Math.SQRT1_2, -Math.SQRT1_2],
    [-Math.SQRT1_2, Math.SQRT1_2],
    [Math.SQRT1_2, -Math.SQRT1_2],
    [Math.SQRT1_2, Math.SQRT1_2],
  ];
  for (const result of [
    aberth(rounded),
    durandKerner(rounded),
    companionMatrixRoots(rounded),
    bairstow(rounded),
    polynomialRoots(rounded),
  ]) {
    assert.equal(result.status, "converged");
    compareRootSets(result, expectedQuartic, 1e-6);
    assert.ok(result.every((root) => root.residual < 1e-8));
  }
  assert.equal(aberth(rounded, { seed: 123 }).length, 4);
  const deterministicA = aberth(rounded, { seed: 123 });
  const deterministicB = aberth(rounded, { seed: 123 });
  for (let index = 0; index < deterministicA.length; index++) {
    assert.equal(deterministicA[index]?.value.real, deterministicB[index]?.value.real);
  }

  const repeated = Polynomial.fromRoots([1, 1, 1, 2, 2, -1]).multiply(
    new Polynomial([1, 0, 1]),
  );
  const distinct = polynomialRoots(repeated);
  assert.equal(distinct.length, 5);
  assert.deepEqual(
    [...distinct].map((root) => root.multiplicity),
    [1, 1, 1, 3, 2],
  );
  const complexRepeated = new Polynomial([1, 0, 1]).power(3);
  const complexRoots = polynomialRoots(complexRepeated);
  compareRootSets(complexRoots, [[0, -1], [0, 1]], 1e-6);
  assert.deepEqual(
    [...complexRoots].map((root) => root.multiplicity),
    [3, 3],
  );
  const allEntries = polynomialRoots(repeated, { distinct: false });
  assert.equal(allEntries.length, repeated.degree);
  compareRootSets(
    distinct,
    [[-1, 0], [0, -1], [0, 1], [1, 0], [2, 0]],
    1e-5,
  );

  const cubic = new Polynomial([-6, 11, -6, 1]);
  const sturmCubic = polynomialRoots(cubic, { method: "sturm" });
  assert.equal(sturmCubic.length, 3);
  for (let index = 0; index < 3; index++) {
    assertClose(
      sturmCubic[index]?.value.real as number,
      index + 1,
      1e-8,
    );
  }
  assert.equal(polynomialRoots(new Polynomial([1, 0, 1])).length, 2);
  assert.equal(polynomialRoots(new Polynomial([5])).length, 0);
  assert.throws(() => polynomialRoots(Polynomial.zero()), RangeError);
  assert.throws(
    () => polynomialRoots(cubic, { method: "closed-form" }),
    RangeError,
  );
  assert.throws(
    () => polynomialRoots(cubic, { method: "bogus" as never }),
    TypeError,
  );
});

test("Scalar root finders: bisection, Brent, Ridders, secant, Newton, Halley", () => {
  const f = (x: number): number => x * x - 2;
  const df = (x: number): number => 2 * x;
  const d2f = (): number => 2;
  const root = Math.SQRT2;

  for (const result of [
    bisection(f, 0, 2),
    brent(f, 0, 2),
    ridders(f, 0, 2),
    secant(f, 1, 2),
    newton(f, df, 1),
    newton(f, 1, df),
    newton(f, 1, { derivative: df }),
    halley(f, 1, df, d2f),
    halley(f, df, d2f, 1),
    halley(f, 1, { derivative: df, secondDerivative: d2f }),
  ]) {
    assert.equal(result.status, "converged");
    assert.equal(result.converged, true);
    assertClose(result.value, root, 1e-9);
    assert.equal(result.root, result.value);
    assert.ok(result.residual < 1e-9);
    assert.ok(result.iterations >= 0);
  }

  const exact = bisection((x) => x - 1, 0, 1);
  assert.equal(exact.value, 1);
  assert.equal(exact.status, "converged");
  assert.equal(exact.iterations, 0);
  const brentResult = brent(f, 0, 2);
  assert.ok(brentResult.bracket !== undefined);
  assert.ok((brentResult.bracket?.low as number) <= root);
  assert.ok((brentResult.bracket?.high as number) >= root);

  const capped = brent(f, 0, 2, { maxIterations: 2, tolerance: 1e-15 });
  assert.equal(capped.status, "maxIterations");
  assert.equal(capped.converged, false);
  assert.equal(capped.iterations, 2);

  assert.throws(() => bisection(f, 1.6, 2), RangeError);
  assert.throws(() => brent(f, 1.6, 2), RangeError);
  assert.throws(() => ridders(f, 1.6, 2), RangeError);
  assert.throws(() => bisection(f, 2, 1), RangeError);
  assert.throws(() => brent(() => Number.NaN, 0, 1), TypeError);
  assert.throws(() => bisection(null as never, 0, 1), TypeError);

  const divergence = newton((x) => x * x + 1, df, 0);
  assert.equal(divergence.status, "breakdown");
  assert.equal(divergence.converged, false);

  const finiteDifference = newton(f, 1, { tolerance: 1e-8 });
  assert.equal(finiteDifference.status, "converged");
  assertClose(finiteDifference.value, root, 1e-7);
});
