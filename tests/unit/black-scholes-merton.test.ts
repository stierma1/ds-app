import test from "node:test";
import assert from "node:assert/strict";
import { ConcurrentModificationError } from "../../src/core/index.ts";
import {
  BlackScholesMertonSolver,
  blackScholesMerton,
  blackScholesMertonGreeks,
  blackScholesMertonPrice,
  impliedVolatility,
  normalizeBlackScholesInput,
  putCallParity,
  standardNormalCdf,
  standardNormalPdf,
} from "../../src/applications/black-scholes-merton/index.ts";
import type {
  BlackScholesInput,
  OptionGreeks,
} from "../../src/applications/black-scholes-merton/index.ts";

function assertClose(
  actual: number,
  expected: number,
  tolerance = 1e-10,
  label = "value",
): void {
  assert.ok(
    Math.abs(actual - expected) <= tolerance * Math.max(1, Math.abs(expected)),
    `${label}: expected ${expected}, got ${actual}`,
  );
}

function closedForm(input: BlackScholesInput): OptionGreeks {
  const p = normalizeBlackScholesInput(input);
  const { spot: s, strike: k, rate: r, time: t, dividendYield: q } = p;
  const sigma = p.volatility;
  const sqrtT = Math.sqrt(t);
  const discQ = Math.exp(-q * t);
  const discR = Math.exp(-r * t);
  const d1 =
    (Math.log(s / k) + (r - q + 0.5 * sigma * sigma) * t) /
    (sigma * sqrtT);
  const d2 = d1 - sigma * sqrtT;
  const pdf1 = standardNormalPdf(d1);
  const cdf1 = standardNormalCdf(d1);
  const cdf2 = standardNormalCdf(d2);
  const call = p.type === "call";
  const price = call
    ? s * discQ * cdf1 - k * discR * cdf2
    : k * discR * standardNormalCdf(-d2) - s * discQ * standardNormalCdf(-d1);
  const delta = call
    ? discQ * cdf1
    : discQ * (cdf1 - 1);
  const gamma = discQ * pdf1 / (s * sigma * sqrtT);
  const theta = call
    ? -(s * discQ * pdf1 * sigma) / (2 * sqrtT) -
      r * k * discR * cdf2 +
      q * s * discQ * cdf1
    : -(s * discQ * pdf1 * sigma) / (2 * sqrtT) +
      r * k * discR * standardNormalCdf(-d2) -
      q * s * discQ * standardNormalCdf(-d1);
  const vega = s * discQ * pdf1 * sqrtT;
  const rho = call
    ? k * t * discR * cdf2
    : -k * t * discR * standardNormalCdf(-d2);
  const vanna = -discQ * pdf1 * d2 / sigma;
  const volga = s * discQ * pdf1 * sqrtT * d1 * d2 / sigma;
  return {
    price,
    delta,
    gamma,
    theta,
    vega,
    rho,
    vanna,
    volga,
    d1,
    d2,
    intrinsic: call
      ? Math.max(s - k, 0)
      : Math.max(k - s, 0),
    timeValue: 0,
    forward: s * discQ,
    discountFactor: discR,
    dividendDiscount: discQ,
  };
}

test("BSM matches the textbook call and put values with Greeks", () => {
  const input: BlackScholesInput = {
    spot: 100,
    strike: 100,
    rate: 0.05,
    volatility: 0.2,
    time: 1,
    type: "call",
  };
  const call = blackScholesMerton(input);
  assertClose(call.price, 10.450583572185565, 1e-11, "call price");
  assertClose(call.delta, 0.6368306511756133, 1e-11, "call delta");
  assertClose(call.gamma, 0.01876201734584689, 1e-10, "call gamma");
  assertClose(call.theta, -6.414027546438196, 1e-10, "call theta");
  assertClose(call.vega, 37.52403469169381, 1e-10, "call vega");
  assertClose(call.rho, 53.23248154537455, 1e-10, "call rho");
  assertClose(call.vanna, -0.28143026018770345, 1e-9, "call vanna");
  assertClose(call.volga, 9.850059106569631, 1e-9, "call volga");
  assertClose(call.d1, 0.35, 1e-13, "d1");
  assertClose(call.d2, 0.15, 1e-13, "d2");

  const put = blackScholesMerton({ ...input, type: "put" });
  assertClose(put.price, 5.573526022258161, 1e-11, "put price");
  assertClose(put.delta, -0.3631693488243867, 1e-11, "put delta");
  assertClose(put.gamma, call.gamma, 1e-12, "put gamma");
  assertClose(put.theta, -1.6578804239345722, 1e-10, "put theta");
  assertClose(put.vega, call.vega, 1e-12, "put vega");
  assertClose(put.rho, -41.890460904696895, 1e-10, "put rho");
});

test("regular Greeks agree with independent closed-form formulas on a grid", () => {
  const cases: BlackScholesInput[] = [];
  for (const type of ["call", "put"] as const) {
    for (const spot of [70, 100, 130]) {
      for (const volatility of [0.1, 0.25, 0.6]) {
        for (const time of [0.1, 0.75, 2]) {
          cases.push({
            spot,
            strike: 100,
            rate: 0.03,
            volatility,
            time,
            dividendYield: spot === 70 ? 0.02 : 0,
            type,
          });
        }
      }
    }
  }
  for (const input of cases) {
    const actual = blackScholesMerton(input);
    const expected = closedForm(input);
    for (const field of [
      "price",
      "delta",
      "gamma",
      "theta",
      "vega",
      "rho",
      "vanna",
      "volga",
      "d1",
      "d2",
    ] as const) {
      assertClose(actual[field], expected[field], 1e-9, field);
    }
    assertClose(
      blackScholesMertonPrice(input),
      actual.price,
      1e-9,
      "price alias",
    );
    assert.deepEqual(blackScholesMertonGreeks(input), actual);
  }
});

test("put-call parity holds with dividends and rates", () => {
  for (const spot of [60, 100, 150]) {
    for (const volatility of [0.15, 0.5]) {
      const input: BlackScholesInput = {
        spot,
        strike: 100,
        rate: 0.04,
        volatility,
        time: 1.5,
        dividendYield: 0.02,
      };
      const parity = putCallParity(input);
      assertClose(
        parity.difference,
        parity.expected,
        1e-9,
        `parity at spot=${spot} vol=${volatility}`,
      );
      assertClose(
        parity.callPrice - parity.putPrice,
        parity.expected,
        1e-9,
        "parity difference",
      );
    }
  }
});

test("normal CDF/PDF use the Chebyshev series and stay accurate", () => {
  const references: Array<[number, number]> = [
    [-6, 9.865876450376946e-10],
    [-3, 0.0013498980316300933],
    [-1.96, 0.024997895148220435],
    [-1, 0.15865525393145707],
    [0, 0.5],
    [1, 0.8413447460685429],
    [1.96, 0.9750021048517795],
    [3, 0.9986501019683699],
    [6, 0.9999999990134123],
  ];
  for (const [x, expected] of references) {
    assertClose(standardNormalCdf(x), expected, 1e-12, `cdf(${x})`);
  }
  assertClose(standardNormalCdf(-100), 0, 0, "left tail");
  assertClose(standardNormalCdf(100), 1, 0, "right tail");
  assertClose(standardNormalPdf(0), 1 / Math.sqrt(2 * Math.PI), 1e-15, "pdf");
  assertClose(
    standardNormalPdf(1),
    0.24197072451914337,
    1e-14,
    "pdf(1)",
  );
  for (let x = -7; x <= 7; x += 0.25) {
    const eps = 1e-6;
    const derivative =
      (standardNormalCdf(x + eps) - standardNormalCdf(x - eps)) / (2 * eps);
    assertClose(derivative, standardNormalPdf(x), 1e-7, `dCDF(${x})`);
  }
});

test("shorthand aliases and default type resolve", () => {
  const descriptive = blackScholesMerton({
    spot: 100,
    strike: 110,
    rate: 0.02,
    volatility: 0.3,
    time: 0.5,
    dividendYield: 0.01,
    type: "call",
  });
  const compact = blackScholesMerton({
    S: 100,
    K: 110,
    r: 0.02,
    sigma: 0.3,
    T: 0.5,
    q: 0.01,
  });
  assert.deepEqual(compact, descriptive);
  const normalized = normalizeBlackScholesInput({
    underlying: 100,
    K: 110,
    r: 0.02,
    sigma: 0.3,
    T: 0.5,
    kind: "call",
  });
  assert.equal(normalized.dividendYield, 0);
  assert.equal(normalized.type, "call");
});

test("expiry and zero-volatility degenerate cases stay finite", () => {
  const expiredCall = blackScholesMerton({
    spot: 120,
    strike: 100,
    rate: 0.05,
    volatility: 0.2,
    time: 0,
    type: "call",
  });
  assert.equal(expiredCall.price, 20);
  assert.equal(expiredCall.delta, 1);
  assert.equal(expiredCall.gamma, 0);
  assert.equal(expiredCall.theta, 0);
  assert.equal(expiredCall.vega, 0);
  assert.equal(expiredCall.rho, 0);
  assert.equal(expiredCall.d1, Number.POSITIVE_INFINITY);

  const expiredAtmPut = blackScholesMerton({
    spot: 100,
    strike: 100,
    rate: 0.05,
    volatility: 0.2,
    time: 0,
    type: "put",
  });
  assert.equal(expiredAtmPut.price, 0);
  assert.equal(expiredAtmPut.delta, -0.5);
  assert.equal(expiredAtmPut.d1, 0);

  const deterministic = blackScholesMerton({
    spot: 110,
    strike: 100,
    rate: 0.05,
    volatility: 0,
    time: 1,
    dividendYield: 0.02,
    type: "call",
  });
  const forwardLeg = 110 * Math.exp(-0.02);
  const strikeLeg = 100 * Math.exp(-0.05);
  assertClose(deterministic.price, Math.max(forwardLeg - strikeLeg, 0), 1e-14);
  assertClose(deterministic.delta, Math.exp(-0.02), 1e-14);
  assert.equal(deterministic.gamma, 0);
  assert.equal(deterministic.vega, 0);
  assert.equal(deterministic.volga, 0);
  assert.equal(deterministic.d1, Number.POSITIVE_INFINITY);
});

test("implied volatility round-trips calls and puts across moneyness", () => {
  const cases: BlackScholesInput[] = [
    {
      spot: 100,
      strike: 100,
      rate: 0.05,
      volatility: 0.2,
      time: 1,
      type: "call",
    },
    {
      spot: 90,
      strike: 100,
      rate: 0.01,
      volatility: 0.45,
      time: 0.5,
      dividendYield: 0.02,
      type: "call",
    },
    {
      spot: 120,
      strike: 100,
      rate: 0.03,
      volatility: 0.15,
      time: 2,
      type: "put",
    },
  ];
  for (const input of cases) {
    const price = blackScholesMertonPrice(input);
    const result = impliedVolatility({ ...input, price });
    assert.equal(result.converged, true);
    assertClose(result.volatility, input.volatility as number, 1e-9, "iv");
    assertClose(result.price, price, 1e-9, "repriced");
    assertClose(result.residual, 0, 1e-8, "residual");

    const positional = impliedVolatility(price, input);
    assertClose(
      positional.volatility,
      input.volatility as number,
      1e-9,
      "positional iv",
    );
  }
  assert.throws(
    () =>
      impliedVolatility({
        spot: 100,
        strike: 100,
        rate: 0.05,
        time: 1,
        price: 0.0001,
      }),
    RangeError,
  );
  assert.throws(
    () =>
      impliedVolatility({
        spot: 100,
        strike: 100,
        rate: 0.05,
        time: 0,
        price: 5,
      }),
    RangeError,
  );
  assert.throws(
    () =>
      impliedVolatility({
        spot: 100,
        strike: 100,
        rate: 0.05,
        time: 1,
      }),
    TypeError,
  );
});

test("solver stores positions, aggregates Greeks, validates, and serializes", () => {
  const solver = new BlackScholesMertonSolver({ capacity: 8 });
  const call: BlackScholesInput = {
    spot: 100,
    strike: 100,
    rate: 0.05,
    volatility: 0.2,
    time: 1,
    type: "call",
  };
  const put: BlackScholesInput = {
    spot: 100,
    strike: 90,
    rate: 0.05,
    volatility: 0.25,
    time: 0.75,
    type: "put",
  };
  solver.addPosition("long-call", call, 2);
  solver.add('short-put', put, -1);
  assert.equal(solver.size, 2);
  assert.equal(solver.validate(), true);
  assert.equal(solver.hasPosition("long-call"), true);
  assert.equal(solver.has("missing"), false);
  assertClose(
    solver.greeks("long-call").price,
    blackScholesMerton(call).price,
    0,
    "position Greek",
  );
  const entries = solver.toArray();
  assert.deepEqual(entries.map((entry) => entry.id), [
    "long-call",
    "short-put",
  ]);
  assert.equal(solver.position("short-put")?.quantity, -1);
  assert.equal(solver.input("long-call")?.type, "call");
  assert.equal(solver.quantity("long-call"), 2);

  const expected = blackScholesMerton(call);
  const putGreeks = blackScholesMerton(put);
  const book = solver.portfolioGreeks();
  assert.equal(book.positions, 2);
  assertClose(book.price, 2 * expected.price - putGreeks.price, 1e-12);
  assertClose(book.delta, 2 * expected.delta - putGreeks.delta, 1e-12);
  assertClose(book.gamma, 2 * expected.gamma - putGreeks.gamma, 1e-12);
  assertClose(book.theta, 2 * expected.theta - putGreeks.theta, 1e-12);
  assertClose(book.vega, 2 * expected.vega - putGreeks.vega, 1e-12);
  assertClose(book.rho, 2 * expected.rho - putGreeks.rho, 1e-12);

  const serialized = solver.serialize();
  const restored = BlackScholesMertonSolver.deserialize(serialized);
  assert.equal(restored.validate(), true);
  assert.deepEqual(restored.toArray(), entries);
  assert.equal(restored.serialize(), serialized);

  const iv = solver.impliedVolatility("long-call", expected.price);
  assertClose(iv.volatility, 0.2, 1e-9, "solver implied vol");

  assert.equal(solver.removePosition("short-put"), true);
  assert.equal(solver.size, 1);
  assert.equal(solver.setPosition("long-call", put, 1).quantity("long-call"), 1);

  const iterator = solver[Symbol.iterator]();
  solver.clear();
  assert.equal(solver.isEmpty(), true);
  assert.throws(() => iterator.next(), ConcurrentModificationError);
  assert.throws(() => solver.greeks("nope"), RangeError);
});

test("invalid inputs fail loudly", () => {
  assert.throws(() => normalizeBlackScholesInput({}), TypeError);
  assert.throws(
    () =>
      blackScholesMerton({
        spot: 0,
        strike: 100,
        rate: 0.05,
        volatility: 0.2,
        time: 1,
      }),
    RangeError,
  );
  assert.throws(
    () =>
      blackScholesMerton({
        spot: 100,
        strike: 100,
        rate: 0.05,
        volatility: -0.2,
        time: 1,
      }),
    RangeError,
  );
  assert.throws(
    () =>
      blackScholesMerton({
        spot: 100,
        strike: 100,
        rate: 0.05,
        volatility: 0.2,
        time: -1,
      }),
    RangeError,
  );
  assert.throws(
    () =>
      blackScholesMerton({
        spot: 100,
        strike: 100,
        rate: 0.05,
        volatility: 0.2,
        time: 1,
        type: "straddle",
      }),
    RangeError,
  );
  assert.throws(() => standardNormalCdf(Number.NaN), TypeError);
  const solver = new BlackScholesMertonSolver();
  const input: BlackScholesInput = {
    spot: 100,
    strike: 100,
    rate: 0.05,
    volatility: 0.2,
    time: 1,
  };
  solver.addPosition("a", input);
  assert.throws(() => solver.addPosition("a", input), RangeError);
  assert.throws(() => solver.addPosition("", input), TypeError);
  assert.throws(() => solver.addPosition("b", input, Number.NaN), TypeError);
  assert.throws(
    () => BlackScholesMertonSolver.deserialize("not json"),
    TypeError,
  );
});
