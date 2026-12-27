import { ChebyshevSeries, brent } from "../../numeric/index.ts";
import { Dual, TaylorSeries } from "../../calculus/index.ts";
import type {
  BlackScholesInput,
  ImpliedVolatilityInput,
  ImpliedVolatilityOptions,
  ImpliedVolatilityResult,
  NormalizedBlackScholesInput,
  OptionGreeks,
  OptionType,
} from "./types.ts";

const SQRT_2PI = Math.sqrt(2 * Math.PI);
const CDF_DOMAIN = 8;

/**
 * Chebyshev coefficients of the standard normal CDF on `[-8, 8]`, scaled so
 * the series is evaluated at `x / 8`. Generated at Chebyshev-Gauss nodes from
 * `Φ(x) = (1 + erf(x / √2)) / 2`; odd symmetry keeps the even terms at zero.
 * The Part 39 `ChebyshevSeries` evaluates the Clenshaw recurrence in O(64).
 */
const NORMAL_CDF_COEFFICIENTS: readonly number[] = [
  0.5,
  0.63158544606093037,
  0,
  -0.19758285625126132,
  0,
  0.10444703623592608,
  0,
  -0.061738152799785652,
  0,
  0.037352705582306439,
  0,
  -0.022368752776132657,
  0,
  0.01305044259833254,
  0,
  -0.0073560611405302165,
  0,
  0.0039875520450671003,
  0,
  -0.0020735816204616089,
  0,
  0.0010331096587242691,
  0,
  -0.00049292539950697521,
  0,
  0.00022524058435288103,
  0,
  -9.8607700530208264e-05,
  0,
  4.1384659306784747e-05,
  0,
  -1.6663344925436635e-05,
  0,
  6.4424392822974817e-06,
  0,
  -2.3938667941129185e-06,
  0,
  8.5569860882658488e-07,
  0,
  -2.9452891033421818e-07,
  0,
  9.7709290459679868e-08,
  0,
  -3.127191769233496e-08,
  0,
  9.664652160801652e-09,
  0,
  -2.8868471441582488e-09,
  0,
  8.3415941348206446e-10,
  0,
  -2.3336324521486289e-10,
  0,
  6.3259880010246924e-11,
  0,
  -1.6629922333610489e-11,
  0,
  4.2426512701796109e-12,
  0,
  -1.0518744942176634e-12,
  0,
  2.5319277346898546e-13,
  0,
  -5.6360770102259975e-14,
  0,
];

const normalCdfSeries = new ChebyshevSeries(NORMAL_CDF_COEFFICIENTS);

function readFinite(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return value;
}

function readPositive(value: unknown, name: string): number {
  const number = readFinite(value, name);
  if (number <= 0) {
    throw new RangeError(`${name} must be positive`);
  }
  return number;
}

function readNonNegative(value: unknown, name: string): number {
  const number = readFinite(value, name);
  if (number < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return number;
}

function readOptionType(value: unknown): OptionType {
  if (value === undefined) {
    return "call";
  }
  if (typeof value !== "string") {
    throw new TypeError("type must be 'call' or 'put'");
  }
  const normalized = value.trim().toLowerCase();
  if (normalized === "call" || normalized === "c") {
    return "call";
  }
  if (normalized === "put" || normalized === "p") {
    return "put";
  }
  throw new RangeError("type must be 'call' or 'put'");
}

function pickNumber(
  record: BlackScholesInput,
  names: readonly (keyof BlackScholesInput)[],
  label: string,
): number {
  for (const name of names) {
    const value = record[name];
    if (value !== undefined) {
      return readFinite(value, label);
    }
  }
  throw new TypeError(`${label} is required`);
}

/**
 * Resolves descriptive and shorthand aliases, checks numeric domains, and
 * returns the canonical BSM parameter record.
 */
export function normalizeBlackScholesInput(
  input: BlackScholesInput,
): NormalizedBlackScholesInput {
  if (input === null || typeof input !== "object" || Array.isArray(input)) {
    throw new TypeError("input must be an object");
  }
  const spot = readPositive(
    pickNumber(input, ["spot", "S", "underlying"], "spot"),
    "spot",
  );
  const strike = readPositive(
    pickNumber(input, ["strike", "K"], "strike"),
    "strike",
  );
  const rate = pickNumber(input, ["rate", "r"], "rate");
  const volatility = readNonNegative(
    pickNumber(input, ["volatility", "sigma"], "volatility"),
    "volatility",
  );
  const time = readNonNegative(
    pickNumber(input, ["time", "T"], "time"),
    "time",
  );
  const dividendYield =
    input.dividendYield ?? input.q ?? 0;
  const checkedDividendYield = readFinite(dividendYield, "dividendYield");
  const rawType = input.type ?? input.optionType ?? input.kind ?? input.right;
  const type = readOptionType(rawType);
  return {
    spot,
    strike,
    rate,
    volatility,
    time,
    dividendYield: checkedDividendYield,
    type,
  };
}

/** Standard normal probability density `φ(x)`. */
export function standardNormalPdf(x: number): number {
  const checked = readFinite(x, "x");
  return Math.exp(-0.5 * checked * checked) / SQRT_2PI;
}

/**
 * Standard normal cumulative distribution `Φ(x)`, evaluated with a cached
 * Part 39 `ChebyshevSeries` on `[-8, 8]` and exact saturation outside it.
 */
export function standardNormalCdf(x: number): number {
  if (typeof x !== "number" || Number.isNaN(x)) {
    throw new TypeError("x must be a number");
  }
  if (x === Number.POSITIVE_INFINITY) {
    return 1;
  }
  if (x === Number.NEGATIVE_INFINITY) {
    return 0;
  }
  if (!Number.isFinite(x)) {
    throw new TypeError("x must be a finite number");
  }
  if (x <= -CDF_DOMAIN) {
    return 0;
  }
  if (x >= CDF_DOMAIN) {
    return 1;
  }
  const value = normalCdfSeries.evaluate(x / CDF_DOMAIN);
  if (value <= 0) {
    return 0;
  }
  if (value >= 1) {
    return 1;
  }
  return value;
}

/**
 * Taylor jet of `Φ(x)` around `x.value`, obtained by composing the local
 * derivatives of `Φ` (Hermite-polynomial recurrence) with the argument jet.
 */
function constantJet(value: number, order: number, center: number): TaylorSeries {
  if (order === 0) {
    return new TaylorSeries([value], center);
  }
  const coefficients = new Float64Array(order + 1);
  coefficients[0] = value;
  return new TaylorSeries(coefficients, center);
}

function normalCdfJet(x: TaylorSeries): TaylorSeries {
  const order = Math.max(x.degree, 0);
  if (order === 0) {
    return constantJet(standardNormalCdf(x.value), 0, x.center);
  }
  if (x.value >= CDF_DOMAIN) {
    return constantJet(1, order, x.center);
  }
  if (x.value <= -CDF_DOMAIN) {
    return constantJet(0, order, x.center);
  }
  const pdf = standardNormalPdf(x.value);
  const derivatives = new Array<number>(order + 1);
  derivatives[0] = standardNormalCdf(x.value);
  for (let n = 1; n <= order; n++) {
    // f^(n)(x) = (-1)^(n-1) He_{n-1}(x) φ(x), probabilists' Hermite polynomial.
    const k = n - 1;
    let hermite = 1;
    if (k === 1) {
      hermite = x.value;
    } else if (k > 1) {
      let before = 1;
      let after = x.value;
      for (let index = 1; index < k; index++) {
        const next = x.value * after - index * before;
        before = after;
        after = next;
      }
      hermite = after;
    }
    const sign = n % 2 === 1 ? 1 : -1;
    derivatives[n] = sign * hermite * pdf;
  }
  const local = TaylorSeries.fromDerivatives(derivatives, x.value);
  return local.compose(x);
}

/** Dual jet of `Φ(x)`: `d/dx Φ(x) = φ(x)`. */
function normalCdfDual(x: Dual): Dual {
  return new Dual(
    standardNormalCdf(x.value),
    standardNormalPdf(x.value) * x.derivative,
  );
}

function zeroVolGreeks(
  input: NormalizedBlackScholesInput,
): OptionGreeks {
  const { spot, strike, rate, time, dividendYield, type } = input;
  const discountFactor = Math.exp(-rate * time);
  const dividendDiscount = Math.exp(-dividendYield * time);
  const forward = spot * dividendDiscount;
  const discountedStrike = strike * discountFactor;
  const intrinsic =
    type === "call"
      ? Math.max(spot - strike, 0)
      : Math.max(strike - spot, 0);
  const moneyness = forward - discountedStrike;
  const exercised =
    type === "call" ? moneyness > 0 : moneyness < 0;
  const atTheMoney = moneyness === 0;
  const price = type === "call"
    ? Math.max(moneyness, 0)
    : Math.max(-moneyness, 0);
  const deltaScale = exercised ? 1 : atTheMoney ? 0.5 : 0;
  const delta = type === "call"
    ? dividendDiscount * deltaScale
    : -dividendDiscount * deltaScale;
  const theta = exercised
    ? type === "call"
      ? dividendYield * spot * dividendDiscount -
        rate * strike * discountFactor
      : rate * strike * discountFactor -
        dividendYield * spot * dividendDiscount
    : 0;
  const rho = exercised
    ? type === "call"
      ? strike * time * discountFactor
      : -strike * time * discountFactor
    : 0;
  const d1 = moneyness > 0 ? Number.POSITIVE_INFINITY : moneyness < 0
    ? Number.NEGATIVE_INFINITY
    : 0;
  return {
    price,
    delta,
    gamma: 0,
    theta,
    vega: 0,
    rho,
    vanna: 0,
    volga: 0,
    d1,
    d2: d1,
    intrinsic,
    timeValue: price - intrinsic,
    forward,
    discountFactor,
    dividendDiscount,
  };
}

function expiryGreeks(
  input: NormalizedBlackScholesInput,
): OptionGreeks {
  const { spot, strike, time, rate, dividendYield, type } = input;
  const discountFactor = Math.exp(-rate * time);
  const dividendDiscount = Math.exp(-dividendYield * time);
  const forward = spot * dividendDiscount;
  const intrinsic =
    type === "call"
      ? Math.max(spot - strike, 0)
      : Math.max(strike - spot, 0);
  const moneyness = spot - strike;
  const delta = type === "call"
    ? moneyness > 0
      ? 1
      : moneyness < 0
        ? 0
        : 0.5
    : moneyness < 0
      ? -1
      : moneyness > 0
        ? 0
        : -0.5;
  const d1 = moneyness > 0
    ? Number.POSITIVE_INFINITY
    : moneyness < 0
      ? Number.NEGATIVE_INFINITY
      : 0;
  return {
    price: intrinsic,
    delta,
    gamma: 0,
    theta: 0,
    vega: 0,
    rho: 0,
    vanna: 0,
    volga: 0,
    d1,
    d2: d1,
    intrinsic,
    timeValue: 0,
    forward,
    discountFactor,
    dividendDiscount,
  };
}

function d1Value(input: NormalizedBlackScholesInput): number {
  const { spot, strike, rate, time, dividendYield, volatility } = input;
  const sqrtT = Math.sqrt(time);
  return (
    Math.log(spot / strike) +
    (rate - dividendYield + 0.5 * volatility * volatility) * time
  ) / (volatility * sqrtT);
}

interface DualParameters {
  readonly spot: Dual;
  readonly strike: Dual;
  readonly rate: Dual;
  readonly volatility: Dual;
  readonly time: Dual;
  readonly dividendYield: Dual;
  readonly type: OptionType;
}

function evaluateDualParameters(parameters: DualParameters): Dual {
  const {
    spot,
    strike,
    rate,
    volatility,
    time,
    dividendYield,
    type,
  } = parameters;
  const sqrtT = time.sqrt();
  const volSqrtT = volatility.mul(sqrtT);
  const varianceHalf = volatility.mul(volatility).scale(0.5);
  const d1 = spot
    .div(strike)
    .log()
    .add(rate.sub(dividendYield).add(varianceHalf).mul(time))
    .div(volSqrtT);
  const d2 = d1.sub(volSqrtT);
  const riskDiscount = rate.neg().mul(time).exp();
  const dividendDiscount = dividendYield.neg().mul(time).exp();
  if (type === "call") {
    return spot
      .mul(dividendDiscount)
      .mul(normalCdfDual(d1))
      .sub(strike.mul(riskDiscount).mul(normalCdfDual(d2)));
  }
  return strike
    .mul(riskDiscount)
    .mul(normalCdfDual(d2.neg()))
    .sub(spot.mul(dividendDiscount).mul(normalCdfDual(d1.neg())));
}

type DualVariable =
  | "spot"
  | "rate"
  | "volatility"
  | "time"
  | "dividendYield";

function evaluateDualWithVariable(
  input: NormalizedBlackScholesInput,
  variable: DualVariable,
): Dual {
  const make = (value: number, name: DualVariable): Dual =>
    variable === name ? Dual.variable(value, 1) : Dual.constant(value);
  return evaluateDualParameters({
    spot: make(input.spot, "spot"),
    strike: Dual.constant(input.strike),
    rate: make(input.rate, "rate"),
    volatility: make(input.volatility, "volatility"),
    time: make(input.time, "time"),
    dividendYield: make(input.dividendYield, "dividendYield"),
    type: input.type,
  });
}

function spotJet(input: NormalizedBlackScholesInput): TaylorSeries {
  const { spot, strike, rate, time, dividendYield, volatility, type } = input;
  const sqrtT = Math.sqrt(time);
  const volSqrtT = volatility * sqrtT;
  const spotSeries = TaylorSeries.variable(spot, 2);
  const drift =
    (rate - dividendYield + 0.5 * volatility * volatility) * time;
  const d1 = spotSeries
    .div(strike)
    .log()
    .add(drift)
    .div(volSqrtT);
  const d2 = d1.sub(volSqrtT);
  const riskDiscount = Math.exp(-rate * time);
  const dividendDiscount = Math.exp(-dividendYield * time);
  if (type === "call") {
    return spotSeries
      .mul(dividendDiscount)
      .mul(normalCdfJet(d1))
      .sub(normalCdfJet(d2).scale(strike * riskDiscount));
  }
  return normalCdfJet(d2.neg())
    .scale(strike * riskDiscount)
    .sub(spotSeries.mul(dividendDiscount).mul(normalCdfJet(d1.neg())));
}

function volatilityJet(input: NormalizedBlackScholesInput): TaylorSeries {
  const { spot, strike, rate, time, dividendYield, type } = input;
  const sqrtT = Math.sqrt(time);
  const volatilitySeries = TaylorSeries.variable(input.volatility, 2);
  const volSqrtT = volatilitySeries.scale(sqrtT);
  const drift =
    Math.log(spot / strike) + (rate - dividendYield) * time;
  const numerator = new TaylorSeries([drift], volatilitySeries.center);
  const d1 = numerator.div(volSqrtT).add(volSqrtT.scale(0.5));
  const d2 = d1.sub(volSqrtT);
  const riskDiscount = Math.exp(-rate * time);
  const dividendDiscount = Math.exp(-dividendYield * time);
  if (type === "call") {
    return normalCdfJet(d1)
      .scale(spot * dividendDiscount)
      .sub(normalCdfJet(d2).scale(strike * riskDiscount));
  }
  return normalCdfJet(d2.neg())
    .scale(strike * riskDiscount)
    .sub(normalCdfJet(d1.neg()).scale(spot * dividendDiscount));
}

function resolvePublicInput(
  inputOrSpot: BlackScholesInput | number,
  strike: number | undefined,
  rate: number | undefined,
  volatility: number | undefined,
  time: number | undefined,
  options: Partial<BlackScholesInput> | undefined,
): NormalizedBlackScholesInput {
  if (typeof inputOrSpot === "number") {
    return normalizeBlackScholesInput({
      spot: inputOrSpot,
      strike,
      rate,
      volatility,
      time,
      ...(options ?? {}),
    });
  }
  return normalizeBlackScholesInput(inputOrSpot);
}

/**
 * Black-Scholes-Merton price and Greeks for a European call or put with a
 * continuous dividend yield. Delta and gamma come from a second-order
 * `TaylorSeries` jet in `S`; theta, rho, and vega come from `Dual` passes in
 * `T`, `r`, and `σ`; vanna and volga are assembled from the closed-form
 * derivatives (with volga verified by the second-order volatility jet).
 */
export function blackScholesMerton(input: BlackScholesInput): OptionGreeks;
export function blackScholesMerton(
  spot: number,
  strike: number,
  rate: number,
  volatility: number,
  time: number,
  options?: Partial<BlackScholesInput>,
): OptionGreeks;
export function blackScholesMerton(
  inputOrSpot: BlackScholesInput | number,
  argStrike?: number,
  argRate?: number,
  argVolatility?: number,
  argTime?: number,
  options: Partial<BlackScholesInput> = {},
): OptionGreeks {
  const resolved = resolvePublicInput(
    inputOrSpot,
    argStrike,
    argRate,
    argVolatility,
    argTime,
    options,
  );
  const {
    spot,
    strike,
    rate,
    time,
    dividendYield,
    volatility,
    type,
  } = resolved;

  if (time === 0) {
    return expiryGreeks(resolved);
  }
  if (volatility === 0) {
    return zeroVolGreeks(resolved);
  }

  const priceJet = spotJet(resolved);
  const jetValues = priceJet.derivativeValues();
  const price = jetValues[0] as number;
  const delta = jetValues[1] as number;
  const gamma = jetValues[2] as number;

  const volatilityJetValues = volatilityJet(resolved).derivativeValues();
  const vega = volatilityJetValues[1] as number;
  const volga = volatilityJetValues[2] as number;

  const timeDual = evaluateDualWithVariable(resolved, "time");
  const rateDual = evaluateDualWithVariable(resolved, "rate");
  const theta = -timeDual.derivative;
  const rho = rateDual.derivative;

  const sqrtT = Math.sqrt(time);
  const d1 = d1Value(resolved);
  const d2 = d1 - volatility * sqrtT;
  const pdf1 = standardNormalPdf(d1);
  const dividendDiscount = Math.exp(-dividendYield * time);
  const riskDiscount = Math.exp(-rate * time);
  const vanna = -dividendDiscount * pdf1 * d2 / volatility;

  const intrinsic = type === "call"
    ? Math.max(spot - strike, 0)
    : Math.max(strike - spot, 0);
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
    intrinsic,
    timeValue: price - intrinsic,
    forward: spot * dividendDiscount,
    discountFactor: riskDiscount,
    dividendDiscount,
  };
}

/** Price only; computes the same valuation without assembling the full Greek report. */
export function blackScholesMertonPrice(input: BlackScholesInput): number;
export function blackScholesMertonPrice(
  spot: number,
  strike: number,
  rate: number,
  volatility: number,
  time: number,
  options?: Partial<BlackScholesInput>,
): number;
export function blackScholesMertonPrice(
  inputOrSpot: BlackScholesInput | number,
  argStrike?: number,
  argRate?: number,
  argVolatility?: number,
  argTime?: number,
  options: Partial<BlackScholesInput> = {},
): number {
  const resolved = resolvePublicInput(
    inputOrSpot,
    argStrike,
    argRate,
    argVolatility,
    argTime,
    options,
  );
  const { spot, strike, rate, time, dividendYield, volatility, type } =
    resolved;
  if (time === 0) {
    return type === "call"
      ? Math.max(spot - strike, 0)
      : Math.max(strike - spot, 0);
  }
  if (volatility === 0) {
    const dividendDiscount = Math.exp(-dividendYield * time);
    const riskDiscount = Math.exp(-rate * time);
    const moneyness = spot * dividendDiscount - strike * riskDiscount;
    return type === "call"
      ? Math.max(moneyness, 0)
      : Math.max(-moneyness, 0);
  }
  const sqrtT = Math.sqrt(time);
  const d1 = d1Value(resolved);
  const d2 = d1 - volatility * sqrtT;
  const dividendDiscount = Math.exp(-dividendYield * time);
  const riskDiscount = Math.exp(-rate * time);
  if (type === "call") {
    return (
      spot * dividendDiscount * standardNormalCdf(d1) -
      strike * riskDiscount * standardNormalCdf(d2)
    );
  }
  return (
    strike * riskDiscount * standardNormalCdf(-d2) -
    spot * dividendDiscount * standardNormalCdf(-d1)
  );
}

/** Greeks report alias; equivalent to {@link blackScholesMerton}. */
export function blackScholesMertonGreeks(
  input: BlackScholesInput,
): OptionGreeks;
export function blackScholesMertonGreeks(
  spot: number,
  strike: number,
  rate: number,
  volatility: number,
  time: number,
  options?: Partial<BlackScholesInput>,
): OptionGreeks;
export function blackScholesMertonGreeks(
  inputOrSpot: BlackScholesInput | number,
  argStrike?: number,
  argRate?: number,
  argVolatility?: number,
  argTime?: number,
  options: Partial<BlackScholesInput> = {},
): OptionGreeks {
  if (typeof inputOrSpot === "number") {
    return blackScholesMerton(
      inputOrSpot,
      argStrike as number,
      argRate as number,
      argVolatility as number,
      argTime as number,
      options,
    );
  }
  return blackScholesMerton(inputOrSpot);
}

/** Put-call parity check: `C - P = S e^{-qT} - K e^{-rT}`. */
export function putCallParity(input: BlackScholesInput): {
  callPrice: number;
  putPrice: number;
  difference: number;
  expected: number;
};
export function putCallParity(
  spot: number,
  strike: number,
  rate: number,
  volatility: number,
  time: number,
  options?: Partial<BlackScholesInput>,
): {
  callPrice: number;
  putPrice: number;
  difference: number;
  expected: number;
};
export function putCallParity(
  inputOrSpot: BlackScholesInput | number,
  argStrike?: number,
  argRate?: number,
  argVolatility?: number,
  argTime?: number,
  options: Partial<BlackScholesInput> = {},
): { callPrice: number; putPrice: number; difference: number; expected: number } {
  const resolved = resolvePublicInput(
    inputOrSpot,
    argStrike,
    argRate,
    argVolatility,
    argTime,
    options,
  );
  const callPrice = blackScholesMertonPrice(resolved);
  const putPrice = blackScholesMertonPrice({ ...resolved, type: "put" });
  const expected =
    resolved.spot * Math.exp(-resolved.dividendYield * resolved.time) -
    resolved.strike * Math.exp(-resolved.rate * resolved.time);
  return {
    callPrice,
    putPrice,
    difference: callPrice - putPrice,
    expected,
  };
}

function normalizeImpliedInput(
  input: BlackScholesInput,
): NormalizedBlackScholesInput {
  if (input === null || typeof input !== "object" || Array.isArray(input)) {
    throw new TypeError("input must be an object");
  }
  if (input.volatility === undefined && input.sigma === undefined) {
    return normalizeBlackScholesInput({ ...input, volatility: 0 });
  }
  return normalizeBlackScholesInput(input);
}

function readObservedPrice(input: ImpliedVolatilityInput): number {
  const candidate =
    input.price ??
    input.marketPrice ??
    input.targetPrice ??
    input.observedPrice;
  if (candidate === undefined) {
    throw new TypeError("price is required for implied volatility");
  }
  return readNonNegative(candidate, "price");
}

/**
 * Inverts the BSM price for the implied volatility using the Part 39 `brent`
 * root finder over a monotone bracket. Accepts either an input object with a
 * `price`/`marketPrice` field or `(marketPrice, input, options)`.
 */
export function impliedVolatility(
  input: ImpliedVolatilityInput,
  options?: ImpliedVolatilityOptions,
): ImpliedVolatilityResult;
export function impliedVolatility(
  marketPrice: number,
  input: BlackScholesInput,
  options?: ImpliedVolatilityOptions,
): ImpliedVolatilityResult;
export function impliedVolatility(
  first: ImpliedVolatilityInput | number,
  second: BlackScholesInput | ImpliedVolatilityOptions = {},
  third: ImpliedVolatilityOptions = {},
): ImpliedVolatilityResult {
  let resolvedInput: NormalizedBlackScholesInput;
  let targetPrice: number;
  let options: ImpliedVolatilityOptions;
  if (typeof first === "number") {
    targetPrice = readNonNegative(first, "price");
    const rawInput = second as BlackScholesInput;
    if (
      rawInput === null ||
      typeof rawInput !== "object" ||
      Array.isArray(rawInput)
    ) {
      throw new TypeError("input must be an object");
    }
    resolvedInput = normalizeImpliedInput(rawInput);
    options = third ?? {};
  } else {
    if (first === null || typeof first !== "object" || Array.isArray(first)) {
      throw new TypeError("input must be an object");
    }
    targetPrice = readObservedPrice(first);
    resolvedInput = normalizeImpliedInput(first);
    options = (second as ImpliedVolatilityOptions | undefined) ?? {};
  }
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("options must be an object");
  }
  if (resolvedInput.time <= 0) {
    throw new RangeError("implied volatility requires time > 0");
  }
  const lower = options.lower ?? 0;
  const upper = options.upper ?? 5;
  if (typeof lower !== "number" || !Number.isFinite(lower) || lower < 0) {
    throw new RangeError("lower must be a non-negative finite number");
  }
  if (typeof upper !== "number" || !Number.isFinite(upper) || upper <= lower) {
    throw new RangeError("upper must be a finite number greater than lower");
  }
  const tolerance = options.tolerance;
  const maxIterations = options.maxIterations;
  const priceAt = (volatility: number): number =>
    blackScholesMertonPrice({ ...resolvedInput, volatility });
  const lowPrice = priceAt(lower);
  const scale = Math.max(1, Math.abs(targetPrice));
  const priceTolerance = 1e-12 * scale;
  if (targetPrice < lowPrice - priceTolerance) {
    throw new RangeError(
      "price is below the no-arbitrage lower bound for this option",
    );
  }
  if (Math.abs(targetPrice - lowPrice) <= priceTolerance) {
    return {
      volatility: lower,
      price: lowPrice,
      targetPrice,
      residual: Math.abs(lowPrice - targetPrice),
      iterations: 0,
      converged: true,
      status: "converged",
    };
  }
  let high = upper;
  let highPrice = priceAt(high);
  let expansions = 0;
  while (
    highPrice < targetPrice - priceTolerance &&
    options.upper === undefined &&
    expansions < 12
  ) {
    high *= 2;
    highPrice = priceAt(high);
    expansions++;
  }
  if (highPrice < targetPrice - priceTolerance) {
    throw new RangeError(
      "price is above the price reachable inside the volatility bracket",
    );
  }
  const result = brent(
    (volatility) => priceAt(volatility) - targetPrice,
    lower,
    high,
    {
      ...(tolerance === undefined ? {} : { tolerance }),
      ...(maxIterations === undefined ? {} : { maxIterations }),
    },
  );
  return {
    volatility: result.value,
    price: priceAt(result.value),
    targetPrice,
    residual: result.residual,
    iterations: result.iterations,
    converged: result.converged,
    status: result.status,
  };
}

/** Alias for {@link impliedVolatility}. */
export const blackScholesImpliedVolatility = impliedVolatility;
/** Alias for {@link impliedVolatility}. */
export const impliedVolatilityBlackScholes = impliedVolatility;
/** Alias for {@link impliedVolatility}. */
export const impliedVol = impliedVolatility;

/** Alias for {@link blackScholesMerton}. */
export const blackScholes = blackScholesMerton;
/** Alias for {@link blackScholesMerton}. */
export const bsm = blackScholesMerton;
/** Alias for {@link blackScholesMertonPrice}. */
export const bsmPrice = blackScholesMertonPrice;
/** Alias for {@link blackScholesMertonGreeks}. */
export const bsmGreeks = blackScholesMertonGreeks;
