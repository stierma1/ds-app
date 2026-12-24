import type { SolveStatus } from "./krylov.ts";

export type RootStatus = SolveStatus;

export interface ScalarRootOptions {
  /** Step/width tolerance; default 1e-12. */
  tolerance?: number;
  /** Absolute residual threshold; default 0. */
  residualTolerance?: number;
  /** Alias for `residualTolerance`. */
  functionTolerance?: number;
  /** Iteration budget; default 200. */
  maxIterations?: number;
  /** Derivative callback for Newton/Halley. */
  derivative?: (x: number) => number;
  /** Second derivative callback for Halley. */
  secondDerivative?: (x: number) => number;
  /** Step scale for finite-difference derivative fallbacks. */
  derivativeStep?: number;
}

export interface RootBracket {
  readonly low: number;
  readonly high: number;
}

export interface ScalarRootResult {
  readonly value: number;
  readonly root: number;
  readonly status: SolveStatus;
  readonly iterations: number;
  readonly residual: number;
  readonly converged: boolean;
  readonly bracket?: RootBracket;
}

interface ResolvedScalarOptions {
  tolerance: number;
  residualTolerance: number;
  maxIterations: number;
  derivativeStep: number;
}

function resolveNonNegative(
  value: unknown,
  name: string,
  fallback: number,
): number {
  if (value === undefined) {
    return fallback;
  }
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  if (value < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return value;
}

function resolvePositiveInteger(
  value: unknown,
  name: string,
  fallback: number,
): number {
  if (value === undefined) {
    return fallback;
  }
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value <= 0) {
    throw new RangeError(`${name} must be positive`);
  }
  return value;
}

function assertOptionsObject(
  value: unknown,
  name = "options",
): Record<string, unknown> {
  if (value === undefined) {
    return {};
  }
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError(`${name} must be an object`);
  }
  return value as Record<string, unknown>;
}

function evaluateFunction(
  f: (x: number) => number,
  x: number,
  name = "f",
): number {
  const value = f(x);
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name}(${x}) must return a finite number`);
  }
  return value;
}

function scalarResult(
  value: number,
  status: SolveStatus,
  iterations: number,
  residual: number,
  bracket?: RootBracket,
): ScalarRootResult {
  const result: {
    value: number;
    root: number;
    status: SolveStatus;
    iterations: number;
    residual: number;
    converged: boolean;
    bracket?: RootBracket;
  } = {
    value,
    root: value,
    status,
    iterations,
    residual,
    converged: status === "converged",
  };
  if (bracket !== undefined) {
    result.bracket = bracket;
  }
  return result;
}

function safeMidpoint(low: number, high: number): number {
  const direct = low + (high - low) / 2;
  if (Number.isFinite(direct)) {
    return direct;
  }
  return low / 2 + high / 2;
}

function bracketSignChange(a: number, b: number): boolean {
  return (a < 0 && b > 0) || (a > 0 && b < 0);
}

function validateBracket(
  functionName: string,
  f: (x: number) => number,
  low: number,
  high: number,
): { left: number; right: number; fLeft: number; fRight: number } {
  if (typeof f !== "function") {
    throw new TypeError("f must be a function");
  }
  if (typeof low !== "number" || !Number.isFinite(low)) {
    throw new TypeError(`${functionName}: low must be a finite number`);
  }
  if (typeof high !== "number" || !Number.isFinite(high)) {
    throw new TypeError(`${functionName}: high must be a finite number`);
  }
  if (low > high) {
    throw new RangeError(`${functionName}: low must not exceed high`);
  }
  if (low === high) {
    throw new RangeError(`${functionName}: low and high must define a bracket`);
  }
  const fLeft = evaluateFunction(f, low);
  const fRight = evaluateFunction(f, high);
  if (
    fLeft !== 0 &&
    fRight !== 0 &&
    !bracketSignChange(fLeft, fRight)
  ) {
    throw new RangeError(
      `${functionName}: bracket does not contain a sign change`,
    );
  }
  return { left: low, right: high, fLeft, fRight };
}

function resolveScalarOptions(options: ScalarRootOptions): ResolvedScalarOptions {
  const raw = assertOptionsObject(options);
  return {
    tolerance: resolveNonNegative(raw.tolerance, "tolerance", 1e-12),
    residualTolerance: resolveNonNegative(
      raw.residualTolerance ?? raw.functionTolerance,
      "residualTolerance",
      0,
    ),
    maxIterations: resolvePositiveInteger(
      raw.maxIterations,
      "maxIterations",
      200,
    ),
    derivativeStep: resolveNonNegative(
      raw.derivativeStep,
      "derivativeStep",
      Math.sqrt(Number.EPSILON),
    ),
  };
}

/** Bracketed bisection root finder; requires a sign-changing bracket. */
export function bisection(
  f: (x: number) => number,
  low: number,
  high: number,
  options: ScalarRootOptions = {},
): ScalarRootResult {
  const initial = validateBracket("bisection", f, low, high);
  const resolved = resolveScalarOptions(options);
  if (initial.fLeft === 0) {
    return scalarResult(low, "converged", 0, 0, { low, high });
  }
  if (initial.fRight === 0) {
    return scalarResult(high, "converged", 0, 0, { low, high });
  }
  let left = low;
  let right = high;
  let fLeft = initial.fLeft;
  let iterations = 0;
  let status: SolveStatus = "maxIterations";
  let root = safeMidpoint(left, right);
  let residual = 0;
  while (iterations < resolved.maxIterations) {
    const widthTolerance =
      resolved.tolerance * Math.max(1, Math.abs(left), Math.abs(right));
    if (right - left <= widthTolerance) {
      root = safeMidpoint(left, right);
      status = "converged";
      break;
    }
    const middle = safeMidpoint(left, right);
    if (middle <= left || middle >= right) {
      root = middle;
      status = "stagnated";
      break;
    }
    iterations++;
    const fMiddle = evaluateFunction(f, middle);
    root = middle;
    residual = Math.abs(fMiddle);
    if (fMiddle === 0) {
      left = middle;
      right = middle;
      status = "converged";
      break;
    }
    if (resolved.residualTolerance > 0 && residual <= resolved.residualTolerance) {
      left = middle;
      right = middle;
      status = "converged";
      break;
    }
    if (bracketSignChange(fLeft, fMiddle)) {
      right = middle;
    } else {
      left = middle;
      fLeft = fMiddle;
    }
  }
  if (status !== "converged") {
    root = safeMidpoint(left, right);
    if (
      right - left <=
      resolved.tolerance * Math.max(1, Math.abs(left), Math.abs(right))
    ) {
      status = "converged";
    }
  }
  residual = Math.abs(evaluateFunction(f, root));
  return scalarResult(root, status, iterations, residual, {
    low: left,
    high: right,
  });
}

/** Brent's derivative-free bracketed root finder. */
export function brent(
  f: (x: number) => number,
  low: number,
  high: number,
  options: ScalarRootOptions = {},
): ScalarRootResult {
  const initial = validateBracket("brent", f, low, high);
  const resolved = resolveScalarOptions(options);
  if (initial.fLeft === 0) {
    return scalarResult(low, "converged", 0, 0, { low, high });
  }
  if (initial.fRight === 0) {
    return scalarResult(high, "converged", 0, 0, { low, high });
  }
  let a = low;
  let b = high;
  let fa = initial.fLeft;
  let fb = initial.fRight;
  let c = b;
  let fc = fb;
  let d = 0;
  let e = 0;
  let iterations = 0;
  let status: SolveStatus = "maxIterations";
  while (iterations < resolved.maxIterations) {
    if (!bracketSignChange(fb, fc)) {
      c = a;
      fc = fa;
      d = b - a;
      e = d;
    }
    if (Math.abs(fc) < Math.abs(fb)) {
      a = b;
      b = c;
      c = a;
      fa = fb;
      fb = fc;
      fc = fa;
    }
    const xm = 0.5 * (c - b);
    const relativeTolerance =
      resolved.tolerance * Math.max(1, Math.abs(b), Math.abs(c));
    const tol1 =
      2 * Number.EPSILON * Math.abs(b) + 0.5 * relativeTolerance;
    if (
      Math.abs(xm) <= tol1 ||
      fb === 0 ||
      (resolved.residualTolerance > 0 &&
        Math.abs(fb) <= resolved.residualTolerance)
    ) {
      status = "converged";
      return scalarResult(b, status, iterations, Math.abs(fb), {
        low: Math.min(b, c),
        high: Math.max(b, c),
      });
    }
    if (Math.abs(e) >= tol1 && Math.abs(fa) > Math.abs(fb)) {
      const s = fb / fa;
      let p: number;
      let q: number;
      if (a === c) {
        p = 2 * xm * s;
        q = 1 - s;
      } else {
        const qRatio = fa / fc;
        const rRatio = fb / fc;
        p =
          s *
          (2 * xm * qRatio * (qRatio - rRatio) -
            (b - a) * (rRatio - 1));
        q = (qRatio - 1) * (rRatio - 1) * (s - 1);
      }
      if (p > 0) {
        q = -q;
      } else {
        p = -p;
      }
      const min1 = 3 * xm * q - Math.abs(tol1 * q);
      const min2 = Math.abs(e * q);
      if (2 * p < Math.min(min1, min2)) {
        e = d;
        d = p / q;
      } else {
        d = xm;
        e = d;
      }
    } else {
      d = xm;
      e = d;
    }
    a = b;
    fa = fb;
    if (!Number.isFinite(d)) {
      status = "breakdown";
      break;
    }
    if (Math.abs(d) > tol1) {
      b += d;
    } else {
      b += xm > 0 ? tol1 : -tol1;
    }
    if (b === a) {
      status = "stagnated";
      break;
    }
    iterations++;
    fb = evaluateFunction(f, b);
  }
  return scalarResult(b, status, iterations, Math.abs(fb), {
    low: Math.min(b, c),
    high: Math.max(b, c),
  });
}

/** Ridders' derivative-free bracketed root finder. */
export function ridders(
  f: (x: number) => number,
  low: number,
  high: number,
  options: ScalarRootOptions = {},
): ScalarRootResult {
  const initial = validateBracket("ridders", f, low, high);
  const resolved = resolveScalarOptions(options);
  if (initial.fLeft === 0) {
    return scalarResult(low, "converged", 0, 0, { low, high });
  }
  if (initial.fRight === 0) {
    return scalarResult(high, "converged", 0, 0, { low, high });
  }
  let a = low;
  let b = high;
  let fa = initial.fLeft;
  let fb = initial.fRight;
  let best = safeMidpoint(a, b);
  let bestResidual = Number.POSITIVE_INFINITY;
  let iterations = 0;
  let status: SolveStatus = "maxIterations";
  while (iterations < resolved.maxIterations) {
    const middle = safeMidpoint(a, b);
    if (middle <= a || middle >= b) {
      status = "stagnated";
      break;
    }
    iterations++;
    const fm = evaluateFunction(f, middle);
    if (Math.abs(fm) < bestResidual) {
      best = middle;
      bestResidual = Math.abs(fm);
    }
    if (fm === 0) {
      a = middle;
      b = middle;
      status = "converged";
      break;
    }
    const radicand = fm * fm - fa * fb;
    if (!Number.isFinite(radicand)) {
      status = "breakdown";
      break;
    }
    const s = Math.sqrt(Math.max(0, radicand));
    if (s === 0) {
      a = middle;
      b = middle;
      status = "converged";
      break;
    }
    const sign = fa >= fb ? 1 : -1;
    let xNew = middle + ((middle - a) * sign * fm) / s;
    if (!Number.isFinite(xNew) || xNew <= a || xNew >= b) {
      xNew = middle;
    }
    const fx = evaluateFunction(f, xNew);
    if (Math.abs(fx) < bestResidual) {
      best = xNew;
      bestResidual = Math.abs(fx);
    }
    if (
      fx === 0 ||
      (resolved.residualTolerance > 0 &&
        Math.abs(fx) <= resolved.residualTolerance)
    ) {
      a = xNew;
      b = xNew;
      best = xNew;
      bestResidual = Math.abs(fx);
      status = "converged";
      break;
    }
    if (bracketSignChange(fa, fm)) {
      b = middle;
      fb = fm;
    } else {
      a = middle;
      fa = fm;
    }
    if (bracketSignChange(fa, fx)) {
      b = xNew;
      fb = fx;
    } else {
      a = xNew;
      fa = fx;
    }
    if (
      Math.abs(xNew - middle) <=
        resolved.tolerance * Math.max(1, Math.abs(xNew), Math.abs(middle)) ||
      b - a <= resolved.tolerance * Math.max(1, Math.abs(a), Math.abs(b))
    ) {
      best = xNew;
      bestResidual = Math.abs(fx);
      status = "converged";
      break;
    }
  }
  return scalarResult(best, status, iterations, bestResidual, {
    low: Math.min(a, b),
    high: Math.max(a, b),
  });
}

/** Secant root finder (derivative-free local iteration). */
export function secant(
  f: (x: number) => number,
  x0: number,
  x1: number,
  options: ScalarRootOptions = {},
): ScalarRootResult {
  if (typeof f !== "function") {
    throw new TypeError("f must be a function");
  }
  if (typeof x0 !== "number" || !Number.isFinite(x0)) {
    throw new TypeError("x0 must be a finite number");
  }
  if (typeof x1 !== "number" || !Number.isFinite(x1)) {
    throw new TypeError("x1 must be a finite number");
  }
  const resolved = resolveScalarOptions(options);
  let previous = x0;
  let current = x1;
  let fPrevious = evaluateFunction(f, previous);
  let fCurrent = evaluateFunction(f, current);
  if (fPrevious === 0) {
    return scalarResult(previous, "converged", 0, 0);
  }
  if (fCurrent === 0) {
    return scalarResult(current, "converged", 0, 0);
  }
  let status: SolveStatus = "maxIterations";
  let iterations = 0;
  for (let iteration = 1; iteration <= resolved.maxIterations; iteration++) {
    iterations = iteration;
    const denominator = fCurrent - fPrevious;
    if (denominator === 0 || !Number.isFinite(denominator)) {
      status = "breakdown";
      break;
    }
    const step = (fCurrent * (current - previous)) / denominator;
    if (!Number.isFinite(step)) {
      status = "breakdown";
      break;
    }
    const next = current - step;
    if (!Number.isFinite(next)) {
      status = "breakdown";
      break;
    }
    if (next === current) {
      status = "stagnated";
      break;
    }
    const fNext = evaluateFunction(f, next);
    previous = current;
    fPrevious = fCurrent;
    current = next;
    fCurrent = fNext;
    if (
      fNext === 0 ||
      (resolved.residualTolerance > 0 &&
        Math.abs(fNext) <= resolved.residualTolerance) ||
      Math.abs(step) <=
        resolved.tolerance * Math.max(1, Math.abs(next), Math.abs(current))
    ) {
      status = "converged";
      break;
    }
  }
  return scalarResult(current, status, iterations, Math.abs(fCurrent));
}

function finiteDifferenceDerivative(
  f: (x: number) => number,
  x: number,
  step: number,
): number {
  const h = step * Math.max(1, Math.abs(x));
  return (
    (evaluateFunction(f, x + h) - evaluateFunction(f, x - h)) /
    (2 * h)
  );
}

function finiteDifferenceSecondDerivative(
  f: (x: number) => number,
  x: number,
  step: number,
): number {
  const h = Math.cbrt(step) * Math.max(1, Math.abs(x));
  const center = evaluateFunction(f, x);
  return (
    (evaluateFunction(f, x + h) -
      2 * center +
      evaluateFunction(f, x - h)) /
    (h * h)
  );
}

function isFunction(value: unknown): value is (x: number) => number {
  return typeof value === "function";
}

function resolveDerivatives(
  f: (x: number) => number,
  x0: unknown,
  derivativeArgument: unknown,
  secondDerivativeArgument: unknown,
  optionsArgument: unknown,
  needSecond: boolean,
  optionArgumentIsSecondDerivative = false,
): {
  x0: number;
  derivative: (x: number) => number;
  secondDerivative?: (x: number) => number;
  options: ScalarRootOptions;
} {
  if (typeof x0 !== "number" || !Number.isFinite(x0)) {
    throw new TypeError("x0 must be a finite number");
  }
  const raw = assertOptionsObject(optionsArgument);
  const derivativeStep = resolveNonNegative(
    raw.derivativeStep,
    "derivativeStep",
    Math.sqrt(Number.EPSILON),
  );
  const derivative = isFunction(derivativeArgument)
    ? derivativeArgument
    : isFunction(raw.derivative)
      ? (raw.derivative as (x: number) => number)
      : (x: number) => finiteDifferenceDerivative(f, x, derivativeStep);
  let secondDerivative: ((x: number) => number) | undefined;
  if (needSecond) {
    if (isFunction(secondDerivativeArgument)) {
      secondDerivative = secondDerivativeArgument;
    } else if (optionArgumentIsSecondDerivative && isFunction(optionsArgument)) {
      secondDerivative = optionsArgument as (x: number) => number;
    } else if (isFunction(raw.secondDerivative)) {
      secondDerivative = raw.secondDerivative as (x: number) => number;
    } else {
      secondDerivative = (x: number) =>
        finiteDifferenceSecondDerivative(f, x, derivativeStep);
    }
  }
  return {
    x0,
    derivative,
    secondDerivative,
    options: raw as ScalarRootOptions,
  };
}

function evaluateDerivative(
  derivative: (x: number) => number,
  x: number,
): number {
  const value = derivative(x);
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError("derivative must return a finite number");
  }
  return value;
}

function parseNewtonArguments(
  f: (x: number) => number,
  a: unknown,
  b: unknown,
  c: unknown,
): {
  x0: number;
  derivative: (x: number) => number;
  options: ScalarRootOptions;
} {
  if (typeof a === "number") {
    const derivativeArgument = isFunction(b) ? b : undefined;
    const optionsArgument = isFunction(b) ? c : b;
    return resolveDerivatives(
      f,
      a,
      derivativeArgument,
      undefined,
      optionsArgument,
      false,
    );
  }
  if (isFunction(a) && typeof b === "number") {
    return resolveDerivatives(f, b, a, undefined, c, false);
  }
  throw new TypeError("newton expects (f, x0), (f, x0, df), or (f, df, x0)");
}

/** Newton root finder; accepts `(f, df, x0)`, `(f, x0, df)`, or options.derivative. */
export function newton(
  f: (x: number) => number,
  x0: number,
  options?: ScalarRootOptions,
): ScalarRootResult;
export function newton(
  f: (x: number) => number,
  x0: number,
  derivative: (x: number) => number,
  options?: ScalarRootOptions,
): ScalarRootResult;
export function newton(
  f: (x: number) => number,
  derivative: (x: number) => number,
  x0: number,
  options?: ScalarRootOptions,
): ScalarRootResult;
export function newton(
  f: (x: number) => number,
  a: unknown,
  b?: unknown,
  c?: unknown,
): ScalarRootResult {
  if (typeof f !== "function") {
    throw new TypeError("f must be a function");
  }
  const parsed = parseNewtonArguments(f, a, b, c);
  const resolved = resolveScalarOptions(parsed.options);
  let position = parsed.x0;
  let value = evaluateFunction(f, position);
  let derivativeValue = evaluateDerivative(parsed.derivative, position);
  if (
    value === 0 ||
    (resolved.residualTolerance > 0 &&
      Math.abs(value) <= resolved.residualTolerance)
  ) {
    return scalarResult(position, "converged", 0, Math.abs(value));
  }
  let status: SolveStatus = "maxIterations";
  let iterations = 0;
  for (let iteration = 1; iteration <= resolved.maxIterations; iteration++) {
    iterations = iteration;
    if (derivativeValue === 0) {
      status = "breakdown";
      break;
    }
    const step = value / derivativeValue;
    if (!Number.isFinite(step)) {
      status = "breakdown";
      break;
    }
    const next = position - step;
    if (!Number.isFinite(next)) {
      status = "breakdown";
      break;
    }
    if (next === position) {
      status = "stagnated";
      break;
    }
    const nextValue = evaluateFunction(f, next);
    const previousPosition = position;
    position = next;
    value = nextValue;
    if (
      value === 0 ||
      (resolved.residualTolerance > 0 &&
        Math.abs(value) <= resolved.residualTolerance) ||
      Math.abs(step) <=
        resolved.tolerance *
          Math.max(1, Math.abs(position), Math.abs(previousPosition))
    ) {
      status = "converged";
      break;
    }
    derivativeValue = evaluateDerivative(parsed.derivative, position);
  }
  return scalarResult(position, status, iterations, Math.abs(value));
}

function parseHalleyArguments(
  f: (x: number) => number,
  a: unknown,
  b: unknown,
  c: unknown,
  d: unknown,
): {
  x0: number;
  derivative: (x: number) => number;
  secondDerivative: (x: number) => number;
  options: ScalarRootOptions;
} {
  if (typeof a === "number") {
    if (isFunction(b)) {
      if (isFunction(c)) {
        const parsed = resolveDerivatives(f, a, b, c, d, true);
        return {
          x0: parsed.x0,
          derivative: parsed.derivative,
          secondDerivative: parsed.secondDerivative as (x: number) => number,
          options: parsed.options,
        };
      }
      const parsed = resolveDerivatives(f, a, b, undefined, c, true);
      return {
        x0: parsed.x0,
        derivative: parsed.derivative,
        secondDerivative: parsed.secondDerivative as (x: number) => number,
        options: parsed.options,
      };
    }
    const parsed = resolveDerivatives(f, a, undefined, undefined, b, true);
    return {
      x0: parsed.x0,
      derivative: parsed.derivative,
      secondDerivative: parsed.secondDerivative as (x: number) => number,
      options: parsed.options,
    };
  }
  if (isFunction(a)) {
    if (isFunction(b) && typeof c === "number") {
      const parsed = resolveDerivatives(f, c, a, b, d, true);
      return {
        x0: parsed.x0,
        derivative: parsed.derivative,
        secondDerivative: parsed.secondDerivative as (x: number) => number,
        options: parsed.options,
      };
    }
    if (typeof b === "number") {
      const parsed = resolveDerivatives(f, b, a, undefined, c, true);
      return {
        x0: parsed.x0,
        derivative: parsed.derivative,
        secondDerivative: parsed.secondDerivative as (x: number) => number,
        options: parsed.options,
      };
    }
  }
  throw new TypeError(
    "halley expects (f, x0), (f, x0, df), (f, x0, df, d2f), or (f, df, d2f, x0)",
  );
}

/** Halley root finder; uses the second derivative when available. */
export function halley(
  f: (x: number) => number,
  x0: number,
  options?: ScalarRootOptions,
): ScalarRootResult;
export function halley(
  f: (x: number) => number,
  x0: number,
  derivative: (x: number) => number,
  options?: ScalarRootOptions,
): ScalarRootResult;
export function halley(
  f: (x: number) => number,
  x0: number,
  derivative: (x: number) => number,
  secondDerivative: (x: number) => number,
  options?: ScalarRootOptions,
): ScalarRootResult;
export function halley(
  f: (x: number) => number,
  derivative: (x: number) => number,
  secondDerivative: (x: number) => number,
  x0: number,
  options?: ScalarRootOptions,
): ScalarRootResult;
export function halley(
  f: (x: number) => number,
  a: unknown,
  b?: unknown,
  c?: unknown,
  d?: unknown,
): ScalarRootResult {
  if (typeof f !== "function") {
    throw new TypeError("f must be a function");
  }
  const parsed = parseHalleyArguments(f, a, b, c, d);
  const resolved = resolveScalarOptions(parsed.options);
  let position = parsed.x0;
  let value = evaluateFunction(f, position);
  let derivativeValue = evaluateDerivative(parsed.derivative, position);
  let secondValue = evaluateDerivative(parsed.secondDerivative, position);
  if (
    value === 0 ||
    (resolved.residualTolerance > 0 &&
      Math.abs(value) <= resolved.residualTolerance)
  ) {
    return scalarResult(position, "converged", 0, Math.abs(value));
  }
  let status: SolveStatus = "maxIterations";
  let iterations = 0;
  for (let iteration = 1; iteration <= resolved.maxIterations; iteration++) {
    iterations = iteration;
    if (derivativeValue === 0) {
      status = "breakdown";
      break;
    }
    const newtonStep = value / derivativeValue;
    const denominator =
      1 - (value * secondValue) / (2 * derivativeValue * derivativeValue);
    if (denominator === 0 || !Number.isFinite(denominator)) {
      status = "breakdown";
      break;
    }
    const step = newtonStep / denominator;
    if (!Number.isFinite(step)) {
      status = "breakdown";
      break;
    }
    const next = position - step;
    if (!Number.isFinite(next)) {
      status = "breakdown";
      break;
    }
    if (next === position) {
      status = "stagnated";
      break;
    }
    const nextValue = evaluateFunction(f, next);
    const previousPosition = position;
    position = next;
    value = nextValue;
    if (
      value === 0 ||
      (resolved.residualTolerance > 0 &&
        Math.abs(value) <= resolved.residualTolerance) ||
      Math.abs(step) <=
        resolved.tolerance *
          Math.max(1, Math.abs(position), Math.abs(previousPosition))
    ) {
      status = "converged";
      break;
    }
    derivativeValue = evaluateDerivative(parsed.derivative, position);
    secondValue = evaluateDerivative(parsed.secondDerivative, position);
  }
  return scalarResult(position, status, iterations, Math.abs(value));
}

/** Aliases with explicit root-finder suffixes. */
export const bisectionRoot = bisection;
export const brentRoot = brent;
export const riddersRoot = ridders;
export const secantRoot = secant;
export const newtonRoot = newton;
export const halleyRoot = halley;
