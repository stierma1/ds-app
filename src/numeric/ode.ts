import {
  parseSerialized,
  readNumber,
  readOptionalInteger,
  serializeRecord,
} from "../core/index.ts";
import { DenseMatrix } from "./dense.ts";
import { LUFactorization } from "./lu.ts";
import type { MatrixInput } from "./linalg.ts";
import { readMatrixInput } from "./linalg.ts";
import type { SolveStatus } from "./krylov.ts";
import {
  assertFiniteNumber,
  isArrayLike,
} from "./support.ts";

export type ODEState = number | Float64Array;
export type ODEInitialValue = number | ArrayLike<number>;
export type ScalarODEFunction = (t: number, y: number) => number;
export type SystemODEFunction = (t: number, y: Float64Array) => ArrayLike<number>;
export type ODEFunction = ScalarODEFunction | SystemODEFunction;
export type ODEJacobianInput = number | MatrixInput;

export interface ODEResult {
  /** Final time reached. */
  readonly t: number;
  /** Alias for `t`. */
  readonly time: number;
  /** Final state: a number for scalar problems, a `Float64Array` for systems. */
  readonly y: ODEState;
  /** Times of the accepted states, including the initial time. */
  readonly times: Float64Array;
  /** Accepted states as vectors (scalar states are length-one vectors). */
  readonly states: Float64Array[];
  readonly status: SolveStatus;
  /** Accepted steps. */
  readonly steps: number;
  /** Alias for `steps`. */
  readonly acceptedSteps: number;
  readonly rejectedSteps: number;
  /** Iteration count (alias of accepted steps). */
  readonly iterations: number;
  /** Function evaluations, including Jacobian finite differences. */
  readonly evaluations: number;
  /** Total Newton iterations for implicit methods. */
  readonly newtonIterations: number;
  readonly converged: boolean;
}

export interface RK4Options {
  /** Step-size magnitude; mutually exclusive with `steps`. */
  step?: number;
  /** Alias for `step`. */
  h?: number;
  /** Number of equal steps; overrides `step` when both are supplied. */
  steps?: number;
  /** Alias for `steps`. */
  n?: number;
  /** Maximum accepted steps; default `1_000_000`. */
  maxSteps?: number;
}

export interface DormandPrinceOptions {
  /** Absolute and relative tolerance shortcut when the specific fields are omitted. */
  tolerance?: number;
  /** Relative error tolerance; default `1e-8`. */
  relativeTolerance?: number;
  /** Alias for `relativeTolerance`. */
  rtol?: number;
  /** Absolute error tolerance; default `1e-10`. */
  absoluteTolerance?: number;
  /** Alias for `absoluteTolerance`. */
  atol?: number;
  /** Initial step-size magnitude; default `span / 10`. */
  initialStep?: number;
  /** Alias for `initialStep`. */
  step?: number;
  /** Alias for `initialStep`. */
  h?: number;
  /** Alias for `initialStep`. */
  h0?: number;
  /** Maximum step-size magnitude; default the interval span. */
  maxStep?: number;
  /** Minimum step-size magnitude before declaring stagnation. */
  minStep?: number;
  /** Maximum accepted steps; default `100_000`. */
  maxSteps?: number;
  /** Alias for `maxSteps`. */
  maxIterations?: number;
  /** Step-size safety factor; default `0.9`. */
  safety?: number;
  /** Smallest step-size scale per attempted step; default `0.2`. */
  minScale?: number;
  /** Largest step-size scale per accepted step; default `5`. */
  maxScale?: number;
  /** Maximum rejected attempts before stopping; default `10_000`. */
  maxRejectedSteps?: number;
}

export interface ImplicitEulerOptions extends RK4Options {
  /** Newton residual/step tolerance; default `1e-10`. */
  newtonTolerance?: number;
  /** Alias for `newtonTolerance`. */
  newtonTol?: number;
  /** Newton iteration budget per step; default `50`. */
  newtonMaxIterations?: number;
  /** Alias for `newtonMaxIterations`. */
  maxNewtonIterations?: number;
  /** Analytic Jacobian `df/dy`; finite differences are used when omitted. */
  jacobian?: (t: number, y: ODEState) => ODEJacobianInput;
}

interface ODEProblem {
  readonly scalar: boolean;
  readonly dimension: number;
  evaluations: number;
  evaluate(t: number, y: Float64Array, out: Float64Array): void;
}

function createProblem(
  f: unknown,
  y0: ODEInitialValue,
): { problem: ODEProblem; initial: Float64Array } {
  if (typeof f !== "function") {
    throw new TypeError("f must be a function");
  }
  const fn = f as (t: number, y: unknown) => unknown;
  let scalar: boolean;
  let dimension: number;
  let initial: Float64Array;
  if (typeof y0 === "number") {
    scalar = true;
    dimension = 1;
    initial = new Float64Array([assertFiniteNumber(y0, "y0")]);
  } else {
    scalar = false;
    if (!isArrayLike(y0)) {
      throw new TypeError("y0 must be a number or an array-like of numbers");
    }
    dimension = y0.length;
    if (!Number.isInteger(dimension) || dimension < 0) {
      throw new TypeError("y0 length must be a non-negative integer");
    }
    initial = new Float64Array(dimension);
    for (let index = 0; index < dimension; index++) {
      initial[index] = assertFiniteNumber(y0[index], `y0[${index}]`);
    }
  }
  const problem: ODEProblem = {
    scalar,
    dimension,
    evaluations: 0,
    evaluate(t, y, out) {
      const result = scalar ? fn(t, y[0] as number) : fn(t, y);
      if (scalar) {
        if (typeof result === "number") {
          out[0] = assertFiniteNumber(result, "f result");
        } else if (isArrayLike(result) && result.length === 1) {
          out[0] = assertFiniteNumber(result[0], "f result[0]");
        } else {
          throw new TypeError("f must return a finite number for scalar problems");
        }
      } else {
        if (!isArrayLike(result)) {
          throw new TypeError("f must return an array-like of numbers");
        }
        if (result.length !== dimension) {
          throw new RangeError(`f must return a vector of length ${dimension}`);
        }
        for (let index = 0; index < dimension; index++) {
          out[index] = assertFiniteNumber(result[index], `f result[${index}]`);
        }
      }
      this.evaluations++;
    },
  };
  return { problem, initial };
}

function resolveNonNegative(value: unknown, name: string, fallback: number): number {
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

function resolvePositive(value: unknown, name: string, fallback: number): number {
  if (value === undefined) {
    return fallback;
  }
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  if (value <= 0) {
    throw new RangeError(`${name} must be positive`);
  }
  return value;
}

function resolvePositiveInteger(value: unknown, name: string, fallback: number): number {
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

function assertOptionsObject(value: unknown): Record<string, unknown> {
  if (value === undefined) {
    return {};
  }
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError("options must be an object");
  }
  return value as Record<string, unknown>;
}

function validateTimes(t0: number, t1: number): { direction: 1 | -1; span: number } {
  assertFiniteNumber(t0, "t0");
  assertFiniteNumber(t1, "t1");
  if (t0 === t1) {
    return { direction: 1, span: 0 };
  }
  return {
    direction: t1 > t0 ? 1 : -1,
    span: Math.abs(t1 - t0),
  };
}

interface FixedStepPlan {
  stepSize: number;
  totalSteps: number;
  maxSteps: number;
}

function resolveFixedStepPlan(
  span: number,
  options: RK4Options,
  defaultSteps: number,
): FixedStepPlan {
  const raw = assertOptionsObject(options);
  const stepsValue = raw.steps ?? raw.n;
  const stepValue = raw.step ?? raw.h;
  const maxSteps = resolvePositiveInteger(raw.maxSteps, "maxSteps", 1_000_000);
  if (stepsValue !== undefined) {
    const steps = resolvePositiveInteger(stepsValue, "steps", defaultSteps);
    return { stepSize: span / steps, totalSteps: steps, maxSteps };
  }
  if (stepValue !== undefined) {
    const step = resolvePositive(stepValue, "step", span / defaultSteps);
    const estimated = Math.ceil(span / step - 1e-12 * Math.max(1, span / step));
    return {
      stepSize: step,
      totalSteps: Math.max(1, estimated),
      maxSteps,
    };
  }
  return {
    stepSize: span / defaultSteps,
    totalSteps: defaultSteps,
    maxSteps,
  };
}

function maxAbsVector(values: ArrayLike<number>): number {
  let maximum = 0;
  for (let index = 0; index < values.length; index++) {
    const magnitude = Math.abs(values[index] as number);
    if (magnitude > maximum) {
      maximum = magnitude;
    }
  }
  return maximum;
}

function makeODEResult(
  problem: ODEProblem,
  finalT: number,
  finalY: Float64Array,
  times: number[],
  states: Float64Array[],
  status: SolveStatus,
  steps: number,
  rejectedSteps: number,
  newtonIterations: number,
): ODEResult {
  const y: ODEState = problem.scalar ? (finalY[0] as number) : finalY.slice();
  return {
    t: finalT,
    time: finalT,
    y,
    times: Float64Array.from(times),
    states,
    status,
    steps,
    acceptedSteps: steps,
    rejectedSteps,
    iterations: steps,
    evaluations: problem.evaluations,
    newtonIterations,
    converged: status === "converged",
  };
}

function integrateRK4(
  f: unknown,
  t0: number,
  y0: ODEInitialValue,
  t1: number,
  options: RK4Options,
): ODEResult {
  const { problem, initial } = createProblem(f, y0);
  const { direction, span } = validateTimes(t0, t1);
  if (span === 0) {
    return makeODEResult(problem, t0, initial, [t0], [initial.slice()], "converged", 0, 0, 0);
  }
  const plan = resolveFixedStepPlan(span, options, 100);
  let t = t0;
  let y = initial;
  const times = [t0];
  const states = [initial.slice()];
  let steps = 0;
  let status: SolveStatus = "maxIterations";
  const n = problem.dimension;
  const k1 = new Float64Array(n);
  const k2 = new Float64Array(n);
  const k3 = new Float64Array(n);
  const k4 = new Float64Array(n);
  const scratch = new Float64Array(n);
  const limitSteps = Math.min(plan.totalSteps, plan.maxSteps);
  for (let stepIndex = 0; stepIndex < limitSteps; stepIndex++) {
    const remaining = direction * (t1 - t);
    if (remaining <= 0) {
      break;
    }
    const h = Math.min(plan.stepSize, remaining);
    const dt = direction * h;
    problem.evaluate(t, y, k1);
    for (let index = 0; index < n; index++) {
      scratch[index] = (y[index] as number) + (dt / 2) * (k1[index] as number);
    }
    problem.evaluate(t + dt / 2, scratch, k2);
    for (let index = 0; index < n; index++) {
      scratch[index] = (y[index] as number) + (dt / 2) * (k2[index] as number);
    }
    problem.evaluate(t + dt / 2, scratch, k3);
    for (let index = 0; index < n; index++) {
      scratch[index] = (y[index] as number) + dt * (k3[index] as number);
    }
    problem.evaluate(t + dt, scratch, k4);
    const next = new Float64Array(n);
    for (let index = 0; index < n; index++) {
      const value =
        (y[index] as number) +
        (dt / 6) *
          ((k1[index] as number) +
            2 * (k2[index] as number) +
            2 * (k3[index] as number) +
            (k4[index] as number));
      if (!Number.isFinite(value)) {
        throw new TypeError("RK4 produced a non-finite state");
      }
      next[index] = value;
    }
    const tNext = t + dt;
    if (
      stepIndex === plan.totalSteps - 1 ||
      direction * (t1 - tNext) <= 0 ||
      Math.abs(t1 - tNext) <= 1e-15 * Math.max(1, Math.abs(t1))
    ) {
      t = t1;
    } else {
      t = tNext;
    }
    y = next;
    steps++;
    times.push(t);
    states.push(y.slice());
  }
  if (direction * (t1 - t) <= 0 || Math.abs(t1 - t) <= 1e-15 * Math.max(1, Math.abs(t1))) {
    t = t1;
    status = "converged";
  } else {
    status = "maxIterations";
  }
  return makeODEResult(problem, t, y, times, states, status, steps, 0, 0);
}

const E1 = 71 / 57600;
const E3 = -71 / 16695;
const E4 = 71 / 1920;
const E5 = -17253 / 339200;
const E6 = 22 / 525;
const E7 = -1 / 40;

const A21 = 1 / 5;
const A31 = 3 / 40;
const A32 = 9 / 40;
const A41 = 44 / 45;
const A42 = -56 / 15;
const A43 = 32 / 9;
const A51 = 19372 / 6561;
const A52 = -25360 / 2187;
const A53 = 64448 / 6561;
const A54 = -212 / 729;
const A61 = 9017 / 3168;
const A62 = -355 / 33;
const A63 = 46732 / 5247;
const A64 = 49 / 176;
const A65 = -5103 / 18656;
const A71 = 35 / 384;
const A73 = 500 / 1113;
const A74 = 125 / 192;
const A75 = -2187 / 6784;
const A76 = 11 / 84;

interface DormandPrinceConfig {
  relativeTolerance: number;
  absoluteTolerance: number;
  initialStep: number | undefined;
  maxStep: number | undefined;
  minStep: number | undefined;
  maxSteps: number;
  safety: number;
  minScale: number;
  maxScale: number;
  maxRejectedSteps: number;
}

function resolveDormandPrinceConfig(
  options: DormandPrinceOptions,
): DormandPrinceConfig {
  const raw = assertOptionsObject(options);
  const relativeTolerance = resolveNonNegative(
    raw.relativeTolerance ?? raw.rtol ?? raw.tolerance,
    "relativeTolerance",
    1e-8,
  );
  const absoluteTolerance = resolveNonNegative(
    raw.absoluteTolerance ?? raw.atol ?? raw.tolerance,
    "absoluteTolerance",
    1e-10,
  );
  const initialStepRaw = raw.initialStep ?? raw.step ?? raw.h ?? raw.h0;
  const initialStep =
    initialStepRaw === undefined
      ? undefined
      : resolvePositive(initialStepRaw, "initialStep", 0.1);
  const maxStep =
    raw.maxStep === undefined ? undefined : resolvePositive(raw.maxStep, "maxStep", 1);
  const minStep =
    raw.minStep === undefined ? undefined : resolvePositive(raw.minStep, "minStep", 1e-12);
  if (maxStep !== undefined && minStep !== undefined && minStep > maxStep) {
    throw new RangeError("minStep must not exceed maxStep");
  }
  const maxSteps = resolvePositiveInteger(
    raw.maxSteps ?? raw.maxIterations,
    "maxSteps",
    100_000,
  );
  const safety = resolvePositive(raw.safety, "safety", 0.9);
  const minScale = resolvePositive(raw.minScale, "minScale", 0.2);
  const maxScale = resolvePositive(raw.maxScale, "maxScale", 5);
  if (minScale > maxScale) {
    throw new RangeError("minScale must not exceed maxScale");
  }
  const maxRejectedSteps = resolvePositiveInteger(
    raw.maxRejectedSteps,
    "maxRejectedSteps",
    10_000,
  );
  return {
    relativeTolerance,
    absoluteTolerance,
    initialStep,
    maxStep,
    minStep,
    maxSteps,
    safety,
    minScale,
    maxScale,
    maxRejectedSteps,
  };
}

function errorNorm(
  y: Float64Array,
  yNext: Float64Array,
  error: Float64Array,
  config: DormandPrinceConfig,
): number {
  const n = y.length;
  if (n === 0) {
    return 0;
  }
  let sum = 0;
  for (let index = 0; index < n; index++) {
    const scale =
      config.absoluteTolerance +
      config.relativeTolerance *
        Math.max(
          Math.abs(y[index] as number),
          Math.abs(yNext[index] as number),
        );
    const ratio = (error[index] as number) / (scale > 0 ? scale : Number.MIN_VALUE);
    sum += ratio * ratio;
  }
  return Math.sqrt(sum / n);
}

function integrateDormandPrince(
  f: unknown,
  t0: number,
  y0: ODEInitialValue,
  t1: number,
  options: DormandPrinceOptions,
): ODEResult {
  const { problem, initial } = createProblem(f, y0);
  const { direction, span } = validateTimes(t0, t1);
  if (span === 0) {
    return makeODEResult(problem, t0, initial, [t0], [initial.slice()], "converged", 0, 0, 0);
  }
  const config = resolveDormandPrinceConfig(options);
  const defaultMinStep =
    Number.EPSILON * Math.max(1, Math.abs(t0), Math.abs(t1)) * 16;
  const minStep = config.minStep ?? defaultMinStep;
  const maxStep = Math.min(config.maxStep ?? span, span);
  let h = Math.min(
    Math.max(config.initialStep ?? span / 10, minStep),
    maxStep,
  );
  let t = t0;
  let y = initial;
  const times = [t0];
  const states = [initial.slice()];
  let steps = 0;
  let rejectedSteps = 0;
  let status: SolveStatus = "maxIterations";
  const n = problem.dimension;
  const k1 = new Float64Array(n);
  const k2 = new Float64Array(n);
  const k3 = new Float64Array(n);
  const k4 = new Float64Array(n);
  const k5 = new Float64Array(n);
  const k6 = new Float64Array(n);
  const k7 = new Float64Array(n);
  const yNext = new Float64Array(n);
  const error = new Float64Array(n);
  const scratch = new Float64Array(n);
  while (steps < config.maxSteps) {
    const remaining = direction * (t1 - t);
    if (remaining <= 0 || Math.abs(remaining) <= 1e-15 * Math.max(1, Math.abs(t1))) {
      t = t1;
      status = "converged";
      break;
    }
    const step = Math.min(h, remaining);
    const dt = direction * step;
    problem.evaluate(t, y, k1);
    for (let index = 0; index < n; index++) {
      scratch[index] = (y[index] as number) + dt * A21 * (k1[index] as number);
    }
    problem.evaluate(t + dt / 5, scratch, k2);
    for (let index = 0; index < n; index++) {
      scratch[index] =
        (y[index] as number) +
        dt * (A31 * (k1[index] as number) + A32 * (k2[index] as number));
    }
    problem.evaluate(t + (3 * dt) / 10, scratch, k3);
    for (let index = 0; index < n; index++) {
      scratch[index] =
        (y[index] as number) +
        dt *
          (A41 * (k1[index] as number) +
            A42 * (k2[index] as number) +
            A43 * (k3[index] as number));
    }
    problem.evaluate(t + (4 * dt) / 5, scratch, k4);
    for (let index = 0; index < n; index++) {
      scratch[index] =
        (y[index] as number) +
        dt *
          (A51 * (k1[index] as number) +
            A52 * (k2[index] as number) +
            A53 * (k3[index] as number) +
            A54 * (k4[index] as number));
    }
    problem.evaluate(t + (8 * dt) / 9, scratch, k5);
    for (let index = 0; index < n; index++) {
      scratch[index] =
        (y[index] as number) +
        dt *
          (A61 * (k1[index] as number) +
            A62 * (k2[index] as number) +
            A63 * (k3[index] as number) +
            A64 * (k4[index] as number) +
            A65 * (k5[index] as number));
    }
    problem.evaluate(t + dt, scratch, k6);
    for (let index = 0; index < n; index++) {
      yNext[index] =
        (y[index] as number) +
        dt *
          (A71 * (k1[index] as number) +
            A73 * (k3[index] as number) +
            A74 * (k4[index] as number) +
            A75 * (k5[index] as number) +
            A76 * (k6[index] as number));
    }
    problem.evaluate(t + dt, yNext, k7);
    let finiteNext = true;
    for (let index = 0; index < n; index++) {
      const value = yNext[index] as number;
      if (!Number.isFinite(value)) {
        finiteNext = false;
        break;
      }
      error[index] =
        dt *
        (E1 * (k1[index] as number) +
          E3 * (k3[index] as number) +
          E4 * (k4[index] as number) +
          E5 * (k5[index] as number) +
          E6 * (k6[index] as number) +
          E7 * (k7[index] as number));
    }
    const norm = finiteNext ? errorNorm(y, yNext, error, config) : Number.POSITIVE_INFINITY;
    if (Number.isFinite(norm) && norm <= 1) {
      const tNext = t + dt;
      if (
        step >= remaining ||
        direction * (t1 - tNext) <= 0 ||
        Math.abs(t1 - tNext) <= 1e-15 * Math.max(1, Math.abs(t1))
      ) {
        t = t1;
      } else {
        t = tNext;
      }
      y = new Float64Array(yNext);
      steps++;
      times.push(t);
      states.push(y.slice());
      let factor: number;
      if (norm === 0) {
        factor = config.maxScale;
      } else {
        factor = config.safety * Math.pow(norm, -0.2);
      }
      factor = Math.min(config.maxScale, Math.max(config.minScale, factor));
      h = Math.min(maxStep, Math.max(minStep, step * factor));
    } else {
      rejectedSteps++;
      if (rejectedSteps > config.maxRejectedSteps) {
        status = "maxIterations";
        break;
      }
      let factor: number;
      if (!Number.isFinite(norm)) {
        factor = config.minScale;
      } else {
        factor = config.safety * Math.pow(norm, -0.2);
      }
      factor = Math.min(1, Math.max(config.minScale, factor));
      h = step * factor;
      if (h < minStep) {
        status = "stagnated";
        break;
      }
    }
    if (direction * (t1 - t) <= 0 || Math.abs(t1 - t) <= 1e-15 * Math.max(1, Math.abs(t1))) {
      t = t1;
      status = "converged";
      break;
    }
  }
  if (status !== "converged") {
    if (steps >= config.maxSteps) {
      status = "maxIterations";
    } else if (direction * (t1 - t) <= 0 || Math.abs(t1 - t) <= 1e-15 * Math.max(1, Math.abs(t1))) {
      status = "converged";
    }
  }
  return makeODEResult(
    problem,
    t,
    y,
    times,
    states,
    status,
    steps,
    rejectedSteps,
    0,
  );
}

function parseJacobian(
  problem: ODEProblem,
  raw: ODEJacobianInput,
  out: Float64Array,
): void {
  const n = problem.dimension;
  if (problem.scalar) {
    if (typeof raw === "number") {
      out[0] = assertFiniteNumber(raw, "jacobian");
      return;
    }
    if (isArrayLike(raw) && raw.length === 1 && typeof raw[0] === "number") {
      out[0] = assertFiniteNumber(raw[0], "jacobian[0]");
      return;
    }
    if (isArrayLike(raw) && raw.length === 1 && isArrayLike(raw[0])) {
      const data = readMatrixInput(raw as MatrixInput, "jacobian");
      if (data.rows !== n || data.columns !== n) {
        throw new RangeError("jacobian dimensions must match the state dimension");
      }
      out[0] = data.values[0] as number;
      return;
    }
    if (isObject(raw) && typeof (raw as { rows?: unknown }).rows === "number") {
      const data = readMatrixInput(raw as MatrixInput, "jacobian");
      if (data.rows !== n || data.columns !== n) {
        throw new RangeError("jacobian dimensions must match the state dimension");
      }
      out[0] = data.values[0] as number;
      return;
    }
    throw new TypeError("jacobian must be a number for scalar problems");
  }
  let data;
  if (isArrayLike(raw)) {
    if (raw.length === n * n && (raw.length === 0 || typeof raw[0] === "number")) {
      const rows = new Array<Float64Array>(n);
      for (let row = 0; row < n; row++) {
        rows[row] = new Float64Array(n);
        for (let column = 0; column < n; column++) {
          rows[row][column] = assertFiniteNumber(
            (raw as ArrayLike<number>)[row * n + column],
            `jacobian[${row * n + column}]`,
          );
        }
      }
      data = readMatrixInput(rows, "jacobian");
    } else {
      data = readMatrixInput(raw, "jacobian");
    }
  } else {
    data = readMatrixInput(raw as MatrixInput, "jacobian");
  }
  if (data.rows !== n || data.columns !== n) {
    throw new RangeError("jacobian dimensions must match the state dimension");
  }
  out.set(data.values);
}

function isObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object";
}

function finiteDifferenceJacobian(
  problem: ODEProblem,
  t: number,
  y: Float64Array,
  baseDerivative: Float64Array,
  out: Float64Array,
): void {
  const n = problem.dimension;
  const perturbed = new Float64Array(y);
  const probe = new Float64Array(n);
  const delta = Math.sqrt(Number.EPSILON);
  for (let column = 0; column < n; column++) {
    const original = y[column] as number;
    const step = delta * Math.max(1, Math.abs(original));
    perturbed[column] = original + step;
    problem.evaluate(t, perturbed, probe);
    for (let row = 0; row < n; row++) {
      out[row * n + column] =
        ((probe[row] as number) - (baseDerivative[row] as number)) / step;
    }
    perturbed[column] = original;
  }
}

function integrateImplicitEuler(
  f: unknown,
  t0: number,
  y0: ODEInitialValue,
  t1: number,
  options: ImplicitEulerOptions,
): ODEResult {
  const { problem, initial } = createProblem(f, y0);
  const { direction, span } = validateTimes(t0, t1);
  if (span === 0) {
    return makeODEResult(problem, t0, initial, [t0], [initial.slice()], "converged", 0, 0, 0);
  }
  const raw = assertOptionsObject(options);
  const plan = resolveFixedStepPlan(span, options, 100);
  const newtonTolerance = resolveNonNegative(
    raw.newtonTolerance ?? raw.newtonTol,
    "newtonTolerance",
    1e-10,
  );
  const newtonMaxIterations = resolvePositiveInteger(
    raw.newtonMaxIterations ?? raw.maxNewtonIterations,
    "newtonMaxIterations",
    50,
  );
  const jacobianCallback = raw.jacobian as
    | ((t: number, y: ODEState) => ODEJacobianInput)
    | undefined;
  if (jacobianCallback !== undefined && typeof jacobianCallback !== "function") {
    throw new TypeError("jacobian must be a function");
  }
  const n = problem.dimension;
  const derivative = new Float64Array(n);
  const residual = new Float64Array(n);
  const jacobian = new Float64Array(n * n);
  const matrixValues = new Float64Array(n * n);
  const rhs = new Float64Array(n);
  let t = t0;
  let y = initial;
  const times = [t0];
  const states = [initial.slice()];
  let steps = 0;
  let totalNewtonIterations = 0;
  let status: SolveStatus = "maxIterations";
  const limitSteps = Math.min(plan.totalSteps, plan.maxSteps);
  for (let stepIndex = 0; stepIndex < limitSteps; stepIndex++) {
    const remaining = direction * (t1 - t);
    if (remaining <= 0) {
      break;
    }
    const h = Math.min(plan.stepSize, remaining);
    const dt = direction * h;
    const tNext = stepIndex === plan.totalSteps - 1 || h >= remaining
      ? t1
      : t + dt;
    const yPrev = y;
    y = new Float64Array(yPrev);
    let converged = false;
    for (let iteration = 0; iteration < newtonMaxIterations; iteration++) {
      problem.evaluate(tNext, y, derivative);
      for (let index = 0; index < n; index++) {
        residual[index] =
          (y[index] as number) -
          (yPrev[index] as number) -
          dt * (derivative[index] as number);
      }
      const residualNorm = maxAbsVector(residual);
      const toleranceScale =
        newtonTolerance *
        Math.max(1, maxAbsVector(yPrev), maxAbsVector(y));
      if (residualNorm <= toleranceScale) {
        converged = true;
        break;
      }
      if (jacobianCallback !== undefined) {
        const state: ODEState = problem.scalar ? (y[0] as number) : new Float64Array(y);
        parseJacobian(
          problem,
          jacobianCallback(tNext, state),
          jacobian,
        );
      } else {
        finiteDifferenceJacobian(problem, tNext, y, derivative, jacobian);
      }
      for (let row = 0; row < n; row++) {
        for (let column = 0; column < n; column++) {
          matrixValues[row * n + column] =
            (row === column ? 1 : 0) -
            dt * (jacobian[row * n + column] as number);
        }
        rhs[row] = -(residual[row] as number);
      }
      const factor = new LUFactorization(new DenseMatrix(n, n, matrixValues));
      const delta = factor.solve(rhs);
      for (let index = 0; index < n; index++) {
        const updated = (y[index] as number) + (delta[index] as number);
        if (!Number.isFinite(updated)) {
          throw new TypeError("implicit Euler produced a non-finite state");
        }
        y[index] = updated;
      }
      totalNewtonIterations++;
    }
    if (!converged) {
      problem.evaluate(tNext, y, derivative);
      for (let index = 0; index < n; index++) {
        residual[index] =
          (y[index] as number) -
          (yPrev[index] as number) -
          dt * (derivative[index] as number);
      }
      const toleranceScale =
        newtonTolerance *
        Math.max(1, maxAbsVector(yPrev), maxAbsVector(y));
      if (maxAbsVector(residual) <= toleranceScale) {
        converged = true;
      }
    }
    if (!converged) {
      y = yPrev;
      status = "maxIterations";
      break;
    }
    t = tNext;
    steps++;
    times.push(t);
    states.push(y.slice());
    if (direction * (t1 - t) <= 0 || Math.abs(t1 - t) <= 1e-15 * Math.max(1, Math.abs(t1))) {
      t = t1;
      status = "converged";
      break;
    }
  }
  if (status !== "converged") {
    if (direction * (t1 - t) <= 0 || Math.abs(t1 - t) <= 1e-15 * Math.max(1, Math.abs(t1))) {
      t = t1;
      status = "converged";
    } else {
      status = "maxIterations";
    }
  }
  return makeODEResult(
    problem,
    t,
    y,
    times,
    states,
    status,
    steps,
    0,
    totalNewtonIterations,
  );
}

function normalizeODEArguments(
  t0: number | ArrayLike<number>,
  y0: ODEInitialValue,
  t1: number,
): { t0: number; y0: ODEInitialValue; t1: number } {
  if (typeof t0 !== "number") {
    if (typeof y0 !== "number") {
      throw new TypeError("t0 must be a number when y0 is an array");
    }
    return { t0: y0, y0: t0, t1 };
  }
  return { t0, y0, t1 };
}

function mergeFixedOptions<T extends { step?: number; h?: number; steps?: number; n?: number }>(
  base: T,
  override: T,
): T {
  const merged: T = { ...base, ...override };
  const overrideHasStep = override.step !== undefined || override.h !== undefined;
  const overrideHasSteps = override.steps !== undefined || override.n !== undefined;
  if (overrideHasStep && !overrideHasSteps) {
    delete merged.steps;
    delete merged.n;
  }
  if (overrideHasSteps && !overrideHasStep) {
    delete merged.step;
    delete merged.h;
  }
  return merged;
}

function optionsOrStep<T extends { step?: number; h?: number }>(
  options: T | number | undefined,
  kind: "step" | "initialStep",
): T {
  if (typeof options === "number") {
    return (kind === "step"
      ? { step: options }
      : { initialStep: options }) as T;
  }
  return (options ?? {}) as T;
}

/** Reusable fixed-step classical Runge-Kutta order 4 integrator. */
export class RK4Integrator {
  readonly maxSteps: number;
  readonly step: number | undefined;
  readonly steps: number | undefined;
  private readonly _options: RK4Options;

  constructor(options: RK4Options | number = {}) {
    const raw = assertOptionsObject(optionsOrStep(options, "step"));
    const stepRaw = raw.step ?? raw.h;
    const stepsRaw = raw.steps ?? raw.n;
    const step = stepRaw === undefined ? undefined : resolvePositive(stepRaw, "step", 0);
    const steps = stepsRaw === undefined ? undefined : resolvePositiveInteger(stepsRaw, "steps", 1);
    this.maxSteps = resolvePositiveInteger(raw.maxSteps, "maxSteps", 1_000_000);
    this.step = step;
    this.steps = steps;
    this._options = {};
    if (step !== undefined) this._options.step = step;
    if (steps !== undefined) this._options.steps = steps;
    this._options.maxSteps = this.maxSteps;
  }

  static fromOptions(options?: RK4Options | number): RK4Integrator {
    return new RK4Integrator(options);
  }

  integrate(
    f: ScalarODEFunction,
    t0: number,
    y0: number,
    t1: number,
    options?: RK4Options | number,
  ): ODEResult;
  integrate(
    f: SystemODEFunction,
    t0: number,
    y0: ArrayLike<number>,
    t1: number,
    options?: RK4Options | number,
  ): ODEResult;
  integrate(
    f: ODEFunction,
    t0: number,
    y0: ODEInitialValue,
    t1: number,
    options?: RK4Options | number,
  ): ODEResult;
  integrate(
    f: ODEFunction,
    t0: number,
    y0: ODEInitialValue,
    t1: number,
    options?: RK4Options | number,
  ): ODEResult {
    const args = normalizeODEArguments(t0, y0, t1);
    const merged: RK4Options = mergeFixedOptions(
      this._options,
      optionsOrStep(options, "step"),
    );
    return integrateRK4(f as unknown, args.t0, args.y0, args.t1, merged);
  }

  validate(): true | string {
    if (!Number.isInteger(this.maxSteps) || this.maxSteps <= 0) {
      return "maxSteps must be a positive integer";
    }
    if (this.step !== undefined && (!Number.isFinite(this.step) || this.step <= 0)) {
      return "step must be a positive finite number";
    }
    if (this.steps !== undefined && (!Number.isInteger(this.steps) || this.steps <= 0)) {
      return "steps must be a positive integer";
    }
    return true;
  }

  serialize(): string {
    const payload: Record<string, unknown> = { maxSteps: this.maxSteps };
    if (this.step !== undefined) payload.step = this.step;
    if (this.steps !== undefined) payload.steps = this.steps;
    return serializeRecord("RK4Integrator", payload);
  }

  static deserialize(json: unknown): RK4Integrator {
    const record = parseSerialized(json, "RK4Integrator");
    const options: RK4Options = {
      maxSteps: readNumber(record, "maxSteps"),
    };
    const step = record.step;
    if (step !== undefined) {
      options.step = readNumber(record, "step");
    }
    const steps = readOptionalInteger(record, "steps");
    if (steps !== undefined) {
      options.steps = steps;
    }
    const instance = new RK4Integrator(options);
    const validation = instance.validate();
    if (validation !== true) {
      throw new TypeError(`invalid serialized RK4Integrator: ${validation}`);
    }
    return instance;
  }
}

/** Reusable adaptive Dormand-Prince 5(4) integrator. */
export class DormandPrinceIntegrator {
  readonly relativeTolerance: number;
  readonly absoluteTolerance: number;
  readonly maxSteps: number;
  readonly safety: number;
  private readonly _options: DormandPrinceOptions;

  constructor(options: DormandPrinceOptions | number = {}) {
    const raw = assertOptionsObject(optionsOrStep(options, "initialStep"));
    const config = resolveDormandPrinceConfig(raw as DormandPrinceOptions);
    this.relativeTolerance = config.relativeTolerance;
    this.absoluteTolerance = config.absoluteTolerance;
    this.maxSteps = config.maxSteps;
    this.safety = config.safety;
    const stored: DormandPrinceOptions = {
      relativeTolerance: config.relativeTolerance,
      absoluteTolerance: config.absoluteTolerance,
      maxSteps: config.maxSteps,
      safety: config.safety,
      minScale: config.minScale,
      maxScale: config.maxScale,
      maxRejectedSteps: config.maxRejectedSteps,
    };
    if (config.initialStep !== undefined) stored.initialStep = config.initialStep;
    if (config.maxStep !== undefined) stored.maxStep = config.maxStep;
    if (config.minStep !== undefined) stored.minStep = config.minStep;
    this._options = stored;
  }

  static fromOptions(options?: DormandPrinceOptions | number): DormandPrinceIntegrator {
    return new DormandPrinceIntegrator(options);
  }

  integrate(
    f: ScalarODEFunction,
    t0: number,
    y0: number,
    t1: number,
    options?: DormandPrinceOptions | number,
  ): ODEResult;
  integrate(
    f: SystemODEFunction,
    t0: number,
    y0: ArrayLike<number>,
    t1: number,
    options?: DormandPrinceOptions | number,
  ): ODEResult;
  integrate(
    f: ODEFunction,
    t0: number,
    y0: ODEInitialValue,
    t1: number,
    options?: DormandPrinceOptions | number,
  ): ODEResult;
  integrate(
    f: ODEFunction,
    t0: number,
    y0: ODEInitialValue,
    t1: number,
    options?: DormandPrinceOptions | number,
  ): ODEResult {
    const args = normalizeODEArguments(t0, y0, t1);
    const merged: DormandPrinceOptions = {
      ...this._options,
      ...optionsOrStep(options, "initialStep"),
    };
    return integrateDormandPrince(f as unknown, args.t0, args.y0, args.t1, merged);
  }

  validate(): true | string {
    if (!Number.isFinite(this.relativeTolerance) || this.relativeTolerance < 0) {
      return "relativeTolerance must be a non-negative finite number";
    }
    if (!Number.isFinite(this.absoluteTolerance) || this.absoluteTolerance < 0) {
      return "absoluteTolerance must be a non-negative finite number";
    }
    if (!Number.isInteger(this.maxSteps) || this.maxSteps <= 0) {
      return "maxSteps must be a positive integer";
    }
    if (!Number.isFinite(this.safety) || this.safety <= 0) {
      return "safety must be a positive finite number";
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("DormandPrinceIntegrator", {
      ...this._options,
    });
  }

  static deserialize(json: unknown): DormandPrinceIntegrator {
    const record = parseSerialized(json, "DormandPrinceIntegrator");
    const options: DormandPrinceOptions = {
      relativeTolerance: readNumber(record, "relativeTolerance"),
      absoluteTolerance: readNumber(record, "absoluteTolerance"),
      maxSteps: readNumber(record, "maxSteps"),
      safety: readNumber(record, "safety"),
      minScale: readNumber(record, "minScale"),
      maxScale: readNumber(record, "maxScale"),
      maxRejectedSteps: readNumber(record, "maxRejectedSteps"),
    };
    if (record.initialStep !== undefined) {
      options.initialStep = readNumber(record, "initialStep");
    }
    if (record.maxStep !== undefined) {
      options.maxStep = readNumber(record, "maxStep");
    }
    if (record.minStep !== undefined) {
      options.minStep = readNumber(record, "minStep");
    }
    const instance = new DormandPrinceIntegrator(options);
    const validation = instance.validate();
    if (validation !== true) {
      throw new TypeError(`invalid serialized DormandPrinceIntegrator: ${validation}`);
    }
    return instance;
  }
}

/** Reusable implicit Euler integrator using a dense Newton solve per step. */
export class ImplicitEulerIntegrator {
  readonly maxSteps: number;
  readonly step: number | undefined;
  readonly steps: number | undefined;
  readonly newtonTolerance: number;
  readonly newtonMaxIterations: number;
  private readonly _options: ImplicitEulerOptions;

  constructor(options: ImplicitEulerOptions | number = {}) {
    const raw = assertOptionsObject(optionsOrStep(options, "step"));
    const stepRaw = raw.step ?? raw.h;
    const stepsRaw = raw.steps ?? raw.n;
    const step = stepRaw === undefined ? undefined : resolvePositive(stepRaw, "step", 0);
    const steps = stepsRaw === undefined ? undefined : resolvePositiveInteger(stepsRaw, "steps", 1);
    this.maxSteps = resolvePositiveInteger(raw.maxSteps, "maxSteps", 1_000_000);
    this.step = step;
    this.steps = steps;
    this.newtonTolerance = resolveNonNegative(
      raw.newtonTolerance ?? raw.newtonTol,
      "newtonTolerance",
      1e-10,
    );
    this.newtonMaxIterations = resolvePositiveInteger(
      raw.newtonMaxIterations ?? raw.maxNewtonIterations,
      "newtonMaxIterations",
      50,
    );
    this._options = {
      maxSteps: this.maxSteps,
      newtonTolerance: this.newtonTolerance,
      newtonMaxIterations: this.newtonMaxIterations,
    };
    if (step !== undefined) this._options.step = step;
    if (steps !== undefined) this._options.steps = steps;
    if (raw.jacobian !== undefined) {
      if (typeof raw.jacobian !== "function") {
        throw new TypeError("jacobian must be a function");
      }
      this._options.jacobian = raw.jacobian as ImplicitEulerOptions["jacobian"];
    }
  }

  static fromOptions(options?: ImplicitEulerOptions | number): ImplicitEulerIntegrator {
    return new ImplicitEulerIntegrator(options);
  }

  integrate(
    f: ScalarODEFunction,
    t0: number,
    y0: number,
    t1: number,
    options?: ImplicitEulerOptions | number,
  ): ODEResult;
  integrate(
    f: SystemODEFunction,
    t0: number,
    y0: ArrayLike<number>,
    t1: number,
    options?: ImplicitEulerOptions | number,
  ): ODEResult;
  integrate(
    f: ODEFunction,
    t0: number,
    y0: ODEInitialValue,
    t1: number,
    options?: ImplicitEulerOptions | number,
  ): ODEResult;
  integrate(
    f: ODEFunction,
    t0: number,
    y0: ODEInitialValue,
    t1: number,
    options?: ImplicitEulerOptions | number,
  ): ODEResult {
    const args = normalizeODEArguments(t0, y0, t1);
    const merged: ImplicitEulerOptions = mergeFixedOptions(
      this._options,
      optionsOrStep(options, "step"),
    );
    return integrateImplicitEuler(f as unknown, args.t0, args.y0, args.t1, merged);
  }

  validate(): true | string {
    if (!Number.isInteger(this.maxSteps) || this.maxSteps <= 0) {
      return "maxSteps must be a positive integer";
    }
    if (this.step !== undefined && (!Number.isFinite(this.step) || this.step <= 0)) {
      return "step must be a positive finite number";
    }
    if (this.steps !== undefined && (!Number.isInteger(this.steps) || this.steps <= 0)) {
      return "steps must be a positive integer";
    }
    if (!Number.isFinite(this.newtonTolerance) || this.newtonTolerance < 0) {
      return "newtonTolerance must be a non-negative finite number";
    }
    if (!Number.isInteger(this.newtonMaxIterations) || this.newtonMaxIterations <= 0) {
      return "newtonMaxIterations must be a positive integer";
    }
    return true;
  }

  serialize(): string {
    if (this._options.jacobian !== undefined) {
      throw new TypeError("cannot serialize a custom Jacobian callback");
    }
    return serializeRecord("ImplicitEulerIntegrator", {
      maxSteps: this.maxSteps,
      newtonTolerance: this.newtonTolerance,
      newtonMaxIterations: this.newtonMaxIterations,
      ...(this.step !== undefined ? { step: this.step } : {}),
      ...(this.steps !== undefined ? { steps: this.steps } : {}),
    });
  }

  static deserialize(json: unknown): ImplicitEulerIntegrator {
    const record = parseSerialized(json, "ImplicitEulerIntegrator");
    const options: ImplicitEulerOptions = {
      maxSteps: readNumber(record, "maxSteps"),
      newtonTolerance: readNumber(record, "newtonTolerance"),
      newtonMaxIterations: readNumber(record, "newtonMaxIterations"),
    };
    if (record.step !== undefined) {
      options.step = readNumber(record, "step");
    }
    const steps = readOptionalInteger(record, "steps");
    if (steps !== undefined) {
      options.steps = steps;
    }
    const instance = new ImplicitEulerIntegrator(options);
    const validation = instance.validate();
    if (validation !== true) {
      throw new TypeError(`invalid serialized ImplicitEulerIntegrator: ${validation}`);
    }
    return instance;
  }
}

export const RK4 = RK4Integrator;
export const DormandPrince = DormandPrinceIntegrator;
export const ImplicitEuler = ImplicitEulerIntegrator;

/** Fixed-step classical Runge-Kutta order 4 integration. */
export function rk4(
  f: ScalarODEFunction,
  t0: number,
  y0: number,
  t1: number,
  options?: RK4Options | number,
): ODEResult;
export function rk4(
  f: SystemODEFunction,
  t0: number,
  y0: ArrayLike<number>,
  t1: number,
  options?: RK4Options | number,
): ODEResult;
export function rk4(
  f: SystemODEFunction,
  y0: ArrayLike<number>,
  t0: number,
  t1: number,
  options?: RK4Options | number,
): ODEResult;
export function rk4(
  f: ODEFunction,
  t0: number | ArrayLike<number>,
  y0: ODEInitialValue,
  t1: number,
  options?: RK4Options | number,
): ODEResult {
  const args = normalizeODEArguments(t0, y0, t1);
  return new RK4Integrator(options).integrate(f, args.t0, args.y0, args.t1);
}

/** Adaptive Dormand-Prince 5(4) integration. */
export function dormandPrince(
  f: ScalarODEFunction,
  t0: number,
  y0: number,
  t1: number,
  options?: DormandPrinceOptions | number,
): ODEResult;
export function dormandPrince(
  f: SystemODEFunction,
  t0: number,
  y0: ArrayLike<number>,
  t1: number,
  options?: DormandPrinceOptions | number,
): ODEResult;
export function dormandPrince(
  f: SystemODEFunction,
  y0: ArrayLike<number>,
  t0: number,
  t1: number,
  options?: DormandPrinceOptions | number,
): ODEResult;
export function dormandPrince(
  f: ODEFunction,
  t0: number | ArrayLike<number>,
  y0: ODEInitialValue,
  t1: number,
  options?: DormandPrinceOptions | number,
): ODEResult {
  const args = normalizeODEArguments(t0, y0, t1);
  return new DormandPrinceIntegrator(options).integrate(f, args.t0, args.y0, args.t1);
}

/** Fixed-step implicit Euler integration using Newton iteration per step. */
export function implicitEuler(
  f: ScalarODEFunction,
  t0: number,
  y0: number,
  t1: number,
  options?: ImplicitEulerOptions | number,
): ODEResult;
export function implicitEuler(
  f: SystemODEFunction,
  t0: number,
  y0: ArrayLike<number>,
  t1: number,
  options?: ImplicitEulerOptions | number,
): ODEResult;
export function implicitEuler(
  f: SystemODEFunction,
  y0: ArrayLike<number>,
  t0: number,
  t1: number,
  options?: ImplicitEulerOptions | number,
): ODEResult;
export function implicitEuler(
  f: ODEFunction,
  t0: number | ArrayLike<number>,
  y0: ODEInitialValue,
  t1: number,
  options?: ImplicitEulerOptions | number,
): ODEResult {
  const args = normalizeODEArguments(t0, y0, t1);
  return new ImplicitEulerIntegrator(options).integrate(f, args.t0, args.y0, args.t1);
}

export const dopri5 = dormandPrince;
export const dormandPrince54 = dormandPrince;
export const backwardEuler = implicitEuler;
