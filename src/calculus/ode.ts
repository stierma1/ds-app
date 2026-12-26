import {
  parseSerialized,
  readArray,
  readInteger,
  readNumber,
  readOptionalInteger,
  readString,
  serializeRecord,
} from "../core/index.ts";
import { DenseMatrix } from "../numeric/dense.ts";
import { SingularMatrixError } from "../numeric/errors.ts";
import { LUFactorization } from "../numeric/lu.ts";
import { brent } from "../numeric/root-finding.ts";
import {
  DenseOutput,
  dormandPrinceCoefficients,
  hermiteCoefficients,
  truncatePolynomial,
} from "./dense-output.ts";
import {
  EventDetector,
  ODEEventRecord,
  classifyEventCrossing,
  normalizeEvents,
  type ODEEvent,
  type ODEEventDirection,
  type ODEEventCrossingDirection,
} from "./events.ts";
import { StepSizeController, type StepSizeControllerOptions } from "./step-size.ts";
import {
  ButcherTableau,
  bogackiShampineTableau,
  cashKarpTableau,
  dormandPrinceTableau,
  fehlbergTableau,
  forwardEulerTableau,
  heunTableau,
  implicitEulerTableau,
  implicitMidpointTableau,
  midpointTableau,
  resolveTableau,
  rk4Tableau,
  tableauByName,
  trapezoidalTableau,
} from "./tableau.ts";
import {
  assertFiniteNumber,
  assertNonNegativeFinite,
  assertOptionsObject,
  assertPositiveFinite,
  assertPositiveInteger,
  isArrayLike,
  prepareOutput,
  readFiniteArray,
  readOptionalBoolean,
  readOptionalNonNegative,
  readOptionalPositive,
  readOptionalPositiveInteger,
  readSerializedNumbers,
  serializeNumbers,
  type CalculusStatus,
  type ScalarField,
  type VectorField,
} from "./support.ts";

export type ODEState = number | Float64Array;
export type ODEInitialValue = number | ArrayLike<number>;
export type ODEFunction = (
  t: number,
  y: any,
  parameters?: unknown,
) => any;
export type ODEJacobianValue =
  | number
  | ArrayLike<number>
  | ArrayLike<ArrayLike<number>>
  | { readonly rows: number; readonly columns: number; get?: (row: number, column: number) => number; values?: ArrayLike<number>; toArray?: () => ArrayLike<number> };
export type ODEJacobianFunction = (
  t: number,
  y: any,
  parameters?: unknown,
) => ODEJacobianValue;
export type ODETerminationReason =
  | "target"
  | "event"
  | "zeroSpan"
  | "maxIterations"
  | "stagnated"
  | "breakdown";
export type ODEDenseOutputMethod = "auto" | "hermite" | "dormand-prince";

export interface ODEProblemConfig {
  f?: ODEFunction;
  rhs?: ODEFunction;
  ode?: ODEFunction;
  y0?: ODEInitialValue;
  initial?: ODEInitialValue;
  initialState?: ODEInitialValue;
  t0?: number;
  t1?: number;
  start?: number;
  end?: number;
  interval?: readonly [number, number];
  tSpan?: readonly [number, number];
  span?: readonly [number, number];
  t?: readonly [number, number];
  jacobian?: ODEJacobianFunction;
  parameters?: unknown;
  events?: ODEEvent | readonly ODEEvent[];
  name?: string;
}

export interface ODESolverOptions {
  tableau?: ButcherTableau | string;
  method?: ButcherTableau | string;
  methodName?: string;
  butcher?: ButcherTableau | string;
  controller?: StepSizeController | StepSizeControllerOptions;
  stepSizeController?: StepSizeController | StepSizeControllerOptions;
  adaptive?: boolean;
  step?: number;
  h?: number;
  stepSize?: number;
  initialStep?: number;
  h0?: number;
  steps?: number;
  n?: number;
  tolerance?: number;
  relativeTolerance?: number;
  rtol?: number;
  absoluteTolerance?: number;
  atol?: number;
  maxStep?: number;
  minStep?: number;
  maxSteps?: number;
  maxIterations?: number;
  maxRejectedSteps?: number;
  safety?: number;
  minScale?: number;
  maxScale?: number;
  denseOutput?: boolean | string;
  denseOutputMethod?: string;
  events?: ODEEvent | readonly ODEEvent[];
  eventTolerance?: number;
  eventRootTolerance?: number;
  initialEventPolicy?: string | boolean;
  initialTimePolicy?: string | boolean;
  initialEvents?: string | boolean;
  eventAtInitial?: string | boolean;
  newtonTolerance?: number;
  newtonTol?: number;
  newtonMaxIterations?: number;
  maxNewtonIterations?: number;
  jacobian?: ODEJacobianFunction;
  parameters?: unknown;
  [key: string]: unknown;
}

interface ParsedInitialState {
  scalar: boolean;
  dimension: number;
  vector: Float64Array;
}

function parseInitialState(y0: unknown): ParsedInitialState {
  if (typeof y0 === "number") {
    return {
      scalar: true,
      dimension: 1,
      vector: new Float64Array([assertFiniteNumber(y0, "y0")]),
    };
  }
  if (!isArrayLike(y0)) {
    throw new TypeError("y0 must be a number or an array-like of numbers");
  }
  const dimension = y0.length;
  if (!Number.isInteger(dimension) || dimension < 0) {
    throw new TypeError("y0 length must be a non-negative integer");
  }
  const vector = new Float64Array(dimension);
  for (let index = 0; index < dimension; index++) {
    vector[index] = assertFiniteNumber(y0[index], `y0[${index}]`);
  }
  return { scalar: false, dimension, vector };
}

function parseJacobianResult(
  scalar: boolean,
  dimension: number,
  raw: unknown,
  out: Float64Array,
): void {
  const setFromNested = (rows: ArrayLike<unknown>): void => {
    if (rows.length !== dimension) {
      throw new RangeError("jacobian dimensions must match the state dimension");
    }
    for (let row = 0; row < dimension; row++) {
      const line = rows[row];
      if (!isArrayLike(line) || line.length !== dimension) {
        throw new RangeError("jacobian dimensions must match the state dimension");
      }
      for (let column = 0; column < dimension; column++) {
        out[row * dimension + column] = assertFiniteNumber(
          line[column],
          `jacobian[${row}][${column}]`,
        );
      }
    }
  };
  if (scalar && typeof raw === "number") {
    out[0] = assertFiniteNumber(raw, "jacobian");
    return;
  }
  if (
    scalar &&
    isArrayLike(raw) &&
    raw.length === 1 &&
    typeof raw[0] === "number"
  ) {
    out[0] = assertFiniteNumber(raw[0], "jacobian[0]");
    return;
  }
  if (raw !== null && typeof raw === "object" && typeof (raw as { get?: unknown }).get === "function") {
    const matrix = raw as {
      rows?: number;
      columns?: number;
      get: (row: number, column: number) => number;
    };
    if (matrix.rows !== dimension || matrix.columns !== dimension) {
      throw new RangeError("jacobian dimensions must match the state dimension");
    }
    for (let row = 0; row < dimension; row++) {
      for (let column = 0; column < dimension; column++) {
        out[row * dimension + column] = assertFiniteNumber(
          matrix.get(row, column),
          `jacobian[${row}][${column}]`,
        );
      }
    }
    return;
  }
  if (
    raw !== null &&
    typeof raw === "object" &&
    typeof (raw as { rows?: unknown }).rows === "number" &&
    typeof (raw as { columns?: unknown }).columns === "number"
  ) {
    const matrix = raw as {
      rows: number;
      columns: number;
      values?: ArrayLike<number>;
      toArray?: () => ArrayLike<number>;
    };
    if (matrix.rows !== dimension || matrix.columns !== dimension) {
      throw new RangeError("jacobian dimensions must match the state dimension");
    }
    const data =
      typeof matrix.toArray === "function"
        ? matrix.toArray()
        : matrix.values;
    if (!isArrayLike(data) || data.length !== dimension * dimension) {
      throw new TypeError("jacobian must expose row-major twice-dimension entries");
    }
    for (let index = 0; index < dimension * dimension; index++) {
      out[index] = assertFiniteNumber(data[index], `jacobian[${index}]`);
    }
    return;
  }
  if (!isArrayLike(raw)) {
    throw new TypeError("jacobian must be a number, array, or matrix");
  }
  if (raw.length === 0 && dimension === 0) {
    return;
  }
  if (isArrayLike(raw[0])) {
    setFromNested(raw);
    return;
  }
  if (raw.length === dimension * dimension) {
    for (let index = 0; index < dimension * dimension; index++) {
      out[index] = assertFiniteNumber((raw as ArrayLike<number>)[index], `jacobian[${index}]`);
    }
    return;
  }
  if (scalar && raw.length === dimension) {
    setFromNested(raw);
    return;
  }
  throw new RangeError("jacobian dimensions must match the state dimension");
}

function looksLikeProblemConfig(value: unknown): value is ODEProblemConfig {
  return (
    value !== null &&
    typeof value === "object" &&
    !isArrayLike(value) &&
    (typeof (value as { f?: unknown }).f === "function" ||
      typeof (value as { rhs?: unknown }).rhs === "function" ||
      typeof (value as { ode?: unknown }).ode === "function")
  );
}

function looksLikeProblemOptions(value: unknown): value is ODEProblemConfig {
  if (value === null || typeof value !== "object" || isArrayLike(value)) {
    return false;
  }
  const config = value as Record<string, unknown>;
  return (
    config.y0 !== undefined ||
    config.initial !== undefined ||
    config.initialState !== undefined ||
    config.t0 !== undefined ||
    config.t1 !== undefined ||
    config.interval !== undefined ||
    config.tSpan !== undefined ||
    config.span !== undefined
  );
}

/** Initial-value problem for scalar or vector ODEs. */
export class ODEProblem {
  private readonly _f: ODEFunction;
  private readonly _t0: number;
  private readonly _t1: number;
  private readonly _initial: Float64Array;
  private readonly _scalar: boolean;
  private readonly _jacobian: ODEJacobianFunction | undefined;
  private readonly _parameters: unknown;
  private readonly _events: ODEEvent | readonly ODEEvent[] | undefined;
  private readonly _name: string | undefined;

  constructor(config: ODEProblemConfig);
  constructor(f: ScalarField, t0: number, y0: number, t1: number, options?: ODEProblemConfig);
  constructor(f: VectorField, t0: number, y0: ArrayLike<number>, t1: number, options?: ODEProblemConfig);
  constructor(f: ODEFunction, t0: number, y0: ODEInitialValue, t1: number, options?: ODEProblemConfig);
  constructor(
    f: ODEFunction,
    config: ODEProblemConfig,
  );
  constructor(
    f: VectorField,
    y0: ArrayLike<number>,
    t0: number,
    t1: number,
    options?: ODEProblemConfig,
  );
  constructor(
    first: unknown,
    second?: unknown,
    third?: unknown,
    fourth?: unknown,
    fifth?: unknown,
  ) {
    let config: ODEProblemConfig;
    if (looksLikeProblemConfig(first)) {
      config = first;
    } else {
      const f = first;
      if (typeof f !== "function") {
        throw new TypeError("f must be a function");
      }
      if (looksLikeProblemOptions(second)) {
        config = { ...second, f: f as ODEFunction };
      } else if (typeof second === "number") {
        if (typeof fourth !== "number" && fourth !== undefined) {
          throw new TypeError("t1 must be a number");
        }
        const extra =
          fifth !== undefined && fifth !== null && typeof fifth === "object"
            ? (fifth as ODEProblemConfig)
            : {};
        config = {
          ...extra,
          f: f as ODEFunction,
          t0: second,
          y0: third as ODEInitialValue,
          t1: fourth as number,
        };
      } else if (
        isArrayLike(second) &&
        typeof third === "number" &&
        typeof fourth === "number"
      ) {
        const extra =
          fifth !== undefined && fifth !== null && typeof fifth === "object"
            ? (fifth as ODEProblemConfig)
            : {};
        config = {
          ...extra,
          f: f as ODEFunction,
          y0: second,
          t0: third,
          t1: fourth,
        };
      } else {
        throw new TypeError(
          "ODEProblem expects (f, t0, y0, t1, options?) or a configuration object",
        );
      }
    }
    const f = config.f ?? config.rhs ?? config.ode;
    if (typeof f !== "function") {
      throw new TypeError("ODEProblem requires a right-hand side function f(t, y)");
    }
    const interval = config.interval ?? config.tSpan ?? config.span ?? config.t;
    let t0 = config.t0 ?? config.start;
    let t1 = config.t1 ?? config.end;
    if (t0 === undefined && interval !== undefined) {
      t0 = interval[0];
    }
    if (t1 === undefined && interval !== undefined) {
      t1 = interval[1];
    }
    if (t0 === undefined || t1 === undefined) {
      throw new TypeError("ODEProblem requires t0 and t1 (or an interval)");
    }
    const checkedT0 = assertFiniteNumber(t0, "t0");
    const checkedT1 = assertFiniteNumber(t1, "t1");
    const y0 = config.y0 ?? config.initial ?? config.initialState;
    if (y0 === undefined) {
      throw new TypeError("ODEProblem requires an initial state y0");
    }
    const parsed = parseInitialState(y0);
    if (config.jacobian !== undefined && typeof config.jacobian !== "function") {
      throw new TypeError("jacobian must be a function");
    }
    if (config.name !== undefined && (typeof config.name !== "string" || config.name.length === 0)) {
      throw new TypeError("name must be a non-empty string");
    }
    this._f = f as ODEFunction;
    this._t0 = checkedT0;
    this._t1 = checkedT1;
    this._initial = parsed.vector;
    this._scalar = parsed.scalar;
    this._jacobian = config.jacobian;
    this._parameters = config.parameters;
    this._events = config.events;
    this._name = config.name;
  }

  get t0(): number {
    return this._t0;
  }

  get t1(): number {
    return this._t1;
  }

  get interval(): readonly [number, number] {
    return [this._t0, this._t1];
  }

  get tSpan(): readonly [number, number] {
    return [this._t0, this._t1];
  }

  get timespan(): readonly [number, number] {
    return [this._t0, this._t1];
  }

  get span(): number {
    return Math.abs(this._t1 - this._t0);
  }

  get scalar(): boolean {
    return this._scalar;
  }

  get dimension(): number {
    return this._initial.length;
  }

  get y0(): ODEState {
    return this._scalar
      ? (this._initial[0] as number)
      : this._initial.slice();
  }

  get initialState(): Float64Array {
    return this._initial.slice();
  }

  get f(): ODEFunction {
    return this._f;
  }

  get rhs(): ODEFunction {
    return this._f;
  }

  get jacobian(): ODEJacobianFunction | undefined {
    return this._jacobian;
  }

  get parameters(): unknown {
    return this._parameters;
  }

  get events(): ODEEvent | readonly ODEEvent[] | undefined {
    return this._events;
  }

  get name(): string | undefined {
    return this._name;
  }

  /** Internal evaluation without counter management. */
  _evaluateRaw(
    t: number,
    y: Float64Array,
    out: Float64Array,
    parameters: unknown,
  ): void {
    const fn = this._f as (
      t: number,
      y: unknown,
      parameters?: unknown,
    ) => unknown;
    const invoke = (state: unknown): unknown =>
      parameters === undefined ? fn(t, state) : fn(t, state, parameters);
    let result = invoke(this._scalar ? y[0] : y);
    if (this._scalar) {
      const validScalarResult =
        (typeof result === "number" && Number.isFinite(result)) ||
        (isArrayLike(result) &&
          result.length === 1 &&
          typeof result[0] === "number" &&
          Number.isFinite(result[0]));
      if (!validScalarResult) {
        const retry = invoke(new Float64Array(y));
        const retryValid =
          (typeof retry === "number" && Number.isFinite(retry)) ||
          (isArrayLike(retry) &&
            retry.length === 1 &&
            typeof retry[0] === "number" &&
            Number.isFinite(retry[0]));
        if (retryValid) {
          result = retry;
        }
      }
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
      if (result.length !== this._initial.length) {
        throw new RangeError(`f must return a vector of length ${this._initial.length}`);
      }
      for (let index = 0; index < this._initial.length; index++) {
        out[index] = assertFiniteNumber(result[index], `f result[${index}]`);
      }
    }
  }

  _jacobianRaw(
    t: number,
    y: Float64Array,
    out: Float64Array,
    parameters: unknown,
  ): void {
    if (this._jacobian === undefined) {
      throw new TypeError("ODEProblem has no analytic jacobian");
    }
    const state: ODEState = this._scalar ? (y[0] as number) : new Float64Array(y);
    const result =
      parameters === undefined
        ? this._jacobian(t, state)
        : this._jacobian(t, state, parameters);
    parseJacobianResult(this._scalar, this._initial.length, result, out);
  }

  evaluate(t: number, y: number | ArrayLike<number>, out?: Float64Array): ODEState {
    const checkedT = assertFiniteNumber(t, "t");
    let vector: Float64Array;
    if (this._scalar) {
      if (typeof y === "number") {
        vector = new Float64Array([assertFiniteNumber(y, "y")]);
      } else if (isArrayLike(y) && y.length === 1) {
        vector = new Float64Array([assertFiniteNumber(y[0], "y[0]")]);
      } else {
        throw new TypeError("y must be a number for scalar problems");
      }
    } else {
      if (!isArrayLike(y) || y.length !== this._initial.length) {
        throw new RangeError(`y must have length ${this._initial.length}`);
      }
      vector = new Float64Array(this._initial.length);
      for (let index = 0; index < this._initial.length; index++) {
        vector[index] = assertFiniteNumber(y[index], `y[${index}]`);
      }
    }
    if (out !== undefined) {
      if (!(out instanceof Float64Array) || out.length !== this._initial.length) {
        throw new RangeError(`out must be a Float64Array of length ${this._initial.length}`);
      }
    }
    const target = out ?? new Float64Array(this._initial.length);
    this._evaluateRaw(checkedT, vector, target, this._parameters);
    if (out !== undefined) {
      return out;
    }
    return this._scalar ? (target[0] as number) : target;
  }

  derivative(t: number, y: number | ArrayLike<number>, out?: Float64Array): ODEState {
    return this.evaluate(t, y, out);
  }

  jacobianAt(t: number, y: number | ArrayLike<number>): ODEState {
    const checkedT = assertFiniteNumber(t, "t");
    const vector = new Float64Array(this._initial.length);
    if (this._scalar) {
      if (typeof y === "number") {
        vector[0] = assertFiniteNumber(y, "y");
      } else if (isArrayLike(y) && y.length === 1) {
        vector[0] = assertFiniteNumber(y[0], "y[0]");
      } else {
        throw new TypeError("y must be a number for scalar problems");
      }
    } else {
      if (!isArrayLike(y) || y.length !== this._initial.length) {
        throw new RangeError(`y must have length ${this._initial.length}`);
      }
      for (let index = 0; index < this._initial.length; index++) {
        vector[index] = assertFiniteNumber(y[index], `y[${index}]`);
      }
    }
    const matrix = new Float64Array(this._initial.length * this._initial.length);
    if (this._jacobian !== undefined) {
      this._jacobianRaw(checkedT, vector, matrix, this._parameters);
    } else {
      const baseDerivative = new Float64Array(this._initial.length);
      this._evaluateRaw(checkedT, vector, baseDerivative, this._parameters);
      finiteDifferenceJacobian(
        this,
        checkedT,
        vector,
        baseDerivative,
        matrix,
        this._parameters,
        undefined,
      );
    }
    return this._scalar ? (matrix[0] as number) : matrix;
  }

  validate(): true | string {
    if (!Number.isFinite(this._t0) || !Number.isFinite(this._t1)) {
      return "t0 and t1 must be finite";
    }
    if (this._initial.length < 0) {
      return "state dimension must be non-negative";
    }
    for (let index = 0; index < this._initial.length; index++) {
      if (!Number.isFinite(this._initial[index])) {
        return `y0[${index}] must be finite`;
      }
    }
    if (typeof this._f !== "function") {
      return "f must be a function";
    }
    return true;
  }

  serialize(): string {
    throw new TypeError("ODEProblem contains callbacks and cannot be serialized");
  }
}

function finiteDifferenceJacobian(
  problem: ODEProblem,
  t: number,
  y: Float64Array,
  baseDerivative: Float64Array,
  out: Float64Array,
  parameters: unknown,
  evaluate: ((t: number, y: Float64Array, out: Float64Array) => void) | undefined,
): void {
  const n = y.length;
  if (n === 0) {
    return;
  }
  const perturbed = new Float64Array(y);
  const probe = new Float64Array(n);
  const delta = Math.sqrt(Number.EPSILON);
  const evalF = evaluate ?? ((time, state, target) =>
    problem._evaluateRaw(time, state, target, parameters));
  for (let column = 0; column < n; column++) {
    const original = y[column] as number;
    const step = delta * Math.max(1, Math.abs(original));
    perturbation: {
      perturbed[column] = original + step;
      if (perturbed[column] === original) {
        perturbed[column] = original + step * 2;
      }
      if (perturbed[column] === original) {
        break perturbation;
      }
      evalF(t, perturbed, probe);
      for (let row = 0; row < n; row++) {
        out[row * n + column] =
          ((probe[row] as number) - (baseDerivative[row] as number)) /
          ((perturbed[column] as number) - original);
      }
      perturbed[column] = original;
    }
  }
}

interface EvalContext {
  problem: ODEProblem;
  parameters: unknown;
  jacobianOverride: ODEJacobianFunction | undefined;
  evaluations: number;
  eventEvaluations: number;
  newtonIterations: number;
}

function evaluateField(
  context: EvalContext,
  t: number,
  y: Float64Array,
  out: Float64Array,
): void {
  context.problem._evaluateRaw(t, y, out, context.parameters);
  context.evaluations++;
}

function evaluateEvent(
  context: EvalContext,
  detector: EventDetector,
  t: number,
  y: Float64Array,
): number {
  context.eventEvaluations++;
  if (!context.problem.scalar) {
    return detector.evaluate(t, y, context.parameters);
  }
  try {
    return detector.evaluate(t, y[0] as number, context.parameters);
  } catch (firstError) {
    try {
      return detector.evaluate(t, new Float64Array(y), context.parameters);
    } catch {
      throw firstError;
    }
  }
}

function evaluateJacobian(
  context: EvalContext,
  t: number,
  y: Float64Array,
  baseDerivative: Float64Array,
  out: Float64Array,
): void {
  const problem = context.problem;
  const n = problem.dimension;
  const analytic = context.jacobianOverride ?? problem.jacobian;
  if (analytic !== undefined) {
    const state: ODEState = problem.scalar ? (y[0] as number) : new Float64Array(y);
    const result =
      context.parameters === undefined
        ? analytic(t, state)
        : analytic(t, state, context.parameters);
    parseJacobianResult(problem.scalar, n, result, out);
    return;
  }
  const evalF = (time: number, state: Float64Array, target: Float64Array): void => {
    evaluateField(context, time, state, target);
  };
  finiteDifferenceJacobian(
    problem,
    t,
    y,
    baseDerivative,
    out,
    context.parameters,
    evalF,
  );
}

function weightedRmsNorm(
  y: Float64Array,
  yNext: Float64Array,
  error: Float64Array,
  atol: number,
  rtol: number,
): number {
  const dimension = y.length;
  if (dimension === 0) {
    return 0;
  }
  let sum = 0;
  for (let index = 0; index < dimension; index++) {
    const scale =
      atol +
      rtol *
        Math.max(Math.abs(y[index] as number), Math.abs(yNext[index] as number));
    const ratio =
      (error[index] as number) / (scale > 0 ? scale : Number.MIN_VALUE);
    sum += ratio * ratio;
  }
  return Math.sqrt(sum / dimension);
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

function checkFiniteVector(values: Float64Array, label: string): void {
  for (let index = 0; index < values.length; index++) {
    if (!Number.isFinite(values[index])) {
      throw new TypeError(`${label} produced a non-finite state`);
    }
  }
}

function lastStageIsEndpoint(tableau: ButcherTableau): boolean {
  const fields = tableau.internalFields();
  const stages = fields.b.length;
  if (stages === 0) {
    return false;
  }
  const last = stages - 1;
  if (!fields.explicit) {
    return false;
  }
  if (Math.abs((fields.c[last] as number) - 1) > 1e-12) {
    return false;
  }
  for (let column = 0; column < stages; column++) {
    const a = (fields.a[last] as Float64Array)[column] as number;
    const b = fields.b[column] as number;
    if (Math.abs(a - b) > 1e-11) {
      return false;
    }
  }
  return true;
}

function firstStageIsStart(tableau: ButcherTableau): boolean {
  const fields = tableau.internalFields();
  const stages = fields.b.length;
  if (stages === 0) {
    return false;
  }
  if (Math.abs(fields.c[0] as number) > 1e-13) {
    return false;
  }
  const row = fields.a[0] as Float64Array;
  for (let column = 0; column < stages; column++) {
    if (Math.abs(row[column] as number) > 1e-13) {
      return false;
    }
  }
  return true;
}

interface SegmentRecord {
  t0: number;
  t1: number;
  y0: Float64Array;
  y1: Float64Array;
  dt: number;
  kind: "hermite" | "dormand-prince";
  degree: number;
  coefficients?: Float64Array;
  startSlope?: Float64Array;
  endSlope?: Float64Array;
  stages?: Float64Array[];
}

function buildSegmentCoefficientsIfReady(segment: SegmentRecord): void {
  if (segment.coefficients !== undefined) {
    return;
  }
  if (segment.kind === "dormand-prince") {
    if (segment.stages === undefined) {
      throw new Error("Dormand-Prince segment missing stages");
    }
    segment.coefficients = dormandPrinceCoefficients(
      segment.y0,
      segment.stages,
      segment.dt,
    );
    segment.degree = 4;
    return;
  }
  if (segment.startSlope !== undefined && segment.endSlope !== undefined) {
    segment.coefficients = hermiteCoefficients(
      segment.y0,
      segment.y1,
      segment.startSlope,
      segment.endSlope,
      segment.dt,
    );
    segment.degree = 3;
  }
}

function evaluateSegmentState(
  coefficients: Float64Array,
  degree: number,
  dimension: number,
  s: number,
  out: Float64Array,
): void {
  for (let index = 0; index < dimension; index++) {
    let value = coefficients[degree * dimension + index] as number;
    for (let power = degree - 1; power >= 0; power--) {
      value = value * s + (coefficients[power * dimension + index] as number);
    }
    out[index] = value;
  }
}

function parseInitialEventPolicy(value: unknown): "ignore" | "record" | "terminal" {
  if (value === undefined) {
    return "ignore";
  }
  if (typeof value === "boolean") {
    return value ? "record" : "ignore";
  }
  if (typeof value !== "string") {
    throw new TypeError("initial event policy must be a string or boolean");
  }
  const key = value.toLowerCase().replace(/[^a-z]/g, "");
  if (key === "ignore" || key === "skip" || key === "none" || key === "off") {
    return "ignore";
  }
  if (key === "record" || key === "report" || key === "log" || key === "on" || key === "recordonly") {
    return "record";
  }
  if (key === "terminal" || key === "stop" || key === "terminate") {
    return "terminal";
  }
  throw new TypeError(`unknown initial event policy: ${value}`);
}

function parseDenseOutputMethod(
  raw: Record<string, unknown>,
): ODEDenseOutputMethod {
  let value = raw.denseOutputMethod;
  if (value === undefined && typeof raw.denseOutput === "string") {
    value = raw.denseOutput;
  }
  if (value === undefined) {
    return "auto";
  }
  if (typeof value !== "string") {
    throw new TypeError("denseOutputMethod must be a string");
  }
  const key = value.toLowerCase().replace(/[^a-z0-9]/g, "");
  if (key === "auto" || key === "default") {
    return "auto";
  }
  if (key === "hermite" || key === "cubic" || key === "cubichermite") {
    return "hermite";
  }
  if (
    key === "dormandprince" ||
    key === "dormandprince54" ||
    key === "dopri5" ||
    key === "quartic" ||
    key === "rk45"
  ) {
    return "dormand-prince";
  }
  throw new TypeError(`unknown dense output method: ${value}`);
}

function controllerConfigurationFrom(
  controller: StepSizeController,
): StepSizeControllerOptions {
  const options: StepSizeControllerOptions = {
    safety: controller.safety,
    minScale: controller.minScale,
    maxScale: controller.maxScale,
    mode: controller.mode,
    alpha: controller.alpha,
    beta: controller.beta,
    gamma: controller.gamma,
    order: controller.order,
  };
  if (controller.minStep !== undefined) options.minStep = controller.minStep;
  if (controller.maxStep !== undefined) options.maxStep = controller.maxStep;
  return options;
}

function controllerTopLevelOptions(
  raw: Record<string, unknown>,
): StepSizeControllerOptions {
  const options: StepSizeControllerOptions = {};
  if (raw.safety !== undefined) options.safety = raw.safety as number;
  if (raw.minScale !== undefined) options.minScale = raw.minScale as number;
  if (raw.maxScale !== undefined) options.maxScale = raw.maxScale as number;
  if (raw.minStep !== undefined) options.minStep = raw.minStep as number;
  if (raw.maxStep !== undefined) options.maxStep = raw.maxStep as number;
  if (raw.controllerMode !== undefined) options.mode = raw.controllerMode as StepSizeControllerOptions["mode"];
  if (raw.alpha !== undefined) options.alpha = raw.alpha as number;
  if (raw.beta !== undefined) options.beta = raw.beta as number;
  if (raw.gamma !== undefined) options.gamma = raw.gamma as number;
  return options;
}

function hasControllerTopLevelOptions(raw: Record<string, unknown>): boolean {
  return (
    raw.safety !== undefined ||
    raw.minScale !== undefined ||
    raw.maxScale !== undefined ||
    raw.minStep !== undefined ||
    raw.maxStep !== undefined ||
    raw.controllerMode !== undefined ||
    raw.alpha !== undefined ||
    raw.beta !== undefined ||
    raw.gamma !== undefined
  );
}

function resolveController(
  baseRaw: Record<string, unknown>,
  callRaw: Record<string, unknown>,
  defaultController: StepSizeController,
): StepSizeController {
  const callController = callRaw.controller ?? callRaw.stepSizeController;
  if (callController instanceof StepSizeController) {
    callController.reset();
    return callController;
  }
  const baseController = baseRaw.controller ?? baseRaw.stepSizeController;
  if (
    callController === undefined &&
    !hasControllerTopLevelOptions(callRaw) &&
    baseController instanceof StepSizeController
  ) {
    baseController.reset();
    return baseController;
  }
  if (
    callController === undefined &&
    !hasControllerTopLevelOptions(callRaw) &&
    !hasControllerTopLevelOptions(baseRaw) &&
    baseController === undefined
  ) {
    defaultController.reset();
    return defaultController;
  }
  const options: StepSizeControllerOptions = {
    ...controllerConfigurationFrom(defaultController),
  };
  if (baseController !== undefined && !(baseController instanceof StepSizeController)) {
    Object.assign(options, assertOptionsObject(baseController, "controller"));
  }
  if (callController !== undefined && !(callController instanceof StepSizeController)) {
    Object.assign(options, assertOptionsObject(callController, "controller"));
  }
  Object.assign(options, controllerTopLevelOptions(baseRaw));
  Object.assign(options, controllerTopLevelOptions(callRaw));
  if (callRaw.controller === undefined && callRaw.stepSizeController === undefined) {
    // defaultController was built from constructor options; top-level call
    // overrides are already merged above.
  }
  const controller = new StepSizeController(options);
  controller.reset();
  return controller;
}

interface ResolvedSolverConfig {
  tableau: ButcherTableau;
  adaptive: boolean;
  fixedStep: number;
  totalSteps: number;
  initialStep: number;
  maxStep: number;
  minStep: number;
  maxSteps: number;
  maxRejectedSteps: number;
  rtol: number;
  atol: number;
  controller: StepSizeController;
  exponentOrder: number;
  denseOutputMethod: ODEDenseOutputMethod;
  events: EventDetector[];
  eventTolerance: number;
  eventRootTolerance: number;
  initialEventPolicy: "ignore" | "record" | "terminal";
  newtonTolerance: number;
  newtonMaxIterations: number;
  parameters: unknown;
  jacobianOverride: ODEJacobianFunction | undefined;
  implicit: boolean;
}

function resolveSolverConfig(
  baseRaw: Record<string, unknown>,
  callRaw: Record<string, unknown>,
  problem: ODEProblem,
  implicit: boolean,
  defaultController: StepSizeController,
  defaultTableau: ButcherTableau,
): ResolvedSolverConfig {
  const raw: Record<string, unknown> = { ...baseRaw, ...callRaw };
  const callTableau =
    callRaw.tableau ?? callRaw.butcher ?? callRaw.method ?? callRaw.methodName;
  const tableauValue =
    callTableau !== undefined
      ? callTableau
      : baseRaw.tableau ?? baseRaw.butcher ?? baseRaw.method ?? baseRaw.methodName;
  let tableau: ButcherTableau;
  if (tableauValue === undefined) {
    tableau = defaultTableau;
  } else {
    tableau = resolveTableau(tableauValue, defaultTableau);
  }
  if (implicit && tableau.explicit) {
    throw new TypeError(
      "ImplicitRungeKutta requires an implicit Butcher tableau",
    );
  }
  if (!implicit && tableau.implicit) {
    throw new TypeError(
      "RungeKuttaIntegrator requires an explicit Butcher tableau; use ImplicitRungeKutta",
    );
  }
  const t0 = problem.t0;
  const t1 = problem.t1;
  const span = Math.abs(t1 - t0);
  const hasEmbedded = tableau.embedded;
  let adaptive: boolean;
  if (raw.adaptive !== undefined) {
    adaptive = readOptionalBoolean(raw.adaptive, "adaptive", hasEmbedded);
  } else if (raw.steps !== undefined || raw.n !== undefined) {
    adaptive = false;
  } else {
    adaptive = hasEmbedded;
  }
  if (adaptive && !hasEmbedded) {
    throw new RangeError(
      "adaptive integration requires a tableau with embedded weights bHat",
    );
  }
  let fixedStep = span / 100;
  let totalSteps = 100;
  let initialStep = span / 10;
  let minStep = Number.EPSILON * Math.max(1, Math.abs(t0), Math.abs(t1)) * 16;
  let maxStep = span;
  let maxSteps: number;
  let maxRejectedSteps = 10_000;
  let rtol = 1e-8;
  let atol = 1e-10;
  const stepsValue = raw.steps ?? raw.n;
  const fixedStepValue = raw.step ?? raw.h ?? raw.stepSize;
  const initialStepValue =
    raw.initialStep ?? raw.h0 ?? raw.step ?? raw.h ?? raw.stepSize;
  if (adaptive) {
    maxSteps = readOptionalPositiveInteger(
      raw.maxSteps ?? raw.maxIterations,
      "maxSteps",
      100_000,
    );
    maxRejectedSteps = readOptionalPositiveInteger(
      raw.maxRejectedSteps,
      "maxRejectedSteps",
      10_000,
    );
    rtol = readOptionalNonNegative(
      raw.relativeTolerance ?? raw.rtol ?? raw.tolerance,
      "relativeTolerance",
      1e-8,
    );
    atol = readOptionalNonNegative(
      raw.absoluteTolerance ?? raw.atol ?? raw.tolerance,
      "absoluteTolerance",
      1e-10,
    );
    initialStep = readOptionalPositive(initialStepValue, "initialStep", span / 10);
    const configuredMax = readOptionalPositive(raw.maxStep, "maxStep", span);
    maxStep = Math.min(configuredMax, span > 0 ? span : configuredMax);
    minStep = readOptionalPositive(raw.minStep, "minStep", minStep);
    if (minStep > maxStep) {
      throw new RangeError("minStep must not exceed maxStep");
    }
    if (maxStep <= 0 && span > 0) {
      throw new RangeError("maxStep must be positive");
    }
  } else {
    maxSteps = readOptionalPositiveInteger(
      raw.maxSteps ?? raw.maxIterations,
      "maxSteps",
      1_000_000,
    );
    if (stepsValue !== undefined) {
      const steps = readOptionalPositiveInteger(stepsValue, "steps", 100);
      totalSteps = steps;
      fixedStep = span / steps;
    } else if (fixedStepValue !== undefined) {
      const step = readOptionalPositive(fixedStepValue, "step", span / 100);
      const ratio = span / step;
      totalSteps = Math.max(1, Math.ceil(ratio - 1e-12 * Math.max(1, ratio)));
      fixedStep = step;
    }
    minStep = Number.EPSILON * Math.max(1, Math.abs(t0), Math.abs(t1)) * 16;
    maxStep = span;
  }
  const controller = resolveController(baseRaw, callRaw, defaultController);
  const exponentOrder =
    tableau.embeddedOrder !== undefined
      ? tableau.embeddedOrder + 1
      : Math.max(1, tableau.order);
  let denseOutputMethod = parseDenseOutputMethod(raw);
  const normalizedName = tableau.name.toLowerCase().replace(/[^a-z0-9]/g, "");
  const autoDp =
    tableau.denseOutput === "dormand-prince" ||
    normalizedName.includes("dormandprince") ||
    normalizedName.includes("dopri5") ||
    normalizedName.includes("rk45");
  if (denseOutputMethod === "auto") {
    denseOutputMethod = autoDp ? "dormand-prince" : "hermite";
  }
  if (denseOutputMethod === "dormand-prince" && (tableau.stages !== 7 || tableau.implicit)) {
    if (!autoDp) {
      throw new RangeError(
        "Dormand-Prince dense output requires the 7-stage explicit Dormand-Prince tableau",
      );
    }
    denseOutputMethod = "hermite";
  }
  const eventInput =
    raw.events !== undefined ? raw.events : problem.events;
  const events = normalizeEvents(eventInput as ODEEvent | readonly ODEEvent[] | undefined);
  for (const detector of events) {
    const validation = detector.validate();
    if (validation !== true) {
      throw new TypeError(`invalid event detector: ${validation}`);
    }
  }
  const eventTolerance = readOptionalNonNegative(
    raw.eventTolerance,
    "eventTolerance",
    1e-12,
  );
  const eventRootTolerance = readOptionalNonNegative(
    raw.eventRootTolerance ?? raw.eventTolerance,
    "eventRootTolerance",
    1e-12,
  );
  const initialEventPolicy = parseInitialEventPolicy(
    raw.initialEventPolicy ??
      raw.initialTimePolicy ??
      raw.initialEvents ??
      raw.eventAtInitial,
  );
  const newtonTolerance = readOptionalNonNegative(
    raw.newtonTolerance ?? raw.newtonTol,
    "newtonTolerance",
    1e-10,
  );
  const newtonMaxIterations = readOptionalPositiveInteger(
    raw.newtonMaxIterations ?? raw.maxNewtonIterations,
    "newtonMaxIterations",
    50,
  );
  const jacobianRaw = raw.jacobian;
  if (jacobianRaw !== undefined && typeof jacobianRaw !== "function") {
    throw new TypeError("jacobian must be a function");
  }
  const jacobianOverride = jacobianRaw as ODEJacobianFunction | undefined;
  const parameters =
    raw.parameters !== undefined ? raw.parameters : problem.parameters;
  return {
    tableau,
    adaptive,
    fixedStep,
    totalSteps,
    initialStep,
    maxStep,
    minStep,
    maxSteps,
    maxRejectedSteps,
    rtol,
    atol,
    controller,
    exponentOrder,
    denseOutputMethod,
    events,
    eventTolerance,
    eventRootTolerance,
    initialEventPolicy,
    newtonTolerance,
    newtonMaxIterations,
    parameters,
    jacobianOverride,
    implicit,
  };
}

interface AttemptResult {
  yNext: Float64Array;
  error: Float64Array | undefined;
  stages: Float64Array[];
}

interface ExplicitWorkspace {
  stages: Float64Array[];
  yNext: Float64Array;
  error: Float64Array;
  scratch: Float64Array;
}

function createExplicitWorkspace(
  tableau: ButcherTableau,
  dimension: number,
): ExplicitWorkspace {
  const stages: Float64Array[] = [];
  for (let index = 0; index < tableau.stages; index++) {
    stages.push(new Float64Array(dimension));
  }
  return {
    stages,
    yNext: new Float64Array(dimension),
    error: new Float64Array(dimension),
    scratch: new Float64Array(dimension),
  };
}

function attemptExplicit(
  tableau: ButcherTableau,
  context: EvalContext,
  t: number,
  y: Float64Array,
  dt: number,
  workspace: ExplicitWorkspace,
): AttemptResult {
  const fields = tableau.internalFields();
  const dimension = y.length;
  const stageCount = fields.b.length;
  for (let stage = 0; stage < stageCount; stage++) {
    const row = fields.a[stage] as Float64Array;
    let stageState: Float64Array;
    if (stage === 0 && firstStageIsStart(tableau)) {
      stageState = y;
    } else {
      for (let index = 0; index < dimension; index++) {
        let sum = y[index] as number;
        for (let previous = 0; previous < stage; previous++) {
          const coefficient = row[previous] as number;
          if (coefficient !== 0) {
            sum += dt * coefficient * ((workspace.stages[previous] as Float64Array)[index] as number);
          }
        }
        workspace.scratch[index] = sum;
      }
      stageState = workspace.scratch;
    }
    evaluateField(
      context,
      t + dt * (fields.c[stage] as number),
      stageState,
      workspace.stages[stage] as Float64Array,
    );
  }
  for (let index = 0; index < dimension; index++) {
    let sum = y[index] as number;
    for (let stage = 0; stage < stageCount; stage++) {
      sum +=
        dt *
        (fields.b[stage] as number) *
        ((workspace.stages[stage] as Float64Array)[index] as number);
    }
    if (!Number.isFinite(sum)) {
      throw new TypeError("Runge-Kutta produced a non-finite state");
    }
    workspace.yNext[index] = sum;
  }
  let error: Float64Array | undefined;
  if (fields.bHat !== undefined) {
    for (let index = 0; index < dimension; index++) {
      let sum = 0;
      for (let stage = 0; stage < stageCount; stage++) {
        sum +=
          dt *
          (((fields.b[stage] as number) -
            (fields.bHat[stage] as number)) *
            ((workspace.stages[stage] as Float64Array)[index] as number));
      }
      workspace.error[index] = sum;
    }
    error = workspace.error;
  }
  return { yNext: workspace.yNext, error, stages: workspace.stages };
}

interface ImplicitWorkspace {
  stageStates: Float64Array[];
  stages: Float64Array[];
  yNext: Float64Array;
  error: Float64Array;
  residual: Float64Array;
  matrix: Float64Array;
  rhs: Float64Array;
  stageJacobians: Float64Array[];
  probe: Float64Array;
}

function createImplicitWorkspace(
  tableau: ButcherTableau,
  dimension: number,
): ImplicitWorkspace {
  const stageCount = tableau.stages;
  const stageStates: Float64Array[] = [];
  const stages: Float64Array[] = [];
  const stageJacobians: Float64Array[] = [];
  for (let index = 0; index < stageCount; index++) {
    stageStates.push(new Float64Array(dimension));
    stages.push(new Float64Array(dimension));
    stageJacobians.push(new Float64Array(dimension * dimension));
  }
  const size = stageCount * dimension;
  return {
    stageStates,
    stages,
    yNext: new Float64Array(dimension),
    error: new Float64Array(dimension),
    residual: new Float64Array(size),
    matrix: new Float64Array(size * size),
    rhs: new Float64Array(size),
    stageJacobians,
    probe: new Float64Array(dimension),
  };
}

function attemptImplicit(
  tableau: ButcherTableau,
  context: EvalContext,
  t: number,
  y: Float64Array,
  dt: number,
  workspace: ImplicitWorkspace,
  newtonTolerance: number,
  newtonMaxIterations: number,
): AttemptResult | null {
  const fields = tableau.internalFields();
  const dimension = y.length;
  const stageCount = fields.b.length;
  const size = stageCount * dimension;
  if (size === 0) {
    return { yNext: new Float64Array(0), error: undefined, stages: workspace.stages };
  }
  for (let stage = 0; stage < stageCount; stage++) {
    (workspace.stageStates[stage] as Float64Array).set(y);
  }
  let converged = false;
  for (let iteration = 0; iteration <= newtonMaxIterations; iteration++) {
    for (let stage = 0; stage < stageCount; stage++) {
      const stageState = workspace.stageStates[stage] as Float64Array;
      evaluateField(
        context,
        t + dt * (fields.c[stage] as number),
        stageState,
        workspace.stages[stage] as Float64Array,
      );
    }
    let residualNorm = 0;
    let stateScale = Math.max(1, maxAbsVector(y));
    for (let stage = 0; stage < stageCount; stage++) {
      const stageState = workspace.stageStates[stage] as Float64Array;
      stateScale = Math.max(stateScale, maxAbsVector(stageState));
      const row = fields.a[stage] as Float64Array;
      for (let index = 0; index < dimension; index++) {
        let sum = 0;
        for (let column = 0; column < stageCount; column++) {
          const coefficient = row[column] as number;
          if (coefficient !== 0) {
            sum +=
              coefficient *
              ((workspace.stages[column] as Float64Array)[index] as number);
          }
        }
        const residual =
          (stageState[index] as number) -
          (y[index] as number) -
          dt * sum;
        workspace.residual[stage * dimension + index] = residual;
        const magnitude = Math.abs(residual);
        if (magnitude > residualNorm) {
          residualNorm = magnitude;
        }
      }
    }
    if (residualNorm <= newtonTolerance * stateScale) {
      converged = true;
      break;
    }
    if (iteration === newtonMaxIterations) {
      break;
    }
    for (let stage = 0; stage < stageCount; stage++) {
      const stageState = workspace.stageStates[stage] as Float64Array;
      evaluateJacobian(
        context,
        t + dt * (fields.c[stage] as number),
        stageState,
        workspace.stages[stage] as Float64Array,
        workspace.stageJacobians[stage] as Float64Array,
      );
    }
    workspace.matrix.fill(0);
    for (let stageRow = 0; stageRow < stageCount; stageRow++) {
      const row = fields.a[stageRow] as Float64Array;
      for (let stageColumn = 0; stageColumn < stageCount; stageColumn++) {
        const coefficient = (row[stageColumn] as number) * dt;
        for (let rowIndex = 0; rowIndex < dimension; rowIndex++) {
          for (let columnIndex = 0; columnIndex < dimension; columnIndex++) {
            const matrixRow = stageRow * dimension + rowIndex;
            const matrixColumn = stageColumn * dimension + columnIndex;
            let value =
              stageRow === stageColumn && rowIndex === columnIndex ? 1 : 0;
            if (coefficient !== 0) {
              value -=
                coefficient *
                ((workspace.stageJacobians[stageColumn] as Float64Array)[
                  rowIndex * dimension + columnIndex
                ] as number);
            }
            workspace.matrix[matrixRow * size + matrixColumn] = value;
          }
        }
      }
    }
    for (let index = 0; index < size; index++) {
      workspace.rhs[index] = -(workspace.residual[index] as number);
    }
    let delta: Float64Array;
    try {
      const factor = new LUFactorization(
        new DenseMatrix(size, size, workspace.matrix),
      );
      delta = factor.solve(workspace.rhs);
    } catch (error) {
      if (error instanceof SingularMatrixError) {
        return null;
      }
      throw error;
    }
    for (let stage = 0; stage < stageCount; stage++) {
      const stageState = workspace.stageStates[stage] as Float64Array;
      for (let index = 0; index < dimension; index++) {
        const updated =
          (stageState[index] as number) +
          (delta[stage * dimension + index] as number);
        if (!Number.isFinite(updated)) {
          throw new TypeError("implicit Runge-Kutta produced a non-finite state");
        }
        stageState[index] = updated;
      }
    }
    context.newtonIterations++;
  }
  if (!converged) {
    return null;
  }
  for (let index = 0; index < dimension; index++) {
    let sum = y[index] as number;
    for (let stage = 0; stage < stageCount; stage++) {
      sum +=
        dt *
        (fields.b[stage] as number) *
        ((workspace.stages[stage] as Float64Array)[index] as number);
    }
    if (!Number.isFinite(sum)) {
      throw new TypeError("implicit Runge-Kutta produced a non-finite state");
    }
    workspace.yNext[index] = sum;
  }
  let error: Float64Array | undefined;
  if (fields.bHat !== undefined) {
    for (let index = 0; index < dimension; index++) {
      let sum = 0;
      for (let stage = 0; stage < stageCount; stage++) {
        sum +=
          dt *
          ((fields.b[stage] as number) - (fields.bHat[stage] as number)) *
          ((workspace.stages[stage] as Float64Array)[index] as number);
      }
      workspace.error[index] = sum;
    }
    error = workspace.error;
  }
  return { yNext: workspace.yNext, error, stages: workspace.stages };
}

interface Detection {
  detector: EventDetector;
  detectorIndex: number;
  sRoot: number;
  t: number;
  y: Float64Array;
  g: number;
  direction: ODEEventCrossingDirection;
}

function recordEvent(
  detection: Detection,
  record: boolean,
): ODEEventRecord | null {
  if (!record) {
    return null;
  }
  const detector = detection.detector;
  return new ODEEventRecord({
    t: detection.t,
    y: detection.y,
    name: detector.name,
    id: detector.id,
    index: detection.detectorIndex,
    direction: detection.direction,
    policy: detector.direction,
    terminal: detector.terminal,
    residual: Math.abs(detection.g),
    g: detection.g,
  });
}

/**
 * Solved ODE trajectory with dense output, event history, validation, and
 * serialization. Callbacks are not stored; `continue` is unavailable on a
 * deserialized solution.
 */
export class ODESolution {
  private readonly _times: Float64Array;
  private readonly _states: Float64Array[];
  private readonly _status: CalculusStatus;
  private readonly _acceptedSteps: number;
  private readonly _rejectedSteps: number;
  private readonly _evaluations: number;
  private readonly _eventEvaluations: number;
  private readonly _newtonIterations: number;
  private readonly _scalar: boolean;
  private readonly _dimension: number;
  private readonly _events: ODEEventRecord[];
  private readonly _denseOutput: DenseOutput;
  private readonly _problem: ODEProblem | undefined;
  private readonly _terminationReason: ODETerminationReason;
  private readonly _tableauName: string | undefined;
  private readonly _order: number | undefined;
  private readonly _denseOutputMethod: ODEDenseOutputMethod | undefined;
  private readonly _lastError: number;
  private readonly _tableau: ButcherTableau | undefined;

  constructor(init: {
    times: Float64Array;
    states: Float64Array[];
    status: CalculusStatus;
    acceptedSteps: number;
    rejectedSteps: number;
    evaluations: number;
    eventEvaluations?: number;
    newtonIterations?: number;
    scalar: boolean;
    dimension: number;
    events: ODEEventRecord[];
    denseOutput: DenseOutput;
    problem?: ODEProblem;
    terminationReason?: ODETerminationReason;
    tableauName?: string;
    order?: number;
    denseOutputMethod?: ODEDenseOutputMethod;
    lastError?: number;
    tableau?: ButcherTableau;
  }) {
    this._times = init.times.slice();
    this._states = init.states.map((state) => state.slice());
    this._status = init.status;
    this._acceptedSteps = init.acceptedSteps;
    this._rejectedSteps = init.rejectedSteps;
    this._evaluations = init.evaluations;
    this._eventEvaluations = init.eventEvaluations ?? 0;
    this._newtonIterations = init.newtonIterations ?? 0;
    this._scalar = init.scalar;
    this._dimension = init.dimension;
    this._events = init.events.map(
      (event) =>
        new ODEEventRecord({
          t: event.t,
          y: event.y,
          name: event.name,
          id: event.id,
          index: event.index,
          direction: event.direction,
          policy: event.policy,
          terminal: event.terminal,
          residual: event.residual,
          g: event.g,
        }),
    );
    this._denseOutput = init.denseOutput;
    this._problem = init.problem;
    this._terminationReason = init.terminationReason ?? "target";
    this._tableauName = init.tableauName;
    this._order = init.order;
    this._denseOutputMethod = init.denseOutputMethod;
    this._lastError = init.lastError ?? 0;
    this._tableau = init.tableau;
  }

  get times(): Float64Array {
    return this._times.slice();
  }

  get states(): Float64Array[] {
    return this._states.map((state) => state.slice());
  }

  get t(): number {
    return this._times[this._times.length - 1] as number;
  }

  get time(): number {
    return this.t;
  }

  get y(): ODEState {
    const finalState = this._states[this._states.length - 1] as Float64Array;
    return this._scalar ? (finalState[0] as number) : finalState.slice();
  }

  get state(): Float64Array {
    return (this._states[this._states.length - 1] as Float64Array).slice();
  }

  get status(): CalculusStatus {
    return this._status;
  }

  get converged(): boolean {
    return this._status === "converged";
  }

  get steps(): number {
    return this._acceptedSteps;
  }

  get acceptedSteps(): number {
    return this._acceptedSteps;
  }

  get rejectedSteps(): number {
    return this._rejectedSteps;
  }

  get iterations(): number {
    return this._acceptedSteps;
  }

  get evaluations(): number {
    return this._evaluations;
  }

  get eventEvaluations(): number {
    return this._eventEvaluations;
  }

  get newtonIterations(): number {
    return this._newtonIterations;
  }

  get scalar(): boolean {
    return this._scalar;
  }

  get dimension(): number {
    return this._dimension;
  }

  get eventRecords(): readonly ODEEventRecord[] {
    return this.events;
  }

  get events(): readonly ODEEventRecord[] {
    return this._events.map(
      (event) =>
        new ODEEventRecord({
          t: event.t,
          y: event.y,
          name: event.name,
          id: event.id,
          index: event.index,
          direction: event.direction,
          policy: event.policy,
          terminal: event.terminal,
          residual: event.residual,
          g: event.g,
        }),
    );
  }

  get denseOutput(): DenseOutput {
    return this._denseOutput;
  }

  get dense(): DenseOutput {
    return this._denseOutput;
  }

  get terminationReason(): ODETerminationReason {
    return this._terminationReason;
  }

  get terminatedByEvent(): boolean {
    return this._terminationReason === "event";
  }

  get tableauName(): string | undefined {
    return this._tableauName;
  }

  get order(): number | undefined {
    return this._order;
  }

  get denseOutputMethod(): string | undefined {
    return this._denseOutputMethod;
  }

  get errorEstimate(): number {
    return this._lastError;
  }

  get interpolant(): DenseOutput {
    return this._denseOutput;
  }

  get problem(): ODEProblem | undefined {
    return this._problem;
  }

  at(t: number, out?: Float64Array): Float64Array {
    return this._denseOutput.at(t, out);
  }

  evaluate(t: number, out?: Float64Array): Float64Array {
    return this._denseOutput.at(t, out);
  }

  interpolate(t: number, out?: Float64Array): Float64Array {
    return this._denseOutput.at(t, out);
  }

  derivativeAt(t: number, out?: Float64Array): Float64Array {
    if (this._acceptedSteps === 0) {
      const result = prepareOutput(out, this._dimension);
      if (this._denseOutput.pointDerivative !== undefined) {
        result.set(this._denseOutput.pointDerivative);
        return result;
      }
      if (this._problem !== undefined) {
        this._problem._evaluateRaw(
          this._times[0] as number,
          this._problem.initialState,
          result,
          this._problem.parameters,
        );
        return result;
      }
      throw new RangeError("derivativeAt requires at least one step");
    }
    return this._denseOutput.derivativeAt(t, out);
  }

  /**
   * Continues this trajectory to a new final time using the same problem and
   * integrator configuration. Returns a new solution; this one is unchanged.
   */
  continue(
    t1: number,
    integratorOrOptions?: RungeKuttaIntegrator | ImplicitRungeKutta | ODESolverOptions | number,
  ): ODESolution {
    if (this._problem === undefined) {
      throw new TypeError(
        "cannot continue a deserialized or problem-less ODESolution",
      );
    }
    const checkedT1 = assertFiniteNumber(t1, "t1");
    const start = this.t;
    const initial = this.state;
    const continuedProblem = new ODEProblem({
      f: this._problem.f,
      y0: initial,
      t0: start,
      t1: checkedT1,
      jacobian: this._problem.jacobian,
      parameters: this._problem.parameters,
      events: this._problem.events,
      name: this._problem.name,
    });
    if (integratorOrOptions instanceof RungeKuttaIntegrator) {
      return integratorOrOptions.solve(continuedProblem);
    }
    if (integratorOrOptions instanceof ImplicitRungeKutta) {
      return integratorOrOptions.solve(continuedProblem);
    }
    if (typeof integratorOrOptions === "number") {
      return integrateODE(continuedProblem, { initialStep: integratorOrOptions });
    }
    if (integratorOrOptions === undefined && this._tableau !== undefined) {
      if (this._tableau.implicit) {
        return new ImplicitRungeKutta(this._tableau).solve(continuedProblem);
      }
      return new RungeKuttaIntegrator(this._tableau).solve(continuedProblem);
    }
    const options = (integratorOrOptions ?? {}) as ODESolverOptions;
    return integrateODE(continuedProblem, options);
  }

  extend(
    t1: number,
    integratorOrOptions?: RungeKuttaIntegrator | ImplicitRungeKutta | ODESolverOptions | number,
  ): ODESolution {
    return this.continue(t1, integratorOrOptions);
  }

  validate(): true | string {
    if (this._times.length === 0) {
      return "times must not be empty";
    }
    if (this._states.length !== this._times.length) {
      return "states count must match times count";
    }
    if (
      ![
        "converged",
        "maxIterations",
        "breakdown",
        "stagnated",
      ].includes(this._status)
    ) {
      return "invalid status";
    }
    for (let index = 0; index < this._times.length; index++) {
      if (!Number.isFinite(this._times[index])) {
        return `times[${index}] must be finite`;
      }
      const state = this._states[index] as Float64Array;
      if (state.length !== this._dimension) {
        return `states[${index}] must have dimension ${this._dimension}`;
      }
      for (let component = 0; component < state.length; component++) {
        if (!Number.isFinite(state[component])) {
          return `states[${index}][${component}] must be finite`;
        }
      }
      if (index > 0) {
        const delta =
          (this._times[index] as number) - (this._times[index - 1] as number);
        if (this._times.length > 1) {
          const initialDirection = Math.sign(
            (this._times[1] as number) - (this._times[0] as number),
          );
          if (initialDirection > 0 && delta <= 0) {
            return "accepted times must be strictly ascending";
          }
          if (initialDirection < 0 && delta >= 0) {
            return "accepted times must be strictly descending";
          }
        }
      }
    }
    if (!Number.isInteger(this._acceptedSteps) || this._acceptedSteps < 0) {
      return "acceptedSteps must be a non-negative integer";
    }
    if (!Number.isInteger(this._rejectedSteps) || this._rejectedSteps < 0) {
      return "rejectedSteps must be a non-negative integer";
    }
    if (this._acceptedSteps !== this._times.length - 1) {
      return "acceptedSteps must equal times.length - 1";
    }
    if (!Number.isInteger(this._evaluations) || this._evaluations < 0) {
      return "evaluations must be a non-negative integer";
    }
    const startTime = this._times[0] as number;
    const endTime = this._times[this._times.length - 1] as number;
    const lowTime = Math.min(startTime, endTime);
    const highTime = Math.max(startTime, endTime);
    const timeTolerance =
      1e-9 * Math.max(1, Math.abs(startTime), Math.abs(endTime));
    for (const event of this._events) {
      const validation = event.validate();
      if (validation !== true) {
        return `event: ${validation}`;
      }
      if (event.state.length !== this._dimension) {
        return "event state dimension mismatch";
      }
      if (event.t < lowTime - timeTolerance || event.t > highTime + timeTolerance) {
        return "event time lies outside the solution interval";
      }
    }
    const denseValidation = this._denseOutput.validate();
    if (denseValidation !== true) {
      return `dense output: ${denseValidation}`;
    }
    for (let index = 0; index < this._times.length; index++) {
      let interpolated: Float64Array;
      try {
        interpolated = this._denseOutput.at(this._times[index] as number);
      } catch (error) {
        return `dense output cannot be evaluated at time index ${index}: ${
          error instanceof Error ? error.message : String(error)
        }`;
      }
      const state = this._states[index] as Float64Array;
      for (let component = 0; component < this._dimension; component++) {
        const tolerance =
          1e-7 * Math.max(1, Math.abs(state[component] as number));
        if (
          Math.abs((interpolated[component] as number) - (state[component] as number)) >
          tolerance
        ) {
          return `dense output does not match state at time index ${index}`;
        }
      }
    }
    return true;
  }

  serialize(): string {
    const payload: Record<string, unknown> = {
      times: serializeNumbers(this._times),
      states: this._states.map((state) => serializeNumbers(state)),
      status: this._status,
      acceptedSteps: this._acceptedSteps,
      rejectedSteps: this._rejectedSteps,
      evaluations: this._evaluations,
      eventEvaluations: this._eventEvaluations,
      newtonIterations: this._newtonIterations,
      scalar: this._scalar,
      dimension: this._dimension,
      terminationReason: this._terminationReason,
      events: this._events.map((event) => JSON.parse(event.serialize())),
      denseOutput: JSON.parse(this._denseOutput.serialize()),
      lastError: this._lastError,
    };
    if (this._tableauName !== undefined) {
      payload.tableauName = this._tableauName;
    }
    if (this._order !== undefined) {
      payload.order = this._order;
    }
    if (this._denseOutputMethod !== undefined) {
      payload.denseOutputMethod = this._denseOutputMethod;
    }
    return serializeRecord("ODESolution", payload);
  }

  static deserialize(json: unknown): ODESolution {
    const record = parseSerialized(json, "ODESolution");
    const times = readSerializedNumbers(record.times, "times");
    const rawStates = record.states;
    if (!Array.isArray(rawStates)) {
      throw new TypeError("states must be an array");
    }
    const dimension = readInteger(record, "dimension");
    const states = rawStates.map((state, index) =>
      readSerializedNumbers(state, `states[${index}]`, dimension),
    );
    const status = readString(record, "status") as CalculusStatus;
    const scalar = record.scalar === true;
    const acceptedSteps = readNumber(record, "acceptedSteps");
    const rejectedSteps = readNumber(record, "rejectedSteps");
    const evaluations = readNumber(record, "evaluations");
    const eventEvaluations =
      record.eventEvaluations === undefined
        ? 0
        : readNumber(record, "eventEvaluations");
    const newtonIterations =
      record.newtonIterations === undefined
        ? 0
        : readNumber(record, "newtonIterations");
    const terminationReason = (
      record.terminationReason === undefined
        ? "target"
        : readString(record, "terminationReason")
    ) as ODETerminationReason;
    if (!Array.isArray(record.events)) {
      throw new TypeError("events must be an array");
    }
    const events = record.events.map((event) =>
      ODEEventRecord.deserialize(event),
    );
    const denseOutput = DenseOutput.deserialize(record.denseOutput);
    const solution = new ODESolution({
      times,
      states,
      status,
      acceptedSteps,
      rejectedSteps,
      evaluations,
      eventEvaluations,
      newtonIterations,
      scalar,
      dimension,
      events,
      denseOutput,
      terminationReason,
      tableauName: record.tableauName === undefined
        ? undefined
        : readString(record, "tableauName"),
      order: record.order === undefined ? undefined : readNumber(record, "order"),
      denseOutputMethod: record.denseOutputMethod === undefined
        ? undefined
        : (readString(record, "denseOutputMethod") as ODEDenseOutputMethod),
      lastError: record.lastError === undefined ? 0 : readNumber(record, "lastError"),
    });
    const validation = solution.validate();
    if (validation !== true) {
      throw new TypeError(`invalid serialized ODESolution: ${validation}`);
    }
    return solution;
  }
}

function buildHermiteDenseOutput(
  times: number[],
  states: Float64Array[],
  segments: SegmentRecord[],
  dimension: number,
  context: EvalContext | null,
  kindFallback: "hermite" | "dormand-prince" | "mixed",
): DenseOutput {
  const coefficients: Float64Array[] = [];
  const degrees: number[] = [];
  const kinds: string[] = [];
  for (let index = 0; index < segments.length; index++) {
    const segment = segments[index] as SegmentRecord;
    buildSegmentCoefficientsIfReady(segment);
    if (segment.coefficients === undefined) {
      // The final segment's endpoint derivative is needed for Hermite fallback.
      if (context !== null) {
        if (segment.startSlope === undefined) {
          segment.startSlope = new Float64Array(dimension);
          evaluateField(context, segment.t0, segment.y0, segment.startSlope);
        }
        segment.endSlope = new Float64Array(dimension);
        evaluateField(context, segment.t1, segment.y1, segment.endSlope);
        buildSegmentCoefficientsIfReady(segment);
      }
      if (segment.coefficients === undefined) {
        throw new Error("dense output segment could not be finalized");
      }
    }
    coefficients.push(segment.coefficients);
    degrees.push(segment.degree);
    kinds.push(segment.kind);
  }
  if (segments.length === 0) {
    return new DenseOutput({
      times,
      states,
      dimension,
      kind: "constant",
    });
  }
  const uniformKind = kinds.every((kind) => kind === kinds[0])
    ? (kinds[0] as string)
    : kindFallback === "mixed"
      ? "mixed"
      : kinds[0];
  return new DenseOutput({
    times,
    states,
    dimension,
    coefficients,
    degrees,
    kinds,
    kind: uniformKind,
  });
}

function solveInternal(
  tableau: ButcherTableau,
  problem: ODEProblem,
  config: ResolvedSolverConfig,
): ODESolution {
  const dimension = problem.dimension;
  const initial = problem.initialState;
  const t0 = problem.t0;
  const t1 = problem.t1;
  const span = Math.abs(t1 - t0);
  const direction: 1 | -1 = t1 < t0 ? -1 : 1;
  const endTolerance = 1e-15 * Math.max(1, Math.abs(t0), Math.abs(t1));
  const context: EvalContext = {
    problem,
    parameters: config.parameters,
    jacobianOverride: config.jacobianOverride,
    evaluations: 0,
    eventEvaluations: 0,
    newtonIterations: 0,
  };
  const times: number[] = [t0];
  const states: Float64Array[] = [initial.slice()];
  const segments: SegmentRecord[] = [];
  const events: ODEEventRecord[] = [];
  let status: CalculusStatus = "maxIterations";
  let terminationReason: ODETerminationReason = "target";
  let acceptedSteps = 0;
  let rejectedSteps = 0;
  let lastError = 0;
  const eventsList = config.events;
  const activeDetectors = eventsList.filter((detector) => detector.active);
  const hasEvents = activeDetectors.length > 0;
  let eventValues = new Float64Array(eventsList.length);
  for (let index = 0; index < eventsList.length; index++) {
    const detector = eventsList[index] as EventDetector;
    if (detector.active) {
      eventValues[index] = evaluateEvent(context, detector, t0, initial);
    }
  }
  if (hasEvents && config.initialEventPolicy !== "ignore") {
    let triggeredTerminal = false;
    for (let index = 0; index < eventsList.length; index++) {
      const detector = eventsList[index] as EventDetector;
      if (!detector.active) {
        continue;
      }
      const value = eventValues[index] as number;
      if (Math.abs(value) > config.eventTolerance) {
        continue;
      }
      const direction: ODEEventCrossingDirection =
        detector.direction === "negative" ? "negative" : "positive";
      const record = recordEvent(
        {
          detector,
          detectorIndex: index,
          sRoot: 0,
          t: t0,
          y: initial.slice(),
          g: value,
          direction,
        },
        detector.record,
      );
      if (record !== null) {
        events.push(record);
      }
      if (detector.terminal && config.initialEventPolicy === "terminal") {
        triggeredTerminal = true;
        break;
      }
    }
    if (triggeredTerminal) {
      const dense = new DenseOutput({
        times,
        states,
        dimension,
        kind: "constant",
      });
      return new ODESolution({
        times: Float64Array.from(times),
        states,
        status: "converged",
        acceptedSteps: 0,
        rejectedSteps: 0,
        evaluations: context.evaluations,
        eventEvaluations: context.eventEvaluations,
        newtonIterations: context.newtonIterations,
        scalar: problem.scalar,
        dimension,
        events,
        denseOutput: dense,
        problem,
        terminationReason: "event",
        tableauName: tableau.name,
        order: tableau.order,
        denseOutputMethod: config.denseOutputMethod,
        lastError,
        tableau,
      });
    }
  }
  if (span === 0) {
    const dense = new DenseOutput({
      times,
      states,
      dimension,
      kind: "constant",
    });
    return new ODESolution({
      times: Float64Array.from(times),
      states,
      status: "converged",
      acceptedSteps: 0,
      rejectedSteps: 0,
      evaluations: context.evaluations,
      eventEvaluations: context.eventEvaluations,
      newtonIterations: context.newtonIterations,
      scalar: problem.scalar,
      dimension,
      events,
      denseOutput: dense,
      problem,
      terminationReason: "zeroSpan",
      tableauName: tableau.name,
      order: tableau.order,
      denseOutputMethod: config.denseOutputMethod,
      lastError,
      tableau,
    });
  }
  const explicitWorkspace = config.implicit
    ? null
    : createExplicitWorkspace(tableau, dimension);
  const implicitWorkspace = config.implicit
    ? createImplicitWorkspace(tableau, dimension)
    : null;
  const fields = tableau.internalFields();
  const fsal = !config.implicit && lastStageIsEndpoint(tableau);
  const firstAtStart = firstStageIsStart(tableau);
  let explicitStartDerivative: Float64Array | undefined;
  let implicitStartDerivative: Float64Array | undefined;
  if (config.implicit) {
    implicitStartDerivative = new Float64Array(dimension);
    evaluateField(context, t0, initial, implicitStartDerivative);
  }
  let t = t0;
  let y = initial;
  let h = config.adaptive
    ? Math.min(
        Math.max(config.initialStep, config.minStep),
        config.maxStep,
      )
    : config.fixedStep;
  let fixedRemainingSteps = config.totalSteps;
  let fixedAccepted = 0;
  let adaptiveAccepted = 0;
  let maxRejectedExceeded = false;
  const useDenseDP = config.denseOutputMethod === "dormand-prince";
  let previousSegment: SegmentRecord | undefined;

  while (true) {
    if (config.adaptive) {
      if (adaptiveAccepted >= config.maxSteps) {
        status = "maxIterations";
        terminationReason = "maxIterations";
        break;
      }
    } else {
      const limit = Math.min(config.totalSteps, config.maxSteps);
      if (fixedAccepted >= limit) {
        status = "maxIterations";
        terminationReason = "maxIterations";
        break;
      }
    }
    const remaining = direction * (t1 - t);
    if (remaining <= endTolerance || remaining <= 0) {
      t = t1;
      status = "converged";
      terminationReason = "target";
      break;
    }
    let stepMagnitude: number;
    if (config.adaptive) {
      stepMagnitude = Math.min(h, remaining);
      if (stepMagnitude <= 0) {
        status = "stagnated";
        terminationReason = "stagnated";
        break;
      }
    } else {
      const rawStep = Math.min(config.fixedStep, remaining);
      stepMagnitude = rawStep;
      if (
        fixedRemainingSteps === 1 ||
        rawStep >= remaining - endTolerance
      ) {
        // Clip to the exact target on the last planned/fixed step.
        stepMagnitude = remaining;
      }
    }
    const dt = direction * stepMagnitude;
    let attempt: AttemptResult | null;
    if (config.implicit && implicitWorkspace !== null) {
      attempt = attemptImplicit(
        tableau,
        context,
        t,
        y,
        dt,
        implicitWorkspace,
        config.newtonTolerance,
        config.newtonMaxIterations,
      );
      if (attempt === null) {
        status = "breakdown";
        terminationReason = "breakdown";
        break;
      }
    } else if (explicitWorkspace !== null) {
      attempt = attemptExplicit(
        tableau,
        context,
        t,
        y,
        dt,
        explicitWorkspace,
      );
    } else {
      throw new Error("solver workspace is unavailable");
    }
    // The next accepted step's first stage at t supplies the previous
    // Hermite segment's end slope without an extra evaluation.
    if (
      previousSegment !== undefined &&
      previousSegment.endSlope === undefined &&
      previousSegment.kind === "hermite" &&
      firstAtStart &&
      !config.implicit &&
      attempt.stages.length > 0
    ) {
      previousSegment.endSlope = (attempt.stages[0] as Float64Array).slice();
      buildSegmentCoefficientsIfReady(previousSegment);
    }
    const yNext = attempt.yNext;
    let norm = 0;
    const reject = (): boolean => {
      if (!config.adaptive) {
        return false;
      }
      if (attempt.error === undefined) {
        throw new RangeError(
          "adaptive integration requires an embedded error estimate",
        );
      }
      norm = weightedRmsNorm(y, yNext, attempt.error, config.atol, config.rtol);
      return !(Number.isFinite(norm) && norm <= 1);
    };
    const rejected = reject();
    if (rejected) {
      rejectedSteps++;
      if (rejectedSteps > config.maxRejectedSteps) {
        status = "maxIterations";
        terminationReason = "maxIterations";
        maxRejectedExceeded = true;
        break;
      }
      const nextH = config.controller.nextStep(
        stepMagnitude,
        norm,
        config.exponentOrder,
        false,
      );
      if (
        nextH < config.minStep ||
        !Number.isFinite(nextH) ||
        nextH <= 0 ||
        nextH >= stepMagnitude
      ) {
        status = "stagnated";
        terminationReason = "stagnated";
        break;
      }
      h = Math.min(nextH, config.maxStep);
      continue;
    }
    // Accept the step.
    const actualTNext =
      !config.adaptive &&
      (fixedRemainingSteps === 1 ||
        stepMagnitude >= remaining - endTolerance)
        ? t1
        : t + dt;
    const adjustedTNext = actualTNext;
    const acceptedStep = stepMagnitude;
    const segment: SegmentRecord = {
      t0: t,
      t1: adjustedTNext,
      y0: y.slice(),
      y1: yNext.slice(),
      dt,
      kind: useDenseDP ? "dormand-prince" : "hermite",
      degree: useDenseDP ? 4 : 3,
    };
    if (useDenseDP) {
      segment.stages = attempt.stages.map((stage) => stage.slice());
      segment.coefficients = dormandPrinceCoefficients(
        segment.y0,
        segment.stages,
        dt,
      );
    } else {
      if (config.implicit) {
        if (implicitStartDerivative === undefined) {
          implicitStartDerivative = new Float64Array(dimension);
          evaluateField(context, t, y, implicitStartDerivative);
        }
        segment.startSlope = implicitStartDerivative.slice();
      } else if (firstAtStart) {
        segment.startSlope = (attempt.stages[0] as Float64Array).slice();
      } else {
        const slope = new Float64Array(dimension);
        evaluateField(context, t, y, slope);
        segment.startSlope = slope;
      }
      if (fsal && attempt.stages.length > 0) {
        segment.endSlope = (
          attempt.stages[attempt.stages.length - 1] as Float64Array
        ).slice();
      } else if (hasEvents || config.implicit) {
        const slope = new Float64Array(dimension);
        evaluateField(context, adjustedTNext, yNext, slope);
        segment.endSlope = slope;
        if (config.implicit) {
          implicitStartDerivative = slope;
        }
      }
      buildSegmentCoefficientsIfReady(segment);
    }
    let terminalDetection: Detection | undefined;
    if (hasEvents) {
      if (segment.coefficients === undefined) {
        // Event location needs the full interpolant before stepping onward.
        const slope = new Float64Array(dimension);
        evaluateField(context, adjustedTNext, yNext, slope);
        segment.endSlope = slope;
        buildSegmentCoefficientsIfReady(segment);
      }
      const coefficients = segment.coefficients as Float64Array;
      const degree = segment.degree;
      const newValues = new Float64Array(eventsList.length);
      const detections: Detection[] = [];
      const denseState = new Float64Array(dimension);
      for (let index = 0; index < eventsList.length; index++) {
        const detector = eventsList[index] as EventDetector;
        if (!detector.active) {
          newValues[index] = 0;
          continue;
        }
        const gPrev = eventValues[index] as number;
        const gNewRaw = evaluateEvent(context, detector, adjustedTNext, yNext);
        newValues[index] = gNewRaw;
        if (Math.abs(gPrev) <= config.eventTolerance) {
          continue;
        }
        const gNew =
          Math.abs(gNewRaw) <= config.eventTolerance ? 0 : gNewRaw;
        const signChange =
          gNew === 0 ||
          (gPrev < 0 && gNew > 0) ||
          (gPrev > 0 && gNew < 0);
        if (!signChange) {
          continue;
        }
        if (gNew === 0) {
          // Distinguish a crossing that lands on the endpoint from a tangent
          // zero: a crossing still has an O(eps) offset just before the end.
          const eps = Math.sqrt(Number.EPSILON);
          const probeS = 1 - eps;
          evaluateSegmentState(
            coefficients,
            degree,
            dimension,
            probeS,
            denseState,
          );
          const gProbe = evaluateEvent(
            context,
            detector,
            t + probeS * dt,
            denseState,
          );
          if (
            Math.abs(gProbe) <= config.eventTolerance &&
            Math.abs(gPrev) > Math.sqrt(config.eventTolerance)
          ) {
            // A near-zero tangent touch at the endpoint is not a crossing.
            continue;
          }
        }
        const timeForwardDirection: ODEEventCrossingDirection =
          (gNew - gPrev) * dt > 0 ? "positive" : "negative";
        if (
          detector.direction !== "any" &&
          detector.direction !== timeForwardDirection
        ) {
          continue;
        }
        let sRoot: number;
        if (gNew === 0) {
          sRoot = 1;
        } else {
          const gAt = (s: number): number => {
            const time = t + s * dt;
            evaluateSegmentState(
              coefficients,
              degree,
              dimension,
              s,
              denseState,
            );
            return evaluateEvent(context, detector, time, denseState);
          };
          const result = brent(gAt, 0, 1, {
            tolerance: config.eventRootTolerance > 0 ? config.eventRootTolerance : 1e-12,
            maxIterations: 200,
          });
          sRoot = Math.min(1, Math.max(0, result.value));
        }
        const tEvent = t + sRoot * dt;
        const yEvent = new Float64Array(dimension);
        evaluateSegmentState(
          coefficients,
          degree,
          dimension,
          sRoot,
          yEvent,
        );
        const gEvent = evaluateEvent(context, detector, tEvent, yEvent);
        detections.push({
          detector,
          detectorIndex: index,
          sRoot,
          t: tEvent,
          y: yEvent,
          g: gEvent,
          direction: timeForwardDirection,
        });
      }
      detections.sort((left, right) =>
        left.sRoot !== right.sRoot
          ? left.sRoot - right.sRoot
          : left.detectorIndex - right.detectorIndex,
      );
      for (const detection of detections) {
        const record = recordEvent(detection, detection.detector.record);
        if (record !== null) {
          events.push(record);
        }
        if (detection.detector.terminal) {
          terminalDetection = detection;
          break;
        }
      }
      if (terminalDetection === undefined) {
        eventValues = newValues;
      }
    }
    acceptedSteps++;
    let acceptedNextH: number | undefined;
    if (config.adaptive) {
      adaptiveAccepted++;
      lastError = Number.isFinite(norm) ? norm : 0;
      const update = config.controller.update(
        norm,
        true,
        config.exponentOrder,
        acceptedStep,
      );
      acceptedNextH = update.step;
    } else {
      fixedAccepted++;
    }
    if (terminalDetection !== undefined) {
      const sRoot = terminalDetection.sRoot;
      const coefficients = segment.coefficients as Float64Array;
      segment.coefficients = truncatePolynomial(
        coefficients,
        segment.degree,
        dimension,
        sRoot,
      );
      segment.t1 = terminalDetection.t;
      segment.y1 = terminalDetection.y.slice();
      segment.dt = terminalDetection.t - segment.t0;
      times.push(terminalDetection.t);
      states.push(terminalDetection.y.slice());
      segments.push(segment);
      t = terminalDetection.t;
      y = terminalDetection.y;
      status = "converged";
      terminationReason = "event";
      break;
    }
    times.push(adjustedTNext);
    states.push(yNext.slice());
    segments.push(segment);
    previousSegment = segment;
    t = adjustedTNext;
    y = yNext.slice();
    if (
      direction * (t1 - t) <= endTolerance ||
      Math.abs(t1 - t) <= endTolerance
    ) {
      t = t1;
      if (Math.abs((times[times.length - 1] as number) - t1) > 0) {
        // A fixed step that stopped within tolerance: normalize final time.
        times[times.length - 1] = t1;
        const lastSegment = segments[segments.length - 1];
        if (lastSegment !== undefined && lastSegment.t1 !== t1) {
          const ratio =
            lastSegment.dt === 0
              ? 1
              : (t1 - lastSegment.t0) / lastSegment.dt;
          if (lastSegment.coefficients !== undefined && ratio !== 1 && ratio > 0) {
            lastSegment.coefficients = truncatePolynomial(
              lastSegment.coefficients,
              lastSegment.degree,
              dimension,
              ratio,
            );
            lastSegment.t1 = t1;
            lastSegment.dt = t1 - lastSegment.t0;
          }
        }
      }
      status = "converged";
      terminationReason = "target";
      break;
    }
    if (config.adaptive) {
      const nextH = acceptedNextH ?? acceptedStep;
      if (!Number.isFinite(nextH) || nextH <= 0) {
        status = "stagnated";
        terminationReason = "stagnated";
        break;
      }
      h = Math.min(config.maxStep, Math.max(config.minStep, nextH));
    } else {
      fixedRemainingSteps = Math.max(0, fixedRemainingSteps - 1);
      h = config.fixedStep;
    }
  }
  if (status !== "converged") {
    if (
      direction * (t1 - t) <= endTolerance ||
      Math.abs(t1 - t) <= endTolerance
    ) {
      t = t1;
      status = "converged";
      terminationReason = "target";
    } else if (!maxRejectedExceeded) {
      status = status === "breakdown" || status === "stagnated"
        ? status
        : "maxIterations";
    }
  }
  const denseOutput = buildHermiteDenseOutput(
    times,
    states,
    segments,
    dimension,
    context,
    useDenseDP ? "dormand-prince" : "hermite",
  );
  return new ODESolution({
    times: Float64Array.from(times),
    states,
    status,
    acceptedSteps,
    rejectedSteps,
    evaluations: context.evaluations,
    eventEvaluations: context.eventEvaluations,
    newtonIterations: context.newtonIterations,
    scalar: problem.scalar,
    dimension,
    events,
    denseOutput,
    problem,
    terminationReason,
    tableauName: tableau.name,
    order: tableau.order,
    denseOutputMethod: config.denseOutputMethod,
    lastError,
    tableau,
  });
}

function makeDefaultControllerFromRaw(raw: Record<string, unknown>): StepSizeController {
  const options: StepSizeControllerOptions = {
    ...controllerTopLevelOptions(raw),
  };
  if (raw.mode !== undefined) options.mode = raw.mode as StepSizeControllerOptions["mode"];
  return new StepSizeController(options);
}

function extractIntegratorOptions(
  tableauOrOptions: unknown,
  maybeOptions?: unknown,
): { tableau: ButcherTableau; raw: Record<string, unknown> } {
  if (tableauOrOptions === undefined) {
    const raw = assertOptionsObject(maybeOptions ?? {});
    const tableauValue =
      raw.tableau ?? raw.butcher ?? raw.method ?? raw.methodName;
    const tableau =
      tableauValue === undefined
        ? dormandPrinceTableau()
        : resolveTableau(tableauValue, dormandPrinceTableau());
    return { tableau, raw: { ...raw } };
  }
  if (
    tableauOrOptions instanceof ButcherTableau ||
    typeof tableauOrOptions === "string"
  ) {
    const tableau = resolveTableau(tableauOrOptions, dormandPrinceTableau());
    const raw = { ...assertOptionsObject(maybeOptions ?? {}) };
    delete raw.tableau;
    delete raw.butcher;
    delete raw.method;
    delete raw.methodName;
    return { tableau, raw };
  }
  if (typeof tableauOrOptions === "number") {
    const tableau = dormandPrinceTableau();
    return { tableau, raw: { initialStep: tableauOrOptions } };
  }
  const raw = assertOptionsObject(tableauOrOptions);
  const tableauValue =
    raw.tableau ?? raw.butcher ?? raw.method ?? raw.methodName;
  const tableau =
    tableauValue === undefined
      ? dormandPrinceTableau()
      : resolveTableau(tableauValue, dormandPrinceTableau());
  const merged: Record<string, unknown> = { ...raw };
  delete merged.tableau;
  delete merged.butcher;
  delete merged.method;
  delete merged.methodName;
  if (maybeOptions !== undefined && typeof maybeOptions === "object" && !Array.isArray(maybeOptions)) {
    Object.assign(merged, maybeOptions as Record<string, unknown>);
  }
  return { tableau, raw: merged };
}

function validateRawOptionsBasic(raw: Record<string, unknown>): void {
  if (raw.adaptive !== undefined && typeof raw.adaptive !== "boolean") {
    throw new TypeError("adaptive must be a boolean");
  }
  if (raw.events !== undefined) {
    // Validate event inputs immediately at construction time.
    normalizeEvents(raw.events as ODEEvent | readonly ODEEvent[]);
  }
  if (raw.denseOutputMethod !== undefined || typeof raw.denseOutput === "string") {
    parseDenseOutputMethod(raw);
  }
  if (
    raw.denseOutput !== undefined &&
    typeof raw.denseOutput !== "boolean" &&
    typeof raw.denseOutput !== "string"
  ) {
    throw new TypeError("denseOutput must be a boolean or method string");
  }
  for (const name of [
    "relativeTolerance",
    "rtol",
    "absoluteTolerance",
    "atol",
    "tolerance",
    "eventTolerance",
    "eventRootTolerance",
    "newtonTolerance",
    "newtonTol",
  ]) {
    if (raw[name] !== undefined) {
      readOptionalNonNegative(raw[name], name, 0);
    }
  }
  for (const name of [
    "step",
    "h",
    "stepSize",
    "initialStep",
    "h0",
    "maxStep",
    "minStep",
    "safety",
    "minScale",
    "maxScale",
    "alpha",
  ]) {
    if (raw[name] !== undefined) {
      readOptionalPositive(raw[name], name, 1);
    }
  }
  for (const name of ["beta", "gamma"]) {
    if (raw[name] !== undefined) {
      readOptionalNonNegative(raw[name], name, 0);
    }
  }
  for (const name of [
    "steps",
    "n",
    "maxSteps",
    "maxIterations",
    "maxRejectedSteps",
    "newtonMaxIterations",
    "maxNewtonIterations",
  ]) {
    if (raw[name] !== undefined) {
      readOptionalPositiveInteger(raw[name], name, 1);
    }
  }
  if (raw.jacobian !== undefined && typeof raw.jacobian !== "function") {
    throw new TypeError("jacobian must be a function");
  }
  if (
    raw.initialEventPolicy !== undefined ||
    raw.initialTimePolicy !== undefined ||
    raw.initialEvents !== undefined ||
    raw.eventAtInitial !== undefined
  ) {
    parseInitialEventPolicy(
      raw.initialEventPolicy ??
        raw.initialTimePolicy ??
        raw.initialEvents ??
        raw.eventAtInitial,
    );
  }
}

function assertSerializableCallbackOptions(raw: Record<string, unknown>): void {
  if (typeof raw.jacobian === "function") {
    throw new TypeError("cannot serialize an integrator with a callback option");
  }
  const events = raw.events;
  if (events !== undefined) {
    const list = Array.isArray(events) ? events : [events];
    for (const event of list) {
      if (typeof event === "function") {
        throw new TypeError("cannot serialize event callbacks");
      }
      if (event instanceof EventDetector) {
        throw new TypeError("cannot serialize event callbacks");
      }
      if (event !== null && typeof event === "object") {
        const record = event as Record<string, unknown>;
        if (
          typeof record.event === "function" ||
          typeof record.g === "function" ||
          typeof record.fn === "function" ||
          typeof record.function === "function" ||
          typeof record.value === "function"
        ) {
          throw new TypeError("cannot serialize event callbacks");
        }
      }
    }
  }
}

function normalizeIntegrateArguments(
  first: unknown,
  rest: unknown[],
): { problem: ODEProblem; options: ODESolverOptions | number | undefined } {
  if (first instanceof ODEProblem) {
    return {
      problem: first,
      options: rest[0] as ODESolverOptions | number | undefined,
    };
  }
  if (looksLikeProblemConfig(first)) {
    return {
      problem: new ODEProblem(first),
      options: rest[0] as ODESolverOptions | number | undefined,
    };
  }
  if (typeof first !== "function") {
    throw new TypeError(
      "expected an ODEProblem, problem configuration, or (f, t0, y0, t1, options?)",
    );
  }
  const t0 = rest[0];
  const y0 = rest[1];
  const t1 = rest[2];
  const options = rest[3] as ODESolverOptions | number | undefined;
  return {
    problem: new ODEProblem(
      first as ODEFunction,
      t0 as number,
      y0 as ODEInitialValue,
      t1 as number,
      typeof options === "object" && options !== null ? options as ODEProblemConfig : {},
    ),
    options,
  };
}

/** Generic explicit Runge–Kutta integrator driven by a `ButcherTableau`. */
export class RungeKuttaIntegrator {
  readonly tableau: ButcherTableau;
  readonly controller: StepSizeController;
  private readonly _baseRaw: Record<string, unknown>;
  private readonly _hasBaseExternalController: boolean;

  constructor(
    tableauOrOptions?:
      | ButcherTableau
      | string
      | ODESolverOptions
      | number,
    options?: ODESolverOptions,
  ) {
    const effectiveOptions =
      options instanceof StepSizeController
        ? ({ controller: options } as ODESolverOptions)
        : options;
    const { tableau, raw } = extractIntegratorOptions(
      tableauOrOptions,
      effectiveOptions,
    );
    if (tableau.implicit) {
      throw new TypeError(
        "RungeKuttaIntegrator requires an explicit Butcher tableau; use ImplicitRungeKutta",
      );
    }
    validateRawOptionsBasic(raw);
    this.tableau = tableau;
    const controllerOption = raw.controller ?? raw.stepSizeController;
    if (controllerOption instanceof StepSizeController) {
      this.controller = controllerOption;
      this._hasBaseExternalController = true;
    } else {
      const controllerOptions: StepSizeControllerOptions = {
        ...controllerTopLevelOptions(raw),
      };
      if (controllerOption !== undefined) {
        Object.assign(
          controllerOptions,
          assertOptionsObject(controllerOption, "controller"),
        );
      }
      if (raw.mode !== undefined) {
        controllerOptions.mode = raw.mode as StepSizeControllerOptions["mode"];
      }
      this.controller = new StepSizeController(controllerOptions);
      this._hasBaseExternalController = false;
    }
    this._baseRaw = { ...raw };
    delete this._baseRaw.controller;
    delete this._baseRaw.stepSizeController;
    // Validate option types early with a synthetic span.
    const validation = this.validate();
    if (validation !== true) {
      throw new RangeError(`invalid RungeKuttaIntegrator: ${validation}`);
    }
  }

  static fromOptions(options?: ODESolverOptions): RungeKuttaIntegrator {
    return new RungeKuttaIntegrator(options ?? {});
  }

  static fromTableau(
    tableau: ButcherTableau | string,
    options?: ODESolverOptions,
  ): RungeKuttaIntegrator {
    return new RungeKuttaIntegrator(tableau, options);
  }

  static forMethod(method: string, options?: ODESolverOptions): RungeKuttaIntegrator {
    return new RungeKuttaIntegrator(method, options);
  }

  static rk4(options?: ODESolverOptions): RungeKuttaIntegrator {
    return new RungeKuttaIntegrator(rk4Tableau(), options);
  }

  static dormandPrince(options?: ODESolverOptions): RungeKuttaIntegrator {
    return new RungeKuttaIntegrator(dormandPrinceTableau(), options);
  }

  static bogackiShampine(options?: ODESolverOptions): RungeKuttaIntegrator {
    return new RungeKuttaIntegrator(bogackiShampineTableau(), options);
  }

  static cashKarp(options?: ODESolverOptions): RungeKuttaIntegrator {
    return new RungeKuttaIntegrator(cashKarpTableau(), options);
  }

  static fehlberg(options?: ODESolverOptions): RungeKuttaIntegrator {
    return new RungeKuttaIntegrator(fehlbergTableau(), options);
  }

  get name(): string {
    return this.tableau.name;
  }

  get order(): number {
    return this.tableau.order;
  }

  get stepSizeController(): StepSizeController {
    return this.controller;
  }

  solve(problem: ODEProblem, options?: ODESolverOptions | number): ODESolution {
    if (!(problem instanceof ODEProblem)) {
      throw new TypeError("solve expects an ODEProblem instance");
    }
    const callRaw =
      typeof options === "number"
        ? { initialStep: options, step: options }
        : assertOptionsObject(options ?? {});
    validateRawOptionsBasic(callRaw);
    const config = resolveSolverConfig(
      this._baseRaw,
      callRaw,
      problem,
      false,
      this.controller,
      this.tableau,
    );
    return solveInternal(config.tableau, problem, config);
  }

  integrate(
    problem: ODEProblem | ODEFunction,
    optionsOrT0?: ODESolverOptions | number | ODEInitialValue,
    y0OrT0?: ODEInitialValue | number,
    t1OrY0?: number,
    ...rest: unknown[]
  ): ODESolution {
    if (problem instanceof ODEProblem || looksLikeProblemConfig(problem)) {
      return this.solve(
        problem instanceof ODEProblem ? problem : new ODEProblem(problem),
        optionsOrT0 as ODESolverOptions | number | undefined,
      );
    }
    const args = normalizeIntegrateArguments(problem, [
      optionsOrT0,
      y0OrT0,
      t1OrY0,
      rest[0],
    ]);
    return this.solve(args.problem, args.options);
  }

  run(
    problem: ODEProblem | ODEFunction,
    ...args: unknown[]
  ): ODESolution {
    return (this.integrate as (...parameters: unknown[]) => ODESolution)(
      problem,
      ...args,
    );
  }

  validate(): true | string {
    const validation = this.tableau.validate();
    if (validation !== true) {
      return `tableau: ${validation}`;
    }
    if (this.tableau.implicit) {
      return "RungeKuttaIntegrator requires an explicit tableau";
    }
    const controllerValidation = this.controller.validate();
    if (controllerValidation !== true) {
      return `controller: ${controllerValidation}`;
    }
    // Construct a config with a synthetic problem to validate options.
    const problem = new ODEProblem({
      f: (_t: number, y: number) => y,
      y0: this.tableau.order > 0 ? 1 : 1,
      t0: 0,
      t1: 1,
    });
    let validationConfig: ResolvedSolverConfig;
    try {
      validationConfig = resolveSolverConfig(
        this._baseRaw,
        {},
        problem,
        false,
        this.controller,
        this.tableau,
      );
    } catch (error) {
      return error instanceof Error ? error.message : String(error);
    }
    if (validationConfig.adaptive && !this.tableau.embedded) {
      return "adaptive integration requires embedded weights";
    }
    return true;
  }

  serialize(): string {
    assertSerializableCallbackOptions(this._baseRaw);
    const controllerSerialized = JSON.parse(this.controller.serialize()) as Record<
      string,
      unknown
    >;
    delete controllerSerialized.type;
    delete controllerSerialized.version;
    const payload: Record<string, unknown> = {
      ...this._baseRaw,
      tableau: JSON.parse(this.tableau.serialize()),
      controller: controllerSerialized,
    };
    return serializeRecord("RungeKuttaIntegrator", payload);
  }

  static deserialize(json: unknown): RungeKuttaIntegrator {
    const record = parseSerialized(json, "RungeKuttaIntegrator");
    const tableau = ButcherTableau.deserialize(record.tableau);
    const raw: Record<string, unknown> = { ...record };
    delete raw.type;
    delete raw.version;
    delete raw.tableau;
    const controllerRaw = raw.controller;
    if (
      controllerRaw !== null &&
      typeof controllerRaw === "object" &&
      !Array.isArray(controllerRaw)
    ) {
      raw.controller = new StepSizeController(
        controllerRaw as StepSizeControllerOptions,
      );
    }
    const integrator = new RungeKuttaIntegrator(tableau, raw as ODESolverOptions);
    const validation = integrator.validate();
    if (validation !== true) {
      throw new TypeError(`invalid serialized RungeKuttaIntegrator: ${validation}`);
    }
    return integrator;
  }
}

/** Implicit Runge–Kutta integrator with a dense Newton stage solve. */
export class ImplicitRungeKutta {
  readonly tableau: ButcherTableau;
  readonly controller: StepSizeController;
  private readonly _baseRaw: Record<string, unknown>;
  private readonly _hasBaseExternalController: boolean;

  constructor(
    tableauOrOptions?:
      | ButcherTableau
      | string
      | ODESolverOptions
      | number,
    options?: ODESolverOptions,
  ) {
    let tableauInput = tableauOrOptions;
    let rawInput = options;
    if (tableauInput === undefined) {
      tableauInput = implicitEulerTableau();
    } else if (
      tableauInput !== null &&
      typeof tableauInput === "object" &&
      !(tableauInput instanceof ButcherTableau) &&
      !isArrayLike(tableauInput)
    ) {
      const objectInput = tableauInput as Record<string, unknown>;
      if (
        objectInput.tableau === undefined &&
        objectInput.butcher === undefined &&
        objectInput.method === undefined &&
        objectInput.methodName === undefined
      ) {
        tableauInput = { ...objectInput, tableau: implicitEulerTableau() };
      }
    }
    if (rawInput instanceof StepSizeController) {
      rawInput = { controller: rawInput } as ODESolverOptions;
    }
    const { tableau, raw } = extractIntegratorOptions(tableauInput, rawInput);
    if (tableau.explicit) {
      throw new TypeError(
        "ImplicitRungeKutta requires an implicit Butcher tableau",
      );
    }
    const tableauValidation = tableau.validate();
    if (tableauValidation !== true) {
      throw new RangeError(`invalid ButcherTableau: ${tableauValidation}`);
    }
    validateRawOptionsBasic(raw);
    this.tableau = tableau;
    const controllerOption = raw.controller ?? raw.stepSizeController;
    if (controllerOption instanceof StepSizeController) {
      this.controller = controllerOption;
      this._hasBaseExternalController = true;
    } else {
      const controllerOptions: StepSizeControllerOptions = {
        ...controllerTopLevelOptions(raw),
      };
      if (controllerOption !== undefined) {
        Object.assign(
          controllerOptions,
          assertOptionsObject(controllerOption, "controller"),
        );
      }
      this.controller = new StepSizeController(controllerOptions);
      this._hasBaseExternalController = false;
    }
    this._baseRaw = { ...raw };
    delete this._baseRaw.controller;
    delete this._baseRaw.stepSizeController;
    // Allow fixed implicit methods to default to 50 steps when no plan is set.
    if (
      this._baseRaw.steps === undefined &&
      this._baseRaw.n === undefined &&
      this._baseRaw.step === undefined &&
      this._baseRaw.h === undefined &&
      this._baseRaw.stepSize === undefined &&
      !tableau.embedded
    ) {
      this._baseRaw.steps = 100;
    }
  }

  static fromOptions(options?: ODESolverOptions): ImplicitRungeKutta {
    return new ImplicitRungeKutta(options ?? {});
  }

  static fromTableau(
    tableau: ButcherTableau | string,
    options?: ODESolverOptions,
  ): ImplicitRungeKutta {
    return new ImplicitRungeKutta(tableau, options);
  }

  static forMethod(method: string, options?: ODESolverOptions): ImplicitRungeKutta {
    return new ImplicitRungeKutta(method, options);
  }

  static implicitEuler(options?: ODESolverOptions): ImplicitRungeKutta {
    return new ImplicitRungeKutta(implicitEulerTableau(), options);
  }

  static implicitMidpoint(options?: ODESolverOptions): ImplicitRungeKutta {
    return new ImplicitRungeKutta(implicitMidpointTableau(), options);
  }

  static trapezoidal(options?: ODESolverOptions): ImplicitRungeKutta {
    return new ImplicitRungeKutta(trapezoidalTableau(), options);
  }

  get name(): string {
    return this.tableau.name;
  }

  get order(): number {
    return this.tableau.order;
  }

  get stepSizeController(): StepSizeController {
    return this.controller;
  }

  solve(problem: ODEProblem, options?: ODESolverOptions | number): ODESolution {
    if (!(problem instanceof ODEProblem)) {
      throw new TypeError("solve expects an ODEProblem instance");
    }
    const callRaw =
      typeof options === "number"
        ? { step: options, h: options }
        : assertOptionsObject(options ?? {});
    validateRawOptionsBasic(callRaw);
    const config = resolveSolverConfig(
      this._baseRaw,
      callRaw,
      problem,
      true,
      this.controller,
      this.tableau,
    );
    if (!config.tableau.embedded && config.adaptive) {
      throw new RangeError(
        "adaptive implicit integration requires a tableau with embedded weights",
      );
    }
    return solveInternal(config.tableau, problem, config);
  }

  integrate(
    problem: ODEProblem | ODEFunction,
    optionsOrT0?: ODESolverOptions | number | ODEInitialValue,
    y0OrT0?: ODEInitialValue | number,
    t1OrY0?: number,
    ...rest: unknown[]
  ): ODESolution {
    if (problem instanceof ODEProblem || looksLikeProblemConfig(problem)) {
      return this.solve(
        problem instanceof ODEProblem ? problem : new ODEProblem(problem),
        optionsOrT0 as ODESolverOptions | number | undefined,
      );
    }
    const args = normalizeIntegrateArguments(problem, [
      optionsOrT0,
      y0OrT0,
      t1OrY0,
      rest[0],
    ]);
    return this.solve(args.problem, args.options);
  }

  run(problem: ODEProblem | ODEFunction, ...args: unknown[]): ODESolution {
    return (this.integrate as (...parameters: unknown[]) => ODESolution)(
      problem,
      ...args,
    );
  }

  validate(): true | string {
    const validation = this.tableau.validate();
    if (validation !== true) {
      return `tableau: ${validation}`;
    }
    if (this.tableau.explicit) {
      return "ImplicitRungeKutta requires an implicit tableau";
    }
    const controllerValidation = this.controller.validate();
    if (controllerValidation !== true) {
      return `controller: ${controllerValidation}`;
    }
    const problem = new ODEProblem({ f: (_t: number, y: number) => y, y0: 1, t0: 0, t1: 1 });
    try {
      resolveSolverConfig(
        this._baseRaw,
        {},
        problem,
        true,
        this.controller,
        this.tableau,
      );
    } catch (error) {
      return error instanceof Error ? error.message : String(error);
    }
    return true;
  }

  serialize(): string {
    const controllerSerialized = JSON.parse(this.controller.serialize()) as Record<
      string,
      unknown
    >;
    delete controllerSerialized.type;
    delete controllerSerialized.version;
    return serializeRecord("ImplicitRungeKutta", {
      ...this._baseRaw,
      tableau: JSON.parse(this.tableau.serialize()),
      controller: controllerSerialized,
    });
  }

  static deserialize(json: unknown): ImplicitRungeKutta {
    const record = parseSerialized(json, "ImplicitRungeKutta");
    const tableau = ButcherTableau.deserialize(record.tableau);
    const raw: Record<string, unknown> = { ...record };
    delete raw.type;
    delete raw.version;
    delete raw.tableau;
    const controllerRaw = raw.controller;
    if (
      controllerRaw !== null &&
      typeof controllerRaw === "object" &&
      !Array.isArray(controllerRaw)
    ) {
      raw.controller = new StepSizeController(
        controllerRaw as StepSizeControllerOptions,
      );
    }
    const integrator = new ImplicitRungeKutta(tableau, raw as ODESolverOptions);
    const validation = integrator.validate();
    if (validation !== true) {
      throw new TypeError(`invalid serialized ImplicitRungeKutta: ${validation}`);
    }
    return integrator;
  }
}

export const ImplicitRungeKuttaIntegrator = ImplicitRungeKutta;
export const GenericRungeKuttaIntegrator = RungeKuttaIntegrator;

function optionsWithTableau(
  method: string,
  optionsOrF?: unknown,
  rest?: unknown[],
): { method: string; options?: ODESolverOptions } {
  if (typeof optionsOrF === "number") {
    return { method, options: { initialStep: optionsOrF, step: optionsOrF } };
  }
  if (optionsOrF !== undefined && typeof optionsOrF === "object" && !Array.isArray(optionsOrF) && !(optionsOrF instanceof ODEProblem)) {
    return { method, options: optionsOrF as ODESolverOptions };
  }
  const candidate = rest?.[rest.length - 1];
  if (candidate !== undefined && typeof candidate === "object" && candidate !== null && !Array.isArray(candidate)) {
    return { method, options: candidate as ODESolverOptions };
  }
  return { method };
}

/** Solve an initial-value problem with a named method or options. */
export function solveODE(
  problemOrF: ODEProblem | ODEProblemConfig | ODEFunction,
  ...args: unknown[]
): ODESolution {
  if (problemOrF instanceof ODEProblem || looksLikeProblemConfig(problemOrF)) {
    const problem = problemOrF instanceof ODEProblem
      ? problemOrF
      : new ODEProblem(problemOrF);
    let options: ODESolverOptions | number | undefined;
    if (typeof args[0] === "number") {
      options = { initialStep: args[0], step: args[0] };
    } else if (args[0] !== undefined && typeof args[0] === "object" && args[0] !== null) {
      options = args[0] as ODESolverOptions;
    }
    const raw = typeof options === "number" ? {} : assertOptionsObject(options ?? {});
    const methodValue = raw.tableau ?? raw.butcher ?? raw.method ?? raw.methodName ?? "dormand-prince";
    let tableau: ButcherTableau;
    let implicit = false;
    if (methodValue instanceof ButcherTableau) {
      tableau = methodValue;
      implicit = tableau.implicit;
    } else if (typeof methodValue === "string") {
      const found = tableauByName(methodValue);
      if (found === null) {
        throw new TypeError(`unknown ODE method: ${methodValue}`);
      }
      tableau = found;
      implicit = tableau.implicit;
    } else {
      throw new TypeError("method/tableau must be a ButcherTableau or string");
    }
    const integratorOptions = { ...(raw as ODESolverOptions) };
    if (typeof options === "number") {
      integratorOptions.initialStep = options;
      integratorOptions.step = options;
    }
    if (implicit) {
      return new ImplicitRungeKutta(tableau, integratorOptions).solve(problem, integratorOptions);
    }
    return new RungeKuttaIntegrator(tableau, integratorOptions).solve(problem, integratorOptions);
  }
  if (typeof problemOrF !== "function") {
    throw new TypeError("solveODE expects an ODEProblem, config, or (f, t0, y0, t1, options?)");
  }
  const argsList = args;
  const problem = new ODEProblem(
    problemOrF as ODEFunction,
    argsList[0] as number,
    argsList[1] as ODEInitialValue,
    argsList[2] as number,
  );
  return solveODE(problem, argsList[3]);
}

export const integrateODE = solveODE;
export const rungeKutta = solveODE;
export const solveIVP = solveODE;
export const ode = solveODE;

export function solveWithTableau(
  tableau: ButcherTableau | string,
  problemOrF: ODEProblem | ODEProblemConfig | ODEFunction,
  ...args: unknown[]
): ODESolution {
  const options =
    args[0] !== undefined && typeof args[0] === "object" && args[0] !== null && !(args[0] instanceof ODEProblem)
      ? (args[0] as ODESolverOptions)
      : {};
  const tableauInstance = resolveTableau(tableau);
  const integrator = tableauInstance.implicit
    ? new ImplicitRungeKutta(tableauInstance, options)
    : new RungeKuttaIntegrator(tableauInstance, options);
  return (integrator.integrate as (...parameters: unknown[]) => ODESolution)(
    problemOrF,
    ...args,
  );
}

function solveNamed(
  method: string,
  problemOrF: ODEProblem | ODEProblemConfig | ODEFunction,
  args: unknown[],
): ODESolution {
  let options: ODESolverOptions = {};
  if (args.length > 0) {
    const last = args[args.length - 1];
    if (typeof last === "number") {
      args.pop();
      options = { step: last, initialStep: last };
    } else if (
      typeof last === "object" &&
      last !== null &&
      !Array.isArray(last) &&
      !(last instanceof ODEProblem)
    ) {
      options = { ...(args.pop() as ODESolverOptions) };
    }
  }
  return solveODE(problemOrF, ...args, { ...options, method });
}

export function rk4Solve(
  problemOrF: ODEProblem | ODEProblemConfig | ODEFunction,
  ...args: unknown[]
): ODESolution {
  return solveNamed("rk4", problemOrF, args);
}

export function dormandPrinceSolve(
  problemOrF: ODEProblem | ODEProblemConfig | ODEFunction,
  ...args: unknown[]
): ODESolution {
  return solveNamed("dormand-prince", problemOrF, args);
}

export const solveRK4 = rk4Solve;
export const classicalRK4Solve = rk4Solve;
export const solveDormandPrince = dormandPrinceSolve;
export const dopri5Solve = dormandPrinceSolve;

export function bogackiShampineSolve(
  problemOrF: ODEProblem | ODEProblemConfig | ODEFunction,
  ...args: unknown[]
): ODESolution {
  return solveNamed("bogacki-shampine", problemOrF, args);
}

export const solveBogackiShampine = bogackiShampineSolve;
export const bs23Solve = bogackiShampineSolve;

export function cashKarpSolve(
  problemOrF: ODEProblem | ODEProblemConfig | ODEFunction,
  ...args: unknown[]
): ODESolution {
  return solveNamed("cash-karp", problemOrF, args);
}

export const solveCashKarp = cashKarpSolve;

export function fehlbergSolve(
  problemOrF: ODEProblem | ODEProblemConfig | ODEFunction,
  ...args: unknown[]
): ODESolution {
  return solveNamed("fehlberg", problemOrF, args);
}

export const solveFehlberg = fehlbergSolve;

export function implicitEulerSolve(
  problemOrF: ODEProblem | ODEProblemConfig | ODEFunction,
  ...args: unknown[]
): ODESolution {
  return solveNamed("implicit-euler", problemOrF, args);
}

export const solveImplicitEuler = implicitEulerSolve;

export function implicitMidpointSolve(
  problemOrF: ODEProblem | ODEProblemConfig | ODEFunction,
  ...args: unknown[]
): ODESolution {
  return solveNamed("implicit-midpoint", problemOrF, args);
}

export const solveImplicitMidpoint = implicitMidpointSolve;

export function trapezoidalSolve(
  problemOrF: ODEProblem | ODEProblemConfig | ODEFunction,
  ...args: unknown[]
): ODESolution {
  return solveNamed("trapezoidal", problemOrF, args);
}

export const solveTrapezoidal = trapezoidalSolve;
export const implicitRKSolve = solveODE;
export const solveImplicitRK = solveODE;
