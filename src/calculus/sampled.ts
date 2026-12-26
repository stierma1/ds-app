import {
  parseSerialized,
  readString,
  serializeRecord,
} from "../core/index.ts";
import {
  assertFiniteNumber,
  assertNonNegativeFinite,
  assertOptionsObject,
  assertPositiveFinite,
  assertPositiveInteger,
  isArrayLike,
  readFiniteArray,
  serializeNumbers,
  solveLinearSystem,
  type RealFunction,
} from "./support.ts";
import { FiniteDifferencePlan } from "./finite-difference.ts";
import type { FiniteDifferencePlanOptions } from "./finite-difference.ts";

export type SampledIntegrationMethod = "trapezoid" | "simpson";

export interface SampledIntegrationOptions {
  method?: SampledIntegrationMethod;
  rule?: SampledIntegrationMethod;
}

export interface SampledCurveDerivativeOptions extends FiniteDifferencePlanOptions {
  plan?: FiniteDifferencePlan;
  derivativeOrder?: number;
  order?: number;
  accuracyOrder?: number;
  accuracy?: number;
  periodic?: boolean;
}

function resolveMethod(
  value: unknown,
  fallback: SampledIntegrationMethod = "trapezoid",
): SampledIntegrationMethod {
  if (value === undefined) {
    return fallback;
  }
  let raw: unknown = value;
  if (typeof value === "object" && value !== null && !Array.isArray(value)) {
    const options = value as Record<string, unknown>;
    raw = options.method ?? options.rule;
    if (raw === undefined) {
      return fallback;
    }
  }
  if (
    raw === "trapezoid" ||
    raw === "trapezoidal" ||
    raw === "trap"
  ) {
    return "trapezoid";
  }
  if (
    raw === "simpson" ||
    raw === "simpsons" ||
    raw === "quadratic"
  ) {
    return "simpson";
  }
  throw new TypeError("integration method must be 'trapezoid' or 'simpson'");
}

function validateNodes(nodes: Float64Array, name = "nodes"): void {
  for (let index = 0; index < nodes.length; index++) {
    if (!Number.isFinite(nodes[index])) {
      throw new TypeError(`${name}[${index}] must be a finite number`);
    }
    if (
      index > 0 &&
      (nodes[index] as number) <= (nodes[index - 1] as number)
    ) {
      throw new RangeError("nodes must be strictly ascending");
    }
  }
}

function trapezoidIncrements(
  nodes: Float64Array,
  values: Float64Array,
): Float64Array {
  const count = Math.max(0, nodes.length - 1);
  const increments = new Float64Array(count);
  for (let index = 0; index < count; index++) {
    increments[index] =
      (((nodes[index + 1] as number) - (nodes[index] as number)) *
        ((values[index] as number) + (values[index + 1] as number))) /
      2;
  }
  return increments;
}

function interpolationIntervalWeights(
  points: readonly number[],
  low: number,
  high: number,
): Float64Array {
  const size = points.length;
  if (low === high) {
    return new Float64Array(size);
  }
  const matrix = new Float64Array(size * size);
  const rhs = new Float64Array(size);
  for (let degree = 0; degree < size; degree++) {
    for (let column = 0; column < size; column++) {
      matrix[degree * size + column] =
        degree === 0
          ? 1
          : Math.pow(points[column] as number, degree);
    }
    const next = degree + 1;
    rhs[degree] =
      degree === 0
        ? high - low
        : (Math.pow(high, next) - Math.pow(low, next)) / next;
  }
  return solveLinearSystem(
    matrix,
    rhs,
    size,
    "interpolation interval system",
  );
}

function simpsonIncrements(
  nodes: Float64Array,
  values: Float64Array,
): Float64Array {
  const n = nodes.length;
  const count = Math.max(0, n - 1);
  const increments = new Float64Array(count);
  if (count === 0) {
    return increments;
  }
  const addQuadraticPanel = (start: number): void => {
    const x0 = nodes[start] as number;
    const x1 = nodes[start + 1] as number;
    const x2 = nodes[start + 2] as number;
    const v = [
      values[start] as number,
      values[start + 1] as number,
      values[start + 2] as number,
    ];
    const left = interpolationIntervalWeights([x0, x1, x2], x0, x1);
    const right = interpolationIntervalWeights([x0, x1, x2], x1, x2);
    increments[start] =
      (left[0] as number) * (v[0] as number) +
      (left[1] as number) * (v[1] as number) +
      (left[2] as number) * (v[2] as number);
    increments[start + 1] =
      (right[0] as number) * (v[0] as number) +
      (right[1] as number) * (v[1] as number) +
      (right[2] as number) * (v[2] as number);
  };
  const addCubicPanel = (start: number): void => {
    const points = [
      nodes[start] as number,
      nodes[start + 1] as number,
      nodes[start + 2] as number,
      nodes[start + 3] as number,
    ];
    const v = [
      values[start] as number,
      values[start + 1] as number,
      values[start + 2] as number,
      values[start + 3] as number,
    ];
    for (let segment = 0; segment < 3; segment++) {
      const weights = interpolationIntervalWeights(
        points,
        points[segment] as number,
        points[segment + 1] as number,
      );
      let sum = 0;
      for (let k = 0; k < 4; k++) {
        sum += (weights[k] as number) * (v[k] as number);
      }
      increments[start + segment] = sum;
    }
  };
  if (count % 2 === 1 && count >= 3) {
    let index = 0;
    while (count - index > 3) {
      addQuadraticPanel(index);
      index += 2;
    }
    addCubicPanel(index);
    return increments;
  }
  let index = 0;
  while (index + 2 < n) {
    addQuadraticPanel(index);
    index += 2;
  }
  if (index + 1 < n) {
    increments[index] =
      (((nodes[index + 1] as number) - (nodes[index] as number)) *
        ((values[index] as number) + (values[index + 1] as number))) /
      2;
  }
  return increments;
}

function integrationIncrements(
  nodes: Float64Array,
  values: Float64Array,
  method: SampledIntegrationMethod,
): Float64Array {
  return method === "simpson"
    ? simpsonIncrements(nodes, values)
    : trapezoidIncrements(nodes, values);
}

function prefixFromIncrements(increments: Float64Array): Float64Array {
  const prefix = new Float64Array(increments.length + 1);
  for (let index = 0; index < increments.length; index++) {
    prefix[index + 1] =
      (prefix[index] as number) + (increments[index] as number);
  }
  return prefix;
}

function readDerivativeOptions(
  value: unknown,
): Record<string, unknown> {
  if (value === undefined) {
    return {};
  }
  return assertOptionsObject(value);
}

/**
 * Sampled curve over an ascending node grid. Differentiation uses a
 * `FiniteDifferencePlan`; integration uses trapezoid or Simpson panels.
 */
export class SampledCurve implements Iterable<number> {
  [index: number]: number;
  private readonly _nodes: Float64Array;
  private readonly _values: Float64Array;

  constructor(
    nodesOrValues: ArrayLike<number> | { nodes: ArrayLike<number>; values: ArrayLike<number> },
    valuesOrSpacing?: ArrayLike<number> | number,
    start = 0,
  ) {
    if (
      nodesOrValues !== null &&
      typeof nodesOrValues === "object" &&
      !isArrayLike(nodesOrValues)
    ) {
      const object = nodesOrValues as {
        nodes?: ArrayLike<number>;
        values?: ArrayLike<number>;
        x?: ArrayLike<number>;
        y?: ArrayLike<number>;
      };
      const objectNodes = object.nodes ?? object.x;
      const objectValues = object.values ?? object.y;
      if (objectNodes === undefined || objectValues === undefined) {
        throw new TypeError("curve object must provide nodes and values");
      }
      this._nodes = readFiniteArray(objectNodes, "nodes");
      this._values = readFiniteArray(objectValues, "values");
      if (this._nodes.length !== this._values.length) {
        throw new RangeError("nodes and values must have the same length");
      }
      validateNodes(this._nodes);
      this.defineValueIndices();
      return;
    }
    if (typeof valuesOrSpacing === "number") {
      this._values = readFiniteArray(nodesOrValues, "values");
      const spacing = assertPositiveFinite(valuesOrSpacing, "spacing");
      const checkedStart = assertFiniteNumber(start, "start");
      this._nodes = new Float64Array(this._values.length);
      for (let index = 0; index < this._nodes.length; index++) {
        this._nodes[index] = checkedStart + index * spacing;
      }
      this.defineValueIndices();
      return;
    }
    if (valuesOrSpacing === undefined) {
      this._values = readFiniteArray(nodesOrValues, "values");
      this._nodes = new Float64Array(this._values.length);
      for (let index = 0; index < this._nodes.length; index++) {
        this._nodes[index] = index;
      }
      this.defineValueIndices();
      return;
    }
    if (!isArrayLike(valuesOrSpacing)) {
      throw new TypeError("values must be an array-like of numbers");
    }
    this._nodes = readFiniteArray(nodesOrValues, "nodes");
    this._values = readFiniteArray(valuesOrSpacing, "values");
    if (this._nodes.length !== this._values.length) {
      throw new RangeError("nodes and values must have the same length");
    }
    validateNodes(this._nodes);
    this.defineValueIndices();
  }

  private defineValueIndices(): void {
    const values = this._values;
    for (let index = 0; index < values.length; index++) {
      Object.defineProperty(this, String(index), {
        enumerable: false,
        configurable: false,
        get(): number {
          return values[index] as number;
        },
      });
    }
  }

  static fromArrays(
    nodes: ArrayLike<number>,
    values: ArrayLike<number>,
  ): SampledCurve {
    return new SampledCurve(nodes, values);
  }

  static uniform(
    values: ArrayLike<number>,
    spacing = 1,
    start = 0,
  ): SampledCurve {
    return new SampledCurve(values, spacing, start);
  }

  static fromFunction(
    f: RealFunction,
    low: number,
    high: number,
    size = 101,
  ): SampledCurve {
    if (typeof f !== "function") {
      throw new TypeError("f must be a function");
    }
    const checkedLow = assertFiniteNumber(low, "low");
    const checkedHigh = assertFiniteNumber(high, "high");
    if (checkedLow > checkedHigh) {
      throw new RangeError("low must not exceed high");
    }
    const count = assertPositiveInteger(size, "size");
    const nodes = new Float64Array(count);
    const values = new Float64Array(count);
    if (count === 1) {
      nodes[0] = checkedLow;
      const value = f(checkedLow);
      if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new TypeError("f(low) must return a finite number");
      }
      values[0] = value;
      return new SampledCurve(nodes, values);
    }
    const spacing = (checkedHigh - checkedLow) / (count - 1);
    for (let index = 0; index < count; index++) {
      const x = index === count - 1 ? checkedHigh : checkedLow + index * spacing;
      const value = f(x);
      if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new TypeError(`f(${x}) must return a finite number`);
      }
      nodes[index] = x;
      values[index] = value;
    }
    return new SampledCurve(nodes, values);
  }

  static deserialize(json: unknown): SampledCurve {
    const record = parseSerialized(json, "SampledCurve");
    if (!Array.isArray(record.nodes)) {
      throw new TypeError("nodes must be an array");
    }
    if (!Array.isArray(record.values)) {
      throw new TypeError("values must be an array");
    }
    return new SampledCurve(
      readFiniteArray(record.nodes, "nodes"),
      readFiniteArray(record.values, "values"),
    );
  }

  get nodes(): Float64Array {
    return this._nodes.slice();
  }

  get values(): Float64Array {
    return this._values.slice();
  }

  get x(): Float64Array {
    return this._nodes.slice();
  }

  get y(): Float64Array {
    return this._values.slice();
  }

  get size(): number {
    return this._nodes.length;
  }

  get length(): number {
    return this._nodes.length;
  }

  get n(): number {
    return this._nodes.length;
  }

  get domain(): [number, number] {
    if (this._nodes.length === 0) {
      return [Number.NaN, Number.NaN];
    }
    return [
      this._nodes[0] as number,
      this._nodes[this._nodes.length - 1] as number,
    ];
  }

  [Symbol.iterator](): IterableIterator<number> {
    let index = 0;
    const values = this._values;
    const iterator: IterableIterator<number> = {
      next(): IteratorResult<number> {
        if (index >= values.length) {
          return { done: true, value: undefined as unknown as number };
        }
        const value = values[index] as number;
        index++;
        return { done: false, value };
      },
      [Symbol.iterator](): IterableIterator<number> {
        return iterator;
      },
    };
    return iterator;
  }

  toArray(): Float64Array {
    return this._values.slice();
  }

  clone(): SampledCurve {
    return new SampledCurve(this._nodes, this._values);
  }

  at(index: number): number | undefined {
    if (!Number.isInteger(index) || index < 0 || index >= this._values.length) {
      return undefined;
    }
    return this._values[index];
  }

  nodeAt(index: number): number | undefined {
    if (!Number.isInteger(index) || index < 0 || index >= this._nodes.length) {
      return undefined;
    }
    return this._nodes[index];
  }

  isUniform(tolerance = 1e-9): boolean {
    const checked = assertNonNegativeFinite(tolerance, "tolerance");
    if (this._nodes.length < 2) {
      return true;
    }
    const spacing =
      ((this._nodes[this._nodes.length - 1] as number) -
        (this._nodes[0] as number)) /
      (this._nodes.length - 1);
    for (let index = 1; index < this._nodes.length; index++) {
      const difference =
        (this._nodes[index] as number) -
        (this._nodes[index - 1] as number);
      if (
        Math.abs(difference - spacing) >
        checked * Math.max(1, Math.abs(spacing))
      ) {
        return false;
      }
    }
    return true;
  }

  uniformSpacing(tolerance = 1e-9): number | null {
    if (!this.isUniform(tolerance) || this._nodes.length < 2) {
      return null;
    }
    return (
      ((this._nodes[this._nodes.length - 1] as number) -
        (this._nodes[0] as number)) /
      (this._nodes.length - 1)
    );
  }

  private derivativePlan(
    planOrOptions?: FiniteDifferencePlan | SampledCurveDerivativeOptions,
  ): FiniteDifferencePlan {
    if (planOrOptions instanceof FiniteDifferencePlan) {
      return planOrOptions;
    }
    const raw = readDerivativeOptions(planOrOptions);
    if (raw.plan instanceof FiniteDifferencePlan) {
      return raw.plan;
    }
    const derivativeOrder =
      raw.derivativeOrder ?? raw.order ?? 1;
    const accuracyOrder =
      raw.accuracyOrder ?? raw.accuracy ?? 2;
    const periodic = raw.periodic === true;
    const spacing = this.uniformSpacing();
    if (spacing !== null && spacing > 0) {
      return new FiniteDifferencePlan({
        spacing,
        derivativeOrder: derivativeOrder as number,
        accuracyOrder: accuracyOrder as number,
        periodic,
      });
    }
    if (periodic) {
      throw new RangeError(
        "periodic differentiation requires a uniform grid",
      );
    }
    return new FiniteDifferencePlan(this._nodes, {
      derivativeOrder: derivativeOrder as number,
      accuracyOrder: accuracyOrder as number,
    });
  }

  derivativeValues(
    planOrOptions?: FiniteDifferencePlan | SampledCurveDerivativeOptions,
  ): Float64Array {
    if (this._nodes.length === 0) {
      return new Float64Array(0);
    }
    const plan = this.derivativePlan(planOrOptions);
    return plan.apply(this._values);
  }

  derivative(
    planOrOptions?: FiniteDifferencePlan | SampledCurveDerivativeOptions,
  ): SampledCurve {
    const values = this.derivativeValues(planOrOptions);
    return new SampledCurve(this._nodes, values);
  }

  differentiate(
    planOrOptions?: FiniteDifferencePlan | SampledCurveDerivativeOptions,
  ): SampledCurve {
    return this.derivative(planOrOptions);
  }

  private fullIntegral(method: SampledIntegrationMethod): number {
    if (this._nodes.length < 2) {
      return 0;
    }
    const increments = integrationIncrements(
      this._nodes,
      this._values,
      method,
    );
    let sum = 0;
    for (let index = 0; index < increments.length; index++) {
      sum += increments[index] as number;
    }
    return sum;
  }

  integral(): number;
  integral(
    options: SampledIntegrationOptions | SampledIntegrationMethod,
  ): number;
  integral(
    low: number,
    high: number,
    options?: SampledIntegrationOptions | SampledIntegrationMethod,
  ): number;
  integral(
    lowOrOptions?:
      | number
      | SampledIntegrationOptions
      | SampledIntegrationMethod,
    highOrOptions?: number | SampledIntegrationOptions | SampledIntegrationMethod,
    options?: SampledIntegrationOptions | SampledIntegrationMethod,
  ): number {
    return this.integralDispatch(lowOrOptions, highOrOptions, options);
  }

  private integralDispatch(
    lowOrOptions?:
      | number
      | SampledIntegrationOptions
      | SampledIntegrationMethod,
    highOrOptions?: number | SampledIntegrationOptions | SampledIntegrationMethod,
    options?: SampledIntegrationOptions | SampledIntegrationMethod,
  ): number {
    if (typeof lowOrOptions === "number") {
      if (typeof highOrOptions !== "number") {
        throw new TypeError("integral(low, high) requires numeric bounds");
      }
      const low = assertFiniteNumber(lowOrOptions, "low");
      const high = assertFiniteNumber(highOrOptions, "high");
      if (low > high) {
        throw new RangeError("low must not exceed high");
      }
      if (low === high) {
        return 0;
      }
      const cumulative = this.cumulativeIntegral(
        options as SampledIntegrationOptions | SampledIntegrationMethod | undefined,
      );
      return cumulative.integral(low, high);
    }
    const method = resolveMethod(lowOrOptions ?? highOrOptions);
    return this.fullIntegral(method);
  }

  integrate(): number;
  integrate(
    options: SampledIntegrationOptions | SampledIntegrationMethod,
  ): number;
  integrate(
    low: number,
    high: number,
    options?: SampledIntegrationOptions | SampledIntegrationMethod,
  ): number;
  integrate(
    lowOrOptions?:
      | number
      | SampledIntegrationOptions
      | SampledIntegrationMethod,
    highOrOptions?: number | SampledIntegrationOptions | SampledIntegrationMethod,
    options?: SampledIntegrationOptions | SampledIntegrationMethod,
  ): number {
    return this.integralDispatch(lowOrOptions, highOrOptions, options);
  }

  definiteIntegral(): number;
  definiteIntegral(
    low: number,
    high: number,
    options?: SampledIntegrationOptions | SampledIntegrationMethod,
  ): number;
  definiteIntegral(
    lowOrOptions?:
      | number
      | SampledIntegrationOptions
      | SampledIntegrationMethod,
    highOrOptions?: number | SampledIntegrationOptions | SampledIntegrationMethod,
    options?: SampledIntegrationOptions | SampledIntegrationMethod,
  ): number {
    return this.integralDispatch(lowOrOptions, highOrOptions, options);
  }

  cumulativeIntegral(
    options?: SampledIntegrationOptions | SampledIntegrationMethod,
  ): CumulativeIntegral {
    return new CumulativeIntegral(this, options);
  }

  cumulative(
    options?: SampledIntegrationOptions | SampledIntegrationMethod,
  ): CumulativeIntegral {
    return this.cumulativeIntegral(options);
  }

  sampledIntegration(
    options?: SampledIntegrationOptions | SampledIntegrationMethod,
  ): SampledIntegration {
    return new SampledIntegration(this, options);
  }

  integration(
    options?: SampledIntegrationOptions | SampledIntegrationMethod,
  ): SampledIntegration {
    return this.sampledIntegration(options);
  }

  validate(): true | string {
    if (this._nodes.length !== this._values.length) {
      return "nodes and values must have the same length";
    }
    for (let index = 0; index < this._nodes.length; index++) {
      if (!Number.isFinite(this._nodes[index])) {
        return `node ${index} must be finite`;
      }
      if (
        index > 0 &&
        (this._nodes[index] as number) <=
          (this._nodes[index - 1] as number)
      ) {
        return "nodes must be strictly ascending";
      }
      if (!Number.isFinite(this._values[index])) {
        return `value ${index} must be finite`;
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("SampledCurve", {
      nodes: serializeNumbers(this._nodes),
      values: serializeNumbers(this._values),
    });
  }
}

/**
 * Prefix integrals over a validated sampled grid. Range queries by sample index
 * are O(1); coordinate queries binary-search the grid and add a local partial
 * trapezoid contribution.
 */
export class CumulativeIntegral {
  private _nodes: Float64Array;
  private _values: Float64Array;
  private _prefix: Float64Array;
  private readonly _method: SampledIntegrationMethod;

  constructor(
    nodesOrCurve:
      | SampledCurve
      | ArrayLike<number>
      | {
          nodes: ArrayLike<number>;
          values: ArrayLike<number>;
        },
    valuesOrOptions?:
      | ArrayLike<number>
      | SampledIntegrationOptions
      | SampledIntegrationMethod,
    options?: SampledIntegrationOptions | SampledIntegrationMethod,
  ) {
    let curve: SampledCurve;
    let rawOptions: unknown;
    if (nodesOrCurve instanceof SampledCurve) {
      curve = nodesOrCurve;
      rawOptions = valuesOrOptions;
    } else if (
      nodesOrCurve !== null &&
      typeof nodesOrCurve === "object" &&
      !isArrayLike(nodesOrCurve)
    ) {
      const object = nodesOrCurve as {
        nodes?: ArrayLike<number>;
        values?: ArrayLike<number>;
        x?: ArrayLike<number>;
        y?: ArrayLike<number>;
      };
      const objectNodes = object.nodes ?? object.x;
      const objectValues = object.values ?? object.y;
      if (objectNodes === undefined || objectValues === undefined) {
        throw new TypeError("integral object must provide nodes and values");
      }
      curve = new SampledCurve(objectNodes, objectValues);
      rawOptions = valuesOrOptions;
    } else if (isArrayLike(valuesOrOptions)) {
      curve = new SampledCurve(nodesOrCurve, valuesOrOptions);
      rawOptions = options;
    } else if (valuesOrOptions === undefined) {
      curve = new SampledCurve(nodesOrCurve);
      rawOptions = options;
    } else {
      throw new TypeError("values must be an array-like of numbers");
    }
    this._nodes = curve.nodes;
    this._values = curve.values;
    this._method = resolveMethod(rawOptions);
    const increments = integrationIncrements(
      this._nodes,
      this._values,
      this._method,
    );
    this._prefix =
      this._nodes.length === 0
        ? new Float64Array(0)
        : prefixFromIncrements(increments);
  }

  static fromCurve(
    curve: SampledCurve,
    options?: SampledIntegrationOptions | SampledIntegrationMethod,
  ): CumulativeIntegral {
    return new CumulativeIntegral(curve, options);
  }

  static fromArrays(
    nodes: ArrayLike<number>,
    values: ArrayLike<number>,
    options?: SampledIntegrationOptions | SampledIntegrationMethod,
  ): CumulativeIntegral {
    return new CumulativeIntegral(nodes, values, options);
  }

  static deserialize(json: unknown): CumulativeIntegral {
    const record = parseSerialized(json, "CumulativeIntegral");
    if (!Array.isArray(record.nodes)) {
      throw new TypeError("nodes must be an array");
    }
    if (!Array.isArray(record.values)) {
      throw new TypeError("values must be an array");
    }
    const method = readString(record, "method") as SampledIntegrationMethod;
    const resolved = resolveMethod(method);
    return new CumulativeIntegral(
      readFiniteArray(record.nodes, "nodes"),
      readFiniteArray(record.values, "values"),
      { method: resolved },
    );
  }

  get nodes(): Float64Array {
    return this._nodes.slice();
  }

  get values(): Float64Array {
    return this._values.slice();
  }

  get prefix(): Float64Array {
    return this._prefix.slice();
  }

  get prefixIntegrals(): Float64Array {
    return this._prefix.slice();
  }

  get cumulative(): Float64Array {
    return this._prefix.slice();
  }

  get integrals(): Float64Array {
    return this._prefix.slice();
  }

  get method(): SampledIntegrationMethod {
    return this._method;
  }

  get rule(): SampledIntegrationMethod {
    return this._method;
  }

  get size(): number {
    return this._nodes.length;
  }

  get length(): number {
    return this._nodes.length;
  }

  get n(): number {
    return this._nodes.length;
  }

  get total(): number {
    if (this._prefix.length === 0) {
      return 0;
    }
    return this._prefix[this._prefix.length - 1] as number;
  }

  get value(): number {
    return this.total;
  }

  get integralValue(): number {
    return this.total;
  }

  at(index: number): number | undefined {
    if (!Number.isInteger(index) || index < 0 || index >= this._prefix.length) {
      return undefined;
    }
    return this._prefix[index];
  }

  prefixAt(index: number): number {
    if (!Number.isInteger(index)) {
      throw new TypeError("index must be an integer");
    }
    if (index < 0 || index >= this._prefix.length) {
      throw new RangeError("index out of range");
    }
    return this._prefix[index] as number;
  }

  range(startIndex: number, endIndex: number): number {
    if (!Number.isInteger(startIndex)) {
      throw new TypeError("startIndex must be an integer");
    }
    if (!Number.isInteger(endIndex)) {
      throw new TypeError("endIndex must be an integer");
    }
    if (
      startIndex < 0 ||
      endIndex < 0 ||
      startIndex >= this._prefix.length ||
      endIndex >= this._prefix.length
    ) {
      throw new RangeError("sample index out of range");
    }
    if (startIndex > endIndex) {
      throw new RangeError("startIndex must not exceed endIndex");
    }
    return (
      (this._prefix[endIndex] as number) -
      (this._prefix[startIndex] as number)
    );
  }

  rangeIntegral(startIndex: number, endIndex: number): number {
    return this.range(startIndex, endIndex);
  }

  integralByIndex(startIndex: number, endIndex: number): number {
    return this.range(startIndex, endIndex);
  }

  prefixRange(startIndex: number, endIndex: number): number {
    return this.range(startIndex, endIndex);
  }

  rangeBetween(startIndex: number, endIndex: number): number {
    return this.range(startIndex, endIndex);
  }

  private findInterval(x: number): number {
    const n = this._nodes.length;
    let low = 0;
    let high = n - 1;
    while (low <= high) {
      const middle = (low + high) >> 1;
      const value = this._nodes[middle] as number;
      if (value === x) {
        return middle;
      }
      if (value < x) {
        low = middle + 1;
      } else {
        high = middle - 1;
      }
    }
    return high;
  }

  private cumulativeAtCoordinate(x: number): number {
    const checked = assertFiniteNumber(x, "x");
    const n = this._nodes.length;
    if (n === 0) {
      throw new RangeError("cannot query an empty cumulative integral");
    }
    const first = this._nodes[0] as number;
    const last = this._nodes[n - 1] as number;
    if (checked < first || checked > last) {
      throw new RangeError("coordinate lies outside the sampled domain");
    }
    if (checked === first) {
      return this._prefix[0] as number;
    }
    if (checked === last) {
      return this._prefix[n - 1] as number;
    }
    const interval = this.findInterval(checked);
    if (interval < 0) {
      return this._prefix[0] as number;
    }
    const x0 = this._nodes[interval] as number;
    if (checked === x0) {
      return this._prefix[interval] as number;
    }
    const x1 = this._nodes[interval + 1] as number;
    const v0 = this._values[interval] as number;
    const v1 = this._values[interval + 1] as number;
    const fraction = (checked - x0) / (x1 - x0);
    const interpolated = v0 + fraction * (v1 - v0);
    const partial = ((checked - x0) * (v0 + interpolated)) / 2;
    return (this._prefix[interval] as number) + partial;
  }

  cumulativeAt(x: number): number {
    return this.cumulativeAtCoordinate(x);
  }

  integralAt(x: number): number {
    return this.cumulativeAtCoordinate(x);
  }

  atCoordinate(x: number): number {
    return this.cumulativeAtCoordinate(x);
  }

  integral(): number;
  integral(low: number, high: number): number;
  integral(low?: number, high?: number): number {
    if (low === undefined && high === undefined) {
      return this.total;
    }
    if (typeof low !== "number" || typeof high !== "number") {
      throw new TypeError("integral requires both low and high bounds");
    }
    const checkedLow = assertFiniteNumber(low, "low");
    const checkedHigh = assertFiniteNumber(high, "high");
    if (checkedLow > checkedHigh) {
      throw new RangeError("low must not exceed high");
    }
    if (checkedLow === checkedHigh) {
      return 0;
    }
    return (
      this.cumulativeAtCoordinate(checkedHigh) -
      this.cumulativeAtCoordinate(checkedLow)
    );
  }

  integralBetween(low: number, high: number): number {
    return this.integral(low, high);
  }

  between(low: number, high: number): number {
    return this.integral(low, high);
  }

  query(low: number, high: number): number {
    return this.integral(low, high);
  }

  extended(node: number, value: number): CumulativeIntegral {
    const checkedNode = assertFiniteNumber(node, "node");
    const checkedValue = assertFiniteNumber(value, "value");
    const n = this._nodes.length;
    if (n > 0 && checkedNode <= (this._nodes[n - 1] as number)) {
      throw new RangeError("new node must exceed the last node");
    }
    const nodes = new Float64Array(n + 1);
    nodes.set(this._nodes);
    nodes[n] = checkedNode;
    const values = new Float64Array(n + 1);
    values.set(this._values);
    values[n] = checkedValue;
    return new CumulativeIntegral(nodes, values, {
      method: this._method,
    });
  }

  extend(node: number, value: number): CumulativeIntegral {
    return this.extended(node, value);
  }

  push(node: number, value: number): CumulativeIntegral {
    const next = this.extended(node, value);
    this._nodes = next._nodes;
    this._values = next._values;
    this._prefix = next._prefix;
    return this;
  }

  add(node: number, value: number): CumulativeIntegral {
    return this.push(node, value);
  }

  validate(): true | string {
    if (this._nodes.length !== this._values.length) {
      return "nodes and values must have the same length";
    }
    if (this._prefix.length !== this._nodes.length) {
      return "prefix length must match node count";
    }
    for (let index = 0; index < this._nodes.length; index++) {
      if (!Number.isFinite(this._nodes[index])) {
        return `node ${index} must be finite`;
      }
      if (
        index > 0 &&
        (this._nodes[index] as number) <=
          (this._nodes[index - 1] as number)
      ) {
        return "nodes must be strictly ascending";
      }
      if (!Number.isFinite(this._values[index])) {
        return `value ${index} must be finite`;
      }
      if (!Number.isFinite(this._prefix[index])) {
        return `prefix entry ${index} must be finite`;
      }
    }
    if (this._prefix.length > 0 && this._prefix[0] !== 0) {
      return "prefix integral must start at zero";
    }
    const increments = integrationIncrements(
      this._nodes,
      this._values,
      this._method,
    );
    const expected =
      this._nodes.length === 0
        ? new Float64Array(0)
        : prefixFromIncrements(increments);
    for (let index = 0; index < expected.length; index++) {
      const left = this._prefix[index] as number;
      const right = expected[index] as number;
      if (
        Math.abs(left - right) >
        1e-9 * Math.max(1, Math.abs(left), Math.abs(right))
      ) {
        return `prefix entry ${index} does not match the local rule`;
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("CumulativeIntegral", {
      nodes: serializeNumbers(this._nodes),
      values: serializeNumbers(this._values),
      method: this._method,
    });
  }
}

export interface SampledIntegrationGrid {
  readonly ascending: true;
  readonly uniform: boolean;
  readonly spacing: number | null;
  readonly method: SampledIntegrationMethod;
  readonly panels: number;
}

/**
 * Sampled integration over a validated grid. The chosen local rule and the
 * grid assumptions are recorded with the stored samples, and range queries use
 * the same O(1) prefix subtraction as `CumulativeIntegral`.
 */
export class SampledIntegration {
  private _nodes: Float64Array;
  private _values: Float64Array;
  private _cumulative: CumulativeIntegral;
  private readonly _method: SampledIntegrationMethod;

  constructor(
    nodesOrCurve:
      | SampledCurve
      | ArrayLike<number>
      | {
          nodes: ArrayLike<number>;
          values: ArrayLike<number>;
        },
    valuesOrOptions?:
      | ArrayLike<number>
      | SampledIntegrationOptions
      | SampledIntegrationMethod,
    options?: SampledIntegrationOptions | SampledIntegrationMethod,
  ) {
    let curve: SampledCurve;
    let rawOptions: unknown;
    if (nodesOrCurve instanceof SampledCurve) {
      curve = nodesOrCurve;
      rawOptions = valuesOrOptions;
    } else if (
      nodesOrCurve !== null &&
      typeof nodesOrCurve === "object" &&
      !isArrayLike(nodesOrCurve)
    ) {
      const object = nodesOrCurve as {
        nodes?: ArrayLike<number>;
        values?: ArrayLike<number>;
        x?: ArrayLike<number>;
        y?: ArrayLike<number>;
      };
      const objectNodes = object.nodes ?? object.x;
      const objectValues = object.values ?? object.y;
      if (objectNodes === undefined || objectValues === undefined) {
        throw new TypeError("sampled integration object must provide nodes and values");
      }
      curve = new SampledCurve(objectNodes, objectValues);
      rawOptions = valuesOrOptions;
    } else if (isArrayLike(valuesOrOptions)) {
      curve = new SampledCurve(nodesOrCurve, valuesOrOptions);
      rawOptions = options;
    } else if (valuesOrOptions === undefined) {
      curve = new SampledCurve(nodesOrCurve);
      rawOptions = options;
    } else {
      throw new TypeError("values must be an array-like of numbers");
    }
    this._method = resolveMethod(rawOptions);
    this._nodes = curve.nodes;
    this._values = curve.values;
    this._cumulative = new CumulativeIntegral(this._nodes, this._values, {
      method: this._method,
    });
  }

  static fromCurve(
    curve: SampledCurve,
    options?: SampledIntegrationOptions | SampledIntegrationMethod,
  ): SampledIntegration {
    return new SampledIntegration(curve, options);
  }

  static fromArrays(
    nodes: ArrayLike<number>,
    values: ArrayLike<number>,
    options?: SampledIntegrationOptions | SampledIntegrationMethod,
  ): SampledIntegration {
    return new SampledIntegration(nodes, values, options);
  }

  static create(
    nodesOrCurve:
      | SampledCurve
      | ArrayLike<number>
      | { nodes: ArrayLike<number>; values: ArrayLike<number> },
    valuesOrOptions?:
      | ArrayLike<number>
      | SampledIntegrationOptions
      | SampledIntegrationMethod,
    options?: SampledIntegrationOptions | SampledIntegrationMethod,
  ): SampledIntegration {
    return new SampledIntegration(nodesOrCurve, valuesOrOptions, options);
  }

  static deserialize(json: unknown): SampledIntegration {
    const record = parseSerialized(json, "SampledIntegration");
    if (!Array.isArray(record.nodes)) {
      throw new TypeError("nodes must be an array");
    }
    if (!Array.isArray(record.values)) {
      throw new TypeError("values must be an array");
    }
    const method = resolveMethod(readString(record, "method"));
    const instance = new SampledIntegration(
      readFiniteArray(record.nodes, "nodes"),
      readFiniteArray(record.values, "values"),
      { method },
    );
    const validation = instance.validate();
    if (validation !== true) {
      throw new TypeError(`invalid serialized SampledIntegration: ${validation}`);
    }
    return instance;
  }

  get nodes(): Float64Array {
    return this._nodes.slice();
  }

  get values(): Float64Array {
    return this._values.slice();
  }

  get prefix(): Float64Array {
    return this._cumulative.prefix;
  }

  get prefixIntegrals(): Float64Array {
    return this._cumulative.prefix;
  }

  get cumulative(): Float64Array {
    return this._cumulative.prefix;
  }

  get integrals(): Float64Array {
    return this._cumulative.prefix;
  }

  get method(): SampledIntegrationMethod {
    return this._method;
  }

  get rule(): SampledIntegrationMethod {
    return this._method;
  }

  get size(): number {
    return this._nodes.length;
  }

  get length(): number {
    return this._nodes.length;
  }

  get n(): number {
    return this._nodes.length;
  }

  get panels(): number {
    return Math.max(0, this._nodes.length - 1);
  }

  get evaluations(): number {
    return this._nodes.length;
  }

  get total(): number {
    return this._cumulative.total;
  }

  get value(): number {
    return this.total;
  }

  get integralValue(): number {
    return this.total;
  }

  get assumptions(): SampledIntegrationGrid {
    return this.gridAssumptions;
  }

  get gridAssumptions(): SampledIntegrationGrid {
    const spacing = this.uniformSpacing();
    return Object.freeze({
      ascending: true as const,
      uniform: spacing !== null,
      spacing,
      method: this._method,
      panels: this.panels,
    });
  }

  get grid(): SampledIntegrationGrid {
    return this.gridAssumptions;
  }

  get uniform(): boolean {
    return this.isUniform();
  }

  get spacing(): number | null {
    return this.uniformSpacing();
  }

  get gridAssumption(): "uniform" | "nonuniform" {
    return this.isUniform() ? "uniform" : "nonuniform";
  }

  get cumulativeIntegral(): CumulativeIntegral {
    return this._cumulative;
  }

  isUniform(tolerance = 1e-9): boolean {
    const checked = assertNonNegativeFinite(tolerance, "tolerance");
    if (this._nodes.length < 2) {
      return true;
    }
    const spacing =
      ((this._nodes[this._nodes.length - 1] as number) -
        (this._nodes[0] as number)) /
      (this._nodes.length - 1);
    for (let index = 1; index < this._nodes.length; index++) {
      const difference =
        (this._nodes[index] as number) -
        (this._nodes[index - 1] as number);
      if (
        Math.abs(difference - spacing) >
        checked * Math.max(1, Math.abs(spacing))
      ) {
        return false;
      }
    }
    return true;
  }

  uniformSpacing(tolerance = 1e-9): number | null {
    if (!this.isUniform(tolerance) || this._nodes.length < 2) {
      return null;
    }
    return (
      ((this._nodes[this._nodes.length - 1] as number) -
        (this._nodes[0] as number)) /
      (this._nodes.length - 1)
    );
  }

  at(index: number): number | undefined {
    return this._cumulative.at(index);
  }

  prefixAt(index: number): number {
    return this._cumulative.prefixAt(index);
  }

  range(startIndex: number, endIndex: number): number {
    return this._cumulative.range(startIndex, endIndex);
  }

  rangeIntegral(startIndex: number, endIndex: number): number {
    return this._cumulative.range(startIndex, endIndex);
  }

  integralByIndex(startIndex: number, endIndex: number): number {
    return this._cumulative.range(startIndex, endIndex);
  }

  prefixRange(startIndex: number, endIndex: number): number {
    return this._cumulative.range(startIndex, endIndex);
  }

  rangeBetween(startIndex: number, endIndex: number): number {
    return this._cumulative.range(startIndex, endIndex);
  }

  cumulativeAt(x: number): number {
    return this._cumulative.cumulativeAt(x);
  }

  integralAt(x: number): number {
    return this._cumulative.integralAt(x);
  }

  atCoordinate(x: number): number {
    return this._cumulative.atCoordinate(x);
  }

  integral(): number;
  integral(low: number, high: number): number;
  integral(low?: number, high?: number): number {
    return this._cumulative.integral(low as number, high as number);
  }

  integrate(): number;
  integrate(low: number, high: number): number;
  integrate(low?: number, high?: number): number {
    return this.integral(low as number, high as number);
  }

  definiteIntegral(low?: number, high?: number): number {
    return this.integral(low as number, high as number);
  }

  integralBetween(low: number, high: number): number {
    return this.integral(low, high);
  }

  between(low: number, high: number): number {
    return this.integral(low, high);
  }

  query(low: number, high: number): number {
    return this.integral(low, high);
  }

  apply(low?: number, high?: number): number {
    if (low === undefined && high === undefined) {
      return this.total;
    }
    return this.integral(low as number, high as number);
  }

  extended(node: number, value: number): SampledIntegration {
    const checkedNode = assertFiniteNumber(node, "node");
    const checkedValue = assertFiniteNumber(value, "value");
    const n = this._nodes.length;
    if (n > 0 && checkedNode <= (this._nodes[n - 1] as number)) {
      throw new RangeError("new node must exceed the last node");
    }
    const nodes = new Float64Array(n + 1);
    nodes.set(this._nodes);
    nodes[n] = checkedNode;
    const values = new Float64Array(n + 1);
    values.set(this._values);
    values[n] = checkedValue;
    return new SampledIntegration(nodes, values, { method: this._method });
  }

  extend(node: number, value: number): SampledIntegration {
    return this.extended(node, value);
  }

  push(node: number, value: number): SampledIntegration {
    const next = this.extended(node, value);
    this._nodes = next._nodes;
    this._values = next._values;
    this._cumulative = next._cumulative;
    return this;
  }

  add(node: number, value: number): SampledIntegration {
    return this.push(node, value);
  }

  valueOf(): number {
    return this.total;
  }

  validate(): true | string {
    if (this._nodes.length !== this._values.length) {
      return "nodes and values must have the same length";
    }
    for (let index = 0; index < this._nodes.length; index++) {
      if (!Number.isFinite(this._nodes[index])) {
        return `node ${index} must be finite`;
      }
      if (
        index > 0 &&
        (this._nodes[index] as number) <=
          (this._nodes[index - 1] as number)
      ) {
        return "nodes must be strictly ascending";
      }
      if (!Number.isFinite(this._values[index])) {
        return `value ${index} must be finite`;
      }
    }
    if (this._method !== "trapezoid" && this._method !== "simpson") {
      return "method must be 'trapezoid' or 'simpson'";
    }
    return this._cumulative.validate();
  }

  serialize(): string {
    return serializeRecord("SampledIntegration", {
      nodes: serializeNumbers(this._nodes),
      values: serializeNumbers(this._values),
      method: this._method,
    });
  }
}

export function sampledIntegration(
  nodesOrCurve:
    | SampledCurve
    | ArrayLike<number>
    | { nodes: ArrayLike<number>; values: ArrayLike<number> },
  valuesOrOptions?:
    | ArrayLike<number>
    | SampledIntegrationOptions
    | SampledIntegrationMethod,
  options?: SampledIntegrationOptions | SampledIntegrationMethod,
): SampledIntegration {
  return new SampledIntegration(nodesOrCurve, valuesOrOptions, options);
}

