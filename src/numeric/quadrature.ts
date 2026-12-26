import {
  parseSerialized,
  readNumber,
  readOptionalInteger,
  readString,
  serializeRecord,
} from "../core/index.ts";
import { BinaryHeap } from "../heaps/index.ts";
import type { SolveStatus } from "./krylov.ts";
import { readSerializedDimension } from "./support.ts";

export interface QuadratureInterval {
  readonly low: number;
  readonly high: number;
  readonly value: number;
  readonly error: number;
  readonly depth: number;
  readonly evaluations: number;
}

export interface QuadratureResult {
  readonly value: number;
  readonly integral: number;
  readonly estimate: number;
  readonly error: number;
  readonly estimatedError: number;
  readonly status: SolveStatus;
  readonly iterations: number;
  readonly refinements: number;
  readonly evaluations: number;
  readonly converged: boolean;
  readonly intervals: readonly QuadratureInterval[];
}

export interface QuadratureOptions {
  /** Absolute error tolerance when provided; default `1e-10`. */
  tolerance?: number;
  /** Alias for `tolerance` when `absoluteTolerance` is omitted. */
  absoluteTolerance?: number;
  /** Alias for `absoluteTolerance`. */
  atol?: number;
  /** Short alias for `tolerance`. */
  tol?: number;
  /** Relative error tolerance; default `1e-10` unless `tolerance` is given alone. */
  relativeTolerance?: number;
  /** Alias for `relativeTolerance`. */
  rtol?: number;
  /** Refinement budget; default `1000`. */
  maxIterations?: number;
  /** Alias for `maxIterations`. */
  maxRefinements?: number;
  /** Maximum number of live intervals; default `maxIterations + initialSubdivisions + 1`. */
  maxIntervals?: number;
  /** Maximum function evaluations; default unbounded. */
  maxEvaluations?: number;
  /** Initial equal-width subintervals; default `1`. */
  initialSubdivisions?: number;
  /** Alias for `initialSubdivisions`. */
  subdivisions?: number;
}

interface ResolvedQuadratureOptions {
  absoluteTolerance: number;
  relativeTolerance: number;
  maxIterations: number;
  maxIntervals: number;
  maxEvaluations: number;
  initialSubdivisions: number;
}

export interface QuadratureRuleEvaluation {
  readonly value: number;
  readonly error: number;
  readonly evaluations: number;
}

const KRONROD_ABSCISSAE = [
  0.9914553711208126,
  0.9491079123427585,
  0.8648644233597691,
  0.7415311855993945,
  0.5860872354676911,
  0.4058451513773972,
  0.2077849550078985,
  0,
] as const;

const KRONROD_WEIGHTS = [
  0.022935322010529225,
  0.06309209262997855,
  0.10479001032225018,
  0.14065325971552592,
  0.1690047266392679,
  0.1903505780647854,
  0.2044329400752989,
  0.20948214108472783,
] as const;

const GAUSS_7_WEIGHTS = [
  0.1294849661688697,
  0.27970539148927667,
  0.38183005050511894,
  0.4179591836734694,
] as const;

const GAUSS_NODE_INDICES = [1, 3, 5, 7] as const;

function assertFunction(value: unknown, name = "f"): (x: number) => number {
  if (typeof value !== "function") {
    throw new TypeError(`${name} must be a function`);
  }
  return value as (x: number) => number;
}

function evaluateFunction(f: (x: number) => number, x: number): number {
  const value = f(x);
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`f(${x}) must return a finite number`);
  }
  return value;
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

function resolveQuadratureOptions(
  options: QuadratureOptions | undefined,
): ResolvedQuadratureOptions {
  const raw = assertOptionsObject(options);
  const explicitTolerance = raw.tolerance ?? raw.tol;
  const absoluteTolerance = resolveNonNegative(
    raw.absoluteTolerance ?? raw.atol ?? explicitTolerance,
    "absoluteTolerance",
    1e-10,
  );
  const relativeTolerance = resolveNonNegative(
    raw.relativeTolerance ?? raw.rtol,
    "relativeTolerance",
    explicitTolerance !== undefined && raw.absoluteTolerance === undefined && raw.atol === undefined
      ? 0
      : 1e-10,
  );
  const maxIterations = resolvePositiveInteger(
    raw.maxIterations ?? raw.maxRefinements,
    "maxIterations",
    1000,
  );
  const initialSubdivisions = resolvePositiveInteger(
    raw.initialSubdivisions ?? raw.subdivisions,
    "initialSubdivisions",
    1,
  );
  const maxIntervals = resolvePositiveInteger(
    raw.maxIntervals,
    "maxIntervals",
    Math.max(maxIterations + initialSubdivisions + 1, 2),
  );
  const maxEvaluationsRaw = raw.maxEvaluations;
  let maxEvaluations = Number.POSITIVE_INFINITY;
  if (maxEvaluationsRaw !== undefined) {
    if (
      typeof maxEvaluationsRaw !== "number" ||
      !Number.isFinite(maxEvaluationsRaw) ||
      !Number.isInteger(maxEvaluationsRaw) ||
      maxEvaluationsRaw <= 0
    ) {
      throw new RangeError("maxEvaluations must be a positive finite integer");
    }
    maxEvaluations = maxEvaluationsRaw;
  }
  return {
    absoluteTolerance,
    relativeTolerance,
    maxIterations,
    maxIntervals,
    maxEvaluations,
    initialSubdivisions,
  };
}

function makeQuadratureResult(
  value: number,
  error: number,
  status: SolveStatus,
  iterations: number,
  evaluations: number,
  intervals: QuadratureInterval[],
): QuadratureResult {
  return {
    value,
    integral: value,
    estimate: value,
    error,
    estimatedError: error,
    status,
    iterations,
    refinements: iterations,
    evaluations,
    converged: status === "converged",
    intervals,
  };
}

function evaluateKronrod(
  f: (x: number) => number,
  low: number,
  high: number,
): QuadratureRuleEvaluation {
  const center = low + (high - low) / 2;
  const half = (high - low) / 2;
  const centerValue = evaluateFunction(f, center);
  const values = new Float64Array(7);
  for (let index = 0; index < 7; index++) {
    const offset = half * (KRONROD_ABSCISSAE[index] as number);
    const plus = evaluateFunction(f, center + offset);
    const minus = evaluateFunction(f, center - offset);
    values[index] = plus + minus;
  }
  let kronrodSum = (KRONROD_WEIGHTS[7] as number) * centerValue;
  for (let index = 0; index < 7; index++) {
    kronrodSum += (KRONROD_WEIGHTS[index] as number) * (values[index] as number);
  }
  let gaussSum = (GAUSS_7_WEIGHTS[3] as number) * centerValue;
  gaussSum += (GAUSS_7_WEIGHTS[0] as number) * (values[1] as number);
  gaussSum += (GAUSS_7_WEIGHTS[1] as number) * (values[3] as number);
  gaussSum += (GAUSS_7_WEIGHTS[2] as number) * (values[5] as number);
  const value = half * kronrodSum;
  const gaussValue = half * gaussSum;
  if (!Number.isFinite(value) || !Number.isFinite(gaussValue)) {
    throw new TypeError("quadrature result must be finite");
  }
  return {
    value,
    error: Math.abs(value - gaussValue),
    evaluations: 15,
  };
}

function computeGaussLegendre(
  order: number,
): { nodes: Float64Array; weights: Float64Array } {
  const nodes = new Float64Array(order);
  const weights = new Float64Array(order);
  const half = Math.ceil(order / 2);
  for (let index = 0; index < half; index++) {
    let z = Math.cos((Math.PI * (index + 0.75)) / (order + 0.5));
    if (index === order - 1 - index) {
      z = 0;
    }
    let derivative = 0;
    for (let iteration = 0; iteration < 100; iteration++) {
      let first = 1;
      let second = 0;
      for (let degree = 1; degree <= order; degree++) {
        const third = second;
        second = first;
        first =
          ((2 * degree - 1) * z * second - (degree - 1) * third) / degree;
      }
      derivative = (order * (z * first - second)) / (z * z - 1);
      if (derivative === 0) {
        break;
      }
      const next = z - first / derivative;
      if (Math.abs(next - z) <= 1e-15 * Math.max(1, Math.abs(next))) {
        z = next;
        break;
      }
      z = next;
    }
    let first = 1;
    let second = 0;
    for (let degree = 1; degree <= order; degree++) {
      const third = second;
      second = first;
      first =
        ((2 * degree - 1) * z * second - (degree - 1) * third) / degree;
    }
    derivative = (order * (z * first - second)) / (z * z - 1);
    const weight = 2 / ((1 - z * z) * derivative * derivative);
    const mirror = order - 1 - index;
    if (index === mirror) {
      nodes[index] = 0;
      weights[index] = weight;
    } else {
      nodes[index] = -z;
      weights[index] = weight;
      nodes[mirror] = z;
      weights[mirror] = weight;
    }
  }
  return { nodes, weights };
}

/** Reusable Gauss-Legendre quadrature rule of a chosen order. */
export class GaussLegendreRule {
  readonly order: number;
  readonly n: number;
  readonly nodeCount: number;
  private readonly _nodes: Float64Array;
  private readonly _weights: Float64Array;

  constructor(order: number) {
    if (typeof order !== "number" || !Number.isInteger(order)) {
      throw new TypeError("order must be an integer");
    }
    if (order <= 0) {
      throw new RangeError("order must be positive");
    }
    if (order > 512) {
      throw new RangeError("order must not exceed 512");
    }
    this.order = order;
    this.n = order;
    this.nodeCount = order;
    const computed = computeGaussLegendre(order);
    this._nodes = computed.nodes;
    this._weights = computed.weights;
  }

  static forOrder(order: number): GaussLegendreRule {
    return new GaussLegendreRule(order);
  }

  get exactDegree(): number {
    return 2 * this.order - 1;
  }

  /** Evaluates the rule and reports its embedded error estimate (zero for Gauss-Legendre). */
  evaluate(
    f: (x: number) => number,
    low: number,
    high: number,
  ): QuadratureRuleEvaluation {
    const fn = assertFunction(f);
    const bounds = validateBounds("gaussLegendre", low, high);
    if (bounds.low === bounds.high) {
      return { value: 0, error: 0, evaluations: 0 };
    }
    const value = this.apply(fn, bounds.low, bounds.high);
    return { value, error: 0, evaluations: this.order };
  }

  get nodes(): Float64Array {
    return this._nodes.slice();
  }

  get weights(): Float64Array {
    return this._weights.slice();
  }

  /** Integrates `f` over `[low, high]` with the stored rule. */
  apply(f: (x: number) => number, low: number, high: number): number {
    const fn = assertFunction(f);
    const bounds = validateBounds("gaussLegendre", low, high);
    if (bounds.low === bounds.high) {
      return 0;
    }
    const center = bounds.low + (bounds.high - bounds.low) / 2;
    const half = (bounds.high - bounds.low) / 2;
    let sum = 0;
    for (let index = 0; index < this.order; index++) {
      sum +=
        (this._weights[index] as number) *
        evaluateFunction(fn, center + half * (this._nodes[index] as number));
    }
    const value = half * sum;
    if (!Number.isFinite(value)) {
      throw new TypeError("quadrature result must be finite");
    }
    return value;
  }

  integrate(f: (x: number) => number, low: number, high: number): QuadratureResult {
    const fn = assertFunction(f);
    const bounds = validateBounds("gaussLegendre", low, high);
    if (bounds.low === bounds.high) {
      return makeQuadratureResult(0, 0, "converged", 0, 0, []);
    }
    const value = this.apply(fn, bounds.low, bounds.high);
    return makeQuadratureResult(
      value,
      0,
      "converged",
      0,
      this.order,
      [
        {
          low: bounds.low,
          high: bounds.high,
          value,
          error: 0,
          depth: 0,
          evaluations: this.order,
        },
      ],
    );
  }

  validate(): true | string {
    if (!Number.isInteger(this.order) || this.order <= 0) {
      return "order must be a positive integer";
    }
    if (this._nodes.length !== this.order || this._weights.length !== this.order) {
      return "node and weight lengths must match order";
    }
    let weightSum = 0;
    for (let index = 0; index < this.order; index++) {
      const node = this._nodes[index] as number;
      const weight = this._weights[index] as number;
      if (!Number.isFinite(node) || node < -1 || node > 1) {
        return `node ${index} must lie in [-1, 1]`;
      }
      if (!Number.isFinite(weight) || weight <= 0) {
        return `weight ${index} must be positive and finite`;
      }
      weightSum += weight;
      if (index > 0 && node <= (this._nodes[index - 1] as number)) {
        return "nodes must be strictly increasing";
      }
    }
    if (Math.abs(weightSum - 2) > 1e-10) {
      return "weights must sum to 2";
    }
    for (let index = 0; index < this.order; index++) {
      const mirror = this.order - 1 - index;
      if (
        Math.abs(
          (this._nodes[index] as number) + (this._nodes[mirror] as number),
        ) > 1e-12
      ) {
        return "nodes must be symmetric about zero";
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("GaussLegendreRule", { order: this.order });
  }

  static deserialize(json: unknown): GaussLegendreRule {
    const record = parseSerialized(json, "GaussLegendreRule");
    const order = readSerializedDimension(record, "order");
    if (order <= 0) {
      throw new TypeError("order must be positive");
    }
    const rule = new GaussLegendreRule(order);
    const validation = rule.validate();
    if (validation !== true) {
      throw new TypeError(`invalid serialized GaussLegendreRule: ${validation}`);
    }
    return rule;
  }
}

/** Fixed 15-point Gauss-Kronrod rule with an embedded 7-point Gauss estimate. */
export class GaussKronrodRule {
  readonly order = 15;
  readonly n = 15;
  readonly gaussOrder = 7;
  readonly nodeCount = 15;
  private readonly _nodes: Float64Array;
  private readonly _weights: Float64Array;
  private readonly _gaussNodes: Float64Array;
  private readonly _gaussWeights: Float64Array;

  constructor() {
    const nodes = new Float64Array(15);
    const weights = new Float64Array(15);
    for (let index = 0; index < 7; index++) {
      const node = KRONROD_ABSCISSAE[index] as number;
      const weight = KRONROD_WEIGHTS[index] as number;
      nodes[index] = -node;
      nodes[14 - index] = node;
      weights[index] = weight;
      weights[14 - index] = weight;
    }
    nodes[7] = 0;
    weights[7] = KRONROD_WEIGHTS[7] as number;
    this._nodes = nodes;
    this._weights = weights;
    const gaussNodes = new Float64Array(7);
    const gaussWeights = new Float64Array(7);
    for (let index = 0; index < 3; index++) {
      const node = KRONROD_ABSCISSAE[GAUSS_NODE_INDICES[index] as number] as number;
      const weight = GAUSS_7_WEIGHTS[index] as number;
      gaussNodes[index] = -node;
      gaussNodes[6 - index] = node;
      gaussWeights[index] = weight;
      gaussWeights[6 - index] = weight;
    }
    gaussNodes[3] = 0;
    gaussWeights[3] = GAUSS_7_WEIGHTS[3] as number;
    this._gaussNodes = gaussNodes;
    this._gaussWeights = gaussWeights;
  }

  get exactDegree(): number {
    return 22;
  }

  get nodes(): Float64Array {
    return this._nodes.slice();
  }

  get weights(): Float64Array {
    return this._weights.slice();
  }

  get gaussNodes(): Float64Array {
    return this._gaussNodes.slice();
  }

  get gaussWeights(): Float64Array {
    return this._gaussWeights.slice();
  }

  evaluate(
    f: (x: number) => number,
    low: number,
    high: number,
  ): QuadratureRuleEvaluation {
    const fn = assertFunction(f);
    const bounds = validateBounds("gaussKronrod", low, high);
    if (bounds.low === bounds.high) {
      return { value: 0, error: 0, evaluations: 0 };
    }
    return evaluateKronrod(fn, bounds.low, bounds.high);
  }

  /** Integrates `f` over `[low, high]` with the stored Kronrod rule. */
  apply(f: (x: number) => number, low: number, high: number): number {
    return this.evaluate(f, low, high).value;
  }

  integrate(f: (x: number) => number, low: number, high: number): QuadratureResult {
    const fn = assertFunction(f);
    const bounds = validateBounds("gaussKronrod", low, high);
    if (bounds.low === bounds.high) {
      return makeQuadratureResult(0, 0, "converged", 0, 0, []);
    }
    const evaluation = evaluateKronrod(fn, bounds.low, bounds.high);
    return makeQuadratureResult(
      evaluation.value,
      evaluation.error,
      "converged",
      0,
      evaluation.evaluations,
      [
        {
          low: bounds.low,
          high: bounds.high,
          value: evaluation.value,
          error: evaluation.error,
          depth: 0,
          evaluations: evaluation.evaluations,
        },
      ],
    );
  }

  validate(): true | string {
    if (this._nodes.length !== 15 || this._weights.length !== 15) {
      return "node and weight lengths must be 15";
    }
    if (this._gaussNodes.length !== 7 || this._gaussWeights.length !== 7) {
      return "Gauss embedded rule lengths must be 7";
    }
    let weightSum = 0;
    for (let index = 0; index < 15; index++) {
      const node = this._nodes[index] as number;
      const weight = this._weights[index] as number;
      if (!Number.isFinite(node) || node < -1 || node > 1) {
        return `node ${index} must lie in [-1, 1]`;
      }
      if (!Number.isFinite(weight) || weight <= 0) {
        return `weight ${index} must be positive and finite`;
      }
      weightSum += weight;
      if (index > 0 && node <= (this._nodes[index - 1] as number)) {
        return "nodes must be strictly increasing";
      }
    }
    if (Math.abs(weightSum - 2) > 1e-10) {
      return "Kronrod weights must sum to 2";
    }
    let gaussSum = 0;
    for (let index = 0; index < 7; index++) {
      const weight = this._gaussWeights[index] as number;
      if (!Number.isFinite(weight) || weight <= 0) {
        return `Gauss weight ${index} must be positive and finite`;
      }
      gaussSum += weight;
    }
    if (Math.abs(gaussSum - 2) > 1e-10) {
      return "Gauss weights must sum to 2";
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("GaussKronrodRule", { order: 15 });
  }

  static deserialize(json: unknown): GaussKronrodRule {
    const record = parseSerialized(json, "GaussKronrodRule");
    const order = readSerializedDimension(record, "order");
    if (order !== 15) {
      throw new TypeError("only the 15-point GaussKronrodRule is supported");
    }
    const rule = new GaussKronrodRule();
    const validation = rule.validate();
    if (validation !== true) {
      throw new TypeError(`invalid serialized GaussKronrodRule: ${validation}`);
    }
    return rule;
  }
}

function validateBounds(
  name: string,
  low: number,
  high: number,
): { low: number; high: number } {
  if (typeof low !== "number" || !Number.isFinite(low)) {
    throw new TypeError(`${name}: low must be a finite number`);
  }
  if (typeof high !== "number" || !Number.isFinite(high)) {
    throw new TypeError(`${name}: high must be a finite number`);
  }
  if (low > high) {
    throw new RangeError(`${name}: low must not exceed high`);
  }
  return { low, high };
}

interface AdaptiveInterval extends QuadratureInterval {
  readonly sequence: number;
}

/** Adaptive Gauss-Kronrod quadrature plan with a reusable configuration. */
export class AdaptiveQuadrature {
  readonly absoluteTolerance: number;
  readonly relativeTolerance: number;
  readonly maxIterations: number;
  readonly maxIntervals: number;
  readonly maxEvaluations: number;
  readonly initialSubdivisions: number;
  private readonly _options: ResolvedQuadratureOptions;

  constructor(options: QuadratureOptions = {}) {
    this._options = resolveQuadratureOptions(options);
    this.absoluteTolerance = this._options.absoluteTolerance;
    this.relativeTolerance = this._options.relativeTolerance;
    this.maxIterations = this._options.maxIterations;
    this.maxIntervals = this._options.maxIntervals;
    this.maxEvaluations = this._options.maxEvaluations;
    this.initialSubdivisions = this._options.initialSubdivisions;
  }

  static fromOptions(options?: QuadratureOptions): AdaptiveQuadrature {
    return new AdaptiveQuadrature(options);
  }

  integrate(
    f: (x: number) => number,
    low: number,
    high: number,
    options?: QuadratureOptions,
  ): QuadratureResult {
    const fn = assertFunction(f);
    const bounds = validateBounds("adaptiveQuadrature", low, high);
    const config = resolveQuadratureOptions({
      absoluteTolerance:
        options?.absoluteTolerance ??
        options?.atol ??
        options?.tolerance ??
        options?.tol ??
        this.absoluteTolerance,
      relativeTolerance: options?.relativeTolerance ?? options?.rtol ??
        ((options?.tolerance !== undefined || options?.tol !== undefined) &&
        options?.absoluteTolerance === undefined &&
        options?.atol === undefined
          ? 0
          : this.relativeTolerance),
      maxIterations: options?.maxIterations ?? options?.maxRefinements ?? this.maxIterations,
      maxIntervals: options?.maxIntervals ?? this.maxIntervals,
      maxEvaluations:
        options?.maxEvaluations ??
        (Number.isFinite(this.maxEvaluations) ? this.maxEvaluations : undefined),
      initialSubdivisions: options?.initialSubdivisions ?? options?.subdivisions ?? this.initialSubdivisions,
    });
    if (bounds.low === bounds.high) {
      return makeQuadratureResult(0, 0, "converged", 0, 0, []);
    }
    return runAdaptiveQuadrature(fn, bounds.low, bounds.high, config);
  }

  validate(): true | string {
    if (!Number.isFinite(this.absoluteTolerance) || this.absoluteTolerance < 0) {
      return "absoluteTolerance must be a non-negative finite number";
    }
    if (!Number.isFinite(this.relativeTolerance) || this.relativeTolerance < 0) {
      return "relativeTolerance must be a non-negative finite number";
    }
    if (!Number.isInteger(this.maxIterations) || this.maxIterations <= 0) {
      return "maxIterations must be a positive integer";
    }
    if (!Number.isInteger(this.maxIntervals) || this.maxIntervals <= 0) {
      return "maxIntervals must be a positive integer";
    }
    if (
      Number.isFinite(this.maxEvaluations) &&
      (!Number.isInteger(this.maxEvaluations) || this.maxEvaluations <= 0)
    ) {
      return "maxEvaluations must be a positive finite integer";
    }
    if (!Number.isInteger(this.initialSubdivisions) || this.initialSubdivisions <= 0) {
      return "initialSubdivisions must be a positive integer";
    }
    return true;
  }

  serialize(): string {
    const payload: Record<string, unknown> = {
      absoluteTolerance: this.absoluteTolerance,
      relativeTolerance: this.relativeTolerance,
      maxIterations: this.maxIterations,
      maxIntervals: this.maxIntervals,
      initialSubdivisions: this.initialSubdivisions,
    };
    if (Number.isFinite(this.maxEvaluations)) {
      payload.maxEvaluations = this.maxEvaluations;
    }
    return serializeRecord("AdaptiveQuadrature", payload);
  }

  static deserialize(json: unknown): AdaptiveQuadrature {
    const record = parseSerialized(json, "AdaptiveQuadrature");
    const options: QuadratureOptions = {
      absoluteTolerance: readNumber(record, "absoluteTolerance"),
      relativeTolerance: readNumber(record, "relativeTolerance"),
      maxIterations: readNumber(record, "maxIterations"),
      maxIntervals: readNumber(record, "maxIntervals"),
      initialSubdivisions: readNumber(record, "initialSubdivisions"),
    };
    const maxEvaluations = readOptionalInteger(record, "maxEvaluations");
    if (maxEvaluations !== undefined) {
      options.maxEvaluations = maxEvaluations;
    }
    const instance = new AdaptiveQuadrature(options);
    const validation = instance.validate();
    if (validation !== true) {
      throw new TypeError(`invalid serialized AdaptiveQuadrature: ${validation}`);
    }
    return instance;
  }
}

function runAdaptiveQuadrature(
  f: (x: number) => number,
  low: number,
  high: number,
  config: ResolvedQuadratureOptions,
): QuadratureResult {
  const heap = new BinaryHeap<AdaptiveInterval>(
    (left, right) => right.error - left.error || left.sequence - right.sequence,
  );
  const allIntervals: AdaptiveInterval[] = [];
  let sequence = 0;
  let evaluations = 0;
  let totalValue = 0;
  let totalError = 0;
  const initialCount = config.initialSubdivisions;
  for (let index = 0; index < initialCount; index++) {
    const left = low + ((high - low) * index) / initialCount;
    const right = index === initialCount - 1
      ? high
      : low + ((high - low) * (index + 1)) / initialCount;
    if (right < left) {
      continue;
    }
    const evaluation = evaluateKronrod(f, left, right);
    evaluations += evaluation.evaluations;
    const interval: AdaptiveInterval = {
      low: left,
      high: right,
      value: evaluation.value,
      error: evaluation.error,
      depth: 0,
      evaluations: evaluation.evaluations,
      sequence: sequence++,
    };
    heap.push(interval);
    allIntervals.push(interval);
    totalValue += evaluation.value;
    totalError += evaluation.error;
  }
  let refinements = 0;
  let status: SolveStatus = "converged";
  const allowed = (): number =>
    Math.max(
      config.absoluteTolerance,
      config.relativeTolerance * Math.abs(totalValue),
    );
  if (totalError > allowed()) {
    status = "maxIterations";
  }
  while (totalError > allowed() && refinements < config.maxIterations) {
    if (initialCount + refinements >= config.maxIntervals) {
      status = "maxIterations";
      break;
    }
    if (evaluations + 30 > config.maxEvaluations) {
      status = "maxIterations";
      break;
    }
    const worst = heap.pop();
    if (worst === undefined) {
      break;
    }
    const midpoint = worst.low + (worst.high - worst.low) / 2;
    if (midpoint <= worst.low || midpoint >= worst.high) {
      heap.push(worst);
      status = "stagnated";
      break;
    }
    totalValue -= worst.value;
    totalError -= worst.error;
    const leftEvaluation = evaluateKronrod(f, worst.low, midpoint);
    const rightEvaluation = evaluateKronrod(f, midpoint, worst.high);
    evaluations += leftEvaluation.evaluations + rightEvaluation.evaluations;
    const leftInterval: AdaptiveInterval = {
      low: worst.low,
      high: midpoint,
      value: leftEvaluation.value,
      error: leftEvaluation.error,
      depth: worst.depth + 1,
      evaluations: leftEvaluation.evaluations,
      sequence: sequence++,
    };
    const rightInterval: AdaptiveInterval = {
      low: midpoint,
      high: worst.high,
      value: rightEvaluation.value,
      error: rightEvaluation.error,
      depth: worst.depth + 1,
      evaluations: rightEvaluation.evaluations,
      sequence: sequence++,
    };
    heap.push(leftInterval);
    heap.push(rightInterval);
    allIntervals.push(leftInterval, rightInterval);
    totalValue += leftEvaluation.value + rightEvaluation.value;
    totalError += leftEvaluation.error + rightEvaluation.error;
    refinements++;
    if (!Number.isFinite(totalValue) || !Number.isFinite(totalError)) {
      status = "breakdown";
      break;
    }
  }
  if (totalError <= allowed()) {
    status = "converged";
  } else if (status === "converged") {
    status = "maxIterations";
  }
  // Keep the live intervals only, sorted by position for deterministic output.
  const live: AdaptiveInterval[] = [];
  while (!heap.isEmpty()) {
    const interval = heap.pop();
    if (interval !== undefined) {
      live.push(interval);
    }
  }
  live.sort((left, right) => left.low - right.low || left.high - right.high);
  return makeQuadratureResult(
    totalValue,
    totalError,
    status,
    refinements,
    evaluations,
    live,
  );
}

/** Create a reusable Gauss-Legendre rule. */
export function gaussLegendreRule(order: number): GaussLegendreRule {
  return new GaussLegendreRule(order);
}

/** Create the fixed 15-point Gauss-Kronrod rule. */
export function gaussKronrodRule(): GaussKronrodRule {
  return new GaussKronrodRule();
}

/** Integrate with a fixed Gauss-Legendre rule. */
export function gaussLegendre(
  order: number,
): GaussLegendreRule;
export function gaussLegendre(
  f: (x: number) => number,
  low: number,
  high: number,
  orderOrOptions?: number | { order?: number },
): QuadratureResult;
export function gaussLegendre(
  first: number | ((x: number) => number),
  low?: number,
  high?: number,
  orderOrOptions?: number | { order?: number },
): GaussLegendreRule | QuadratureResult {
  if (typeof first === "number") {
    return new GaussLegendreRule(first);
  }
  let order = 8;
  if (typeof orderOrOptions === "number") {
    order = orderOrOptions;
  } else if (orderOrOptions !== undefined) {
    if (orderOrOptions === null || typeof orderOrOptions !== "object") {
      throw new TypeError("options must be an object");
    }
    if (orderOrOptions.order !== undefined) {
      order = orderOrOptions.order;
    }
  }
  const rule = new GaussLegendreRule(order);
  return rule.integrate(first, low as number, high as number);
}

/** Integrate with the fixed 15-point Gauss-Kronrod rule. */
export function gaussKronrod(): GaussKronrodRule;
export function gaussKronrod(
  f: (x: number) => number,
  low: number,
  high: number,
): QuadratureResult;
export function gaussKronrod(
  first?: (x: number) => number,
  low?: number,
  high?: number,
): GaussKronrodRule | QuadratureResult {
  const rule = new GaussKronrodRule();
  if (first === undefined) {
    return rule;
  }
  return rule.integrate(first, low as number, high as number);
}

/** Adaptive Gauss-Kronrod quadrature refining the worst interval first. */
export function adaptiveQuadrature(
  f: (x: number) => number,
  low: number,
  high: number,
  options?: QuadratureOptions,
): QuadratureResult {
  return new AdaptiveQuadrature(options).integrate(f, low, high);
}

export const adaptiveGaussKronrod = adaptiveQuadrature;
export const integrate = adaptiveQuadrature;
export const quadrature = adaptiveQuadrature;
