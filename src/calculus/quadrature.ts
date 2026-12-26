import {
  parseSerialized,
  readNumber,
  readOptionalInteger,
  serializeRecord,
} from "../core/index.ts";
import {
  AdaptiveQuadrature,
  GaussKronrodRule,
  GaussLegendreRule,
  adaptiveGaussKronrod,
  adaptiveQuadrature,
  gaussKronrod,
  gaussKronrodRule,
  gaussLegendre,
  gaussLegendreRule,
  integrate,
  quadrature,
} from "../numeric/quadrature.ts";
import type {
  QuadratureInterval,
  QuadratureOptions,
  QuadratureResult,
  QuadratureRuleEvaluation,
} from "../numeric/quadrature.ts";
import type { Serializable } from "../core/index.ts";
import { RichardsonTable } from "./richardson.ts";
import {
  assertFiniteNumber,
  assertOptionsObject,
  assertPositiveInteger,
  isArrayLike,
  readFiniteArray,
  readOptionalBoolean,
  readOptionalNonNegative,
  readOptionalPositiveInteger,
  serializeNumbers,
  solveLinearSystem,
  type CalculusStatus,
  type RealFunction,
} from "./support.ts";

export {
  AdaptiveQuadrature,
  GaussKronrodRule,
  GaussLegendreRule,
  adaptiveGaussKronrod,
  adaptiveQuadrature,
  gaussKronrod,
  gaussKronrodRule,
  gaussLegendre,
  gaussLegendreRule,
  integrate,
  quadrature,
};
export type {
  QuadratureInterval,
  QuadratureOptions,
  QuadratureResult,
  QuadratureRuleEvaluation,
};

/**
 * Shared contract for reusable quadrature rules on the reference interval
 * `[-1, 1]`. `apply` maps the stored nodes affinely onto `[low, high]`.
 */
export interface QuadratureRule extends Serializable {
  readonly order: number;
  readonly n: number;
  readonly nodeCount: number;
  readonly exactDegree: number;
  readonly nodes: Float64Array;
  readonly weights: Float64Array;
  apply(f: RealFunction, low: number, high: number): number;
  validate(): true | string;
}

export function isQuadratureRule(value: unknown): value is QuadratureRule {
  if (value === null || typeof value !== "object") {
    return false;
  }
  const candidate = value as Partial<QuadratureRule>;
  return (
    typeof candidate.order === "number" &&
    Number.isInteger(candidate.order) &&
    candidate.order > 0 &&
    typeof candidate.exactDegree === "number" &&
    (candidate.nodes instanceof Float64Array || isArrayLike(candidate.nodes)) &&
    (candidate.weights instanceof Float64Array ||
      isArrayLike(candidate.weights)) &&
    typeof candidate.apply === "function" &&
    typeof candidate.validate === "function" &&
    typeof candidate.serialize === "function"
  );
}

function assertRuleFunction(value: unknown, name = "f"): RealFunction {
  if (typeof value !== "function") {
    throw new TypeError(`${name} must be a function`);
  }
  return value as RealFunction;
}

function evaluateIntegrand(f: RealFunction, x: number): number {
  const value = f(x);
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`f(${x}) must return a finite number`);
  }
  return value;
}

function validateIntegrationBounds(
  name: string,
  low: number,
  high: number,
): { low: number; high: number } {
  const checkedLow = assertFiniteNumber(low, "low");
  const checkedHigh = assertFiniteNumber(high, "high");
  if (checkedLow > checkedHigh) {
    throw new RangeError(`${name}: low must not exceed high`);
  }
  return { low: checkedLow, high: checkedHigh };
}

function makeQuadratureResult(
  value: number,
  error: number,
  status: CalculusStatus,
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

export interface NewtonCotesRuleOptions {
  /** Number of closed equally spaced nodes; default `2` (trapezoid). */
  order?: number;
  /** Alias for `order`. */
  n?: number;
  /** Alias for `order`. */
  nodes?: number;
}

const NEWTON_COTES_MAX_ORDER = 10;

function computeNewtonCotes(
  order: number,
): { nodes: Float64Array; weights: Float64Array; exactDegree: number } {
  const nodes = new Float64Array(order);
  const weights = new Float64Array(order);
  if (order === 1) {
    nodes[0] = 0;
    weights[0] = 2;
    return { nodes, weights, exactDegree: 1 };
  }
  for (let index = 0; index < order; index++) {
    const node = -1 + (2 * index) / (order - 1);
    nodes[index] = node === 0 ? 0 : node;
  }
  const matrix = new Float64Array(order * order);
  const rhs = new Float64Array(order);
  for (let degree = 0; degree < order; degree++) {
    for (let column = 0; column < order; column++) {
      const node = nodes[column] as number;
      matrix[degree * order + column] =
        degree === 0 ? 1 : Math.pow(node, degree);
    }
    rhs[degree] =
      degree % 2 === 1 ? 0 : 2 / (degree + 1);
  }
  const solved = solveLinearSystem(
    matrix,
    rhs,
    order,
    "newtonCotes rule",
  );
  weights.set(solved);
  // Symmetrize to remove roundoff from the Vandermonde solve.
  for (let index = 0; index < order >> 1; index++) {
    const mirror = order - 1 - index;
    const average =
      ((weights[index] as number) + (weights[mirror] as number)) / 2;
    weights[index] = average;
    weights[mirror] = average;
  }
  const exactDegree = order % 2 === 1 ? order : order - 1;
  return { nodes, weights, exactDegree };
}

/** Closed Newton-Cotes rule with equally spaced nodes on `[-1, 1]`. */
export class NewtonCotesRule implements QuadratureRule {
  readonly order: number;
  readonly n: number;
  readonly nodeCount: number;
  private readonly _nodes: Float64Array;
  private readonly _weights: Float64Array;
  private readonly _exactDegree: number;

  constructor(
    orderOrOptions: number | NewtonCotesRuleOptions = 2,
  ) {
    let order: number;
    if (typeof orderOrOptions === "number") {
      order = orderOrOptions;
    } else {
      const raw = assertOptionsObject(orderOrOptions, "options");
      const value = raw.order ?? raw.n ?? raw.nodes ?? 2;
      order = value as number;
    }
    if (typeof order !== "number" || !Number.isInteger(order)) {
      throw new TypeError("order must be an integer");
    }
    if (order <= 0) {
      throw new RangeError("order must be positive");
    }
    if (order > NEWTON_COTES_MAX_ORDER) {
      throw new RangeError(
        `order must not exceed ${NEWTON_COTES_MAX_ORDER}`,
      );
    }
    const computed = computeNewtonCotes(order);
    this.order = order;
    this.n = order;
    this.nodeCount = order;
    this._nodes = computed.nodes;
    this._weights = computed.weights;
    this._exactDegree = computed.exactDegree;
  }

  static forOrder(order: number): NewtonCotesRule {
    return new NewtonCotesRule(order);
  }

  static fromOrder(order: number): NewtonCotesRule {
    return new NewtonCotesRule(order);
  }

  get exactDegree(): number {
    return this._exactDegree;
  }

  get nodes(): Float64Array {
    return this._nodes.slice();
  }

  get weights(): Float64Array {
    return this._weights.slice();
  }

  /** Integrates `f` over `[low, high]` with the stored rule. */
  apply(f: RealFunction, low: number, high: number): number {
    const fn = assertRuleFunction(f);
    const bounds = validateIntegrationBounds("newtonCotes", low, high);
    if (bounds.low === bounds.high) {
      return 0;
    }
    const center = bounds.low + (bounds.high - bounds.low) / 2;
    const half = (bounds.high - bounds.low) / 2;
    let sum = 0;
    for (let index = 0; index < this.order; index++) {
      sum +=
        (this._weights[index] as number) *
        evaluateIntegrand(fn, center + half * (this._nodes[index] as number));
    }
    const value = half * sum;
    if (!Number.isFinite(value)) {
      throw new TypeError("quadrature result must be finite");
    }
    return value;
  }

  evaluate(
    f: RealFunction,
    low: number,
    high: number,
  ): QuadratureRuleEvaluation {
    const bounds = validateIntegrationBounds("newtonCotes", low, high);
    if (bounds.low === bounds.high) {
      return { value: 0, error: 0, evaluations: 0 };
    }
    const value = this.apply(f, bounds.low, bounds.high);
    return { value, error: 0, evaluations: this.order };
  }

  integrate(
    f: RealFunction,
    low: number,
    high: number,
  ): QuadratureResult {
    const bounds = validateIntegrationBounds("newtonCotes", low, high);
    if (bounds.low === bounds.high) {
      return makeQuadratureResult(0, 0, "converged", 0, 0, []);
    }
    const value = this.apply(f, bounds.low, bounds.high);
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
    if (
      this._nodes.length !== this.order ||
      this._weights.length !== this.order
    ) {
      return "node and weight lengths must match order";
    }
    let weightSum = 0;
    for (let index = 0; index < this.order; index++) {
      const node = this._nodes[index] as number;
      const weight = this._weights[index] as number;
      if (!Number.isFinite(node) || node < -1 || node > 1) {
        return `node ${index} must lie in [-1, 1]`;
      }
      if (!Number.isFinite(weight)) {
        return `weight ${index} must be finite`;
      }
      weightSum += weight;
      if (index > 0 && node <= (this._nodes[index - 1] as number)) {
        return "nodes must be strictly increasing";
      }
    }
    if (Math.abs(weightSum - 2) > 1e-9) {
      return "weights must sum to 2";
    }
    for (let degree = 0; degree <= this._exactDegree; degree++) {
      let moment = 0;
      for (let index = 0; index < this.order; index++) {
        moment +=
          (this._weights[index] as number) *
          Math.pow(this._nodes[index] as number, degree);
      }
      const expected = degree % 2 === 1 ? 0 : 2 / (degree + 1);
      if (Math.abs(moment - expected) > 1e-7 * Math.max(1, Math.abs(expected))) {
        return `moment ${degree} does not match the exact polynomial integral`;
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("NewtonCotesRule", { order: this.order });
  }

  static deserialize(json: unknown): NewtonCotesRule {
    const record = parseSerialized(json, "NewtonCotesRule");
    const order = readNumber(record, "order");
    if (!Number.isInteger(order) || order <= 0) {
      throw new TypeError("order must be a positive integer");
    }
    const rule = new NewtonCotesRule(order);
    const validation = rule.validate();
    if (validation !== true) {
      throw new TypeError(`invalid serialized NewtonCotesRule: ${validation}`);
    }
    return rule;
  }
}

function resolveNamedRule(
  kind: string,
  ruleOrder: number | undefined,
): QuadratureRule {
  const normalized = kind.toLowerCase().replace(/[\s_-]/g, "");
  switch (normalized) {
    case "gausslegendre":
    case "legendre":
      return new GaussLegendreRule(ruleOrder ?? 8);
    case "gausskronrod":
    case "kronrod":
      if (ruleOrder !== undefined && ruleOrder !== 15) {
        throw new RangeError("only the 15-point GaussKronrodRule is supported");
      }
      return new GaussKronrodRule();
    case "newtoncotes":
    case "newton":
    case "closednewtoncotes":
      return new NewtonCotesRule(ruleOrder ?? 2);
    case "trapezoid":
    case "trapezoidal":
    case "trap":
      if (ruleOrder !== undefined && ruleOrder !== 2) {
        throw new RangeError("trapezoid rule has order 2");
      }
      return new NewtonCotesRule(2);
    case "midpoint":
      if (ruleOrder !== undefined && ruleOrder !== 1) {
        throw new RangeError("midpoint rule has order 1");
      }
      return new NewtonCotesRule(1);
    case "simpson":
    case "simpsons":
      if (ruleOrder !== undefined && ruleOrder !== 3) {
        throw new RangeError("Simpson rule has order 3");
      }
      return new NewtonCotesRule(3);
    case "simpson38":
    case "simpson3/8":
    case "threeeighths":
      if (ruleOrder !== undefined && ruleOrder !== 4) {
        throw new RangeError("Simpson 3/8 rule has order 4");
      }
      return new NewtonCotesRule(4);
    case "boole":
      if (ruleOrder !== undefined && ruleOrder !== 5) {
        throw new RangeError("Boole rule has order 5");
      }
      return new NewtonCotesRule(5);
    default:
      throw new TypeError(`unknown quadrature rule '${kind}'`);
  }
}

function resolveRuleInput(
  value: unknown,
  ruleOrder: number | undefined,
): QuadratureRule {
  if (value === undefined) {
    return new GaussLegendreRule(ruleOrder ?? 8);
  }
  if (typeof value === "number") {
    return new GaussLegendreRule(
      readOptionalPositiveInteger(value, "rule", ruleOrder ?? 8),
    );
  }
  if (typeof value === "string") {
    return resolveNamedRule(value, ruleOrder);
  }
  if (isQuadratureRule(value)) {
    return value;
  }
  throw new TypeError(
    "rule must be a QuadratureRule, rule name, or rule order",
  );
}

export interface CompositeQuadratureOptions {
  /** Rule instance or named rule; default `GaussLegendreRule(8)`. */
  rule?: QuadratureRule | string;
  /** Rule order when a named rule is used. */
  ruleOrder?: number;
  /** Alias for `ruleOrder`; ignored when a rule instance is given. */
  order?: number;
  /** Number of equal panels; default `1`. */
  panels?: number;
  /** Alias for `panels`. */
  subdivisions?: number;
  /** Alias for `panels`. */
  subintervals?: number;
  /** Alias for `panels`. */
  intervals?: number;
  /** Alias for `panels`. */
  panelCount?: number;
}

function resolvePanelCount(raw: Record<string, unknown>): number {
  const panels =
    raw.panels ??
    raw.subdivisions ??
    raw.subintervals ??
    raw.intervals ??
    raw.panelCount ??
    1;
  return assertPositiveInteger(panels, "panels");
}

/** Fixed-budget composite quadrature: one rule applied to equal panels. */
export class CompositeQuadrature implements Serializable {
  readonly rule: QuadratureRule;
  readonly panels: number;
  readonly panelCount: number;
  readonly subdivisions: number;
  readonly ruleName: string | null;

  constructor(
    ruleOrOptions?:
      | QuadratureRule
      | CompositeQuadratureOptions
      | string
      | number,
    panels?: number,
  ) {
    if (ruleOrOptions !== undefined && isQuadratureRule(ruleOrOptions)) {
      this.rule = ruleOrOptions;
      this.panels = readOptionalPositiveInteger(panels, "panels", 1);
      this.ruleName = null;
    } else if (typeof ruleOrOptions === "string") {
      this.rule = resolveNamedRule(ruleOrOptions, undefined);
      this.panels = readOptionalPositiveInteger(panels, "panels", 1);
      this.ruleName = ruleOrOptions;
    } else if (typeof ruleOrOptions === "number") {
      this.rule = new GaussLegendreRule(ruleOrOptions);
      this.panels = readOptionalPositiveInteger(panels, "panels", 1);
      this.ruleName = "gaussLegendre";
    } else {
      const raw = assertOptionsObject(ruleOrOptions, "options");
      this.panels = resolvePanelCount(raw);
      const orderValue = raw.ruleOrder ?? raw.order;
      const ruleOrder =
        orderValue === undefined
          ? undefined
          : assertPositiveInteger(orderValue, "order");
      this.rule = resolveRuleInput(raw.rule, ruleOrder);
      this.ruleName = typeof raw.rule === "string" ? raw.rule : null;
    }
    this.panelCount = this.panels;
    this.subdivisions = this.panels;
  }

  static fromRule(
    rule: QuadratureRule,
    panels = 1,
  ): CompositeQuadrature {
    return new CompositeQuadrature(rule, panels);
  }

  static fromOptions(options?: CompositeQuadratureOptions): CompositeQuadrature {
    return new CompositeQuadrature(options);
  }

  get order(): number {
    return this.rule.order;
  }

  get nodeCount(): number {
    return this.rule.nodeCount ?? this.rule.n ?? this.rule.order;
  }

  get exactDegree(): number {
    return this.rule.exactDegree;
  }

  get nodes(): Float64Array {
    return this.rule.nodes;
  }

  get weights(): Float64Array {
    return this.rule.weights;
  }

  /** Integrates `f` over `[low, high]` and returns the fixed-budget report. */
  integrate(
    f: RealFunction,
    low: number,
    high: number,
  ): QuadratureResult {
    const fn = assertRuleFunction(f);
    const bounds = validateIntegrationBounds("compositeQuadrature", low, high);
    if (bounds.low === bounds.high) {
      return makeQuadratureResult(0, 0, "converged", 0, 0, []);
    }
    const intervals: QuadratureInterval[] = [];
    const evaluationMethod = this.rule as Partial<QuadratureRule> & {
      evaluate?: (
        f: RealFunction,
        low: number,
        high: number,
      ) => QuadratureRuleEvaluation;
    };
    const hasEvaluate = typeof evaluationMethod.evaluate === "function";
    let totalValue = 0;
    let totalError = 0;
    let evaluations = 0;
    for (let panel = 0; panel < this.panels; panel++) {
      const left =
        panel === 0
          ? bounds.low
          : bounds.low +
            ((bounds.high - bounds.low) * panel) / this.panels;
      const right =
        panel === this.panels - 1
          ? bounds.high
          : bounds.low +
            ((bounds.high - bounds.low) * (panel + 1)) / this.panels;
      let value: number;
      let error: number;
      let panelEvaluations: number;
      if (hasEvaluate) {
        const evaluated = (evaluationMethod.evaluate as (
          f: RealFunction,
          low: number,
          high: number,
        ) => QuadratureRuleEvaluation)(fn, left, right);
        value = evaluated.value;
        error = evaluated.error;
        panelEvaluations = evaluated.evaluations;
      } else {
        value = this.rule.apply(fn, left, right);
        error = 0;
        panelEvaluations = this.rule.order;
      }
      if (!Number.isFinite(value) || !Number.isFinite(error)) {
        throw new TypeError("quadrature result must be finite");
      }
      totalValue += value;
      totalError += error;
      evaluations += panelEvaluations;
      intervals.push({
        low: left,
        high: right,
        value,
        error,
        depth: 0,
        evaluations: panelEvaluations,
      });
    }
    return makeQuadratureResult(
      totalValue,
      totalError,
      "converged",
      this.panels,
      evaluations,
      intervals,
    );
  }

  evaluate(
    f: RealFunction,
    low: number,
    high: number,
  ): QuadratureResult {
    return this.integrate(f, low, high);
  }

  apply(f: RealFunction, low: number, high: number): number {
    return this.integrate(f, low, high).value;
  }

  validate(): true | string {
    if (!isQuadratureRule(this.rule)) {
      return "rule must be a QuadratureRule";
    }
    const ruleValidation = this.rule.validate();
    if (ruleValidation !== true) {
      return `rule invalid: ${ruleValidation}`;
    }
    if (!Number.isInteger(this.panels) || this.panels <= 0) {
      return "panels must be a positive integer";
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("CompositeQuadrature", {
      rule: JSON.parse(serializeRule(this.rule)),
      panels: this.panels,
    });
  }

  static deserialize(json: unknown): CompositeQuadrature {
    const record = parseSerialized(json, "CompositeQuadrature");
    const panels = readOptionalInteger(record, "panels") ?? 1;
    if (panels <= 0) {
      throw new TypeError("panels must be a positive integer");
    }
    const rule = deserializeRule(record.rule);
    const instance = new CompositeQuadrature(rule, panels);
    const validation = instance.validate();
    if (validation !== true) {
      throw new TypeError(
        `invalid serialized CompositeQuadrature: ${validation}`,
      );
    }
    return instance;
  }
}

function serializeRule(rule: QuadratureRule): string {
  if (
    rule instanceof GaussLegendreRule ||
    rule instanceof GaussKronrodRule ||
    rule instanceof NewtonCotesRule
  ) {
    return rule.serialize();
  }
  throw new TypeError(
    "only GaussLegendreRule, GaussKronrodRule, and NewtonCotesRule can be serialized",
  );
}

function deserializeRule(value: unknown): QuadratureRule {
  let record: unknown = value;
  if (typeof value === "string") {
    try {
      record = JSON.parse(value);
    } catch {
      throw new TypeError("serialized rule must be valid JSON");
    }
  }
  if (record === null || typeof record !== "object" || Array.isArray(record)) {
    throw new TypeError("serialized rule must be an object");
  }
  const type = (record as Record<string, unknown>).type;
  if (type === "GaussLegendreRule") {
    return GaussLegendreRule.deserialize(record);
  }
  if (type === "GaussKronrodRule") {
    return GaussKronrodRule.deserialize(record);
  }
  if (type === "NewtonCotesRule") {
    return NewtonCotesRule.deserialize(record);
  }
  throw new TypeError("unknown serialized quadrature rule type");
}

export interface RombergTableOptions {
  /** Maximum number of trapezoid/enrichment levels; default `8`. */
  levels?: number;
  /** Alias for `levels`. */
  maxLevels?: number;
  /** Absolute tolerance; default `1e-10` when no tolerance options are given. */
  absoluteTolerance?: number;
  /** Alias for `absoluteTolerance`. */
  atol?: number;
  /** Alias for `tolerance`. */
  tolerance?: number;
  /** Short alias for `tolerance`. */
  tol?: number;
  /** Relative tolerance; default `1e-10` unless `tolerance` is given alone. */
  relativeTolerance?: number;
  /** Alias for `relativeTolerance`. */
  rtol?: number;
  /** Trapezoid refinement factor; integer at least `2`; default `2`. */
  factor?: number;
  /** Lower endpoint when constructing from a function. */
  low?: number;
  /** Upper endpoint when constructing from a function. */
  high?: number;
  /** Alias for `low`. */
  a?: number;
  /** Alias for `high`. */
  b?: number;
  /** Function to integrate; only used by the options constructor. */
  f?: RealFunction;
  /** Alias for `f`. */
  function?: RealFunction;
  /** Precomputed trapezoid estimates, one per refinement level. */
  values?: ArrayLike<number>;
  /** Stop as soon as the diagonal error meets the tolerance; default true when tolerance options are provided. */
  earlyStop?: boolean;
  /** Richardson error-expansion order; fixed to `2` for Romberg. */
  order?: number;
}

interface ResolvedRombergOptions {
  levels: number;
  factor: number;
  absoluteTolerance: number;
  relativeTolerance: number;
  toleranceSpecified: boolean;
  earlyStop: boolean;
}

function resolveRombergOptions(
  raw: Record<string, unknown>,
): ResolvedRombergOptions {
  const rawLevels = raw.levels ?? raw.maxLevels;
  const levels =
    rawLevels === undefined
      ? 8
      : assertPositiveInteger(rawLevels, "levels");
  if (
    raw.order !== undefined &&
    (typeof raw.order !== "number" || raw.order !== 2)
  ) {
    throw new RangeError("RombergTable error order is fixed at 2");
  }
  const factor =
    raw.factor === undefined
      ? 2
      : assertPositiveInteger(raw.factor, "factor");
  if (factor < 2) {
    throw new RangeError("factor must be at least 2");
  }
  const explicitTolerance = raw.tolerance ?? raw.tol;
  const toleranceSpecified =
    explicitTolerance !== undefined ||
    raw.absoluteTolerance !== undefined ||
    raw.atol !== undefined ||
    raw.relativeTolerance !== undefined ||
    raw.rtol !== undefined;
  const absoluteTolerance = readOptionalNonNegative(
    raw.absoluteTolerance ?? raw.atol ?? explicitTolerance,
    "absoluteTolerance",
    1e-10,
  );
  const relativeTolerance = readOptionalNonNegative(
    raw.relativeTolerance ?? raw.rtol,
    "relativeTolerance",
    explicitTolerance !== undefined &&
      raw.absoluteTolerance === undefined &&
      raw.atol === undefined
      ? 0
      : 1e-10,
  );
  const earlyStop = readOptionalBoolean(
    raw.earlyStop,
    "earlyStop",
    toleranceSpecified,
  );
  return {
    levels,
    factor,
    absoluteTolerance,
    relativeTolerance,
    toleranceSpecified,
    earlyStop,
  };
}

function buildRombergTable(
  values: ArrayLike<number>,
  factor: number,
  steps?: Float64Array,
): RichardsonTable {
  const base = readFiniteArray(values, "values");
  if (base.length === 0) {
    return new RichardsonTable({ order: 2, factor });
  }
  const options: {
    order: number;
    factor: number;
    steps?: Float64Array;
  } = { order: 2, factor };
  if (steps !== undefined && steps.length === base.length) {
    options.steps = steps;
  }
  return new RichardsonTable(base, options);
}

function computeRombergLevels(
  f: RealFunction,
  low: number,
  high: number,
  config: ResolvedRombergOptions,
): {
  trapezoids: Float64Array;
  evaluations: number;
  status: CalculusStatus;
  error: number;
  value: number;
  steps: Float64Array;
  table: RichardsonTable;
} {
  if (low === high) {
    const trapezoids = new Float64Array([0]);
    const steps = new Float64Array([0]);
    const table = new RichardsonTable(trapezoids, { order: 2, factor: config.factor });
    return {
      trapezoids,
      evaluations: 0,
      status: "converged",
      error: 0,
      value: 0,
      steps,
      table,
    };
  }
  const width = high - low;
  const trapezoidValues: number[] = [];
  const stepValues: number[] = [];
  let panels = 1;
  let h = width;
  let evaluations = 2;
  const start = evaluateIntegrand(f, low);
  const end = evaluateIntegrand(f, high);
  let currentTrapezoid = (h * (start + end)) / 2;
  trapezoidValues.push(currentTrapezoid);
  stepValues.push(h);
  let table = new RichardsonTable(
    Float64Array.from(trapezoidValues),
    { order: 2, factor: config.factor, steps: Float64Array.from(stepValues) },
  );
  let status: CalculusStatus = "converged";
  let error = 0;
  let previousDiagonal = table.value;
  let converged = false;

  for (let level = 1; level < config.levels; level++) {
    const previousPanels = panels;
    panels *= config.factor;
    h = width / panels;
    let newSum = 0;
    for (let index = 1; index < panels; index++) {
      if (index % config.factor === 0) {
        continue;
      }
      const x =
        index === panels - 1 ? high - h : low + index * h;
      newSum += evaluateIntegrand(f, x);
      evaluations++;
    }
    currentTrapezoid = currentTrapezoid / 2 + h * newSum;
    trapezoidValues.push(currentTrapezoid);
    stepValues.push(h);
    table = new RichardsonTable(
      Float64Array.from(trapezoidValues),
      { order: 2, factor: config.factor, steps: Float64Array.from(stepValues) },
    );
    const diagonal = table.value;
    error = Math.abs(diagonal - previousDiagonal);
    previousDiagonal = diagonal;
    const allowed = Math.max(
      config.absoluteTolerance,
      config.relativeTolerance * Math.abs(diagonal),
    );
    if (error <= allowed) {
      converged = true;
      if (config.earlyStop) {
        break;
      }
    }
  }
  if (table.rows > 1) {
    const last = table.value;
    const previous = table.get(table.rows - 2, table.rows - 2);
    error = Math.abs(last - previous);
    const allowed = Math.max(
      config.absoluteTolerance,
      config.relativeTolerance * Math.abs(last),
    );
    converged = error <= allowed;
  }
  status = converged ? "converged" : "maxIterations";
  return {
    trapezoids: Float64Array.from(trapezoidValues),
    evaluations,
    status,
    error,
    value: table.value,
    steps: Float64Array.from(stepValues),
    table,
  };
}

/** Romberg integration table built from repeated trapezoid levels. */
export class RombergTable implements Serializable {
  private readonly _trapezoids: Float64Array;
  private readonly _steps: Float64Array;
  private readonly _table: RichardsonTable;
  private readonly _factor: number;
  private readonly _low: number | null;
  private readonly _high: number | null;
  private readonly _maxLevels: number;
  private readonly _absoluteTolerance: number;
  private readonly _relativeTolerance: number;
  private readonly _evaluations: number;
  private readonly _status: CalculusStatus;
  private readonly _error: number;

  constructor(
    functionOrValuesOrOptions?:
      | RealFunction
      | ArrayLike<number>
      | RombergTableOptions,
    lowOrOptions?: number | RombergTableOptions,
    high?: number,
    options?: RombergTableOptions,
  ) {
    let rawOptions: Record<string, unknown> = {};
    let trapezoids: Float64Array;
    let steps: Float64Array;
    let factor: number;
    let maxLevels: number;
    let absoluteTolerance: number;
    let relativeTolerance: number;
    let evaluations: number;
    let status: CalculusStatus;
    let error: number;
    let table: RichardsonTable;
    let lowValue: number | null = null;
    let highValue: number | null = null;

    if (typeof functionOrValuesOrOptions === "function") {
      const fn = functionOrValuesOrOptions;
      if (typeof lowOrOptions !== "number" || typeof high !== "number") {
        throw new TypeError("RombergTable requires numeric low and high bounds");
      }
      const bounds = validateIntegrationBounds("romberg", lowOrOptions, high);
      lowValue = bounds.low;
      highValue = bounds.high;
      rawOptions = assertOptionsObject(options, "options");
      const config = resolveRombergOptions(rawOptions);
      factor = config.factor;
      maxLevels = config.levels;
      absoluteTolerance = config.absoluteTolerance;
      relativeTolerance = config.relativeTolerance;
      const computed = computeRombergLevels(fn, bounds.low, bounds.high, config);
      trapezoids = computed.trapezoids;
      steps = computed.steps;
      evaluations = computed.evaluations;
      status = computed.status;
      error = computed.error;
      table = computed.table;
    } else if (isArrayLike(functionOrValuesOrOptions)) {
      const values = readFiniteArray(functionOrValuesOrOptions, "values");
      if (values.length === 0) {
        throw new RangeError("values must not be empty");
      }
      rawOptions =
        lowOrOptions === undefined
          ? {}
          : assertOptionsObject(lowOrOptions, "options");
      const config = resolveRombergOptions(rawOptions);
      factor = config.factor;
      maxLevels = config.levels;
      absoluteTolerance = config.absoluteTolerance;
      relativeTolerance = config.relativeTolerance;
      trapezoids = values;
      steps = new Float64Array(values.length);
      for (let index = 0; index < values.length; index++) {
        steps[index] = Math.pow(factor, -index);
      }
      table = buildRombergTable(trapezoids, factor, steps);
      evaluations = values.length === 0 ? 0 : 2;
      const diag = table.value;
      error =
        table.rows > 1
          ? Math.abs(diag - table.get(table.rows - 2, table.rows - 2))
          : 0;
      const allowed = Math.max(
        absoluteTolerance,
        relativeTolerance * Math.abs(diag),
      );
      status = error <= allowed ? "converged" : "maxIterations";
    } else {
      rawOptions = assertOptionsObject(functionOrValuesOrOptions, "options");
      const rawLow = rawOptions.low ?? rawOptions.a;
      const rawHigh = rawOptions.high ?? rawOptions.b;
      if (rawLow !== undefined) {
        lowValue = assertFiniteNumber(rawLow, "low");
      }
      if (rawHigh !== undefined) {
        highValue = assertFiniteNumber(rawHigh, "high");
      }
      if (lowValue !== null && highValue !== null) {
        validateIntegrationBounds("romberg", lowValue, highValue);
      }
      const config = resolveRombergOptions(rawOptions);
      factor = config.factor;
      maxLevels = config.levels;
      absoluteTolerance = config.absoluteTolerance;
      relativeTolerance = config.relativeTolerance;
      const fn = rawOptions.f ?? rawOptions.function;
      if (fn !== undefined) {
        const f = assertRuleFunction(fn, "f");
        if (lowValue === null || highValue === null) {
          throw new TypeError("RombergTable requires low and high bounds");
        }
        const computed = computeRombergLevels(f, lowValue, highValue, config);
        trapezoids = computed.trapezoids;
        steps = computed.steps;
        evaluations = computed.evaluations;
        status = computed.status;
        error = computed.error;
        table = computed.table;
      } else if (rawOptions.values !== undefined) {
        const values = readFiniteArray(rawOptions.values, "values");
        if (values.length === 0) {
          throw new RangeError("values must not be empty");
        }
        trapezoids = values;
        steps = new Float64Array(values.length);
        for (let index = 0; index < values.length; index++) {
          steps[index] = Math.pow(factor, -index);
        }
        table = buildRombergTable(trapezoids, factor, steps);
        evaluations = 2;
        const diag = table.value;
        error =
          table.rows > 1
            ? Math.abs(diag - table.get(table.rows - 2, table.rows - 2))
            : 0;
        const allowed = Math.max(
          absoluteTolerance,
          relativeTolerance * Math.abs(diag),
        );
        status = error <= allowed ? "converged" : "maxIterations";
      } else {
        throw new TypeError(
          "RombergTable requires a function with bounds or trapezoid values",
        );
      }
    }
    this._trapezoids = trapezoids;
    this._steps = steps;
    this._table = table;
    this._factor = factor;
    this._low = lowValue;
    this._high = highValue;
    this._maxLevels = maxLevels;
    this._absoluteTolerance = absoluteTolerance;
    this._relativeTolerance = relativeTolerance;
    this._evaluations = evaluations;
    this._status = status;
    this._error = error;
  }

  static fromFunction(
    f: RealFunction,
    low: number,
    high: number,
    options?: RombergTableOptions,
  ): RombergTable {
    return new RombergTable(f, low, high, options);
  }

  static fromValues(
    values: ArrayLike<number>,
    options?: RombergTableOptions,
  ): RombergTable {
    return new RombergTable(values, options);
  }

  static integrate(
    f: RealFunction,
    low: number,
    high: number,
    options?: RombergTableOptions,
  ): RombergTable {
    return new RombergTable(f, low, high, options);
  }

  static deserialize(json: unknown): RombergTable {
    const record = parseSerialized(json, "RombergTable");
    const factor = readOptionalInteger(record, "factor") ?? 2;
    const values = readFiniteArray(record.values, "values");
    if (values.length === 0) {
      throw new TypeError("values must not be empty");
    }
    const options: RombergTableOptions = { factor };
    if (record.low !== undefined && record.low !== null) {
      options.low = readNumber(record, "low");
    }
    if (record.high !== undefined && record.high !== null) {
      options.high = readNumber(record, "high");
    }
    const levels = readOptionalInteger(record, "levels");
    if (levels !== undefined) {
      options.levels = levels;
    }
    if (record.absoluteTolerance !== undefined) {
      options.absoluteTolerance = readNumber(record, "absoluteTolerance");
    }
    if (record.relativeTolerance !== undefined) {
      options.relativeTolerance = readNumber(record, "relativeTolerance");
    }
    options.values = values;
    const instance = new RombergTable(options);
    const validation = instance.validate();
    if (validation !== true) {
      throw new TypeError(`invalid serialized RombergTable: ${validation}`);
    }
    return instance;
  }

  get order(): number {
    return 2;
  }

  get factor(): number {
    return this._factor;
  }

  get rows(): number {
    return this._trapezoids.length;
  }

  get levels(): number {
    return this._trapezoids.length;
  }

  get size(): number {
    return this._trapezoids.length;
  }

  get low(): number | null {
    return this._low;
  }

  get high(): number | null {
    return this._high;
  }

  get value(): number {
    return this._table.value;
  }

  get best(): number {
    return this.value;
  }

  get estimate(): number {
    return this.value;
  }

  get integral(): number {
    return this.value;
  }

  get diagonal(): number {
    return this.value;
  }

  get error(): number {
    return this._error;
  }

  get errorEstimate(): number {
    return this._error;
  }

  get estimatedError(): number {
    return this._error;
  }

  get status(): CalculusStatus {
    return this._status;
  }

  get converged(): boolean {
    return this._status === "converged";
  }

  get evaluations(): number {
    return this._evaluations;
  }

  get iterations(): number {
    return Math.max(0, this._trapezoids.length - 1);
  }

  get refinements(): number {
    return this.iterations;
  }

  get trapezoids(): Float64Array {
    return this._trapezoids.slice();
  }

  get baseValues(): Float64Array {
    return this._trapezoids.slice();
  }

  get firstColumn(): Float64Array {
    return this._trapezoids.slice();
  }

  get steps(): Float64Array {
    return this._steps.slice();
  }

  get diagonals(): Float64Array {
    return this._table.diagonals;
  }

  get richardson(): RichardsonTable {
    return new RichardsonTable(Float64Array.from(this._trapezoids), {
      order: 2,
      factor: this._factor,
      steps: Float64Array.from(this._steps),
    });
  }

  get richardsonTable(): RichardsonTable {
    return this.richardson;
  }

  get maxLevels(): number {
    return this._maxLevels;
  }

  get absoluteTolerance(): number {
    return this._absoluteTolerance;
  }

  get relativeTolerance(): number {
    return this._relativeTolerance;
  }

  get(row: number, column: number): number {
    return this._table.get(row, column);
  }

  at(row: number, column: number): number | undefined {
    return this._table.at(row, column);
  }

  row(index: number): Float64Array {
    return this._table.row(index);
  }

  column(index: number): Float64Array {
    return this._table.column(index);
  }

  toArray(): number[][] {
    return this._table.toArray();
  }

  get table(): number[][] {
    return this.toArray();
  }

  valueOf(): number {
    return this.value;
  }

  validate(): true | string {
    if (!Number.isInteger(this._factor) || this._factor < 2) {
      return "factor must be an integer at least 2";
    }
    if (
      this._low !== null &&
      this._high !== null &&
      this._low > this._high
    ) {
      return "low must not exceed high";
    }
    if (this._trapezoids.length === 0) {
      return "Romberg table must have at least one trapezoid level";
    }
    if (this._steps.length !== this._trapezoids.length) {
      return "steps and trapezoid levels must have the same length";
    }
    for (let index = 0; index < this._trapezoids.length; index++) {
      if (!Number.isFinite(this._trapezoids[index])) {
        return `trapezoid level ${index} must be finite`;
      }
      if (!Number.isFinite(this._steps[index])) {
        return `step ${index} must be finite`;
      }
    }
    const tableValidation = this._table.validate();
    if (tableValidation !== true) {
      return `Richardson table invalid: ${tableValidation}`;
    }
    if (this._table.rows !== this._trapezoids.length) {
      return "Richardson rows must match trapezoid levels";
    }
    for (let row = 0; row < this._trapezoids.length; row++) {
      const base = this._table.get(row, 0);
      const trapezoid = this._trapezoids[row] as number;
      if (
        Math.abs(base - trapezoid) >
        1e-12 * Math.max(1, Math.abs(base), Math.abs(trapezoid))
      ) {
        return `row ${row} base value does not match the trapezoid level`;
      }
    }
    if (!Number.isFinite(this._error) || this._error < 0) {
      return "error estimate must be a non-negative finite number";
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("RombergTable", {
      factor: this._factor,
      levels: this._trapezoids.length,
      low: this._low,
      high: this._high,
      values: serializeNumbers(this._trapezoids),
      absoluteTolerance: this._absoluteTolerance,
      relativeTolerance: this._relativeTolerance,
    });
  }
}

/** Create a closed Newton-Cotes rule; with `(f, low, high, ...)` integrate directly. */
export function newtonCotesRule(
  orderOrOptions?: number | NewtonCotesRuleOptions,
): NewtonCotesRule {
  return new NewtonCotesRule(orderOrOptions);
}

export function newtonCotes(order: number): NewtonCotesRule;
export function newtonCotes(
  f: RealFunction,
  low: number,
  high: number,
  orderOrOptions?: number | NewtonCotesRuleOptions,
): QuadratureResult;
export function newtonCotes(
  first: number | RealFunction,
  low?: number,
  high?: number,
  orderOrOptions?: number | NewtonCotesRuleOptions,
): NewtonCotesRule | QuadratureResult {
  if (typeof first === "number") {
    return new NewtonCotesRule(first);
  }
  const rule = new NewtonCotesRule(
    typeof orderOrOptions === "number"
      ? orderOrOptions
      : (orderOrOptions ?? {}),
  );
  return rule.integrate(first, low as number, high as number);
}

/** Create a composite quadrature plan from options, a rule, or a named rule. */
export function compositeQuadrature(
  ruleOrOptions?:
    | QuadratureRule
    | CompositeQuadratureOptions
    | string
    | number,
  panels?: number,
): CompositeQuadrature {
  return new CompositeQuadrature(ruleOrOptions, panels);
}

/** Composite trapezoid integration over `panels` equal panels. */
export function compositeTrapezoid(
  f: RealFunction,
  low: number,
  high: number,
  panels = 1,
): QuadratureResult {
  return new CompositeQuadrature(new NewtonCotesRule(2), panels).integrate(
    f,
    low,
    high,
  );
}

/** Composite Simpson integration over `panels` equal panels. */
export function compositeSimpson(
  f: RealFunction,
  low: number,
  high: number,
  panels = 1,
): QuadratureResult {
  return new CompositeQuadrature(new NewtonCotesRule(3), panels).integrate(
    f,
    low,
    high,
  );
}

/** Build a Romberg table for `f` over `[low, high]`. */
export function romberg(
  f: RealFunction,
  low: number,
  high: number,
  options?: RombergTableOptions,
): RombergTable {
  return new RombergTable(f, low, high, options);
}

export function rombergTable(
  f: RealFunction,
  low: number,
  high: number,
  options?: RombergTableOptions,
): RombergTable;
export function rombergTable(
  values: ArrayLike<number>,
  options?: RombergTableOptions,
): RombergTable;
export function rombergTable(
  first: RealFunction | ArrayLike<number>,
  lowOrOptions?: number | RombergTableOptions,
  high?: number,
  options?: RombergTableOptions,
): RombergTable {
  if (typeof first === "function") {
    return new RombergTable(
      first,
      lowOrOptions as number,
      high as number,
      options,
    );
  }
  return new RombergTable(first, lowOrOptions as RombergTableOptions);
}

/** Create a quadrature rule by name, order, or pass through an existing rule. */
export function quadratureRule(
  rule: QuadratureRule | string | number = "gaussLegendre",
  order?: number,
): QuadratureRule {
  const ruleOrder =
    order === undefined ? undefined : assertPositiveInteger(order, "order");
  return resolveRuleInput(rule, ruleOrder);
}

export type {
  AdaptiveQuadrature as AdaptiveQuadratureRule,
  GaussKronrodRule as GaussKronrod,
  GaussLegendreRule as GaussLegendre,
};
