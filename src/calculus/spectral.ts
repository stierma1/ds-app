import {
  parseSerialized,
  readNumber,
  serializeRecord,
} from "../core/index.ts";
import { DenseMatrix } from "../numeric/dense.ts";
import {
  assertFiniteNumber,
  assertOptionsObject,
  assertPositiveInteger,
  finishAliasedOutput,
  isArrayLike,
  prepareAliasedOutput,
  readFiniteArray,
  serializeNumbers,
  solveLinearSystem,
  type RealFunction,
} from "./support.ts";

export interface SpectralDerivativeOptions {
  /** Number of Chebyshev-Lobatto nodes when no explicit nodes are given. */
  size?: number;
  /** Alias for `size`. */
  n?: number;
  /** Lower interval endpoint; default `-1`. */
  low?: number;
  /** Upper interval endpoint; default `1`. */
  high?: number;
  /** Closed interval `[low, high]`; overrides `low`/`high` when present. */
  interval?: readonly [number, number];
  /** Alias for `interval`. */
  domain?: readonly [number, number];
  /** Explicit ascending collocation nodes. */
  nodes?: ArrayLike<number>;
}

interface ResolvedSpectralOptions {
  size: number | null;
  nodes: Float64Array | null;
  low: number;
  high: number;
}

function resolveSpectralOptions(
  raw: Record<string, unknown>,
): ResolvedSpectralOptions {
  const nodesValue = raw.nodes;
  const sizeValue = raw.size ?? raw.n;
  const interval = raw.interval ?? raw.domain;
  let low = raw.low ?? raw.a;
  let high = raw.high ?? raw.b;
  if (interval !== undefined) {
    if (
      !Array.isArray(interval) &&
      !isArrayLike(interval)
    ) {
      throw new TypeError("interval must be a two-element array");
    }
    if ((interval as ArrayLike<number>).length !== 2) {
      throw new RangeError("interval must have two entries");
    }
    low = interval[0];
    high = interval[1];
  }
  if (nodesValue !== undefined && nodesValue !== null) {
    const nodes = readFiniteArray(nodesValue, "nodes");
    if (nodes.length < 2) {
      throw new RangeError("at least two collocation nodes are required");
    }
    for (let index = 1; index < nodes.length; index++) {
      if ((nodes[index] as number) <= (nodes[index - 1] as number)) {
        throw new RangeError("nodes must be strictly ascending");
      }
    }
    const resolvedLow =
      low === undefined ? (nodes[0] as number) : assertFiniteNumber(low, "low");
    const resolvedHigh =
      high === undefined
        ? (nodes[nodes.length - 1] as number)
        : assertFiniteNumber(high, "high");
    if (resolvedLow >= resolvedHigh) {
      throw new RangeError("low must be less than high");
    }
    return {
      size: nodes.length,
      nodes,
      low: resolvedLow,
      high: resolvedHigh,
    };
  }
  const size =
    sizeValue === undefined
      ? null
      : assertPositiveInteger(sizeValue, "size");
  const resolvedLow =
    low === undefined ? -1 : assertFiniteNumber(low, "low");
  const resolvedHigh =
    high === undefined ? 1 : assertFiniteNumber(high, "high");
  if (resolvedLow >= resolvedHigh) {
    throw new RangeError("low must be less than high");
  }
  if (size === null || size < 2) {
    throw new RangeError("at least two collocation nodes are required");
  }
  return {
    size,
    nodes: null,
    low: resolvedLow,
    high: resolvedHigh,
  };
}

/** Ascending Chebyshev-Gauss-Lobatto nodes on `[low, high]`. */
export function chebyshevLobattoNodes(
  size: number,
  low = -1,
  high = 1,
): Float64Array {
  const n = assertPositiveInteger(size, "size");
  if (n < 2) {
    throw new RangeError("at least two collocation nodes are required");
  }
  const checkedLow = assertFiniteNumber(low, "low");
  const checkedHigh = assertFiniteNumber(high, "high");
  if (checkedLow >= checkedHigh) {
    throw new RangeError("low must be less than high");
  }
  const half = (checkedHigh - checkedLow) / 2;
  const mid = (checkedHigh + checkedLow) / 2;
  const nodes = new Float64Array(n);
  const N = n - 1;
  for (let index = 0; index < n; index++) {
    const xi = -Math.cos((index * Math.PI) / N);
    // Avoid a negative zero at the midpoint.
    nodes[index] = xi === 0 ? mid : mid + half * xi;
  }
  return nodes;
}

function clenshawCurtisWeights(
  size: number,
  low: number,
  high: number,
): Float64Array {
  const n = size;
  const N = n - 1;
  const weights = new Float64Array(n);
  if (N === 0) {
    weights[0] = high - low;
    return weights;
  }
  if (N === 1) {
    weights[0] = (high - low) / 2;
    weights[1] = weights[0];
    return weights;
  }
  const theta = new Float64Array(n);
  for (let index = 0; index < n; index++) {
    theta[index] = (Math.PI * index) / N;
  }
  const v = new Float64Array(n).fill(1);
  let endpointWeight: number;
  if (N % 2 === 0) {
    endpointWeight = 1 / (N * N - 1);
    for (let k = 1; k <= N / 2 - 1; k++) {
      const coefficient = 2 / (4 * k * k - 1);
      for (let j = 1; j < N; j++) {
        v[j] =
          (v[j] as number) -
          coefficient * Math.cos(2 * k * (theta[j] as number));
      }
    }
    for (let j = 1; j < N; j++) {
      v[j] =
        (v[j] as number) -
        Math.cos(N * (theta[j] as number)) / (N * N - 1);
    }
  } else {
    endpointWeight = 1 / (N * N);
    const halfN = (N - 1) / 2;
    for (let k = 1; k <= halfN; k++) {
      const coefficient = 2 / (4 * k * k - 1);
      for (let j = 1; j < N; j++) {
        v[j] =
          (v[j] as number) -
          coefficient * Math.cos(2 * k * (theta[j] as number));
      }
    }
  }
  weights[0] = endpointWeight;
  weights[N] = endpointWeight;
  for (let j = 1; j < N; j++) {
    weights[j] = (2 * (v[j] as number)) / N;
  }
  const half = (high - low) / 2;
  for (let j = 0; j < n; j++) {
    weights[j] = (weights[j] as number) * half;
  }
  return weights;
}

function standardDifferentiationMatrix(size: number): Float64Array {
  const n = size;
  const N = n - 1;
  const xi = new Float64Array(n);
  for (let index = 0; index < n; index++) {
    xi[index] = -Math.cos((index * Math.PI) / N);
  }
  const lambda = new Float64Array(n);
  for (let index = 0; index < n; index++) {
    const endpoint = index === 0 || index === N;
    lambda[index] = (index % 2 === 0 ? 1 : -1) * (endpoint ? 0.5 : 1);
  }
  const matrix = new Float64Array(n * n);
  for (let row = 0; row < n; row++) {
    let diagonal = 0;
    for (let column = 0; column < n; column++) {
      if (row === column) {
        continue;
      }
      const value =
        ((lambda[column] as number) / (lambda[row] as number)) /
        ((xi[row] as number) - (xi[column] as number));
      matrix[row * n + column] = value;
      diagonal -= value;
    }
    matrix[row * n + row] = diagonal;
  }
  return matrix;
}

function generalDifferentiationMatrix(nodes: Float64Array): Float64Array {
  const n = nodes.length;
  const logWeights = new Float64Array(n);
  const signs = new Float64Array(n);
  for (let index = 0; index < n; index++) {
    let logAbs = 0;
    let sign = 1;
    for (let other = 0; other < n; other++) {
      if (other === index) {
        continue;
      }
      const difference =
        (nodes[index] as number) - (nodes[other] as number);
      logAbs += Math.log(Math.abs(difference));
      sign *= difference < 0 ? -1 : 1;
    }
    logWeights[index] = logAbs;
    signs[index] = sign;
  }
  const matrix = new Float64Array(n * n);
  for (let row = 0; row < n; row++) {
    let diagonal = 0;
    for (let column = 0; column < n; column++) {
      if (row === column) {
        continue;
      }
      const ratio =
        ((signs[column] as number) / (signs[row] as number)) *
        Math.exp(
          (logWeights[row] as number) - (logWeights[column] as number),
        );
      const value =
        ratio / ((nodes[row] as number) - (nodes[column] as number));
      matrix[row * n + column] = value;
      diagonal -= value;
    }
    matrix[row * n + row] = diagonal;
  }
  return matrix;
}

function generalIntegrationWeights(
  nodes: Float64Array,
  low: number,
  high: number,
): Float64Array {
  const n = nodes.length;
  const matrix = new Float64Array(n * n);
  const rhs = new Float64Array(n);
  for (let degree = 0; degree < n; degree++) {
    for (let column = 0; column < n; column++) {
      matrix[degree * n + column] =
        degree === 0
          ? 1
          : Math.pow(nodes[column] as number, degree);
    }
    const next = degree + 1;
    rhs[degree] =
      degree === 0
        ? high - low
        : (Math.pow(high, next) - Math.pow(low, next)) / next;
  }
  return solveLinearSystem(matrix, rhs, n, "collocation Vandermonde matrix");
}

/**
 * Chebyshev spectral differentiation on Gauss-Lobatto collocation nodes.
 * The differentiation matrix is dense and stored as a Part 39 `DenseMatrix`;
 * optional Clenshaw-Curtis integration weights integrate sampled values on the
 * same nodes.
 */
export class SpectralDerivative {
  private readonly _nodes: Float64Array;
  private readonly _matrix: DenseMatrix;
  private readonly _matrixData: Float64Array;
  private readonly _weights: Float64Array;
  private readonly _low: number;
  private readonly _high: number;
  private readonly _standard: boolean;

  constructor(
    sizeOrNodesOrOptions:
      | number
      | ArrayLike<number>
      | SpectralDerivativeOptions,
    optionsOrLow?: SpectralDerivativeOptions | number,
    high?: number,
  ) {
    let raw: Record<string, unknown> = {};
    if (typeof sizeOrNodesOrOptions === "number") {
      raw = { size: sizeOrNodesOrOptions };
      if (typeof optionsOrLow === "number") {
        raw.low = optionsOrLow;
        if (high !== undefined) {
          raw.high = high;
        }
      } else if (optionsOrLow !== undefined) {
        raw = { ...assertOptionsObject(optionsOrLow), size: sizeOrNodesOrOptions };
      }
    } else if (isArrayLike(sizeOrNodesOrOptions)) {
      const options =
        optionsOrLow === undefined ? {} : assertOptionsObject(optionsOrLow);
      raw = { ...options, nodes: sizeOrNodesOrOptions };
    } else {
      raw = assertOptionsObject(sizeOrNodesOrOptions);
    }
    const resolved = resolveSpectralOptions(raw);
    let nodes: Float64Array;
    let matrixData: Float64Array;
    let weights: Float64Array;
    let standard: boolean;
    if (resolved.nodes !== null) {
      nodes = resolved.nodes;
      standard = false;
      if (resolved.size === null) {
        throw new RangeError("explicit nodes must be non-empty");
      }
      matrixData = generalDifferentiationMatrix(nodes);
      const scale = 2 / (resolved.high - resolved.low);
      // The barycentric matrix is already in physical coordinates; no scaling
      // is needed for explicit nodes.
      void scale;
      weights = generalIntegrationWeights(
        nodes,
        resolved.low,
        resolved.high,
      );
    } else {
      const n = resolved.size as number;
      standard = true;
      nodes = chebyshevLobattoNodes(n, resolved.low, resolved.high);
      const unitMatrix = standardDifferentiationMatrix(n);
      const scale = 2 / (resolved.high - resolved.low);
      matrixData = new Float64Array(unitMatrix.length);
      for (let index = 0; index < unitMatrix.length; index++) {
        matrixData[index] = (unitMatrix[index] as number) * scale;
      }
      weights = clenshawCurtisWeights(
        n,
        resolved.low,
        resolved.high,
      );
    }
    this._nodes = nodes;
    this._matrixData = matrixData;
    this._matrix = new DenseMatrix(nodes.length, nodes.length, matrixData);
    this._weights = weights;
    this._low = resolved.low;
    this._high = resolved.high;
    this._standard = standard;
  }

  static fromNodes(
    nodes: ArrayLike<number>,
    options?: SpectralDerivativeOptions,
  ): SpectralDerivative {
    return new SpectralDerivative(nodes, options);
  }

  static nodes(
    size: number,
    low = -1,
    high = 1,
  ): Float64Array {
    return chebyshevLobattoNodes(size, low, high);
  }

  static deserialize(json: unknown): SpectralDerivative {
    const record = parseSerialized(json, "SpectralDerivative");
    const low = readNumber(record, "low");
    const high = readNumber(record, "high");
    const standard = Boolean(record.standard);
    if (!Array.isArray(record.nodes)) {
      throw new TypeError("nodes must be an array");
    }
    const nodes = readFiniteArray(record.nodes, "nodes");
    if (standard) {
      return new SpectralDerivative(nodes.length, { low, high });
    }
    return new SpectralDerivative(nodes, { low, high });
  }

  get nodes(): Float64Array {
    return this._nodes.slice();
  }

  get size(): number {
    return this._nodes.length;
  }

  get length(): number {
    return this._nodes.length;
  }

  get degree(): number {
    return this._nodes.length - 1;
  }

  get low(): number {
    return this._low;
  }

  get high(): number {
    return this._high;
  }

  get interval(): [number, number] {
    return [this._low, this._high];
  }

  /** Dense differentiation matrix as an independent `DenseMatrix`. */
  get matrix(): DenseMatrix {
    return new DenseMatrix(
      this._nodes.length,
      this._nodes.length,
      this._matrixData,
    );
  }

  get differentiationMatrix(): DenseMatrix {
    return this.matrix;
  }

  get D(): DenseMatrix {
    return this.matrix;
  }

  get derivativeMatrix(): DenseMatrix {
    return this.matrix;
  }

  /** Integration weights for `Σ w_j f(x_j)` on `[low, high]`. */
  get integrationWeights(): Float64Array {
    return this._weights.slice();
  }

  get weights(): Float64Array {
    return this._weights.slice();
  }

  get quadratureWeights(): Float64Array {
    return this._weights.slice();
  }

  get matrixValues(): Float64Array {
    return this._matrixData.slice();
  }

  apply(values: ArrayLike<number>, out?: Float64Array): Float64Array;
  apply(f: RealFunction, out?: Float64Array): Float64Array;
  apply(
    values: ArrayLike<number> | RealFunction,
    out?: Float64Array,
  ): Float64Array {
    if (typeof values === "function") {
      return this.applyFunction(values, out);
    }
    const n = this._nodes.length;
    const data = readFiniteArray(values, "values", n);
    const alias = prepareAliasedOutput(values, out, n);
    const destination = alias.result;
    for (let row = 0; row < n; row++) {
      let sum = 0;
      const offset = row * n;
      for (let column = 0; column < n; column++) {
        sum +=
          (this._matrixData[offset + column] as number) *
          (data[column] as number);
      }
      destination[row] = sum;
    }
    return finishAliasedOutput(destination, alias.copyTo);
  }

  differentiate(values: ArrayLike<number>, out?: Float64Array): Float64Array;
  differentiate(f: RealFunction, out?: Float64Array): Float64Array;
  differentiate(
    values: ArrayLike<number> | RealFunction,
    out?: Float64Array,
  ): Float64Array {
    if (typeof values === "function") {
      return this.apply(values, out);
    }
    return this.apply(values, out);
  }

  derivative(values: ArrayLike<number>, out?: Float64Array): Float64Array;
  derivative(f: RealFunction, out?: Float64Array): Float64Array;
  derivative(
    values: ArrayLike<number> | RealFunction,
    out?: Float64Array,
  ): Float64Array {
    if (typeof values === "function") {
      return this.apply(values, out);
    }
    return this.apply(values, out);
  }

  matvec(values: ArrayLike<number>, out?: Float64Array): Float64Array {
    return this.apply(values, out);
  }

  applyFunction(f: RealFunction, out?: Float64Array): Float64Array {
    if (typeof f !== "function") {
      throw new TypeError("f must be a function");
    }
    const n = this._nodes.length;
    const values = new Float64Array(n);
    for (let index = 0; index < n; index++) {
      const x = this._nodes[index] as number;
      const value = f(x);
      if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new TypeError(`f(${x}) must return a finite number`);
      }
      values[index] = value;
    }
    return this.apply(values, out);
  }

  differentiateFunction(f: RealFunction, out?: Float64Array): Float64Array {
    return this.applyFunction(f, out);
  }

  derivativeFunction(f: RealFunction, out?: Float64Array): Float64Array {
    return this.applyFunction(f, out);
  }

  integrate(values: ArrayLike<number>): number;
  integrate(f: RealFunction): number;
  integrate(values: ArrayLike<number> | RealFunction): number {
    if (typeof values === "function") {
      return this.integrateFunction(values);
    }
    const n = this._nodes.length;
    const data = readFiniteArray(values, "values", n);
    let sum = 0;
    for (let index = 0; index < n; index++) {
      sum +=
        (this._weights[index] as number) * (data[index] as number);
    }
    return sum;
  }

  integrateFunction(f: RealFunction): number {
    if (typeof f !== "function") {
      throw new TypeError("f must be a function");
    }
    const n = this._nodes.length;
    const values = new Float64Array(n);
    for (let index = 0; index < n; index++) {
      const x = this._nodes[index] as number;
      const value = f(x);
      if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new TypeError(`f(${x}) must return a finite number`);
      }
      values[index] = value;
    }
    return this.integrate(values);
  }

  validate(): true | string {
    const n = this._nodes.length;
    if (n < 2) {
      return "at least two nodes are required";
    }
    if (!(this._high > this._low)) {
      return "interval must have positive width";
    }
    for (let index = 0; index < n; index++) {
      if (!Number.isFinite(this._nodes[index])) {
        return `node ${index} must be finite`;
      }
      if (
        index > 0 &&
        (this._nodes[index] as number) <= (this._nodes[index - 1] as number)
      ) {
        return "nodes must be strictly ascending";
      }
    }
    for (let index = 0; index < this._matrixData.length; index++) {
      if (!Number.isFinite(this._matrixData[index])) {
        return `matrix entry ${index} must be finite`;
      }
    }
    const rowTolerance = 1e-7;
    for (let row = 0; row < n; row++) {
      let rowSum = 0;
      let rowMagnitude = 0;
      for (let column = 0; column < n; column++) {
        const value = this._matrixData[row * n + column] as number;
        rowSum += value;
        rowMagnitude += Math.abs(value);
      }
      if (Math.abs(rowSum) > rowTolerance * Math.max(1, rowMagnitude)) {
        return `differentiation matrix row ${row} does not annihilate constants`;
      }
    }
    // d(x)/dx = 1 at every collocation node.
    const ones = new Float64Array(n).fill(1);
    const derivativeOfNodes = this.apply(this._nodes);
    for (let index = 0; index < n; index++) {
      if (
        Math.abs((derivativeOfNodes[index] as number) - 1) >
        1e-6 * Math.max(1, Math.abs((ones[index] as number)))
      ) {
        return `differentiation matrix is not exact on x at node ${index}`;
      }
    }
    let weightSum = 0;
    for (let index = 0; index < n; index++) {
      if (!Number.isFinite(this._weights[index])) {
        return `weight ${index} must be finite`;
      }
      weightSum += this._weights[index] as number;
    }
    if (
      Math.abs(weightSum - (this._high - this._low)) >
      1e-6 * Math.max(1, this._high - this._low)
    ) {
      return "integration weights do not sum to the interval width";
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("SpectralDerivative", {
      nodes: serializeNumbers(this._nodes),
      low: this._low,
      high: this._high,
      standard: this._standard,
    });
  }
}
