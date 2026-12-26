import {
  parseSerialized,
  readNumber,
  readOptionalInteger,
  serializeRecord,
} from "../core/index.ts";
import {
  assertFiniteNumber,
  assertOptionsObject,
  assertPositiveFinite,
  assertPositiveInteger,
  clamp,
  factorial,
  finishAliasedOutput,
  isArrayLike,
  prepareAliasedOutput,
  readFiniteArray,
  readOptionalBoolean,
  readOptionalPositiveInteger,
  serializeNumbers,
  type RealFunction,
} from "./support.ts";

export type FiniteDifferenceSide = "central" | "forward" | "backward";

export interface FiniteDifferenceStencilOptions {
  derivativeOrder?: number;
  accuracyOrder?: number;
  side?: FiniteDifferenceSide;
  spacing?: number;
  h?: number;
  step?: number;
  dx?: number;
}

interface ResolvedStencilOptions {
  derivativeOrder: number;
  accuracyOrder: number;
  side: FiniteDifferenceSide;
  spacing: number;
}

function resolveSide(value: unknown, fallback: FiniteDifferenceSide = "central"): FiniteDifferenceSide {
  if (value === undefined) {
    return fallback;
  }
  if (value === "central" || value === "forward" || value === "backward") {
    return value;
  }
  if (value === "oneSided" || value === "one-sided") {
    return "forward";
  }
  throw new TypeError("side must be 'central', 'forward', or 'backward'");
}

function resolveStencilOptions(
  options: unknown,
  defaults?: Partial<ResolvedStencilOptions>,
): ResolvedStencilOptions {
  let raw: Record<string, unknown>;
  let spacingFromNumber: number | undefined;
  if (options === undefined) {
    raw = {};
  } else if (typeof options === "number") {
    spacingFromNumber = assertPositiveFinite(options, "spacing");
    raw = {};
  } else if (typeof options === "string") {
    raw = { side: options };
  } else {
    raw = assertOptionsObject(options);
  }
  const derivativeOrder = readOptionalPositiveInteger(
    raw.derivativeOrder ?? raw.order,
    "derivativeOrder",
    defaults?.derivativeOrder ?? 1,
  );
  const accuracyOrder = readOptionalPositiveInteger(
    raw.accuracyOrder ?? raw.accuracy,
    "accuracyOrder",
    defaults?.accuracyOrder ?? 2,
  );
  const side = resolveSide(raw.side ?? raw.direction, defaults?.side ?? "central");
  const spacingValue =
    spacingFromNumber ?? raw.spacing ?? raw.h ?? raw.step ?? raw.dx;
  const spacing =
    spacingValue === undefined
      ? defaults?.spacing ?? 1
      : assertPositiveFinite(spacingValue, "spacing");
  return { derivativeOrder, accuracyOrder, side, spacing };
}

/**
 * Fornberg's algorithm for finite-difference weights at `z` on the supplied
 * relative node positions.
 */
export function fornbergWeights(
  z: number,
  nodes: ArrayLike<number>,
  derivativeOrder: number,
): Float64Array {
  const checkedZ = assertFiniteNumber(z, "z");
  const positions = readFiniteArray(nodes, "nodes");
  const n = positions.length;
  const order = assertPositiveInteger(derivativeOrder, "derivativeOrder");
  if (n === 0) {
    throw new RangeError("nodes must not be empty");
  }
  if (order >= n) {
    throw new RangeError("nodes must provide at least derivativeOrder + 1 points");
  }
  for (let index = 1; index < n; index++) {
    if ((positions[index] as number) === (positions[index - 1] as number)) {
      throw new RangeError("nodes must be distinct");
    }
  }
  const c: Float64Array[] = new Array(n);
  for (let index = 0; index < n; index++) {
    c[index] = new Float64Array(order + 1);
  }
  (c[0] as Float64Array)[0] = 1;
  let c1 = 1;
  let c4 = (positions[0] as number) - checkedZ;
  for (let i = 1; i < n; i++) {
    const mn = Math.min(i, order);
    let c2 = 1;
    const c5 = c4;
    c4 = (positions[i] as number) - checkedZ;
    for (let j = 0; j < i; j++) {
      const c3 = (positions[i] as number) - (positions[j] as number);
      if (c3 === 0) {
        throw new RangeError("nodes must be distinct");
      }
      c2 *= c3;
      if (j === i - 1) {
        const current = c[i] as Float64Array;
        const previous = c[i - 1] as Float64Array;
        for (let k = mn; k >= 1; k--) {
          current[k] =
            (c1 *
              (k * (previous[k - 1] as number) -
                c5 * (previous[k] as number))) /
            c2;
        }
        current[0] = (-c1 * c5 * (previous[0] as number)) / c2;
      }
      const row = c[j] as Float64Array;
      for (let k = mn; k >= 1; k--) {
        row[k] =
          (c4 * (row[k] as number) - k * (row[k - 1] as number)) / c3;
      }
      row[0] = (c4 * (row[0] as number)) / c3;
    }
    c1 = c2;
  }
  const weights = new Float64Array(n);
  for (let index = 0; index < n; index++) {
    const value = (c[index] as Float64Array)[order] as number;
    weights[index] = Math.abs(value) < 1e-15 ? 0 : value;
  }
  return weights;
}

function momentResidual(
  offsets: ArrayLike<number>,
  weights: ArrayLike<number>,
  degree: number,
  derivativeOrder: number,
): number {
  let sum = 0;
  for (let index = 0; index < offsets.length; index++) {
    const offsetPower =
      degree === 0 ? 1 : Math.pow(offsets[index] as number, degree);
    sum += (weights[index] as number) * offsetPower;
  }
  const target = degree === derivativeOrder ? factorial(degree) : 0;
  return Math.abs(sum - target);
}

function momentExactness(
  offsets: ArrayLike<number>,
  weights: ArrayLike<number>,
  derivativeOrder: number,
): number {
  const targetMagnitude = factorial(derivativeOrder);
  const maxDegree = offsets.length + derivativeOrder + 4;
  let exactDegree = -1;
  for (let degree = 0; degree <= maxDegree; degree++) {
    let sum = 0;
    let absolute = 0;
    for (let index = 0; index < offsets.length; index++) {
      const offset = offsets[index] as number;
      const power = degree === 0 ? 1 : Math.pow(offset, degree);
      const term = (weights[index] as number) * power;
      sum += term;
      absolute += Math.abs(term);
    }
    const target = degree === derivativeOrder ? targetMagnitude : 0;
    const tolerance =
      1e-7 * Math.max(1, targetMagnitude, absolute, Math.abs(target));
    if (Math.abs(sum - target) <= tolerance) {
      exactDegree = degree;
    } else {
      break;
    }
  }
  return exactDegree;
}

function accuracyFromMomentExactness(
  offsets: ArrayLike<number>,
  weights: ArrayLike<number>,
  derivativeOrder: number,
): number {
  const exactDegree = momentExactness(offsets, weights, derivativeOrder);
  if (exactDegree < derivativeOrder) {
    return 0;
  }
  return exactDegree + 1 - derivativeOrder;
}

function buildStandardOffsets(
  derivativeOrder: number,
  accuracyOrder: number,
  side: FiniteDifferenceSide,
): Float64Array {
  if (side === "central") {
    let half: number;
    if (derivativeOrder % 2 === 0) {
      half = Math.ceil((accuracyOrder + derivativeOrder - 2) / 2);
    } else {
      half = Math.ceil((accuracyOrder + derivativeOrder - 1) / 2);
    }
    half = Math.max(1, half);
    const offsets = new Float64Array(2 * half + 1);
    for (let index = 0; index < offsets.length; index++) {
      offsets[index] = index - half;
    }
    return offsets;
  }
  const width = Math.max(derivativeOrder + 1, derivativeOrder + accuracyOrder);
  const offsets = new Float64Array(width);
  if (side === "forward") {
    for (let index = 0; index < width; index++) {
      offsets[index] = index;
    }
  } else {
    for (let index = 0; index < width; index++) {
      offsets[index] = index - (width - 1);
    }
  }
  return offsets;
}

function scaleStencilData(
  offsets: Float64Array,
  weights: Float64Array,
  spacing: number,
  derivativeOrder: number,
): { offsets: Float64Array; weights: Float64Array } {
  if (spacing === 1) {
    return { offsets, weights };
  }
  const scaledOffsets = new Float64Array(offsets.length);
  const scaledWeights = new Float64Array(weights.length);
  const factor = Math.pow(spacing, derivativeOrder);
  for (let index = 0; index < offsets.length; index++) {
    scaledOffsets[index] = (offsets[index] as number) * spacing;
    scaledWeights[index] = (weights[index] as number) / factor;
  }
  return { offsets: scaledOffsets, weights: scaledWeights };
}

function generateStencilData(
  derivativeOrder: number,
  accuracyOrder: number,
  side: FiniteDifferenceSide,
  spacing: number,
): {
  offsets: Float64Array;
  weights: Float64Array;
  derivativeOrder: number;
  accuracyOrder: number;
} {
  const rawOffsets = buildStandardOffsets(
    derivativeOrder,
    accuracyOrder,
    side,
  );
  const rawWeights = fornbergWeights(0, rawOffsets, derivativeOrder);
  const scaled = scaleStencilData(
    rawOffsets,
    rawWeights,
    spacing,
    derivativeOrder,
  );
  const achieved = Math.max(
    accuracyOrder,
    accuracyFromMomentExactness(
      rawOffsets,
      rawWeights,
      derivativeOrder,
    ),
  );
  return {
    offsets: scaled.offsets,
    weights: scaled.weights,
    derivativeOrder,
    accuracyOrder: achieved,
  };
}

function nodeIndexOfOffset(offsets: ArrayLike<number>): number {
  for (let index = 0; index < offsets.length; index++) {
    if (Math.abs(offsets[index] as number) <= 1e-14) {
      return index;
    }
  }
  return -1;
}

/**
 * A reusable finite-difference stencil `Σ w_i f(x + offset_i)`. Offsets and
 * weights are immutable and independent of any particular grid.
 */
export class FiniteDifferenceStencil {
  private readonly _offsets: Float64Array;
  private readonly _weights: Float64Array;
  private readonly _derivativeOrder: number;
  private readonly _accuracyOrder: number;

  constructor(
    offsetsOrDerivativeOrder:
      | ArrayLike<number>
      | FiniteDifferenceStencilOptions
      | number,
    weightsOrAccuracyOrder?: ArrayLike<number> | number,
    optionsOrSide?: FiniteDifferenceStencilOptions | FiniteDifferenceSide | number,
  ) {
    if (typeof offsetsOrDerivativeOrder === "number") {
      const derivativeOrder = assertPositiveInteger(
        offsetsOrDerivativeOrder,
        "derivativeOrder",
      );
      const accuracyOrder =
        weightsOrAccuracyOrder === undefined
          ? 2
          : assertPositiveInteger(weightsOrAccuracyOrder, "accuracyOrder");
      const resolved = resolveStencilOptions(optionsOrSide, {
        derivativeOrder,
        accuracyOrder,
        side: "central",
      });
      const data = generateStencilData(
        derivativeOrder,
        accuracyOrder,
        resolved.side,
        resolved.spacing,
      );
      this._offsets = data.offsets;
      this._weights = data.weights;
      this._derivativeOrder = derivativeOrder;
      this._accuracyOrder = data.accuracyOrder;
      return;
    }
    if (
      offsetsOrDerivativeOrder !== null &&
      typeof offsetsOrDerivativeOrder === "object" &&
      !isArrayLike(offsetsOrDerivativeOrder)
    ) {
      const rawObject = assertOptionsObject(offsetsOrDerivativeOrder);
      if (rawObject.offsets !== undefined || rawObject.weights !== undefined) {
        if (rawObject.offsets === undefined || rawObject.weights === undefined) {
          throw new TypeError("object stencil requires both offsets and weights");
        }
        const built = new FiniteDifferenceStencil(
          rawObject.offsets as ArrayLike<number>,
          rawObject.weights as ArrayLike<number>,
          rawObject,
        );
        this._offsets = built._offsets;
        this._weights = built._weights;
        this._derivativeOrder = built._derivativeOrder;
        this._accuracyOrder = built._accuracyOrder;
        return;
      }
      const resolved = resolveStencilOptions(offsetsOrDerivativeOrder);
      const data = generateStencilData(
        resolved.derivativeOrder,
        resolved.accuracyOrder,
        resolved.side,
        resolved.spacing,
      );
      this._offsets = data.offsets;
      this._weights = data.weights;
      this._derivativeOrder = resolved.derivativeOrder;
      this._accuracyOrder =
        resolved.accuracyOrder === undefined
          ? data.accuracyOrder
          : Math.max(resolved.accuracyOrder, data.accuracyOrder);
      return;
    }
    const offsets = readFiniteArray(offsetsOrDerivativeOrder, "offsets");
    if (!isArrayLike(weightsOrAccuracyOrder)) {
      throw new TypeError("weights must be an array-like of numbers");
    }
    const weights = readFiniteArray(weightsOrAccuracyOrder, "weights");
    if (offsets.length !== weights.length) {
      throw new RangeError("offsets and weights must have the same length");
    }
    if (offsets.length === 0) {
      throw new RangeError("stencil must contain at least one offset");
    }
    for (let left = 0; left < offsets.length; left++) {
      for (let right = left + 1; right < offsets.length; right++) {
        if ((offsets[left] as number) === (offsets[right] as number)) {
          throw new RangeError("offsets must be distinct");
        }
      }
    }
    let derivativeOrder: number;
    let accuracyOrder: number | undefined;
    let spacing = 1;
    if (typeof optionsOrSide === "number") {
      derivativeOrder = assertPositiveInteger(
        optionsOrSide,
        "derivativeOrder",
      );
    } else if (optionsOrSide === undefined) {
      derivativeOrder = inferDerivativeOrder(offsets, weights);
    } else {
      const raw =
        typeof optionsOrSide === "string"
          ? { side: optionsOrSide }
          : assertOptionsObject(optionsOrSide);
      if (raw.derivativeOrder === undefined && raw.order === undefined) {
        derivativeOrder = inferDerivativeOrder(offsets, weights);
      } else {
        derivativeOrder = assertPositiveInteger(
          raw.derivativeOrder ?? raw.order,
          "derivativeOrder",
        );
      }
      const accuracyValue = raw.accuracyOrder ?? raw.accuracy;
      if (accuracyValue !== undefined) {
        accuracyOrder = assertPositiveInteger(accuracyValue, "accuracyOrder");
      }
      const spacingValue = raw.spacing ?? raw.h ?? raw.step ?? raw.dx;
      if (spacingValue !== undefined) {
        spacing = assertPositiveFinite(spacingValue, "spacing");
      }
    }
    const scaled = scaleStencilData(
      offsets,
      weights,
      spacing,
      derivativeOrder,
    );
    this._offsets = scaled.offsets;
    this._weights = scaled.weights;
    this._derivativeOrder = derivativeOrder;
    const achieved = accuracyFromMomentExactness(
      scaled.offsets,
      scaled.weights,
      derivativeOrder,
    );
    this._accuracyOrder =
      accuracyOrder === undefined
        ? Math.max(1, achieved)
        : accuracyOrder;
  }

  static central(
    derivativeOrderOrOptions:
      | number
      | FiniteDifferenceStencilOptions = 1,
    accuracyOrder = 2,
    options?: FiniteDifferenceStencilOptions | number,
  ): FiniteDifferenceStencil {
    if (typeof derivativeOrderOrOptions !== "number") {
      const resolved = resolveStencilOptions(derivativeOrderOrOptions, {
        derivativeOrder: 1,
        accuracyOrder: 2,
        side: "central",
      });
      return new FiniteDifferenceStencil(
        resolved.derivativeOrder,
        resolved.accuracyOrder,
        { side: "central", spacing: resolved.spacing },
      );
    }
    const resolved = resolveStencilOptions(options, {
      derivativeOrder: derivativeOrderOrOptions,
      accuracyOrder,
      side: "central",
    });
    return new FiniteDifferenceStencil(
      resolved.derivativeOrder,
      resolved.accuracyOrder,
      { side: "central", spacing: resolved.spacing },
    );
  }

  static forward(
    derivativeOrderOrOptions:
      | number
      | FiniteDifferenceStencilOptions = 1,
    accuracyOrder = 1,
    options?: FiniteDifferenceStencilOptions | number,
  ): FiniteDifferenceStencil {
    if (typeof derivativeOrderOrOptions !== "number") {
      const resolved = resolveStencilOptions(derivativeOrderOrOptions, {
        derivativeOrder: 1,
        accuracyOrder: 1,
        side: "forward",
      });
      return new FiniteDifferenceStencil(
        resolved.derivativeOrder,
        resolved.accuracyOrder,
        { side: "forward", spacing: resolved.spacing },
      );
    }
    const resolved = resolveStencilOptions(options, {
      derivativeOrder: derivativeOrderOrOptions,
      accuracyOrder,
      side: "forward",
    });
    return new FiniteDifferenceStencil(
      resolved.derivativeOrder,
      resolved.accuracyOrder,
      { side: "forward", spacing: resolved.spacing },
    );
  }

  static backward(
    derivativeOrderOrOptions:
      | number
      | FiniteDifferenceStencilOptions = 1,
    accuracyOrder = 1,
    options?: FiniteDifferenceStencilOptions | number,
  ): FiniteDifferenceStencil {
    if (typeof derivativeOrderOrOptions !== "number") {
      const resolved = resolveStencilOptions(derivativeOrderOrOptions, {
        derivativeOrder: 1,
        accuracyOrder: 1,
        side: "backward",
      });
      return new FiniteDifferenceStencil(
        resolved.derivativeOrder,
        resolved.accuracyOrder,
        { side: "backward", spacing: resolved.spacing },
      );
    }
    const resolved = resolveStencilOptions(options, {
      derivativeOrder: derivativeOrderOrOptions,
      accuracyOrder,
      side: "backward",
    });
    return new FiniteDifferenceStencil(
      resolved.derivativeOrder,
      resolved.accuracyOrder,
      { side: "backward", spacing: resolved.spacing },
    );
  }

  static oneSided(
    derivativeOrderOrOptions:
      | number
      | FiniteDifferenceStencilOptions = 1,
    accuracyOrder = 1,
    direction: "forward" | "backward" = "forward",
    options?: FiniteDifferenceStencilOptions | number,
  ): FiniteDifferenceStencil {
    if (
      typeof derivativeOrderOrOptions !== "number" &&
      derivativeOrderOrOptions !== null &&
      typeof derivativeOrderOrOptions === "object"
    ) {
      const raw = assertOptionsObject(derivativeOrderOrOptions);
      const side = resolveSide(raw.side ?? raw.direction ?? direction, "forward");
      if (side === "central") {
        throw new RangeError("oneSided direction must be forward or backward");
      }
      const resolved = resolveStencilOptions(raw, {
        derivativeOrder: 1,
        accuracyOrder: 1,
        side,
      });
      return new FiniteDifferenceStencil(
        resolved.derivativeOrder,
        resolved.accuracyOrder,
        { side, spacing: resolved.spacing },
      );
    }
    const side = resolveSide(direction, "forward");
    if (side === "central") {
      throw new RangeError("oneSided direction must be forward or backward");
    }
    const resolved = resolveStencilOptions(options, {
      derivativeOrder: derivativeOrderOrOptions as number,
      accuracyOrder,
      side,
    });
    return new FiniteDifferenceStencil(
      resolved.derivativeOrder,
      resolved.accuracyOrder,
      { side, spacing: resolved.spacing },
    );
  }

  static create(
    derivativeOrderOrOptions:
      | number
      | FiniteDifferenceStencilOptions = 1,
    accuracyOrder = 2,
    options?: FiniteDifferenceStencilOptions | string | number,
  ): FiniteDifferenceStencil {
    if (typeof derivativeOrderOrOptions !== "number") {
      const resolved = resolveStencilOptions(derivativeOrderOrOptions, {
        derivativeOrder: 1,
        accuracyOrder: 2,
        side: "central",
      });
      return new FiniteDifferenceStencil(
        resolved.derivativeOrder,
        resolved.accuracyOrder,
        { side: resolved.side, spacing: resolved.spacing },
      );
    }
    const resolved = resolveStencilOptions(options, {
      derivativeOrder: derivativeOrderOrOptions,
      accuracyOrder,
      side: "central",
    });
    return new FiniteDifferenceStencil(
      resolved.derivativeOrder,
      resolved.accuracyOrder,
      { side: resolved.side, spacing: resolved.spacing },
    );
  }

  static fromOffsets(
    offsets: ArrayLike<number>,
    derivativeOrder = 1,
    options?: FiniteDifferenceStencilOptions | number,
  ): FiniteDifferenceStencil {
    const checkedOrder = assertPositiveInteger(
      derivativeOrder,
      "derivativeOrder",
    );
    const positions = readFiniteArray(offsets, "offsets");
    if (positions.length <= checkedOrder) {
      throw new RangeError(
        "offsets must contain at least derivativeOrder + 1 points",
      );
    }
    const weights = fornbergWeights(0, positions, checkedOrder);
    let spacing = 1;
    let accuracyOrder: number | undefined;
    if (typeof options === "number") {
      spacing = assertPositiveFinite(options, "spacing");
    } else if (options !== undefined) {
      const raw = assertOptionsObject(options);
      const spacingValue = raw.spacing ?? raw.h ?? raw.step ?? raw.dx;
      if (spacingValue !== undefined) {
        spacing = assertPositiveFinite(spacingValue, "spacing");
      }
      const accuracyValue = raw.accuracyOrder ?? raw.accuracy;
      if (accuracyValue !== undefined) {
        accuracyOrder = assertPositiveInteger(accuracyValue, "accuracyOrder");
      }
    }
    const scaled = scaleStencilData(
      positions,
      weights,
      spacing,
      checkedOrder,
    );
    const achieved = accuracyFromMomentExactness(
      scaled.offsets,
      scaled.weights,
      checkedOrder,
    );
    return new FiniteDifferenceStencil(
      scaled.offsets,
      scaled.weights,
      {
        derivativeOrder: checkedOrder,
        accuracyOrder:
          accuracyOrder === undefined
            ? Math.max(1, achieved)
            : accuracyOrder,
      },
    );
  }

  static forOffsets(
    offsets: ArrayLike<number>,
    derivativeOrder = 1,
    options?: FiniteDifferenceStencilOptions | number,
  ): FiniteDifferenceStencil {
    return FiniteDifferenceStencil.fromOffsets(
      offsets,
      derivativeOrder,
      options,
    );
  }

  static deserialize(json: unknown): FiniteDifferenceStencil {
    const record = parseSerialized(json, "FiniteDifferenceStencil");
    if (!Array.isArray(record.offsets)) {
      throw new TypeError("offsets must be an array");
    }
    if (!Array.isArray(record.weights)) {
      throw new TypeError("weights must be an array");
    }
    const offsets = readFiniteArray(record.offsets, "offsets");
    const weights = readFiniteArray(record.weights, "weights");
    return new FiniteDifferenceStencil(offsets, weights, {
      derivativeOrder: readNumber(record, "derivativeOrder"),
      accuracyOrder: readNumber(record, "accuracyOrder"),
    });
  }

  get offsets(): Float64Array {
    return this._offsets.slice();
  }

  get weights(): Float64Array {
    return this._weights.slice();
  }

  get derivativeOrder(): number {
    return this._derivativeOrder;
  }

  get accuracyOrder(): number {
    return this._accuracyOrder;
  }

  get order(): number {
    return this._derivativeOrder;
  }

  get accuracy(): number {
    return this._accuracyOrder;
  }

  get nodeOffset(): number {
    return 0;
  }

  get length(): number {
    return this._offsets.length;
  }

  get size(): number {
    return this._offsets.length;
  }

  /** Index in `offsets` where the evaluation point (offset zero) sits. */
  get nodeIndex(): number {
    return nodeIndexOfOffset(this._offsets);
  }

  get nodePosition(): number {
    return this.nodeIndex;
  }

  scaled(spacing: number): FiniteDifferenceStencil {
    const checked = assertPositiveFinite(spacing, "spacing");
    const scaled = scaleStencilData(
      this._offsets,
      this._weights,
      checked,
      this._derivativeOrder,
    );
    return new FiniteDifferenceStencil(scaled.offsets, scaled.weights, {
      derivativeOrder: this._derivativeOrder,
      accuracyOrder: this._accuracyOrder,
    });
  }

  withSpacing(spacing: number): FiniteDifferenceStencil {
    return this.scaled(spacing);
  }

  forSpacing(spacing: number): FiniteDifferenceStencil {
    return this.scaled(spacing);
  }

  weightsFor(spacing: number): Float64Array {
    return this.scaled(spacing).weights;
  }

  offsetsFor(spacing: number): Float64Array {
    return this.scaled(spacing).offsets;
  }

  apply(input: RealFunction, x: number, spacing?: number): number;
  apply(values: ArrayLike<number>, index: number, spacing?: number): number;
  apply(
    input: RealFunction | ArrayLike<number>,
    location: number,
    spacing = 1,
  ): number {
    const step = assertPositiveFinite(spacing, "spacing");
    const checkedLocation = assertFiniteNumber(location, "location");
    const factor = Math.pow(step, this._derivativeOrder);
    let sum = 0;
    if (typeof input === "function") {
      for (let index = 0; index < this._offsets.length; index++) {
        const argument =
          checkedLocation + (this._offsets[index] as number) * step;
        const value = input(argument);
        if (typeof value !== "number" || !Number.isFinite(value)) {
          throw new TypeError(`f(${argument}) must return a finite number`);
        }
        sum += (this._weights[index] as number) * value;
      }
      return sum / factor;
    }
    if (!isArrayLike(input)) {
      throw new TypeError("apply expects a function or array-like of numbers");
    }
    if (!Number.isInteger(checkedLocation)) {
      throw new TypeError("grid index must be an integer");
    }
    for (let index = 0; index < this._offsets.length; index++) {
      const offset = this._offsets[index] as number;
      const rounded = Math.round(offset);
      if (Math.abs(offset - rounded) > 1e-9) {
        throw new RangeError(
          "grid application requires integer relative offsets",
        );
      }
      const neighbor = checkedLocation + rounded;
      if (neighbor < 0 || neighbor >= input.length) {
        throw new RangeError("stencil extends outside the sampled grid");
      }
      const value = input[neighbor];
      if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new TypeError(`values[${neighbor}] must be a finite number`);
      }
      sum += (this._weights[index] as number) * value;
    }
    return sum / factor;
  }

  applyFunction(f: RealFunction, x: number, spacing = 1): number {
    return this.apply(f, x, spacing);
  }

  applyGrid(values: ArrayLike<number>, index: number, spacing = 1): number {
    return this.apply(values, index, spacing);
  }

  estimate(input: RealFunction, x: number, spacing?: number): number;
  estimate(values: ArrayLike<number>, index: number, spacing?: number): number;
  estimate(
    input: RealFunction | ArrayLike<number>,
    location: number,
    spacing = 1,
  ): number {
    if (typeof input === "function") {
      return this.apply(input, location, spacing);
    }
    return this.apply(input, location, spacing);
  }

  validate(): true | string {
    if (!Number.isInteger(this._derivativeOrder) || this._derivativeOrder <= 0) {
      return "derivativeOrder must be a positive integer";
    }
    if (!Number.isInteger(this._accuracyOrder) || this._accuracyOrder <= 0) {
      return "accuracyOrder must be a positive integer";
    }
    if (this._offsets.length !== this._weights.length) {
      return "offsets and weights must have the same length";
    }
    if (this._offsets.length <= this._derivativeOrder) {
      return "stencil needs more than derivativeOrder points";
    }
    for (let index = 0; index < this._offsets.length; index++) {
      if (!Number.isFinite(this._offsets[index])) {
        return `offset ${index} must be finite`;
      }
      if (!Number.isFinite(this._weights[index])) {
        return `weight ${index} must be finite`;
      }
      for (let other = index + 1; other < this._offsets.length; other++) {
        if (this._offsets[index] === this._offsets[other]) {
          return "offsets must be distinct";
        }
      }
    }
    const requiredDegree =
      this._derivativeOrder + this._accuracyOrder - 1;
    for (let degree = 0; degree <= requiredDegree; degree++) {
      const error = momentResidual(
        this._offsets,
        this._weights,
        degree,
        this._derivativeOrder,
      );
      const target =
        degree === this._derivativeOrder ? factorial(degree) : 0;
      const scale = Math.max(
        1,
        factorial(this._derivativeOrder),
        Math.abs(target),
      );
      if (error > 1e-6 * scale) {
        return `stencil moments do not match derivativeOrder at degree ${degree}`;
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("FiniteDifferenceStencil", {
      offsets: serializeNumbers(this._offsets),
      weights: serializeNumbers(this._weights),
      derivativeOrder: this._derivativeOrder,
      accuracyOrder: this._accuracyOrder,
    });
  }
}

function inferDerivativeOrder(
  offsets: ArrayLike<number>,
  weights: ArrayLike<number>,
): number {
  const maxOrder = Math.max(1, offsets.length - 1);
  let bestOrder = 1;
  let bestScore = -1;
  for (let order = 1; order <= maxOrder; order++) {
    let score = 0;
    let matches = true;
    for (let degree = 0; degree < offsets.length; degree++) {
      const target = degree === order ? factorial(order) : 0;
      let sum = 0;
      let absolute = 0;
      for (let index = 0; index < offsets.length; index++) {
        const power =
          degree === 0 ? 1 : Math.pow(offsets[index] as number, degree);
        const term = (weights[index] as number) * power;
        sum += term;
        absolute += Math.abs(term);
      }
      const tolerance =
        1e-7 * Math.max(1, factorial(order), absolute, Math.abs(target));
      if (Math.abs(sum - target) <= tolerance) {
        score++;
      } else {
        matches = false;
        break;
      }
    }
    if (matches && score > bestScore) {
      bestScore = score;
      bestOrder = order;
    }
  }
  return bestOrder;
}

export interface FiniteDifferencePlanOptions {
  spacing?: number;
  h?: number;
  step?: number;
  dx?: number;
  start?: number;
  x0?: number;
  nodes?: ArrayLike<number>;
  coordinates?: ArrayLike<number>;
  x?: ArrayLike<number>;
  derivativeOrder?: number;
  order?: number;
  accuracyOrder?: number;
  accuracy?: number;
  periodic?: boolean;
  size?: number;
  length?: number;
  n?: number;
}

interface ResolvedPlanOptions {
  spacing: number | null;
  nodes: Float64Array | null;
  start: number;
  derivativeOrder: number;
  accuracyOrder: number;
  periodic: boolean;
  size: number | undefined;
}

function resolvePlanOptions(
  raw: Record<string, unknown>,
): ResolvedPlanOptions {
  const derivativeOrder = readOptionalPositiveInteger(
    raw.derivativeOrder ?? raw.order,
    "derivativeOrder",
    1,
  );
  const accuracyOrder = readOptionalPositiveInteger(
    raw.accuracyOrder ?? raw.accuracy,
    "accuracyOrder",
    2,
  );
  const periodic = readOptionalBoolean(raw.periodic, "periodic", false);
  const startValue = raw.start ?? raw.x0;
  const start =
    startValue === undefined
      ? 0
      : assertFiniteNumber(startValue, "start");
  const nodesValue = raw.nodes ?? raw.coordinates ?? raw.x;
  const spacingValue = raw.spacing ?? raw.h ?? raw.step ?? raw.dx;
  const sizeValue = raw.size ?? raw.length ?? raw.n;
  const size =
    sizeValue === undefined
      ? undefined
      : assertPositiveInteger(sizeValue, "size");
  if (nodesValue !== undefined && spacingValue !== undefined) {
    // Explicit nodes take precedence; spacing is only used for uniform plans.
  }
  if (nodesValue !== undefined) {
    const nodes = readFiniteArray(nodesValue, "nodes");
    if (nodes.length < derivativeOrder + 1) {
      throw new RangeError(
        "nodes must contain at least derivativeOrder + 1 points",
      );
    }
    for (let index = 1; index < nodes.length; index++) {
      if ((nodes[index] as number) <= (nodes[index - 1] as number)) {
        throw new RangeError("nodes must be strictly ascending");
      }
    }
    if (periodic) {
      throw new RangeError(
        "periodic finite-difference plans require a uniform spacing grid",
      );
    }
    return {
      spacing: null,
      nodes,
      start: nodes[0] as number,
      derivativeOrder,
      accuracyOrder,
      periodic,
      size: nodes.length,
    };
  }
  if (spacingValue === undefined) {
    throw new TypeError(
      "a plan requires either a uniform spacing or explicit nodes",
    );
  }
  const spacing = assertPositiveFinite(spacingValue, "spacing");
  return {
    spacing,
    nodes: null,
    start,
    derivativeOrder,
    accuracyOrder,
    periodic,
    size,
  };
}

interface ExplicitNodeStencil {
  readonly stencil: FiniteDifferenceStencil;
  readonly start: number;
  readonly size: number;
}

/**
 * Reusable finite-difference operator over a uniform grid or explicit ascending
 * node coordinates. Applying a plan is `O(n · s)` for `n` nodes and stencil
 * width `s`; boundary rows are explicit one-sided stencils.
 */
export class FiniteDifferencePlan {
  private readonly _spacing: number | null;
  private readonly _nodes: Float64Array | null;
  private readonly _start: number;
  private readonly _derivativeOrder: number;
  private readonly _accuracyOrder: number;
  private readonly _periodic: boolean;
  private readonly _size: number | undefined;
  private readonly _interiorStencil: FiniteDifferenceStencil | null;
  private readonly _stencilWidth: number;
  private readonly _boundaryCache = new Map<string, FiniteDifferenceStencil>();
  private readonly _explicitStencils: ExplicitNodeStencil[] | null;

  constructor(
    optionsOrNodesOrSpacing?:
      | FiniteDifferencePlanOptions
      | ArrayLike<number>
      | number,
    maybeOptionsOrSecond?:
      | FiniteDifferencePlanOptions
      | ArrayLike<number>
      | number,
  ) {
    let raw: Record<string, unknown> = {};
    if (optionsOrNodesOrSpacing === undefined) {
      raw = {};
    } else if (typeof optionsOrNodesOrSpacing === "number") {
      const first = optionsOrNodesOrSpacing;
      if (typeof maybeOptionsOrSecond === "number") {
        const second = maybeOptionsOrSecond;
        const firstLooksLikeSize =
          Number.isInteger(first) &&
          first >= 2 &&
          (second < first || !Number.isInteger(second));
        if (firstLooksLikeSize) {
          raw = { size: first, spacing: second };
        } else {
          raw = { spacing: first, size: second };
        }
      } else if (
        maybeOptionsOrSecond !== undefined &&
        typeof maybeOptionsOrSecond === "object" &&
        !isArrayLike(maybeOptionsOrSecond)
      ) {
        raw = {
          ...assertOptionsObject(maybeOptionsOrSecond),
          spacing: first,
        };
      } else {
        raw = { spacing: first };
      }
    } else if (isArrayLike(optionsOrNodesOrSpacing)) {
      const options =
        maybeOptionsOrSecond === undefined
          ? {}
          : assertOptionsObject(maybeOptionsOrSecond);
      raw = { ...options, nodes: optionsOrNodesOrSpacing };
    } else if (
      optionsOrNodesOrSpacing !== null &&
      typeof optionsOrNodesOrSpacing === "object"
    ) {
      raw = assertOptionsObject(optionsOrNodesOrSpacing);
    } else {
      throw new TypeError("invalid finite-difference plan options");
    }
    const resolved = resolvePlanOptions(raw);
    this._spacing = resolved.spacing;
    this._nodes = resolved.nodes;
    this._start = resolved.start;
    this._derivativeOrder = resolved.derivativeOrder;
    this._accuracyOrder = resolved.accuracyOrder;
    this._periodic = resolved.periodic;
    this._size = resolved.size;
    if (resolved.nodes === null) {
      this._interiorStencil = FiniteDifferenceStencil.central(
        resolved.derivativeOrder,
        resolved.accuracyOrder,
      );
      this._stencilWidth = this._interiorStencil.length;
      this._explicitStencils = null;
    } else {
      this._interiorStencil = null;
      const nodes = resolved.nodes;
      const n = nodes.length;
      const width = Math.min(
        buildStandardOffsets(
          resolved.derivativeOrder,
          resolved.accuracyOrder,
          "central",
        ).length,
        n,
      );
      this._stencilWidth = width;
      if (width <= resolved.derivativeOrder) {
        throw new RangeError(
          "grid must contain enough nodes for the requested derivative",
        );
      }
      const half = Math.floor((width - 1) / 2);
      const stencils: ExplicitNodeStencil[] = new Array(n);
      for (let index = 0; index < n; index++) {
        const windowStart = clamp(index - half, 0, n - width);
        const offsets = new Float64Array(width);
        for (let k = 0; k < width; k++) {
          offsets[k] =
            (nodes[windowStart + k] as number) -
            (nodes[index] as number);
        }
        const weights = fornbergWeights(0, offsets, resolved.derivativeOrder);
        const accuracy = Math.max(
          1,
          accuracyFromMomentExactness(
            offsets,
            weights,
            resolved.derivativeOrder,
          ),
        );
        stencils[index] = {
          stencil: new FiniteDifferenceStencil(offsets, weights, {
            derivativeOrder: resolved.derivativeOrder,
            accuracyOrder: accuracy,
          }),
          start: windowStart,
          size: width,
        };
      }
      this._explicitStencils = stencils;
    }
  }

  static uniform(
    spacingOrOptions: number | FiniteDifferencePlanOptions,
    options?: FiniteDifferencePlanOptions | number,
  ): FiniteDifferencePlan {
    if (typeof spacingOrOptions === "number") {
      if (typeof options === "number") {
        return new FiniteDifferencePlan(spacingOrOptions, options);
      }
      return new FiniteDifferencePlan({
        ...(options ?? {}),
        spacing: spacingOrOptions,
      });
    }
    return new FiniteDifferencePlan({
      ...spacingOrOptions,
      periodic: spacingOrOptions.periodic ?? false,
    });
  }

  static periodic(
    spacingOrOptions: number | FiniteDifferencePlanOptions,
    options?: FiniteDifferencePlanOptions,
  ): FiniteDifferencePlan {
    if (typeof spacingOrOptions === "number") {
      return new FiniteDifferencePlan({
        ...(options ?? {}),
        spacing: spacingOrOptions,
        periodic: true,
      });
    }
    return new FiniteDifferencePlan({
      ...spacingOrOptions,
      periodic: true,
    });
  }

  static fromNodes(
    nodes: ArrayLike<number>,
    options?: FiniteDifferencePlanOptions,
  ): FiniteDifferencePlan {
    return new FiniteDifferencePlan({
      ...(options ?? {}),
      nodes,
    });
  }

  static create(
    optionsOrNodesOrSpacing?:
      | FiniteDifferencePlanOptions
      | ArrayLike<number>
      | number,
    options?: FiniteDifferencePlanOptions,
  ): FiniteDifferencePlan {
    if (isArrayLike(optionsOrNodesOrSpacing)) {
      return new FiniteDifferencePlan(optionsOrNodesOrSpacing, options);
    }
    if (typeof optionsOrNodesOrSpacing === "number") {
      return new FiniteDifferencePlan({
        ...(options ?? {}),
        spacing: optionsOrNodesOrSpacing,
      });
    }
    return new FiniteDifferencePlan(optionsOrNodesOrSpacing);
  }

  static deserialize(json: unknown): FiniteDifferencePlan {
    const record = parseSerialized(json, "FiniteDifferencePlan");
    const derivativeOrder = readNumber(record, "derivativeOrder");
    const accuracyOrder = readNumber(record, "accuracyOrder");
    const periodic = Boolean(record.periodic);
    const rawNodes = record.nodes;
    const rawSpacing = record.spacing;
    if (rawNodes !== undefined && rawNodes !== null) {
      if (!Array.isArray(rawNodes)) {
        throw new TypeError("nodes must be an array");
      }
      return new FiniteDifferencePlan({
        nodes: readFiniteArray(rawNodes, "nodes"),
        derivativeOrder,
        accuracyOrder,
        periodic,
      });
    }
    const spacing = readNumber(record, "spacing");
    const size = readOptionalInteger(record, "size");
    const start = record.start === undefined ? 0 : readNumber(record, "start");
    const options: FiniteDifferencePlanOptions = {
      spacing,
      derivativeOrder,
      accuracyOrder,
      periodic,
      start,
    };
    if (size !== undefined) {
      options.size = size;
    }
    return new FiniteDifferencePlan(options);
  }

  get spacing(): number | null {
    return this._spacing;
  }

  get nodes(): Float64Array {
    if (this._nodes !== null) {
      return this._nodes.slice();
    }
    if (this._spacing !== null && this._size !== undefined) {
      const nodes = new Float64Array(this._size);
      for (let index = 0; index < this._size; index++) {
        nodes[index] = this._start + index * this._spacing;
      }
      return nodes;
    }
    return new Float64Array(0);
  }

  get derivativeOrder(): number {
    return this._derivativeOrder;
  }

  get order(): number {
    return this._derivativeOrder;
  }

  get accuracyOrder(): number {
    return this._accuracyOrder;
  }

  get periodic(): boolean {
    return this._periodic;
  }

  get size(): number | null {
    return this._size ?? null;
  }

  get nodeCount(): number | null {
    return this._size ?? null;
  }

  get interiorStencil(): FiniteDifferenceStencil | null {
    return this._interiorStencil;
  }

  get stencils(): FiniteDifferenceStencil[] {
    if (this._explicitStencils !== null) {
      return this._explicitStencils.map((entry) => entry.stencil);
    }
    const count = this._size;
    if (count === undefined || this._spacing === null) {
      return [];
    }
    const result: FiniteDifferenceStencil[] = [];
    for (let index = 0; index < count; index++) {
      result.push(this.stencilForUniform(index, count));
    }
    return result;
  }

  private stencilForUniform(
    index: number,
    nodeCount: number,
  ): FiniteDifferenceStencil {
    const width = Math.min(this._stencilWidth, nodeCount);
    if (width <= this._derivativeOrder) {
      throw new RangeError(
        "grid must contain enough nodes for the requested derivative",
      );
    }
    if (
      this._interiorStencil !== null &&
      width === this._stencilWidth &&
      !this._periodic
    ) {
      const half = Math.floor((width - 1) / 2);
      const windowStart = clamp(index - half, 0, nodeCount - width);
      if (windowStart === index - half) {
        return this._interiorStencil;
      }
    }
    const half = Math.floor((width - 1) / 2);
    const windowStart = clamp(index - half, 0, nodeCount - width);
    const offsetStart = windowStart - index;
    const key = `${width}:${offsetStart}`;
    const cached = this._boundaryCache.get(key);
    if (cached !== undefined) {
      return cached;
    }
    const offsets = new Float64Array(width);
    for (let k = 0; k < width; k++) {
      offsets[k] = offsetStart + k;
    }
    const weights = fornbergWeights(0, offsets, this._derivativeOrder);
    const accuracy = Math.max(
      1,
      accuracyFromMomentExactness(
        offsets,
        weights,
        this._derivativeOrder,
      ),
    );
    const stencil = new FiniteDifferenceStencil(offsets, weights, {
      derivativeOrder: this._derivativeOrder,
      accuracyOrder: accuracy,
    });
    this._boundaryCache.set(key, stencil);
    return stencil;
  }

  stencilAt(index: number, nodeCount?: number): FiniteDifferenceStencil {
    const checkedIndex = assertFiniteNumber(index, "index");
    if (!Number.isInteger(checkedIndex)) {
      throw new TypeError("index must be an integer");
    }
    if (this._explicitStencils !== null) {
      if (checkedIndex < 0 || checkedIndex >= this._explicitStencils.length) {
        throw new RangeError("index out of range");
      }
      return (this._explicitStencils[checkedIndex] as ExplicitNodeStencil).stencil;
    }
    const count =
      nodeCount === undefined
        ? this._size
        : assertPositiveInteger(nodeCount, "nodeCount");
    if (count === undefined) {
      throw new RangeError(
        "nodeCount is required when the uniform plan has no fixed size",
      );
    }
    if (checkedIndex < 0 || checkedIndex >= count) {
      throw new RangeError("index out of range");
    }
    return this.stencilForUniform(checkedIndex, count);
  }

  stencil(index: number, nodeCount?: number): FiniteDifferenceStencil {
    return this.stencilAt(index, nodeCount);
  }

  apply(values: ArrayLike<number>, out?: Float64Array): Float64Array {
    if (this._explicitStencils !== null && this._nodes !== null) {
      const n = this._nodes.length;
      if (values.length !== n) {
        throw new RangeError(`values must have length ${n}`);
      }
      const data = readFiniteArray(values, "values", n);
      if (this._size !== undefined && n !== this._size) {
        throw new RangeError(`plan expects ${this._size} nodes`);
      }
      const alias = prepareAliasedOutput(values, out, n);
      const destination = alias.result;
      for (let index = 0; index < n; index++) {
        const entry = this._explicitStencils[index] as ExplicitNodeStencil;
        const weights = entry.stencil.weights;
        let sum = 0;
        for (let k = 0; k < entry.size; k++) {
          sum +=
            (weights[k] as number) *
            (data[entry.start + k] as number);
        }
        destination[index] = sum;
      }
      return finishAliasedOutput(destination, alias.copyTo);
    }
    const spacing = this._spacing;
    if (spacing === null) {
      throw new RangeError("plan has no grid spacing");
    }
    const n = values.length;
    if (this._size !== undefined && n !== this._size) {
      throw new RangeError(`plan expects ${this._size} nodes`);
    }
    if (n === 0) {
      return prepareAliasedOutput(values, out, 0).result;
    }
    if (n < this._derivativeOrder + 1) {
      throw new RangeError(
        "grid must contain enough nodes for the requested derivative",
      );
    }
    const data = readFiniteArray(values, "values", n);
    const alias = prepareAliasedOutput(values, out, n);
    const destination = alias.result;
    const factor = Math.pow(spacing, this._derivativeOrder);
    if (this._periodic) {
      const stencil = this._interiorStencil as FiniteDifferenceStencil;
      if (n < stencil.length) {
        throw new RangeError(
          "periodic grid must contain at least one full stencil width",
        );
      }
      const offsets = stencil.offsets;
      const weights = stencil.weights;
      for (let index = 0; index < n; index++) {
        let sum = 0;
        for (let k = 0; k < offsets.length; k++) {
          const offset = Math.round(offsets[k] as number);
          let neighbor = (index + offset) % n;
          if (neighbor < 0) {
            neighbor += n;
          }
          sum += (weights[k] as number) * (data[neighbor] as number);
        }
        destination[index] = sum / factor;
      }
      return finishAliasedOutput(destination, alias.copyTo);
    }
    for (let index = 0; index < n; index++) {
      const stencil = this.stencilForUniform(index, n);
      const offsets = stencil.offsets;
      const weights = stencil.weights;
      let sum = 0;
      for (let k = 0; k < offsets.length; k++) {
        const neighbor = index + Math.round(offsets[k] as number);
        sum += (weights[k] as number) * (data[neighbor] as number);
      }
      destination[index] = sum / factor;
    }
    return finishAliasedOutput(destination, alias.copyTo);
  }

  differentiate(values: ArrayLike<number>, out?: Float64Array): Float64Array {
    return this.apply(values, out);
  }

  derivative(values: ArrayLike<number>, out?: Float64Array): Float64Array {
    return this.apply(values, out);
  }

  compute(values: ArrayLike<number>, out?: Float64Array): Float64Array {
    return this.apply(values, out);
  }

  applyInPlace(values: Float64Array): Float64Array {
    if (!(values instanceof Float64Array)) {
      throw new TypeError("values must be a Float64Array");
    }
    return this.apply(values, values);
  }

  applyFunction(f: RealFunction, out?: Float64Array): Float64Array {
    if (typeof f !== "function") {
      throw new TypeError("f must be a function");
    }
    let nodes: Float64Array;
    if (this._nodes !== null) {
      nodes = this._nodes;
    } else if (this._spacing !== null && this._size !== undefined) {
      nodes = new Float64Array(this._size);
      for (let index = 0; index < this._size; index++) {
        nodes[index] = this._start + index * this._spacing;
      }
    } else {
      throw new RangeError(
        "applyFunction requires fixed plan size or explicit nodes",
      );
    }
    const values = new Float64Array(nodes.length);
    for (let index = 0; index < nodes.length; index++) {
      const x = nodes[index] as number;
      const value = f(x);
      if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new TypeError(`f(${x}) must return a finite number`);
      }
      values[index] = value;
    }
    return this.apply(values, out);
  }

  validate(): true | string {
    if (
      !Number.isInteger(this._derivativeOrder) ||
      this._derivativeOrder <= 0
    ) {
      return "derivativeOrder must be a positive integer";
    }
    if (!Number.isInteger(this._accuracyOrder) || this._accuracyOrder <= 0) {
      return "accuracyOrder must be a positive integer";
    }
    if (this._nodes !== null) {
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
      }
      if (this._explicitStencils === null) {
        return "explicit nodes are missing stencils";
      }
      for (let index = 0; index < this._explicitStencils.length; index++) {
        const result = (
          this._explicitStencils[index] as ExplicitNodeStencil
        ).stencil.validate();
        if (result !== true) {
          return `stencil ${index}: ${result}`;
        }
      }
      return true;
    }
    if (this._spacing === null || !Number.isFinite(this._spacing) || this._spacing <= 0) {
      return "spacing must be a positive finite number";
    }
    if (this._interiorStencil === null) {
      return "uniform plan is missing an interior stencil";
    }
    const interior = this._interiorStencil.validate();
    if (interior !== true) {
      return `interior stencil: ${interior}`;
    }
    for (const stencil of this._boundaryCache.values()) {
      const result = stencil.validate();
      if (result !== true) {
        return `boundary stencil: ${result}`;
      }
    }
    return true;
  }

  serialize(): string {
    if (this._nodes !== null) {
      return serializeRecord("FiniteDifferencePlan", {
        nodes: serializeNumbers(this._nodes),
        spacing: null,
        derivativeOrder: this._derivativeOrder,
        accuracyOrder: this._accuracyOrder,
        periodic: this._periodic,
      });
    }
    return serializeRecord("FiniteDifferencePlan", {
      nodes: null,
      spacing: this._spacing,
      start: this._start,
      size: this._size ?? null,
      derivativeOrder: this._derivativeOrder,
      accuracyOrder: this._accuracyOrder,
      periodic: this._periodic,
    });
  }
}
