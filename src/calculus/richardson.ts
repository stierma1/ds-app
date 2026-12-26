import {
  parseSerialized,
  readNumber,
  readOptionalInteger,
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
  readOptionalPositiveInteger,
  serializeNumbers,
  type DerivativeReport,
  type RealFunction,
} from "./support.ts";
import { FiniteDifferenceStencil } from "./finite-difference.ts";
import type {
  FiniteDifferenceSide,
  FiniteDifferenceStencilOptions,
} from "./finite-difference.ts";

export interface RichardsonTableOptions {
  /** Base error-expansion order; default `2`. */
  order?: number;
  /** Alias for `order`. */
  errorOrder?: number;
  /** Step-size refinement factor; default `2`. */
  factor?: number;
  /** Alias for `factor`. */
  ratio?: number;
  /** Base estimates in refinement order. */
  values?: ArrayLike<number>;
  /** Optional per-level step sizes. */
  steps?: ArrayLike<number>;
  /** Optional derivative step for `RichardsonTable.derivative`. */
  step?: number;
  /** Number of refinement levels for factory helpers; default `5`. */
  levels?: number;
  /** Derivative order for `RichardsonTable.derivative`; default `1`. */
  derivativeOrder?: number;
  /** Accuracy order of the base finite-difference stencil; default `2`. */
  accuracyOrder?: number;
  /** Side of the base stencil; default `central`. */
  side?: FiniteDifferenceSide;
}

export interface RichardsonDerivativeOptions extends RichardsonTableOptions {
  derivativeOrder?: number;
  accuracyOrder?: number;
  side?: FiniteDifferenceSide;
}

interface ResolvedOptions {
  order: number;
  factor: number;
  values: Float64Array | null;
  steps: Float64Array | null;
}

function resolveOptions(
  options: unknown,
  valuesOverride?: Float64Array | null,
): ResolvedOptions {
  let raw: Record<string, unknown>;
  if (options === undefined) {
    raw = {};
  } else if (typeof options === "number") {
    raw = { order: options };
  } else {
    raw = assertOptionsObject(options);
  }
  const order = readOptionalPositiveInteger(
    raw.order ?? raw.errorOrder,
    "order",
    2,
  );
  const rawValues = valuesOverride ?? raw.values;
  let values: Float64Array | null = null;
  if (rawValues !== undefined && rawValues !== null) {
    values = readFiniteArray(rawValues, "values");
  }
  let steps: Float64Array | null = null;
  if (raw.steps !== undefined && raw.steps !== null) {
    steps = readFiniteArray(raw.steps, "steps");
    for (let index = 0; index < steps.length; index++) {
      if ((steps[index] as number) <= 0) {
        throw new RangeError(`steps[${index}] must be positive`);
      }
    }
    if (values !== null && steps.length !== values.length) {
      throw new RangeError("steps and values must have the same length");
    }
  }
  let factorValue = raw.factor ?? raw.ratio;
  let factor: number;
  if (factorValue === undefined) {
    if (steps !== null && steps.length >= 2) {
      factor = (steps[0] as number) / (steps[1] as number);
      if (!Number.isFinite(factor) || factor <= 0) {
        throw new RangeError("steps must define a positive refinement factor");
      }
    } else {
      factor = 2;
    }
  } else {
    factor = assertPositiveFinite(factorValue, "factor");
  }
  return { order, factor, values, steps };
}

/**
 * Triangular Richardson extrapolation table. Row `k` holds estimates at the
 * `k`-th refinement level; column `m` has eliminated `order · m` leading error
 * terms. The final diagonal entry is the extrapolated answer.
 */
export class RichardsonTable {
  private readonly _order: number;
  private readonly _factor: number;
  private readonly _values: number[] = [];
  private readonly _steps: (number | undefined)[] = [];
  private _table: number[][] = [];

  constructor(
    valuesOrOptions?:
      | ArrayLike<number>
      | RichardsonTableOptions
      | number,
    optionsOrOrder?: RichardsonTableOptions | number,
  ) {
    let rawOptions: Record<string, unknown> = {};
    let valuesOverride: Float64Array | null = null;
    if (valuesOrOptions === undefined) {
      rawOptions = {};
    } else if (isArrayLike(valuesOrOptions)) {
      valuesOverride = readFiniteArray(valuesOrOptions, "values");
      if (typeof optionsOrOrder === "number") {
        rawOptions = { order: optionsOrOrder };
      } else if (optionsOrOrder !== undefined) {
        rawOptions = assertOptionsObject(optionsOrOrder);
      }
    } else if (typeof valuesOrOptions === "number") {
      rawOptions = { order: valuesOrOptions };
      if (typeof optionsOrOrder === "number") {
        rawOptions.factor = optionsOrOrder;
      } else if (optionsOrOrder !== undefined) {
        rawOptions = { ...assertOptionsObject(optionsOrOrder), order: valuesOrOptions };
      }
    } else {
      rawOptions = assertOptionsObject(valuesOrOptions);
    }
    const resolved = resolveOptions(rawOptions, valuesOverride);
    this._order = resolved.order;
    this._factor = resolved.factor;
    if (resolved.values !== null) {
      for (let index = 0; index < resolved.values.length; index++) {
        this._values.push(resolved.values[index] as number);
        this._steps.push(
          resolved.steps !== null
            ? (resolved.steps[index] as number)
            : undefined,
        );
      }
      this.rebuild();
    }
  }

  static fromValues(
    values: ArrayLike<number>,
    options?: RichardsonTableOptions | number,
  ): RichardsonTable {
    return new RichardsonTable(values, options);
  }

  static fromEstimates(
    values: ArrayLike<number>,
    options?: RichardsonTableOptions | number,
  ): RichardsonTable {
    return new RichardsonTable(values, options);
  }

  static fromFunction(
    f: (step: number) => number,
    options?: RichardsonTableOptions,
  ): RichardsonTable {
    if (typeof f !== "function") {
      throw new TypeError("f must be a function");
    }
    const raw = assertOptionsObject(options);
    const levels = readOptionalPositiveInteger(
      raw.levels,
      "levels",
      5,
    );
    const factor = assertPositiveFinite(raw.factor ?? raw.ratio ?? 2, "factor");
    const step = assertPositiveFinite(raw.step ?? 1, "step");
    const values = new Float64Array(levels);
    const steps = new Float64Array(levels);
    let currentStep = step;
    for (let level = 0; level < levels; level++) {
      steps[level] = currentStep;
      const estimate = f(currentStep);
      if (typeof estimate !== "number" || !Number.isFinite(estimate)) {
        throw new TypeError(
          `f(${currentStep}) must return a finite number`,
        );
      }
      values[level] = estimate;
      currentStep /= factor;
    }
    return new RichardsonTable(values, {
      ...(options ?? {}),
      steps,
      factor,
    });
  }

  static derivative(
    f: RealFunction,
    x: number,
    options?: RichardsonDerivativeOptions,
  ): RichardsonTable {
    if (typeof f !== "function") {
      throw new TypeError("f must be a function");
    }
    const checkedX = assertFiniteNumber(x, "x");
    const raw = assertOptionsObject(options);
    const levels = readOptionalPositiveInteger(raw.levels, "levels", 5);
    const factor = assertPositiveFinite(raw.factor ?? raw.ratio ?? 2, "factor");
    const derivativeOrder = readOptionalPositiveInteger(
      raw.derivativeOrder,
      "derivativeOrder",
      1,
    );
    const accuracyOrder = readOptionalPositiveInteger(
      raw.accuracyOrder,
      "accuracyOrder",
      2,
    );
    const side = raw.side as FiniteDifferenceSide | undefined;
    const stepOption = raw.step;
    const step =
      stepOption === undefined
        ? 0.1 * Math.max(1, Math.abs(checkedX))
        : assertPositiveFinite(stepOption, "step");
    const stencilOptions: FiniteDifferenceStencilOptions = {
      side: side ?? "central",
    };
    const stencil = FiniteDifferenceStencil.create(
      derivativeOrder,
      accuracyOrder,
      stencilOptions,
    );
    const values = new Float64Array(levels);
    const steps = new Float64Array(levels);
    let currentStep = step;
    for (let level = 0; level < levels; level++) {
      steps[level] = currentStep;
      values[level] = stencil.apply(f, checkedX, currentStep);
      currentStep /= factor;
    }
    return new RichardsonTable(values, {
      order: stencil.accuracyOrder,
      factor,
      steps,
    });
  }

  static fromDerivative(
    f: RealFunction,
    x: number,
    options?: RichardsonDerivativeOptions,
  ): RichardsonTable {
    return RichardsonTable.derivative(f, x, options);
  }

  static deserialize(json: unknown): RichardsonTable {
    const record = parseSerialized(json, "RichardsonTable");
    const order = readNumber(record, "order");
    const factor = readNumber(record, "factor");
    if (!Array.isArray(record.values)) {
      throw new TypeError("values must be an array");
    }
    const values = readFiniteArray(record.values, "values");
    let steps: Float64Array | undefined;
    if (record.steps !== undefined && record.steps !== null) {
      if (!Array.isArray(record.steps)) {
        throw new TypeError("steps must be an array or null");
      }
      steps = readFiniteArray(record.steps, "steps");
    }
    const options: RichardsonTableOptions = { order, factor };
    if (steps !== undefined) {
      options.steps = steps;
    }
    return new RichardsonTable(values, options);
  }

  get order(): number {
    return this._order;
  }

  get errorOrder(): number {
    return this._order;
  }

  get factor(): number {
    return this._factor;
  }

  get ratio(): number {
    return this._factor;
  }

  get rows(): number {
    return this._values.length;
  }

  get levels(): number {
    return this._values.length;
  }

  get size(): number {
    return this._values.length;
  }

  get isEmpty(): boolean {
    return this._values.length === 0;
  }

  get value(): number {
    const count = this._table.length;
    if (count === 0) {
      return Number.NaN;
    }
    const row = this._table[count - 1] as number[];
    return row[row.length - 1] as number;
  }

  get best(): number {
    return this.value;
  }

  get estimate(): number {
    return this.value;
  }

  get answer(): number {
    return this.value;
  }

  /** Final diagonal entry (the extrapolated answer). */
  get diagonal(): number {
    return this.value;
  }

  get diagonalValue(): number {
    return this.value;
  }

  /** All diagonal entries `[T[0][0], T[1][1], ...]`. */
  get diagonals(): Float64Array {
    const result = new Float64Array(this._table.length);
    for (let row = 0; row < this._table.length; row++) {
      const entries = this._table[row] as number[];
      result[row] = entries[entries.length - 1] as number;
    }
    return result;
  }

  get baseValues(): Float64Array {
    return Float64Array.from(this._values);
  }

  get base(): Float64Array {
    return Float64Array.from(this._values);
  }

  clone(): RichardsonTable {
    const options: RichardsonTableOptions = {
      order: this._order,
      factor: this._factor,
    };
    const steps = this.steps;
    if (steps !== null) {
      options.steps = steps;
    }
    return new RichardsonTable(Float64Array.from(this._values), options);
  }

  get steps(): Float64Array | null {
    if (this._steps.length === 0) {
      return null;
    }
    for (const step of this._steps) {
      if (step === undefined) {
        return null;
      }
    }
    return Float64Array.from(this._steps as number[]);
  }

  add(value: number, step?: number): RichardsonTable {
    const checkedValue = assertFiniteNumber(value, "value");
    if (step !== undefined) {
      const checkedStep = assertPositiveFinite(step, "step");
      this._steps.push(checkedStep);
    } else {
      let previousStep: number | undefined;
      for (let index = this._steps.length - 1; index >= 0; index--) {
        if (this._steps[index] !== undefined) {
          previousStep = this._steps[index] as number;
          break;
        }
      }
      this._steps.push(
        previousStep === undefined ? undefined : previousStep / this._factor,
      );
    }
    this._values.push(checkedValue);
    this.rebuild();
    return this;
  }

  push(value: number, step?: number): RichardsonTable {
    return this.add(value, step);
  }

  addEstimate(value: number, step?: number): RichardsonTable {
    return this.add(value, step);
  }

  private rowRatio(index: number): number {
    if (index <= 0) {
      return this._factor;
    }
    const current = this._steps[index];
    const previous = this._steps[index - 1];
    if (current !== undefined && previous !== undefined) {
      const ratio = previous / current;
      if (ratio > 0 && Number.isFinite(ratio)) {
        return ratio;
      }
    }
    return this._factor;
  }

  private rebuild(): void {
    const table: number[][] = [];
    for (let rowIndex = 0; rowIndex < this._values.length; rowIndex++) {
      const row: number[] = [this._values[rowIndex] as number];
      const ratio = this.rowRatio(rowIndex);
      const previousRow =
        rowIndex > 0 ? (table[rowIndex - 1] as number[]) : null;
      for (let column = 1; column <= rowIndex; column++) {
        const exponent = this._order * column;
        const denominator = Math.pow(ratio, exponent) - 1;
        if (Math.abs(denominator) < 1e-15) {
          throw new RangeError(
            "Richardson refinement factor must differ from one",
          );
        }
        const current = row[column - 1] as number;
        const previous = previousRow?.[column - 1] as number;
        row.push(current + (current - previous) / denominator);
      }
      table.push(row);
    }
    this._table = table;
  }

  get(row: number, column: number): number {
    if (typeof row !== "number" || !Number.isInteger(row)) {
      throw new TypeError("row must be an integer");
    }
    if (typeof column !== "number" || !Number.isInteger(column)) {
      throw new TypeError("column must be an integer");
    }
    if (row < 0 || row >= this._table.length || column < 0 || column > row) {
      throw new RangeError("Richardson table index out of range");
    }
    return (this._table[row] as number[])[column] as number;
  }

  at(row: number, column: number): number | undefined {
    if (
      !Number.isInteger(row) ||
      !Number.isInteger(column) ||
      row < 0 ||
      row >= this._table.length ||
      column < 0 ||
      column > row
    ) {
      return undefined;
    }
    return (this._table[row] as number[])[column] as number;
  }

  row(index: number): Float64Array {
    if (!Number.isInteger(index)) {
      throw new TypeError("row index must be an integer");
    }
    if (index < 0 || index >= this._table.length) {
      throw new RangeError("row index out of range");
    }
    return Float64Array.from(this._table[index] as number[]);
  }

  column(index: number): Float64Array {
    if (!Number.isInteger(index)) {
      throw new TypeError("column index must be an integer");
    }
    if (index < 0 || index >= this._table.length) {
      throw new RangeError("column index out of range");
    }
    const result = new Float64Array(this._table.length - index);
    for (let row = index; row < this._table.length; row++) {
      result[row - index] = (
        this._table[row] as number[]
      )[index] as number;
    }
    return result;
  }

  toArray(): number[][] {
    return this._table.map((row) => row.slice());
  }

  get table(): number[][] {
    return this.toArray();
  }

  /** Returns the extrapolated diagonal, optionally appending a base estimate. */
  extrapolate(value?: number, step?: number): number {
    if (value !== undefined) {
      this.add(value, step);
    }
    return this.value;
  }

  validate(): true | string {
    if (!Number.isInteger(this._order) || this._order <= 0) {
      return "order must be a positive integer";
    }
    if (
      typeof this._factor !== "number" ||
      !Number.isFinite(this._factor) ||
      this._factor <= 0 ||
      this._factor === 1
    ) {
      return "factor must be a positive finite number other than one";
    }
    if (this._values.length !== this._steps.length) {
      return "values and steps must have the same length";
    }
    for (let index = 0; index < this._values.length; index++) {
      if (!Number.isFinite(this._values[index])) {
        return `base value ${index} must be finite`;
      }
      const step = this._steps[index];
      if (step !== undefined && (!Number.isFinite(step) || step <= 0)) {
        return `step ${index} must be a positive finite number`;
      }
    }
    if (this._table.length !== this._values.length) {
      return "table row count does not match base values";
    }
    for (let row = 0; row < this._table.length; row++) {
      const entries = this._table[row];
      if (entries.length !== row + 1) {
        return `row ${row} has the wrong length`;
      }
      for (let column = 0; column < entries.length; column++) {
        if (!Number.isFinite(entries[column])) {
          return `entry (${row}, ${column}) must be finite`;
        }
      }
      if (entries[0] !== this._values[row]) {
        return `row ${row} base entry does not match values`;
      }
    }
    return true;
  }

  serialize(): string {
    const steps = this.steps;
    return serializeRecord("RichardsonTable", {
      order: this._order,
      factor: this._factor,
      values: serializeNumbers(this._values),
      steps: steps === null ? null : serializeNumbers(steps),
    });
  }
}

export function richardsonExtrapolate(
  values: ArrayLike<number>,
  options?: RichardsonTableOptions | number,
): number {
  return new RichardsonTable(values, options).value;
}

export function richardson(
  values: ArrayLike<number>,
  options?: RichardsonTableOptions | number,
): number {
  return richardsonExtrapolate(values, options);
}

export function richardsonTable(
  values: ArrayLike<number>,
  options?: RichardsonTableOptions | number,
): RichardsonTable {
  return new RichardsonTable(values, options);
}

export function richardsonDerivative(
  f: RealFunction,
  x: number,
  options?: RichardsonDerivativeOptions,
): DerivativeReport {
  const table = RichardsonTable.derivative(f, x, options);
  const raw = assertOptionsObject(options);
  const levels = readOptionalPositiveInteger(raw.levels, "levels", 5);
  const factor = assertPositiveFinite(raw.factor ?? raw.ratio ?? 2, "factor");
  const step = assertPositiveFinite(
    raw.step ?? 0.1 * Math.max(1, Math.abs(assertFiniteNumber(x, "x"))),
    "step",
  );
  const previous = levels > 1 ? table.get(levels - 2, levels - 2) : table.value;
  const errorEstimate = Math.abs(table.value - previous);
  return {
    value: table.value,
    derivative: table.value,
    step: step / Math.pow(factor, Math.max(0, levels - 1)),
    errorEstimate: assertNonNegativeFinite(errorEstimate, "errorEstimate"),
    evaluations: levels,
    status: "converged",
  };
}
