import {
  parseSerialized,
  readInteger,
  readNumber,
  serializeRecord,
} from "../core/index.ts";
import {
  assertFiniteNumber,
  assertOptionsObject,
  assertPositiveInteger,
  isArrayLike,
  prepareOutput,
  readFiniteArray,
  readSerializedNumbers,
  serializeNumbers,
} from "./support.ts";

/** SciPy/Dormand-Prince quartic dense-output coefficient matrix, 7 stages x 4 powers. */
export const DORMAND_PRINCE_DENSE_P: readonly (readonly number[])[] = [
  [
    1,
    -8048581381 / 2820520608,
    8663915743 / 2820520608,
    -12715105075 / 11282082432,
  ],
  [0, 0, 0, 0],
  [
    0,
    131558114200 / 32700410799,
    -68118460800 / 10900136933,
    87487479700 / 32700410799,
  ],
  [
    0,
    -1754552775 / 470086768,
    14199869525 / 1410260304,
    -10690763975 / 1880347072,
  ],
  [
    0,
    127303824393 / 49829197408,
    -318862633887 / 49829197408,
    701980252875 / 199316789632,
  ],
  [
    0,
    -282668133 / 205662961,
    2019193451 / 616988883,
    -1453857185 / 822651844,
  ],
  [
    0,
    40617522 / 29380423,
    -110615467 / 29380423,
    69997945 / 29380423,
  ],
];

export interface DenseOutputOptions {
  times: ArrayLike<number>;
  /** Node states; required when coefficients/derivatives are not supplied. */
  states?: readonly (ArrayLike<number> | number)[];
  /** Per-segment flattened polynomial coefficients in normalized `s ∈ [0,1]`. */
  coefficients?: readonly (ArrayLike<number> | Float64Array)[];
  /** Node derivatives used to build cubic Hermite segments when coefficients are omitted. */
  derivatives?: readonly (ArrayLike<number> | number)[];
  /** Per-segment polynomial degree; inferred when omitted. */
  degrees?: readonly number[];
  /** Per-segment interpolant kind labels. */
  kinds?: readonly string[];
  /** State dimension; inferred from states/derivatives when omitted. */
  dimension?: number;
  /** Default kind label, e.g. `"hermite"` or `"dormand-prince"`. */
  kind?: string;
  /** Derivative at the single point of a zero-length solution. */
  pointDerivative?: ArrayLike<number> | number;
}

function readVector(value: unknown, dimension: number, name: string): Float64Array {
  if (typeof value === "number") {
    if (dimension !== 1) {
      throw new RangeError(`${name} must have length ${dimension}`);
    }
    return new Float64Array([assertFiniteNumber(value, name)]);
  }
  return readFiniteArray(value, name, dimension);
}

export function hermiteCoefficients(
  y0: ArrayLike<number>,
  y1: ArrayLike<number>,
  f0: ArrayLike<number>,
  f1: ArrayLike<number>,
  dt: number,
): Float64Array {
  const dimension = y0.length;
  const coefficients = new Float64Array(4 * dimension);
  for (let index = 0; index < dimension; index++) {
    const start = y0[index] as number;
    const end = y1[index] as number;
    const slope0 = dt * (f0[index] as number);
    const slope1 = dt * (f1[index] as number);
    coefficients[index] = start;
    coefficients[dimension + index] = slope0;
    coefficients[2 * dimension + index] =
      3 * (end - start) - 2 * slope0 - slope1;
    coefficients[3 * dimension + index] =
      -2 * (end - start) + slope0 + slope1;
  }
  return coefficients;
}

export function dormandPrinceCoefficients(
  y0: ArrayLike<number>,
  stages: readonly ArrayLike<number>[],
  dt: number,
): Float64Array {
  const dimension = y0.length;
  const coefficients = new Float64Array(5 * dimension);
  for (let index = 0; index < dimension; index++) {
    coefficients[index] = y0[index] as number;
  }
  for (let stage = 0; stage < 7; stage++) {
    const row = DORMAND_PRINCE_DENSE_P[stage] as readonly number[];
    const k = stages[stage] as ArrayLike<number>;
    for (let power = 0; power < 4; power++) {
      const scale = dt * (row[power] as number);
      const offset = (power + 1) * dimension;
      for (let index = 0; index < dimension; index++) {
        coefficients[offset + index] =
          (coefficients[offset + index] as number) +
          scale * (k[index] as number);
      }
    }
  }
  return coefficients;
}

/**
 * Restricts a polynomial on `s ∈ [0, sRoot]` to a new normalized coordinate
 * `s' = s / sRoot`, preserving the value and time derivative.
 */
export function truncatePolynomial(
  coefficients: Float64Array,
  degree: number,
  dimension: number,
  sRoot: number,
): Float64Array {
  const result = new Float64Array(coefficients.length);
  for (let power = 0; power <= degree; power++) {
    const scale = Math.pow(sRoot, power);
    const offset = power * dimension;
    for (let index = 0; index < dimension; index++) {
      result[offset + index] =
        (coefficients[offset + index] as number) * scale;
    }
  }
  return result;
}

function evaluatePolynomial(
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

function evaluatePolynomialDerivative(
  coefficients: Float64Array,
  degree: number,
  dimension: number,
  s: number,
  dt: number,
  out: Float64Array,
): void {
  if (degree === 0 || dt === 0) {
    out.fill(0);
    return;
  }
  for (let index = 0; index < dimension; index++) {
    let value =
      degree * (coefficients[degree * dimension + index] as number);
    for (let power = degree - 1; power >= 1; power--) {
      value =
        value * s +
        power * (coefficients[power * dimension + index] as number);
    }
    out[index] = value / dt;
  }
}

function inferDimension(options: DenseOutputOptions): number {
  if (options.dimension !== undefined) {
    if (typeof options.dimension !== "number" || !Number.isInteger(options.dimension) || options.dimension < 0) {
      throw new RangeError("dimension must be a non-negative integer");
    }
    return options.dimension;
  }
  if (options.states !== undefined && options.states.length > 0) {
    const first = options.states[0];
    return typeof first === "number" ? 1 : (first as ArrayLike<number>).length;
  }
  if (options.derivatives !== undefined && options.derivatives.length > 0) {
    const first = options.derivatives[0];
    return typeof first === "number" ? 1 : (first as ArrayLike<number>).length;
  }
  if (options.coefficients !== undefined && options.coefficients.length > 0) {
    const coefficients = options.coefficients[0] as ArrayLike<number>;
    const degree = options.degrees?.[0] ?? 3;
    return coefficients.length / (degree + 1);
  }
  throw new TypeError("DenseOutput requires a state dimension");
}

/**
 * Per-step dense output for an ODE trajectory. Each step stores a polynomial
 * in the normalized step coordinate `s = (t - t_i) / (t_{i+1} - t_i)`, so
 * evaluation is O(log steps + degree) and works for backward trajectories.
 */
export class DenseOutput {
  private readonly _times: Float64Array;
  private readonly _dimension: number;
  private readonly _states: Float64Array[];
  private readonly _coefficients: Float64Array[];
  private readonly _degrees: number[];
  private readonly _kinds: string[];
  private readonly _pointDerivative: Float64Array | undefined;
  private readonly _direction: 1 | -1;

  constructor(options: DenseOutputOptions);
  constructor(
    times: ArrayLike<number>,
    states: readonly (ArrayLike<number> | number)[],
    derivativesOrOptions?:
      | readonly (ArrayLike<number> | number)[]
      | DenseOutputOptions,
    options?: Partial<DenseOutputOptions>,
  );
  constructor(
    first: DenseOutputOptions | ArrayLike<number>,
    second?: readonly (ArrayLike<number> | number)[],
    third?: readonly (ArrayLike<number> | number)[] | DenseOutputOptions,
    fourth?: Partial<DenseOutputOptions>,
  ) {
    let options: DenseOutputOptions;
    if (isArrayLike(first)) {
      if (third !== undefined && !isArrayLike(third)) {
        options = {
          ...(third as DenseOutputOptions),
          times: first,
          states: second,
        };
      } else {
        options = {
          ...(fourth ?? {}),
          times: first,
          states: second,
          derivatives: third as readonly (ArrayLike<number> | number)[] | undefined,
        };
      }
    } else {
      options = first as DenseOutputOptions;
    }
    const times = readFiniteArray(options.times, "times");
    if (times.length === 0) {
      throw new RangeError("times must contain at least one entry");
    }
    const dimension = inferDimension(options);
    const steps = times.length - 1;
    const coefficientInput = options.coefficients;
    const derivativeInput = options.derivatives;
    let states: Float64Array[];
    if (options.states !== undefined) {
      if (options.states.length !== times.length) {
        throw new RangeError("states must have the same length as times");
      }
      states = options.states.map((state, index) =>
        readVector(state, dimension, `states[${index}]`),
      );
    } else {
      states = [];
    }
    const coefficients: Float64Array[] = [];
    const degrees: number[] = [];
    const kinds: string[] = [];
    const defaultKind = options.kind ?? "hermite";
    if (coefficientInput !== undefined) {
      if (coefficientInput.length !== steps) {
        throw new RangeError("coefficients must contain one polynomial per step");
      }
      for (let step = 0; step < steps; step++) {
        const raw = coefficientInput[step] as ArrayLike<number>;
        const degree = options.degrees?.[step] ?? 3;
        if (!Number.isInteger(degree) || degree < 0) {
          throw new RangeError(`degrees[${step}] must be a non-negative integer`);
        }
        const expected = (degree + 1) * dimension;
        const parsed = readFiniteArray(raw, `coefficients[${step}]`, expected);
        coefficients.push(parsed);
        degrees.push(degree);
        kinds.push(options.kinds?.[step] ?? defaultKind);
      }
    } else if (steps > 0) {
      if (options.states === undefined) {
        throw new TypeError(
          "DenseOutput requires states together with derivatives or coefficients",
        );
      }
      if (derivativeInput === undefined || derivativeInput.length !== times.length) {
        throw new TypeError(
          "DenseOutput requires one derivative per node to build Hermite output",
        );
      }
      const derivatives = derivativeInput.map((derivative, index) =>
        readVector(derivative, dimension, `derivatives[${index}]`),
      );
      for (let step = 0; step < steps; step++) {
        const dt = (times[step + 1] as number) - (times[step] as number);
        coefficients.push(
          hermiteCoefficients(
            states[step] as Float64Array,
            states[step + 1] as Float64Array,
            derivatives[step] as Float64Array,
            derivatives[step + 1] as Float64Array,
            dt,
          ),
        );
        degrees.push(3);
        kinds.push(options.kinds?.[step] ?? "hermite");
      }
    }
    if (states.length === 0) {
      if (steps === 0) {
        throw new TypeError("DenseOutput requires a state at the single time");
      }
      // Reconstruct node states from segment polynomials.
      const start = new Float64Array(dimension);
      const end = new Float64Array(dimension);
      for (let step = 0; step <= steps; step++) {
        if (step < steps) {
          const coefficientsForStep = coefficients[step] as Float64Array;
          const degree = degrees[step] as number;
          evaluatePolynomial(coefficientsForStep, degree, dimension, 0, start);
          states.push(start.slice());
        } else {
          const coefficientsForStep = coefficients[steps - 1] as Float64Array;
          const degree = degrees[steps - 1] as number;
          evaluatePolynomial(coefficientsForStep, degree, dimension, 1, end);
          states.push(end.slice());
        }
      }
    }
    for (let index = 0; index < times.length; index++) {
      if (!Number.isFinite(times[index])) {
        throw new TypeError(`times[${index}] must be finite`);
      }
      if (
        index > 0 &&
        Math.sign((times[index] as number) - (times[index - 1] as number)) !==
          Math.sign((times[1] as number) - (times[0] as number))
      ) {
        throw new RangeError("times must be monotone");
      }
    }
    let pointDerivative: Float64Array | undefined;
    if (options.pointDerivative !== undefined) {
      pointDerivative = readVector(
        options.pointDerivative,
        dimension,
        "pointDerivative",
      );
    } else if (steps === 0 && derivativeInput !== undefined && derivativeInput.length === 1) {
      pointDerivative = readVector(
        derivativeInput[0],
        dimension,
        "derivatives[0]",
      );
    }
    this._times = times;
    this._dimension = dimension;
    this._states = states;
    this._coefficients = coefficients;
    this._degrees = degrees;
    this._kinds = kinds;
    this._pointDerivative = pointDerivative;
    this._direction =
      times.length > 1 && (times[times.length - 1] as number) < (times[0] as number)
        ? -1
        : 1;
  }

  static fromHermite(
    times: ArrayLike<number>,
    states: readonly (ArrayLike<number> | number)[],
    derivatives: readonly (ArrayLike<number> | number)[],
    options: Partial<DenseOutputOptions> = {},
  ): DenseOutput {
    return new DenseOutput({
      ...options,
      times,
      states,
      derivatives,
    });
  }

  get times(): Float64Array {
    return this._times.slice();
  }

  get states(): Float64Array[] {
    return this._states.map((state) => state.slice());
  }

  get dimension(): number {
    return this._dimension;
  }

  get stepCount(): number {
    return Math.max(0, this._times.length - 1);
  }

  get steps(): number {
    return this.stepCount;
  }

  get segments(): number {
    return this.stepCount;
  }

  get degree(): number {
    if (this._degrees.length === 0) {
      return 0;
    }
    return Math.max(...this._degrees);
  }

  get order(): number {
    return this.degree;
  }

  get kind(): string {
    if (this._kinds.length === 0) {
      return "constant";
    }
    const first = this._kinds[0] as string;
    return this._kinds.every((kind) => kind === first) ? first : "mixed";
  }

  get direction(): 1 | -1 {
    return this._direction;
  }

  get pointDerivative(): Float64Array | undefined {
    return this._pointDerivative === undefined
      ? undefined
      : this._pointDerivative.slice();
  }

  get startTime(): number {
    return this._times[0] as number;
  }

  get endTime(): number {
    return this._times[this._times.length - 1] as number;
  }

  coefficientsAt(step: number): Float64Array {
    if (!Number.isInteger(step) || step < 0 || step >= this.stepCount) {
      throw new RangeError("step index out of range");
    }
    return (this._coefficients[step] as Float64Array).slice();
  }

  degreeAt(step: number): number {
    if (!Number.isInteger(step) || step < 0 || step >= this.stepCount) {
      throw new RangeError("step index out of range");
    }
    return this._degrees[step] as number;
  }

  kindAt(step: number): string {
    if (!Number.isInteger(step) || step < 0 || step >= this.stepCount) {
      throw new RangeError("step index out of range");
    }
    return this._kinds[step] as string;
  }

  private locate(t: number): number {
    const checked = assertFiniteNumber(t, "t");
    const times = this._times;
    if (times.length === 1) {
      const tolerance =
        1e-12 * Math.max(1, Math.abs(times[0] as number));
      if (Math.abs(checked - (times[0] as number)) > tolerance) {
        throw new RangeError("t is outside the dense-output interval");
      }
      return -1;
    }
    const start = times[0] as number;
    const end = times[times.length - 1] as number;
    const tolerance = 1e-12 * Math.max(1, Math.abs(start), Math.abs(end));
    if (this._direction > 0) {
      if (checked < start - tolerance || checked > end + tolerance) {
        throw new RangeError("t is outside the dense-output interval");
      }
    } else if (checked > start + tolerance || checked < end - tolerance) {
      throw new RangeError("t is outside the dense-output interval");
    }
    const clamped =
      this._direction > 0
        ? Math.min(end, Math.max(start, checked))
        : Math.max(end, Math.min(start, checked));
    let low = 0;
    let high = times.length - 1;
    while (high - low > 1) {
      const middle = (low + high) >> 1;
      const value = times[middle] as number;
      if (this._direction > 0 ? value <= clamped : value >= clamped) {
        low = middle;
      } else {
        high = middle;
      }
    }
    if (low >= times.length - 1) {
      low = times.length - 2;
    }
    return low;
  }

  segmentAt(t: number): number {
    return this.locate(t);
  }

  at(t: number, out?: Float64Array): Float64Array {
    const result = prepareOutput(out, this._dimension);
    const step = this.locate(t);
    if (step < 0) {
      result.set(this._states[0] as Float64Array);
      return result;
    }
    const t0 = this._times[step] as number;
    const t1 = this._times[step + 1] as number;
    const dt = t1 - t0;
    const s = dt === 0 ? 0 : (t - t0) / dt;
    evaluatePolynomial(
      this._coefficients[step] as Float64Array,
      this._degrees[step] as number,
      this._dimension,
      s,
      result,
    );
    return result;
  }

  interpolate(t: number, out?: Float64Array): Float64Array {
    return this.at(t, out);
  }

  derivativeAt(t: number, out?: Float64Array): Float64Array {
    const result = prepareOutput(out, this._dimension);
    const step = this.locate(t);
    if (step < 0) {
      if (this._pointDerivative === undefined) {
        throw new RangeError("derivativeAt requires a stored point derivative");
      }
      result.set(this._pointDerivative);
      return result;
    }
    const t0 = this._times[step] as number;
    const t1 = this._times[step + 1] as number;
    const dt = t1 - t0;
    const s = dt === 0 ? 0 : (t - t0) / dt;
    evaluatePolynomialDerivative(
      this._coefficients[step] as Float64Array,
      this._degrees[step] as number,
      this._dimension,
      s,
      dt,
      result,
    );
    return result;
  }

  validate(): true | string {
    if (this._times.length === 0) {
      return "times must not be empty";
    }
    for (let index = 0; index < this._times.length; index++) {
      if (!Number.isFinite(this._times[index])) {
        return `times[${index}] must be finite`;
      }
      if (index > 0) {
        const delta =
          (this._times[index] as number) - (this._times[index - 1] as number);
        if (this._direction > 0 && delta <= 0) {
          return "times must be strictly ascending for forward output";
        }
        if (this._direction < 0 && delta >= 0) {
          return "times must be strictly descending for backward output";
        }
      }
    }
    if (this._states.length !== this._times.length) {
      return "states count must match times count";
    }
    for (let index = 0; index < this._states.length; index++) {
      const state = this._states[index] as Float64Array;
      if (state.length !== this._dimension) {
        return `states[${index}] must have dimension ${this._dimension}`;
      }
    }
    if (this._coefficients.length !== this.stepCount) {
      return "coefficient count must match the number of steps";
    }
    const start = new Float64Array(this._dimension);
    const end = new Float64Array(this._dimension);
    for (let step = 0; step < this.stepCount; step++) {
      const coefficients = this._coefficients[step] as Float64Array;
      const degree = this._degrees[step] as number;
      if (!Number.isInteger(degree) || degree < 0) {
        return `step ${step} degree must be a non-negative integer`;
      }
      if (coefficients.length !== (degree + 1) * this._dimension) {
        return `step ${step} coefficients have the wrong length`;
      }
      for (let index = 0; index < coefficients.length; index++) {
        if (!Number.isFinite(coefficients[index])) {
          return `step ${step} coefficient ${index} must be finite`;
        }
      }
      evaluatePolynomial(coefficients, degree, this._dimension, 0, start);
      evaluatePolynomial(coefficients, degree, this._dimension, 1, end);
      const left = this._states[step] as Float64Array;
      const right = this._states[step + 1] as Float64Array;
      for (let index = 0; index < this._dimension; index++) {
        const leftTolerance =
          1e-7 * Math.max(1, Math.abs(left[index] as number));
        if (Math.abs((start[index] as number) - (left[index] as number)) > leftTolerance) {
          return `step ${step} polynomial is discontinuous at its start`;
        }
        const rightTolerance =
          1e-7 * Math.max(1, Math.abs(right[index] as number));
        if (Math.abs((end[index] as number) - (right[index] as number)) > rightTolerance) {
          return `step ${step} polynomial is discontinuous at its end`;
        }
      }
    }
    return true;
  }

  serialize(): string {
    const payload: Record<string, unknown> = {
      times: serializeNumbers(this._times),
      dimension: this._dimension,
      states: this._states.map((state) => serializeNumbers(state)),
      coefficients: this._coefficients.map((coefficients) =>
        serializeNumbers(coefficients),
      ),
      degrees: [...this._degrees],
      kinds: [...this._kinds],
    };
    if (this._pointDerivative !== undefined) {
      payload.pointDerivative = serializeNumbers(this._pointDerivative);
    }
    return serializeRecord("DenseOutput", payload);
  }

  static deserialize(json: unknown): DenseOutput {
    const record = parseSerialized(json, "DenseOutput");
    const times = readSerializedNumbers(record.times, "times");
    const dimension = readInteger(record, "dimension");
    const rawStates = record.states;
    const rawCoefficients = record.coefficients;
    const rawDegrees = record.degrees;
    const rawKinds = record.kinds;
    if (!Array.isArray(rawStates)) {
      throw new TypeError("states must be an array");
    }
    if (!Array.isArray(rawCoefficients)) {
      throw new TypeError("coefficients must be an array");
    }
    if (!Array.isArray(rawDegrees)) {
      throw new TypeError("degrees must be an array");
    }
    if (!Array.isArray(rawKinds)) {
      throw new TypeError("kinds must be an array");
    }
    const options: DenseOutputOptions = {
      times,
      dimension,
      states: rawStates.map((state, index) =>
        readSerializedNumbers(state, `states[${index}]`, dimension),
      ),
      coefficients: rawCoefficients.map((coefficients, index) =>
        readSerializedNumbers(coefficients, `coefficients[${index}]`),
      ),
      degrees: rawDegrees.map((degree, index) => {
        if (typeof degree !== "number" || !Number.isInteger(degree) || degree < 0) {
          throw new TypeError(`degrees[${index}] must be a non-negative integer`);
        }
        return degree;
      }),
      kinds: rawKinds.map((kind, index) => {
        if (typeof kind !== "string") {
          throw new TypeError(`kinds[${index}] must be a string`);
        }
        return kind;
      }),
    };
    if (record.pointDerivative !== undefined) {
      options.pointDerivative = readSerializedNumbers(
        record.pointDerivative,
        "pointDerivative",
        dimension,
      );
    }
    const output = new DenseOutput(options);
    const validation = output.validate();
    if (validation !== true) {
      throw new TypeError(`invalid serialized DenseOutput: ${validation}`);
    }
    return output;
  }
}
