import {
  parseSerialized,
  readNumber,
  readOptionalInteger,
  readString,
  serializeRecord,
} from "../core/index.ts";
import {
  assertNonNegativeFinite,
  assertOptionsObject,
  assertPositiveFinite,
  assertPositiveInteger,
  readOptionalPositive,
} from "./support.ts";

export type StepSizeControllerMode = "elementary" | "pi" | "pid";
export type StepSizeControllerModeInput =
  | StepSizeControllerMode
  | "basic"
  | "standard"
  | "proportional"
  | "p"
  | "i"
  | "proportional-integral";

export interface StepSizeControllerOptions {
  /** Step-size safety factor in `(0, 1]`; default `0.9`. */
  safety?: number;
  /** Smallest multiplicative step change; default `0.2`. */
  minScale?: number;
  /** Alias for `minScale`. */
  minShrink?: number;
  /** Alias for `minScale`. */
  minFactor?: number;
  /** Largest multiplicative step growth; default `5`. */
  maxScale?: number;
  /** Alias for `maxScale`. */
  maxGrowth?: number;
  /** Alias for `maxScale`. */
  maxFactor?: number;
  /** Minimum allowed step magnitude. */
  minStep?: number;
  /** Maximum allowed step magnitude. */
  maxStep?: number;
  /** Controller law; default `"elementary"`. */
  mode?: StepSizeControllerModeInput;
  /** Alias for `mode`. */
  kind?: StepSizeControllerModeInput;
  /** Error exponent numerator for PI/PID controllers. */
  alpha?: number;
  /** Previous-error exponent for PI/PID controllers. */
  beta?: number;
  /** Previous-step exponent for PID controllers. */
  gamma?: number;
  /** Default order used when a caller does not pass one; default `5`. */
  order?: number;
  /** Alias for `order`. */
  exponentDenominator?: number;
}

export interface StepSizeControllerUpdate {
  readonly errorNorm: number;
  readonly accepted: boolean;
  readonly factor: number;
  readonly step: number | undefined;
}

function normalizeMode(
  value: unknown,
  fallback: StepSizeControllerMode = "elementary",
): StepSizeControllerMode {
  if (value === undefined) {
    return fallback;
  }
  if (typeof value !== "string") {
    throw new TypeError("mode must be a string");
  }
  const key = value.toLowerCase().replace(/[^a-z]+/g, "");
  if (key === "elementary" || key === "basic" || key === "standard" || key === "proportional" || key === "p") {
    return "elementary";
  }
  if (key === "pi" || key === "proportionalintegral") {
    return "pi";
  }
  if (key === "pid" || key === "proportionalintegralderivative") {
    return "pid";
  }
  throw new TypeError(`unknown step-size controller mode: ${value}`);
}

/**
 * Stateless policy configuration plus per-solve adaptivity state (previous
 * error ratio and accepted/rejected history). The solver calls `reset()` at
 * the start of every solve so reuse is deterministic.
 */
export class StepSizeController {
  readonly safety: number;
  readonly minScale: number;
  readonly maxScale: number;
  readonly minStep: number | undefined;
  readonly maxStep: number | undefined;
  readonly mode: StepSizeControllerMode;
  readonly alpha: number;
  readonly beta: number;
  readonly gamma: number;
  readonly order: number;

  private _previousError: number | undefined;
  private _previousPreviousError: number | undefined;
  private _acceptedSteps = 0;
  private _rejectedSteps = 0;
  private _history: StepSizeControllerUpdate[] = [];

  constructor(options: StepSizeControllerOptions | number = {}) {
    const raw =
      typeof options === "number"
        ? { safety: options }
        : assertOptionsObject(options);
    this.safety = readOptionalPositive(raw.safety, "safety", 0.9);
    if (this.safety > 1) {
      throw new RangeError("safety must not exceed 1");
    }
    this.minScale = readOptionalPositive(
      raw.minScale ?? raw.minShrink ?? raw.minFactor,
      "minScale",
      0.2,
    );
    this.maxScale = readOptionalPositive(
      raw.maxScale ?? raw.maxGrowth ?? raw.maxFactor,
      "maxScale",
      5,
    );
    if (this.minScale > this.maxScale) {
      throw new RangeError("minScale must not exceed maxScale");
    }
    this.minStep = raw.minStep === undefined
      ? undefined
      : assertPositiveFinite(raw.minStep, "minStep");
    this.maxStep = raw.maxStep === undefined
      ? undefined
      : assertPositiveFinite(raw.maxStep, "maxStep");
    if (
      this.minStep !== undefined &&
      this.maxStep !== undefined &&
      this.minStep > this.maxStep
    ) {
      throw new RangeError("minStep must not exceed maxStep");
    }
    this.mode = normalizeMode(raw.mode ?? raw.kind);
    this.order = readOptionalPositive(
      raw.order ?? raw.exponentDenominator,
      "order",
      5,
    );
    this.alpha = readOptionalPositive(
      raw.alpha,
      "alpha",
      this.mode === "elementary" ? 1 : 0.7,
    );
    this.beta = raw.beta === undefined
      ? (this.mode === "elementary" ? 0 : 0.4)
      : assertNonNegativeFinite(raw.beta, "beta");
    this.gamma = raw.gamma === undefined
      ? 0
      : assertNonNegativeFinite(raw.gamma, "gamma");
  }

  get safetyFactor(): number {
    return this.safety;
  }

  get minShrink(): number {
    return this.minScale;
  }

  get maxGrowth(): number {
    return this.maxScale;
  }

  get minFactor(): number {
    return this.minScale;
  }

  get maxFactor(): number {
    return this.maxScale;
  }

  get previousError(): number | undefined {
    return this._previousError;
  }

  get previousPreviousError(): number | undefined {
    return this._previousPreviousError;
  }

  get lastError(): number | undefined {
    return this._previousError;
  }

  get acceptedSteps(): number {
    return this._acceptedSteps;
  }

  get rejectedSteps(): number {
    return this._rejectedSteps;
  }

  get history(): readonly StepSizeControllerUpdate[] {
    return this._history.map((entry) => ({ ...entry }));
  }

  reset(): void {
    this._previousError = undefined;
    this._previousPreviousError = undefined;
    this._acceptedSteps = 0;
    this._rejectedSteps = 0;
    this._history = [];
  }

  /**
   * Pure multiplicative factor for an error norm. No state is changed.
   */
  factor(errorNorm: number, order = this.order, accepted = errorNorm <= 1): number {
    if (typeof errorNorm !== "number" || Number.isNaN(errorNorm)) {
      return accepted ? this.maxScale : this.minScale;
    }
    const exponentOrder = order > 0 ? order : this.order;
    let factor: number;
    if (errorNorm <= 0) {
      factor = this.maxScale;
    } else if (!Number.isFinite(errorNorm)) {
      factor = this.minScale;
    } else if (this.mode === "elementary") {
      factor = this.safety * Math.pow(errorNorm, -1 / exponentOrder);
    } else {
      const previous = this._previousError;
      const safePrevious =
        previous !== undefined && previous > 0 && Number.isFinite(previous)
          ? previous
          : errorNorm;
      factor =
        this.safety *
        Math.pow(errorNorm, -this.alpha / exponentOrder) *
        Math.pow(safePrevious, this.beta / exponentOrder);
      if (this.mode === "pid" && this.gamma > 0) {
        const before = this._previousPreviousError;
        if (before !== undefined && before > 0 && Number.isFinite(before)) {
          factor *= Math.pow(safePrevious / before, this.gamma / exponentOrder);
        }
      }
      if (!Number.isFinite(factor) || factor <= 0) {
        factor = this.minScale;
      }
    }
    const upper = accepted ? this.maxScale : Math.min(1, this.maxScale);
    if (factor < this.minScale) {
      factor = this.minScale;
    }
    if (factor > upper) {
      factor = upper;
    }
    return factor;
  }

  scale(errorNorm: number, order = this.order, accepted = errorNorm <= 1): number {
    return this.factor(errorNorm, order, accepted);
  }

  computeFactor(errorNorm: number, order = this.order, accepted = errorNorm <= 1): number {
    return this.factor(errorNorm, order, accepted);
  }

  computeScale(errorNorm: number, order = this.order, accepted = errorNorm <= 1): number {
    return this.factor(errorNorm, order, accepted);
  }

  stepFactor(errorNorm: number, order = this.order, accepted = errorNorm <= 1): number {
    return this.factor(errorNorm, order, accepted);
  }

  propose(errorNorm: number, order = this.order, accepted = errorNorm <= 1): number {
    return this.factor(errorNorm, order, accepted);
  }

  record(errorNorm: number, accepted: boolean, step?: number): StepSizeControllerUpdate {
    const factor = this.factor(errorNorm, this.order, accepted);
    if (accepted) {
      this._acceptedSteps++;
    } else {
      this._rejectedSteps++;
    }
    const entry: StepSizeControllerUpdate = {
      errorNorm,
      accepted,
      factor,
      step,
    };
    this._history.push(entry);
    if (this._history.length > 1024) {
      this._history.splice(0, this._history.length - 1024);
    }
    if (Number.isFinite(errorNorm) && errorNorm > 0) {
      this._previousPreviousError = this._previousError;
      this._previousError = errorNorm;
    } else {
      this._previousPreviousError = this._previousError;
      this._previousError = errorNorm;
    }
    return entry;
  }

  /**
   * Computes and records the next step magnitude. When `step` is supplied the
   * result is `step * factor`, clamped to configured min/max step bounds.
   */
  nextStep(
    step: number,
    errorNorm: number,
    order = this.order,
    accepted = errorNorm <= 1,
  ): number {
    const factor = this.factor(errorNorm, order, accepted);
    if (accepted) {
      this._acceptedSteps++;
    } else {
      this._rejectedSteps++;
    }
    this._history.push({ errorNorm, accepted, factor, step });
    if (this._history.length > 1024) {
      this._history.splice(0, this._history.length - 1024);
    }
    this._previousPreviousError = this._previousError;
    this._previousError = errorNorm;
    let next = step * factor;
    if (this.minStep !== undefined && next < this.minStep) {
      next = this.minStep;
    }
    if (this.maxStep !== undefined && next > this.maxStep) {
      next = this.maxStep;
    }
    return next;
  }

  suggestStep(
    step: number,
    errorNorm: number,
    order = this.order,
    accepted = errorNorm <= 1,
  ): number {
    return this.nextStep(step, errorNorm, order, accepted);
  }

  update(
    errorNorm: number,
    accepted: boolean,
    order = this.order,
    step?: number,
  ): { factor: number; step: number | undefined; accepted: boolean } {
    const factor = this.factor(errorNorm, order, accepted);
    if (accepted) {
      this._acceptedSteps++;
    } else {
      this._rejectedSteps++;
    }
    this._history.push({ errorNorm, accepted, factor, step });
    if (this._history.length > 1024) {
      this._history.splice(0, this._history.length - 1024);
    }
    this._previousPreviousError = this._previousError;
    this._previousError = errorNorm;
    let next = step === undefined ? undefined : step * factor;
    if (next !== undefined) {
      if (this.minStep !== undefined && next < this.minStep) {
        next = this.minStep;
      }
      if (this.maxStep !== undefined && next > this.maxStep) {
        next = this.maxStep;
      }
    }
    return { factor, step: next, accepted };
  }

  accept(errorNorm: number, order = this.order, step?: number): number | undefined {
    const result = this.update(errorNorm, true, order, step);
    return result.step;
  }

  reject(errorNorm: number, order = this.order, step?: number): number | undefined {
    const result = this.update(errorNorm, false, order, step);
    return result.step;
  }

  clone(): StepSizeController {
    const options: StepSizeControllerOptions = {
      safety: this.safety,
      minScale: this.minScale,
      maxScale: this.maxScale,
      mode: this.mode,
      alpha: this.alpha,
      beta: this.beta,
      gamma: this.gamma,
      order: this.order,
    };
    if (this.minStep !== undefined) options.minStep = this.minStep;
    if (this.maxStep !== undefined) options.maxStep = this.maxStep;
    return new StepSizeController(options);
  }

  validate(): true | string {
    if (!Number.isFinite(this.safety) || this.safety <= 0 || this.safety > 1) {
      return "safety must be in (0, 1]";
    }
    if (!Number.isFinite(this.minScale) || this.minScale <= 0) {
      return "minScale must be a positive finite number";
    }
    if (!Number.isFinite(this.maxScale) || this.maxScale <= 0) {
      return "maxScale must be a positive finite number";
    }
    if (this.minScale > this.maxScale) {
      return "minScale must not exceed maxScale";
    }
    if (this.minStep !== undefined && (!Number.isFinite(this.minStep) || this.minStep <= 0)) {
      return "minStep must be a positive finite number";
    }
    if (this.maxStep !== undefined && (!Number.isFinite(this.maxStep) || this.maxStep <= 0)) {
      return "maxStep must be a positive finite number";
    }
    if (
      this.minStep !== undefined &&
      this.maxStep !== undefined &&
      this.minStep > this.maxStep
    ) {
      return "minStep must not exceed maxStep";
    }
    if (!Number.isFinite(this.alpha) || this.alpha <= 0) {
      return "alpha must be a positive finite number";
    }
    if (!Number.isFinite(this.beta) || this.beta < 0) {
      return "beta must be a non-negative finite number";
    }
    if (!Number.isFinite(this.gamma) || this.gamma < 0) {
      return "gamma must be a non-negative finite number";
    }
    if (!Number.isFinite(this.order) || this.order <= 0) {
      return "order must be a positive finite number";
    }
    return true;
  }

  serialize(): string {
    const payload: Record<string, unknown> = {
      safety: this.safety,
      minScale: this.minScale,
      maxScale: this.maxScale,
      mode: this.mode,
      alpha: this.alpha,
      beta: this.beta,
      gamma: this.gamma,
      order: this.order,
    };
    if (this.minStep !== undefined) payload.minStep = this.minStep;
    if (this.maxStep !== undefined) payload.maxStep = this.maxStep;
    return serializeRecord("StepSizeController", payload);
  }

  static deserialize(json: unknown): StepSizeController {
    const record = parseSerialized(json, "StepSizeController");
    const options: StepSizeControllerOptions = {
      safety: readNumber(record, "safety"),
      minScale: readNumber(record, "minScale"),
      maxScale: readNumber(record, "maxScale"),
      mode: readString(record, "mode") as StepSizeControllerModeInput,
      alpha: readNumber(record, "alpha"),
      beta: readNumber(record, "beta"),
      gamma: readNumber(record, "gamma"),
      order: readNumber(record, "order"),
    };
    if (record.minStep !== undefined) {
      options.minStep = readNumber(record, "minStep");
    }
    if (record.maxStep !== undefined) {
      options.maxStep = readNumber(record, "maxStep");
    }
    const controller = new StepSizeController(options);
    const validation = controller.validate();
    if (validation !== true) {
      throw new TypeError(`invalid serialized StepSizeController: ${validation}`);
    }
    return controller;
  }
}

export function stepSizeController(
  options?: StepSizeControllerOptions | number,
): StepSizeController {
  return new StepSizeController(options);
}
