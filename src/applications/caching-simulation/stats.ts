import type {
  SampleStatSnapshot,
  TimeWeightedStatOptions,
  TimeWeightedStatSnapshot,
} from "./types.ts";

function requireFinite(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return value;
}

/**
 * Time-weighted accumulator for quantities such as queue length and busy-server count. Between
 * observations the current value contributes to the integral; `mean` divides that integral by the
 * elapsed simulation time. Without a bound clock, pass an explicit time to every mutating call and
 * to `snapshot`.
 */
export class TimeWeightedStat {
  readonly name: string;
  private readonly _clock?: () => number;
  private _startTime: number;
  private _value: number;
  private _lastTime: number;
  private _integral = 0;
  private _min: number;
  private _max: number;
  private _samples = 0;

  constructor(options: TimeWeightedStatOptions | string = {}) {
    const resolved = typeof options === "string"
      ? { name: options }
      : options;
    if (
      resolved === null ||
      typeof resolved !== "object" ||
      Array.isArray(resolved)
    ) {
      throw new TypeError("TimeWeightedStat options must be an object or name");
    }
    this.name = resolved.name ?? "stat";
    if (typeof this.name !== "string" || this.name.length === 0) {
      throw new TypeError("stat name must be a non-empty string");
    }
    if (resolved.clock !== undefined && typeof resolved.clock !== "function") {
      throw new TypeError("clock must be a function");
    }
    this._clock = resolved.clock;
    const initial = requireFinite(resolved.initial ?? 0, "initial");
    const startTime = requireFinite(resolved.startTime ?? 0, "startTime");
    if (startTime < 0) {
      throw new RangeError("startTime must be non-negative");
    }
    this._value = initial;
    this._min = initial;
    this._max = initial;
    this._startTime = startTime;
    this._lastTime = startTime;
  }

  /** O(1): current value before integrating to the clock. */
  get value(): number {
    return this._value;
  }

  /** O(1): smallest observed value (including the initial value). */
  get min(): number {
    return this._min;
  }

  /** O(1): largest observed value (including the initial value). */
  get max(): number {
    return this._max;
  }

  /** O(1): number of observations (initial value is not counted). */
  get samples(): number {
    return this._samples;
  }

  private resolveTime(time?: number): number {
    if (time !== undefined) {
      return requireFinite(time, "time");
    }
    if (this._clock !== undefined) {
      return requireFinite(this._clock(), "clock time");
    }
    return this._lastTime;
  }

  private integrate(time: number): void {
    if (time < this._lastTime) {
      throw new RangeError("time cannot move backwards");
    }
    if (time > this._lastTime) {
      this._integral += this._value * (time - this._lastTime);
      this._lastTime = time;
    }
  }

  /** O(1): integrates up to `time` and sets the current value. */
  set(value: number, time?: number): this {
    const next = requireFinite(value, "value");
    const at = this.resolveTime(time);
    this.integrate(at);
    this._value = next;
    if (next < this._min) {
      this._min = next;
    }
    if (next > this._max) {
      this._max = next;
    }
    this._samples++;
    return this;
  }

  /** Alias for {@link set}. */
  observe(value: number, time?: number): this {
    return this.set(value, time);
  }

  /** O(1): adds `delta` to the current value. */
  add(delta: number, time?: number): this {
    const step = requireFinite(delta, "delta");
    const at = this.resolveTime(time);
    return this.set(this._value + step, at);
  }

  /** O(1): integrates up to `time` without changing the value. */
  advance(time?: number): this {
    const at = this.resolveTime(time);
    this.integrate(at);
    return this;
  }

  /** O(1): resets counters, integral, and observations to `initial` at `startTime`. */
  reset(initial = 0, startTime = this._startTime): this {
    const next = requireFinite(initial, "initial");
    const at = requireFinite(startTime, "startTime");
    this._value = next;
    this._min = next;
    this._max = next;
    this._startTime = at;
    this._lastTime = at;
    this._integral = 0;
    this._samples = 0;
    return this;
  }

  /** O(1): snapshot at `time` (or the bound clock); includes the pending tail integral. */
  snapshot(time?: number): TimeWeightedStatSnapshot {
    const at = this.resolveTime(time);
    if (at < this._lastTime) {
      throw new RangeError("time cannot move backwards");
    }
    const elapsed = at - this._startTime;
    if (elapsed < 0) {
      throw new RangeError("time cannot be before the stat start time");
    }
    const integral = this._integral +
      (at > this._lastTime ? this._value * (at - this._lastTime) : 0);
    return {
      kind: "time-weighted",
      name: this.name,
      value: this._value,
      mean: elapsed > 0 ? integral / elapsed : this._value,
      integral,
      min: this._min,
      max: this._max,
      samples: this._samples,
      elapsed,
    };
  }

  /** O(1): time-weighted mean at the bound clock or last recorded time. */
  get mean(): number {
    return this.snapshot().mean;
  }

  /** O(1): integral at the bound clock or last recorded time. */
  get integral(): number {
    return this.snapshot().integral;
  }

  /** O(1): elapsed time at the bound clock or last recorded time. */
  get elapsed(): number {
    return this.snapshot().elapsed;
  }
}

/**
 * Sample accumulator for per-event measurements such as waiting and sojourn times. Variance is
 * the population variance `E[x^2] - E[x]^2`.
 */
export class SampleStat {
  readonly name: string;
  private _count = 0;
  private _sum = 0;
  private _sumSquares = 0;
  private _min = 0;
  private _max = 0;

  constructor(name = "sample") {
    if (typeof name !== "string" || name.length === 0) {
      throw new TypeError("sample name must be a non-empty string");
    }
    this.name = name;
  }

  /** O(1): records one finite sample. */
  record(value: number): this {
    const sample = requireFinite(value, "sample");
    if (this._count === 0) {
      this._min = sample;
      this._max = sample;
    } else {
      if (sample < this._min) {
        this._min = sample;
      }
      if (sample > this._max) {
        this._max = sample;
      }
    }
    this._count++;
    this._sum += sample;
    this._sumSquares += sample * sample;
    return this;
  }

  /** Alias for {@link record}. */
  observe(value: number): this {
    return this.record(value);
  }

  /** O(1). */
  get count(): number {
    return this._count;
  }

  /** O(1). */
  get sum(): number {
    return this._sum;
  }

  /** O(1): arithmetic mean, or 0 when empty. */
  get mean(): number {
    return this._count === 0 ? 0 : this._sum / this._count;
  }

  /** O(1). */
  get min(): number {
    return this._min;
  }

  /** O(1). */
  get max(): number {
    return this._max;
  }

  /** O(1): population variance, or 0 when empty. */
  get variance(): number {
    if (this._count === 0) {
      return 0;
    }
    const mean = this._sum / this._count;
    return Math.max(0, this._sumSquares / this._count - mean * mean);
  }

  /** O(1). */
  get stddev(): number {
    return Math.sqrt(this.variance);
  }

  /** O(1): resets every accumulator. */
  clear(): void {
    this._count = 0;
    this._sum = 0;
    this._sumSquares = 0;
    this._min = 0;
    this._max = 0;
  }

  /** O(1): snapshot of count, total, moments, and extrema. */
  snapshot(): SampleStatSnapshot {
    return {
      kind: "sample",
      name: this.name,
      count: this._count,
      sum: this._sum,
      mean: this.mean,
      min: this._min,
      max: this._max,
      variance: this.variance,
      stddev: this.stddev,
    };
  }
}
