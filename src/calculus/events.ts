import {
  parseSerialized,
  readInteger,
  readNumber,
  readOptionalInteger,
  readString,
  serializeRecord,
} from "../core/index.ts";
import {
  assertFiniteNumber,
  assertOptionsObject,
  isArrayLike,
  readOptionalBoolean,
  serializeNumbers,
} from "./support.ts";

export type ODEEventDirection = "any" | "positive" | "negative";
export type ODEEventDirectionInput =
  | ODEEventDirection
  | "all"
  | "both"
  | "increasing"
  | "decreasing"
  | "up"
  | "down"
  | "+"
  | "-"
  | 0
  | 1
  | -1;
export type ODEEventFunction = (
  t: number,
  y: any,
  parameters?: unknown,
) => number;
export type ODEEventCrossingDirection = "positive" | "negative";

export interface ODEEventOptions {
  /** Scalar event function `g(t, y)`. */
  event?: ODEEventFunction;
  /** Alias for `event`. */
  g?: ODEEventFunction;
  /** Alias for `event`. */
  fn?: ODEEventFunction;
  /** Alias for `event`. */
  function?: ODEEventFunction;
  /** Alias for `event`. */
  value?: ODEEventFunction;
  /** Event identity name; default `event`. */
  name?: string;
  /** Event identity id; default `name`. */
  id?: string | number;
  /** Crossing direction filter; default `any`. */
  direction?: ODEEventDirectionInput;
  /** Stop the solve at this event; default `false`. */
  terminal?: boolean;
  /** Record this event in `ODESolution.events`; default `true`. */
  record?: boolean;
  /** Disable without removing the detector; default `true`. */
  active?: boolean;
}

export interface ODEEventRecordInit {
  t: number;
  y: ArrayLike<number>;
  name?: string;
  id?: string | number;
  index?: number;
  direction?: ODEEventDirectionInput;
  policy?: ODEEventDirection;
  terminal?: boolean;
  residual?: number;
  g?: number;
}

function normalizeDirection(
  value: unknown,
  fallback: ODEEventDirection = "any",
): ODEEventDirection {
  if (value === undefined) {
    return fallback;
  }
  if (typeof value === "number") {
    if (value === 0) return "any";
    if (value > 0) return "positive";
    if (value < 0) return "negative";
    throw new RangeError("direction must be 0, 1, or -1");
  }
  if (typeof value !== "string") {
    throw new TypeError("direction must be a string or sign number");
  }
  const key = value.toLowerCase().trim();
  if (key === "any" || key === "all" || key === "both" || key === "0" || key === "either") {
    return "any";
  }
  if (
    key === "positive" ||
    key === "increasing" ||
    key === "up" ||
    key === "+" ||
    key === "+1" ||
    key === "1"
  ) {
    return "positive";
  }
  if (
    key === "negative" ||
    key === "decreasing" ||
    key === "down" ||
    key === "-" ||
    key === "-1"
  ) {
    return "negative";
  }
  throw new TypeError(`unknown event direction: ${value}`);
}

export function classifyEventCrossing(
  lowerValue: number,
  higherValue: number,
): ODEEventCrossingDirection | null {
  if (lowerValue === 0) {
    return null;
  }
  if (higherValue === 0) {
    return lowerValue < 0 ? "positive" : "negative";
  }
  if (lowerValue < 0 && higherValue > 0) {
    return "positive";
  }
  if (lowerValue > 0 && higherValue < 0) {
    return "negative";
  }
  return null;
}

/** Scalar event function with direction, terminal, and record policy. */
export class EventDetector {
  private readonly _fn: ODEEventFunction;
  private readonly _name: string;
  private readonly _id: string | number;
  private readonly _direction: ODEEventDirection;
  private readonly _terminal: boolean;
  private readonly _record: boolean;
  private readonly _active: boolean;

  constructor(eventOrOptions: ODEEventFunction | ODEEventOptions, options?: ODEEventOptions) {
    let raw: Record<string, unknown>;
    let event: unknown;
    if (typeof eventOrOptions === "function") {
      event = eventOrOptions;
      raw = assertOptionsObject(options ?? {});
    } else {
      raw = assertOptionsObject(eventOrOptions);
      event = raw.event ?? raw.g ?? raw.fn ?? raw.function ?? raw.value;
    }
    if (typeof event !== "function") {
      throw new TypeError("EventDetector requires an event function g(t, y)");
    }
    this._fn = event as ODEEventFunction;
    const nameRaw = raw.name;
    if (nameRaw !== undefined && (typeof nameRaw !== "string" || nameRaw.length === 0)) {
      throw new TypeError("event name must be a non-empty string");
    }
    this._name = (nameRaw as string | undefined) ?? "event";
    const idRaw = raw.id;
    if (
      idRaw !== undefined &&
      typeof idRaw !== "string" &&
      (typeof idRaw !== "number" || !Number.isFinite(idRaw))
    ) {
      throw new TypeError("event id must be a string or finite number");
    }
    this._id = idRaw === undefined ? this._name : (idRaw as string | number);
    this._direction = normalizeDirection(raw.direction);
    this._terminal = readOptionalBoolean(raw.terminal, "terminal", false);
    this._record = readOptionalBoolean(raw.record, "record", true);
    this._active = readOptionalBoolean(raw.active, "active", true);
  }

  get name(): string {
    return this._name;
  }

  get id(): string | number {
    return this._id;
  }

  get direction(): ODEEventDirection {
    return this._direction;
  }

  get directionSign(): 0 | 1 | -1 {
    return this._direction === "any" ? 0 : this._direction === "positive" ? 1 : -1;
  }

  get terminal(): boolean {
    return this._terminal;
  }

  get record(): boolean {
    return this._record;
  }

  get active(): boolean {
    return this._active;
  }

  get event(): ODEEventFunction {
    return this._fn;
  }

  evaluate(t: number, y: any, parameters?: unknown): number {
    const checkedT = assertFiniteNumber(t, "t");
    const raw = parameters === undefined
      ? this._fn(checkedT, y)
      : this._fn(checkedT, y, parameters);
    return assertFiniteNumber(raw, "event function");
  }

  matches(lowerValue: number, higherValue: number): boolean {
    const crossing = classifyEventCrossing(lowerValue, higherValue);
    if (crossing === null) {
      return false;
    }
    return this._direction === "any" || this._direction === crossing;
  }

  validate(): true | string {
    if (typeof this._fn !== "function") {
      return "event must be a function";
    }
    if (this._name.length === 0) {
      return "name must be a non-empty string";
    }
    if (
      typeof this._id !== "string" &&
      (typeof this._id !== "number" || !Number.isFinite(this._id))
    ) {
      return "id must be a string or finite number";
    }
    if (!["any", "positive", "negative"].includes(this._direction)) {
      return "direction must be any, positive, or negative";
    }
    return true;
  }

  serialize(): string {
    throw new TypeError("EventDetector contains a callback and cannot be serialized");
  }

  clone(): EventDetector {
    return new EventDetector({
      event: this._fn,
      name: this._name,
      id: this._id,
      direction: this._direction,
      terminal: this._terminal,
      record: this._record,
      active: this._active,
    });
  }
}

export type ODEEvent = EventDetector | ODEEventFunction | ODEEventOptions;

export function normalizeEventDetector(event: ODEEvent): EventDetector {
  if (event instanceof EventDetector) {
    return event;
  }
  if (typeof event === "function" || (event !== null && typeof event === "object")) {
    return new EventDetector(event as ODEEventFunction | ODEEventOptions);
  }
  throw new TypeError("event must be an EventDetector, callback, or options object");
}

export function normalizeEvents(
  events: ODEEvent | readonly ODEEvent[] | undefined,
): EventDetector[] {
  if (events === undefined) {
    return [];
  }
  const list = Array.isArray(events) ? events : [events];
  return list.map((event) => normalizeEventDetector(event as ODEEvent));
}

/** Event record emitted by the ODE solver. */
export class ODEEventRecord {
  private readonly _t: number;
  private readonly _y: Float64Array;
  private readonly _name: string;
  private readonly _id: string | number;
  private readonly _index: number;
  private readonly _direction: ODEEventCrossingDirection;
  private readonly _policy: ODEEventDirection;
  private readonly _terminal: boolean;
  private readonly _residual: number;
  private readonly _g: number;

  constructor(init: ODEEventRecordInit) {
    this._t = assertFiniteNumber(init.t, "t");
    if (!isArrayLike(init.y)) {
      throw new TypeError("event record y must be array-like");
    }
    const y = new Float64Array(init.y.length);
    for (let index = 0; index < y.length; index++) {
      y[index] = assertFiniteNumber(init.y[index], `y[${index}]`);
    }
    this._y = y;
    this._name = init.name ?? "event";
    this._id = init.id ?? this._name;
    this._index = init.index ?? 0;
    this._policy =
      init.policy !== undefined
        ? normalizeDirection(init.policy)
        : normalizeDirection(init.direction);
    this._direction =
      init.direction === "negative" ||
      init.direction === -1 ||
      init.direction === "decreasing" ||
      init.direction === "down" ||
      init.direction === "-"
        ? "negative"
        : "positive";
    this._terminal = init.terminal ?? false;
    const gRaw = init.g ?? (init.direction === "negative" ? -1 : 1) * (init.residual ?? 0);
    const g = assertFiniteNumber(
      init.g !== undefined ? init.g : gRaw,
      "g",
    );
    this._g = g;
    this._residual = init.residual !== undefined
      ? Math.abs(assertFiniteNumber(init.residual, "residual"))
      : Math.abs(g);
  }

  get t(): number {
    return this._t;
  }

  get time(): number {
    return this._t;
  }

  get y(): Float64Array {
    return this._y.slice();
  }

  get state(): Float64Array {
    return this._y.slice();
  }

  get name(): string {
    return this._name;
  }

  get event(): string {
    return this._name;
  }

  get id(): string | number {
    return this._id;
  }

  get index(): number {
    return this._index;
  }

  get eventIndex(): number {
    return this._index;
  }

  get direction(): ODEEventCrossingDirection {
    return this._direction;
  }

  get policy(): ODEEventDirection {
    return this._policy;
  }

  get terminal(): boolean {
    return this._terminal;
  }

  get residual(): number {
    return this._residual;
  }

  get absG(): number {
    return this._residual;
  }

  get g(): number {
    return this._g;
  }

  get value(): number {
    return this._g;
  }

  validate(): true | string {
    if (!Number.isFinite(this._t)) {
      return "event time must be finite";
    }
    for (let index = 0; index < this._y.length; index++) {
      if (!Number.isFinite(this._y[index])) {
        return `event y[${index}] must be finite`;
      }
    }
    if (!Number.isFinite(this._residual) || this._residual < 0) {
      return "event residual must be a non-negative finite number";
    }
    return true;
  }

  toJSON(): Record<string, unknown> {
    return {
      t: this._t,
      time: this._t,
      y: serializeNumbers(this._y),
      name: this._name,
      id: this._id,
      index: this._index,
      direction: this._direction,
      policy: this._policy,
      terminal: this._terminal,
      residual: this._residual,
      g: this._g,
    };
  }

  serialize(): string {
    return serializeRecord("ODEEventRecord", this.toJSON());
  }

  static deserialize(json: unknown): ODEEventRecord {
    const record = parseSerialized(json, "ODEEventRecord");
    const yRaw = record.y;
    if (!Array.isArray(yRaw)) {
      throw new TypeError("y must be an array");
    }
    const init: ODEEventRecordInit = {
      t: readNumber(record, "t"),
      y: yRaw.map((value, index) => {
        if (typeof value !== "number" || !Number.isFinite(value)) {
          throw new TypeError(`y[${index}] must be a finite number`);
        }
        return value;
      }),
      name: readString(record, "name"),
      index: readOptionalInteger(record, "index") ?? 0,
      direction: readString(record, "direction") as ODEEventDirectionInput,
      policy: readString(record, "policy") as ODEEventDirection,
      terminal: record.terminal === true,
      residual: readNumber(record, "residual"),
      g: readNumber(record, "g"),
    };
    if (record.id !== undefined) {
      if (typeof record.id !== "string" && typeof record.id !== "number") {
        throw new TypeError("id must be a string or number");
      }
      init.id = record.id as string | number;
    }
    const event = new ODEEventRecord(init);
    const validation = event.validate();
    if (validation !== true) {
      throw new TypeError(`invalid serialized ODEEventRecord: ${validation}`);
    }
    return event;
  }
}
