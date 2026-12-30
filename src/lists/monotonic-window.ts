import {
  assertDefined,
  assertInteger,
  parseSerialized,
  readArray,
  readInteger,
  readString,
  readValue,
  resolveComparator,
  serializeRecord,
} from "../core/index.ts";
import type { Comparator } from "../core/index.ts";
import {
  assertRasterShape,
  createOutputRaster,
  rasterDimensions,
  readRasterChannel,
  resolveBorderIndex,
  resolveBorderMode,
  writeRasterValue,
  type BorderOptions,
  type RasterLike,
  type RasterOutput,
} from "../core/raster.ts";
import { ArrayDeque } from "./array-deque.ts";

interface MonotonicWindowEntry<T> {
  readonly index: number;
  readonly value: T;
}

export interface MonotonicWindowOptions<T> {
  capacity: number;
  operation?: "min" | "max";
  compare?: Comparator<T>;
}

function assertOperation(value: unknown): "min" | "max" {
  if (value === undefined) {
    return "min";
  }
  if (value !== "min" && value !== "max") {
    throw new TypeError("operation must be 'min' or 'max'");
  }
  return value;
}

function assertCapacity(value: unknown): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError("capacity must be an integer");
  }
  if (value < 1) {
    throw new RangeError("capacity must be positive");
  }
  return value;
}

export class MonotonicWindow<T = number> {
  readonly capacity: number;
  private readonly _operation: "min" | "max";
  private readonly _compare: Comparator<T>;
  private readonly _deque = new ArrayDeque<MonotonicWindowEntry<T>>();
  private _nextIndex = 0;

  constructor(options: MonotonicWindowOptions<T>) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    this.capacity = assertCapacity(options.capacity);
    this._operation = assertOperation(options.operation);
    this._compare = resolveComparator(options.compare);
  }

  get length(): number {
    return Math.min(this._nextIndex, this.capacity);
  }

  private _isAtLeastAsExtreme(left: T, right: T): boolean {
    const comparison = this._compare(left, right);
    return this._operation === "min" ? comparison <= 0 : comparison >= 0;
  }

  private _isInMonotoneOrder(previous: T, current: T): boolean {
    const comparison = this._compare(current, previous);
    return this._operation === "min" ? comparison > 0 : comparison < 0;
  }

  push(value: T): T {
    assertDefined(value);
    const index = this._nextIndex;
    this._nextIndex++;
    while (true) {
      const front = this._deque.front();
      if (front === undefined || front.index > index - this.capacity) {
        break;
      }
      this._deque.popFront();
    }
    while (true) {
      const back = this._deque.back();
      if (back === undefined || !this._isAtLeastAsExtreme(value, back.value)) {
        break;
      }
      this._deque.popBack();
    }
    this._deque.pushBack({ index, value });
    return (this._deque.front() as MonotonicWindowEntry<T>).value;
  }

  extremum(): T | undefined {
    return this._deque.front()?.value;
  }

  argExtremum(): number | undefined {
    return this._deque.front()?.index;
  }

  clear(): void {
    this._deque.clear();
    this._nextIndex = 0;
  }

  validate(): true | string {
    if (!Number.isInteger(this.capacity) || this.capacity < 1) {
      return "capacity must be a positive integer";
    }
    if (this._operation !== "min" && this._operation !== "max") {
      return "operation is invalid";
    }
    if (!Number.isInteger(this._nextIndex) || this._nextIndex < 0) {
      return "stream index is invalid";
    }
    const dequeValidation = this._deque.validate();
    if (dequeValidation !== true) {
      return `deque is invalid: ${dequeValidation}`;
    }
    const entries = this._deque.toArray();
    const start = Math.max(0, this._nextIndex - this.capacity);
    let previous: MonotonicWindowEntry<T> | undefined;
    for (const entry of entries) {
      if (
        entry === null ||
        typeof entry !== "object" ||
        !Number.isInteger(entry.index) ||
        entry.index < start ||
        entry.index >= this._nextIndex ||
        entry.value === undefined
      ) {
        return "a monotone window entry is outside the active window";
      }
      if (previous !== undefined) {
        if (entry.index <= previous.index) {
          return "window indices are not strictly increasing";
        }
        if (!this._isInMonotoneOrder(previous.value, entry.value)) {
          return "values are not strictly monotone";
        }
      }
      previous = entry;
    }
    return true;
  }

  serialize(): string {
    const entries = this._deque.toArray().map((entry) => [
      entry.index,
      entry.value,
    ]);
    return serializeRecord("MonotonicWindow", {
      capacity: this.capacity,
      operation: this._operation,
      nextIndex: this._nextIndex,
      entries,
    });
  }

  static deserialize<T>(
    json: unknown,
    compare?: Comparator<T>,
  ): MonotonicWindow<T> {
    const record = parseSerialized(json, "MonotonicWindow");
    const capacity = assertCapacity(readInteger(record, "capacity"));
    const operation = assertOperation(readString(record, "operation"));
    const nextIndex = readInteger(record, "nextIndex");
    if (nextIndex < 0) {
      throw new RangeError("nextIndex must be non-negative");
    }
    const raw = readArray(record, "entries");
    const entries: MonotonicWindowEntry<T>[] = [];
    for (let item = 0; item < raw.length; item++) {
      const pair = raw[item];
      if (!Array.isArray(pair) || pair.length !== 2) {
        throw new TypeError(`entries[${item}] must be an [index, value] pair`);
      }
      const index = readInteger({ index: pair[0] }, "index");
      if (index < 0) {
        throw new RangeError(`entries[${item}].index must be non-negative`);
      }
      entries.push({
        index,
        value: readValue<T>(pair[1], `entries[${item}][1]`),
      });
    }
    const window = new MonotonicWindow<T>({ capacity, operation, compare });
    window._nextIndex = nextIndex;
    for (const entry of entries) {
      window._deque.pushBack(entry);
    }
    if (window.validate() !== true) {
      throw new TypeError("serialized monotone window is malformed");
    }
    return window;
  }
}

function readFiniteValues(
  values: ArrayLike<number>,
  name: string,
): number[] {
  if (
    values === null ||
    typeof values !== "object" ||
    typeof (values as { length?: unknown }).length !== "number"
  ) {
    throw new TypeError(`${name} must be an array-like of numbers`);
  }
  const length = values.length;
  if (!Number.isInteger(length) || length < 0) {
    throw new TypeError(`${name} length must be a non-negative integer`);
  }
  const result = new Array<number>(length);
  for (let index = 0; index < length; index++) {
    const value = values[index];
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new TypeError(`${name}[${index}] must be a finite number`);
    }
    result[index] = value;
  }
  return result;
}

function resolveBorderValue(
  options: BorderOptions,
  operation: "min" | "max",
): number {
  if (options.borderValue !== undefined) {
    if (typeof options.borderValue !== "number" || !Number.isFinite(options.borderValue)) {
      throw new TypeError("borderValue must be a finite number");
    }
    return options.borderValue;
  }
  return operation === "min" ? Number.POSITIVE_INFINITY : Number.NEGATIVE_INFINITY;
}

export function slidingExtremum1D(
  values: ArrayLike<number>,
  window: number,
  operation: "min" | "max",
  options: BorderOptions & { out?: Float64Array } = {},
): Float64Array {
  const source = readFiniteValues(values, "values");
  if (typeof window !== "number" || !Number.isInteger(window)) {
    throw new TypeError("window must be an integer");
  }
  if (window < 1) {
    throw new RangeError("window must be positive");
  }
  const resolvedOperation = assertOperation(operation);
  const mode = resolveBorderMode(options.border);
  const borderValue =
    options.borderValue !== undefined
      ? resolveBorderValue(options, resolvedOperation)
      : mode === "constant"
        ? resolveBorderValue(options, resolvedOperation)
        : 0;
  if (options.out !== undefined) {
    if (!(options.out instanceof Float64Array)) {
      throw new TypeError("out must be a Float64Array");
    }
    if (options.out.length !== source.length) {
      throw new RangeError("out length must match values length");
    }
  }
  const output =
    options.out === undefined ? new Float64Array(source.length) : options.out;
  const n = source.length;
  if (n === 0) {
    return output;
  }
  const left = Math.floor(window / 2);
  const extendedLength = n + window - 1;
  const extended = new Float64Array(extendedLength);
  const isExtremumMin = resolvedOperation === "min";
  for (let position = 0; position < extendedLength; position++) {
    const sourceIndex = position - left;
    if (sourceIndex >= 0 && sourceIndex < n) {
      extended[position] = source[sourceIndex] as number;
    } else if (mode === "constant") {
      extended[position] = borderValue;
    } else {
      const resolved = resolveBorderIndex(sourceIndex, n, mode);
      extended[position] = source[resolved] as number;
    }
  }
  const prefix = new Float64Array(extendedLength);
  const suffix = new Float64Array(extendedLength);
  for (let start = 0; start < extendedLength; start += window) {
    const end = Math.min(start + window, extendedLength);
    prefix[start] = extended[start] as number;
    for (let position = start + 1; position < end; position++) {
      const previous = prefix[position - 1] as number;
      const current = extended[position] as number;
      prefix[position] = isExtremumMin
        ? current < previous ? current : previous
        : current > previous ? current : previous;
    }
    suffix[end - 1] = extended[end - 1] as number;
    for (let position = end - 2; position >= start; position--) {
      const previous = suffix[position + 1] as number;
      const current = extended[position] as number;
      suffix[position] = isExtremumMin
        ? current < previous ? current : previous
        : current > previous ? current : previous;
    }
  }
  for (let index = 0; index < n; index++) {
    const right = index + window - 1;
    const leftValue = suffix[index] as number;
    const rightValue = prefix[right] as number;
    output[index] = isExtremumMin
      ? leftValue < rightValue ? leftValue : rightValue
      : leftValue > rightValue ? leftValue : rightValue;
  }
  return output;
}

function borderOptionsFrom(options: BorderOptions): BorderOptions {
  return {
    border: options.border,
    borderValue: options.borderValue,
  };
}

export function slidingExtremum2D(
  source: RasterLike,
  windowX: number,
  windowY: number,
  operation: "min" | "max",
  options: BorderOptions & { out?: RasterLike } = {},
): RasterOutput {
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("options must be an object");
  }
  const resolvedOperation = assertOperation(operation);
  radiusCheck(windowX, "windowX");
  radiusCheck(windowY, "windowY");
  const { width, height, channels } = rasterDimensions(source);
  if (options.out !== undefined) {
    assertRasterShape(options.out, width, height, channels, "out");
  }
  const output =
    options.out === undefined
      ? createOutputRaster(source, width, height, channels)
      : options.out;
  const borderOptions = borderOptionsFrom(options);
  const horizontal = new Float64Array(width * height);
  const columnInput = new Float64Array(height);
  const columnOutput = new Float64Array(height);
  for (let channel = 0; channel < channels; channel++) {
    const { values } = readRasterChannel(source, channel);
    for (let y = 0; y < height; y++) {
      const row = values.subarray(y * width, (y + 1) * width);
      const target = horizontal.subarray(y * width, (y + 1) * width);
      slidingExtremum1D(row, windowX, resolvedOperation, {
        border: borderOptions.border,
        borderValue: borderOptions.borderValue,
        out: target,
      });
    }
    for (let x = 0; x < width; x++) {
      for (let y = 0; y < height; y++) {
        columnInput[y] = horizontal[y * width + x] as number;
      }
      slidingExtremum1D(columnInput, windowY, resolvedOperation, {
        border: borderOptions.border,
        borderValue: borderOptions.borderValue,
        out: columnOutput,
      });
      for (let y = 0; y < height; y++) {
        writeRasterValue(output, x, y, columnOutput[y] as number, channel);
      }
    }
  }
  return output as RasterOutput;
}

function radiusCheck(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < 1) {
    throw new RangeError(`${name} must be positive`);
  }
  return value;
}
