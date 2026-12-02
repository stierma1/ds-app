import {
  parseSerialized,
  readArray,
  readValue,
  serializeRecord,
} from "../core/index.ts";
import type { Interval, IntervalEntry } from "./types.ts";

/** O(1): validates and copies a finite closed interval; throws TypeError or RangeError. */
export function validateInterval(
  interval: Interval,
  name = "interval",
): Interval {
  if (interval === null || typeof interval !== "object") {
    throw new TypeError(`${name} must be an object`);
  }
  const lo = validateFinite(interval.lo, `${name}.lo`);
  const hi = validateFinite(interval.hi, `${name}.hi`);
  if (lo > hi) {
    throw new RangeError(`${name}.lo must not exceed ${name}.hi`);
  }
  return { lo, hi };
}

/** O(1): validates one finite number. */
export function validateFinite(value: number, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return value;
}

/** O(1): validates a non-negative finite radius/length. */
export function validateNonNegative(value: number, name: string): number {
  const resolved = validateFinite(value, name);
  if (resolved < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return resolved;
}

/** O(1): true when `left` and `right` share at least one point. */
export function intervalsOverlap(left: Interval, right: Interval): boolean {
  return left.lo <= right.hi && right.lo <= left.hi;
}

/** O(n): serializes active interval entries as `[[lo, hi, value], ...]` in insertion order. */
export function serializeIntervalEntries<T>(
  type: string,
  entries: ReadonlyArray<IntervalEntry<T>>,
  extra: Record<string, unknown> = {},
): string {
  const payload: Array<[number, number, T]> = [];
  for (const entry of entries) {
    if (entry.value === undefined) {
      throw new TypeError("Cannot serialize an undefined value");
    }
    payload.push([entry.interval.lo, entry.interval.hi, entry.value]);
  }
  return serializeRecord(type, { ...extra, entries: payload });
}

/** O(n): validates and decodes the shared interval-entry payload. */
export function readIntervalEntries<T>(
  json: unknown,
  type: string,
): Array<{ interval: Interval; value: T }> {
  const record = parseSerialized(json, type);
  const raw = readArray(record, "entries");
  const entries: Array<{ interval: Interval; value: T }> = [];
  for (let index = 0; index < raw.length; index++) {
    const item = raw[index];
    if (!Array.isArray(item) || item.length !== 3) {
      throw new TypeError(`entries[${index}] must be a [lo, hi, value] triple`);
    }
    let interval: Interval;
    try {
      interval = validateInterval(
        { lo: item[0] as number, hi: item[1] as number },
        `entries[${index}]`,
      );
    } catch (error) {
      // Malformed serialized data is a payload/type problem, not a caller range error.
      if (error instanceof TypeError) {
        throw error;
      }
      const detail = error instanceof Error ? `: ${error.message}` : "";
      throw new TypeError(`entries[${index}] is not a valid interval${detail}`);
    }
    const value = readValue<T>(item[2], `entries[${index}][2]`);
    entries.push({ interval, value });
  }
  return entries;
}

/** O(1) per call: compares intervals by `lo`, then `hi`, then insertion order. */
export function compareIntervalEntry<T>(
  a: IntervalEntry<T>,
  b: IntervalEntry<T>,
): number {
  return (
    a.interval.lo - b.interval.lo ||
    a.interval.hi - b.interval.hi ||
    a.seq - b.seq
  );
}
