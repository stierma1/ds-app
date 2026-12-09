/**
 * PHASE 6 — shared adapter plumbing for the interval & range structures.
 *
 * The library's intervals are closed `{ lo, hi }` pairs with `lo <= hi`; the UI accepts them as
 * `[2, 7]`, `{"lo": 2, "hi": 7}`, `2..7` or `2, 7`. Nothing here draws: the 1-D renderer lives in
 * `one-d.ts` and the 2-D pages reuse `../spatial/spatial-viz.ts`.
 *
 * `createQueryMemory` is the "last query" slot each page uses to highlight its last result. It is
 * a `WeakMap` keyed by the live instance, so resetting a page cannot leak a stale highlight and a
 * mutation can clear it.
 */
import type { ParamDescriptor } from "../../registry/types.ts";
import { labelOf } from "../../viz/index.ts";
import { mulberry32 } from "../spatial/spatial-viz.ts";
import { numberParam, trimNumber } from "../spatial/shared.ts";

/** The library's closed interval, mirrored here so adapters never import runtime values twice. */
export interface Interval {
  lo: number;
  hi: number;
}

export { numberParam, trimNumber };

/* -------------------------------------------------------------------------- */
/* Interval parsing                                                            */
/* -------------------------------------------------------------------------- */

const INTERVAL_HINT = 'an interval such as [2, 7], {"lo": 2, "hi": 7}, 2..7 or 2, 7';

function intervalFromUnknown(raw: unknown): Interval | null {
  if (Array.isArray(raw) && raw.length === 2 && raw.every((item) => typeof item === "number")) {
    return { lo: raw[0] as number, hi: raw[1] as number };
  }
  if (typeof raw === "object" && raw !== null) {
    const record = raw as { lo?: unknown; hi?: unknown; start?: unknown; end?: unknown };
    const lo = record.lo ?? record.start;
    const hi = record.hi ?? record.end;
    if (typeof lo === "number" && typeof hi === "number") return { lo, hi };
    return null;
  }
  return null;
}

/** Parse one closed interval out of JSON, `lo..hi` or `lo, hi`; throws a teaching TypeError. */
export function parseInterval(raw: unknown, name = "interval"): Interval {
  let parsed: Interval | null = null;
  if (typeof raw === "string") {
    const text = raw.trim();
    if (text.startsWith("[") || text.startsWith("{")) {
      try {
        parsed = intervalFromUnknown(JSON.parse(text) as unknown);
      } catch {
        parsed = null;
      }
    }
    if (parsed === null) {
      const parts = text.split(/\.\.|,|\s+/).filter((part) => part.length > 0);
      if (parts.length === 2 && parts.every((part) => Number.isFinite(Number(part)))) {
        parsed = { lo: Number(parts[0]), hi: Number(parts[1]) };
      }
    }
  } else {
    parsed = intervalFromUnknown(raw);
  }

  if (parsed === null) throw new TypeError(`${name} must be ${INTERVAL_HINT}`);
  if (!Number.isFinite(parsed.lo) || !Number.isFinite(parsed.hi)) {
    throw new TypeError(`${name} endpoints must be finite numbers`);
  }
  if (parsed.lo > parsed.hi) {
    throw new RangeError(`${name} must satisfy lo <= hi (got ${parsed.lo} > ${parsed.hi})`);
  }
  return { lo: parsed.lo, hi: parsed.hi };
}

/** Required interval parameter; free text is the input, so `kind: "string"` plus a parser. */
export function intervalParam(name: string, description: string): ParamDescriptor {
  return {
    name,
    type: "Interval [lo, hi]",
    required: true,
    kind: "string",
    placeholder: "[2, 7]",
    description,
    parse: (raw) => parseInterval(raw, name),
  };
}

/** Optional interval parameter (blank means omitted). */
export function optionalIntervalParam(name: string, description: string): ParamDescriptor {
  return {
    name,
    type: "Interval [lo, hi]",
    required: false,
    kind: "string",
    placeholder: "(optional)",
    description,
    parse: (raw) => parseInterval(raw, name),
  };
}

/** Generic value parameter: JSON when possible, plain text otherwise. */
export function valueParam(name = "value", description = "Value stored with the entry. JSON is parsed; plain text stays a string."): ParamDescriptor {
  return {
    name,
    type: "T",
    required: true,
    kind: "value",
    placeholder: 'A, 42, "note"',
    description,
  };
}

/* -------------------------------------------------------------------------- */
/* Number arrays (segment tree / sparse table / Fenwick / RMQ seeds)           */
/* -------------------------------------------------------------------------- */

/** Parse `[3, 1, 4, 1, 5]` or `3, 1, 4, 1, 5` into finite numbers. */
export function parseNumberArray(raw: unknown, name = "values"): number[] {
  let values: unknown[] | null = null;
  if (Array.isArray(raw)) {
    values = raw;
  } else if (typeof raw === "string") {
    const text = raw.trim();
    if (text.startsWith("[")) {
      try {
        const parsed = JSON.parse(text) as unknown;
        values = Array.isArray(parsed) ? parsed : null;
      } catch {
        values = null;
      }
    }
    if (values === null) {
      const parts = text.split(/[\s,]+/).filter((part) => part.length > 0);
      if (parts.length > 0 && parts.every((part) => Number.isFinite(Number(part)))) {
        values = parts.map(Number);
      }
    }
  }
  if (values === null) {
    throw new TypeError(`${name} must be a JSON number array such as [3, 1, 4, 1, 5]`);
  }
  if (!values.every((value) => typeof value === "number" && Number.isFinite(value))) {
    throw new TypeError(`${name} must contain only finite numbers`);
  }
  return values as number[];
}

/** JSON number-array parameter; `parse` accepts the compact comma form too. */
export function valuesParam(name = "values", description = "JSON array of numbers, applied in index order."): ParamDescriptor {
  return {
    name,
    type: "number[]",
    required: true,
    kind: "json",
    placeholder: "[3, 1, 4, 1, 5, 9, 2, 6]",
    description,
    parse: (raw) => parseNumberArray(raw, name),
  };
}

/* -------------------------------------------------------------------------- */
/* Last-query memory (per live instance)                                       */
/* -------------------------------------------------------------------------- */

export interface QueryMemory<Q> {
  remember(instance: object, query: Q | undefined): void;
  recall(instance: object): Q | undefined;
}

/** Typed last-query slot for one adapter; `undefined` clears it on mutation. */
export function createQueryMemory<Q>(): QueryMemory<Q> {
  const slots = new WeakMap<object, Q>();
  return {
    remember(instance, query) {
      if (query === undefined) slots.delete(instance);
      else slots.set(instance, query);
    },
    recall(instance) {
      return slots.get(instance);
    },
  };
}

/* -------------------------------------------------------------------------- */
/* Formatting                                                                  */
/* -------------------------------------------------------------------------- */

/** `[2, 7]` */
export function formatInterval(interval: Interval): string {
  return `[${trimNumber(interval.lo)}, ${trimNumber(interval.hi)}]`;
}

/** `3 results: A, C, F` — used as each page's default result formatter. */
export function formatValues(values: unknown): string {
  if (!Array.isArray(values)) return labelOf(values);
  if (values.length === 0) return "no results";
  const labels = values.map((value) => labelOf(value));
  return `${values.length} result${values.length === 1 ? "" : "s"}: ${labels.join(" · ")}`;
}

/** `A [2, 7] · B [5, 9]` for entry lists. */
export function formatEntryList(entries: readonly { interval: Interval; value: unknown }[]): string {
  if (entries.length === 0) return "no intervals";
  return entries
    .map((entry) => `${labelOf(entry.value)} ${formatInterval(entry.interval)}`)
    .join(" · ");
}

/* -------------------------------------------------------------------------- */
/* Deterministic seeds                                                         */
/* -------------------------------------------------------------------------- */

/** `count` distinct, rounded integers in `[min, max]`, deterministic for a seed. */
export function seededNumbers(seed: number, count: number, min: number, max: number): number[] {
  const random = mulberry32(seed);
  const seen = new Set<number>();
  const values: number[] = [];
  const span = Math.max(1, max - min);
  let guard = 0;
  while (values.length < count && guard++ < count * 40) {
    const value = min + Math.round(random() * span);
    if (seen.has(value)) continue;
    seen.add(value);
    values.push(value);
  }
  while (values.length < count) values.push(min + values.length);
  return values;
}

export interface SeededIntervalOptions {
  min?: number;
  max?: number;
  /** Longest span, so bars stay legible. */
  maxSpan?: number;
  decimals?: number;
}

/**
 * `count` closed intervals on a readable grid: every endpoint is rounded, every interval is
 * non-degenerate, and the set is deterministic for the same seed + options.
 */
export function seededIntervals(
  seed: number,
  count: number,
  options: SeededIntervalOptions = {},
): Interval[] {
  const random = mulberry32(seed ^ 0x9e37);
  const min = options.min ?? 0;
  const max = options.max ?? 20;
  const maxSpan = options.maxSpan ?? 7;
  const decimals = options.decimals ?? 0;
  const round = (value: number): number =>
    decimals === 0 ? Math.round(value) : Number(value.toFixed(decimals));
  const intervals: Interval[] = [];
  for (let index = 0; index < count; index++) {
    const lo = round(min + random() * (max - min - 2));
    const span = round(1 + random() * Math.max(1, maxSpan - 1));
    const hi = Math.min(max, round(lo + span));
    intervals.push({ lo, hi: Math.max(hi, round(lo + (decimals === 0 ? 1 : 0.5))) });
  }
  // Nudge duplicates apart so a stabbing query never reports the same bar twice by accident.
  for (let index = 1; index < intervals.length; index++) {
    const previous = intervals[index - 1] as Interval;
    const current = intervals[index] as Interval;
    if (current.lo === previous.lo && current.hi === previous.hi) {
      current.hi = Math.min(max + 2, current.hi + 1);
    }
  }
  return intervals;
}

/** `["A", "B", ...]` labels for seeded entries. */
export function labels(count: number): string[] {
  const alphabet = "ABCDEFGHIJKLMNOP";
  return Array.from({ length: count }, (_unused, index) =>
    index < alphabet.length ? (alphabet[index] as string) : `I${index + 1}`,
  );
}

/** Effectively "every value in `values` is in `hits`", for highlighting without object identity. */
export function labelSet(values: readonly unknown[]): Set<string> {
  return new Set(values.map((value) => labelOf(value)));
}

/** Read the live interval entries off an `IntervalIndexBase` subclass (`entries` is protected). */
export interface IntervalEntryView {
  interval: Interval;
  value: unknown;
  seq: number;
  active: boolean;
}

export function liveEntries(instance: object): IntervalEntryView[] {
  const entries = (instance as { entries?: IntervalEntryView[] }).entries;
  if (!Array.isArray(entries)) return [];
  return entries.filter((entry) => entry.active !== false);
}
