import type { StringCollation } from "./types.ts";

/** A key viewed in collation units: a string for code units, an array for code points. */
export type KeyUnits = string | readonly number[];

/** Result of comparing two keys from a known matched prefix. */
export interface ComparisonFrom {
  /** Comparison of the two complete keys, negative, zero, or positive. */
  comparison: number;
  /** Number of additional equal units starting at `start`. */
  lcp: number;
}

/** Collation-specific string operations shared by the online dictionaries. */
export interface Collator {
  readonly collation: StringCollation;
  units(key: string): KeyUnits;
  length(units: KeyUnits): number;
  compare(a: string, b: string): number;
  compareUnits(a: KeyUnits, b: KeyUnits): number;
  compareFrom(a: KeyUnits, b: KeyUnits, start: number): ComparisonFrom;
  lcp(a: KeyUnits, b: KeyUnits): number;
  startsWith(key: KeyUnits, prefix: KeyUnits): boolean;
}

function unitAt(units: KeyUnits, index: number): number {
  return typeof units === "string" ? units.charCodeAt(index) : units[index];
}

function compareUnits(a: KeyUnits, b: KeyUnits): number {
  const shared = Math.min(a.length, b.length);
  for (let index = 0; index < shared; index++) {
    const left = unitAt(a, index);
    const right = unitAt(b, index);
    if (left !== right) {
      return left < right ? -1 : 1;
    }
  }
  if (a.length === b.length) {
    return 0;
  }
  return a.length < b.length ? -1 : 1;
}

function compareFromUnits(
  a: KeyUnits,
  b: KeyUnits,
  start: number,
): ComparisonFrom {
  const shared = Math.min(a.length, b.length);
  let index = start;
  while (index < shared) {
    const left = unitAt(a, index);
    const right = unitAt(b, index);
    if (left !== right) {
      return { comparison: left < right ? -1 : 1, lcp: index - start };
    }
    index++;
  }
  const lcp = index - start;
  if (a.length === b.length) {
    return { comparison: 0, lcp };
  }
  return { comparison: a.length < b.length ? -1 : 1, lcp };
}

function lcpUnits(a: KeyUnits, b: KeyUnits): number {
  const shared = Math.min(a.length, b.length);
  let index = 0;
  while (index < shared && unitAt(a, index) === unitAt(b, index)) {
    index++;
  }
  return index;
}

function startsWithUnits(key: KeyUnits, prefix: KeyUnits): boolean {
  if (prefix.length > key.length) {
    return false;
  }
  for (let index = 0; index < prefix.length; index++) {
    if (unitAt(key, index) !== unitAt(prefix, index)) {
      return false;
    }
  }
  return true;
}

function codePoints(key: string): readonly number[] {
  const points: number[] = [];
  for (let index = 0; index < key.length; index++) {
    const point = key.codePointAt(index) as number;
    points.push(point);
    if (point > 0xffff) {
      index++;
    }
  }
  return points;
}

const CODE_UNIT: Collator = {
  collation: "codeunit",
  units(key: string): KeyUnits {
    return key;
  },
  length(units: KeyUnits): number {
    return units.length;
  },
  compare(a: string, b: string): number {
    return a < b ? -1 : a > b ? 1 : 0;
  },
  compareUnits,
  compareFrom: compareFromUnits,
  lcp: lcpUnits,
  startsWith: startsWithUnits,
};

const CODE_POINT: Collator = {
  collation: "codepoint",
  units: codePoints,
  length(units: KeyUnits): number {
    return units.length;
  },
  compare(a: string, b: string): number {
    return compareUnits(codePoints(a), codePoints(b));
  },
  compareUnits,
  compareFrom: compareFromUnits,
  lcp: lcpUnits,
  startsWith: startsWithUnits,
};

/** Resolve a collation name, rejecting anything else with `TypeError`. */
export function resolveCollator(collation: StringCollation | undefined): Collator {
  if (collation === undefined) {
    return CODE_UNIT;
  }
  if (collation === "codeunit") {
    return CODE_UNIT;
  }
  if (collation === "codepoint") {
    return CODE_POINT;
  }
  throw new TypeError('collation must be "codeunit" or "codepoint"');
}
