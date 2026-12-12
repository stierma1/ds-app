import { MatcherBase } from "./base.ts";
import type { TextView } from "./options.ts";
import type { MatcherOptions } from "./types.ts";

interface TwoWayTables {
  readonly critPos: number;
  readonly critPosBack: number;
  readonly period: number;
  readonly longPeriod: boolean;
}

function maximalSuffix(
  pattern: Int32Array,
  greater: boolean,
): [number, number] {
  const length = pattern.length;
  let left = 0;
  let right = 1;
  let offset = 0;
  let period = 1;
  while (right + offset < length) {
    const a = pattern[right + offset] as number;
    const b = pattern[left + offset] as number;
    if ((a < b && !greater) || (a > b && greater)) {
      right += offset + 1;
      offset = 0;
      period = right - left;
    } else if (a === b) {
      if (offset + 1 === period) {
        right += offset + 1;
        offset = 0;
      } else {
        offset += 1;
      }
    } else {
      left = right;
      right += 1;
      offset = 0;
      period = 1;
    }
  }
  return [left, period];
}

function reverseMaximalSuffix(
  pattern: Int32Array,
  knownPeriod: number,
  greater: boolean,
): number {
  const length = pattern.length;
  let left = 0;
  let right = 1;
  let offset = 0;
  let period = 1;
  while (right + offset < length) {
    const a = pattern[length - (1 + right + offset)] as number;
    const b = pattern[length - (1 + left + offset)] as number;
    if ((a < b && !greater) || (a > b && greater)) {
      right += offset + 1;
      offset = 0;
      period = right - left;
    } else if (a === b) {
      if (offset + 1 === period) {
        right += offset + 1;
        offset = 0;
      } else {
        offset += 1;
      }
    } else {
      left = right;
      right += 1;
      offset = 0;
      period = 1;
    }
    if (period === knownPeriod) {
      break;
    }
  }
  return left;
}

function rangesEqual(
  pattern: Int32Array,
  leftStart: number,
  leftLength: number,
  rightStart: number,
): boolean {
  if (rightStart + leftLength > pattern.length) {
    return false;
  }
  for (let index = 0; index < leftLength; index++) {
    if (pattern[leftStart + index] !== pattern[rightStart + index]) {
      return false;
    }
  }
  return true;
}

function computeTables(pattern: Int32Array): TwoWayTables {
  const length = pattern.length;
  const [criticalFalse, periodFalse] = maximalSuffix(pattern, false);
  const [criticalTrue, periodTrue] = maximalSuffix(pattern, true);
  const useFalse = criticalFalse > criticalTrue;
  const critPos = useFalse ? criticalFalse : criticalTrue;
  let period = useFalse ? periodFalse : periodTrue;

  if (rangesEqual(pattern, 0, critPos, period)) {
    const critPosBack =
      length -
      Math.max(
        reverseMaximalSuffix(pattern, period, false),
        reverseMaximalSuffix(pattern, period, true),
      );
    return { critPos, critPosBack, period, longPeriod: false };
  }

  period = Math.max(critPos, length - critPos) + 1;
  return { critPos, critPosBack: critPos, period, longPeriod: true };
}

/**
 * Crochemore-Perrin Two-Way matching. A critical factorization splits the
 * pattern into two halves: the right half is checked left to right, then the
 * left half right to left. The shifts follow from the local period, giving O(n)
 * search time with O(1) extra space beyond the pattern.
 */
export class TwoWay extends MatcherBase {
  private readonly critPos: number;
  private readonly critPosBack: number;
  private readonly period: number;
  private readonly longPeriod: boolean;

  constructor(pattern: string, options?: MatcherOptions) {
    super(pattern, options);
    const tables = computeTables(this.patternSymbols);
    this.critPos = tables.critPos;
    this.critPosBack = tables.critPosBack;
    this.period = tables.period;
    this.longPeriod = tables.longPeriod;
  }

  protected override *rawMatches(
    text: TextView,
    from: number,
  ): IterableIterator<number> {
    const pattern = this.patternSymbols;
    const length = pattern.length;
    const critPos = this.critPos;
    const period = this.period;
    const longPeriod = this.longPeriod;
    let position = from;
    let memory = 0;
    while (position + length <= text.length) {
      let index = longPeriod ? critPos : Math.max(critPos, memory);
      let failed = false;
      for (; index < length; index++) {
        if (pattern[index] !== text.at(position + index)) {
          position += index - critPos + 1;
          if (!longPeriod) {
            memory = 0;
          }
          failed = true;
          break;
        }
      }
      if (failed) {
        continue;
      }

      const leftStart = longPeriod ? 0 : memory;
      for (index = critPos - 1; index >= leftStart; index--) {
        if (pattern[index] !== text.at(position + index)) {
          position += period;
          if (!longPeriod) {
            memory = length - period;
          }
          failed = true;
          break;
        }
      }
      if (failed) {
        continue;
      }

      yield position;
      position += period;
      if (!longPeriod) {
        // The shifted window's first m - p symbols are the matched suffix.
        memory = length - period;
      }
    }
  }

  protected override validateTables(): true | string {
    const fresh = computeTables(this.patternSymbols);
    if (fresh.critPos !== this.critPos) {
      return "critical position changed";
    }
    if (fresh.critPosBack !== this.critPosBack) {
      return "reverse critical position changed";
    }
    if (fresh.period !== this.period) {
      return "two-way period changed";
    }
    if (fresh.longPeriod !== this.longPeriod) {
      return "two-way period class changed";
    }
    return true;
  }
}
