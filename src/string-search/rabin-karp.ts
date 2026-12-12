import { MatcherBase } from "./base.ts";
import {
  preparePattern,
  prepareText,
  resolveMatcherOptions,
  SymbolTable,
} from "./options.ts";
import type { TextView } from "./options.ts";
import type { MatcherOptions } from "./types.ts";

const BASE = 257;

/** O(m): polynomial hash mod 2^32 of `symbols + 1` (exact via `Math.imul`). */
function hashSymbols(symbols: Int32Array, length: number): number {
  let hash = 0;
  for (let index = 0; index < length; index++) {
    hash = (Math.imul(hash, BASE) + (symbols[index] as number) + 1) >>> 0;
  }
  return hash;
}

/** O(m): BASE^(length - 1) mod 2^32. */
function powerOf(length: number): number {
  let power = 1;
  for (let index = 0; index < length - 1; index++) {
    power = Math.imul(power, BASE) >>> 0;
  }
  return power;
}

/** O(m): compares the pattern with the text window starting at `start`. */
function windowEquals(pattern: Int32Array, text: TextView, start: number): boolean {
  for (let index = 0; index < pattern.length; index++) {
    if (pattern[index] !== text.at(start + index)) {
      return false;
    }
  }
  return true;
}

/**
 * Rabin-Karp. A rolling hash of the pattern is compared with every window and
 * each candidate is verified symbol by symbol, so a collision costs time but
 * never correctness. The expected search time is O(n + m) with O(1) extra
 * space; adversarial collisions or many overlapping matches cost O(n·m)
 * because every hash hit is verified.
 */
export class RabinKarp extends MatcherBase {
  private readonly patternHash: number;
  private readonly power: number;

  constructor(pattern: string, options?: MatcherOptions) {
    super(pattern, options);
    this.patternHash = hashSymbols(this.patternSymbols, this.patternSymbols.length);
    this.power = powerOf(this.patternSymbols.length);
  }

  protected override *rawMatches(
    text: TextView,
    from: number,
  ): IterableIterator<number> {
    const length = this.patternSymbols.length;
    if (from + length > text.length) {
      return;
    }
    const power = this.power;
    let hash = 0;
    for (let index = from; index < from + length; index++) {
      hash = (Math.imul(hash, BASE) + text.at(index) + 1) >>> 0;
    }
    let position = from;
    while (true) {
      if (hash === this.patternHash && windowEquals(this.patternSymbols, text, position)) {
        yield position;
      }
      if (position + length >= text.length) {
        return;
      }
      const outgoing = text.at(position) + 1;
      hash = (hash - Math.imul(outgoing, power)) >>> 0;
      hash = (Math.imul(hash, BASE) + text.at(position + length) + 1) >>> 0;
      position++;
    }
  }

  protected override validateTables(): true | string {
    const hash = hashSymbols(this.patternSymbols, this.patternSymbols.length);
    if (hash !== this.patternHash) {
      return "pattern hash changed";
    }
    const power = powerOf(this.patternSymbols.length);
    if (power !== this.power) {
      return "rolling-hash power changed";
    }
    return true;
  }

  /**
   * O(n·P + Σm) expected, O(Σm) extra space: searches many patterns with one
   * pass over the text per distinct pattern length `P`. Returns a map from
   * each distinct pattern to its ascending occurrence positions, honouring the
   * same options as an instance.
   */
  static multi(
    text: string,
    patterns: readonly string[],
    options?: MatcherOptions,
  ): Map<string, number[]> {
    if (!Array.isArray(patterns)) {
      throw new TypeError("patterns must be an array");
    }
    const resolved = resolveMatcherOptions(options);
    const table = new SymbolTable(resolved.caseSensitive);
    const result = new Map<string, number[]>();
    const groups = new Map<number, Array<{ pattern: string; symbols: Int32Array }>>();

    for (const pattern of patterns) {
      const prepared = preparePattern(pattern, resolved, table);
      if (!result.has(pattern)) {
        result.set(pattern, []);
        const entry = { pattern, symbols: prepared.symbols };
        const group = groups.get(prepared.symbols.length);
        if (group === undefined) {
          groups.set(prepared.symbols.length, [entry]);
        } else {
          group.push(entry);
        }
      }
    }
    // Validate the text even when there are no patterns.
    prepareText(text, table, resolved, 1);

    for (const [length, entries] of groups) {
      const view = prepareText(text, table, resolved, length + 1);
      if (length > view.length) {
        continue;
      }
      const power = powerOf(length);
      const buckets = new Map<number, Array<{ pattern: string; symbols: Int32Array }>>();
      for (const entry of entries) {
        const hash = hashSymbols(entry.symbols, length);
        const bucket = buckets.get(hash);
        if (bucket === undefined) {
          buckets.set(hash, [entry]);
        } else {
          bucket.push(entry);
        }
      }

      const lastEnd = new Map<string, number>();
      let hash = 0;
      for (let index = 0; index < length; index++) {
        hash = (Math.imul(hash, BASE) + view.at(index) + 1) >>> 0;
      }
      for (let start = 0; start + length <= view.length; start++) {
        const bucket = buckets.get(hash);
        if (bucket !== undefined) {
          for (const entry of bucket) {
            if (!windowEquals(entry.symbols, view, start)) {
              continue;
            }
            const previous = lastEnd.get(entry.pattern) ?? 0;
            if (!resolved.overlapping && start < previous) {
              continue;
            }
            (result.get(entry.pattern) as number[]).push(start);
            lastEnd.set(entry.pattern, start + length);
          }
        }
        if (start + length >= view.length) {
          break;
        }
        const outgoing = view.at(start) + 1;
        hash = (hash - Math.imul(outgoing, power)) >>> 0;
        hash = (Math.imul(hash, BASE) + view.at(start + length) + 1) >>> 0;
      }
    }

    return result;
  }
}
