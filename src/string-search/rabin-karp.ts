import { MatcherBase } from "./base.ts";
import {
  preparePatternKeys,
  prepareTextKeys,
  resolveMatcherOptions,
} from "./options.ts";
import type { PreparedText } from "./options.ts";
import type { MatcherOptions } from "./types.ts";

const BASE = 257;

function hashSymbols(symbols: Int32Array, length: number): number {
  let hash = 0;
  for (let index = 0; index < length; index++) {
    hash = (Math.imul(hash, BASE) + (symbols[index] as number) + 1) >>> 0;
  }
  return hash;
}

function powerOf(length: number): number {
  let power = 1;
  for (let index = 0; index < length - 1; index++) {
    power = Math.imul(power, BASE) >>> 0;
  }
  return power;
}

function hashKeys(keys: readonly string[], codeOf: (key: string) => number): number {
  let hash = 0;
  for (const key of keys) {
    hash = (Math.imul(hash, BASE) + codeOf(key)) >>> 0;
  }
  return hash;
}

function keysEqual(
  pattern: readonly string[],
  text: readonly string[],
  start: number,
): boolean {
  for (let index = 0; index < pattern.length; index++) {
    if (pattern[index] !== text[start + index]) {
      return false;
    }
  }
  return true;
}

/**
 * Rabin-Karp. A rolling hash of the pattern is compared with every window and
 * each candidate is verified symbol by symbol, so a collision costs time but
 * never correctness. The expected search time is O(n + m) with O(1) extra
 * space; adversarial collisions degrade to O(n·m).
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
    text: PreparedText,
    from: number,
  ): IterableIterator<number> {
    const length = this.patternSymbols.length;
    if (from + length > text.length) {
      return;
    }
    const symbols = text.symbols;
    const power = this.power;
    let hash = 0;
    for (let index = from; index < from + length; index++) {
      hash = (Math.imul(hash, BASE) + (symbols[index] as number) + 1) >>> 0;
    }
    let position = from;
    while (true) {
      if (hash === this.patternHash && this.verify(symbols, position)) {
        yield position;
      }
      if (position + length >= text.length) {
        return;
      }
      const outgoing = (symbols[position] as number) + 1;
      hash = (hash - Math.imul(outgoing, power)) >>> 0;
      hash = (Math.imul(hash, BASE) + (symbols[position + length] as number) + 1) >>> 0;
      position++;
    }
  }

  private verify(symbols: Int32Array, start: number): boolean {
    const pattern = this.patternSymbols;
    for (let index = 0; index < pattern.length; index++) {
      if (pattern[index] !== symbols[start + index]) {
        return false;
      }
    }
    return true;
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
   * O(n + total pattern length) expected: searches many equal-length patterns
   * in one pass over the text. Returns a map from each distinct pattern to its
   * ascending occurrence positions, honouring the same options as an instance.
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
    const textKeys = prepareTextKeys(text, resolved);
    const result = new Map<string, number[]>();
    const groups = new Map<number, Array<{ pattern: string; keys: string[] }>>();

    for (const pattern of patterns) {
      const keys = preparePatternKeys(pattern, resolved);
      if (!result.has(pattern)) {
        result.set(pattern, []);
        const group = groups.get(keys.length);
        if (group === undefined) {
          groups.set(keys.length, [{ pattern, keys }]);
        } else {
          group.push({ pattern, keys });
        }
      }
    }

    const codes = new Map<string, number>();
    const codeOf = (key: string): number => {
      let code = codes.get(key);
      if (code === undefined) {
        code = codes.size + 1;
        codes.set(key, code);
      }
      return code;
    };

    for (const [length, entries] of groups) {
      if (length > textKeys.length) {
        continue;
      }
      const power = length === 0 ? 1 : powerOf(length);
      const buckets = new Map<number, Array<{ pattern: string; keys: string[] }>>();
      for (const entry of entries) {
        const hash = hashKeys(entry.keys, codeOf);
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
        hash = (Math.imul(hash, BASE) + codeOf(textKeys[index] as string)) >>> 0;
      }
      for (let start = 0; start + length <= textKeys.length; start++) {
        const bucket = buckets.get(hash);
        if (bucket !== undefined) {
          for (const entry of bucket) {
            if (!keysEqual(entry.keys, textKeys, start)) {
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
        if (start + length >= textKeys.length) {
          break;
        }
        const outgoing = codeOf(textKeys[start] as string);
        hash = (hash - Math.imul(outgoing, power)) >>> 0;
        hash = (
          Math.imul(hash, BASE) + codeOf(textKeys[start + length] as string)
        ) >>> 0;
      }
    }

    return result;
  }
}
