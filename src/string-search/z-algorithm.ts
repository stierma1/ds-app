import { MatcherBase } from "./base.ts";
import type { TextView } from "./options.ts";
import type { MatcherOptions } from "./types.ts";
import { zArrayOfSymbols } from "./utilities.ts";

const SENTINEL = -2;

/**
 * Z-algorithm matcher. Each search concatenates the pattern, a sentinel, and
 * the text, then reports every position whose Z value reaches the pattern
 * length. Preprocessing is O(m); a search is O(n + m) time and space.
 */
export class ZMatcher extends MatcherBase {
  private readonly patternZ: Int32Array;

  constructor(pattern: string, options?: MatcherOptions) {
    super(pattern, options);
    this.patternZ = zArrayOfSymbols(this.patternSymbols);
  }

  protected override *rawMatches(
    text: TextView,
    from: number,
  ): IterableIterator<number> {
    const length = this.patternSymbols.length;
    if (from + length > text.length) {
      return;
    }
    const combined = new Int32Array(length + 1 + text.length);
    combined.set(this.patternSymbols, 0);
    combined[length] = SENTINEL;
    for (let index = 0; index < text.length; index++) {
      combined[length + 1 + index] = text.at(index);
    }
    const z = zArrayOfSymbols(combined);
    const offset = length + 1;
    for (let position = from; position + length <= text.length; position++) {
      if ((z[offset + position] as number) >= length) {
        yield position;
      }
    }
  }

  protected override validateTables(): true | string {
    const fresh = zArrayOfSymbols(this.patternSymbols);
    if (fresh.length !== this.patternZ.length) {
      return "pattern Z table length changed";
    }
    for (let index = 0; index < fresh.length; index++) {
      if (fresh[index] !== this.patternZ[index]) {
        return `pattern Z table entry ${index} changed`;
      }
    }
    return true;
  }
}
