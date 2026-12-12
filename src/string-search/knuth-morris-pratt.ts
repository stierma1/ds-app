import { MatcherBase } from "./base.ts";
import type { PreparedText } from "./options.ts";
import type { MatcherOptions } from "./types.ts";
import { failureTable } from "./utilities.ts";

/**
 * Knuth-Morris-Pratt. The failure function lets the scan never back up in the
 * text, so `search` is O(n) worst case and works naturally on streams. The
 * table costs O(m) time and space to build.
 */
export class KnuthMorrisPratt extends MatcherBase {
  private readonly failure: Int32Array;

  constructor(pattern: string, options?: MatcherOptions) {
    super(pattern, options);
    this.failure = failureTable(this.patternSymbols);
  }

  protected override *rawMatches(
    text: PreparedText,
    from: number,
  ): IterableIterator<number> {
    const pattern = this.patternSymbols;
    const length = pattern.length;
    const failure = this.failure;
    const symbols = text.symbols;
    let matched = 0;
    for (let index = from; index < text.length; index++) {
      const symbol = symbols[index] as number;
      while (matched > 0 && pattern[matched] !== symbol) {
        matched = failure[matched - 1] as number;
      }
      if (pattern[matched] === symbol) {
        matched++;
      }
      if (matched === length) {
        yield index - length + 1;
        matched = failure[length - 1] as number;
      }
    }
  }

  protected override validateTables(): true | string {
    const fresh = failureTable(this.patternSymbols);
    if (fresh.length !== this.failure.length) {
      return "failure table length changed";
    }
    for (let index = 0; index < fresh.length; index++) {
      if (fresh[index] !== this.failure[index]) {
        return `failure table entry ${index} changed`;
      }
    }
    return true;
  }
}
