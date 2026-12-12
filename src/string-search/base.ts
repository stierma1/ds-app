import {
  normalizeFrom,
  preparePattern,
  prepareText,
  resolveMatcherOptions,
} from "./options.ts";
import type {
  PreparedPattern,
  ResolvedMatcherOptions,
  SymbolTable,
  TextView,
} from "./options.ts";
import type { MatcherOptions, PatternMatcher } from "./types.ts";

/**
 * Shared matcher plumbing: option resolution, pattern encoding, lazy text
 * views, `from` validation, and the lazy non-overlapping filter. Subclasses only implement
 * `rawMatches` (all occurrences, ascending) and `validateTables`.
 */
export abstract class MatcherBase implements PatternMatcher {
  readonly pattern: string;
  protected readonly options: ResolvedMatcherOptions;
  protected readonly preparedPattern: PreparedPattern;
  protected readonly patternUnits: readonly string[];
  protected readonly patternSymbols: Int32Array;
  protected readonly symbolIndex: SymbolTable;
  protected readonly alphabetSize: number;

  protected constructor(pattern: string, options?: MatcherOptions) {
    this.pattern = pattern;
    const validated = resolveMatcherOptions(options);
    const prepared = preparePattern(pattern, validated);
    this.options = validated;
    this.preparedPattern = prepared;
    this.patternUnits = prepared.units;
    this.patternSymbols = prepared.symbols;
    this.symbolIndex = prepared.index;
    this.alphabetSize = prepared.alphabetSize;
  }

  /** O(1): number of pattern units (code points in Unicode mode). */
  protected get patternLength(): number {
    return this.patternUnits.length;
  }

  /** First occurrence at or after `from`, or `-1`; stops at the first match. */
  first(text: string, from?: number): number {
    const position = normalizeFrom(from);
    const prepared = this.prepare(text);
    const result = this.rawMatches(prepared, position).next();
    return result.done ? -1 : (result.value as number);
  }

  /** All occurrences in ascending order, at the subclass's search cost. */
  search(text: string, from?: number): number[] {
    return [...this.matches(text, from)];
  }

  /** Number of occurrences `search` would report, without building the array. */
  count(text: string, from?: number): number {
    let total = 0;
    for (const _ of this.matches(text, from)) {
      void _;
      total++;
    }
    return total;
  }

  /**
   * Lazy scan at the subclass's search cost. The iterator stops when the
   * consumer stops; in
   * non-overlapping mode occurrences that start inside the previous match are
   * skipped.
   */
  *matches(text: string, from?: number): IterableIterator<number> {
    const position = normalizeFrom(from);
    const prepared = this.prepare(text);
    let nextAllowed = 0;
    for (const start of this.rawMatches(prepared, position)) {
      if (!this.options.overlapping && start < nextAllowed) {
        continue;
      }
      yield start;
      nextAllowed = start + this.patternLength;
    }
  }

  /** O(m): recomputes the pattern encoding and the algorithm tables. */
  validate(): true | string {
    try {
      const fresh = preparePattern(this.pattern, this.options);
      if (fresh.units.length !== this.patternUnits.length) {
        return "pattern length changed";
      }
      for (let index = 0; index < fresh.units.length; index++) {
        if (fresh.units[index] !== this.patternUnits[index]) {
          return `pattern unit ${index} changed`;
        }
        if (fresh.keys[index] !== this.preparedPattern.keys[index]) {
          return `pattern key ${index} changed`;
        }
        if (fresh.symbols[index] !== this.patternSymbols[index]) {
          return `pattern symbol ${index} changed`;
        }
      }
      if (fresh.alphabetSize !== this.alphabetSize) {
        return "pattern alphabet size changed";
      }
      if (fresh.index.size !== this.symbolIndex.size) {
        return "pattern index size changed";
      }
      for (const [key, symbol] of fresh.index.other) {
        if (this.symbolIndex.other.get(key) !== symbol) {
          return `pattern index entry ${key} changed`;
        }
      }
      for (let code = 0; code < fresh.index.ascii.length; code++) {
        if (fresh.index.ascii[code] !== this.symbolIndex.ascii[code]) {
          return `pattern ASCII index entry ${code} changed`;
        }
      }
    } catch (error) {
      return error instanceof Error ? error.message : String(error);
    }
    return this.validateTables();
  }

  /**
   * O(n) validation scan, O(m) extra space: a lazy symbol view of the text
   * whose read window covers the m + 1 symbols every matcher looks at.
   */
  protected prepare(text: string): TextView {
    return prepareText(
      text,
      this.symbolIndex,
      this.options,
      this.patternLength + 1,
    );
  }

  /** All occurrences, including overlaps, in ascending order. */
  protected abstract rawMatches(
    text: TextView,
    from: number,
  ): IterableIterator<number>;

  /** Recomputes the algorithm's tables and compares them with the stored ones. */
  protected abstract validateTables(): true | string;
}
