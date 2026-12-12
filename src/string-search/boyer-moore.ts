import { MatcherBase } from "./base.ts";
import type { TextView } from "./options.ts";
import type { MatcherOptions } from "./types.ts";

/** O(m + σ): rightmost occurrence of each pattern symbol. */
function badCharacterTable(pattern: Int32Array, size: number): Int32Array {
  const table = new Int32Array(size);
  table.fill(-1);
  for (let index = 0; index < pattern.length; index++) {
    table[pattern[index] as number] = index;
  }
  return table;
}

/**
 * O(m): strong good-suffix shifts. `shift[0]` is the period used after a full
 * match; `shift[j + 1]` is the shift when the mismatch is at pattern index `j`.
 */
function goodSuffixTable(pattern: Int32Array): Int32Array {
  const length = pattern.length;
  const shift = new Int32Array(length + 1);
  const border = new Int32Array(length + 1);
  let index = length;
  let cursor = length + 1;
  border[index] = cursor;
  while (index > 0) {
    while (cursor <= length && pattern[index - 1] !== pattern[cursor - 1]) {
      if (shift[cursor] === 0) {
        shift[cursor] = cursor - index;
      }
      cursor = border[cursor] as number;
    }
    index--;
    cursor--;
    border[index] = cursor;
  }
  cursor = border[0] as number;
  for (index = 0; index <= length; index++) {
    if (shift[index] === 0) {
      shift[index] = cursor;
    }
    if (index === cursor) {
      cursor = border[cursor] as number;
    }
  }
  return shift;
}

/** O(m + σ): Horspool shift table, keyed by the last window character. */
function horspoolTable(pattern: Int32Array, size: number): Int32Array {
  const length = pattern.length;
  const table = new Int32Array(size);
  table.fill(length);
  for (let index = 0; index < length - 1; index++) {
    table[pattern[index] as number] = length - 1 - index;
  }
  return table;
}

/** O(m + σ): Sunday quick-search table, keyed by the character after the window. */
function sundayTable(pattern: Int32Array, size: number): Int32Array {
  const length = pattern.length;
  const table = new Int32Array(size);
  table.fill(length + 1);
  for (let index = 0; index < length; index++) {
    table[pattern[index] as number] = length - index;
  }
  return table;
}

function equalTable(left: Int32Array, right: Int32Array, name: string): true | string {
  if (left.length !== right.length) {
    return `${name} length changed`;
  }
  for (let index = 0; index < left.length; index++) {
    if (left[index] !== right[index]) {
      return `${name} entry ${index} changed`;
    }
  }
  return true;
}

/**
 * Boyer-Moore with the bad-character and strong good-suffix rules plus Galil's
 * rule. The scan reads the window right to left and can skip whole blocks on
 * natural-language text. Galil's rule skips the prefix already known to match
 * after a full match, so reporting every occurrence is O(n + m) worst case;
 * the average case is sublinear and often O(n/m).
 */
export class BoyerMoore extends MatcherBase {
  private readonly badCharacter: Int32Array;
  private readonly goodSuffix: Int32Array;

  constructor(pattern: string, options?: MatcherOptions) {
    super(pattern, options);
    this.badCharacter = badCharacterTable(this.patternSymbols, this.alphabetSize);
    this.goodSuffix = goodSuffixTable(this.patternSymbols);
  }

  protected override *rawMatches(
    text: TextView,
    from: number,
  ): IterableIterator<number> {
    const pattern = this.patternSymbols;
    const length = pattern.length;
    const badCharacter = this.badCharacter;
    const goodSuffix = this.goodSuffix;
    const matchShift = goodSuffix[0] as number;
    // Galil's rule: after a full match the window moves by the period, so its
    // first `length - matchShift` symbols are already known to match.
    const knownAfterMatch = length - matchShift;
    let known = 0;
    let position = from;
    while (position + length <= text.length) {
      let index = length - 1;
      while (index >= known && pattern[index] === text.at(position + index)) {
        index--;
      }
      if (index < known) {
        yield position;
        position += matchShift;
        known = knownAfterMatch;
        continue;
      }
      known = 0;
      const symbol = text.at(position + index);
      const last = symbol >= 0 ? (badCharacter[symbol] as number) : -1;
      const badShift = index - last > 1 ? index - last : 1;
      const suffixShift = goodSuffix[index + 1] as number;
      position += badShift > suffixShift ? badShift : suffixShift;
    }
  }

  protected override validateTables(): true | string {
    const bad = equalTable(
      badCharacterTable(this.patternSymbols, this.alphabetSize),
      this.badCharacter,
      "bad-character table",
    );
    if (bad !== true) {
      return bad;
    }
    return equalTable(
      goodSuffixTable(this.patternSymbols),
      this.goodSuffix,
      "good-suffix table",
    );
  }
}

/**
 * Boyer-Moore-Horspool. It keeps only the bad-character table, using the last
 * window character to choose the next alignment. It is usually the fastest
 * practical matcher for natural-language text but O(n·m) in the worst case.
 */
export class BoyerMooreHorspool extends MatcherBase {
  private readonly shifts: Int32Array;

  constructor(pattern: string, options?: MatcherOptions) {
    super(pattern, options);
    this.shifts = horspoolTable(this.patternSymbols, this.alphabetSize);
  }

  protected override *rawMatches(
    text: TextView,
    from: number,
  ): IterableIterator<number> {
    const pattern = this.patternSymbols;
    const length = pattern.length;
    const shifts = this.shifts;
    let position = from;
    while (position + length <= text.length) {
      let index = length - 1;
      while (index >= 0 && pattern[index] === text.at(position + index)) {
        index--;
      }
      if (index < 0) {
        yield position;
      }
      const symbol = text.at(position + length - 1);
      position += symbol >= 0 ? (shifts[symbol] as number) : length;
    }
  }

  protected override validateTables(): true | string {
    return equalTable(
      horspoolTable(this.patternSymbols, this.alphabetSize),
      this.shifts,
      "horspool shift table",
    );
  }
}

/**
 * Sunday's quick search. It inspects the character just after the current
 * window, which makes it easy to implement and fast in practice; the worst case
 * remains O(n·m).
 */
export class Sunday extends MatcherBase {
  private readonly shifts: Int32Array;

  constructor(pattern: string, options?: MatcherOptions) {
    super(pattern, options);
    this.shifts = sundayTable(this.patternSymbols, this.alphabetSize);
  }

  protected override *rawMatches(
    text: TextView,
    from: number,
  ): IterableIterator<number> {
    const pattern = this.patternSymbols;
    const length = pattern.length;
    const shifts = this.shifts;
    let position = from;
    while (position + length <= text.length) {
      let index = length - 1;
      while (index >= 0 && pattern[index] === text.at(position + index)) {
        index--;
      }
      if (index < 0) {
        yield position;
      }
      const nextIndex = position + length;
      if (nextIndex >= text.length) {
        break;
      }
      const symbol = text.at(nextIndex);
      position += symbol >= 0 ? (shifts[symbol] as number) : length + 1;
    }
  }

  protected override validateTables(): true | string {
    return equalTable(
      sundayTable(this.patternSymbols, this.alphabetSize),
      this.shifts,
      "sunday shift table",
    );
  }
}
