import { MatcherBase } from "./base.ts";
import { normalizeFrom } from "./options.ts";
import type { TextView } from "./options.ts";
import type { MatcherOptions } from "./types.ts";

function wordCount(length: number): number {
  return Math.ceil(length / 32);
}

function buildMasks(
  pattern: Int32Array,
  alphabetSize: number,
  words: number,
): Uint32Array[] {
  const masks: Uint32Array[] = new Array(alphabetSize);
  for (let symbol = 0; symbol < alphabetSize; symbol++) {
    const mask = new Uint32Array(words);
    mask.fill(0xffff_ffff);
    masks[symbol] = mask;
  }
  for (let index = 0; index < pattern.length; index++) {
    const mask = masks[pattern[index] as number] as Uint32Array;
    mask[index >>> 5] &= ~(1 << (index & 31));
  }
  return masks;
}

/**
 * Bit-parallel Shift-Or. Bit `i` of the state records whether the pattern
 * prefix of length `i + 1` can end at the current text position. One word
 * covers 32 pattern positions, so longer patterns use `ceil(m/32)` words.
 * The scan is O(n·ceil(m/32)) in the worst case and needs
 * O(σ·ceil(m/32)) words of table space.
 */
export class ShiftOr extends MatcherBase {
  private readonly masks: Uint32Array[];
  private readonly allOnes: Uint32Array;
  private readonly words: number;
  private readonly matchBit: number;

  constructor(pattern: string, options?: MatcherOptions) {
    super(pattern, options);
    this.words = wordCount(this.patternSymbols.length);
    this.masks = buildMasks(this.patternSymbols, this.alphabetSize, this.words);
    this.allOnes = new Uint32Array(this.words);
    this.allOnes.fill(0xffff_ffff);
    this.matchBit = (1 << ((this.patternSymbols.length - 1) & 31)) >>> 0;
  }

  protected override *rawMatches(
    text: TextView,
    from: number,
  ): IterableIterator<number> {
    const words = this.words;
    const length = this.patternSymbols.length;
    const state = new Uint32Array(words);
    state.fill(0xffff_ffff);
    for (let position = from; position < text.length; position++) {
      const symbol = text.at(position);
      const mask = symbol >= 0 ? (this.masks[symbol] as Uint32Array) : this.allOnes;
      let carry = 0;
      for (let word = 0; word < words; word++) {
        const current = state[word] as number;
        const shifted = ((current << 1) | carry) >>> 0;
        state[word] = (shifted | (mask[word] as number)) >>> 0;
        carry = current >>> 31;
      }
      if (((state[words - 1] as number) & this.matchBit) === 0) {
        yield position - length + 1;
      }
    }
  }

  /**
   * O((n - from)·m) time and O(m) space: approximate matching with at most `k`
   * insertions, deletions, or substitutions. Returns the start of the leftmost
   * alignment ending at each position whose edit distance is at most `k`,
   * deduplicated and sorted ascending.
   */
  approximate(text: string, k: number, from?: number): number[] {
    if (typeof k !== "number" || !Number.isInteger(k)) {
      throw new TypeError("k must be an integer");
    }
    if (k < 0) {
      throw new RangeError("k must not be negative");
    }
    const start = normalizeFrom(from);
    const prepared = this.prepare(text);
    const length = this.patternSymbols.length;
    if (start > prepared.length) {
      return [];
    }
    const pattern = this.patternSymbols;
    let previousCost = new Int32Array(length + 1);
    let previousStart = new Int32Array(length + 1);
    for (let index = 0; index <= length; index++) {
      previousCost[index] = index;
      previousStart[index] = start;
    }
    const matches: number[] = [];
    const seen = new Set<number>();
    for (let position = start + 1; position <= prepared.length; position++) {
      const currentCost = new Int32Array(length + 1);
      const currentStart = new Int32Array(length + 1);
      currentCost[0] = 0;
      currentStart[0] = position;
      const symbol = prepared.at(position - 1);
      for (let index = 1; index <= length; index++) {
        let cost =
          (previousCost[index - 1] as number) +
          (pattern[index - 1] === symbol ? 0 : 1);
        let startPosition = previousStart[index - 1] as number;

        const deletion = (previousCost[index] as number) + 1;
        const deletionStart = previousStart[index] as number;
        if (deletion < cost || (deletion === cost && deletionStart < startPosition)) {
          cost = deletion;
          startPosition = deletionStart;
        }

        const insertion = (currentCost[index - 1] as number) + 1;
        const insertionStart = currentStart[index - 1] as number;
        if (insertion < cost || (insertion === cost && insertionStart < startPosition)) {
          cost = insertion;
          startPosition = insertionStart;
        }

        currentCost[index] = cost;
        currentStart[index] = startPosition;
      }
      if ((currentCost[length] as number) <= k) {
        const found = currentStart[length] as number;
        if (!seen.has(found)) {
          seen.add(found);
          matches.push(found);
        }
      }
      previousCost = currentCost;
      previousStart = currentStart;
    }
    matches.sort((left, right) => left - right);
    return matches;
  }

  /** O(n·m): static convenience for an ad-hoc pattern. */
  static approximate(
    pattern: string,
    text: string,
    k: number,
    options?: MatcherOptions,
  ): number[] {
    return new ShiftOr(pattern, options).approximate(text, k);
  }

  protected override validateTables(): true | string {
    const length = this.patternSymbols.length;
    if (this.words !== wordCount(length)) {
      return "shift-or word count changed";
    }
    if (this.matchBit !== (1 << ((length - 1) & 31)) >>> 0) {
      return "shift-or match bit changed";
    }
    if (
      this.allOnes.length !== this.words ||
      this.allOnes.some((word) => word !== 0xffff_ffff)
    ) {
      return "shift-or all-ones mask changed";
    }
    const fresh = buildMasks(
      this.patternSymbols,
      this.alphabetSize,
      this.words,
    );
    if (fresh.length !== this.masks.length) {
      return "shift-or mask count changed";
    }
    for (let symbol = 0; symbol < fresh.length; symbol++) {
      const left = fresh[symbol] as Uint32Array;
      const right = this.masks[symbol] as Uint32Array;
      if (left.length !== right.length) {
        return `shift-or mask ${symbol} width changed`;
      }
      for (let word = 0; word < left.length; word++) {
        if (left[word] !== right[word]) {
          return `shift-or mask ${symbol} word ${word} changed`;
        }
      }
    }
    return true;
  }
}
