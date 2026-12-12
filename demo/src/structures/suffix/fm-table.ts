/**
 * The FM-index views: the BWT last column with its F column and C[] table, periodic rank
 * checkpoints, the backward search that narrows `[lo, hi)`, and the LF walk that turns a matched
 * row into a text offset.
 *
 * What is READ vs RECONSTRUCTED
 * -----------------------------
 * `FMIndex.bwt()` is the only directory the class exposes: the last column and the primary row.
 * The class stores that column in a Part 26 wavelet tree and keeps the cumulative table and the
 * sampled suffix-array rows private, so the demo recomputes everything else from the last column
 * using the standard FM-index formulas:
 *
 *   C[c]      = number of BWT symbols lexicographically smaller than c  (first-column starts)
 *   rank(c,p) = number of occurrences of c in L[0, p)
 *   LF(row)   = C[L[row]] + rank(L[row], row)
 *
 * The row -> suffix-start column is recovered by sorting the suffixes of `text + terminator`,
 * which is exactly the row order the class builds. Nothing here is invented: every number is
 * either read from `bwt()` or recomputed from it, and `backwardSearch` must agree with the public
 * `count()` / `search()` on the same pattern.
 */
import { displayChar, displayText, terminatorOf } from "./table.ts";
import type { SuffixIndexLike } from "./table.ts";

/* -------------------------------------------------------------------------- */
/* Layout                                                                      */
/* -------------------------------------------------------------------------- */

export interface FmSymbol {
  /** The character this symbol stands for (the terminator is rendered as ␀). */
  char: string;
  /** Occurrence count in the BWT. */
  count: number;
  /** C[symbol]: the first row of the first column that holds this symbol. */
  base: number;
}

export interface FmRow {
  /** BWT row index, also the rank of that suffix. */
  i: number;
  /** F[row]: the first column, i.e. the sorted symbols. */
  first: string;
  /** L[row]: the Burrows–Wheeler last column. */
  last: string;
  /** Where the suffix of this row starts in the text (`n` for the terminator-only suffix). */
  start: number;
  /** True for the suffix that is just the terminator; it has no text offset of its own. */
  terminatorOnly: boolean;
  /** True when this row holds a sampled suffix-array position, i.e. locate stops here. */
  sampled: boolean;
}

export interface FmLayout {
  /** The text with the terminator appended, for display. */
  text: string;
  last: string;
  primaryIndex: number;
  /** Terminator as configured on the instance. */
  terminator: string;
  /** textLength + 1: one row per suffix of the text plus its terminator. */
  length: number;
  rows: FmRow[];
  symbols: FmSymbol[];
  /** min(32, length): the documented distance between sampled suffix-array rows. */
  sampleRate: number;
  /** The BWT column as one display string. */
  circle: string;
}

function charAt(text: string, terminator: string, start: number, offset: number): number {
  const position = start + offset;
  if (position < text.length) return text.charCodeAt(position);
  if (position === text.length) return terminator.charCodeAt(0);
  return -1;
}

/** Compare two suffixes of `text + terminator`; both end at the terminator. */
function compareSuffixes(text: string, terminator: string, left: number, right: number): number {
  for (let offset = 0; ; offset += 1) {
    const a = charAt(text, terminator, left, offset);
    const b = charAt(text, terminator, right, offset);
    if (a !== b) return a - b;
    if (a === -1) return 0;
  }
}

/** Rebuild the BWT's directories from the public `bwt()` column. */
export function fmLayout(index: SuffixIndexLike): FmLayout {
  const { last, primaryIndex } = index.bwt();
  const text = index.text;
  const terminator = terminatorOf(index);
  const length = text.length + 1;

  // Counts and C[] from the last column. Symbols are ordered by code unit, which is F's order.
  const chars = [...last];
  const counts = new Map<string, number>();
  for (const char of chars) counts.set(char, (counts.get(char) ?? 0) + 1);
  const symbols: FmSymbol[] = [...counts.keys()]
    .sort((a, b) => a.charCodeAt(0) - b.charCodeAt(0))
    .map((char) => ({ char, count: counts.get(char) ?? 0, base: 0 }));
  let running = 0;
  for (const symbol of symbols) {
    symbol.base = running;
    running += symbol.count;
  }

  // F column: every symbol repeated by its count, in symbol order.
  const first: string[] = [];
  for (const symbol of symbols) {
    for (let k = 0; k < symbol.count; k += 1) first.push(symbol.char);
  }

  // Row order = the order of the suffixes of text + terminator.
  const order = Array.from({ length }, (_value, start) => start);
  order.sort((a, b) => compareSuffixes(text, terminator, a, b));

  const sampleRate = Math.min(32, length);
  const rows: FmRow[] = order.map((start, i) => ({
    i,
    first: first[i] as string,
    last: chars[i] as string,
    start,
    terminatorOnly: start === text.length,
    sampled: start % sampleRate === 0,
  }));

  return {
    text: displayText(text, terminator),
    last,
    primaryIndex,
    terminator,
    length,
    rows,
    symbols,
    sampleRate,
    circle: `${displayText(text, terminator)}${displayChar(terminator)} → ${displayText(last, terminator)}`,
  };
}

/* -------------------------------------------------------------------------- */
/* rank                                                                        */
/* -------------------------------------------------------------------------- */

/** rank(char, position) = occurrences of `char` in L[0, position). */
export function rank(layout: FmLayout, char: string, position: number): number {
  let total = 0;
  const end = Math.min(position, layout.last.length);
  for (let i = 0; i < end; i += 1) if (layout.last[i] === char) total += 1;
  return total;
}

/** The LF mapping: the row of the suffix that is one character shorter, cyclically. */
export function lf(layout: FmLayout, row: number): number {
  const char = layout.last[row] as string;
  const symbol = layout.symbols.find((candidate) => candidate.char === char);
  const base = symbol?.base ?? 0;
  return base + rank(layout, char, row);
}

/* -------------------------------------------------------------------------- */
/* Backward search                                                             */
/* -------------------------------------------------------------------------- */

export interface BackwardStep {
  step: number;
  /** Pattern character consumed at this step (last character first). */
  char: string;
  lo: number;
  hi: number;
  rankLo: number;
  rankHi: number;
  /** C[char], the first row of that symbol in F. */
  base: number;
  nextLo: number;
  nextHi: number;
  /** True when this step emptied the interval, so the search stops here. */
  dead: boolean;
}

export interface BackwardSearch {
  pattern: string;
  steps: BackwardStep[];
  /** Final half-open suffix-array row interval. */
  lo: number;
  hi: number;
  count: number;
  /** True when the pattern is absent (an interval became empty, or a character is not in the alphabet). */
  absent: boolean;
}

/**
 * Re-run the FM-index backward search: start from the whole row range and, scanning the pattern
 * from right to left, replace `[lo, hi)` with `C[c] + rank(c, [lo, hi))`.
 */
export function backwardSearch(layout: FmLayout, pattern: string): BackwardSearch {
  let lo = 0;
  let hi = layout.length;
  const steps: BackwardStep[] = [];
  let absent = false;
  if (pattern.length === 0) {
    // count("") throws RangeError in the class; the empty interval is only a display stand-in.
    return { pattern, steps, lo: 0, hi: 0, count: 0, absent: true };
  }
  for (let position = pattern.length - 1; position >= 0; position -= 1) {
    const char = pattern[position] as string;
    // The class rejects the terminator outright: it is in the BWT but is not a searchable symbol.
    const symbol =
      char === layout.terminator ? undefined : layout.symbols.find((candidate) => candidate.char === char);
    const rankLo = rank(layout, char, lo);
    const rankHi = rank(layout, char, hi);
    const base = symbol?.base ?? -1;
    const nextLo = base < 0 ? 0 : base + rankLo;
    const nextHi = base < 0 ? 0 : base + rankHi;
    const dead = base < 0 || nextLo >= nextHi;
    steps.push({ step: steps.length + 1, char, lo, hi, rankLo, rankHi, base, nextLo, nextHi, dead });
    lo = nextLo;
    hi = nextHi;
    if (dead) {
      absent = true;
      break;
    }
  }
  return { pattern, steps, lo: absent ? 0 : lo, hi: absent ? 0 : hi, count: absent ? 0 : hi - lo, absent };
}

/* -------------------------------------------------------------------------- */
/* locate                                                                      */
/* -------------------------------------------------------------------------- */

export interface LocateWalk {
  /** BWT row the match starts at. */
  row: number;
  /** Suffix start of that row, read off the reconstructed row order. */
  start: number;
  /** Every row visited by the LF walk, ending at the first sampled row. */
  path: number[];
  /** Number of LF steps taken (locate's cost when the sample rate is longer than the text). */
  steps: number;
  /** (sampledStart + steps) mod length — the same arithmetic `FMIndex.locate` uses. */
  located: number;
  /** The row the walk stopped at, which is sampled. */
  sampledRow: number;
}

/**
 * Walk LF from a matched row until a sampled suffix-array position, which is the locate cost the
 * class pays. Rows are sampled every `min(32, length)` suffixes.
 */
export function locateWalks(layout: FmLayout, lo: number, hi: number, maxWalks = 8): LocateWalk[] {
  const walks: LocateWalk[] = [];
  for (let row = lo; row < hi && walks.length < maxWalks; row += 1) {
    const start = layout.rows[row]?.start ?? 0;
    let current = row;
    let steps = 0;
    const path = [current];
    while (!layout.rows[current]?.sampled && steps <= layout.length) {
      current = lf(layout, current);
      path.push(current);
      steps += 1;
      if (path.length > layout.length + 1) break;
    }
    const sampledStart = layout.rows[current]?.start ?? 0;
    walks.push({
      row,
      start,
      path,
      steps,
      located: (sampledStart + steps) % layout.length,
      sampledRow: current,
    });
  }
  return walks;
}
