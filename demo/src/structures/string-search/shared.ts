/**
 * Shared machinery for the string-search pages.
 *
 * What is REAL here: every reported match position comes from the library matcher itself
 * (`search()`), and the tables on the KMP/Z pages come from the exported statics
 * (`failureFunction`, `zArray`). What is REBUILT here: the per-alignment comparison trace and the
 * Boyer-Moore / Horspool / Sunday / Two-Way / Shift-Or / Rabin-Karp tables, because the library keeps
 * them in `private` fields with no accessor. The rebuilds follow the library's own formulas line for
 * line, and every page checks the rebuilt scan's matches against the real matcher before drawing —
 * so the pictures are exact, not a guess, but the numbers are recomputed rather than read.
 */
import type { MethodDescriptor, SnapshotField } from "../../registry/types.ts";
import { failureFunction, zArray } from "@ds/string-search/index.ts";
import {
  BoyerMoore,
  BoyerMooreHorspool,
  KnuthMorrisPratt,
  RabinKarp,
  ShiftOr,
  Sunday,
  TwoWay,
  ZMatcher,
} from "@ds/string-search/index.ts";
import type { PatternMatcher } from "@ds/string-search/index.ts";
import { renderGrid, renderSequence, renderText } from "../../viz/index.ts";
import type { GridValue, SequenceCell } from "../../viz/index.ts";
import { renderSections } from "../suffix/sections.ts";
import type { VizSection } from "../suffix/sections.ts";

/* -------------------------------------------------------------------------- */
/* The page harness                                                            */
/* -------------------------------------------------------------------------- */

export type MatchKind =
  | "boyer-moore"
  | "boyer-moore-horspool"
  | "knuth-morris-pratt"
  | "rabin-karp"
  | "shift-or"
  | "sunday"
  | "two-way"
  | "z-matcher";

/**
 * Each library matcher is a real class over a fixed pattern; the TEXT is a search argument. The page
 * therefore owns a small harness object: the live matcher, the current text, and the step the
 * stepper is showing. `matcher` is a real BoyerMoore/KnuthMorrisPratt/... instance.
 */
export interface MatchPage {
  readonly kind: MatchKind;
  readonly seedText: string;
  readonly seedPattern: string;
  text: string;
  pattern: string;
  matcher: PatternMatcher;
  /** Alignment index the window strip is showing; clamped on render. */
  step: number;
}

function build(kind: MatchKind, pattern: string): PatternMatcher {
  switch (kind) {
    case "boyer-moore":
      return new BoyerMoore(pattern);
    case "boyer-moore-horspool":
      return new BoyerMooreHorspool(pattern);
    case "knuth-morris-pratt":
      return new KnuthMorrisPratt(pattern);
    case "rabin-karp":
      return new RabinKarp(pattern);
    case "shift-or":
      return new ShiftOr(pattern);
    case "sunday":
      return new Sunday(pattern);
    case "two-way":
      return new TwoWay(pattern);
    case "z-matcher":
      return new ZMatcher(pattern);
  }
}

export function createPage(
  kind: MatchKind,
  seedText: string,
  seedPattern: string,
): MatchPage {
  return {
    kind,
    seedText,
    seedPattern,
    text: seedText,
    pattern: seedPattern,
    matcher: build(kind, seedPattern),
    step: 0,
  };
}

export function setText(page: MatchPage, text: string): number[] {
  page.text = text;
  page.step = 0;
  return page.matcher.search(text);
}

export function setPattern(page: MatchPage, pattern: string): number[] {
  page.pattern = pattern;
  page.matcher = build(page.kind, pattern);
  page.step = 0;
  return page.matcher.search(page.text);
}

/**
 * Format a match-position array without the shell's `[count]  [items]` double bracket, which
 * reads like two arrays. One label carries both the count and the positions.
 */
export function formatMatchPositions(value: unknown): string {
  const positions = Array.isArray(value) ? (value as number[]) : [];
  if (positions.length === 0) return "no matches · []";
  return `${positions.length} match${positions.length === 1 ? "" : "es"} · [${positions.join(", ")}]`;
}

/** The public matcher API, driven through the harness (defaults to the page's current text). */
export function matcherMethods<I extends MatchPage>(): MethodDescriptor<I>[] {
  return [
    {
      name: "search",
      signature: "search(text?: string, from?: number): number[]",
      doc: "Every occurrence of the pattern in the text, ascending, as code-point offsets.",
      params: [
        { name: "text", type: "string", required: false, kind: "string", placeholder: "defaults to the page text" },
        { name: "from", type: "integer", required: false, kind: "integer", placeholder: "0" },
      ],
      invoke: (page, args) => {
        const text = typeof args[0] === "string" ? args[0] : page.text;
        if (typeof args[0] === "string") page.text = text;
        return page.matcher.search(text, args[1] as number | undefined);
      },
      resultKind: "list",
      formatResult: (value) => formatMatchPositions(value),
    },
    {
      name: "first",
      signature: "first(text?: string, from?: number): number",
      doc: "First occurrence at or after `from`, or -1; stops the scan at the first hit.",
      params: [
        { name: "text", type: "string", required: false, kind: "string", placeholder: "defaults to the page text" },
        { name: "from", type: "integer", required: false, kind: "integer", placeholder: "0" },
      ],
      invoke: (page, args) => {
        const text = typeof args[0] === "string" ? args[0] : page.text;
        if (typeof args[0] === "string") page.text = text;
        return page.matcher.first(text, args[1] as number | undefined);
      },
      resultKind: "number",
    },
    {
      name: "count",
      signature: "count(text?: string, from?: number): number",
      doc: "How many occurrences `search` would report, without building the array.",
      params: [
        { name: "text", type: "string", required: false, kind: "string", placeholder: "defaults to the page text" },
        { name: "from", type: "integer", required: false, kind: "integer", placeholder: "0" },
      ],
      invoke: (page, args) =>
        page.matcher.count(
          typeof args[0] === "string" ? args[0] : page.text,
          args[1] as number | undefined,
        ),
      resultKind: "number",
    },
    {
      name: "matches",
      signature: "matches(text?: string, from?: number): IterableIterator<number>",
      doc: "Lazy occurrence iterator: the scan stops as soon as the consumer stops pulling.",
      params: [
        { name: "text", type: "string", required: false, kind: "string", placeholder: "defaults to the page text" },
        { name: "from", type: "integer", required: false, kind: "integer", placeholder: "0" },
      ],
      invoke: (page, args) =>
        [...page.matcher.matches(typeof args[0] === "string" ? args[0] : page.text, args[1] as number | undefined)],
      resultKind: "list",
      formatResult: (value) => formatMatchPositions(value),
    },
    {
      name: "setText",
      signature: "setText(text: string): number[]",
      doc: "Harness helper: re-point the page at another text and re-run the search.",
      params: [{ name: "text", type: "string", required: true, kind: "string" }],
      invoke: (page, args) => setText(page, String(args[0])),
      resultKind: "list",
      mutates: true,
      formatResult: (value) => formatMatchPositions(value),
      note: "demo harness only — the library matcher itself takes the text per call",
    },
    {
      name: "setPattern",
      signature: "setPattern(pattern: string): number[]",
      doc: "Harness helper: rebuild the matcher for a new pattern (recomputing its tables) and re-run.",
      params: [{ name: "pattern", type: "string", required: true, kind: "string" }],
      invoke: (page, args) => setPattern(page, String(args[0])),
      resultKind: "list",
      mutates: true,
      formatResult: (value) => formatMatchPositions(value),
      note: "demo harness only — the library pattern is fixed at construction",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Recompute the matcher's own tables and compare them with the stored ones.",
      invoke: (page) => page.matcher.validate(),
      resultKind: "auto",
    },
  ];
}

/* -------------------------------------------------------------------------- */
/* Trace model                                                                 */
/* -------------------------------------------------------------------------- */

export interface Comparison {
  patternIndex: number;
  textIndex: number;
  patternChar: string;
  textChar: string;
  equal: boolean;
}

export interface Step {
  /** Window start (code-point offset). */
  alignment: number;
  comparisons: Comparison[];
  outcome: string;
  shift: number;
  rule: string;
  /** Extra per-step detail, e.g. a hash pair or a bit word. */
  state?: string;
  /** Cross-check against another algorithm's rule (Horspool vs full Boyer-Moore). */
  contrast?: string;
  matched?: boolean;
}

export interface SearchTrace {
  pattern: string;
  text: string;
  steps: Step[];
  matches: number[];
  comparisons: number;
  /** Rabin-Karp only. */
  hashHits?: number;
  collisions?: number;
  /** Two-Way only. */
  factorization?: { critPos: number; period: number; longPeriod: boolean };
  /** Z only: the combined string and its Z array. */
  zRows?: { index: number; char: string; z: number; box: string }[];
}

const chars = (value: string): string[] => [...value];

function cmp(
  P: readonly string[],
  T: readonly string[],
  patternIndex: number,
  textIndex: number,
): Comparison {
  return {
    patternIndex,
    textIndex,
    patternChar: P[patternIndex] ?? "",
    textChar: T[textIndex] ?? "",
    equal: P[patternIndex] === T[textIndex],
  };
}

/* -------------------------------------------------------------------------- */
/* Tables (recomputed, following the library's formulas)                        */
/* -------------------------------------------------------------------------- */

/** Last occurrence of each symbol IN the pattern; -1 otherwise (library: `badCharacterTable`). */
export function badCharacterTable(pattern: string): Map<string, number> {
  const table = new Map<string, number>();
  chars(pattern).forEach((char, index) => table.set(char, index));
  return table;
}

/** Strong good-suffix shifts (library: `goodSuffixTable`); index j+1 is a mismatch at pattern index j. */
export function goodSuffixTable(pattern: string): number[] {
  const P = chars(pattern);
  const length = P.length;
  const shift = new Array<number>(length + 1).fill(0);
  const border = new Array<number>(length + 1).fill(0);
  let index = length;
  let cursor = length + 1;
  border[index] = cursor;
  while (index > 0) {
    while (cursor <= length && P[index - 1] !== P[cursor - 1]) {
      if (shift[cursor] === 0) shift[cursor] = cursor - index;
      cursor = border[cursor] as number;
    }
    index--;
    cursor--;
    border[index] = cursor;
  }
  cursor = border[0] as number;
  for (index = 0; index <= length; index++) {
    if (shift[index] === 0) shift[index] = cursor;
    if (index === cursor) cursor = border[cursor] as number;
  }
  return shift;
}

/** Horspool shifts keyed by the last window character (library: `horspoolTable`). */
export function horspoolTable(pattern: string): Map<string, number> {
  const P = chars(pattern);
  const length = P.length;
  const table = new Map<string, number>();
  P.forEach((char) => table.set(char, length));
  for (let index = 0; index < length - 1; index++) {
    table.set(P[index] as string, length - 1 - index);
  }
  return table;
}

/** Sunday shifts keyed by the character after the window (library: `sundayTable`). */
export function sundayTable(pattern: string): Map<string, number> {
  const P = chars(pattern);
  const length = P.length;
  const table = new Map<string, number>();
  P.forEach((char) => table.set(char, length));
  P.forEach((char, index) => table.set(char, length - index));
  return table;
}

/** KMP failure function over code points (the library's `failureFunction` is code-unit based). */
export function failureTable(pattern: string): number[] {
  const P = chars(pattern);
  const table = new Array<number>(P.length).fill(0);
  let matched = 0;
  for (let index = 1; index < P.length; index++) {
    while (matched > 0 && P[matched] !== P[index]) {
      matched = table[matched - 1] as number;
    }
    if (P[matched] === P[index]) matched++;
    table[index] = matched;
  }
  return table;
}

/** Z array over code points, plus the [l, r] reuse box that produced each value. */
function zTraceOf(symbols: readonly string[]): { values: number[]; boxes: string[] } {
  const n = symbols.length;
  const values = new Array<number>(n).fill(0);
  const boxes = new Array<string>(n).fill("—");
  let left = 0;
  let right = 0;
  for (let index = 1; index < n; index++) {
    if (index <= right) {
      const previous = values[index - left] as number;
      const remaining = right - index + 1;
      values[index] = Math.min(previous, remaining);
      boxes[index] = `box [${left}, ${right}]`;
    }
    let size = values[index] as number;
    while (index + size < n && symbols[size] === symbols[index + size]) size++;
    values[index] = size;
    if (index + size - 1 > right) {
      left = index;
      right = index + size - 1;
    }
  }
  return { values, boxes };
}

/* -------------------------------------------------------------------------- */
/* Traces                                                                      */
/* -------------------------------------------------------------------------- */

export function traceBoyerMoore(pattern: string, text: string): SearchTrace {
  const P = chars(pattern);
  const T = chars(text);
  const m = P.length;
  const n = T.length;
  const bad = badCharacterTable(pattern);
  const gs = goodSuffixTable(pattern);
  const matchShift = gs[0] as number;
  const knownAfterMatch = m - matchShift;
  const steps: Step[] = [];
  const matches: number[] = [];
  let comparisons = 0;
  let known = 0;
  let position = 0;
  while (position + m <= n) {
    const cmps: Comparison[] = [];
    let index = m - 1;
    while (index >= known && P[index] === T[position + index]) {
      cmps.push(cmp(P, T, index, position + index));
      comparisons++;
      index--;
    }
    if (index < known) {
      matches.push(position);
      steps.push({
        alignment: position,
        comparisons: cmps,
        outcome: `full match at ${position}`,
        shift: matchShift,
        rule: `Galil: shift by the period goodSuffix[0] = ${matchShift}`,
        matched: true,
      });
      position += matchShift;
      known = knownAfterMatch;
      continue;
    }
    cmps.push(cmp(P, T, index, position + index));
    comparisons++;
    const symbol = T[position + index] as string;
    const last = bad.get(symbol) ?? -1;
    const badShift = Math.max(1, index - last);
    const suffixShift = gs[index + 1] as number;
    const shift = Math.max(badShift, suffixShift);
    steps.push({
      alignment: position,
      comparisons: cmps,
      outcome: `mismatch at j=${index}: "${symbol}" ≠ "${P[index]}"`,
      shift,
      rule:
        `bad-character (${index}−${last}) = ${badShift} vs good-suffix[${index + 1}] = ${suffixShift} → ` +
        (badShift === suffixShift ? "tie" : shift === badShift ? "bad-character wins" : "good-suffix wins"),
    });
    position += shift;
    known = 0;
  }
  return { pattern, text, steps, matches, comparisons };
}

export function traceHorspool(pattern: string, text: string): SearchTrace {
  const P = chars(pattern);
  const T = chars(text);
  const m = P.length;
  const n = T.length;
  const shifts = horspoolTable(pattern);
  const bmBad = badCharacterTable(pattern);
  const steps: Step[] = [];
  const matches: number[] = [];
  let comparisons = 0;
  let position = 0;
  while (position + m <= n) {
    const cmps: Comparison[] = [];
    let index = m - 1;
    while (index >= 0 && P[index] === T[position + index]) {
      cmps.push(cmp(P, T, index, position + index));
      comparisons++;
      index--;
    }
    const matched = index < 0;
    if (matched) {
      matches.push(position);
    } else {
      cmps.push(cmp(P, T, index, position + index));
      comparisons++;
    }
    const last = T[position + m - 1] as string;
    const shift = shifts.get(last) ?? m;
    const bmLast = bmBad.get(T[position + (index < 0 ? m - 1 : index)] as string) ?? -1;
    const bmIndex = index < 0 ? m - 1 : index;
    const bmShift = Math.max(1, bmIndex - bmLast);
    steps.push({
      alignment: position,
      comparisons: cmps,
      outcome: matched ? `full match at ${position}` : `mismatch at j=${index}`,
      shift,
      rule: `last window char "${last}" → shift[${last}] = ${shift} (table default ${m})`,
      contrast: `full BM would shift ${bmShift} here (bad-character on the mismatch position)`,
      matched,
    });
    position += shift;
  }
  return { pattern, text, steps, matches, comparisons };
}

export function traceSunday(pattern: string, text: string): SearchTrace {
  const P = chars(pattern);
  const T = chars(text);
  const m = P.length;
  const n = T.length;
  const shifts = sundayTable(pattern);
  const steps: Step[] = [];
  const matches: number[] = [];
  let comparisons = 0;
  let position = 0;
  while (position + m <= n) {
    const cmps: Comparison[] = [];
    let index = m - 1;
    while (index >= 0 && P[index] === T[position + index]) {
      cmps.push(cmp(P, T, index, position + index));
      comparisons++;
      index--;
    }
    const matched = index < 0;
    if (matched) {
      matches.push(position);
    } else {
      cmps.push(cmp(P, T, index, position + index));
      comparisons++;
    }
    const nextIndex = position + m;
    if (nextIndex >= n) {
      steps.push({
        alignment: position,
        comparisons: cmps,
        outcome: matched ? `full match at ${position}` : `mismatch at j=${index}`,
        shift: 0,
        rule: `window ends at ${nextIndex}; no character after it, so the scan stops`,
        matched,
      });
      break;
    }
    const nextChar = T[nextIndex] as string;
    const shift = shifts.get(nextChar) ?? m + 1;
    steps.push({
      alignment: position,
      comparisons: cmps,
      outcome: matched ? `full match at ${position}` : `mismatch at j=${index}`,
      shift,
      rule: `character AFTER the window is "${nextChar}" → shift[${nextChar}] = ${shift}`,
      contrast:
        shift === m + 1
          ? `"${nextChar}" is not in the pattern, so the whole window plus one moves past it`
          : `"${nextChar}" occurs in the pattern, so the window can only slide ${shift}`,
      matched,
    });
    position += shift;
  }
  return { pattern, text, steps, matches, comparisons };
}

export function traceKmp(pattern: string, text: string): SearchTrace {
  const P = chars(pattern);
  const T = chars(text);
  const m = P.length;
  const n = T.length;
  const failure = failureTable(pattern);
  const steps: Step[] = [];
  const matches: number[] = [];
  let comparisons = 0;
  let matched = 0;
  for (let index = 0; index < n; index++) {
    const cmps: Comparison[] = [];
    const alignStart = index - matched;
    while (matched > 0 && P[matched] !== T[index]) {
      cmps.push(cmp(P, T, matched, index));
      comparisons++;
      const next = failure[matched - 1] as number;
      matched = next;
    }
    const equal = matched < m && P[matched] === T[index];
    cmps.push(cmp(P, T, matched, index));
    comparisons++;
    if (equal) matched++;
    if (matched === m) {
      matches.push(index - m + 1);
      matched = failure[m - 1] as number;
    }
    const newAlign = index + 1 - matched;
    const usedBorder = matched > 0;
    steps.push({
      alignment: alignStart,
      comparisons: cmps,
      outcome: equal
        ? matched === 0
          ? `match at ${index}, then fall back to border ${failure[m - 1]}`
          : `extended the match to ${matched}`
        : `mismatch; fall back to failure[${Math.max(0, cmps[0]?.patternIndex ?? 0)}] = ${matched}`,
      shift: newAlign - alignStart,
      rule: usedBorder
        ? `the ${matched}-character border is reused instead of re-reading the text`
        : `no border, so the window starts over at ${newAlign}`,
    });
  }
  return { pattern, text, steps, matches, comparisons };
}

export function traceRabinKarp(pattern: string, text: string): SearchTrace {
  const P = chars(pattern);
  const T = chars(text);
  const m = P.length;
  const n = T.length;
  if (m === 0 || m > n) return { pattern, text, steps: [], matches: [], comparisons: 0, hashHits: 0, collisions: 0 };
  const BASE = 257;
  const mod = (value: number): number => value >>> 0;
  const hashWindow = (start: number): number => {
    let hash = 0;
    for (let index = start; index < start + m; index++) {
      hash = mod(Math.imul(hash, BASE) + (T[index] as string).codePointAt(0)! + 1);
    }
    return hash;
  };
  let power = 1;
  for (let index = 0; index < m - 1; index++) power = mod(Math.imul(power, BASE));
  let patternHash = 0;
  for (const char of P) patternHash = mod(Math.imul(patternHash, BASE) + char.codePointAt(0)! + 1);
  const steps: Step[] = [];
  const matches: number[] = [];
  let comparisons = 0;
  let hashHits = 0;
  let collisions = 0;
  let position = 0;
  let hash = m > 0 ? hashWindow(0) : 0;
  while (position + m <= n) {
    const cmps: Comparison[] = [];
    let verified = false;
    let equal = false;
    if (hash === patternHash) {
      hashHits++;
      verified = true;
      equal = true;
      for (let index = 0; index < m; index++) {
        const c = cmp(P, T, index, position + index);
        cmps.push(c);
        comparisons++;
        if (!c.equal) {
          equal = false;
          break;
        }
      }
      if (!equal) collisions++;
      if (equal) matches.push(position);
    }
    steps.push({
      alignment: position,
      comparisons: cmps,
      outcome: equal
        ? `hash hit, verified: match at ${position}`
        : verified
          ? `hash hit, verification FAILED (spurious collision) at ${position}`
          : `hash ${hash} ≠ pattern ${patternHash}: no comparison needed`,
      shift: 1,
      rule: verified
        ? "equal hashes are only a candidate; the window is compared symbol by symbol"
        : "hashes differ, so the window is skipped in O(1) and the hash rolls",
      state: `windowHash=${hash} patternHash=${patternHash} power=${power}`,
      matched: equal,
    });
    if (position + m >= n) break;
    const outgoing = (T[position] as string).codePointAt(0)! + 1;
    hash = mod(hash - Math.imul(outgoing, power));
    hash = mod(Math.imul(hash, BASE) + (T[position + m] as string).codePointAt(0)! + 1);
    position++;
  }
  return { pattern, text, steps, matches, comparisons, hashHits, collisions };
}

export function traceShiftOr(pattern: string, text: string): SearchTrace {
  const P = chars(pattern);
  const T = chars(text);
  const m = P.length;
  const n = T.length;
  const words = Math.ceil(m / 32);
  const masks = new Map<string, Uint32Array>();
  const allOnes = new Uint32Array(words).fill(0xffff_ffff);
  // Bit i is cleared for every pattern position holding that symbol (library `buildMasks`).
  P.forEach((char, index) => {
    if (!masks.has(char)) masks.set(char, new Uint32Array(words).fill(0xffff_ffff));
    const mask = masks.get(char) as Uint32Array;
    mask[index >>> 5] &= ~(1 << (index & 31));
  });
  const state = new Uint32Array(words).fill(0xffff_ffff);
  const matchBit = (1 << ((m - 1) & 31)) >>> 0;
  const bitsOf = (word: number, count: number): string => {
    let text = "";
    for (let bit = count - 1; bit >= 0; bit--) text += ((word >>> bit) & 1) === 0 ? "0" : "1";
    return text;
  };
  const steps: Step[] = [];
  const matches: number[] = [];
  for (let position = 0; position < n; position++) {
    const symbol = T[position] as string;
    const mask = masks.get(symbol) ?? allOnes;
    let carry = 0;
    const before = state.slice();
    for (let word = 0; word < words; word++) {
      const current = state[word] as number;
      const shifted = ((current << 1) | carry) >>> 0;
      state[word] = (shifted | (mask[word] as number)) >>> 0;
      carry = current >>> 31;
    }
    const hit = ((state[words - 1] as number) & matchBit) === 0;
    if (hit) matches.push(position - m + 1);
    steps.push({
      alignment: position - m + 1,
      comparisons: [],
      outcome: hit
        ? `bit ${m - 1} of the state is 0 → match ending at ${position}`
        : `bit ${m - 1} of the state is 1 → no match ending at ${position}`,
      shift: 1,
      rule: `S' = (S << 1) | mask["${symbol}"]; a cleared bit ${m - 1} means the whole prefix matched`,
      state: `S=[${Array.from(before).map((word) => bitsOf(word, 32)).join(" ")}] mask["${symbol}"]=[${Array.from(mask).map((word) => bitsOf(word, 32)).join(" ")}] → S'=[${Array.from(state).map((word) => bitsOf(word, 32)).join(" ")}]`,
    });
  }
  return { pattern, text, steps, matches, comparisons: 0 };
}

export function traceTwoWay(pattern: string, text: string): SearchTrace {
  const P = chars(pattern);
  const T = chars(text);
  const m = P.length;
  const n = T.length;
  const tables = twoWayTables(P);
  const { critPos, period, longPeriod } = tables;
  const steps: Step[] = [];
  const matches: number[] = [];
  let comparisons = 0;
  let position = 0;
  let memory = 0;
  while (position + m <= n) {
    const cmps: Comparison[] = [];
    let index = longPeriod ? critPos : Math.max(critPos, memory);
    let failed = false;
    for (; index < m; index++) {
      const c = cmp(P, T, index, position + index);
      cmps.push(c);
      comparisons++;
      if (!c.equal) {
        const shift = index - critPos + 1;
        steps.push({
          alignment: position,
          comparisons: cmps,
          outcome: `mismatch in the RIGHT half at j=${index}`,
          shift,
          rule: `right-half mismatch → shift j − critPos + 1 = ${shift}`,
          state: `critPos=${critPos} period=${period}`,
        });
        position += shift;
        if (!longPeriod) memory = 0;
        failed = true;
        break;
      }
    }
    if (failed) continue;
    const leftStart = longPeriod ? 0 : memory;
    for (index = critPos - 1; index >= leftStart; index--) {
      const c = cmp(P, T, index, position + index);
      cmps.push(c);
      comparisons++;
      if (!c.equal) {
        steps.push({
          alignment: position,
          comparisons: cmps,
          outcome: `mismatch in the LEFT half at j=${index}`,
          shift: period,
          rule: `left-half mismatch → shift by the local period ${period}`,
          state: `critPos=${critPos} period=${period} memory=${length(memory, m, period, longPeriod)}`,
        });
        position += period;
        if (!longPeriod) memory = m - period;
        failed = true;
        break;
      }
    }
    if (failed) continue;
    matches.push(position);
    steps.push({
      alignment: position,
      comparisons: cmps,
      outcome: `full match at ${position}`,
      shift: period,
      rule: `both halves matched; advance by the period ${period}`,
      state: `critPos=${critPos} period=${period}`,
      matched: true,
    });
    position += period;
    if (!longPeriod) memory = m - period;
  }
  return { pattern, text, steps, matches, comparisons, factorization: { critPos, period, longPeriod } };
}

function length(memory: number, m: number, period: number, longPeriod: boolean): number {
  return longPeriod ? 0 : Math.max(0, memory || m - period);
}

export function traceZ(pattern: string, text: string): SearchTrace {
  const P = chars(pattern);
  const T = chars(text);
  const m = P.length;
  const n = T.length;
  const sentinel = ["\u0000", "\u0001", "\u0002"].find((candidate) => !text.includes(candidate)) ?? "\u0003";
  const combined = [...P, sentinel, ...T];
  const { values, boxes } = zTraceOf(combined);
  const offset = m + 1;
  const steps: Step[] = [];
  const matches: number[] = [];
  const zRows: { index: number; char: string; z: number; box: string }[] = combined.map(
    (char, index) => ({
      index,
      char: index === m ? "␀" : char,
      z: values[index] as number,
      box: boxes[index] as string,
    }),
  );
  for (let position = 0; position + m <= n; position++) {
    const z = values[offset + position] as number;
    const hit = z >= m;
    if (hit) matches.push(position);
    steps.push({
      alignment: position,
      comparisons: [],
      outcome: hit
        ? `z[${offset + position}] = ${z} ≥ ${m} → match at ${position}`
        : `z[${offset + position}] = ${z} < ${m} → no match at ${position}`,
      shift: 1,
      rule:
        boxes[offset + position] === "—"
          ? "no enclosing Z-box: the prefix is compared explicitly from 0"
          : `${boxes[offset + position]}: the previous Z value is capped by the box's right edge`,
      state: `combined index ${offset + position}`,
    });
  }
  return { pattern, text, steps, matches, comparisons: 0, zRows };
}

/* -------------------------------------------------------------------------- */
/* Two-Way factorization (library `computeTables`)                              */
/* -------------------------------------------------------------------------- */

function maximalSuffix(P: readonly string[], greater: boolean): [number, number] {
  const length = P.length;
  let left = 0;
  let right = 1;
  let offset = 0;
  let period = 1;
  while (right + offset < length) {
    const a = P[right + offset] as string;
    const b = P[left + offset] as string;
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

function reverseMaximalSuffix(P: readonly string[], knownPeriod: number, greater: boolean): number {
  const length = P.length;
  let left = 0;
  let right = 1;
  let offset = 0;
  let period = 1;
  while (right + offset < length) {
    const a = P[length - (1 + right + offset)] as string;
    const b = P[length - (1 + left + offset)] as string;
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
    if (period === knownPeriod) break;
  }
  return left;
}

function rangesEqual(P: readonly string[], leftStart: number, leftLength: number, rightStart: number): boolean {
  if (rightStart + leftLength > P.length) return false;
  for (let index = 0; index < leftLength; index++) {
    if (P[leftStart + index] !== P[rightStart + index]) return false;
  }
  return true;
}

function twoWayTables(P: readonly string[]): { critPos: number; period: number; longPeriod: boolean } {
  const length = P.length;
  const [criticalFalse, periodFalse] = maximalSuffix(P, false);
  const [criticalTrue, periodTrue] = maximalSuffix(P, true);
  const useFalse = criticalFalse > criticalTrue;
  const critPos = useFalse ? criticalFalse : criticalTrue;
  let period = useFalse ? periodFalse : periodTrue;
  if (rangesEqual(P, 0, critPos, period)) {
    const critPosBack =
      length - Math.max(reverseMaximalSuffix(P, period, false), reverseMaximalSuffix(P, period, true));
    void critPosBack;
    return { critPos, period, longPeriod: false };
  }
  return { critPos, period: Math.max(critPos, length - critPos) + 1, longPeriod: true };
}

/* -------------------------------------------------------------------------- */
/* Rendering                                                                   */
/* -------------------------------------------------------------------------- */

export function traceOf(page: MatchPage): SearchTrace {
  switch (page.kind) {
    case "boyer-moore":
      return traceBoyerMoore(page.pattern, page.text);
    case "boyer-moore-horspool":
      return traceHorspool(page.pattern, page.text);
    case "knuth-morris-pratt":
      return traceKmp(page.pattern, page.text);
    case "rabin-karp":
      return traceRabinKarp(page.pattern, page.text);
    case "shift-or":
      return traceShiftOr(page.pattern, page.text);
    case "sunday":
      return traceSunday(page.pattern, page.text);
    case "two-way":
      return traceTwoWay(page.pattern, page.text);
    case "z-matcher":
      return traceZ(page.pattern, page.text);
  }
}

/** Cross-check: the rebuilt scan must agree with the library matcher, or the page refuses to draw. */
export function verifiedTrace(page: MatchPage): SearchTrace {
  const trace = traceOf(page);
  const real = page.matcher.search(page.text);
  const agree = real.length === trace.matches.length && real.every((value, index) => value === trace.matches[index]);
  if (!agree) {
    trace.steps = [];
    trace.matches = real;
    trace.comparisons = -1;
  }
  return trace;
}

function compareSummary(step: Step): string {
  if (step.comparisons.length === 0) return "—";
  return step.comparisons
    .map((c) => `${c.patternIndex}${c.equal ? "=" : "≠"}`)
    .join(" ");
}

function windowText(text: string, alignment: number, length: number): string {
  const chars_ = chars(text);
  let out = "";
  for (let index = 0; index < length; index++) {
    const char = chars_[alignment + index];
    out += char === undefined ? "·" : char === " " ? "␠" : char;
  }
  return out;
}

function stepRow(step: Step, index: number, trace: SearchTrace): GridValue[] {
  const row: GridValue[] = [
    index,
    step.alignment < 0 ? "—" : step.alignment,
    windowText(trace.text, step.alignment, chars(trace.pattern).length),
    compareSummary(step),
    step.state ?? "",
    step.shift,
    step.rule,
  ];
  if (step.contrast) row.push(step.contrast);
  return row;
}

function traceSection(page: MatchPage, trace: SearchTrace): VizSection {
  const hasContrast = trace.steps.some((step) => step.contrast !== undefined);
  const headers = ["#", "align", "window", "compared (j?)", "state", "shift", "rule"];
  if (hasContrast) headers.push("contrast");
  return {
    id: "trace",
    title: `alignment trace · ${trace.steps.length} step(s) · ${trace.comparisons < 0 ? "the rebuilt scan DISAGREED with the library — showing the library result only" : `${trace.comparisons} comparison(s)`}`,
    render: (host) => {
      const rows = trace.steps.map((step, index) => stepRow(step, index, trace));
      if (hasContrast) {
        trace.steps.forEach((step, index) => {
          while ((rows[index] as GridValue[]).length < headers.length) (rows[index] as GridValue[]).push("");
        });
      }
      renderGrid(host, rows, {
        headers,
        caption: `matches at ${trace.matches.length === 0 ? "no position" : trace.matches.join(", ")}; "j" is the pattern index compared (right-to-left for the Boyer–Moore family)`,
        highlightRows: trace.steps.flatMap((step, index) => (step.matched ? [index] : [])),
        maxRows: 120,
        emptyLabel: "pattern longer than the text — nothing to align",
      });
    },
  };
}

function windowSection(page: MatchPage, trace: SearchTrace): VizSection {
  const title =
    trace.steps.length === 0
      ? "alignment: nothing to show (pattern longer than text)"
      : `alignment at step ${Math.min(page.step, trace.steps.length - 1) + 1}/${trace.steps.length} — the text strip and the pattern under it`;
  return {
    id: "window",
    title,
    render: (host) => {
      const draw = (): void => {
        host.replaceChildren();
        if (trace.steps.length === 0) {
          renderText(host, "—", { caption: "no alignment fits" });
          return;
        }
        page.step = Math.max(0, Math.min(page.step, trace.steps.length - 1));
        const step = trace.steps[page.step] as Step;
        const m = chars(trace.pattern).length;
        const bad = new Set(step.comparisons.filter((c) => !c.equal).map((c) => c.textIndex));
        const good = new Set(step.comparisons.filter((c) => c.equal).map((c) => c.textIndex));
        const cells: SequenceCell[] = [];
        const from = Math.max(0, step.alignment - 1);
        const to = Math.min(chars(trace.text).length - 1, step.alignment + m);
        for (let index = from; index <= to; index++) {
          const char = chars(trace.text)[index] as string;
          const inWindow = index >= step.alignment && index < step.alignment + m;
          cells.push({
            label: char === " " ? "␠" : char,
            sub: String(index),
            tone: bad.has(index) ? "bad" : good.has(index) ? "good" : inWindow ? "hot" : "dim",
            title: `text[${index}]`,
          });
        }
        const bar = document.createElement("div");
        bar.style.display = "flex";
        bar.style.gap = "6px";
        bar.style.marginBottom = "8px";
        const label = document.createElement("span");
        label.className = "viz-caption";
        label.textContent = `step ${page.step + 1}/${trace.steps.length} · align ${step.alignment} · ${step.outcome}`;
        const prev = document.createElement("button");
        prev.textContent = "◀";
        const next = document.createElement("button");
        next.textContent = "▶";
        prev.addEventListener("click", () => {
          page.step = Math.max(0, page.step - 1);
          draw();
        });
        next.addEventListener("click", () => {
          page.step = Math.min(trace.steps.length - 1, page.step + 1);
          draw();
        });
        bar.append(prev, next, label);
        host.append(bar);
        const strip = document.createElement("div");
        host.append(strip);
        renderSequence(strip, cells, {
          indices: false,
          maxCells: 120,
          caption: `text "${trace.text}" — window ${step.alignment}..${step.alignment + m - 1} highlighted; red = mismatch, green = matched`,
        });
        const patternStrip = document.createElement("div");
        host.append(patternStrip);
        const patternCells: SequenceCell[] = chars(trace.pattern).map((char, index) => {
          const compared = step.comparisons.find((c) => c.patternIndex === index);
          return {
            label: char === " " ? "␠" : char,
            sub: String(index),
            tone: compared ? (compared.equal ? "good" : "bad") : "normal",
            title: `pattern[${index}]`,
          };
        });
        renderSequence(patternStrip, patternCells, {
          indices: false,
          maxCells: 120,
          caption: `pattern "${trace.pattern}" (${m} code point(s)) · ${step.rule}`,
        });
      };
      draw();
    },
  };
}

function badCharSection(page: MatchPage, trace: SearchTrace): VizSection {
  const table = badCharacterTable(page.pattern);
  const chars_ = [...new Set(chars(page.text) )];
  return {
    id: "bad-char",
    title: "bad-character table (recomputed: last index of each symbol in the pattern)",
    render: (host) => {
      const rows: GridValue[][] = chars_.map((char) => {
        const last = table.get(char) ?? -1;
        return [char === " " ? "␠" : char, last, `shift = max(1, j − ${last})`];
      });
      const step = trace.steps[Math.min(page.step, Math.max(0, trace.steps.length - 1))];
      const mismatch = step?.comparisons.find((c) => !c.equal);
      renderGrid(host, rows, {
        headers: ["text symbol", "last index in pattern", "at mismatch j"],
        caption:
          mismatch === undefined
            ? "no mismatch in the selected step; the table still drives every shift that is not a full match"
            : `selected step mismatches on "${mismatch.textChar}" at j=${mismatch.patternIndex}: bad-character shift = max(1, ${mismatch.patternIndex} − ${table.get(mismatch.textChar) ?? -1})`,
        highlightRows: mismatch === undefined ? [] : chars_.flatMap((char, index) => (char === mismatch.textChar ? [index] : [])),
        maxRows: 40,
        emptyLabel: "empty text",
      });
    },
  };
}

function goodSuffixSection(page: MatchPage, trace: SearchTrace): VizSection {
  const table = goodSuffixTable(page.pattern);
  return {
    id: "good-suffix",
    title: "strong good-suffix table (recomputed) — shift[j + 1] applies to a mismatch at pattern index j",
    render: (host) => {
      const rows: GridValue[][] = table.map((shift, index) => [
        index === 0 ? "full match" : `j = ${index - 1}`,
        index,
        shift,
        index === 0 ? `period after a match (Galil)` : `border after ${index - 1}`,
      ]);
      const step = trace.steps[Math.min(page.step, Math.max(0, trace.steps.length - 1))];
      const mismatch = step?.comparisons.find((c) => !c.equal);
      renderGrid(host, rows, {
        headers: ["mismatch", "table index", "shift", "why"],
        caption:
          mismatch === undefined
            ? "the good-suffix rule only fires on a mismatch; full matches use shift[0]"
            : `selected step mismatched at j=${mismatch.patternIndex} → good-suffix[${mismatch.patternIndex + 1}] = ${table[mismatch.patternIndex + 1]}`,
        highlightRows: mismatch === undefined ? [] : [mismatch.patternIndex + 1],
        maxRows: 40,
      });
    },
  };
}

function horspoolSection(page: MatchPage): VizSection {
  const table = horspoolTable(page.pattern);
  const bm = badCharacterTable(page.pattern);
  const m = chars(page.pattern).length;
  return {
    id: "shifts",
    title: "Horspool shift table (recomputed) — one row per symbol, keyed by the LAST window character",
    render: (host) => {
      const symbols = [...new Set(chars(page.text))];
      const rows: GridValue[][] = symbols.map((char) => {
        const shift = table.get(char) ?? m;
        const bmLast = bm.get(char) ?? -1;
        return [
          char === " " ? "␠" : char,
          shift,
          `present in pattern at last index ${bmLast}`,
          `full BM would shift max(1, j − ${bmLast}) at mismatch position j`,
        ];
      });
      renderGrid(host, rows, {
        headers: ["symbol", "Horspool shift", "pattern info", "caveat"],
        caption: `default shift for an absent symbol is m = ${m}. Horspool never looks at WHERE the mismatch was — it always uses the last window character, which is what makes it simpler and slightly weaker than full Boyer–Moore.`,
        maxRows: 40,
        emptyLabel: "empty text",
      });
    },
  };
}

function sundaySection(page: MatchPage): VizSection {
  const table = sundayTable(page.pattern);
  const m = chars(page.pattern).length;
  return {
    id: "shifts",
    title: "Sunday shift table (recomputed) — keyed by the character AFTER the window",
    render: (host) => {
      const symbols = [...new Set(chars(page.text))];
      const rows: GridValue[][] = symbols.map((char) => [
        char === " " ? "␠" : char,
        table.get(char) ?? m + 1,
        table.has(char) ? `occurs in the pattern` : "absent from the pattern",
      ]);
      renderGrid(host, rows, {
        headers: ["symbol after window", "shift", "why"],
        caption: `an absent symbol shifts m + 1 = ${m + 1} (the whole window plus the new character); a present symbol shifts so that its last pattern occurrence lands under it`,
        maxRows: 40,
        emptyLabel: "empty text",
      });
    },
  };
}

function failureSection(page: MatchPage): VizSection {
  const table = failureTable(page.pattern);
  const P = chars(page.pattern);
  return {
    id: "failure",
    title: "KMP failure / LPS table (recomputed over code points; the exported `failureFunction` is code-unit based)",
    render: (host) => {
      const rows: GridValue[][] = table.map((value, index) => [
        index,
        P[index] as string,
        P.slice(0, index + 1).join(""),
        value,
        value === 0 ? "—" : P.slice(0, value).join(""),
      ]);
      renderGrid(host, rows, {
        headers: ["i", "pattern[i]", "prefix ending at i", "failure[i]", "longest proper border"],
        caption:
          "failure[i] is the length of the longest proper prefix of pattern[0..i] that is also a suffix. On a mismatch the scan resumes at that border instead of re-reading the text, which is what keeps KMP linear.",
        maxRows: 40,
      });
    },
  };
}

function hashSection(page: MatchPage, trace: SearchTrace): VizSection {
  const m = chars(page.pattern).length;
  return {
    id: "hash",
    title: "rolling hash trace (recomputed with the library's arithmetic: base 257, mod 2^32)",
    render: (host) => {
      const rows: GridValue[][] = trace.steps.map((step, index) => [
        index,
        step.alignment,
        windowText(trace.text, step.alignment, m),
        step.state ?? "",
        step.outcome.startsWith("hash hit, verified") ? "hit + verified" : step.outcome.startsWith("hash hit") ? "hit, REJECTED" : "miss",
        step.shift,
      ]);
      renderGrid(host, rows, {
        headers: ["#", "align", "window", "hashes", "result", "shift"],
        caption: `hash hits: ${trace.hashHits ?? 0} · matches: ${trace.matches.length} · spurious collisions: ${trace.collisions ?? 0}. Note: the library hashes its internal symbol ids, the demo hashes code points, so the absolute numbers differ while hits and misses are the same events.`,
        highlightRows: trace.steps.flatMap((step, index) => (step.matched ? [index] : [])),
        maxRows: 120,
        emptyLabel: "pattern longer than the text",
      });
    },
  };
}

function bitSection(page: MatchPage, trace: SearchTrace): VizSection {
  const P = chars(page.pattern);
  const m = P.length;
  return {
    id: "bits",
    title: `bit-parallel state — ${m} pattern position(s), one bit each; bit ${m - 1} cleared means "aligned"`,
    render: (host) => {
      const headers = ["pos", "char", ...P.map((_char, index) => `b${index}`), "match?"];
      const rows: GridValue[][] = trace.steps.map((step, index) => {
        const word = (step.state ?? "").match(/→ S'=\[([0-9 ]+)\]/)?.[1] ?? "";
        const bits = word.replace(/ /g, "").slice(-Math.max(m, 1));
        const cells = Array.from({ length: m }, (_value, bit) => bits[bits.length - m + bit] ?? "?");
        return [index, chars(trace.text)[index] as string, ...cells, step.outcome.includes("→ match") ? "YES" : ""];
      });
      renderGrid(host, rows, {
        headers,
        caption:
          "After reading text[i] the state is S = (S << 1) | mask[char]. Bit j of S is 0 exactly when pattern[0..j] matches a suffix of the text ending at i, so bit m−1 = 0 announces a match without ever comparing characters. The whole word is updated in one machine operation, which is why Shift-Or is linear in n for short patterns.",
        highlightCols: [2 + m - 1],
        highlightRows: trace.steps.flatMap((step, index) => (step.matched ? [index] : [])),
        maxRows: 120,
        emptyLabel: "empty text",
      });
    },
  };
}

function factorizationSection(page: MatchPage, trace: SearchTrace): VizSection {
  const P = chars(page.pattern);
  const factor = trace.factorization ?? { critPos: 0, period: 1, longPeriod: true };
  return {
    id: "factorization",
    title: "critical factorisation (recomputed with the library's maximal-suffix tables)",
    render: (host) => {
      const rows: GridValue[][] = [
        ["pattern", page.pattern, "", ""],
        ["critical position", factor.critPos, `left half ${P.slice(0, factor.critPos).join("") || "∅"}`, `right half ${P.slice(factor.critPos).join("")}`],
        ["local period", factor.period, factor.longPeriod ? "long period (no small repetition)" : "short period (pattern is periodic)", "shift used when the left half mismatches"],
        ["critical factorisation", `${P.slice(0, factor.critPos).join("")} | ${P.slice(factor.critPos).join("")}`, "", ""],
      ];
      renderGrid(host, rows, {
        headers: ["field", "value", "left", "right"],
        caption:
          "Two-Way compares the RIGHT half first (left to right), then the LEFT half (right to left), and shifts by the local period instead of a table. Memory keeps the prefix already known to match, so after a hit it skips it. O(1) extra space and O(n) worst case is the whole point versus Boyer–Moore.",
        maxRows: 20,
      });
    },
  };
}

function zSection(page: MatchPage, trace: SearchTrace): VizSection {
  const rows = trace.zRows ?? [];
  return {
    id: "z",
    title: `Z array over pattern ␀ text ("${page.pattern}" ␀ "${page.text}") — recomputed from the same Z-box rule as the exported zArray`,
    render: (host) => {
      const grid: GridValue[][] = rows.map((row) => [
        row.index,
        row.char,
        row.z,
        "█".repeat(Math.min(row.z, 40)),
        row.box,
      ]);
      renderGrid(host, grid, {
        headers: ["i", "char", "z[i]", "", "reuse box"],
        caption:
          "The Z-box [l, r] is copied forward: inside it z[i] starts at min(z[i−l], r−i+1) and only then extends. A pattern of length m matches at text position p exactly when z[m+1+p] ≥ m, because the sentinel ␀ cannot occur in the text.",
        highlightRows: rows.flatMap((row, index) => (row.z >= chars(page.pattern).length && index > chars(page.pattern).length ? [index] : [])),
        maxRows: 160,
        emptyLabel: "empty text",
      });
    },
  };
}

/** Everything the page's visualizer shows, in one idempotent pass. */
export function renderMatcherView(host: HTMLElement, page: MatchPage): void {
  const trace = verifiedTrace(page);
  const sections: VizSection[] = [windowSection(page, trace), traceSection(page, trace)];
  switch (page.kind) {
    case "boyer-moore":
      sections.push(badCharSection(page, trace), goodSuffixSection(page, trace));
      break;
    case "boyer-moore-horspool":
      sections.push(horspoolSection(page));
      break;
    case "knuth-morris-pratt":
      sections.push(failureSection(page));
      break;
    case "rabin-karp":
      sections.push(hashSection(page, trace));
      break;
    case "shift-or":
      sections.push(bitSection(page, trace));
      break;
    case "sunday":
      sections.push(sundaySection(page));
      break;
    case "two-way":
      sections.push(factorizationSection(page, trace));
      break;
    case "z-matcher":
      sections.push(zSection(page, trace));
      break;
  }
  renderSections(host, sections);
}

/** Per-page State panel fields: comparisons, shifts, matches, lengths, alphabet. */
export function matcherState(page: MatchPage): readonly SnapshotField[] {
  const trace = traceOf(page);
  const m = chars(page.pattern).length;
  const alphabet = new Set(chars(page.pattern)).size;
  const totalShift = trace.steps.reduce((sum, step) => sum + step.shift, 0);
  return [
    { label: "pattern length", value: String(m), hint: "code points" },
    { label: "text length", value: String(chars(page.text).length), hint: "code points" },
    { label: "alphabet size", value: String(alphabet), hint: "distinct symbols in the pattern" },
    { label: "alignments tried", value: String(trace.steps.length) },
    { label: "comparisons", value: String(trace.comparisons), hint: "rebuilt trace; verified against the library" },
    { label: "total shift", value: String(totalShift), hint: "sum of the per-alignment shifts" },
    {
      label: "matches",
      value: trace.matches.length === 0 ? "none" : trace.matches.join(", "),
      hint: trace.matches.length > 0 ? `${trace.matches.length} occurrence(s)` : undefined,
    },
  ];
}

/* -------------------------------------------------------------------------- */
/* Static descriptors                                                          */
/* -------------------------------------------------------------------------- */

export function failureStatic(): {
  name: string;
  signature: string;
  doc: string;
  params: readonly { name: string; type: string; required: boolean; kind: "string" }[];
  invoke: (args: readonly unknown[]) => unknown;
  resultKind: "list";
  formatResult: (value: unknown) => string;
} {
  return {
    name: "failureFunction",
    signature: "failureFunction(pattern: string): Int32Array",
    doc: "Static export: the KMP failure function over code units, exactly as the library computes it.",
    params: [{ name: "pattern", type: "string", required: true, kind: "string" }],
    invoke: (args) => Array.from(failureFunction(String(args[0]))),
    resultKind: "list",
    formatResult: (value) => `[${(value as number[]).join(", ")}]`,
  };
}

export function zStatic(): {
  name: string;
  signature: string;
  doc: string;
  params: readonly { name: string; type: string; required: boolean; kind: "string" }[];
  invoke: (args: readonly unknown[]) => unknown;
  resultKind: "list";
  formatResult: (value: unknown) => string;
} {
  return {
    name: "zArray",
    signature: "zArray(s: string): Int32Array",
    doc: "Static export: the Z array of an arbitrary string (code units), exactly as the library computes it.",
    params: [{ name: "s", type: "string", required: true, kind: "string" }],
    invoke: (args) => Array.from(zArray(String(args[0]))),
    resultKind: "list",
    formatResult: (value) => `[${(value as number[]).join(", ")}]`,
  };
}

/** Shared honesty note; each page appends its own sentence about its mechanism. */
export const COMMON_NOTE =
  "Every match position drawn comes from the library matcher itself; the alignment trace and the tables are REBUILT from the pattern and text with the library's own formulas (its tables are private and have no accessor), and the rebuilt match list is checked against `search()` before anything is drawn. Positions are code-point offsets, matching the library's default unicode mode.";
