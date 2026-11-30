/**
 * The suffix-array views: the suffix table, the binary-search trace, the BWT column and the
 * highlighted text strip.
 *
 * None of this is invented. The table is built from the public `suffixArray()` / `lcpArray()` /
 * `bwt()` accessors; the trace re-runs the same binary search the class runs (the class exposes
 * only the final range, so the demo re-derives the narrowing from the suffix array); the text
 * strip uses the occurrence offsets returned by `search()` / `longestRepeatedSubstring()`.
 */
import type { SequenceCellInput } from "../../viz/index.ts";

export interface SuffixIndexLike {
  readonly text: string;
  readonly textLength: number;
  suffixArray(): Int32Array;
  lcpArray(): Int32Array;
  bwt(): { last: string; primaryIndex: number };
  search(pattern: string): number[];
  longestRepeatedSubstring(): { start: number; length: number };
  serialize(): string;
}

/* -------------------------------------------------------------------------- */
/* Characters                                                                  */
/* -------------------------------------------------------------------------- */

/** Terminator as configured for this index, read from its public serialized record. */
export function terminatorOf(index: SuffixIndexLike): string {
  try {
    const record = JSON.parse(index.serialize()) as { options?: { terminator?: unknown } };
    const terminator = record.options?.terminator;
    return typeof terminator === "string" ? terminator : "\0";
  } catch {
    return "\0";
  }
}

export function displayChar(char: string | undefined): string {
  if (char === undefined) return "";
  if (char === "\0") return "␀";
  if (char === " ") return "␠";
  return char;
}

export function displayText(text: string, terminator: string): string {
  return [...text].map((char) => (char === terminator ? "␀" : displayChar(char))).join("");
}

/* -------------------------------------------------------------------------- */
/* Suffix table                                                                */
/* -------------------------------------------------------------------------- */

export interface SuffixRow {
  /** Row index = position in suffix-array order. */
  i: number;
  /** SA[i]: where the suffix starts. */
  start: number;
  suffix: string;
  lcp: number;
  /** BWT character: the symbol preceding this suffix, or the terminator for suffix 0. */
  bwt: string;
}

export function suffixRows(index: SuffixIndexLike, maxRows = 200): SuffixRow[] {
  const text = index.text;
  const suffixArray = index.suffixArray();
  const lcpArray = index.lcpArray();
  const terminator = terminatorOf(index);
  const rows: SuffixRow[] = [];
  for (let i = 0; i < suffixArray.length && i < maxRows; i += 1) {
    const start = suffixArray[i] as number;
    rows.push({
      i,
      start,
      suffix: `${text.slice(start)}${terminator === "\0" ? "␀" : displayChar(terminator)}`,
      lcp: lcpArray[i] ?? 0,
      bwt: start === 0 ? terminator : (text[start - 1] as string),
    });
  }
  return rows;
}

/** Longest repeated substring plus BOTH occurrences, derived from the max-LCP neighbours. */
export function repeatInfo(index: SuffixIndexLike): {
  start: number;
  other: number;
  length: number;
  row: number;
  text: string;
} | null {
  const lcp = index.lcpArray();
  const suffixArray = index.suffixArray();
  let bestLength = 0;
  let bestRow = -1;
  for (let row = 1; row < lcp.length; row += 1) {
    const candidate = lcp[row] as number;
    if (candidate > bestLength) {
      bestLength = candidate;
      bestRow = row;
    }
  }
  if (bestLength === 0 || bestRow < 0) return null;
  const left = suffixArray[bestRow - 1] as number;
  const right = suffixArray[bestRow] as number;
  const start = Math.min(left, right);
  const other = Math.max(left, right);
  return {
    start,
    other,
    length: bestLength,
    row: bestRow,
    text: index.text.slice(start, start + bestLength),
  };
}

/* -------------------------------------------------------------------------- */
/* Binary-search trace                                                         */
/* -------------------------------------------------------------------------- */

export type Verdict = "below" | "match" | "above";

export interface TraceStep {
  phase: "lower" | "upper";
  lo: number;
  mid: number;
  hi: number;
  start: number;
  suffix: string;
  verdict: Verdict;
}

export interface SearchTrace {
  pattern: string;
  lo: number;
  hi: number;
  count: number;
  steps: TraceStep[];
  /** True when the trace was cut short of the full narrowing. */
  truncated: boolean;
}

function compareSuffixToPattern(text: string, start: number, pattern: string): number {
  const available = Math.min(pattern.length, text.length - start);
  for (let offset = 0; offset < available; offset += 1) {
    const left = text.charCodeAt(start + offset);
    const right = pattern.charCodeAt(offset);
    if (left !== right) return left < right ? -1 : 1;
  }
  if (available === pattern.length) return 0;
  return -1;
}

/**
 * Re-run the two binary searches a suffix-array match does (lower bound, then upper bound) and
 * record every probe, so the UI can show how [lo, hi) narrows.
 */
export function searchTrace(index: SuffixIndexLike, pattern: string, maxSteps = 48): SearchTrace {
  const text = index.text;
  const suffixArray = index.suffixArray();
  const n = suffixArray.length;
  const steps: TraceStep[] = [];
  let truncated = false;
  const record = (phase: "lower" | "upper", lo: number, mid: number, hi: number, verdict: Verdict): void => {
    if (steps.length >= maxSteps) {
      truncated = true;
      return;
    }
    const start = suffixArray[mid] as number;
    steps.push({
      phase,
      lo,
      mid,
      hi,
      start,
      suffix: `${text.slice(start, start + pattern.length + 2)}…`,
      verdict,
    });
  };

  const bound = (phase: "lower" | "upper", acceptEqual: boolean): number => {
    let lo = 0;
    let hi = n;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      const start = suffixArray[mid] as number;
      const order = compareSuffixToPattern(text, start, pattern);
      const verdict: Verdict = order < 0 ? "below" : order > 0 ? "above" : "match";
      record(phase, lo, mid, hi, verdict);
      if (order < 0 || (acceptEqual && order === 0)) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  };

  const lo = bound("lower", false);
  const hi = bound("upper", true);
  return { pattern, lo, hi, count: Math.max(0, hi - lo), steps, truncated };
}

/* -------------------------------------------------------------------------- */
/* Probes                                                                      */
/* -------------------------------------------------------------------------- */

export type SuffixProbe =
  | { kind: "none" }
  | { kind: "search"; pattern: string }
  | { kind: "repeat" }
  | { kind: "lcp"; i: number; j: number; length: number }
  | { kind: "common"; startA: number; startB: number; length: number };

const probes = new WeakMap<object, SuffixProbe>();

export function noteProbe(index: object, probe: SuffixProbe): void {
  try {
    probes.set(index, probe);
  } catch {
    // ignore
  }
}

export function probeOf(index: object): SuffixProbe {
  return probes.get(index) ?? { kind: "none" };
}

/** Character strip with the probe's regions highlighted, plus a caption explaining them. */
export function textCells(
  index: SuffixIndexLike,
  probe: SuffixProbe,
): { cells: SequenceCellInput[]; caption: string; extra: number[] } {
  const text = index.text;
  const terminator = terminatorOf(index);
  const tones = new Map<number, { tone: "hot" | "good" | "dim"; label?: string }>();
  const mark = (from: number, to: number, tone: "hot" | "good"): void => {
    for (let position = Math.max(0, from); position < Math.min(text.length, to); position += 1) {
      const existing = tones.get(position);
      if (existing?.tone === "hot") continue;
      tones.set(position, { tone });
    }
  };
  let caption = "run search(pattern) or longestRepeatedSubstring() to highlight the text";

  if (probe.kind === "search") {
    const occurrences = index.search(probe.pattern);
    for (const start of occurrences) mark(start, start + probe.pattern.length, "hot");
    caption =
      occurrences.length === 0
        ? `"${probe.pattern}" does not occur in the text`
        : `${occurrences.length} occurrence(s) of "${probe.pattern}" at ${occurrences.slice(0, 8).join(", ")}${occurrences.length > 8 ? ", …" : ""} — hot cells`;
  } else if (probe.kind === "repeat") {
    const info = repeatInfo(index);
    if (info) {
      mark(info.start, info.start + info.length, "hot");
      mark(info.other, info.other + info.length, "good");
      caption = `longest repeated substring "${info.text}" (${info.length} chars) at ${info.start} (hot) and ${info.other} (green)`;
    } else {
      caption = "no character repeats in this text";
    }
  } else if (probe.kind === "lcp") {
    mark(probe.i, probe.i + probe.length, "hot");
    mark(probe.j, probe.j + probe.length, "good");
    caption = `lcp(${probe.i}, ${probe.j}) = ${probe.length} — shared prefix hot at ${probe.i}, green at ${probe.j}`;
  } else if (probe.kind === "common") {
    mark(probe.startA, probe.startA + probe.length, "hot");
    caption =
      probe.length === 0
        ? "no common substring with the other text"
        : `longest common substring with the other text: ${probe.length} chars at ${probe.startA} in this text (hot) and ${probe.startB} in the other`;
  }

  const cells: SequenceCellInput[] = [...text].map((char, position) => {
    const highlight = tones.get(position);
    return {
      label: char === terminator ? "␀" : displayChar(char),
      tone: highlight?.tone ?? "dim",
      title: highlight
        ? `position ${position} — ${highlight.tone === "hot" ? "primary" : "secondary"} occurrence`
        : `position ${position}`,
    };
  });
  return { cells, caption, extra: [...tones.keys()].sort((left, right) => left - right) };
}

/* -------------------------------------------------------------------------- */
/* BWT column                                                                  */
/* -------------------------------------------------------------------------- */

export interface BwtRow {
  i: number;
  last: string;
  /** Suffix start for this BWT row (null for the sentinel row). */
  start: number | null;
}

export interface BwtView {
  last: string;
  primaryIndex: number;
  primaryRow: number;
  rows: BwtRow[];
  circle: string;
}

/** The full `bwt()` last column, including the sentinel row, with the suffix-0 row marked. */
export function bwtView(index: SuffixIndexLike): BwtView {
  const { last, primaryIndex } = index.bwt();
  const suffixArray = index.suffixArray();
  const rows: BwtRow[] = [];
  for (let i = 0; i < last.length; i += 1) {
    rows.push({
      i,
      last: displayChar(last[i]),
      start: i === 0 ? null : (suffixArray[i - 1] ?? null),
    });
  }
  let primaryRow = -1;
  for (let i = 0; i < suffixArray.length; i += 1) {
    if (suffixArray[i] === 0) {
      primaryRow = i;
      break;
    }
  }
  return {
    last: displayText(last, "\0"),
    primaryIndex,
    primaryRow,
    rows,
    circle: `${displayText(index.text, "\0")}␀ → ${displayText(last, "\0")}`,
  };
}
