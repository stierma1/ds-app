/**
 * FMIndex — the compressed self-index: BWT + C[] + sampled suffix array, searched backwards.
 *
 * Visualization is the point of this page. It draws the BWT last column L with the first column F
 * beside it, the C[] table (where each symbol's block of rows begins), periodic rank checkpoints,
 * and then the backward search itself: the pattern is consumed right to left and `[lo, hi)` narrows
 * one character at a time. The LF walk section shows how a matched row becomes a text offset.
 *
 * Read vs reconstructed: `bwt()` supplies L and the primary row; F, C[], rank, the row -> suffix
 * start column, the backward-search trace and the LF walk are recomputed in the demo with the
 * standard formulas (see fm-table.ts). The class keeps those directories inside a wavelet tree and
 * does not expose them, so nothing here pretends to read a stored C[] or a stored rank checkpoint.
 */
import { FMIndex } from "@ds/suffix/index.ts";
import { defineStructure } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import { renderGrid, renderSequence } from "../../viz/index.ts";
import type { GridValue } from "../../viz/index.ts";
import { renderSections } from "./sections.ts";
import { suffixMethods, suffixState, suffixStatics } from "./shared.ts";
import {
  backwardSearch,
  fmLayout,
  locateWalks,
  rank,
} from "./fm-table.ts";
import { displayChar, probeOf, textCells } from "./table.ts";

const SEED_TEXT = "mississippi";

const NOTE =
  "L and primaryIndex are read from bwt(); F, C[], the rank checkpoints, the row→suffix-start column, the backward-search trace and the LF walk are recomputed in the demo from that last column (C then rank then LF), because FMIndex keeps them inside a wavelet tree with no public accessor. Counts agree with the class: the trace's final width equals count(pattern), and the LF walk's located offsets equal search(pattern). The row order is rebuilt by sorting the suffixes of text + terminator, which is the same order the class builds.";

export const fmIndex = defineStructure<FMIndex>({
  meta: {
    id: "fm-index",
    name: "FMIndex",
    module: "suffix",
    phase: 5,
    family: "Compressed self-index",
    summary:
      "A Burrows–Wheeler transform stored in a wavelet tree, with a cumulative symbol table and sampled suffix array, so a pattern is counted by walking it backwards through rank queries and located through the LF mapping.",
    useCases:
      "Reach for an FM-index when a large text must be searched many times and the text itself should not have to be kept: it is a self-index, so the BWT plus sampled positions answer count and locate without the original string, and it occupies roughly n log σ bits instead of the 4n bytes a suffix array needs — the difference between a human genome fitting in memory or not. It is the standard engine behind full-text search on compressed corpora, compressed read aligners in bioinformatics (Bowtie and friends), and space-efficient text mining where the index has to travel with the data. The trade-off against the suffix array is asymmetric: counting is actually cheaper (O(m log σ) backward search instead of two O(m log n) binary searches) and needs far less space, but locate pays for it — each reported row is walked backwards through the LF mapping to a sampled suffix position, so reporting k occurrences costs O(k · sampleRate) on top of the count. Choose the FM-index when memory is the binding constraint or the text must be discarded; choose a plain suffix array when you will locate nearly every match and want the simplest, fastest reporting path. It also needs the BWT, so a transform must be built and a terminator chosen, which a suffix array does not require.",
    complexity: [
      { operation: "construction", bound: "O(n log σ)", note: "SA-IS over the text plus the BWT wavelet tree" },
      { operation: "count(pattern)", bound: "O(m log σ)", note: "one backward step per character; no locate" },
      { operation: "contains(pattern)", bound: "O(m log σ)", note: "backward search with early exit" },
      { operation: "search(pattern)", bound: "O(m log σ + k · sampleRate)", note: "count, then one LF walk per matched row" },
      { operation: "locate (per row)", bound: "O(log σ + sampleRate)", note: "LF walk to the nearest sampled suffix-array row" },
      { operation: "bwt", bound: "O(n log σ)", note: "walks the wavelet tree row by row" },
      { operation: "lcp(i, j)", bound: "O(1)", note: "inherited RMQ over the Kasai LCP array" },
      { operation: "space", bound: "O(n log σ) bits + O(n / sampleRate) offsets", note: "the BWT is compressed; sampled positions are the locate index" },
    ],
    caveats: [
      "count() never looks at the text, but locate (search) costs extra: each row is walked through LF to a sampled position, every min(32, n+1) suffixes.",
      "The text is IMMUTABLE: there is no insert, and clear() destroys the text and rebuilds the index empty.",
      "A terminator is part of the alphabet and appears in the BWT; it must not occur in the text, and patterns containing it are rejected.",
      "The empty pattern throws RangeError, and a pattern outside the configured alphabet throws too.",
      "search() returns offsets sorted ascending; the matched rows are not in text order, so locate sorts them.",
    ],
    state: "index",
    tags: ["fm-index", "bwt", "backward search", "rank", "select", "self-index", "compressed index", "full-text search"],
  },

  factory: {
    create: () => new FMIndex(SEED_TEXT),
    initialState:
      'Built over "mississippi" (12 BWT rows, 4 symbols plus ␀). Search "ssi" to watch [lo, hi) narrow from the right, or try count("issi") and then search("issi") to see locate walk LF back to a sampled row.',
  },

  methods: suffixMethods<FMIndex>(),

  statics: suffixStatics<FMIndex>({
    label: "FMIndex",
    create: (text, options) =>
      new FMIndex(text, {
        terminator: options.terminator,
        alphabet: options.alphabet as "unicode" | "ascii" | "binary" | undefined,
      }),
    deserialize: (json) => FMIndex.deserialize(json),
  }),

  visualizer: {
    view: "BWT · C[] · rank checkpoints · backward search · LF locate",
    note: NOTE,
    render(host, index) {
      const probe = probeOf(index);
      const pattern = probe.kind === "search" ? probe.pattern : null;
      const layout = fmLayout(index);
      const strip = textCells(index, probe);
      const trace = pattern === null ? null : backwardSearch(layout, pattern);
      const walks = trace && trace.count > 0 ? locateWalks(layout, trace.lo, trace.hi) : [];
      const highlightRows = trace ? Array.from({ length: trace.count }, (_v, k) => trace.lo + k) : [];
      const checkpointStep = Math.max(1, Math.ceil(layout.length / 8));
      const checkpointPositions: number[] = [];
      for (let position = 0; position <= layout.length; position += checkpointStep) checkpointPositions.push(position);
      if (checkpointPositions[checkpointPositions.length - 1] !== layout.length) checkpointPositions.push(layout.length);

      const bwtRows: GridValue[][] = layout.rows.map((row) => [
        row.i,
        displayChar(row.first),
        displayChar(row.last),
        row.terminatorOnly ? `${row.start} (␀ only)` : row.start,
        row.sampled ? "✓ locate stop" : "",
      ]);

      const symbols = layout.symbols;
      const cRows: GridValue[][] = symbols.map((symbol) => [
        symbol.char === layout.terminator ? "␀ (terminator)" : displayChar(symbol.char),
        symbol.count,
        symbol.base,
        `${symbol.base} … ${symbol.base + symbol.count - 1}`,
      ]);

      const rankRows: GridValue[][] = checkpointPositions.map((position) => [
        position,
        ...symbols.map((symbol) => rank(layout, symbol.char, position)),
      ]);

      const traceRows: GridValue[][] = (trace?.steps ?? []).map((step) => [
        step.step,
        displayChar(step.char),
        step.lo,
        step.hi,
        step.rankLo,
        step.rankHi,
        step.base,
        step.nextLo,
        step.nextHi,
        step.dead ? "∅ empty" : step.nextHi - step.nextLo,
      ]);

      const locateRows: GridValue[][] = walks.map((walk) => [
        walk.row,
        layout.rows[walk.row]?.terminatorOnly ? `${walk.start} (␀ only)` : walk.start,
        walk.path.join(" → "),
        walk.steps,
        walk.located,
      ]);

      const sections = [
        {
          id: "text",
          title: `text "${index.text}" (${index.textLength} code units) + terminator ␀ — matches from search() are hot`,
          render: (section: HTMLElement) =>
            renderSequence(section, strip.cells, {
              indices: true,
              maxCells: 80,
              caption: strip.caption,
              emptyLabel: "empty text",
            }),
        },
        {
          id: "bwt",
          title: `BWT last column L with the first column F · ${layout.length} rows (textLength + 1) · primaryIndex ${layout.primaryIndex}`,
          render: (section: HTMLElement) =>
            renderGrid(section, bwtRows, {
              headers: ["row", "F[row]", "L[row] = BWT", "suffix start", "sampled"],
              highlightRows: [...new Set([layout.primaryIndex, ...highlightRows])],
              highlightCells: highlightRows.map((row) => [row, 2] as const),
              caption:
                (trace
                  ? `search("${trace.pattern}") → rows [${trace.lo}, ${trace.hi}) = ${trace.count} occurrence(s), L cells highlighted. `
                  : "run search(pattern) to highlight the matched rows. ") +
                `F is L sorted, and row ${layout.primaryIndex} (highlighted) is the suffix starting at 0.`,
              maxRows: 80,
              emptyLabel: "empty text",
            }),
        },
        {
          id: "c",
          title: `C[] table · the first row of each symbol's block in F (${symbols.length} symbols including ␀)`,
          render: (section: HTMLElement) =>
            renderGrid(section, cRows, {
              headers: ["symbol", "count in L", "C[symbol]", "rows"],
              caption:
                "C[symbol] is where that symbol's rows begin in the first column: after ranking, row = C[c] + rank(c, row). This is the table the backward search indexes into.",
              maxRows: 40,
              emptyLabel: "no symbols",
            }),
        },
        {
          id: "rank",
          title: `rank checkpoints · rank(c, p) = occurrences of c in L[0, p) · every ${checkpointStep} rows`,
          render: (section: HTMLElement) =>
            renderGrid(section, rankRows, {
              headers: ["p", ...symbols.map((symbol) => `rank(${symbol.char === layout.terminator ? "␀" : displayChar(symbol.char)})`)],
              highlightRows: checkpointPositions.map((_position, i) => i).filter((i) => checkpointPositions[i] === layout.length),
              caption:
                "Reconstructed prefix counts over L, not the class's stored wavelet directories. A real FM-index keeps these at block granularity and adds a running rank inside the block, which is why a query costs O(log σ) rather than O(n).",
              maxRows: 40,
              emptyLabel: "empty text",
            }),
        },
        {
          id: "trace",
          title: trace
            ? trace.absent
              ? `backward search for "${trace.pattern}" · stops early, no occurrence`
              : `backward search for "${trace.pattern}" · [lo, hi) = [${trace.lo}, ${trace.hi}) · width ${trace.count}`
            : "backward search — run count(pattern) or search(pattern) to record the narrowing",
          render: (section: HTMLElement) =>
            renderGrid(section, traceRows, {
              headers: ["step", "char", "lo", "hi", "rank(c, lo)", "rank(c, hi)", "C[c]", "new lo", "new hi", "width"],
              caption:
                "The pattern is consumed right to left: [lo, hi) ← [C[c] + rank(c, lo), C[c] + rank(c, hi)). An empty interval means the pattern is absent — that early exit is the whole reason count is O(m log σ).",
              maxRows: 40,
              emptyLabel: "no search yet",
            }),
        },
        {
          id: "locate",
          title: walks.length > 0
            ? `locate · LF walk from each matched row to a sampled position (sample rate ${layout.sampleRate})`
            : `locate · LF walk to a sampled row (sample rate ${layout.sampleRate}) — run search(pattern) on a hit`,
          render: (section: HTMLElement) =>
            renderGrid(section, locateRows, {
              headers: ["matched row", "suffix start", "LF walk", "steps", "located offset"],
              caption:
                "LF(row) = C[L[row]] + rank(L[row], row) maps a row to the suffix one character shorter. locate walks until it hits a sampled position, then adds the number of steps — that walk is why locate costs more than count.",
              maxRows: 40,
              emptyLabel: "no hit yet",
            }),
        },
      ];

      renderSections(host, sections);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (index): readonly SnapshotField[] => {
    const layout = fmLayout(index);
    const probe = probeOf(index);
    const trace = probe.kind === "search" ? backwardSearch(layout, probe.pattern) : null;
    return suffixState(index, [
      {
        label: "BWT rows",
        value: `${layout.length} = textLength + 1`,
        hint: "one row per suffix of the text plus its terminator",
      },
      {
        label: "alphabet",
        value: `${layout.symbols.length} symbols incl. ␀`,
        hint: "C[] has one entry per symbol",
      },
      {
        label: "sample rate",
        value: String(layout.sampleRate),
        hint: "min(32, BWT rows): locate walks at most this many LF steps",
      },
      {
        label: "last count",
        value: trace ? `"${trace.pattern}" → ${trace.count} in [${trace.lo}, ${trace.hi})` : "—",
        hint: "the backward-search interval the visualization is showing",
      },
    ]);
  },
});
