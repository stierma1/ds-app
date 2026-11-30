/**
 * LCPArray — the Kasai longest-common-prefix array as a first-class index.
 *
 * Visualization: the LCP column is the point, so the page shows the neighbour pairs that produce it
 * (`SA[i-1]` vs `SA[i]` plus their shared prefix) and highlights the largest value, which is
 * exactly the longest repeated substring.
 */
import { LCPArray } from "@ds/suffix/index.ts";
import { defineStructure } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import { renderGrid, renderSequence } from "../../viz/index.ts";
import type { GridValue } from "../../viz/index.ts";
import { renderSections } from "./sections.ts";
import { suffixMethods, suffixState, suffixStatics } from "./shared.ts";
import { displayChar, probeOf, repeatInfo, searchTrace, suffixRows, textCells } from "./table.ts";

const SEED_TEXT = "mississippi";

const NOTE =
  "LCP[i] is the length of the longest common prefix of the two ADJACENT suffixes SA[i-1] and SA[i] — that is what the Kasai pass computes in O(n), and it is why the first row is always 0. The pairs table shows both suffixes and the shared prefix so the number is checkable by eye; the largest LCP is the longest repeated substring, highlighted in the text strip and in both tables. `lcp(i, j)` for arbitrary positions is answered by an RMQ over this array (built lazily); run it to highlight the two suffixes.";

export const lcpArray = defineStructure<LCPArray>({
  meta: {
    id: "lcp-array",
    name: "LCPArray",
    module: "suffix",
    phase: 5,
    family: "Suffix-index companion array",
    summary:
      "Kasai longest-common-prefix array paired with a suffix array: LCP[i] is the shared prefix length of the neighbouring suffixes SA[i-1] and SA[i], computed in linear time.",
    useCases:
      "Reach for an LCP array whenever prefix relationships between suffixes are the question: finding the longest repeated substring, enumerating distinct substrings (n(n+1)/2 minus the LCP sum), LZ77-style factorization, approximate matching, and the backward search of an FM-index. On its own it answers adjacent-prefix queries in O(1), and with a sparse-table RMQ it answers lcp(i, j) for arbitrary suffixes in O(1) after O(n log n) preprocessing — the same information a suffix tree encodes in its internal node depths, but in a flat integer array. Compared with a suffix tree the array is compact and cache-friendly but cannot enumerate a subtree of occurrences directly; compared with recomputing prefixes it turns O(m) per query into O(1). Text indexing libraries usually ship the pair: suffix array for locating, LCP for measuring.",
    complexity: [
      { operation: "construction", bound: "O(n)", note: "Kasai's pass over the suffix array and text" },
      { operation: "LCP[i] lookup", bound: "O(1)", note: "adjacent suffixes only" },
      { operation: "lcp(i, j) arbitrary", bound: "O(1)", note: "sparse-table RMQ, built lazily at O(n log n)" },
      { operation: "longestRepeatedSubstring", bound: "O(n)", note: "scan for the maximum LCP" },
      { operation: "distinct substrings", bound: "O(n)", note: "n(n+1)/2 − Σ LCP" },
      { operation: "contains / count / search", bound: "O(m log n)", note: "inherited from the suffix array" },
      { operation: "space", bound: "O(n log n)", note: "the array is 4n bytes; the lazy RMQ adds the log factor" },
    ],
    caveats: [
      "LCP[0] is always 0 — there is no row before the first suffix.",
      "The text is FIXED at construction: there is no insert; clear() destroys the text.",
      "The RMQ sparse table is built lazily on the first lcp(i, j) call, so that first call is more expensive.",
      "LCPArray always builds with SA-IS; deserializing a record built with doubling throws TypeError.",
      "The empty pattern throws RangeError, as on every suffix index.",
    ],
    state: "index",
    tags: ["lcp", "kasai", "suffix array", "repeated substring", "fm-index"],
  },

  factory: {
    create: () => new LCPArray(SEED_TEXT),
    initialState:
      'Built over "mississippi". The largest LCP is 4 ("issi"), which repeats at 1 and 4 — run longestRepeatedSubstring() and watch both regions light up.',
  },

  methods: suffixMethods<LCPArray>(),

  statics: suffixStatics<LCPArray>({
    label: "LCPArray",
    create: (text, options) =>
      new LCPArray(text, {
        terminator: options.terminator,
        alphabet: options.alphabet as "unicode" | "ascii" | "binary" | undefined,
      }),
    deserialize: (json) => LCPArray.deserialize(json),
  }),

  visualizer: {
    view: "LCP pairs · suffix table · text",
    note: NOTE,
    render(host, index) {
      const probe = probeOf(index);
      const strip = textCells(index, probe);
      const rows = suffixRows(index);
      const repeat = repeatInfo(index);
      const trace = probe.kind === "search" ? searchTrace(index, probe.pattern) : null;

      const lcp = index.lcpArray();
      let maxLcp = 0;
      for (const value of lcp) if (value > maxLcp) maxLcp = value;
      const maxRows: number[] = [];
      for (let row = 1; row < lcp.length; row += 1) {
        if (lcp[row] === maxLcp && maxLcp > 0) maxRows.push(row);
      }

      const pairRows: GridValue[][] = [];
      for (let row = 1; row < rows.length; row += 1) {
        const previous = rows[row - 1] as (typeof rows)[number];
        const current = rows[row] as (typeof rows)[number];
        pairRows.push([
          row,
          previous.start,
          current.start,
          current.lcp,
          current.lcp === 0 ? "—" : index.text.slice(current.start, current.start + current.lcp),
        ]);
      }

      const tableRows: GridValue[][] = rows.map((row) => [
        row.i,
        row.suffix,
        row.start,
        row.lcp,
        displayChar(row.bwt),
      ]);

      const sections = [
        {
          id: "text",
          title: `text "${index.text}" (${index.textLength} code units)`,
          render: (section: HTMLElement) =>
            renderSequence(section, strip.cells, {
              indices: true,
              maxCells: 80,
              caption: strip.caption,
              emptyLabel: "empty text",
            }),
        },
        {
          id: "pairs",
          title: `adjacent-suffix pairs · LCP[i] = lcp(SA[i-1], SA[i]) · max LCP = ${maxLcp}${repeat ? ` ("${repeat.text}")` : ""}`,
          render: (section: HTMLElement) =>
            renderGrid(section, pairRows, {
              headers: ["i", "SA[i-1]", "SA[i]", "LCP[i]", "shared prefix"],
              highlightRows: maxRows.map((row) => row - 1),
              caption: repeat
                ? `the highlighted pair(s) produce the longest repeat "${repeat.text}" (${repeat.length} chars, occurrences at ${repeat.start} and ${repeat.other})`
                : "no suffix shares a prefix with its neighbour",
              maxRows: 60,
              emptyLabel: "text shorter than 2 characters",
            }),
        },
        {
          id: "table",
          title: `suffix table · search(prefix) still binary-searches SA · ${trace ? `search("${trace.pattern}") → rows [${trace.lo}, ${trace.hi})` : "run search(pattern) to highlight a range"}`,
          render: (section: HTMLElement) =>
            renderGrid(section, tableRows, {
              headers: ["i", "suffix", "SA[i]", "LCP[i]", "BWT"],
              highlightRows: trace
                ? Array.from({ length: trace.count }, (_value, offset) => trace.lo + offset)
                : maxRows,
              caption:
                "LCP[i] measures against the previous row; that is the whole array — no comparisons between non-adjacent suffixes are stored",
              maxRows: 60,
              emptyLabel: "empty text",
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
    const lcp = index.lcpArray();
    let maxLcp = 0;
    for (const value of lcp) if (value > maxLcp) maxLcp = value;
    return suffixState(index, [
      { label: "LCP rows", value: String(lcp.length), hint: "one per suffix; LCP[0] = 0" },
      {
        label: "distinct substrings",
        value: String((index.textLength * (index.textLength + 1)) / 2 - lcp.reduce((sum, value) => sum + value, 0)),
        hint: "n(n+1)/2 − Σ LCP",
      },
      { label: "max LCP row(s)", value: maxLcp === 0 ? "—" : String(lcp.filter((value) => value === maxLcp).length) },
    ]);
  },
});
