/**
 * SuffixArray — the canonical string index: sorted suffixes + binary search.
 *
 * Visualization is the module's richest: the text strip with hit regions, the suffix table
 * (`i | suffix | SA[i] | LCP[i] | BWT`), the binary-search narrowing that produces the matching
 * SA range, and the full BWT last column with its primary index. Every number comes from the
 * instance's public accessors.
 */
import { SuffixArray } from "@ds/suffix/index.ts";
import { defineStructure } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import { renderGrid, renderSequence } from "../../viz/index.ts";
import type { GridValue } from "../../viz/index.ts";
import { renderSections } from "./sections.ts";
import { suffixMethods, suffixState, suffixStatics } from "./shared.ts";
import {
  bwtView,
  displayChar,
  probeOf,
  repeatInfo,
  searchTrace,
  suffixRows,
  textCells,
} from "./table.ts";

const SEED_TEXT = "banana";

const NOTE =
  "Every row is computed from the live instance's public accessors: `suffix` is text.slice(SA[i]), SA and LCP come from suffixArray()/lcpArray(), and the BWT column is the symbol before each suffix (the sentinel ␀ for suffix 0). search(pattern) is two binary searches over this table — the trace section records each probe so you can watch [lo, hi) narrow, and those rows are highlighted. Nothing here is reconstructed or invented.";

export const suffixArray = defineStructure<SuffixArray>({
  meta: {
    id: "suffix-array",
    name: "SuffixArray",
    module: "suffix",
    phase: 5,
    family: "Sorted-suffix index",
    summary:
      "All suffixes of a fixed text sorted lexicographically and stored as their start offsets, so any pattern is found by two binary searches instead of a scan.",
    useCases:
      "Reach for a suffix array when a large text must answer many substring queries and memory matters: it needs one integer per character (4n bytes) instead of the roughly 20n bytes a pointer-based suffix tree spends on nodes, yet it still answers contains/count/search in O(m log n) and fuels the same downstream algorithms — BWT construction, LCP-based repeats, genome alignment, plagiarism detection. The trade-off against a suffix tree is query flexibility: a tree finds a pattern in O(m) and gives you the subtree of occurrences directly, while an array pays a log factor for the binary search and then walks a contiguous range; against a plain scan or an index of hashes it wins decisively once the text is large and queries repeat. Construction is the cost: SA-IS builds in O(n) but is intricate, while prefix doubling is O(n log n) and much easier to trust. Choose the array when the text is fixed and memory is the binding constraint; choose the tree when you need O(m) navigation or tree-shaped queries.",
    complexity: [
      { operation: "construction (sais)", bound: "O(n)", note: "the default; linear but intricate" },
      { operation: "construction (doubling)", bound: "O(n log n)", note: "selectable via the algorithm option" },
      { operation: "contains / count / search", bound: "O(m log n)", note: "two binary searches; search also sorts the hits" },
      { operation: "lcp(i, j)", bound: "O(1)", note: "RMQ over the LCP array, built lazily" },
      { operation: "longestRepeatedSubstring", bound: "O(n)", note: "max adjacent LCP" },
      { operation: "longestCommonSubstring", bound: "O(n + m)", note: "one pass over both texts' suffix arrays" },
      { operation: "bwt", bound: "O(n)", note: "last column of the sorted rotations" },
      { operation: "space", bound: "O(n)", note: "one 32-bit offset per character (plus the LCP array)" },
    ],
    caveats: [
      "The text is FIXED at construction: there is no insert. clear() destroys the text; build a new index to change it.",
      "The empty pattern throws RangeError, and a pattern outside the configured alphabet throws too.",
      "Binary search costs O(m log n); a suffix tree answers the same query in O(m).",
      "The suffix starting at n (the empty suffix before the sentinel) is excluded from the n-row table.",
      "search() returns offsets sorted ascending by position, not in suffix-array order.",
    ],
    state: "index",
    tags: ["suffix array", "string index", "full-text search", "binary search", "bwt"],
  },

  factory: {
    create: () => new SuffixArray(SEED_TEXT),
    initialState:
      'Built over "banana" with SA-IS. Search "ana" to see the two suffix-array rows [1, 3) highlighted, or try longestRepeatedSubstring() and bwt().',
  },

  methods: suffixMethods<SuffixArray>(),

  statics: suffixStatics<SuffixArray>({
    label: "SuffixArray",
    algorithm: true,
    create: (text, options) =>
      new SuffixArray(text, {
        algorithm: options.algorithm as "doubling" | "sais" | undefined,
        terminator: options.terminator,
        alphabet: options.alphabet as "unicode" | "ascii" | "binary" | undefined,
      }),
    deserialize: (json) => SuffixArray.deserialize(json),
  }),

  visualizer: {
    view: "Text · suffix table · search trace · BWT",
    note: NOTE,
    render(host, index) {
      const probe = probeOf(index);
      const strip = textCells(index, probe);
      const trace = probe.kind === "search" ? searchTrace(index, probe.pattern) : null;
      const repeat = repeatInfo(index);
      const rows = suffixRows(index);
      const bwt = bwtView(index);

      const tableRows: GridValue[][] = rows.map((row) => [
        row.i,
        row.suffix,
        row.start,
        row.lcp,
        displayChar(row.bwt),
      ]);
      const highlightRows = trace
        ? Array.from({ length: trace.count }, (_value, offset) => trace.lo + offset)
        : probe.kind === "repeat" && repeat
          ? [repeat.row - 1, repeat.row]
          : [];
      const highlightCells: Array<readonly [number, number]> = [];
      if (probe.kind === "repeat" && repeat) highlightCells.push([repeat.row, 3]);
      if (trace) for (const row of highlightRows) highlightCells.push([row, 1]);

      const sections = [
        {
          id: "text",
          title: `text "${index.text}" (${index.textLength} code units) — suffixes are indexed with a sentinel ␀`,
          render: (section: HTMLElement) =>
            renderSequence(section, strip.cells, {
              indices: true,
              maxCells: 80,
              caption: strip.caption,
              emptyLabel: "empty text",
            }),
        },
        {
          id: "table",
          title: `suffix table · ${rows.length} rows · suffix = text.slice(SA[i]), LCP[i] vs the previous row`,
          render: (section: HTMLElement) =>
            renderGrid(section, tableRows, {
              headers: ["i", "suffix", "SA[i]", "LCP[i]", "BWT"],
              highlightRows,
              highlightCells,
              caption: trace
                ? `search("${trace.pattern}") → rows [${trace.lo}, ${trace.hi}) = ${trace.count} occurrence(s)`
                : probe.kind === "repeat" && repeat
                  ? `largest adjacent LCP is at row ${repeat.row}: "${repeat.text}" (${repeat.length} chars)`
                  : "rows are suffix-array order; run search(pattern) to highlight the matching range",
              maxRows: 60,
              emptyLabel: "empty text",
            }),
        },
        {
          id: "trace",
          title: trace
            ? `binary-search narrowing for "${trace.pattern}" · result range [${trace.lo}, ${trace.hi}) · ${trace.steps.length} probe(s)`
            : "binary-search narrowing — run search(pattern) to record the probes",
          render: (section: HTMLElement) =>
            renderGrid(
              section,
              (trace?.steps ?? []).map((step) => [
                step.phase,
                step.lo,
                step.mid,
                step.hi,
                step.start,
                step.suffix,
                step.verdict,
              ]),
              {
                headers: ["phase", "lo", "mid", "hi", "SA[mid]", "suffix @ mid", "compare"],
                caption:
                  "lower bound then upper bound: each row is one probe of the O(m log n) search; below moves lo up, above moves hi down, match means the suffix starts with the pattern",
                maxRows: 48,
                emptyLabel: "no search yet",
              },
            ),
        },
        {
          id: "bwt",
          title: `Burrows–Wheeler last column · ${bwt.rows.length} rows (textLength + 1) · primaryIndex ${bwt.primaryIndex}`,
          render: (section: HTMLElement) =>
            renderGrid(
              section,
              bwt.rows.map((row) => [row.i, row.last, row.start === null ? "∅ (sentinel)" : row.start]),
              {
                headers: ["row", "last[row]", "suffix start"],
                highlightRows: [bwt.primaryIndex],
                caption: `last = "${bwt.last}" · primaryIndex ${bwt.primaryIndex} is the row of the suffix starting at 0 (highlighted); this is the transform a BWT compressor would store`,
                maxRows: 60,
                emptyLabel: "empty text",
              },
            ),
        },
      ];

      renderSections(host, sections);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (index): readonly SnapshotField[] =>
    suffixState(index, [
      {
        label: "algorithm",
        value: index.algorithm === "sais" ? "sais (SA-IS, O(n))" : "doubling (O(n log n))",
        hint: "chosen at construction; use the static constructor to switch",
      },
    ]),
});
