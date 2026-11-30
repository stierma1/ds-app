/**
 * SuffixTree — Ukkonen's suffix tree over a fixed text.
 *
 * Visualization: the real tree. Edge labels are not stored by the implementation (an edge is a
 * `[start, end]` range into the text), so the drawing recovers each label by slicing the public
 * `text`; leaves run to the sentinel and are drawn with ␀. Search highlights the nodes the pattern
 * walk visits, and the suffix table below lets you cross-check the same ranges against the array.
 */
import { SuffixTree } from "@ds/suffix/index.ts";
import { defineStructure } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import { renderGrid, renderSequence, renderTree } from "../../viz/index.ts";
import type { GridValue } from "../../viz/index.ts";
import { renderSections } from "./sections.ts";
import { readTreeRoot, treeSpec } from "./nodes.ts";
import { suffixMethods, suffixState, suffixStatics } from "./shared.ts";
import { displayChar, probeOf, repeatInfo, searchTrace, suffixRows, textCells, terminatorOf } from "./table.ts";

const SEED_TEXT = "banana";

const NOTE =
  "The real Ukkonen suffix tree read from the instance's private `root` field. An edge is stored as a [start, end] range into the text, so each node caption is the recovered edge label (leaves end at the sentinel, drawn ␀); the badge is the number of leaves below an internal node, or the suffix start for a leaf. Searching a pattern is one walk that consumes whole edges and can end inside one — those nodes are highlighted. Labels longer than 8 characters are truncated in the drawing. If `root` were unavailable the page falls back to the suffix table, which is still exact.";

export const suffixTree = defineStructure<SuffixTree>({
  meta: {
    id: "suffix-tree",
    name: "SuffixTree",
    module: "suffix",
    phase: 5,
    family: "Compressed suffix trie",
    summary:
      "Ukkonen's suffix tree: every suffix of a fixed text becomes a leaf, shared prefixes become internal nodes, and a substring query walks down the tree in O(m) while each node caches how many occurrences it represents.",
    useCases:
      "Reach for a suffix tree when substring queries must be answered in O(m) with no log factor, and when the query is naturally tree-shaped: find a pattern and immediately get its subtree of occurrences, its longest extension, all maximal repeats, or the longest common substring of two texts. Because edge labels are substrings of the text rather than copied strings, the whole structure is O(n) edges for O(n) text; Ukkonen builds it in linear time by extending online as characters arrive. The trade-off against a suffix array is memory and engineering: a suffix tree spends roughly 20n bytes on node objects and pointers versus 4n for the array, and the construction is famously subtle, which is why many systems store an array plus an LCP array and emulate the tree. Choose the tree when the query itself is a tree traversal and the text is small enough to fit; choose the array when memory or simplicity dominates.",
    complexity: [
      { operation: "construction (Ukkonen)", bound: "O(n)", note: "online extension, amortized constant per character" },
      { operation: "contains", bound: "O(m)", note: "follow edges; no binary search, no log factor" },
      { operation: "count", bound: "O(m)", note: "read the matched node's cached leaf count" },
      { operation: "search", bound: "O(m + k log k)", note: "collect the subtree's leaves, then sort the offsets" },
      { operation: "lcp(i, j)", bound: "O(1)", note: "RMQ over the same LCP array the array variant uses" },
      { operation: "longestRepeatedSubstring", bound: "O(n)", note: "deepest internal node" },
      { operation: "space", bound: "O(n)", note: "≈ 20 bytes per character in a pointer representation" },
      { operation: "suffix array cross-check", bound: "O(n)", note: "finish() derives the SA by walking the leaves in order" },
    ],
    caveats: [
      "The text is FIXED at construction: suffixes are added by rebuilding, there is no insert.",
      "Edge labels are [start, end] ranges, so the drawing recovers them from `text` and truncates at 8 characters.",
      "The empty pattern throws RangeError; a pattern outside the alphabet throws RangeError.",
      "The tree has n+1 leaves including the sentinel suffix; search() filters the sentinel leaf out of its results.",
      "Node access is private; this adapter reads `root` defensively and falls back to the suffix table.",
    ],
    state: "index",
    tags: ["suffix tree", "ukkonen", "string index", "longest common substring", "bioinformatics"],
  },

  factory: {
    create: () => new SuffixTree(SEED_TEXT),
    initialState:
      'Built over "banana" with Ukkonen\'s algorithm. Every leaf is a suffix; the sentinel leaf is drawn ␀. Search "ana" to walk two edges, or run longestRepeatedSubstring() to light up the two "ana" leaves.',
  },

  methods: suffixMethods<SuffixTree>(),

  statics: suffixStatics<SuffixTree>({
    label: "SuffixTree",
    create: (text, options) =>
      new SuffixTree(text, {
        terminator: options.terminator,
        alphabet: options.alphabet as "unicode" | "ascii" | "binary" | undefined,
      }),
    deserialize: (json) => SuffixTree.deserialize(json),
  }),

  visualizer: {
    view: "Suffix tree (real edges) · suffix table",
    note: NOTE,
    render(host, index) {
      const root = readTreeRoot(index);
      const probe = probeOf(index);
      const terminator = terminatorOf(index);
      const strip = textCells(index, probe);
      const rows = suffixRows(index);
      const repeat = repeatInfo(index);
      const trace = probe.kind === "search" ? searchTrace(index, probe.pattern) : null;

      const tableRows: GridValue[][] = rows.map((row) => [
        row.i,
        row.suffix,
        row.start,
        row.lcp,
        displayChar(row.bwt),
      ]);

      const sections = [];
      if (!root) {
        sections.push({
          id: "fallback",
          title: "Suffix-tree nodes unavailable — the exact suffix table replaces the drawing",
          render: (section: HTMLElement) =>
            renderGrid(section, tableRows, {
              headers: ["i", "suffix", "SA[i]", "LCP[i]", "BWT"],
              maxRows: 60,
              emptyLabel: "empty text",
            }),
        });
      } else {
        const view = treeSpec(root, index.text, terminator, {
          pattern: probe.kind === "search" ? probe.pattern : undefined,
          leafStarts:
            probe.kind === "repeat" && repeat ? [repeat.start, repeat.other] : undefined,
          maxNodes: 200,
        });
        sections.push({
          id: "tree",
          title: `suffix tree · ${view.nodes} node(s) · ${view.leaves} leaf/leaves · depth ${view.depth}${view.truncated ? " · capped" : ""}`,
          render: (section: HTMLElement) =>
            renderTree(section, view.spec, {
              maxNodes: 200,
              caption:
                probe.kind === "search"
                  ? `search("${probe.pattern}") walked ${view.matchedLeaves} matching node(s) — whole edges at a time, possibly ending inside one`
                  : probe.kind === "repeat" && repeat
                    ? `longest repeat "${repeat.text}" — the two occurrences are the highlighted leaves @${repeat.start} and @${repeat.other}`
                    : "badge on an internal node = leaves below it (occurrence count); badge on a leaf = suffix start",
            }),
        });
      }

      sections.push({
        id: "text",
        title: `text "${index.text}" (${index.textLength} code units)`,
        render: (section: HTMLElement) =>
          renderSequence(section, strip.cells, {
            indices: true,
            maxCells: 80,
            caption: strip.caption,
            emptyLabel: "empty text",
          }),
      });

      sections.push({
        id: "table",
        title: `suffix array cross-check · the tree's leaves in order produce this SA${trace ? ` · search("${trace.pattern}") → rows [${trace.lo}, ${trace.hi})` : ""}`,
        render: (section: HTMLElement) =>
          renderGrid(section, tableRows, {
            headers: ["i", "suffix", "SA[i]", "LCP[i]", "BWT"],
            highlightRows: trace
              ? Array.from({ length: trace.count }, (_value, offset) => trace.lo + offset)
              : [],
            caption:
              "the same range a suffix array would return — the tree finds it in O(m), the array in O(m log n)",
            maxRows: 60,
            emptyLabel: "empty text",
          }),
      });

      renderSections(host, sections);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (index): readonly SnapshotField[] => {
    const root = readTreeRoot(index);
    const view = root ? treeSpec(root, index.text, terminatorOf(index), { maxNodes: 1000 }) : null;
    return suffixState(index, [
      {
        label: "tree nodes",
        value: view ? String(view.nodes) : "—",
        hint: "internal nodes + n+1 leaves (sentinel included)",
      },
      { label: "leaves", value: view ? String(view.leaves) : "—", hint: "one per suffix including the sentinel" },
      {
        label: "edge label source",
        value: "text[start..end] ranges",
        hint: "substrings are never copied; the drawing recovers them from `text`",
      },
    ]);
  },
});
