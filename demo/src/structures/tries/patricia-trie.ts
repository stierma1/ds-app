/**
 * PatriciaTrie — binary radix tree over a sentinel-terminated 17-bit encoding.
 *
 * Visualization: the real binary radix tree. Internal nodes are captioned with the bit index where
 * their subtrees first differ; leaves are full keys. Nothing is reconstructed.
 */
import { PatriciaTrie } from "@ds/tries/index.ts";
import { defineStructure } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import { renderTree } from "../../viz/index.ts";
import { renderSections } from "./sections.ts";
import {
  highlightShape,
  patriciaShape,
  queryOf,
  shapeToSpec,
} from "./shapes.ts";
import type { TrieShape } from "./shapes.ts";
import {
  renderContentFallback,
  shapeNodes,
  SEED_WORDS,
  seedValue,
  trieMethods,
  trieState,
  trieStatics,
} from "./shared.ts";

const NOTE =
  "The real Patricia tree read from the instance's private `root` field. `b<n>` is an internal node that stores ONLY the index of the first bit where its two subtrees differ — no characters, no edge labels. Leaves store the full key (badge = value). A lookup tests one bit per internal node and then compares the reached leaf's whole key, so the tree has at most 2n-1 nodes for n keys. Keys are encoded as 17-bit symbols (each UTF-16 code unit plus a sentinel), which is why the bit indices look large: index 17 is the first bit of the second character.";

export const patriciaTrie = defineStructure<PatriciaTrie<number>>({
  meta: {
    id: "patricia-trie",
    name: "PatriciaTrie",
    module: "tries",
    phase: 5,
    family: "Binary radix tree (PATRICIA)",
    summary:
      "Practical Algorithm To Retrieve Information Coded In Alphanumeric: a binary radix tree that stores each key once in a leaf and keeps only the first distinguishing bit in each internal node.",
    useCases:
      "Reach for a Patricia trie when a dictionary must be as small as possible while still supporting prefix queries and ordered iteration. Because internal nodes hold a single bit index instead of characters or child maps, a set of n keys needs at most 2n-1 nodes — the same space class as a balanced BST, but with prefix semantics and no per-node allocation for missing children. The classic use is longest-prefix matching in IP routing tables, where bit-level branching maps directly onto address prefixes; it is also a good fit for read-mostly string dictionaries and for compact immutable maps. Compared with a character radix tree, lookups do bit tests rather than string comparisons, which is faster per level but makes the structure harder to inspect and the key set harder to mutate cheaply. Compared with a hash map it keeps order and prefixes; compared with a plain trie it is dramatically smaller.",
    complexity: [
      { operation: "get / has", bound: "O(m)", note: "one bit test per internal node, then one full-key comparison" },
      { operation: "set", bound: "O(m)", note: "adds one leaf and one internal node" },
      { operation: "delete", bound: "O(m)", note: "splices the leaf's parent out" },
      { operation: "keys / values / entries (prefix)", bound: "O(m + k)", note: "k = matching entries" },
      { operation: "longestPrefix", bound: "O(m)", note: "prefix search by bit length" },
      { operation: "nodes", bound: "≤ 2n - 1", note: "the smallest of the five tries" },
      { operation: "iteration", bound: "O(n log n)", note: "leaves are gathered and ordered" },
    ],
    caveats: [
      "Keys are encoded as 17-bit symbols (UTF-16 code units plus a sentinel), so the per-symbol width is fixed; characters outside the BMP arrive as surrogate pairs rather than single symbols.",
      "Keys are strings only; the alphabet hint is enforced on keys and prefixes.",
      "Internal nodes hold a bit index, not a character — the drawing is not character-aligned.",
      "Insertion splits on bit boundaries, which is harder to follow than a character trie.",
      "Node access is private; this adapter reads `root` defensively and falls back to a content table.",
    ],
    tags: ["patricia", "radix", "binary trie", "routing table", "compact dictionary"],
  },

  factory: {
    create: () => {
      const trie = new PatriciaTrie<number>();
      for (const word of SEED_WORDS) trie.set(word, seedValue(word));
      return trie;
    },
    initialState:
      "Seeded with car, cart, cat, card, dog, do. Only 6 leaves exist; every `b<n>` node is a single distinguishing bit, so the whole dictionary is 11 nodes.",
  },

  methods: trieMethods<PatriciaTrie<number>>(),

  statics: trieStatics<PatriciaTrie<number>>({
    label: "PatriciaTrie",
    create: (options) =>
      new PatriciaTrie<number>({
        alphabet: options.alphabet as "unicode" | "ascii" | "binary" | undefined,
        caseSensitive: options.caseSensitive,
      }),
    deserialize: (json, options) =>
      PatriciaTrie.deserialize<number>(json, {
        alphabet: options?.alphabet as "unicode" | "ascii" | "binary" | undefined,
        caseSensitive: options?.caseSensitive,
      }),
  }),

  visualizer: {
    view: "Binary radix tree (bit nodes)",
    note: NOTE,
    render(host, trie) {
      const shape: TrieShape | null = patriciaShape(trie);
      if (!shape) {
        renderSections(host, [
          {
            id: "fallback",
            title: "Nodes unavailable — content-only view (this is NOT the Patricia tree)",
            render: (section) =>
              renderContentFallback(section, trie.toArray(), "ordered entries — no node access"),
          },
        ]);
        return;
      }
      const query = queryOf(trie);
      const highlight = highlightShape(shape, query);
      const rendered = shapeToSpec(shape, highlight);
      const caption =
        highlight.matches.length > 0
          ? highlight.caption
          : query.kind === "exact"
            ? `no leaf stores "${query.text}" — Patricia compares the whole key at the reached leaf`
            : (highlight.caption ??
              "run get / keys(prefix) / longestPrefix to highlight the leaves that match");
      renderSections(host, [
        {
          id: "nodes",
          title: `${shape.nodes} node(s) for ${trie.size} key(s) · binary branching · depth ${shape.depth}`,
          render: (section) =>
            renderTree(section, rendered.spec, {
              maxNodes: 160,
              caption,
            }),
        },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (trie): readonly SnapshotField[] => {
    const shape = patriciaShape(trie);
    return trieState(trie, {
      nodes: shapeNodes(shape),
      extra: [
        {
          label: "node bound",
          value: `${trie.size === 0 ? 0 : 2 * trie.size - 1} max (2n-1)`,
          hint: "each key contributes one leaf; each internal node stores one bit index",
        },
        { label: "branching", value: "binary (bit 0 / bit 1)", hint: "no child maps at all" },
      ],
    });
  },
});
