/**
 * CompressedTrie — a radix tree whose edges carry substring labels.
 *
 * Visualization: the real radix nodes, with each node captioned by the edge label that leads to it
 * (that is the whole point of path compression), plus path/subtree highlighting.
 */
import { CompressedTrie } from "@ds/tries/index.ts";
import { defineStructure } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import { renderTree } from "../../viz/index.ts";
import { renderSections } from "./sections.ts";
import {
  highlightShape,
  queryOf,
  radixShape,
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
  "Every circle is a radix node read from the instance's private `root` field, captioned with the EDGE LABEL from its parent — a whole substring, not one character. That is path compression: `car` is a single edge, while `card`/`cart` force a split into `car` → d/t. The badge marks a node that stores a value. Edge labels are truncated at 8 characters in the drawing (the real labels are the full substrings). If `root` were unavailable the view falls back to a content-only table.";

export const compressedTrie = defineStructure<CompressedTrie<number>>({
  meta: {
    id: "compressed-trie",
    name: "CompressedTrie",
    module: "tries",
    phase: 5,
    family: "Radix tree (path-compressed trie)",
    summary:
      "Radix tree that merges every single-child chain into one edge with a substring label, cutting node count and pointer chases without losing prefix queries.",
    useCases:
      "Use a compressed trie when a standard trie's node count is the problem: long keys with little branching (URLs, file paths, DNA, dictionary words) collapse into a handful of substring-labelled edges, often shrinking the node count by an order of magnitude. Lookups stay O(m) but touch fewer pointers, and the edge label can be compared word-at-a-time, which is far friendlier to the cache than one node per character. The price is complexity: inserting a key that ends in the middle of an edge requires splitting the edge, and deletion must re-merge. Compared with a Patricia trie, which goes all the way to bit-level branching, a radix tree keeps character-aligned labels and is much easier to reason about. It is the structure behind radix trees in routing tables, HTTP routers and immutable map implementations.",
    complexity: [
      { operation: "get / has", bound: "O(m)", note: "fewer node hops than a standard trie; edge labels compared as strings" },
      { operation: "set", bound: "O(m)", note: "may split one edge into two nodes" },
      { operation: "delete", bound: "O(m)", note: "may re-merge the parent with its only child" },
      { operation: "keys / values / entries (prefix)", bound: "O(m + k)", note: "k = matching entries" },
      { operation: "longestPrefix", bound: "O(m)" },
      { operation: "space", bound: "O(nodes + label bytes)", note: "≪ one node per code unit" },
      { operation: "iteration", bound: "O(n)" },
    ],
    caveats: [
      "Edge labels are substrings, so the drawing truncates labels longer than 8 characters.",
      "Insert and delete are more intricate than in a standard trie (edge splitting / re-merging).",
      "Keys are strings only; the alphabet hint is enforced on keys and prefixes.",
      "Iterators are snapshots and throw ConcurrentModificationError if the trie is mutated mid-iteration.",
      "Node access is private; this adapter reads `root` defensively and falls back to a content table.",
    ],
    tags: ["radix tree", "compressed trie", "prefix tree", "path compression", "router"],
  },

  factory: {
    create: () => {
      const trie = new CompressedTrie<number>();
      for (const word of SEED_WORDS) trie.set(word, seedValue(word));
      return trie;
    },
    initialState:
      'Seeded with car, cart, cat, card, dog, do. Notice the `car` edge split into `car` → d / t once card and cart arrived: that is edge splitting.',
  },

  methods: trieMethods<CompressedTrie<number>>(),

  statics: trieStatics<CompressedTrie<number>>({
    label: "CompressedTrie",
    create: (options) =>
      new CompressedTrie<number>({
        alphabet: options.alphabet as "unicode" | "ascii" | "binary" | undefined,
        caseSensitive: options.caseSensitive,
      }),
    deserialize: (json, options) =>
      CompressedTrie.deserialize<number>(json, {
        alphabet: options?.alphabet as "unicode" | "ascii" | "binary" | undefined,
        caseSensitive: options?.caseSensitive,
      }),
  }),

  visualizer: {
    view: "Radix tree (edge labels)",
    note: NOTE,
    render(host, trie) {
      const shape: TrieShape | null = radixShape(trie);
      if (!shape) {
        renderSections(host, [
          {
            id: "fallback",
            title: "Nodes unavailable — content-only view (this is NOT the radix shape)",
            render: (section) =>
              renderContentFallback(section, trie.toArray(), "ordered entries — no node access"),
          },
        ]);
        return;
      }
      const highlight = highlightShape(shape, queryOf(trie));
      const rendered = shapeToSpec(shape, highlight);
      renderSections(host, [
        {
          id: "nodes",
          title: `${shape.nodes} radix node(s) · max edge depth ${shape.depth} · ${trie.size} key(s)`,
          render: (section) =>
            renderTree(section, rendered.spec, {
              nodeRadius: 22,
              maxNodes: 160,
              caption:
                highlight.caption ??
                "node caption = incoming edge label; run keys(prefix) to highlight the matching subtree",
            }),
        },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (trie): readonly SnapshotField[] => {
    const shape = radixShape(trie);
    return trieState(trie, {
      nodes: shapeNodes(shape),
      extra: [
        {
          label: "compression",
          value: shape ? `1 node per ${Math.max(1, Math.round(trie.toArray().reduce((sum, [key]) => sum + key.length, 0) / Math.max(1, shape.nodes)))} char(s)` : "—",
          hint: "a standard trie needs one node per character",
        },
      ],
    });
  },
});
