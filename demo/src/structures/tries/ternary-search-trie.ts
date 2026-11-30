/**
 * TernarySearchTrie — left / equal / right children per node.
 *
 * Visualization: the real three-way tree. Each child carries an `L`, `=` or `R` badge so the three
 * kinds of link are distinguishable in a two-dimensional layout, and a `·` on the label marks the
 * node where a stored key ends.
 */
import { TernarySearchTrie } from "@ds/tries/index.ts";
import { defineStructure } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import { renderTree } from "../../viz/index.ts";
import { renderSections } from "./sections.ts";
import {
  highlightShape,
  queryOf,
  shapeToSpec,
  ternaryShape,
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
  "The real ternary search trie read from the instance's private `root` field. Each node holds one character with three links: `L` (badge L) is a BST-style left child for a smaller character at the same position, `=` (badge =) advances to the next character, and `R` (badge R) is the right child. A `·` on the label marks a node where a stored key ends. There are no per-node child maps, so the structure allocates one small object per character and is friendlier to the cache than a Map-per-node trie, at the cost of O(log σ) character comparisons per position.";

export const ternarySearchTrie = defineStructure<TernarySearchTrie<number>>({
  meta: {
    id: "ternary-search-trie",
    name: "TernarySearchTrie",
    module: "tries",
    phase: 5,
    family: "Three-way branching trie",
    summary:
      "Trie whose nodes have left / equal / right children: the left and right links form a binary search tree over the character at one position while the middle link advances to the next position.",
    useCases:
      "Use a ternary search trie when a hash map is too unordered and a Map-per-node trie is too fat: every node is one character plus three pointers, so there are no per-node hash maps and no alphabet-sized arrays, which makes it compact and cache-friendly for mixed or large alphabets. Lookups cost O(m log σ) comparisons in the worst case instead of O(m), because finding the next character is a small BST search rather than a direct index — but those comparisons are cheap and the nodes are small, so benchmarks often favour it for in-memory dictionaries. Prefix queries, ordered iteration and longest-prefix matching all still work, which is what you lose with a hash map. Compared with a compressed trie it does not merge single-child chains, so long sparse keys cost more nodes. It is a classic choice for spell-checkers and sorted string dictionaries.",
    complexity: [
      { operation: "get / has", bound: "O(m log σ)", note: "average O(m log σ), worst O(m·σ); σ = alphabet size" },
      { operation: "set", bound: "O(m log σ)", note: "creates a chain for the unmatched suffix" },
      { operation: "delete", bound: "O(m log σ)", note: "prunes chain nodes that hold no value" },
      { operation: "keys / values / entries (prefix)", bound: "O(m log σ + k)", note: "k = matching entries" },
      { operation: "longestPrefix", bound: "O(m log σ)" },
      { operation: "space", bound: "O(total characters)", note: "one char + three pointers per node, no child maps" },
      { operation: "iteration", bound: "O(n log σ)", note: "in-order walk of the equal-links gives lexicographic order" },
    ],
    caveats: [
      "Lookups are O(m log σ) rather than O(m): each position costs a small BST search.",
      "The empty key is stored in a separate `emptyValue` field, not in the tree.",
      "Keys are strings only; the alphabet hint is enforced on keys and prefixes.",
      "Iterators are snapshots and throw ConcurrentModificationError if the trie is mutated mid-iteration.",
      "Node access is private; this adapter reads `root` defensively and falls back to a content table.",
    ],
    tags: ["ternary search trie", "trie", "spell check", "ordered dictionary", "cache friendly"],
  },

  factory: {
    create: () => {
      const trie = new TernarySearchTrie<number>();
      for (const word of SEED_WORDS) trie.set(word, seedValue(word));
      return trie;
    },
    initialState:
      "Seeded with car, cart, cat, card, dog, do. Follow `=` badges down a key; `L`/`R` badges are the BST links that order the alternatives at that position.",
  },

  methods: trieMethods<TernarySearchTrie<number>>(),

  statics: trieStatics<TernarySearchTrie<number>>({
    label: "TernarySearchTrie",
    create: (options) =>
      new TernarySearchTrie<number>({
        alphabet: options.alphabet as "unicode" | "ascii" | "binary" | undefined,
        caseSensitive: options.caseSensitive,
      }),
    deserialize: (json, options) =>
      TernarySearchTrie.deserialize<number>(json, {
        alphabet: options?.alphabet as "unicode" | "ascii" | "binary" | undefined,
        caseSensitive: options?.caseSensitive,
      }),
  }),

  visualizer: {
    view: "Three-way tree (L / = / R)",
    note: NOTE,
    render(host, trie) {
      const shape: TrieShape | null = ternaryShape(trie);
      if (!shape) {
        renderSections(host, [
          {
            id: "fallback",
            title: "Nodes unavailable — content-only view (this is NOT the three-way tree)",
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
            ? `"${query.text}" is absent — the exact-search path stopped short`
            : (highlight.caption ??
              "badges: L = left child, = = next character, R = right child; · marks a stored key");
      renderSections(host, [
        {
          id: "nodes",
          title: `${shape.nodes} node(s) · ${trie.size} key(s) · depth ${shape.depth}`,
          render: (section) =>
            renderTree(section, rendered.spec, {
              maxNodes: 160,
              siblingGap: 44,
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
    const shape = ternaryShape(trie);
    return trieState(trie, {
      nodes: shapeNodes(shape),
      extra: [
        {
          label: "links per node",
          value: "left / equal / right",
          hint: "no child map: the parent stores the three pointers directly",
        },
        {
          label: "position cost",
          value: "O(log σ) comparisons",
          hint: "σ = distinct characters at that position",
        },
      ],
    });
  },
});
