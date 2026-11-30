/**
 * StandardTrie — one node per code unit, children in a Map.
 *
 * Visualization: the real node tree (character-labelled), with the last queried path or matching
 * subtree highlighted. The extractor reads the private `root`; if it is missing, a content-only
 * table is drawn instead and the note says so.
 */
import { StandardTrie } from "@ds/tries/index.ts";
import { defineStructure } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import { renderTree } from "../../viz/index.ts";
import { renderSections } from "./sections.ts";
import {
  highlightShape,
  queryOf,
  shapeToSpec,
  standardShape,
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
  "Each circle is one node of the live standard trie, read from the instance's private `root` field: the label is the incoming character (one node per code unit), `∅` is the root, and the small badge is the stored value when a key ends there. A lookup is exactly the highlighted root-to-node walk, one node per character, which is why O(m) does not depend on how many keys are stored. If `root` were unavailable the view falls back to a content-only table.";

export const standardTrie = defineStructure<StandardTrie<number>>({
  meta: {
    id: "standard-trie",
    name: "StandardTrie",
    module: "tries",
    phase: 5,
    family: "Character trie",
    summary:
      "Classic prefix tree: one node per code unit of the key, with the value stored at the node where the key ends.",
    useCases:
      "Reach for a trie when the question is about prefixes rather than exact keys: autocomplete, spell-check, longest-prefix matching, routing tables, or enumerating every word under a stem. A hash map answers an exact lookup in O(m) too, but it destroys the ordering that prefix queries need — asking a hash map for every key starting with \"car\" means scanning all keys, while a trie walks three nodes and then visits one subtree. The cost is memory: a node per character with a child map per node is several times larger than a hash entry, and long keys with little sharing pay for every character. Prefer a compressed (radix) trie when memory matters, a ternary search trie when allocations and cache locality matter, and a double-array trie for a huge static dictionary. This demo's alphabet is the full Unicode code-unit range, which is also why this implementation is the slowest but most general of the five.",
    complexity: [
      { operation: "get / has", bound: "O(m)", note: "m = key length; independent of the number of keys" },
      { operation: "set", bound: "O(m)", note: "creates at most m nodes" },
      { operation: "delete", bound: "O(m)", note: "prunes nodes that no longer lead to a key" },
      { operation: "keys / values / entries (prefix)", bound: "O(m + k)", note: "k = matching entries" },
      { operation: "longestPrefix", bound: "O(m)" },
      { operation: "startsWith", bound: "O(m)" },
      { operation: "space", bound: "O(total characters)", note: "one node per code unit plus a Map per node" },
      { operation: "iteration", bound: "O(n)", note: "lexicographic order comes for free from the child order" },
    ],
    caveats: [
      "Keys are strings only; numbers must be converted, and undefined is rejected as a value.",
      "One node per code unit is memory-hungry — a compressed trie merges single-child chains.",
      "The alphabet hint (unicode/ascii/binary) is enforced on every key and prefix.",
      "Iterators are snapshots and throw ConcurrentModificationError if the trie is mutated mid-iteration.",
      "Node access is private; this adapter reads `root` defensively and falls back to a content table.",
    ],
    tags: ["trie", "prefix tree", "autocomplete", "string dictionary", "lexicographic"],
  },

  factory: {
    create: () => {
      const trie = new StandardTrie<number>();
      for (const word of SEED_WORDS) trie.set(word, seedValue(word));
      return trie;
    },
    initialState:
      'Seeded with car, cart, cat, card, dog, do — note how "car" is both a stored key and a prefix of two longer keys.',
  },

  methods: trieMethods<StandardTrie<number>>(),

  statics: trieStatics<StandardTrie<number>>({
    label: "StandardTrie",
    create: (options) =>
      new StandardTrie<number>({
        alphabet: options.alphabet as "unicode" | "ascii" | "binary" | undefined,
        caseSensitive: options.caseSensitive,
      }),
    deserialize: (json, options) =>
      StandardTrie.deserialize<number>(json, {
        alphabet: options?.alphabet as "unicode" | "ascii" | "binary" | undefined,
        caseSensitive: options?.caseSensitive,
      }),
  }),

  visualizer: {
    view: "Node tree (character per node)",
    note: NOTE,
    render(host, trie) {
      const shape: TrieShape | null = standardShape(trie);
      if (!shape) {
        renderSections(host, [
          {
            id: "fallback",
            title: "Nodes unavailable — content-only view (this is NOT the trie shape)",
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
          title: `${shape.nodes} node(s) · depth ${shape.depth} · ${trie.size} key(s)`,
          render: (section) =>
            renderTree(section, rendered.spec, {
              maxNodes: 160,
              caption:
                highlight.caption ??
                "run get / keys(prefix) / longestPrefix to highlight the walk or the matching subtree",
            }),
        },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (trie): readonly SnapshotField[] => {
    const shape = standardShape(trie);
    return trieState(trie, {
      nodes: shapeNodes(shape),
      extra: [
        {
          label: "leaf / internal",
          value: shape ? "1 node per code unit" : "—",
          hint: "no path compression in this implementation",
        },
        { label: "transitions", value: "Map<string, node> per node", hint: "alphabet-size independent" },
      ],
    });
  },
});
