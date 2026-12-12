/**
 * LcpTree — an AVL dictionary over strings whose nodes store the LCP with their in-order
 * predecessor, so a search never rescans a prefix it already matched.
 *
 * The page draws the ordered keys with their adjacent LCPs, a compressed trie rebuilt from the key
 * set with edge labels and LCP depths, and the descent of the last probe.
 */
import { defineStructure } from "../../registry/types.ts";
import type { LcpTree } from "@ds/online-dictionaries/index.ts";
import { createLcpTree, lcpMethods, lcpState, probeOf, renderLcpPage } from "./shared.ts";

export const lcpTree = defineStructure<LcpTree<string>>({
  meta: {
    id: "lcp-tree",
    name: "LcpTree",
    module: "online-dictionaries",
    phase: 7,
    family: "LCP-augmented balanced dictionary",
    summary:
      "An AVL tree over string keys, augmented with the LCP between each key and its in-order predecessor, so lookups, prefix queries and pairwise LCPs cost O(L + log n) character comparisons.",
    useCases:
      "Reach for an LCP tree when keys are long strings and the comparison cost dominates: a plain balanced tree re-reads the key from the start at every level, paying O(L log n), while this one carries the matched-prefix length down the search path and only inspects characters past it. That is the shape of an autocomplete or search-suggestion index, a routing table keyed on URL or domain prefixes, a log-structured merge filter that must answer `longestPrefix` for a path, and a spell-check dictionary that also wants `lcp(a, b)` for near-duplicate detection. The augmentation turns `lcp` of two stored keys into one order-statistic range-minimum query, which is what a suffix-array LCP interval needs without storing the array. Compared with a plain red-black or AVL string tree it adds O(1) work per rotation and saves the repeated prefix scan; compared with a radix/compressed trie it uses one node per KEY rather than one per character and keeps ordinary balanced-tree order statistics, but it cannot enumerate a subtree of strings sharing a prefix as directly as a trie can.",
    complexity: [
      { operation: "get / set / delete", bound: "O(L + log n)", note: "character comparisons; O(log n) rotations" },
      { operation: "prefixRange", bound: "O(L + log n + k)", note: "k = entries returned" },
      { operation: "longestPrefix", bound: "O(L + log n)", note: "repeated bound-tightening, no rescan" },
      { operation: "lcp(a, b)", bound: "O(L + log n)", note: "one range-minimum query over stored gaps" },
      { operation: "at / indexOf", bound: "O(log n)", note: "subtree sizes give order statistics" },
      { operation: "space", bound: "O(n)", note: "one gap and one subtree minimum per node" },
    ],
    caveats: [
      "The prefix saving is a constant-factor win in character comparisons, not an asymptotic improvement over the tree height.",
      "Two collations are supported (code unit and code point); mixing keys inserted under different assumptions is not possible at runtime, but the choice changes ordering for astral characters.",
      "`lcp(a, b)` throws RangeError when either key is absent — it is not a longest-common-prefix-with-anything query.",
      "The live AVL shape and the stored gaps are private: the page rebuilds a Patricia trie over the same key set (unique for a key set) and labels it, so the tree you see is not the internal node layout.",
    ],
    state: "container",
    tags: ["lcp", "string dictionary", "avl", "prefix query", "autocomplete"],
  },
  factory: {
    create: () => createLcpTree(),
    initialState:
      'Eight keys from "car" to "door". "car", "cart", "carbon" and "care" share a prefix chain, so the rebuilt trie has a real spine to walk; try get("cart") and prefixRange("car").',
  },
  methods: lcpMethods,
  visualizer: {
    view: "ordered keys · rebuilt compressed trie · lookup walk",
    note:
      "The key set, values, height, character-comparison counter, prefix/range results and pairwise LCPs are read from the real LcpTree. Its AVL nodes and gaps are private, so the compressed trie drawn here is REBUILT from the stored keys — for a given key set a Patricia tree is unique, so the drawing is exact, but it is a different tree over the same keys and not the internal node layout. The lookup walk descends that rebuilt trie and is labelled as such.",
    render: (host, tree) => renderLcpPage(host, tree),
    dispose: (host) => host.replaceChildren(),
  },
  deriveState: (tree) => {
    void probeOf(tree);
    return lcpState(tree);
  },
});
