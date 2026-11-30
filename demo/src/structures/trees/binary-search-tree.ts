/**
 * BinarySearchTree — the flagship tree page.
 *
 * Real `root` access means the drawing is the true BST shape, not a reconstruction. The
 * in-order rank is annotated as a node badge (so the drawing doubles as the traversal
 * annotation), and every get/has/set/delete records the keys it compared against so the
 * search path is visible.
 */
import { BinarySearchTree } from "@ds/trees/index.ts";
import { defineStructure } from "../../registry/types.ts";
import { disposeTree, labelOf, renderTree, treeFromBinaryRoot } from "../../viz/index.ts";
import {
  compareParam,
  countBinaryLeaves,
  inOrderKeys,
  keysText,
  sameValue,
} from "./shared.ts";
import {
  bstMethods,
  bstNodeNeighborMethods,
  searchFocus,
  stepFocus,
} from "./ordered-map-methods.ts";

/** Level-order insertion so the seeded 9-node tree has height 3, not a spine. */
const SEED_KEYS: readonly number[] = [50, 30, 70, 20, 40, 60, 80, 35, 45];

export const binarySearchTree = defineStructure<BinarySearchTree<unknown, unknown>>({
  meta: {
    id: "binary-search-tree",
    name: "Binary Search Tree",
    module: "trees",
    phase: 1,
    family: "Unbalanced ordered map",
    summary:
      "Unbalanced binary search tree with parent pointers and per-node subtree sizes, exposing an ordered map plus order-statistic select/rank.",
    useCases:
      "Reach for a BST when you need a dynamic ordered set that answers lookups, ordered iteration, range scans and rank queries on the same data: a database index over a small in-memory table, an interval or leaderboard structure, or the sorted dictionary behind an editor's symbol table. It beats a hash table wherever order matters — predecessor/successor, min/max, range(lo, hi) and at(index) are either impossible or O(n log n) on hashing — and it beats a sorted array as soon as inserts and deletes interleave with lookups. The trade-off is the height: nothing rebalances, so every keyed operation is O(h) with h between log n and n, and sorted input builds a spine where get/set/delete degrade to O(n). If the input can be adversarial or arrives in order, use a balanced tree (AVL, red-black, weight-balanced) which keeps h = O(log n), or deserialize a serialized snapshot, since that path rebuilds median-first. Per-node subtree sizes are what make at/indexOf O(h); that bookkeeping adds an O(h) climb to each insert and delete.",
    complexity: [
      { operation: "get / has", bound: "O(h)", note: "h ∈ [log n, n]; O(n) after sorted insertion" },
      { operation: "set", bound: "O(h)", note: "descent plus an O(h) climb updating subtree sizes" },
      { operation: "delete", bound: "O(h)", note: "two-child delete relinks the successor node" },
      { operation: "min / max", bound: "O(h)", note: "spine walk; O(1) with minNode/maxNode cached by you" },
      { operation: "predecessor / successor", bound: "O(h)", note: "takes a key, works when absent" },
      { operation: "predecessorNode / successorNode", bound: "O(h) worst case", note: "node object; amortized O(1) over a full sweep" },
      { operation: "at / indexOf", bound: "O(h)", note: "order statistics via subtree sizes" },
      { operation: "range(lo, hi)", bound: "O(h + k)", note: "k entries returned" },
      { operation: "iteration (entries, keys, values)", bound: "O(n)", note: "materialized snapshot, not lazy" },
      { operation: "size / isEmpty", bound: "O(1)", note: "counted, unlike BinaryTree" },
      { operation: "height", bound: "O(n)", note: "level sweep, nothing caches it" },
      { operation: "serialize", bound: "O(n)", note: "sorted entries; shape is not preserved" },
      { operation: "deserialize", bound: "O(n log n)", note: "median-first inserts build a balanced tree" },
    ],
    caveats: [
      "Nothing rebalances: inserting sorted keys (10, 20, 30, …) degenerates the tree to a spine and every keyed op becomes O(n). Watch the height row in the State panel.",
      "predecessorNode/successorNode take NODE objects, unlike predecessor/successor which take keys. This page resolves a key to the live node for you; a stale node handle throws TypeError.",
      "serialize() stores only the sorted entries. The shape is lost, and deserialize() rebuilds a balanced tree from them.",
      "Iteration snapshots throw ConcurrentModificationError if the tree is mutated mid-loop.",
      "undefined is rejected for keys and values — the library reserves it as the absent sentinel.",
      "Keys must be mutually comparable: the default comparator needs homogeneous primitive-ish keys (number, bigint, string, Date, or a valueOf primitive), so set(\"abc\", 10) on this numeric tree throws TypeError — a custom comparator comes from the constructor/deserialize() static, never from set().",
    ],
    tags: ["tree", "bst", "ordered map", "range query", "order statistics", "rank"],
  },

  factory: {
    create: () => {
      const tree = new BinarySearchTree<unknown, unknown>();
      for (const key of SEED_KEYS) tree.set(key, `v${key}`);
      return tree;
    },
    initialState:
      "9 keys inserted in level order (50, 30, 70, 20, 40, 60, 80, 35, 45) with values v<key>: height 3, in-order 20 · 30 · 35 · 40 · 45 · 50 · 60 · 70 · 80.",
  },

  methods: [...bstMethods, ...bstNodeNeighborMethods],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<K, V>(json: unknown, compare?): BinarySearchTree<K, V>",
      doc: "Rebuild a balanced BST from the sorted entries produced by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"BinarySearchTree","version":1,"entries":[[20,"v20"],…]}',
          description: "Serialized BST record (paste the output of serialize()).",
        },
        compareParam,
      ],
      invoke: (args) =>
        BinarySearchTree.deserialize<unknown, unknown>(args[0], args[1] as never),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "True BST shape + in-order rank",
    note: "Drawn from tree.root — the real left/right/parent links. Badges are in-order ranks (#0 is the minimum), so the drawing doubles as the traversal annotation; highlighted nodes are the last search path or node step.",
    render(host, tree) {
      const search = searchFocus(tree);
      const step = stepFocus(tree);
      const order = inOrderKeys(tree);
      const rankOf = (key: unknown): number => order.findIndex((candidate) => sameValue(candidate, key));

      const onSearchPath = (key: unknown): boolean =>
        search !== undefined && search.keys.some((candidate) => sameValue(candidate, key));
      const inStep = (key: unknown): boolean =>
        step !== undefined &&
        (sameValue(key, step.from) || (step.to !== null && sameValue(key, step.to)));

      const extracted = treeFromBinaryRoot<unknown>(tree.root, {
        maxNodes: 150,
        label: (value) => labelOf((value as [unknown, unknown])[0]),
        highlight: (value) => {
          const key = (value as [unknown, unknown])[0];
          return onSearchPath(key) || inStep(key);
        },
        badge: (value) => {
          const key = (value as [unknown, unknown])[0];
          const rank = rankOf(key);
          const prefix = rank >= 0 ? `#${rank}` : "#?";
          if (search !== undefined && sameValue(key, search.target)) {
            return `${prefix} ${search.found ? "✓" : "✗"}`;
          }
          if (step !== undefined && sameValue(key, step.from)) return `${prefix} from`;
          if (step !== undefined && step.to !== null && sameValue(key, step.to)) return `${prefix} next`;
          return prefix;
        },
      });

      const parts: string[] = [];
      if (search !== undefined) {
        parts.push(
          `last descent for ${labelOf(search.target)}: ${keysText(search.keys, 8)} · ${
            search.found ? "found" : "not found"
          }`,
        );
      }
      if (step !== undefined) {
        parts.push(
          `${step.direction} of ${labelOf(step.from)} → ${step.to === null ? "null (edge of the order)" : labelOf(step.to)}`,
        );
      }
      parts.push(`in-order (#rank): ${keysText(order, 10)}`);
      if (extracted.truncated) {
        parts.push(`first ${extracted.count} of ${tree.size} nodes shown — the rest is hidden`);
      }
      renderTree(host, extracted.spec, { maxNodes: 150, caption: parts.join(" · ") });
    },
    dispose(host) {
      disposeTree(host);
    },
  },

  deriveState: (tree) => {
    const order = inOrderKeys(tree);
    const ideal = Math.log2(tree.size + 1);
    const leaves = countBinaryLeaves(tree.root);
    return [
      { label: "size", value: String(tree.size), hint: "O(1) — counted per insert/delete" },
      { label: "height", value: String(tree.height), hint: "-1 when empty; n-1 means a degenerate spine" },
      {
        label: "h vs log₂(n+1)",
        value: `${tree.height} / ${ideal.toFixed(2)}`,
        hint: "ratio ≈ 1 is balanced; ratio → n means the tree is a path",
      },
      { label: "root", value: tree.root === null ? "null" : labelOf(tree.root.key) },
      { label: "leaves", value: String(leaves) },
      { label: "min · max", value: `${order.length === 0 ? "—" : labelOf(order[0])} · ${order.length === 0 ? "—" : labelOf(order[order.length - 1])}` },
      { label: "in-order", value: keysText(order, 14), hint: "entries() order; strictly ascending when valid" },
      { label: "validate", value: String(tree.validate()), hint: "ordering + parent links + subtree sizes" },
    ];
  },
});
