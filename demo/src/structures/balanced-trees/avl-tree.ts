/**
 * AVLTree adapter — a height-balanced binary search tree.
 *
 * There is no node accessor: the class exposes ordered content, `height`, `compare` and
 * `serialize()` (which is `{ type, version, entries }` — entries only, no shape). The
 * drawing is therefore the honest `treeFromOrdered` logical layout, and `visualizer.note`
 * says so. The real height is reported by `height` and in the State panel.
 */
import { AVLTree } from "@ds/balanced-trees/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { inline } from "../../ui/format.ts";
import { renderEmpty } from "../../viz/index.ts";
import {
  formatJoinResult,
  formatSplitResult,
  formatKeyList,
  isConsumed,
  joinText,
  jsonArrayParam,
  liveKeys,
  NO_NODE_ACCESS_NOTE,
  orderedMapMethods,
  renderLogicalTree,
  setResultNote,
  splitText,
} from "./shared.ts";

/** A legible 12-key set: AVL puts it at height 3 with a nicely populated last level. */
const SEED_KEYS: readonly number[] = [50, 30, 70, 20, 40, 60, 80, 10, 25, 35, 45, 65];

const seedValue = (key: unknown): string => `v${String(key)}`;

/** Fresh AVL tree in natural key order, seeded exactly like the factory. */
function buildSeeded(keys: readonly unknown[] = SEED_KEYS): AVLTree<unknown, unknown> {
  const tree = new AVLTree<unknown, unknown>();
  for (const key of keys) tree.set(key, seedValue(key));
  return tree;
}

const joinKeysParam = jsonArrayParam(
  "otherKeys",
  "Keys for the disposable right-hand tree. join() requires every one of them to be greater than all keys in the live tree, and consumes both inputs.",
  "[90, 95]",
);

export const avlTree = defineStructure<AVLTree<unknown, unknown>>({
  meta: {
    id: "avl-tree",
    name: "AVLTree",
    module: "balanced-trees",
    phase: 4,
    family: "Height-balanced BST (AVL)",
    summary:
      "Ordered map implemented as an AVL tree: every node caches its height and subtree size, so heights are guaranteed to stay within 1.44 log₂(n+2) and every operation is worst-case O(log n).",
    useCases:
      "Reach for an AVL tree when lookups dominate and you want the tightest possible height guarantee: because the two child subtrees of every node differ by at most one, a search never visits more than about 1.44 log₂ n nodes, which is the best bound of the three balanced trees here. The cost is paid on writes — insertion and deletion can rotate at every level on the path back to the root, so an update-heavy workload does more pointer surgery than a red-black tree, whose looser (but still O(log n)) height allows it to rebalance in O(1) amortized rotations. Compared with the weight-balanced tree it also stores height rather than subtree weight, so it cannot split on a weight ratio; use BB[α] when order-statistic splits or joins dominate. The cached subtree sizes make this a good choice for rank queries (`at`/`indexOf`) on data that is mostly read. In practice: read-mostly ordered index → AVL; write-heavy → red-black; split/join-heavy → weight-balanced.",
    complexity: [
      { operation: "search (get/has)", bound: "O(log n)", note: "height ≤ 1.44 log₂(n+2)" },
      { operation: "insert (set)", bound: "O(log n)", note: "rotations only on the path back to the root" },
      { operation: "delete", bound: "O(log n)", note: "two-child delete swaps in the successor, then repairs" },
      { operation: "height", bound: "O(1)", note: "cached per node" },
      { operation: "at / indexOf", bound: "O(log n)", note: "uses cached subtree sizes" },
      { operation: "min / max", bound: "O(log n)", note: "spine walk" },
      { operation: "predecessor / successor", bound: "O(log n)" },
      { operation: "range", bound: "O(log n + k)", note: "k reported entries, materialized snapshot" },
      { operation: "split", bound: "O(log n)", note: "destructive: consumes the receiver" },
      { operation: "join", bound: "O(log n)", note: "destructive: consumes both trees" },
      { operation: "iteration / toArray", bound: "O(n)" },
      { operation: "serialize", bound: "O(n)" },
    ],
    caveats: [
      "join(other) and split(key) are destructive: join consumes both trees and split consumes its receiver. Any later call on a consumed tree throws ConsumedError — press Reset state (or use “Use as live instance” on the result).",
      "join requires every key in the receiver to compare smaller than every key in other; the demo builds `other` from your JSON array, so an out-of-order array throws TypeError by design.",
      "Strict balance costs rotations: write-heavy workloads usually prefer RedBlackTree, which is shorter to rebalance even though its height bound is looser.",
      "No node accessors are exposed (no balance factors, no colors), so the visualization is reconstructed from the sorted keys and is not the real tree shape.",
      "undefined is rejected as a key or value — the library reserves it as the \"absent\" sentinel.",
      "Iterators are snapshots; mutating the tree mid-iteration throws ConcurrentModificationError.",
    ],
    tags: ["tree", "bst", "balanced", "ordered map", "avl", "order statistics"],
  },

  factory: {
    create: () => buildSeeded(),
    initialState:
      "Seeded in natural order with keys 10, 20, 25, 30, 35, 40, 45, 50, 60, 65, 70, 80 (values are \"v<key>\"), after inserting 50, 30, 70, 20, 40, 60, 80, 10, 25, 35, 45, 65. This set settles at height 3.",
  },

  methods: [
    ...orderedMapMethods<AVLTree<unknown, unknown>>(),
    {
      name: "height",
      signature: "get height(): number",
      doc: "Height in edges, cached per node: -1 when empty and 0 for a single node.",
      invoke: (tree) => tree.height,
      resultKind: "number",
    },
    {
      name: "join",
      signature: "join(other: BalancedTree<K, V>): AVLTree<K, V>",
      doc: "Destructively concatenate a right-hand tree whose keys are all larger, consuming both inputs.",
      params: [joinKeysParam],
      invoke: (tree, args) => {
        const keys = arg<unknown[]>(args, 0, "otherKeys");
        const receiverKeys = liveKeys(tree) ?? [];
        const receiverHeight = tree.height;
        const other = new AVLTree<unknown, unknown>();
        for (const key of keys) other.set(key, seedValue(key));
        const otherHeight = other.height;
        const joined = tree.join(other);
        setResultNote(
          joined,
          `${joinText(joined, keys, receiverKeys)}\nheights before join: left ${receiverHeight}, right ${otherHeight} → joined ${joined.height}`,
        );
        return joined;
      },
      formatResult: (value) => formatJoinResult(value),
      returnsInstance: true,
      mutates: true,
      note: "Consumes the live tree and the disposable tree built from your keys; the result is the only live tree.",
    },
    {
      name: "split",
      signature: "split(key: K): [AVLTree<K, V>, AVLTree<K, V>]",
      doc: "Destructively split into keys < key and keys ≥ key, consuming the receiver.",
      params: [
        {
          name: "key",
          type: "K",
          required: true,
          kind: "value",
          placeholder: "50",
          description: "Cut point: the left half holds keys < key, the right half holds keys ≥ key.",
        },
      ],
      invoke: (tree, args) => {
        const cut = arg(args, 0, "key");
        const [left, right] = tree.split(cut);
        setResultNote(
          left,
          splitText(left, right) + `\ncut at ${inline(cut)} — the right half is a live instance too, but only the left can be kept by the shell.`,
        );
        return left;
      },
      formatResult: (value) => formatSplitResult(value),
      returnsInstance: true,
      mutates: true,
      note: "Consumes the live tree. The returned value is the left half; the right half is described in the result text.",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<K, V>(json: unknown, compare?): AVLTree<K, V>",
      doc: "Rebuild a balanced tree from the JSON record produced by serialize(); unsorted or duplicate keys throw.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"AVLTree","version":1,"entries":[[1,"a"]]}',
          description: "Serialized AVLTree record (string or already-parsed object).",
        },
      ],
      invoke: (args) => AVLTree.deserialize(arg(args, 0, "json")),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Logical tree view",
    note: NO_NODE_ACCESS_NOTE,
    render(host, tree) {
      if (isConsumed(tree)) {
        renderEmpty(host, "tree consumed by join/split — press Reset state");
        return;
      }
      renderLogicalTree(
        host,
        tree,
        `${tree.size} keys · real height ${tree.height} · logical balanced layout (not the pointer layout)`,
      );
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    if (isConsumed(tree)) {
      return [
        { label: "state", value: "consumed by join/split", hint: "press Reset state to rebuild the seeded tree" },
      ];
    }
    const entries = tree.toArray();
    const keys = entries.map(([key]) => key);
    const min = entries[0]?.[0];
    const max = entries[entries.length - 1]?.[0];
    return [
      { label: "height", value: String(tree.height), hint: "worst case 1.44 log₂(n+2); empty tree is -1" },
      { label: "size", value: String(tree.size) },
      { label: "root key", value: "not exposed", hint: "the class has no public node accessor" },
      { label: "key range", value: entries.length === 0 ? "—" : `${inline(min)} … ${inline(max)}` },
      { label: "keys (in order)", value: formatKeyList(keys, 16) },
      { label: "ideal height", value: String(Math.ceil(Math.log2(tree.size + 1)) - 1), hint: "⌈log₂(n+1)⌉−1 for comparison" },
    ];
  },
});
