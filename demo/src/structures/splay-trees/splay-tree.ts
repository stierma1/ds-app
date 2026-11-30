/**
 * SplayTree adapter (bottom-up splaying, exported by the library as `BottomUpSplayTree` too).
 *
 * This one CAN show the real tree: `get root(): unknown | null` is documented as "the raw
 * root node, exposed for teaching and invariant inspection". The node shape
 * `{ key, value, left, right, parent, size }` was verified at runtime, so the view draws the
 * actual pointer layout, badges the cached subtree size, and annotates the splay path that
 * the last operation followed. `get`/`has`/`set`/`delete`/`predecessor`/`successor`/`splay`
 * splay; `at`/`indexOf` and iteration do not.
 */
import { SplayTree } from "@ds/splay-trees/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { MethodDescriptor } from "../../registry/types.ts";
import { labelOf } from "../../viz/index.ts";
import { renderEmpty } from "../../viz/index.ts";
import {
  formatJoinResult,
  formatKeyList,
  formatSplitResult,
  isConsumed,
  joinText,
  jsonArrayParam,
  liveKeys,
  orderedMapMethods,
  setResultNote,
  splitText,
} from "../balanced-trees/shared.ts";
import {
  asSplayRoot,
  describeRoot,
  recordAccess,
  extremeKey,
  renderSplayTree,
  splayHeight,
} from "./shared.ts";

const SEED_KEYS: readonly number[] = [50, 30, 70, 20, 40, 60, 80, 10, 25, 35, 45, 65];

const seedValue = (key: unknown): string => `v${String(key)}`;

function buildSeeded(keys: readonly unknown[] = SEED_KEYS): SplayTree<unknown, unknown> {
  const tree = new SplayTree<unknown, unknown>();
  for (const key of keys) tree.set(key, seedValue(key));
  // One read on load: teaches the splay immediately and leaves a legible root (40, height 4).
  recordAccess(tree, 40, () => tree.get(40));
  return tree;
}

/** The six searches that splay, rewritten to record the descent they took. */
const splayedOverrides: Record<string, Partial<MethodDescriptor<SplayTree<unknown, unknown>>>> = {
  get: {
    doc: "Splay the found key (or the last node on the search path) to the root and return its value.",
    invoke: (tree, args) => {
      const key = arg(args, 0, "key");
      return recordAccess(tree, key, () => tree.get(key));
    },
  },
  has: {
    doc: "Splay the key, or the last node on the search path when it is absent, and report membership.",
    invoke: (tree, args) => {
      const key = arg(args, 0, "key");
      return recordAccess(tree, key, () => tree.has(key));
    },
  },
  set: {
    doc: "Insert or overwrite, then splay the written node to the root.",
    invoke: (tree, args) => {
      const key = arg(args, 0, "key");
      const value = arg(args, 1, "value");
      return recordAccess(tree, key, () => tree.set(key, value));
    },
  },
  delete: {
    doc: "Delete the key and splay the last node on the search path to the root.",
    invoke: (tree, args) => {
      const key = arg(args, 0, "key");
      return recordAccess(tree, key, () => tree.delete(key));
    },
  },
  predecessor: {
    doc: "Splay the predecessor of key (or the last node on the path) and return that entry.",
    invoke: (tree, args) => {
      const key = arg(args, 0, "key");
      return recordAccess(tree, key, () => tree.predecessor(key));
    },
  },
  successor: {
    doc: "Splay the successor of key (or the last node on the path) and return that entry.",
    invoke: (tree, args) => {
      const key = arg(args, 0, "key");
      return recordAccess(tree, key, () => tree.successor(key));
    },
  },
  min: {
    doc: "Splay the minimum entry to the root and return it.",
    invoke: (tree) =>
      recordAccess(tree, extremeKey(asSplayRoot(tree.root), "min"), () => tree.min()),
  },
  max: {
    doc: "Splay the maximum entry to the root and return it.",
    invoke: (tree) =>
      recordAccess(tree, extremeKey(asSplayRoot(tree.root), "max"), () => tree.max()),
  },
};

const baseMethods = orderedMapMethods<SplayTree<unknown, unknown>>().map((method) => ({
  ...method,
  ...(splayedOverrides[method.name] ?? {}),
}));

const joinKeysParam = jsonArrayParam(
  "otherKeys",
  "Keys for the disposable right-hand tree. join() requires every one of them to be greater than all keys in the live tree, and consumes both inputs.",
  "[90, 95]",
);

export const splayTree = defineStructure<SplayTree<unknown, unknown>>({
  meta: {
    id: "splay-tree",
    name: "SplayTree",
    module: "splay-trees",
    phase: 4,
    family: "Self-adjusting BST (bottom-up splay)",
    summary:
      "Ordered map implemented as a bottom-up splay tree (the library also exports the class as `BottomUpSplayTree`): every access rotates the accessed node — parent pointers make the climb implicit — to the root, so recently used keys become the cheapest to reach again.",
    useCases:
      "Splay trees are the right choice when the access distribution is skewed and changes over time: a cache, a symbol table in a compiler, a router table, or any workload where a small hot set is touched repeatedly. Each access moves its node to the root, so a repeated lookup is O(1) and the classic working-set and dynamic-finger bounds apply — the tree adapts to whatever is hot right now without any explicit rebalancing bookkeeping, and it stores neither heights nor colours. The trade-off is that the O(log n) bound is amortized, not worst-case: one operation can be O(n), which makes splay trees a poor fit for latency-sensitive code or for a workload that alternates between unrelated keys. Compared with an AVL or red-black tree, they do less work per access but cannot promise a per-operation bound, and reads mutate the structure, so iterators are invalidated by lookups. Choose a balanced tree when you need worst-case guarantees; choose splay when locality is real and you want the structure to learn it.",
    complexity: [
      { operation: "search (get/has)", bound: "O(log n) amortized", note: "O(n) worst case for a single access" },
      { operation: "insert (set)", bound: "O(log n) amortized", note: "splays the new node to the root" },
      { operation: "delete", bound: "O(log n) amortized" },
      { operation: "splay", bound: "O(log n) amortized", note: "one access, then the node is the root" },
      { operation: "repeated access to the same key", bound: "O(1)", note: "the node is already at the root" },
      { operation: "at / indexOf", bound: "O(n) worst / O(log n) amortized", note: "pure rank queries; they do NOT splay" },
      { operation: "min / max", bound: "O(log n) amortized", note: "splays the extreme" },
      { operation: "range", bound: "O(log n + k) amortized", note: "splays only the lower-bound search path" },
      { operation: "height (measured)", bound: "O(n)", note: "not cached; the demo walks the exposed root" },
      { operation: "split", bound: "O(log n) amortized", note: "destructive: consumes the receiver" },
      { operation: "join", bound: "O(log n) amortized", note: "destructive: consumes both trees" },
      { operation: "iteration / toArray", bound: "O(n)", note: "never splays" },
    ],
    caveats: [
      "Bounds are amortized, not worst-case: a single get can cost O(n) after an adversarial access pattern (for example, inserting keys in sorted order leaves a path-shaped tree).",
      "Reads mutate the shape: get/has/set/delete/predecessor/successor/splay all splay and therefore invalidate live iterators.",
      "join(other) consumes both trees and split(key) consumes its receiver; later calls throw ConsumedError.",
      "join requires every key in the receiver to be compared smaller than every key in other; the disposable right-hand tree is built from your JSON array, so an out-of-order array throws.",
      "`get root()` is typed `unknown`: it is a raw internal node documented for teaching, so the demo narrows it defensively before drawing.",
      "No balance metadata exists to draw — the badge is the cached subtree size, which is real data, not a balance factor.",
    ],
    tags: ["tree", "bst", "splay", "self-adjusting", "ordered map", "cache", "locality"],
  },

  factory: {
    create: () => buildSeeded(),
    initialState:
      "Seeded with keys 10, 20, 25, 30, 35, 40, 45, 50, 60, 65, 70, 80 (values \"v<key>\"), inserted as 50, 30, 70, 20, 40, 60, 80, 10, 25, 35, 45, 65, then one get(40) splays 40 to the root. The caption lists that access path; the badge on each node is its cached subtree size.",
  },

  methods: [
    ...baseMethods,
    {
      name: "splay",
      signature: "splay(key: K): void",
      doc: "Splay the key to the root, or splay the last node on the search path when it is absent.",
      params: [
        {
          name: "key",
          type: "K",
          required: true,
          kind: "value",
          placeholder: "45",
          description: "Key whose node should end up at the root.",
        },
      ],
      invoke: (tree, args) => {
        const key = arg(args, 0, "key");
        recordAccess(tree, key, () => tree.splay(key));
      },
      resultKind: "void",
      mutates: true,
      note: "Watch the real tree reshaping: the accessed key ends at the root.",
    },
    {
      name: "height",
      signature: "get height(): number",
      doc: "Height in edges, measured from the exposed root by this adapter (the class does not cache one).",
      invoke: (tree) => splayHeight(asSplayRoot(tree.root)),
      resultKind: "number",
      note: "Measured O(n) walk of the real node layout.",
    },
    {
      name: "root",
      signature: "get root(): unknown | null",
      doc: "The raw root node, exposed by the class for teaching and invariant inspection.",
      invoke: (tree) => tree.root,
      formatResult: (_value, tree) => (isConsumed(tree) ? "consumed — no root" : describeRoot(tree)),
      resultKind: "custom",
    },
    {
      name: "join",
      signature: "join(other: SplayTreeLike<K, V>): SplayTree<K, V>",
      doc: "Splay the maximum of this tree and the minimum of other, then hang them together; consumes both.",
      params: [joinKeysParam],
      invoke: (tree, args) => {
        const keys = arg<unknown[]>(args, 0, "otherKeys");
        const receiverKeys = liveKeys(tree) ?? [];
        const other = new SplayTree<unknown, unknown>();
        for (const key of keys) other.set(key, seedValue(key));
        const joined = tree.join(other);
        setResultNote(joined, `${joinText(joined, keys, receiverKeys)}\nthe max of the left tree became the root, then the two trees were linked.`);
        return joined;
      },
      formatResult: (value) => formatJoinResult(value),
      returnsInstance: true,
      mutates: true,
      note: "Consumes the live tree and the disposable tree built from your keys.",
    },
    {
      name: "split",
      signature: "split(key: K): [SplayTree<K, V>, SplayTree<K, V>]",
      doc: "Splay key to the root, then detach the two subtrees as new trees; consumes the receiver.",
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
          splitText(left, right) + `\ncut at ${labelOf(cut)} — the right half is a live instance too, but only the left can be kept by the shell.`,
        );
        return left;
      },
      formatResult: (value) => formatSplitResult(value),
      returnsInstance: true,
      mutates: true,
      note: "Consumes the live tree; the returned value is the left half.",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<K, V>(json: unknown, compare?): SplayTree<K, V>",
      doc: "Rebuild a splay tree from the JSON record produced by serialize(); unsorted or duplicate keys throw.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"SplayTree","version":1,"entries":[[1,"a"]]}',
          description: "Serialized SplayTree record (string or already-parsed object).",
        },
      ],
      invoke: (args) => SplayTree.deserialize(arg(args, 0, "json")),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Real pointer layout",
    note:
      "Unlike the balanced trees, SplayTree documents `get root(): unknown` as the raw node exposed for teaching, so this is the REAL tree: `{ key, value, left, right, parent, size }`. The badge is the cached subtree size (real data), the hot node is the current root, and the highlighted nodes are the keys on the last splay path — after each operation the shape is whatever the accesses made it.",
    render(host, tree) {
      if (isConsumed(tree)) {
        renderEmpty(host, "tree consumed by join/split — press Reset state");
        return;
      }
      renderSplayTree(host, tree);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    if (isConsumed(tree)) {
      return [{ label: "state", value: "consumed by join/split", hint: "press Reset state" }];
    }
    const root = asSplayRoot(tree.root);
    const entries = tree.toArray();
    const keys = entries.map(([key]) => key);
    return [
      { label: "root key", value: root === null ? "— (empty)" : labelOf(root.key), hint: "the most recently splayed node" },
      { label: "height (measured)", value: String(splayHeight(root)), hint: "no cached height; measured from the real root" },
      { label: "size", value: String(tree.size) },
      { label: "root subtree size", value: root?.size === undefined ? "not exposed" : String(root.size) },
      { label: "keys (in order)", value: formatKeyList(keys, 16) },
      { label: "subtree-size check", value: root === null ? "—" : `${root.size} stored vs ${tree.size} actual` },
    ];
  },
});
