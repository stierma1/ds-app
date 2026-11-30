/**
 * TopDownSplayTree adapter — the Sleator–Tarjan top-down variant.
 *
 * Same real-node view as the bottom-up adapter: `get root(): unknown | null` is documented
 * for teaching, and the node shape is `{ key, value, left, right, size }` — deliberately no
 * parent pointer, because the descent itself splits and reassembles the tree. The view
 * badges the cached subtree size and highlights the last splay path.
 */
import { TopDownSplayTree } from "@ds/splay-trees/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { MethodDescriptor } from "../../registry/types.ts";
import { labelOf, renderEmpty } from "../../viz/index.ts";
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
  extremeKey,
  recordAccess,
  renderSplayTree,
  splayHeight,
} from "./shared.ts";

const SEED_KEYS: readonly number[] = [50, 30, 70, 20, 40, 60, 80, 10, 25, 35, 45, 65];

const seedValue = (key: unknown): string => `v${String(key)}`;

function buildSeeded(keys: readonly unknown[] = SEED_KEYS): TopDownSplayTree<unknown, unknown> {
  const tree = new TopDownSplayTree<unknown, unknown>();
  for (const key of keys) tree.set(key, seedValue(key));
  // One read on load: teaches the splay immediately and leaves a legible root (40, height 5).
  recordAccess(tree, 40, () => tree.get(40));
  return tree;
}

const splayedOverrides: Record<string, Partial<MethodDescriptor<TopDownSplayTree<unknown, unknown>>>> = {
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

const baseMethods = orderedMapMethods<TopDownSplayTree<unknown, unknown>>().map((method) => ({
  ...method,
  ...(splayedOverrides[method.name] ?? {}),
}));

const joinKeysParam = jsonArrayParam(
  "otherKeys",
  "Keys for the disposable right-hand tree. join() requires every one of them to be greater than all keys in the live tree, and consumes both inputs.",
  "[90, 95]",
);

export const topDownSplayTree = defineStructure<TopDownSplayTree<unknown, unknown>>({
  meta: {
    id: "top-down-splay-tree",
    name: "TopDownSplayTree",
    module: "splay-trees",
    phase: 4,
    family: "Self-adjusting BST (top-down splay)",
    summary:
      "Ordered map implemented as a top-down splay tree: one descent splits the tree into smaller-than and larger-than parts and reassembles them around the accessed key, so nodes need no parent pointers.",
    useCases:
      "Pick the top-down variant when memory per node matters or when you want the simplest possible splay implementation: a single pass down the tree builds the left and right result trees and then links the accessed node between them, so there is no climb back up and no parent pointer to maintain. Functionally it has the same adaptive behaviour as the bottom-up tree — repeated accesses become O(1), the working-set bound applies, and the O(log n) guarantee is amortized only — so the choice between the two is mostly about constants and bookkeeping rather than asymptotics. The bottom-up variant can be a little faster in practice because its parent links make the rotation sequence explicit; the top-down variant saves one pointer per node and is easier to write. Neither is a good fit for latency-sensitive or uniformly random access patterns. Choose a red-black tree if you need a worst-case bound; choose a splay tree when a changing hot set is the dominant feature of the workload.",
    complexity: [
      { operation: "search (get/has)", bound: "O(log n) amortized", note: "O(n) worst case for a single access" },
      { operation: "insert (set)", bound: "O(log n) amortized", note: "one descent, then link at the root" },
      { operation: "delete", bound: "O(log n) amortized" },
      { operation: "splay", bound: "O(log n) amortized", note: "single top-down pass; no parent pointers" },
      { operation: "repeated access to the same key", bound: "O(1)" },
      { operation: "at / indexOf", bound: "O(n) worst / O(log n) amortized", note: "pure rank queries; they do NOT splay" },
      { operation: "min / max", bound: "O(log n) amortized", note: "splays the extreme" },
      { operation: "range", bound: "O(log n + k) amortized" },
      { operation: "height (measured)", bound: "O(n)", note: "not cached; measured from the exposed root" },
      { operation: "split", bound: "O(log n) amortized", note: "destructive: consumes the receiver" },
      { operation: "join", bound: "O(log n) amortized", note: "destructive: consumes both trees" },
      { operation: "iteration / toArray", bound: "O(n)", note: "never splays" },
    ],
    caveats: [
      "Bounds are amortized: one access can be O(n), and sorted-order insertion leaves a path-shaped tree that makes a later random lookup expensive.",
      "Reads mutate the shape (get/has/set/delete/predecessor/successor/splay), so live iterators are invalidated by lookups.",
      "join(other) consumes both trees and split(key) consumes its receiver; consumed trees throw ConsumedError on every call.",
      "join requires every receiver key to be smaller than every key in other; the disposable right-hand tree comes from your JSON array.",
      "Nodes carry no parent pointer — the drawing reads left/right/size from the documented root, nothing else exists to show.",
      "`get root()` is typed `unknown`, so the demo narrows it defensively before drawing the real layout.",
    ],
    tags: ["tree", "bst", "splay", "self-adjusting", "top-down", "ordered map", "locality"],
  },

  factory: {
    create: () => buildSeeded(),
    initialState:
      "Seeded with keys 10, 20, 25, 30, 35, 40, 45, 50, 60, 65, 70, 80 (values \"v<key>\"), inserted as 50, 30, 70, 20, 40, 60, 80, 10, 25, 35, 45, 65, then one top-down get(40) splays 40 to the root. Nodes have no parent pointer; the caption lists the access path.",
  },

  methods: [
    ...baseMethods,
    {
      name: "splay",
      signature: "splay(key: K): void",
      doc: "Splay the key to the root with one top-down pass, or splay the last node touched when it is absent.",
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
      signature: "join(other: SplayTreeLike<K, V>): TopDownSplayTree<K, V>",
      doc: "Splay the maximum of this tree and the minimum of other, then link them; consumes both.",
      params: [joinKeysParam],
      invoke: (tree, args) => {
        const keys = arg<unknown[]>(args, 0, "otherKeys");
        const receiverKeys = liveKeys(tree) ?? [];
        const other = new TopDownSplayTree<unknown, unknown>();
        for (const key of keys) other.set(key, seedValue(key));
        const joined = tree.join(other);
        setResultNote(joined, `${joinText(joined, keys, receiverKeys)}\nthe max of the left tree and the min of the right tree meet at the new root.`);
        return joined;
      },
      formatResult: (value) => formatJoinResult(value),
      returnsInstance: true,
      mutates: true,
      note: "Consumes the live tree and the disposable tree built from your keys.",
    },
    {
      name: "split",
      signature: "split(key: K): [TopDownSplayTree<K, V>, TopDownSplayTree<K, V>]",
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
      signature: "static deserialize<K, V>(json: unknown, compare?): TopDownSplayTree<K, V>",
      doc: "Rebuild a balanced tree from the serialize() record without spending the build order on splays.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"TopDownSplayTree","version":1,"entries":[[1,"a"]]}',
          description: "Serialized TopDownSplayTree record (string or already-parsed object).",
        },
      ],
      invoke: (args) => TopDownSplayTree.deserialize(arg(args, 0, "json")),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Real pointer layout",
    note:
      "TopDownSplayTree documents `get root(): unknown` for teaching, so this is the REAL layout: `{ key, value, left, right, size }` — no parent pointer, because the top-down descent restructures as it goes. The badge is the cached subtree size (real data), the hot node is the root, and the highlighted keys are the last splay path.",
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
      { label: "height (measured)", value: String(splayHeight(root)), hint: "measured from the real root; no cached height" },
      { label: "size", value: String(tree.size) },
      { label: "parent links", value: "none", hint: "top-down nodes store key/value/left/right/size only" },
      { label: "keys (in order)", value: formatKeyList(keys, 16) },
      { label: "subtree-size check", value: root === null ? "—" : `${root.size} stored vs ${tree.size} actual` },
    ];
  },
});
