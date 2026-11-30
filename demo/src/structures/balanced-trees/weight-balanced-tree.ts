/**
 * WeightBalancedTree adapter — BB[α] weight-balanced tree with α = 1/4.
 *
 * No node accessor: content, `height`, `compare` and `serialize()` (`{ type, version,
 * entries }`) only. The drawing is the honest `treeFromOrdered` logical layout; the real
 * height is reported separately. Subtree weights are cached internally but not exposed,
 * so they are not drawn.
 */
import { WeightBalancedTree } from "@ds/balanced-trees/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { inline } from "../../ui/format.ts";
import { renderEmpty } from "../../viz/index.ts";
import {
  formatJoinResult,
  formatKeyList,
  formatSplitResult,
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

const SEED_KEYS: readonly number[] = [50, 30, 70, 20, 40, 60, 80, 10, 25, 35, 45, 65];

const seedValue = (key: unknown): string => `v${String(key)}`;

function buildSeeded(keys: readonly unknown[] = SEED_KEYS): WeightBalancedTree<unknown, unknown> {
  const tree = new WeightBalancedTree<unknown, unknown>();
  for (const key of keys) tree.set(key, seedValue(key));
  return tree;
}

const joinKeysParam = jsonArrayParam(
  "otherKeys",
  "Keys for the disposable right-hand tree. join() requires every one of them to be greater than all keys in the live tree, and consumes both inputs.",
  "[90, 95]",
);

export const weightBalancedTree = defineStructure<WeightBalancedTree<unknown, unknown>>({
  meta: {
    id: "weight-balanced-tree",
    name: "WeightBalancedTree",
    module: "balanced-trees",
    phase: 4,
    family: "Weight-balanced BST (BB[α], α = 1/4)",
    summary:
      "Ordered map implemented as a BB[α] tree with α = 1/4: each child subtree holds at most three times its sibling's entries, giving worst-case O(log n) height and enabling split/join that reuse untouched subtrees by weight.",
    useCases:
      "Use a weight-balanced tree when the workload is dominated by split and join rather than by single-key lookups: because the balance condition is stated over subtree sizes, the tree can concatenate two ranges or cut at a key by walking the spine and reusing whole subtrees, without rebuilding anything. That makes it the natural index behind a rope or a persistent sequence, and it also gives exact rank queries from the cached weights. The price is more aggressive rebalancing than either AVL or red-black — every update rebuilds the affected path — so a plain insert/lookup workload will usually be faster on AVL (tightest height) or red-black (cheapest updates). Its height is a little looser than AVL's but its split/join constant factors are far better than rebuilding. In short: read-mostly → AVL, write-heavy → red-black, range-splitting → BB[α].",
    complexity: [
      { operation: "search (get/has)", bound: "O(log n)", note: "each step shrinks the subtree by ≥ 4/3" },
      { operation: "insert (set)", bound: "O(log n)", note: "rebuilds the affected path" },
      { operation: "delete", bound: "O(log n)" },
      { operation: "height", bound: "O(1)", note: "cached per node" },
      { operation: "at / indexOf", bound: "O(log n)", note: "cached subtree sizes" },
      { operation: "min / max", bound: "O(log n)" },
      { operation: "predecessor / successor", bound: "O(log n)" },
      { operation: "range", bound: "O(log n + k)" },
      { operation: "split", bound: "O(log n)", note: "destructive: consumes the receiver; reuses untouched subtrees" },
      { operation: "join", bound: "O(log n)", note: "destructive: consumes both trees; hangs the shorter off the taller" },
      { operation: "iteration / toArray", bound: "O(n)" },
      { operation: "serialize", bound: "O(n)" },
    ],
    caveats: [
      "join(other) and split(key) are destructive: join consumes both trees and split consumes its receiver; a consumed tree throws ConsumedError on every later call.",
      "join requires every key in the receiver to be smaller than every key in other — the disposable right-hand tree comes from your JSON array, so an out-of-order array throws.",
      "Weight-balanced trees rebuild the affected path on every update; for pure insert/lookup workloads AVL or red-black usually wins on constant factors.",
      "Subtree weights are internal: the State panel shows size and height, not the per-node weights.",
      "No node accessors, so the visualization is reconstructed from sorted keys and is not the real shape.",
      "undefined is rejected as a key or value; iterators are snapshots and throw ConcurrentModificationError if the tree is mutated mid-iteration.",
    ],
    tags: ["tree", "bst", "balanced", "ordered map", "weight-balanced", "bb-alpha", "split", "join"],
  },

  factory: {
    create: () => buildSeeded(),
    initialState:
      "Seeded with keys 10, 20, 25, 30, 35, 40, 45, 50, 60, 65, 70, 80 (values are \"v<key>\"), inserted in the order 50, 30, 70, 20, 40, 60, 80, 10, 25, 35, 45, 65. BB[α] with α = 1/4 keeps each child at most 3× its sibling.",
  },

  methods: [
    ...orderedMapMethods<WeightBalancedTree<unknown, unknown>>(),
    {
      name: "height",
      signature: "get height(): number",
      doc: "Height in edges, cached per node: -1 when empty and 0 for a single node.",
      invoke: (tree) => tree.height,
      resultKind: "number",
    },
    {
      name: "join",
      signature: "join(other: BalancedTree<K, V>): WeightBalancedTree<K, V>",
      doc: "Destructively concatenate a right-hand tree whose keys are all larger, consuming both inputs.",
      params: [joinKeysParam],
      invoke: (tree, args) => {
        const keys = arg<unknown[]>(args, 0, "otherKeys");
        const receiverKeys = liveKeys(tree) ?? [];
        const receiverHeight = tree.height;
        const other = new WeightBalancedTree<unknown, unknown>();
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
      note: "Consumes the live tree and the disposable tree built from your keys.",
    },
    {
      name: "split",
      signature: "split(key: K): [WeightBalancedTree<K, V>, WeightBalancedTree<K, V>]",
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
      note: "Consumes the live tree; the returned value is the left half.",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<K, V>(json: unknown, compare?): WeightBalancedTree<K, V>",
      doc: "Rebuild a weight-balanced tree from the JSON record produced by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"WeightBalancedTree","version":1,"entries":[[1,"a"]]}',
          description: "Serialized WeightBalancedTree record (string or already-parsed object).",
        },
      ],
      invoke: (args) => WeightBalancedTree.deserialize(arg(args, 0, "json")),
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
        `${tree.size} keys · real height ${tree.height} · logical balanced layout; per-node weights are internal`,
      );
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    if (isConsumed(tree)) {
      return [{ label: "state", value: "consumed by join/split", hint: "press Reset state" }];
    }
    const entries = tree.toArray();
    const keys = entries.map(([key]) => key);
    return [
      { label: "height", value: String(tree.height), hint: "BB[α] shrink factor 4/3 per level" },
      { label: "size", value: String(tree.size) },
      { label: "α", value: "1/4", hint: "each child holds at most 3× its sibling's entries" },
      { label: "root key", value: "not exposed", hint: "no public node accessor" },
      { label: "key range", value: entries.length === 0 ? "—" : `${inline(keys[0])} … ${inline(keys[keys.length - 1])}` },
      { label: "keys (in order)", value: formatKeyList(keys, 16) },
    ];
  },
});
