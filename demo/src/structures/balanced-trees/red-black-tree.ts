/**
 * RedBlackTree adapter — a colour-balanced binary search tree.
 *
 * The public surface exposes no node accessors, but `private` is erased at runtime and
 * the live graph is still reachable as `_root`. `rb-view.ts` reads that field
 * defensively and draws the real shape and colouring; if the field is missing or
 * misshapen the page falls back to the honest reconstructed layout. No colour is ever
 * invented.
 */
import { RedBlackTree } from "@ds/balanced-trees/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { inline } from "../../ui/format.ts";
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
} from "./shared.ts";
import { probeRedBlack, renderRedBlackTree } from "./rb-view.ts";

const SEED_KEYS: readonly number[] = [50, 30, 70, 20, 40, 60, 80, 10, 25, 35, 45, 65];

const seedValue = (key: unknown): string => `v${String(key)}`;

function buildSeeded(keys: readonly unknown[] = SEED_KEYS): RedBlackTree<unknown, unknown> {
  const tree = new RedBlackTree<unknown, unknown>();
  for (const key of keys) tree.set(key, seedValue(key));
  return tree;
}

const joinKeysParam = jsonArrayParam(
  "otherKeys",
  "Keys for the disposable right-hand tree. join() requires every one of them to be greater than all keys in the live tree, and consumes both inputs.",
  "[90, 95]",
);

export const redBlackTree = defineStructure<RedBlackTree<unknown, unknown>>({
  meta: {
    id: "red-black-tree",
    name: "RedBlackTree",
    module: "balanced-trees",
    phase: 4,
    family: "Colour-balanced BST (red-black)",
    summary:
      "Ordered map implemented as a red-black tree: nodes carry a colour and the root-to-leaf paths are kept equally black, which bounds the height at 2 log₂(n+1) while rebalancing needs only O(1) rotations per update.",
    useCases:
      "Choose a red-black tree when the workload mixes reads and writes and you care more about cheap updates than the last 20% of lookup height: its height bound (2 log₂(n+1)) is looser than AVL's, but an insert or delete recolours its way up and rotates at most a constant number of times, so writes are predictable and cheap. That trade-off is why most standard-library ordered maps (Java's TreeMap, C++ std::map, the Linux kernel's rbtrees) are red-black trees: they behave well under sustained insertion and deletion rather than bursty reads. If lookups are almost all you do, an AVL tree gives a shorter tree for the same keys; if you need to split and join by weight, use the weight-balanced tree. Here the class caches subtree sizes, so `at`/`indexOf` are also O(log n). Colours are not serialized; the demo reads them defensively off the live private nodes.",
    complexity: [
      { operation: "search (get/has)", bound: "O(log n)", note: "height ≤ 2 log₂(n+1)" },
      { operation: "insert (set)", bound: "O(log n)", note: "O(1) rotations plus recolouring up the path" },
      { operation: "delete", bound: "O(log n)", note: "O(1) rotations plus recolouring" },
      { operation: "height", bound: "O(1)", note: "cached per node" },
      { operation: "at / indexOf", bound: "O(log n)", note: "cached subtree sizes" },
      { operation: "min / max", bound: "O(log n)" },
      { operation: "predecessor / successor", bound: "O(log n)" },
      { operation: "range", bound: "O(log n + k)" },
      { operation: "split", bound: "O(log n)", note: "destructive: consumes the receiver" },
      { operation: "join", bound: "O(log n)", note: "destructive: consumes both trees" },
      { operation: "iteration / toArray", bound: "O(n)" },
      { operation: "serialize", bound: "O(n)" },
    ],
    caveats: [
      "join(other) and split(key) are destructive: join consumes both trees and split consumes its receiver; later calls on a consumed tree throw ConsumedError.",
      "join requires every key in the receiver to be smaller than every key in other — the disposable right-hand tree is built from your JSON array, so an out-of-order array throws.",
      "The height bound is looser than AVL's (2 log₂(n+1) vs 1.44 log₂(n+2)); the payoff is fewer rotations per update.",
      "Node colours are private and not serialized; the visualization reads the private `_root` field at runtime (defensively) to draw the real shape and colours, and falls back to a reconstructed logical layout if that field is unavailable.",
      "undefined is rejected as a key or value.",
      "Iterators are snapshots; mutating mid-iteration throws ConcurrentModificationError.",
    ],
    tags: ["tree", "bst", "balanced", "ordered map", "red-black", "colour"],
  },

  factory: {
    create: () => buildSeeded(),
    initialState:
      "Seeded with keys 10, 20, 25, 30, 35, 40, 45, 50, 60, 65, 70, 80 (values are \"v<key>\"), inserted in the order 50, 30, 70, 20, 40, 60, 80, 10, 25, 35, 45, 65. Compare its height with AVLTree on the same keys.",
  },

  methods: [
    ...orderedMapMethods<RedBlackTree<unknown, unknown>>(),
    {
      name: "height",
      signature: "get height(): number",
      doc: "Height in edges, cached per node: -1 when empty and 0 for a single node.",
      invoke: (tree) => tree.height,
      resultKind: "number",
    },
    {
      name: "join",
      signature: "join(other: BalancedTree<K, V>): RedBlackTree<K, V>",
      doc: "Destructively concatenate a right-hand tree whose keys are all larger, consuming both inputs.",
      params: [joinKeysParam],
      invoke: (tree, args) => {
        const keys = arg<unknown[]>(args, 0, "otherKeys");
        const receiverKeys = liveKeys(tree) ?? [];
        const receiverHeight = tree.height;
        const other = new RedBlackTree<unknown, unknown>();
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
      signature: "split(key: K): [RedBlackTree<K, V>, RedBlackTree<K, V>]",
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
      signature: "static deserialize<K, V>(json: unknown, compare?): RedBlackTree<K, V>",
      doc: "Rebuild a red-black tree from the JSON record produced by serialize(); unsorted or duplicate keys throw.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"RedBlackTree","version":1,"entries":[[1,"a"]]}',
          description: "Serialized RedBlackTree record (string or already-parsed object).",
        },
      ],
      invoke: (args) => RedBlackTree.deserialize(arg(args, 0, "json")),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Real tree with colours",
    note:
      "This view reads the private `_root` field at runtime (TypeScript `private` is erased and property names are not mangled) and walks the actual node pointers, so the shape and the red/black colouring are the real tree, not a reconstruction. Every read is defensive: if `_root` is missing, null on a non-empty tree, cyclic or malformed, the page falls back to the reconstructed logical layout and says so. If the boolean `color` field is absent, the real shape is drawn without colours and the caption says colours are unavailable — colours are never invented. Red and black are also encoded as an R/B badge and different stroke weights, not by hue alone.",
    render(host, tree) {
      renderRedBlackTree(host, tree);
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
    const probe = probeRedBlack(tree);
    const read = probe.kind === "ok";
    const coloured = read && probe.colour;
    const checked = (ok: boolean): string => (ok ? "✓ holds" : "✗ violated");
    return [
      { label: "height", value: String(tree.height), hint: "cached root height in edges; 2 log₂(n+1) bound" },
      { label: "size", value: String(tree.size) },
      {
        label: "root key",
        value: read ? inline(probe.root.key) : probe.kind === "empty" ? "— (empty)" : "unavailable",
        hint: read ? "read from the private `_root` field" : "private `_root` could not be read; drawing falls back",
      },
      {
        label: "root colour",
        value: coloured ? (probe.rootBlack ? "black" : "red") + ` — ${checked(probe.rootBlack)}` : "unavailable",
        hint: "invariant: the root is always black",
      },
      {
        label: "red-red edges",
        value: coloured ? `${probe.redRed} — ${checked(probe.redRed === 0)}` : "unavailable",
        hint: "invariant: a red node may not have a red child",
      },
      {
        label: "black height",
        value: read
          ? probe.blackHeight !== null
            ? `${probe.blackHeight} — ${checked(true)}`
            : `${probe.blackHeights.join(" / ")} — ${checked(false)}`
          : "unavailable",
        hint: "counted down every root→null path; all must match",
      },
      {
        label: "red / black nodes",
        value: coloured ? `${probe.red} / ${probe.black}` : "unavailable",
        hint: coloured ? "counted by walking the real nodes" : "nodes carry no readable boolean colour",
      },
      {
        label: "walked height",
        value: read ? String(probe.height) : "—",
        hint: read && probe.cachedHeight !== null && probe.cachedHeight !== probe.height ? "cached root.height disagrees with the walked depth" : "depth in edges, computed from the real pointers",
      },
      { label: "key range", value: entries.length === 0 ? "—" : `${inline(keys[0])} … ${inline(keys[keys.length - 1])}` },
      { label: "keys (in order)", value: formatKeyList(keys, 16) },
    ];
  },
});
