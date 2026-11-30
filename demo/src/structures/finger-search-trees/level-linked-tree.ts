/**
 * LevelLinkedTree adapter — a level-linked (2,4)-tree with finger search.
 *
 * The tree keeps a doubly linked list at every level, which is what makes a search from a
 * held finger cost O(log d) instead of O(log n). Those links are internal; the honest view is
 * the ordered strip with each registered finger's rank marked, plus a per-instance finger
 * registry (a Finger object cannot survive a text input).
 */
import { LevelLinkedTree } from "@ds/finger-search-trees/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { inline } from "../../ui/format.ts";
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
  clearFingers,
  dropFinger,
  fingerParam,
  fingerRegistryText,
  fingerSpanText,
  fingerSummary,
  fingerText,
  fingerAtParam,
  moveFinger,
  registerFinger,
  rememberSplitOff,
  renderFingerStrip,
  resolveFinger,
  splitOffText,
} from "./shared.ts";
import type { FingerLike } from "./shared.ts";

const SEED_KEYS: readonly number[] = [50, 30, 70, 20, 40, 60, 80, 10, 25, 35, 45, 65];

const seedValue = (key: unknown): string => `v${String(key)}`;

function buildSeeded(keys: readonly unknown[] = SEED_KEYS): LevelLinkedTree<unknown, unknown> {
  const tree = new LevelLinkedTree<unknown, unknown>();
  for (const key of keys) tree.set(key, seedValue(key));
  return tree;
}

const joinKeysParam = jsonArrayParam(
  "otherKeys",
  "Keys for a disposable right-hand tree. join() requires every one of them to be greater than all keys in the live tree, and consumes both inputs (and invalidates every finger into them).",
  "[90, 95]",
);

export const levelLinkedTree = defineStructure<LevelLinkedTree<unknown, unknown>>({
  meta: {
    id: "level-linked-tree",
    name: "LevelLinkedTree",
    module: "finger-search-trees",
    phase: 4,
    family: "Level-linked (2,4)-tree",
    summary:
      "Ordered map implemented as a level-linked (2,4)-tree: leaves hold the entries and every level is a doubly linked list, so a search that starts from a held finger costs O(log d) in the distance d to the target instead of O(log n).",
    useCases:
      "Reach for a level-linked tree when the access pattern is cursor-like: you hold a position somewhere in a huge ordered collection and then walk, insert or delete next to it — text editors, timeline editors, ordered event logs, and any iterator that must keep working while the collection is mutated. The level links make the successor of a finger O(1) and let a search fan outward from it, so moving one step costs constant time and moving d steps costs O(log d) rather than paying a full root-to-leaf descent each time. Being a (2,4)-tree, it is also cache-friendly: nodes hold three keys and four children, which is far denser than a binary tree. The trade-offs are implementation complexity and a higher constant on plain lookups than an AVL or red-black tree; compared with a finger treap it gives deterministic O(log d) behaviour and stable level links, but the treap's nodes are smaller and its code is much shorter. Choose this when finger-relative locality is the dominant cost; choose the finger treap for a simpler expected-bound alternative.",
    complexity: [
      { operation: "findFrom(finger, key)", bound: "O(log d)", note: "d = number of entries between the finger and the key — the point of the structure" },
      { operation: "successorFrom / predecessorFrom", bound: "O(1)", note: "level links make the neighbour immediate" },
      { operation: "insertAfter(finger, key, value)", bound: "O(log n)", note: "leaf insert is O(1) amortized, but cached counts refresh to the root" },
      { operation: "deleteAt(finger)", bound: "O(log n)", note: "fusion is O(1) amortized; counts refresh upward" },
      { operation: "fingerAt(key)", bound: "O(log n)", note: "a full descent to create the handle" },
      { operation: "search (get/has)", bound: "O(log n)", note: "(2,4)-tree height" },
      { operation: "insert (set) / delete", bound: "O(log n)" },
      { operation: "distance(a, b)", bound: "O(log n)", note: "rank difference via cached subtree counts" },
      { operation: "at / indexOf", bound: "O(log n)", note: "cached subtree counts" },
      { operation: "splitAt(finger)", bound: "O(log n)", note: "destructive: consumes the receiver and invalidates its fingers" },
      { operation: "join(other)", bound: "O(log n)", note: "destructive: consumes both trees" },
      { operation: "iteration / toArray", bound: "O(n)", note: "level-0 leaf links, already sorted" },
    ],
    caveats: [
      "A finger is only a handle: findFrom does not move it, insertAfter moves it to the inserted entry, and deleteAt/delete/clear/join/splitAt invalidate it. Dead handles throw ConcurrentModificationError or ConsumedError.",
      "Finger parameters are text keys: the shell cannot round-trip a Finger object, so this adapter keeps a per-instance registry keyed by the finger's key and resolves it to a live handle (creating one with fingerAt when needed). Keys that stringify identically (10 and \"10\") share a registry slot.",
      "join(other) consumes both trees and splitAt(finger) consumes the receiver; every finger into a consumed tree becomes invalid. The returned instance is the only live one.",
      "join requires every receiver key to be smaller than every key in other — the disposable tree comes from your JSON array, so an out-of-order array throws.",
      "The level links and the (2,4) node layout are internal: the view shows ordered content plus finger ranks, not the tree.",
      "insertAfter requires the new key to fall strictly between the finger and its successor; the library throws RangeError otherwise.",
    ],
    tags: ["tree", "b-tree", "level-linked", "finger search", "locality", "ordered map", "cursor"],
  },

  factory: {
    create: () => buildSeeded(),
    initialState:
      "Seeded with keys 10, 20, 25, 30, 35, 40, 45, 50, 60, 65, 70, 80 (values \"v<key>\"), inserted as 50, 30, 70, 20, 40, 60, 80, 10, 25, 35, 45, 65. Leaves hold up to 3 keys and internal nodes up to 4 children; call fingerAt(50) to start using finger operations.",
  },

  methods: [
    ...orderedMapMethods<LevelLinkedTree<unknown, unknown>>(),
    {
      name: "fingerAt",
      signature: "fingerAt(key: K): Finger<K> | undefined",
      doc: "Full descent to a key, returning a finger handle (and registering it) or undefined when absent.",
      params: [fingerAtParam],
      invoke: (tree, args) => {
        const handle = tree.fingerAt(arg(args, 0, "key"));
        return handle === undefined ? undefined : registerFinger(tree, handle);
      },
      formatResult: (value, tree) =>
        value === undefined ? "undefined   // no entry with that key" : fingerText(tree, value),
      resultKind: "custom",
      note: "The returned handle is registered under its key; use that key in the finger parameters below.",
    },
    {
      name: "findFrom",
      signature: "findFrom(finger: Finger<K>, key: K): [K, V] | undefined",
      doc: "Search outward from a finger: O(log d) in the distance d between the finger and the key.",
      params: [
        fingerParam("finger", "Finger to start from; it does not move."),
        {
          name: "key",
          type: "K",
          required: true,
          kind: "value",
          placeholder: "55",
          description: "Target key; it may be absent (returns undefined) and may lie on either side of the finger.",
        },
      ],
      invoke: (tree, args) => {
        const handle = resolveFinger(tree, arg(args, 0, "finger"));
        return tree.findFrom(handle, arg(args, 1, "key"));
      },
      formatResult: (value) =>
        value === undefined ? "undefined   // key not present" : `[${inline((value as unknown[])[0])}, ${inline((value as unknown[])[1])}]`,
    },
    {
      name: "insertAfter",
      signature: "insertAfter(finger: Finger<K>, key: K, value: V): Finger<K>",
      doc: "Insert strictly between the finger and its successor, move the finger to the new entry, and return it.",
      params: [
        fingerParam("finger", "Position to insert after; the same handle moves to the inserted entry."),
        {
          name: "key",
          type: "K",
          required: true,
          kind: "value",
          placeholder: "55",
          description: "New key: must be greater than the finger's key and smaller than its successor (RangeError otherwise).",
        },
        {
          name: "value",
          type: "V",
          required: true,
          kind: "value",
          placeholder: "\"v55\"",
          description: "Value for the new entry.",
        },
      ],
      invoke: (tree, args) => {
        const handle = resolveFinger(tree, arg(args, 0, "finger"));
        const moved = tree.insertAfter(handle, arg(args, 1, "key"), arg(args, 2, "value"));
        moveFinger(tree, moved);
        return moved;
      },
      formatResult: (value, tree) => fingerText(tree, value),
      mutates: true,
      note: "Moves the finger to the inserted key; the registry is re-keyed.",
    },
    {
      name: "deleteAt",
      signature: "deleteAt(finger: Finger<K>): boolean",
      doc: "Remove the finger's entry and invalidate that finger.",
      params: [fingerParam("finger", "Finger pointing at the entry to remove; it becomes invalid afterwards.")],
      invoke: (tree, args) => {
        const handle = resolveFinger(tree, arg(args, 0, "finger"));
        const removed = tree.deleteAt(handle);
        dropFinger(tree, handle);
        return removed;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "successorFrom",
      signature: "successorFrom(finger: Finger<K>): [K, V] | undefined",
      doc: "Entry immediately after the finger in O(1) via the leaf-level links.",
      params: [fingerParam("finger", "Finger whose successor should be returned.")],
      invoke: (tree, args) => tree.successorFrom(resolveFinger(tree, arg(args, 0, "finger"))),
      formatResult: (value) =>
        value === undefined ? "undefined   // no successor" : `[${inline((value as unknown[])[0])}, ${inline((value as unknown[])[1])}]`,
    },
    {
      name: "predecessorFrom",
      signature: "predecessorFrom(finger: Finger<K>): [K, V] | undefined",
      doc: "Entry immediately before the finger in O(1) via the leaf-level links.",
      params: [fingerParam("finger", "Finger whose predecessor should be returned.")],
      invoke: (tree, args) => tree.predecessorFrom(resolveFinger(tree, arg(args, 0, "finger"))),
      formatResult: (value) =>
        value === undefined ? "undefined   // no predecessor" : `[${inline((value as unknown[])[0])}, ${inline((value as unknown[])[1])}]`,
    },
    {
      name: "distance",
      signature: "distance(a: Finger<K>, b: Finger<K>): number",
      doc: "Absolute rank distance between two fingers in this tree.",
      params: [
        fingerParam("a", "First finger."),
        fingerParam("b", "Second finger."),
      ],
      invoke: (tree, args) =>
        tree.distance(
          resolveFinger(tree, arg(args, 0, "a")),
          resolveFinger(tree, arg(args, 1, "b")),
        ),
      resultKind: "number",
    },
    {
      name: "join",
      signature: "join(other: FingerSearchMap<K, V>): LevelLinkedTree<K, V>",
      doc: "Destructively concatenate a right-hand tree whose keys are all larger, consuming both inputs.",
      params: [joinKeysParam],
      invoke: (tree, args) => {
        const keys = arg<unknown[]>(args, 0, "otherKeys");
        const receiverKeys = liveKeys(tree) ?? [];
        const other = buildSeeded(keys);
        const joined = tree.join(other);
        clearFingers(tree);
        setResultNote(
          joined,
          `${joinText(joined, keys, receiverKeys)}\nevery finger into either input is now invalid (the trees were consumed).`,
        );
        return joined;
      },
      formatResult: (value) => formatJoinResult(value),
      returnsInstance: true,
      mutates: true,
      note: "Consumes the live tree and the disposable tree built from your keys; all fingers become invalid.",
    },
    {
      name: "splitAt",
      signature: "splitAt(finger: Finger<K>): [LevelLinkedTree<K, V>, LevelLinkedTree<K, V>]",
      doc: "Destructively split before the finger's entry, consuming the receiver.",
      params: [fingerParam("finger", "Cut point: entries before this finger go left, this entry and everything after go right.")],
      invoke: (tree, args) => {
        const handle = resolveFinger(tree, arg(args, 0, "finger"));
        const cutKey = (handle as FingerLike).key;
        const [left, right] = tree.splitAt(handle);
        clearFingers(tree);
        rememberSplitOff(left, right);
        setResultNote(
          left,
          `${splitText(left, right)}\nsplit at finger ${labelOf(cutKey)} — every finger into the original is invalid; the left half is returned here, the right half is listed in the State panel.`,
        );
        return left;
      },
      formatResult: (value) => formatSplitResult(value),
      returnsInstance: true,
      mutates: true,
      note: "Consumes the live tree and invalidates its fingers; the returned value is the left half.",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<K, V>(json: unknown, compare?): LevelLinkedTree<K, V>",
      doc: "Rebuild a level-linked tree from the JSON record produced by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"LevelLinkedTree","version":1,"entries":[[1,"a"]]}',
          description: "Serialized LevelLinkedTree record (string or already-parsed object).",
        },
      ],
      invoke: (args) => LevelLinkedTree.deserialize(arg(args, 0, "json")),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Ordered strip + finger registry",
    note:
      "Finger trees expose no nodes: the per-level doubly linked lists and the (2,4) layout are internal. This strip is the ordered content with every registered finger's rank marked (F@key above the cell), which is exactly the surface findFrom searches over — the O(log d) work happens in links you cannot see.",
    render(host, tree) {
      if (isConsumed(tree)) {
        renderEmpty(host, "tree consumed by join/splitAt — press Reset state");
        return;
      }
      renderFingerStrip(
        host,
        tree,
        `${tree.size} keys in order · fingers: ${fingerSummary(tree)}`,
      );
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    if (isConsumed(tree)) {
      return [{ label: "state", value: "consumed by join/splitAt", hint: "press Reset state" }];
    }
    const entries = tree.toArray();
    const keys = entries.map(([key]) => key);
    const off = splitOffText(tree);
    return [
      { label: "finger registry", value: fingerRegistryText(tree), hint: "key → live Finger handle kept by the adapter" },
      { label: "finger span", value: fingerSpanText(tree), hint: "rank difference between the outermost fingers" },
      { label: "size", value: String(tree.size) },
      { label: "key range", value: entries.length === 0 ? "—" : `${inline(keys[0])} … ${inline(keys[keys.length - 1])}` },
      { label: "order-statistic cost", value: "O(log n)", hint: "cached subtree counts, not a leaf scan" },
      { label: "keys (in order)", value: formatKeyList(keys, 16) },
      ...(off === undefined
        ? []
        : [{ label: "split-off right half", value: off, hint: "not live — the shell can only keep one split result" }]),
    ];
  },
});
