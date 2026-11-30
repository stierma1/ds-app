/**
 * FingerTreap adapter — a treap with cached subtree extremes, giving expected O(log d)
 * search from a held finger.
 *
 * No node access: content, `rng`, and `serialize()` only (priorities are internal and never
 * serialized). The honest view is the ordered strip plus the per-instance finger registry,
 * because a Finger object cannot survive a text input.
 */
import { FingerTreap } from "@ds/finger-search-trees/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { inline } from "../../ui/format.ts";
import { labelOf, renderEmpty } from "../../viz/index.ts";
import {
  formatJoinResult,
  formatKeyList,
  formatSplitResult,
  isConsumed,
  joinText,
  liveKeys,
  orderedMapMethods,
  setResultNote,
  splitText,
} from "../balanced-trees/shared.ts";
import { FALLBACK_SEED, seedOf } from "../randomized/shared.ts";
import {
  clearFingers,
  dropFinger,
  fingerAtParam,
  fingerParam,
  fingerRegistryText,
  fingerSpanText,
  fingerSummary,
  fingerText,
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

function buildSeeded(seed: number): FingerTreap<unknown, unknown> {
  const tree = new FingerTreap<unknown, unknown>(undefined, { rng: seed });
  for (const key of SEED_KEYS) tree.set(key, seedValue(key));
  return tree;
}

/** Disposable right-hand tree for join(), built from the user's JSON array. */
function buildOperand(keys: readonly unknown[]): FingerTreap<unknown, unknown> {
  const tree = new FingerTreap<unknown, unknown>(undefined, { rng: FALLBACK_SEED });
  for (const key of keys) tree.set(key, seedValue(key));
  return tree;
}

export const fingerTreap = defineStructure<FingerTreap<unknown, unknown>>({
  meta: {
    id: "finger-treap",
    name: "FingerTreap",
    module: "finger-search-trees",
    phase: 4,
    family: "Finger-search treap (randomized)",
    summary:
      "Ordered map implemented as a treap whose nodes cache their subtree's extreme keys, so a search that starts from a held finger climbs only until the target lies inside an ancestor's interval and costs expected O(log d).",
    useCases:
      "The finger treap is the finger-search structure to reach for when you want expected O(log d) cursor-relative access with the smallest possible implementation: a random priority per node gives the treap its shape, and two cached extremes per node tell a climbing finger when it has gone far enough, so no level links or (2,4) node surgery is needed. It fits the same workloads as a level-linked tree — editor cursors, ordered logs scanned forward and backward, iterators that survive insertions next to the cursor — and its nodes are lighter than a (2,4)-tree's because there are no child arrays or sibling links. The trade-off is that expected bounds replace deterministic ones: an unlucky priority stream can make a single search O(n), and the seed becomes part of reproducible behaviour. Compared with the level-linked tree it is simpler to reason about and smaller in memory, but successorFrom/predecessorFrom cost a climb rather than O(1) links. Choose the level-linked tree when you need worst-case locality guarantees; choose this when you want the simplest correct finger search.",
    complexity: [
      { operation: "findFrom(finger, key)", bound: "O(log d) expected", note: "d = entries between the finger and the key — the point of the structure" },
      { operation: "successorFrom / predecessorFrom", bound: "O(log d) expected", note: "climbs to a subtree whose interval contains the neighbour" },
      { operation: "insertAfter(finger, key, value)", bound: "O(log n)", note: "treap insert plus cached-size refresh to the root" },
      { operation: "deleteAt(finger)", bound: "O(log n)", note: "treap delete plus refresh" },
      { operation: "fingerAt(key)", bound: "O(log n)", note: "full descent to create the handle" },
      { operation: "search (get/has)", bound: "O(log n) expected" },
      { operation: "insert (set) / delete", bound: "O(log n) expected" },
      { operation: "distance(a, b)", bound: "O(log n)", note: "rank difference via cached subtree sizes" },
      { operation: "at / indexOf", bound: "O(log n) expected" },
      { operation: "splitAt(finger)", bound: "O(log n) expected", note: "destructive: consumes the receiver" },
      { operation: "join(other)", bound: "O(log n) expected", note: "destructive: consumes both trees" },
      { operation: "iteration / toArray", bound: "O(n)" },
    ],
    caveats: [
      "Expected, not worst-case: the treap priorities make O(log d)/O(log n) expected bounds, and the seed is part of the demo state (shown in the State panel).",
      "A finger is only a handle: findFrom does not move it, insertAfter moves it, and deleteAt/delete/clear/join/splitAt invalidate it. This adapter keeps a registry keyed by the finger's key and prunes dead handles lazily.",
      "Finger parameters are text keys because a Finger object cannot round-trip through the shell; a missing registry entry is created with fingerAt(key), and an absent key throws.",
      "join(other) consumes both trees and splitAt(finger) consumes the receiver, invalidating every finger into them; the returned instance is the only live one.",
      "join requires every receiver key to be smaller than every key in other — the disposable tree is built from your JSON array.",
      "Priorities and node layout are internal and not serialized, so the view shows ordered content plus finger ranks, never the real treap shape.",
      "insertAfter requires the new key to fall strictly between the finger and its successor; the library throws RangeError otherwise.",
    ],
    tags: ["tree", "treap", "randomized", "finger search", "locality", "ordered map", "cursor"],
  },

  factory: {
    create: (ctx) => buildSeeded(ctx.seed),
    initialState:
      "Seeded with keys 10, 20, 25, 30, 35, 40, 45, 50, 60, 65, 70, 80 (values \"v<key>\"), inserted as 50, 30, 70, 20, 40, 60, 80, 10, 25, 35, 45, 65 with the shell's per-id seed (shown in the State panel). Call fingerAt(50) to start using finger operations.",
  },

  methods: [
    ...orderedMapMethods<FingerTreap<unknown, unknown>>(),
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
      doc: "Search outward from a finger: expected O(log d) in the distance d between the finger and the key.",
      params: [
        fingerParam("finger", "Finger to start from; it does not move."),
        {
          name: "key",
          type: "K",
          required: true,
          kind: "value",
          placeholder: "55",
          description: "Target key; it may be absent and may lie on either side of the finger.",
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
      doc: "Entry immediately after the finger.",
      params: [fingerParam("finger", "Finger whose successor should be returned.")],
      invoke: (tree, args) => tree.successorFrom(resolveFinger(tree, arg(args, 0, "finger"))),
      formatResult: (value) =>
        value === undefined ? "undefined   // no successor" : `[${inline((value as unknown[])[0])}, ${inline((value as unknown[])[1])}]`,
    },
    {
      name: "predecessorFrom",
      signature: "predecessorFrom(finger: Finger<K>): [K, V] | undefined",
      doc: "Entry immediately before the finger.",
      params: [fingerParam("finger", "Finger whose predecessor should be returned.")],
      invoke: (tree, args) => tree.predecessorFrom(resolveFinger(tree, arg(args, 0, "finger"))),
      formatResult: (value) =>
        value === undefined ? "undefined   // no predecessor" : `[${inline((value as unknown[])[0])}, ${inline((value as unknown[])[1])}]`,
    },
    {
      name: "distance",
      signature: "distance(a: Finger<K>, b: Finger<K>): number",
      doc: "Absolute rank distance between two fingers in this tree.",
      params: [fingerParam("a", "First finger."), fingerParam("b", "Second finger.")],
      invoke: (tree, args) =>
        tree.distance(
          resolveFinger(tree, arg(args, 0, "a")),
          resolveFinger(tree, arg(args, 1, "b")),
        ),
      resultKind: "number",
    },
    {
      name: "join",
      signature: "join(other: FingerSearchMap<K, V>): FingerTreap<K, V>",
      doc: "Destructively concatenate a right-hand tree whose keys are all larger, consuming both inputs.",
      params: [
        {
          name: "otherKeys",
          type: "JSON array",
          required: true,
          kind: "json",
          placeholder: "[90, 95]",
          description:
            "Keys for the disposable right-hand tree (keys must all exceed the live tree's keys). join() consumes both inputs and invalidates every finger.",
        },
      ],
      invoke: (tree, args) => {
        const keys = arg<unknown[]>(args, 0, "otherKeys");
        const receiverKeys = liveKeys(tree) ?? [];
        const joined = tree.join(buildOperand(keys));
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
      signature: "splitAt(finger: Finger<K>): [FingerTreap<K, V>, FingerTreap<K, V>]",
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
      signature: "static deserialize<K, V>(json, compare?, options?): FingerTreap<K, V>",
      doc: "Rebuild from serialize() output; priorities are drawn fresh from a fixed fallback seed.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"FingerTreap","version":1,"entries":[[1,"a"]]}',
          description: "Serialized FingerTreap record; rebuilt with the fixed fallback seed so the result is reproducible.",
        },
      ],
      invoke: (args) => FingerTreap.deserialize(arg(args, 0, "json"), undefined, { rng: FALLBACK_SEED }),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Ordered strip + finger registry",
    note:
      "FingerTreap exposes no nodes (priorities and the treap layout are internal and not serialized), so the strip shows the ordered content with every registered finger's rank marked. The expected O(log d) search happens in the cached subtree intervals you cannot see.",
    render(host, tree) {
      if (isConsumed(tree)) {
        renderEmpty(host, "tree consumed by join/splitAt — press Reset state");
        return;
      }
      renderFingerStrip(
        host,
        tree,
        `${tree.size} keys in order · seed ${seedOf(tree)} · fingers: ${fingerSummary(tree)}`,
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
      { label: "rng seed", value: seedOf(tree), hint: "same seed + same inserts reproduces the treap shape" },
      { label: "key range", value: entries.length === 0 ? "—" : `${inline(keys[0])} … ${inline(keys[keys.length - 1])}` },
      { label: "keys (in order)", value: formatKeyList(keys, 16) },
      ...(off === undefined
        ? []
        : [{ label: "split-off right half", value: off, hint: "not live — the shell can only keep one split result" }]),
    ];
  },
});
