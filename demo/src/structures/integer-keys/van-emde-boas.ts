/**
 * PHASE 7 — van Emde Boas tree adapter (id `van-emde-boas-tree`).
 *
 * The drawing is the structure's actual idea: the universe is split into `high`/`low`
 * halves, the summary tree stores which high halves are non-empty, and each cluster is a
 * smaller vEB tree over the low half. The private `_root` (a `VebNode`) is read directly;
 * nodes with at most five bits are real bitmask leaves, and their 16-bit `leafMask` is
 * drawn as a cell strip. A predecessor/successor query is re-narrated by splitting the
 * probe key the same way the library does.
 */
import { VanEmdeBoasTree } from "@ds/integer-keys/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { StructureVisualizer } from "../../registry/types.ts";
import {
  binary,
  canvas,
  drawBox,
  drawLine,
  drawText,
  intParam,
  keyLabel,
  seededKeys,
  splitKey,
  theme,
} from "./shared.ts";
import type { Tone } from "./shared.ts";

interface VebNodeView {
  bits: number;
  isLeaf: boolean;
  lowBits: number;
  highBits: number;
  min: number;
  max: number;
  leafMask: number;
  summary: VebNodeView | null;
  clusters: Map<number, VebNodeView> | null;
}

interface VebView {
  _root: VebNodeView;
  _bits: number;
}

type Op =
  | { kind: "insert"; key: number }
  | { kind: "delete"; key: number }
  | { kind: "query"; query: string; key: number; result: number | undefined }
  | { kind: "min" | "max" | "clear" | "other" };

const memory = new WeakMap<object, Op>();
const BITS = 8;

function viewOf(tree: VanEmdeBoasTree<number>): VebView {
  return tree as unknown as VebView;
}

function opText(op: Op | undefined): string {
  if (op === undefined) return "no operation yet — try set or predecessor";
  switch (op.kind) {
    case "insert":
      return `set(${op.key}) → inserted`;
    case "delete":
      return `delete(${op.key})`;
    case "query":
      return `${op.query}(${op.key}) → ${keyLabel(op.result)}`;
    case "min":
      return "min()";
    case "max":
      return "max()";
    case "clear":
      return "clear()";
    default:
      return "operation";
  }
}

/** Draw the leaf bitmask as 16 tiny cells; real `leafMask`, filled where a key is present. */
function leafMaskRow(
  svg: SVGSVGElement,
  x: number,
  y: number,
  mask: number,
  highlightLow: number | undefined,
): void {
  const cell = 6;
  for (let bit = 0; bit < 16; bit++) {
    const present = ((mask >>> bit) & 1) === 1;
    const tone: Tone = bit === highlightLow && present
      ? "hot"
      : present
        ? "good"
        : "dim";
    drawBox(svg, x + bit * (cell + 1), y, cell, cell, { tone, rx: 1 });
  }
}

const visualizer: StructureVisualizer<VanEmdeBoasTree<number>> = {
  view: "Recursive high/low split",
  note:
    "Root, summary and cluster boxes are the live VebNode fields; leaf masks are the real 16-bit leafMask values. Only the top recursion level is drawn, since deeper levels repeat the same split.",
  render(host, tree, ctx) {
    const view = viewOf(tree);
    const root = view._root;
    const op = memory.get(tree);
    const bits = view._bits;
    const keys = [...tree.keys()];

    const width = Math.max(760, 0);
    const height = 470;
    const { svg } = canvas(
      host,
      width,
      height,
      `U = 2^${bits} = ${2 ** bits} keys, n = ${tree.size} · ${opText(op)} · next split: ${bits} bits → ${root.bits > 5 ? `${root.highBits} high | ${root.lowBits} low` : "leaf"}`,
    );

    // Bit decomposition banner for the probe key (or the inserted key).
    const probe = op !== undefined && "key" in op ? op.key : (keys[0] ?? 0);
    const split = splitKey(probe, root.lowBits);
    drawText(svg, 24, 22, "probe key", { anchor: "start", size: 10, color: theme.muted });
    drawText(svg, 24, 44, binary(probe, bits), { anchor: "start", size: 18, color: theme.accent, weight: 600 });
    drawText(svg, 190, 44, `= high ${split.high} (${binary(split.high, root.highBits)}) · low ${split.low} (${binary(split.low, root.lowBits)})`, {
      anchor: "start",
      size: 11,
      color: theme.muted,
    });

    const rootX = 40;
    const rootY = 80;
    const rootW = 210;
    const rootH = 74;
    drawBox(svg, rootX, rootY, rootW, rootH, { tone: "hot" });
    drawText(svg, rootX + 10, rootY + 20, `root · ${root.bits} bits`, { anchor: "start", size: 11, weight: 600 });
    drawText(svg, rootX + 10, rootY + 40, `min ${keyLabel(root.min === -1 ? undefined : root.min)} · max ${keyLabel(root.max === -1 ? undefined : root.max)}`, {
      anchor: "start",
      size: 10,
      color: theme.muted,
    });
    drawText(svg, rootX + 10, rootY + 58, `${root.clusters?.size ?? 0} cluster${(root.clusters?.size ?? 0) === 1 ? "" : "s"} · summary ${root.summary?.min === -1 ? "empty" : "non-empty"}`, {
      anchor: "start",
      size: 10,
      color: theme.muted,
    });

    const childX = 330;
    const childW = 380;
    const childH = 48;
    const gap = 8;
    const children: Array<{ node: VebNodeView; label: string; tone: Tone; low: number | undefined }> = [];
    if (root.summary !== null) {
      children.push({
        node: root.summary,
        label: "summary (which high halves exist)",
        tone: root.summary.min === -1 ? "dim" : "good",
        low: undefined,
      });
    }
    const clusterEntries = [...(root.clusters ?? new Map<number, VebNodeView>())].sort((a, b) => a[0] - b[0]);
    for (const [high, node] of clusterEntries) {
      children.push({
        node,
        label: `cluster high=${high} (${binary(high, root.highBits)})`,
        tone: high === split.high ? "hot" : "normal",
        low: high === split.high ? split.low : undefined,
      });
    }

    let y = 80;
    for (const child of children) {
      drawLine(svg, rootX + rootW, rootY + rootH / 2, childX - 10, y + childH / 2, {
        tone: child.tone === "dim" ? "dim" : "normal",
      });
      drawBox(svg, childX, y, childW, childH, { tone: child.tone });
      drawText(svg, childX + 10, y + 16, child.label, { anchor: "start", size: 10, weight: 600 });
      if (child.node.isLeaf) {
        drawText(svg, childX + 10, y + 33, `leaf · ${child.node.bits} bits · min ${keyLabel(child.node.min === -1 ? undefined : child.node.min)} · max ${keyLabel(child.node.max === -1 ? undefined : child.node.max)}`, {
          anchor: "start",
          size: 9,
          color: theme.muted,
        });
        leafMaskRow(svg, childX + 118, y + 36, child.node.leafMask, child.low);
      } else {
        drawText(svg, childX + 10, y + 33, `${child.node.bits} bits · ${child.node.clusters?.size ?? 0} clusters · summary ${child.node.summary?.min === -1 ? "empty" : "non-empty"}`, {
          anchor: "start",
          size: 9,
          color: theme.muted,
        });
      }
      y += childH + gap;
    }

    const noteY = Math.max(y + 8, 300);
    drawText(svg, 40, noteY, `low-half leaf masks (16 low keys per cluster): filled = key present, orange = probe's low ${split.low}`, {
      anchor: "start",
      size: 10,
      color: theme.muted,
    });
    drawText(svg, 40, noteY + 24, `descend: cluster[${split.high}] → recurse on ${root.lowBits} low bits → leaf mask bit ${split.low}`, {
      anchor: "start",
      size: 10,
      color: theme.accent,
    });
    drawText(svg, 40, noteY + 44, `stored keys: ${keys.join(", ") || "(empty)"}`, {
      anchor: "start",
      size: 10,
      color: theme.muted,
    });
    if (ctx.snapshot.length > 0) {
      drawText(svg, 40, noteY + 64, "O(log log U) worst case: the universe halves at every level, so only log log U levels are visited.", {
        anchor: "start",
        size: 9,
        color: theme.faint,
      });
    }
  },
};

const keyParam = intParam("key", "Integer key in [0, 2^8); out-of-universe values throw RangeError.", {
  defaultValue: "154",
  placeholder: "154",
});

export const vanEmdeBoasTree = defineStructure<VanEmdeBoasTree<number>>({
  meta: {
    id: "van-emde-boas-tree",
    name: "VanEmdeBoasTree",
    module: "integer-keys",
    phase: 7,
    family: "Bounded-universe recursive trie",
    summary:
      "A van Emde Boas tree splits the universe into high and low halves: the summary tree records which high halves are non-empty and each cluster recurses on the low half, giving min/max in O(1) and predecessor/successor in O(log log U).",
    useCases:
      "Reach for a vEB tree when keys are machine integers from a bounded universe and you need predecessor/successor or the minimum under a stream of inserts and deletes: IP-address routing tables (longest-prefix style lookups), timer wheels and scheduler queues keyed by tick, order-statistics over small integer ids, and database index pages whose keys are dense. Its discriminator is worst-case O(log log U) rather than expected: the recursive summary is deterministic, so there are no hash collisions and no rehash pauses. Against an x-fast trie it trades memory for predictability — x-fast is expected O(1) lookup but needs a hash table per level (O(n log U) nodes) and a doubly linked leaf list, while y-fast cuts that space to O(n) but only amortizes the update cost. A plain balanced BST is better when the universe is huge relative to n or keys are not integers, because vEB's advantage disappears once log log U approaches log n.",
    complexity: [
      { operation: "get / has", bound: "O(log log U)", note: "descends one high/low split per level" },
      { operation: "set / insert", bound: "O(log log U)", note: "lazy minimum stored at the node" },
      { operation: "delete", bound: "O(log log U)", note: "promotes the summary minimum" },
      { operation: "min / max", bound: "O(1)", note: "cached at the root" },
      { operation: "predecessor / successor", bound: "O(log log U)", note: "summary plus one cluster descent" },
      { operation: "space", bound: "O(n log U)", note: "hashed clusters; O(U) if every cluster is materialized" },
      { operation: "iterate keys", bound: "O(n log log U)", note: "successor chain" },
      { operation: "validate", bound: "O(n log U)", note: "checks summary/cluster containment" },
    ],
    caveats: [
      "Keys must be integers in [0, 2^bits) with bits in [1, 32]; arithmetic on a 32-bit universe is exact in doubles but bitwise leaf masks only cover 5 bits.",
      "The textbook structure allocates O(U) when clusters are materialized eagerly; this implementation creates clusters lazily and stores them in a Map, so space is O(n log U) but the theoretical O(U) worst case still explains why it is not used for huge sparse universes.",
      "The minimum is stored lazily at each node and is absent from its cluster; deleting or reading clusters without honouring that convention gives wrong answers, which is why the public map surface is the safe entry point.",
      "Iteration is a successor chain, not an array scan, so it costs O(n log log U) rather than O(n).",
    ],
    tags: ["integer", "universe", "predecessor", "bit-trie", "log-log"],
  },
  factory: {
    create(ctx) {
      const tree = new VanEmdeBoasTree<number>({ bits: BITS });
      for (const key of seededKeys(ctx.seed, BITS, 7)) tree.set(key, key);
      return tree;
    },
    initialState: "8-bit universe [0, 256), 7 seeded keys, each mapped to itself.",
  },
  methods: [
    {
      name: "set",
      signature: "set(key: number, value: number): this",
      doc: "Insert or replace a key; the value is stored alongside it (this page maps key → key).",
      params: [keyParam],
      invoke: (tree, args) => {
        const key = arg<number>(args, 0, "key");
        tree.set(key, key);
        memory.set(tree, { kind: "insert", key });
        return tree;
      },
      resultKind: "this",
      mutates: true,
    },
    {
      name: "get",
      signature: "get(key: number): number | undefined",
      doc: "Return the value stored at a key, or undefined when absent.",
      params: [keyParam],
      invoke: (tree, args) => {
        const key = arg<number>(args, 0, "key");
        const result = tree.get(key);
        memory.set(tree, { kind: "query", query: "get", key, result });
        return result;
      },
      resultKind: "scalar",
    },
    {
      name: "has",
      signature: "has(key: number): boolean",
      doc: "Membership test in O(log log U).",
      params: [keyParam],
      invoke: (tree, args) => {
        const key = arg<number>(args, 0, "key");
        return tree.has(key);
      },
      resultKind: "boolean",
    },
    {
      name: "delete",
      signature: "delete(key: number): boolean",
      doc: "Remove a key, reporting whether it was present.",
      params: [keyParam],
      invoke: (tree, args) => {
        const key = arg<number>(args, 0, "key");
        const removed = tree.delete(key);
        memory.set(tree, { kind: "delete", key });
        return removed;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "min",
      signature: "min(): [number, number] | undefined",
      doc: "Smallest entry in O(1) from the cached root minimum.",
      invoke: (tree) => {
        memory.set(tree, { kind: "min" });
        return tree.min();
      },
      resultKind: "json",
    },
    {
      name: "max",
      signature: "max(): [number, number] | undefined",
      doc: "Largest entry in O(1) from the cached root maximum.",
      invoke: (tree) => {
        memory.set(tree, { kind: "max" });
        return tree.max();
      },
      resultKind: "json",
    },
    {
      name: "predecessor",
      signature: "predecessor(key: number): [number, number] | undefined",
      doc: "Largest entry strictly below key, descending through summary and cluster.",
      params: [keyParam],
      invoke: (tree, args) => {
        const key = arg<number>(args, 0, "key");
        const entry = tree.predecessor(key);
        memory.set(tree, { kind: "query", query: "predecessor", key, result: entry?.[0] });
        return entry;
      },
      resultKind: "json",
    },
    {
      name: "successor",
      signature: "successor(key: number): [number, number] | undefined",
      doc: "Smallest entry strictly above key, descending through summary and cluster.",
      params: [keyParam],
      invoke: (tree, args) => {
        const key = arg<number>(args, 0, "key");
        const entry = tree.successor(key);
        memory.set(tree, { kind: "query", query: "successor", key, result: entry?.[0] });
        return entry;
      },
      resultKind: "json",
    },
    {
      name: "keys",
      signature: "keys(): IterableIterator<number>",
      doc: "Ascending key iterator, produced by a successor chain.",
      invoke: (tree) => [...tree.keys()],
      resultKind: "list",
    },
    {
      name: "size",
      signature: "size: number",
      doc: "Number of stored keys.",
      invoke: (tree) => tree.size,
      resultKind: "number",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the summary/cluster invariants against every stored key.",
      invoke: (tree) => tree.validate(),
      resultKind: "boolean",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Serialize the sorted entries and bit width.",
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Remove every key and reset the recursive nodes.",
      invoke: (tree) => {
        tree.clear();
        memory.set(tree, { kind: "clear" });
      },
      resultKind: "void",
      mutates: true,
    },
  ],
  visualizer,
  deriveState(tree) {
    const view = viewOf(tree);
    return [
      { label: "size", value: String(tree.size) },
      { label: "universe", value: `2^${view._bits} = ${2 ** view._bits}` },
      { label: "root split", value: `${view._root.highBits} high + ${view._root.lowBits} low bits` },
      { label: "clusters at root", value: String(view._root.clusters?.size ?? 0) },
      { label: "leaf threshold", value: "5 bits (32-bit mask, 16 shown)" },
      { label: "last op", value: opText(memory.get(tree)) },
    ];
  },
});
