/**
 * PHASE 7 — y-fast trie adapter (id `y-fast-trie`).
 *
 * The x-fast trie is demoted to a sample layer over bucket representatives; each bucket is
 * a sorted array of Theta(bits) keys. The drawing reads `_index.toArray()` (the real
 * representative → bucket map), the bucket arrays themselves, and the configured bucket
 * size thresholds. The sample layer sits above the buckets it indexes.
 */
import { YFastTrie } from "@ds/integer-keys/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { StructureVisualizer } from "../../registry/types.ts";
import {
  canvas,
  drawBox,
  drawLine,
  drawText,
  intParam,
  keyLabel,
  seededKeys,
  theme,
} from "./shared.ts";

interface BucketView {
  keys: number[];
}

interface YView {
  _bits: number;
  _index: { toArray(): Array<[number, BucketView]> };
  _targetBucketSize: number;
  _maxBucketSize: number;
  _minBucketSize: number;
}

type Op =
  | { kind: "insert" | "delete" | "query"; key: number; result: number | undefined }
  | { kind: "other" };

const memory = new WeakMap<object, Op>();
const BITS = 8;
/** 20 keys so the sampled layer has more than one bucket; 16 is this bits setting's split point. */
const SEED_COUNT = 20;

function viewOf(trie: YFastTrie<number>): YView {
  return trie as unknown as YView;
}

function opText(op: Op | undefined): string {
  if (op === undefined) return "no operation yet";
  if (op.kind === "other") return "operation";
  return `${op.kind}(${op.key})${op.result === undefined ? "" : ` → ${keyLabel(op.result)}`}`;
}

const visualizer: StructureVisualizer<YFastTrie<number>> = {
  view: "Sample layer over sorted buckets",
  note:
    "Representatives are the real keys of the x-fast sample layer (`_index`), and each bucket is the real sorted key array. The first representative is always 0 because it is a lower boundary, not necessarily a stored key.",
  render(host, trie, _ctx) {
    const view = viewOf(trie);
    const op = memory.get(trie);
    const entries = view._index.toArray();
    const buckets = entries.map(([rep, bucket]) => ({ rep, keys: [...bucket.keys].sort((a, b) => a - b) }));
    const key = op !== undefined && "key" in op ? op.key : undefined;
    const activeRep = key === undefined
      ? undefined
      : buckets.find((bucket) => bucket.keys.includes(key))?.rep;

    const columnWidth = Math.max(150, ...buckets.map((bucket) => 34 + bucket.keys.length * 30));
    const width = Math.max(820, 70 + buckets.length * (columnWidth + 18));
    const height = 320;
    const { svg } = canvas(
      host,
      width,
      height,
      `${buckets.length} bucket${buckets.length === 1 ? "" : "s"} · target ${view._targetBucketSize} keys (max ${view._maxBucketSize}, min ${view._minBucketSize}) · ${opText(op)}`,
    );

    drawText(svg, 24, 24, "x-fast sample layer (bucket representatives)", {
      anchor: "start",
      size: 11,
      color: theme.accent,
      weight: 600,
    });
    drawText(svg, 24, 42, "each representative is a lower boundary; lookup finds the greatest rep ≤ key, then binary-searches its bucket", {
      anchor: "start",
      size: 10,
      color: theme.muted,
    });

    const topY = 62;
    let x = 40;
    for (const bucket of buckets) {
      const isActive = bucket.rep === activeRep;
      drawBox(svg, x, topY, 72, 30, { tone: isActive ? "hot" : "good" });
      drawText(svg, x + 36, topY + 15, `rep ${bucket.rep}`, { size: 10 });
      drawLine(svg, x + 36, topY + 30, x + 36, topY + 54, { tone: isActive ? "hot" : "normal", dashed: true });
      drawText(svg, x + 40, topY + 44, `key ${bucket.keys[0] ?? "-"}…`, { anchor: "start", size: 8, color: theme.faint });
      x += columnWidth + 18;
    }

    x = 40;
    const bucketY = topY + 70;
    for (const bucket of buckets) {
      const isActive = bucket.rep === activeRep;
      drawBox(svg, x, bucketY, columnWidth, 86, { tone: isActive ? "hot" : "normal", dashed: !isActive });
      drawText(svg, x + 8, bucketY + 16, `bucket @${bucket.rep} · ${bucket.keys.length} keys`, {
        anchor: "start",
        size: 9,
        color: theme.muted,
      });
      let cellX = x + 8;
      for (const stored of bucket.keys) {
        const tone = stored === key ? "hot" : "good";
        drawBox(svg, cellX, bucketY + 26, 26, 24, { tone, rx: 3 });
        drawText(svg, cellX + 13, bucketY + 38, String(stored), { size: 9 });
        cellX += 28;
      }
      if (bucket.keys.length === 0) {
        drawText(svg, x + 8, bucketY + 38, "(empty)", { anchor: "start", size: 9, color: theme.faint });
      }
      x += columnWidth + 18;
    }

    drawText(svg, 24, bucketY + 116, `sample layer depth: expected O(log log U); update touches the x-fast layer only when a bucket splits, merges or rebalances — amortized to O(1) per key update.`, {
      anchor: "start",
      size: 10,
      color: theme.muted,
    });
    drawText(svg, 24, bucketY + 138, `universe 2^${view._bits} · space linear in keys: ${trie.size} keys in ${buckets.length} bucket${buckets.length === 1 ? "" : "s"}`, {
      anchor: "start",
      size: 10,
      color: theme.faint,
    });
  },
};

const keyParam = intParam("key", "Integer key in [0, 2^8).", { defaultValue: "150" });

export const yFastTrie = defineStructure<YFastTrie<number>>({
  meta: {
    id: "y-fast-trie",
    name: "YFastTrie",
    module: "integer-keys",
    phase: 7,
    family: "Sampled x-fast trie + sorted buckets",
    summary:
      "A y-fast trie keeps an x-fast trie over sampled bucket representatives and stores each bucket as a sorted array of Theta(bits) keys, so lookups stay expected O(log log U) while space drops from O(n log U) to O(n).",
    useCases:
      "Choose a y-fast trie when you want x-fast-style predecessor/successor on a large integer set but cannot pay a trie node per level per key: in-memory routing and flow tables with millions of prefixes, ordered maps in a memory-constrained service, and interval indexes where updates and iteration both matter. Sampling fixes the memory: the x-fast layer indexes one representative per bucket, and each update touches the hash layer only once per Theta(bits) operations, so updates are expected O(log log U) amortized. Against a vEB tree the trade is worst-case guarantees for linear space — vEB is deterministic but can approach O(U); against a plain balanced BST, y-fast wins when the universe is machine-word bounded and keys are dense. For tiny sets the bucket arrays alone are faster, and for static keys a sorted array still wins.",
    complexity: [
      { operation: "get / has", bound: "O(log log U) expected", note: "find bucket, then binary search inside it" },
      { operation: "predecessor / successor", bound: "O(log log U) expected", note: "representative lookup plus in-bucket search" },
      { operation: "set / delete", bound: "O(log log U) amortized expected", note: "x-fast update only on split/merge/rebalance" },
      { operation: "min / max", bound: "O(log log U) expected", note: "first bucket / last bucket" },
      { operation: "space", bound: "O(n)", note: "one bucket entry per key plus O(n / bits) representatives" },
      { operation: "iterate keys", bound: "O(n)", note: "buckets are already sorted" },
      { operation: "validate", bound: "O(n)", note: "checks representative coverage and bucket bounds" },
    ],
    caveats: [
      "Keys must be integers in [0, 2^bits) with bits in [1, 32]; representatives are lower boundaries, so the first bucket's representative is 0 even when 0 is not stored.",
      "All bounds are expected/amortized: the x-fast sample layer hashes prefixes, and bucket split/merge constants depend on the bits-sized target.",
      "Deleting from the only bucket can leave a single representative at 0; the structure stays valid but a bucket may shrink to one key.",
      "This page seeds 20 keys so the bucket layer has more than one bucket; with a dozen keys a single bucket holds everything and the sample layer is one box.",
    ],
    tags: ["integer", "trie", "sampling", "predecessor", "linear-space"],
  },
  factory: {
    create(ctx) {
      const trie = new YFastTrie<number>({ bits: BITS, rng: ctx.seed });
      for (const key of seededKeys(ctx.seed, BITS, SEED_COUNT)) trie.set(key, key);
      return trie;
    },
    initialState: "8-bit universe, 20 seeded keys, bucket target 8 keys (split above 16).",
  },
  methods: [
    {
      name: "set",
      signature: "set(key: number, value: number): this",
      doc: "Insert or replace a key, splitting an overfull bucket in half.",
      params: [keyParam],
      invoke: (trie, args) => {
        const key = arg<number>(args, 0, "key");
        trie.set(key, key);
        memory.set(trie, { kind: "insert", key, result: key });
        return trie;
      },
      resultKind: "this",
      mutates: true,
    },
    {
      name: "get",
      signature: "get(key: number): number | undefined",
      doc: "Locate the representative's bucket and search it.",
      params: [keyParam],
      invoke: (trie, args) => {
        const key = arg<number>(args, 0, "key");
        const result = trie.get(key);
        memory.set(trie, { kind: "query", key, result });
        return result;
      },
      resultKind: "scalar",
    },
    {
      name: "has",
      signature: "has(key: number): boolean",
      doc: "Membership test through the bucket layer.",
      params: [keyParam],
      invoke: (trie, args) => trie.has(arg<number>(args, 0, "key")),
      resultKind: "boolean",
    },
    {
      name: "delete",
      signature: "delete(key: number): boolean",
      doc: "Remove a key, merging or redistributing an underfull bucket.",
      params: [keyParam],
      invoke: (trie, args) => {
        const key = arg<number>(args, 0, "key");
        const removed = trie.delete(key);
        memory.set(trie, { kind: "delete", key, result: removed ? key : undefined });
        return removed;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "predecessor",
      signature: "predecessor(key: number): [number, number] | undefined",
      doc: "Largest entry strictly below key.",
      params: [keyParam],
      invoke: (trie, args) => {
        const key = arg<number>(args, 0, "key");
        const entry = trie.predecessor(key);
        memory.set(trie, { kind: "query", key, result: entry?.[0] });
        return entry;
      },
      resultKind: "json",
    },
    {
      name: "successor",
      signature: "successor(key: number): [number, number] | undefined",
      doc: "Smallest entry strictly above key.",
      params: [keyParam],
      invoke: (trie, args) => {
        const key = arg<number>(args, 0, "key");
        const entry = trie.successor(key);
        memory.set(trie, { kind: "query", key, result: entry?.[0] });
        return entry;
      },
      resultKind: "json",
    },
    {
      name: "min",
      signature: "min(): [number, number] | undefined",
      doc: "Smallest entry in the first bucket.",
      invoke: (trie) => trie.min(),
      resultKind: "json",
    },
    {
      name: "max",
      signature: "max(): [number, number] | undefined",
      doc: "Largest entry in the last bucket.",
      invoke: (trie) => trie.max(),
      resultKind: "json",
    },
    {
      name: "keys",
      signature: "keys(): IterableIterator<number>",
      doc: "Ascending keys, bucket by bucket.",
      invoke: (trie) => [...trie.keys()],
      resultKind: "list",
    },
    {
      name: "size",
      signature: "size: number",
      doc: "Number of stored keys.",
      invoke: (trie) => trie.size,
      resultKind: "number",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check bucket coverage and representative bounds.",
      invoke: (trie) => trie.validate(),
      resultKind: "boolean",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Serialize the sorted entries and bit width.",
      invoke: (trie) => trie.serialize(),
      resultKind: "string",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every bucket and representative.",
      invoke: (trie) => {
        trie.clear();
      },
      resultKind: "void",
      mutates: true,
    },
  ],
  visualizer,
  deriveState(trie) {
    const view = viewOf(trie);
    const entries = view._index.toArray();
    return [
      { label: "size", value: String(trie.size) },
      { label: "universe", value: `2^${view._bits} = ${2 ** view._bits}` },
      { label: "buckets", value: String(entries.length) },
      { label: "bucket target", value: `${view._targetBucketSize} keys (min ${view._minBucketSize}, max ${view._maxBucketSize})` },
      { label: "representatives", value: entries.map(([rep]) => rep).join(", ") || "none" },
      { label: "stretch", value: "sample layer is exact; no approximation" },
    ];
  },
});
