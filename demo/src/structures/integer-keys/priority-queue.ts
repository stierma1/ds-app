/**
 * PHASE 7 — integer priority queue adapter (id `integer-priority-queue`).
 *
 * The queue is a van Emde Boas tree of key counts, so the drawing is a bucket strip: one
 * column per distinct key with one cell per occurrence, and a cursor at the current minimum.
 * push adds a cell, pop removes the cursor cell and moves the cursor to the next non-empty
 * bucket. Distinct keys and counts come from the real `_counts` vEB.
 */
import { IntegerPriorityQueue } from "@ds/integer-keys/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { StructureVisualizer } from "../../registry/types.ts";
import {
  canvas,
  drawBox,
  drawLine,
  drawText,
  intParam,
  keyLabel,
  mulberry32,
  theme,
} from "./shared.ts";

interface PqView {
  _bits: number;
  _counts: { min(): [number, number] | undefined; max(): [number, number] | undefined; size: number };
}

type Op =
  | { kind: "push"; key: number }
  | { kind: "pop"; key: number | undefined }
  | { kind: "decrease"; from: number; to: number; moved: boolean }
  | { kind: "peek"; key: number | undefined }
  | { kind: "other" };

const memory = new WeakMap<object, Op>();
const BITS = 8;

function viewOf(queue: IntegerPriorityQueue): PqView {
  return queue as unknown as PqView;
}

function bucketsOf(queue: IntegerPriorityQueue): Array<{ key: number; count: number }> {
  return queue.toArray().reduce<Array<{ key: number; count: number }>>((rows, key) => {
    const last = rows[rows.length - 1];
    if (last !== undefined && last.key === key) last.count += 1;
    else rows.push({ key, count: 1 });
    return rows;
  }, []);
}

function opText(op: Op | undefined): string {
  if (op === undefined) return "no operation yet";
  switch (op.kind) {
    case "push":
      return `push(${op.key})`;
    case "pop":
      return `pop() → ${keyLabel(op.key)}`;
    case "decrease":
      return `decreaseKey(${op.from}, ${op.to}) → ${op.moved}`;
    case "peek":
      return `peek() → ${keyLabel(op.key)}`;
    default:
      return "operation";
  }
}

const visualizer: StructureVisualizer<IntegerPriorityQueue> = {
  view: "Key buckets + minimum cursor",
  note:
    "Each column is a real distinct key in the backing van Emde Boas count map (`_counts`); each cell is one occurrence. The cursor is the queue's current minimum, read with peek().",
  render(host, queue, _ctx) {
    const view = viewOf(queue);
    const op = memory.get(queue);
    const buckets = bucketsOf(queue);
    const minimum = queue.peek();

    const width = Math.max(760, 70 + buckets.length * 82);
    const height = 310;
    const { svg } = canvas(
      host,
      width,
      height,
      `${queue.size} occurrence${queue.size === 1 ? "" : "s"} in ${buckets.length} bucket${buckets.length === 1 ? "" : "s"} · min ${keyLabel(minimum)} · ${opText(op)}`,
    );

    drawText(svg, 24, 22, "distinct-key buckets (backing vEB of counts)", { anchor: "start", size: 11, weight: 600 });
    drawText(svg, 24, 40, `universe 2^${view._bits} = ${2 ** view._bits} · push/pop/peek O(log log U)`, {
      anchor: "start",
      size: 10,
      color: theme.muted,
    });

    const baseY = 250;
    const cellH = 22;
    const cellW = 58;
    const startX = 52;
    for (let index = 0; index < buckets.length; index++) {
      const bucket = buckets[index] as { key: number; count: number };
      const x = startX + index * (cellW + 20);
      const isMin = bucket.key === minimum;
      const touched = op !== undefined && "key" in op && op.key === bucket.key;
      drawText(svg, x + cellW / 2, baseY + 18, String(bucket.key), { size: 11, weight: 600 });
      for (let cell = 0; cell < bucket.count; cell++) {
        drawBox(svg, x, baseY - (cell + 1) * (cellH + 4), cellW, cellH, {
          tone: isMin ? "hot" : touched ? "good" : "normal",
        });
      }
      drawText(svg, x + cellW / 2, baseY - bucket.count * (cellH + 4) - 12, `×${bucket.count}`, {
        size: 9,
        color: theme.muted,
      });
      if (isMin) {
        const cursorY = baseY - bucket.count * (cellH + 4) - 34;
        drawText(svg, x + cellW / 2, cursorY, "min ↓", { size: 10, color: theme.hot, weight: 600 });
        drawLine(svg, x + cellW / 2, cursorY + 8, x + cellW / 2, cursorY + 18, { tone: "hot", width: 1.6 });
      }
    }

    if (buckets.length === 0) {
      drawText(svg, startX, 150, "queue is empty — push a key to start", { anchor: "start", size: 12, color: theme.faint });
    }

    // Show the backing vEB's cached extremes.
    const minEntry = view._counts.min();
    const maxEntry = view._counts.max();
    drawText(svg, 24, 286, `backing vEB: min ${minEntry === undefined ? "none" : `${minEntry[0]} (×${minEntry[1]})`} · max ${maxEntry === undefined ? "none" : `${maxEntry[0]} (×${maxEntry[1]})`}`, {
      anchor: "start",
      size: 10,
      color: theme.muted,
    });

    if (op?.kind === "pop" && op.key !== undefined) {
      drawText(svg, width - 24, 40, `pop removed key ${op.key}; cursor advanced`, {
        anchor: "end",
        size: 10,
        color: theme.good,
      });
    }
    if (op?.kind === "decrease") {
      drawText(svg, width - 24, 40, `decreaseKey moved ${op.from} → ${op.to}${op.moved ? "" : " (rejected)"}`, {
        anchor: "end",
        size: 10,
        color: op.moved ? theme.good : theme.bad,
      });
    }
  },
};

export const integerPriorityQueue = defineStructure<IntegerPriorityQueue>({
  meta: {
    id: "integer-priority-queue",
    name: "IntegerPriorityQueue",
    module: "integer-keys",
    phase: 7,
    family: "Bounded-universe priority queue",
    summary:
      "A priority queue over integer keys in a fixed universe, backed by a van Emde Boas tree of occurrence counts: push, pop, peek and decreaseKey are O(log log U) while duplicates are popped in ascending order.",
    useCases:
      "Use it where priorities are small machine integers and the queue is hot: timer and timeout wheels in a server, event schedulers keyed by tick or sequence number, Dijkstra frontier queues on graphs with small integer weights, and rate limiter buckets. Because the backing vEB stores counts rather than one node per occurrence, duplicates are cheap and popping is a cursor move to the next non-empty key rather than a comparison. Against a binary heap it trades comparison-based generality for integer structure: O(log log U) instead of O(log n), but O(U) worst-case space if the count map is dense. Against a bucket queue it keeps the same spirit but scales to 2^32 keys without allocating all buckets; a radix heap is the usual choice when keys are 64-bit integers and monotone decreaseKey matters.",
    complexity: [
      { operation: "push", bound: "O(log log U)", note: "increments one count in the vEB" },
      { operation: "pop", bound: "O(log log U)", note: "removes the minimum, cursor moves to next non-empty key" },
      { operation: "peek", bound: "O(1)", note: "cached vEB minimum" },
      { operation: "decreaseKey", bound: "O(log log U)", note: "moves one occurrence to a strictly smaller key" },
      { operation: "toArray", bound: "O(n log log U)", note: "expands counts in ascending key order" },
      { operation: "space", bound: "O(U) worst case", note: "O(distinct keys × log U) with lazy vEB clusters" },
      { operation: "clear", bound: "O(1)", note: "resets the count map" },
    ],
    caveats: [
      "Keys must be integers in [0, 2^bits) with bits in [1, 32]; storing a non-integer or out-of-universe key throws RangeError.",
      "Duplicate keys are allowed and popped in ascending order — this is a multiset, not a strict set.",
      "decreaseKey moves one occurrence and returns false when the key is absent or newKey is not strictly smaller; it never increases a key.",
      "The vEB count map's O(U) worst-case space is why this is a bounded-universe structure: do not use it for sparse 64-bit priorities.",
    ],
    tags: ["integer", "priority-queue", "van-emde-boas", "bounded-universe", "duplicates"],
  },
  factory: {
    create(ctx) {
      const queue = new IntegerPriorityQueue({ bits: BITS });
      const random = mulberry32(ctx.seed);
      for (let index = 0; index < 7; index++) {
        queue.push(Math.floor(random() * 16));
      }
      return queue;
    },
    initialState: "8-bit universe, 7 seeded occurrences drawn from keys 0…15.",
  },
  methods: [
    {
      name: "push",
      signature: "push(value: number): void",
      doc: "Insert one occurrence of an integer key.",
      params: [intParam("value", "Integer key in [0, 2^8).", { defaultValue: "4" })],
      invoke: (queue, args) => {
        const key = arg<number>(args, 0, "value");
        queue.push(key);
        memory.set(queue, { kind: "push", key });
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "pop",
      signature: "pop(): number | undefined",
      doc: "Remove and return the minimum key, or undefined when empty.",
      invoke: (queue) => {
        const key = queue.pop();
        memory.set(queue, { kind: "pop", key });
        return key;
      },
      resultKind: "scalar",
      mutates: true,
    },
    {
      name: "peek",
      signature: "peek(): number | undefined",
      doc: "Read the current minimum without removing it.",
      invoke: (queue) => {
        const key = queue.peek();
        memory.set(queue, { kind: "peek", key });
        return key;
      },
      resultKind: "scalar",
    },
    {
      name: "decreaseKey",
      signature: "decreaseKey(oldKey: number, newKey: number): boolean",
      doc: "Move one occurrence from oldKey to the strictly smaller newKey.",
      params: [
        intParam("oldKey", "Existing integer key.", { defaultValue: "7" }),
        intParam("newKey", "Strictly smaller integer key.", { defaultValue: "2" }),
      ],
      invoke: (queue, args) => {
        const from = arg<number>(args, 0, "oldKey");
        const to = arg<number>(args, 1, "newKey");
        const moved = queue.decreaseKey(from, to);
        memory.set(queue, { kind: "decrease", from, to, moved });
        return moved;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "size",
      signature: "size: number",
      doc: "Number of occurrences, counting duplicates.",
      invoke: (queue) => queue.size,
      resultKind: "number",
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True when no occurrence remains.",
      invoke: (queue) => queue.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "toArray",
      signature: "toArray(): number[]",
      doc: "All occurrences in ascending key order.",
      invoke: (queue) => queue.toArray(),
      resultKind: "list",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the count map against the stored size.",
      invoke: (queue) => queue.validate(),
      resultKind: "boolean",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Serialize the multiset as a value array.",
      invoke: (queue) => queue.serialize(),
      resultKind: "string",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Remove every occurrence.",
      invoke: (queue) => {
        queue.clear();
        memory.set(queue, { kind: "other" });
      },
      resultKind: "void",
      mutates: true,
    },
  ],
  visualizer,
  deriveState(queue) {
    const buckets = bucketsOf(queue);
    return [
      { label: "size", value: String(queue.size) },
      { label: "distinct keys", value: String(buckets.length) },
      { label: "universe", value: `2^${viewOf(queue)._bits}` },
      { label: "minimum", value: keyLabel(queue.peek()) },
      { label: "last op", value: opText(memory.get(queue)) },
    ];
  },
});
