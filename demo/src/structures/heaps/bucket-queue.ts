/**
 * BucketQueue — Dial's bucket queue for monotone integer keys. One bucket per key in
 * [0, maxKey] and a cursor that only moves forward. The page shows the buckets, the cursor and
 * the monotone invariant, because that cursor is the whole data structure: O(1) push/pop until
 * the key sequence decreases, which then throws RangeError.
 *
 * The constructor takes a key FUNCTION, which a form cannot express. The adapter therefore
 * restricts live payloads to numbers and uses the identity extractor; alternate extractors are
 * available on deserialize() and are documented in `caveats`.
 */
import { BucketQueue } from "@ds/heaps/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import { labelOf, renderGrid, renderSequence, renderText, cellsFromValues } from "../../viz/index.ts";
import type { GridValue } from "../../viz/index.ts";
import {
  numberParam,
  peekField,
  readInternal,
  renderSections,
  valueParam,
} from "./common.ts";

const MAX_KEY = 15;

/** Bucket seed: keys 0…14 with deliberate duplicates, all inside [0, maxKey]. */
const SEED_KEYS: readonly number[] = [7, 3, 11, 9, 3, 1, 5, 14, 0, 3];

/** The fixed extractor set the demo can build — a real function, chosen by name. */
const KEY_EXTRACTORS = {
  identity: { label: "identity (key = value)", fn: (value: unknown) => Number(value), note: "the live instance uses this" },
  mod10: { label: "value % 10 (keys 0…9)", fn: (value: unknown) => ((Number(value) % 10) + 10) % 10, note: "many values share a bucket" },
  halved: { label: "value >> 1 (coarser buckets)", fn: (value: unknown) => Math.floor(Number(value) / 2), note: "two keys collapse per bucket" },
} as const;

const keyParam: ParamDescriptor = {
  name: "key",
  type: "(value: T) => number",
  required: false,
  kind: "enum",
  default: "identity",
  choices: (Object.keys(KEY_EXTRACTORS) as Array<keyof typeof KEY_EXTRACTORS>).map((name) => ({
    label: KEY_EXTRACTORS[name].label,
    value: name,
  })),
  description:
    "Key extractor used when rebuilding from a payload. A function cannot be passed through a form, so the demo offers a fixed set and builds the closure itself.",
};

interface EntryLike {
  value: unknown;
  key: number;
  cancelled: boolean;
}

function bucketsOf(queue: BucketQueue<unknown>): EntryLike[][] | null {
  const buckets = readInternal<EntryLike[][]>(queue, "_buckets");
  return Array.isArray(buckets) ? buckets : null;
}

function extractorName(queue: BucketQueue<unknown>): string {
  if (queue.key === KEY_EXTRACTORS.identity.fn) return "identity (key = value)";
  if (queue.key === KEY_EXTRACTORS.mod10.fn) return "value % 10";
  if (queue.key === KEY_EXTRACTORS.halved.fn) return "value >> 1";
  return "custom function";
}

export const bucketQueue = defineStructure<BucketQueue<unknown>>({
  meta: {
    id: "bucket-queue",
    name: "BucketQueue",
    module: "heaps",
    phase: 3,
    family: "Monotone bucket queue (Dial)",
    summary:
      "Dial's bucket queue: one bucket per integer key in [0, maxKey] plus a forward-only cursor, giving O(1) push, pop, peek and decreaseKey while the popped keys never decrease.",
    useCases:
      "Use a bucket queue when your keys are small non-negative integers and the pops are monotone — the exact situation Dijkstra creates on a graph with integer weights. Instead of comparing keys, the structure keeps one bucket per possible key and a cursor that sweeps forward once, so each push, pop and decreaseKey is O(1) and the whole sweep is O(maxKey + n). That beats a binary heap's O(log n) per operation when maxKey is comparable to the number of nodes, and it beats a radix heap on simplicity when the key range is genuinely small. The trade is space and rigidity: maxKey + 1 buckets are allocated up front, and pushing a key below the last popped key throws RangeError, so the queue is only correct for non-decreasing key sequences. For large key ranges use RadixHeap, which buckets by bit length instead of by exact key; for arbitrary keys use a comparison heap. This is also the structure to reach for when a problem's weights are bounded (0/1 BFS, small-integer shortest paths).",
    complexity: [
      { operation: "push", bound: "O(1)", note: "append to bucket key(value); RangeError below the last popped key" },
      { operation: "pop", bound: "O(1) amortized", note: "O(maxKey) worst case to scan a long empty span" },
      { operation: "peek", bound: "O(1) amortized", note: "value at the cursor bucket" },
      { operation: "decreaseKey(value, key)", bound: "O(1)", note: "cancel the old entry, insert the replacement" },
      { operation: "merge", bound: "not supported", note: "the class has no merge; the bucket range is per instance" },
      { operation: "build(values)", bound: "O(n)", note: "one push per value, subject to the monotone rule" },
      { operation: "toArray / iterate", bound: "O(n + maxKey)", note: "ascending bucket order" },
    ],
    caveats: [
      "The constructor takes a key FUNCTION — impossible to type into a form. The live demo queue uses identity (the value is its own integer key) and only accepts numeric payloads; the other extractors are exposed on deserialize().",
      "Keys must be integers in [0, maxKey]; anything else throws RangeError, so non-numeric values become NaN and throw.",
      "Pushing a key below the last popped key throws RangeError. That monotone rule is the invariant Dijkstra relies on, not a bug.",
      "pop() advances a cursor that never moves backwards — the queue cannot be reused for a second decreasing pass; clear() or a new instance is needed.",
      "Duplicate values are allowed, but decreaseKey targets the most recently pushed entry holding that value.",
      "There is no merge on this class.",
    ],
    tags: ["heap", "priority queue", "bucket", "monotone", "dijkstra", "integer keys"],
  },

  factory: {
    create: () => {
      const queue = new BucketQueue<unknown>(KEY_EXTRACTORS.identity.fn, MAX_KEY);
      for (const key of SEED_KEYS) queue.push(key);
      return queue;
    },
    initialState: `Ten integers pushed into ${MAX_KEY + 1} buckets with maxKey ${MAX_KEY} (7, 3, 11, 9, 3, 1, 5, 14, 0, 3). Note the duplicates and the empty buckets the cursor will skip.`,
  },

  methods: [
    {
      name: "push",
      signature: "push(value: T): void",
      doc: "Append a value to the bucket for key(value), throwing RangeError below the last popped key.",
      params: [valueParam],
      invoke: (queue, args) => queue.push(arg(args, 0, "value")),
      resultKind: "void",
      mutates: true,
      note: "With the identity extractor the value must be an integer in [0, maxKey].",
    },
    {
      name: "pop",
      signature: "pop(): T | undefined",
      doc: "Advance the cursor to the next non-empty bucket and remove its top value.",
      invoke: (queue) => queue.pop(),
      mutates: true,
      note: "Afterwards, pushing a smaller key throws RangeError — watch the invariant card.",
    },
    {
      name: "peek",
      signature: "peek(): T | undefined",
      doc: "Read the value at the cursor bucket without removing it.",
      invoke: (queue) => queue.peek(),
    },
    {
      name: "decreaseKey",
      signature: "decreaseKey(value: T, newKey: number): boolean",
      doc: "Cancel a value's current entry and re-insert it at a smaller key in O(1).",
      params: [
        valueParam,
        numberParam("newKey", "Smaller integer key in [0, maxKey], and not below the last popped key."),
      ],
      invoke: (queue, args) => queue.decreaseKey(arg(args, 0, "value"), arg<number>(args, 1, "newKey")),
      resultKind: "boolean",
      mutates: true,
      note: "false when the value is absent or the key would increase; the cancelled entry lingers as a tombstone in its bucket.",
    },
    {
      name: "build",
      signature: "build(values: Iterable<T>): void",
      doc: "Replace the contents by pushing every value (each value's key comes from key(value)).",
      params: [
        {
          name: "values",
          type: "T[]",
          required: true,
          kind: "json",
          placeholder: "[0, 3, 7]",
          description: "JSON array of integer values inside [0, maxKey].",
        },
      ],
      invoke: (queue, args) => queue.build(arg<unknown[]>(args, 0, "values")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "maxKey",
      signature: "get maxKey(): number",
      doc: "Return the largest key the queue can hold (fixed at construction).",
      invoke: (queue) => queue.maxKey,
      resultKind: "number",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Empty the used buckets, reset the cursor, and allow smaller keys again.",
      invoke: (queue) => queue.clear(),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "Return true when no values are pending.",
      invoke: (queue) => queue.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Return the live values in ascending bucket order.",
      invoke: (queue) => queue.toArray(),
      resultKind: "list",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Return [key, value] pairs plus maxKey and lastPopped as a versioned JSON record.",
      invoke: (queue) => queue.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check bucket placement, counts, the cursor, and the monotone bounds.",
      invoke: (queue) => queue.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Return a snapshot iterator in bucket order.",
      invoke: (queue) => queue[Symbol.iterator](),
      resultKind: "iterator",
      note: "Snapshot iterator: mutating the queue mid-iteration throws ConcurrentModificationError.",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json, key: (v: T) => number): BucketQueue<T>",
      doc: "Rebuild a queue from a serialize() record, supplying the key extractor (a function cannot be serialized).",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"BucketQueue","version":1,"entries":[[3,3]],"maxKey":15,"lastPopped":-1}',
          description: "Serialized BucketQueue record (string or already-parsed object).",
        },
        keyParam,
      ],
      invoke: (args) => {
        const name = (args[1] as keyof typeof KEY_EXTRACTORS | undefined) ?? "identity";
        const extractor = KEY_EXTRACTORS[name] ?? KEY_EXTRACTORS.identity;
        return BucketQueue.deserialize(arg(args, 0, "json"), extractor.fn);
      },
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Bucket array + monotone cursor",
    note: "The bucket contents are read from the queue's internal bucket array through a guarded read-only cast (tombstoned entries included), so the picture is the real storage; if unavailable the page falls back to grouping toArray() by key.",
    render(host, queue) {
      const buckets = bucketsOf(queue);
      const cursor = readInternal<number>(queue, "_cursor");
      const lastPopped = readInternal<number>(queue, "_lastPopped");
      const maxKey = queue.maxKey;
      const values = queue.toArray();

      renderSections(host, [
        {
          title: `Buckets 0…${maxKey}`,
          hint: cursor === null || cursor > maxKey ? "cursor exhausted" : `cursor sits on bucket ${cursor}`,
          draw: (into) => {
            if (!buckets) {
              renderSequence(into, cellsFromValues(values), {
                maxCells: 48,
                emptyLabel: "bucket internals unavailable and no pending values",
              });
              return;
            }
            const rows: GridValue[][] = [];
            for (let key = 0; key <= maxKey; key += 1) {
              const entries = buckets[key] ?? [];
              const live = entries.filter((entry) => !entry.cancelled);
              const cancelled = entries.length - live.length;
              const text =
                live.length === 0 && cancelled === 0
                  ? "—"
                  : `${live.map((entry) => labelOf(entry.value)).join(", ")}${
                      cancelled > 0 ? ` (+${cancelled} cancelled)` : ""
                    }`;
              rows.push([
                key,
                text,
                entries.length,
                cursor === key ? "◀ cursor" : key === lastPopped ? "last popped" : "",
              ]);
            }
            renderGrid(into, rows, {
              headers: ["bucket", "values", "entries", "state"],
              maxRows: 64,
              highlightRows: cursor !== null && cursor <= maxKey ? [cursor] : [],
            });
          },
        },
        {
          title: "Monotone invariant",
          hint: "the forward-only cursor is what makes push/pop O(1)",
          draw: (into) => {
            renderText(
              into,
              [
                `maxKey        ${maxKey}`,
                `buckets       ${maxKey + 1}`,
                `cursor        ${cursor === null ? "unknown" : cursor > maxKey ? "exhausted" : String(cursor)}`,
                `lastPopped    ${lastPopped === null ? "unknown" : lastPopped < 0 ? "— (nothing popped)" : String(lastPopped)}`,
                `extractor     ${extractorName(queue)}`,
                "",
                `push(x) with key(x) < lastPopped throws RangeError.`,
                `pop() only moves the cursor forward, so the queue is a single monotone sweep.`,
                "",
                `pending (bucket order): ${values.length === 0 ? "—" : values.map((value) => labelOf(value)).join(", ")}`,
              ].join("\n"),
              { caption: "Dial's bucket queue state" },
            );
          },
        },
        {
          title: "Pending values (ascending bucket order)",
          draw: (into) => {
            renderSequence(into, cellsFromValues(values), {
              maxCells: 48,
              emptyLabel: "no pending values",
            });
          },
        },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (queue) => {
    const cursor = readInternal<number>(queue, "_cursor");
    const lastPopped = readInternal<number>(queue, "_lastPopped");
    return [
      { label: "maxKey", value: String(queue.maxKey), hint: "allocated up front: maxKey + 1 buckets" },
      { label: "buckets", value: String(queue.maxKey + 1) },
      { label: "cursor", value: cursor === null ? "unknown" : cursor > queue.maxKey ? "exhausted" : String(cursor) },
      { label: "lastPopped", value: lastPopped === null ? "unknown" : lastPopped < 0 ? "—" : String(lastPopped) },
      { label: "key extractor", value: extractorName(queue) },
      peekField("peek()", queue.peek()),
    ];
  },
});
