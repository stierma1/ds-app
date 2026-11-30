/**
 * IndexedBinaryHeap — a binary min-heap keyed by K with a satellite V and a Map from key
 * identity to array slot. The page shows the heap array, the implied tree, and the index map
 * side by side, because the map is what turns get/has into O(1) and delete/decreaseKey into a
 * single O(log n) sift.
 */
import { IndexedBinaryHeap } from "@ds/heaps/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import { labelOf, renderGrid, renderTree, treeFromHeapArray } from "../../viz/index.ts";
import type { GridValue } from "../../viz/index.ts";
import {
  compareParam,
  numberParam,
  readInternal,
  renderSections,
} from "./common.ts";

/** Priorities and their satellite task names; 3 ("deploy") is the minimum. */
const SEED_ENTRIES: ReadonlyArray<readonly [number, string]> = [
  [55, "build"],
  [11, "lint"],
  [42, "test"],
  [3, "deploy"],
  [29, "docs"],
  [63, "bench"],
  [8, "fmt"],
  [17, "vet"],
  [71, "fuzz"],
  [24, "e2e"],
];

const keyParam = (name: string, description: string) => numberParam(name, description, { placeholder: "42" });

const entryKind = (value: unknown): string => {
  const entry = value as [unknown, unknown] | undefined;
  return entry ? `${labelOf(entry[0])} => ${labelOf(entry[1])}` : "undefined (empty queue)";
};

export const indexedBinaryHeap = defineStructure<IndexedBinaryHeap<unknown, unknown>>({
  meta: {
    id: "indexed-binary-heap",
    name: "IndexedBinaryHeap",
    module: "heaps",
    phase: 3,
    family: "Indexed priority queue",
    summary:
      "Binary min-heap keyed by K with a satellite value V plus a key→slot index: O(1) get/has and O(log n) delete, update-key, decreaseKey and increaseKey.",
    useCases:
      "Use an indexed priority queue whenever an algorithm needs to find, update, or remove an element that is already in the heap — Dijkstra and A* relaxation, Prim's algorithm, event simulation with rescheduling, and any 'best candidate so far' table keyed by node. The key→slot map is the whole trick: without it, lowering a key means scanning the heap or pushing a duplicate and discarding stale entries later. The classic alternative is exactly that lazy-deletion scheme on a plain binary heap, which avoids the map but grows the heap with dead entries and needs a settled-node check on every pop; the indexed heap keeps one live entry per key and pops exactly what is there. Compared with Fibonacci and pairing heaps, this structure is simpler and has much better constants, but it cannot meld — merging two indexes would have to rebuild one of them, so the library refuses. Keys must be number, bigint, string, Date, or have a primitive valueOf unless you pass keyOf. Choose this for dense-graph shortest paths and for any bounded-size priority table; choose a meldable heap when the queue itself is merged, not the elements updated.",
    complexity: [
      { operation: "insert(key, value)", bound: "O(log n)", note: "sift up; rejects a duplicate key identity" },
      { operation: "get / has", bound: "O(1)", note: "one Map lookup, then the array slot" },
      { operation: "peek / peekKey", bound: "O(1)", note: "slot 0" },
      { operation: "pop", bound: "O(log n)" },
      { operation: "delete(key)", bound: "O(log n)", note: "O(1) lookup + one sift" },
      { operation: "update(key, value)", bound: "O(1)", note: "satellite value only; the key does not move" },
      { operation: "decreaseKey / increaseKey", bound: "O(log n)", note: "relabel slot, then sift up or down" },
      { operation: "build(entries)", bound: "O(n)", note: "one heapify; duplicate keys are rejected" },
      { operation: "merge", bound: "unsupported", note: "throws UnsupportedError" },
    ],
    caveats: [
      "There is no merge: melding two indexed heaps would have to rebuild one index, so merge() throws UnsupportedError.",
      "insert() returns false when a comparator-equal key is already present; decreaseKey/increaseKey return false when the direction is wrong or the new key collides with another entry, and never modify the queue in that case.",
      "update(key, value) only replaces the satellite value — it cannot change the priority; use decreaseKey/increaseKey for that.",
      "Keys must be number, bigint, string, Date, or valueOf primitives unless the heap was built with keyOf; otherwise the constructor throws TypeError.",
      "Iteration and toArray() follow heap order as [key, value] pairs, not sorted order.",
      "build(entries) rejects duplicate keys with TypeError instead of silently overwriting.",
    ],
    tags: ["heap", "priority queue", "indexed", "decrease-key", "dijkstra"],
  },

  factory: {
    create: () => {
      const heap = new IndexedBinaryHeap<unknown, unknown>();
      for (const [key, value] of SEED_ENTRIES) heap.insert(key, value);
      return heap;
    },
    initialState:
      "Ten (priority, task) entries inserted in the order 55/build, 11/lint, 42/test, 3/deploy, 29/docs, 63/bench, 8/fmt, 17/vet, 71/fuzz, 24/e2e. Slot 0 holds priority 3, and the index map below has one entry per live key.",
  },

  methods: [
    {
      name: "insert",
      signature: "insert(key: K, value: V): boolean",
      doc: "Add a key with its satellite value and sift it up; false when the key is already present.",
      params: [
        keyParam("key", "Priority key to insert; must be unique in the queue."),
        {
          name: "value",
          type: "V",
          required: true,
          kind: "value",
          placeholder: '"task"',
          description: "Satellite value stored with the key.",
        },
      ],
      invoke: (heap, args) => heap.insert(arg(args, 0, "key"), arg(args, 1, "value")),
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "get",
      signature: "get(key: K): V | undefined",
      doc: "Return the satellite value for a key in O(1), or undefined when absent.",
      params: [keyParam("key", "Key to look up.")],
      invoke: (heap, args) => heap.get(arg(args, 0, "key")),
    },
    {
      name: "has",
      signature: "has(key: K): boolean",
      doc: "Return true when the key is in the queue (one Map lookup).",
      params: [keyParam("key", "Key to test.")],
      invoke: (heap, args) => heap.has(arg(args, 0, "key")),
      resultKind: "boolean",
    },
    {
      name: "delete",
      signature: "delete(key: K): boolean",
      doc: "Remove a key and its value in O(log n); false when absent.",
      params: [keyParam("key", "Key to remove.")],
      invoke: (heap, args) => heap.delete(arg(args, 0, "key")),
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "update",
      signature: "update(key: K, value: V): boolean",
      doc: "Overwrite the satellite value of an existing key without moving it; false when absent.",
      params: [
        keyParam("key", "Key whose satellite value to replace."),
        {
          name: "value",
          type: "V",
          required: true,
          kind: "value",
          placeholder: '"new task"',
          description: "New satellite value.",
        },
      ],
      invoke: (heap, args) => heap.update(arg(args, 0, "key"), arg(args, 1, "value")),
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "decreaseKey",
      signature: "decreaseKey(key: K, newKey: K): boolean",
      doc: "Lower a key's priority and sift up; false when absent, raised, or already taken.",
      params: [
        keyParam("key", "Existing key to relabel."),
        keyParam("newKey", "New key; must compare smaller than the old one."),
      ],
      invoke: (heap, args) => heap.decreaseKey(arg(args, 0, "key"), arg(args, 1, "newKey")),
      resultKind: "boolean",
      mutates: true,
      note: "This is the Dijkstra relaxation step: O(log n) after an O(1) index lookup.",
    },
    {
      name: "increaseKey",
      signature: "increaseKey(key: K, newKey: K): boolean",
      doc: "Raise a key's priority and sift down; false when absent, lowered, or already taken.",
      params: [
        keyParam("key", "Existing key to relabel."),
        keyParam("newKey", "New key; must compare larger than the old one."),
      ],
      invoke: (heap, args) => heap.increaseKey(arg(args, 0, "key"), arg(args, 1, "newKey")),
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "peek",
      signature: "peek(): [K, V] | undefined",
      doc: "Return the minimum [key, value] entry without removing it.",
      invoke: (heap) => heap.peek(),
      resultKind: "entries",
      formatResult: (value) => entryKind(value),
    },
    {
      name: "peekKey",
      signature: "peekKey(): K | undefined",
      doc: "Return the minimum key (slot 0) without removing it.",
      invoke: (heap) => heap.peekKey(),
    },
    {
      name: "pop",
      signature: "pop(): [K, V] | undefined",
      doc: "Remove and return the minimum [key, value] entry.",
      invoke: (heap) => heap.pop(),
      resultKind: "entries",
      mutates: true,
      formatResult: (value) => entryKind(value),
    },
    {
      name: "build",
      signature: "build(entries: Iterable<[K, V]>): void",
      doc: "Replace the queue with unique [key, value] pairs and heapify in O(n).",
      params: [
        {
          name: "entries",
          type: "[K, V][]",
          required: true,
          kind: "json",
          placeholder: '[[1, "a"], [2, "b"]]',
          description: "JSON array of [key, value] pairs; duplicate keys throw TypeError.",
        },
      ],
      invoke: (heap, args) => heap.build(arg<Array<[unknown, unknown]>>(args, 0, "entries")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "merge",
      signature: "merge(): never",
      doc: "Not supported: melding two indexed heaps would have to rebuild one key index, so the library throws UnsupportedError.",
      invoke: () => {
        throw new Error("IndexedBinaryHeap does not support merge; rebuild it with build() instead");
      },
      runnable: false,
      note: "There is no cross-heap meld. Rebuild through build(entries) if you must combine two queues.",
    },
    {
      name: "height",
      signature: "get height(): number",
      doc: "Return the height in edges of the implicit complete binary tree.",
      invoke: (heap) => heap.height,
      resultKind: "number",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every entry and the index map.",
      invoke: (heap) => heap.clear(),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "Return true when the queue holds no entries.",
      invoke: (heap) => heap.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "toArray",
      signature: "toArray(): [K, V][]",
      doc: "Return a fresh array of [key, value] pairs in heap order.",
      invoke: (heap) => heap.toArray(),
      resultKind: "entries",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Return the versioned JSON record of [key, value] pairs.",
      invoke: (heap) => heap.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check heap order, array/index consistency, and size.",
      invoke: (heap) => heap.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<[K, V]>",
      doc: "Return a snapshot iterator over [key, value] pairs in heap order.",
      invoke: (heap) => heap[Symbol.iterator](),
      resultKind: "iterator",
      note: "Snapshot iterator: mutating the queue mid-iteration throws ConcurrentModificationError.",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<K, V>(json, compare?, options?): IndexedBinaryHeap<K, V>",
      doc: "Rebuild an indexed heap from a serialize() record; pass the same keyOf if keys need one.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"IndexedBinaryHeap","version":1,"entries":[[1,"a"]]}',
          description: "Serialized IndexedBinaryHeap record (string or already-parsed object).",
        },
        compareParam,
      ],
      invoke: (args) => {
        const compare = optArg<(a: unknown, b: unknown) => number>(args, 1);
        return IndexedBinaryHeap.deserialize(arg(args, 0, "json"), compare);
      },
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Heap array + index map",
    note: "The tree and the heap array are public data: toArray() is level order, and a key's slot in that array is its index position. The index map is read from the heap's own Map when available and otherwise reconstructed from the array (identical for primitive keys), so the map shown is never guessed.",
    render(host, heap) {
      const entries = heap.toArray();
      const keys = entries.map((entry) => entry[0]);
      const keyLabels = entries.map((entry) => labelOf(entry[0]));
      const positions = readInternal<Map<unknown, number>>(heap, "_positions");
      renderSections(host, [
        {
          title: "Implied tree (by key)",
          hint: "exact: the array is level order",
          draw: (into) => {
            const tree = treeFromHeapArray(keys, { badge: (_value, path) => `#${path.slice(1)}` });
            renderTree(into, tree.spec, { maxNodes: 160 });
          },
        },
        {
          title: "Heap array (level order)",
          hint: "slot 0 = smallest key; slot i → children 2i+1, 2i+2",
          draw: (into) => {
            const rows: GridValue[][] = entries.map((entry, slot) => [
              slot,
              labelOf(entry[0]),
              labelOf(entry[1]),
              slot === 0 ? "—" : Math.floor((slot - 1) / 2),
            ]);
            renderGrid(into, rows, { headers: ["slot", "key", "value", "parent"], maxRows: 64, highlightRows: [0] });
          },
        },
        {
          title: "Index map (key → slot)",
          hint: positions ? "read from the live Map: this is what makes get/has O(1)" : "reconstructed from the array (key identity → its slot)",
          draw: (into) => {
            const rows: GridValue[][] = positions
              ? [...positions.entries()].map(([key, slot]) => [labelOf(key), slot, labelOf(entries[slot]?.[1])])
              : entries.map((entry, slot) => [labelOf(entry[0]), slot, labelOf(entry[1])]);
            renderGrid(into, rows, { headers: ["key identity", "slot", "value"], maxRows: 64 });
          },
        },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (heap) => [
    { label: "height", value: `${heap.height} edges` },
    { label: "size", value: String(heap.size), hint: "also the index-map size (one live entry per key)" },
    { label: "peekKey()", value: heap.peekKey() === undefined ? "— (empty)" : labelOf(heap.peekKey()) },
    { label: "peek()", value: entryKind(heap.peek()) },
    { label: "merge", value: "unsupported", hint: "the index would have to be rebuilt" },
    { label: "key identity", value: heap.keyOf.name === "defaultKeyIdentity" ? "default (primitive key)" : "custom keyOf", hint: "Map key used by get/has/delete" },
  ],
});
