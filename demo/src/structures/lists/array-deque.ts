/**
 * ArrayDeque — ring-buffer deque exposing both the Deque surface and the full
 * ListLike surface (it is the library's dual-interface container).
 *
 * The drawing is the physical ring, not a logical strip: `_values` plus `_head`
 * is where the wrap-around actually happens, and it is the only structure in this
 * module whose slot layout is worth seeing. The fields are private, so they are
 * read reflectively and the view falls back to a logical strip (documented in the
 * `note`) if they ever move.
 */
import { ArrayDeque } from "@ds/lists/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { MethodDescriptor } from "../../registry/types.ts";
import { cellsFromValues, labelOf, renderSequence } from "../../viz/index.ts";
import {
  containerMethods,
  deserializeStatic,
  listLikeMethods,
  readPrivate,
  readPrivateArray,
  valueParam,
} from "./shared.ts";
import type { SequenceCellInput, SequencePointer } from "../../viz/index.ts";

const show = (value: unknown): string => (value === undefined ? "—" : labelOf(value));

export const arrayDeque = defineStructure<ArrayDeque<unknown>>({
  meta: {
    id: "array-deque",
    name: "ArrayDeque",
    module: "lists",
    phase: 1,
    family: "Ring-buffer deque",
    summary:
      "Double-ended queue over a power-of-two ring buffer: O(1) amortized push/pop at both ends, plus O(1) random access by logical index.",
    useCases:
      "Choose ArrayDeque when a workload needs O(1) insertion and removal at both ends — sliding windows, work queues, undo/redo stacks, breadth-first frontiers. Unlike ArrayList, unshift/shift do not move every element: the head is an offset into the ring, so both ends are cheap and get(index) stays O(1) through the (head + index) & mask trick. Unlike a linked list it keeps everything in one contiguous block, so iteration and toArray walk memory in order with no pointer chasing or per-element allocation, and it is usually the fastest FIFO/LIFO choice in this library. The price is that middle mutations (insert/remove/splice/reverse/sort) flatten the ring into a plain array and rebuild it, so they cost O(n) even when the affected index is near an end; DoublyLinkedList relinks those in O(1) once the node is found. In exchange for the contiguous layout you also accept occasional O(n) resize spikes when the ring doubles or halves, which LinkedQueue avoids at the cost of one node allocation per element.",
    complexity: [
      { operation: "pushFront / pushBack", bound: "O(1) amortized", note: "O(n) when the ring doubles" },
      { operation: "popFront / popBack", bound: "O(1) amortized", note: "may halve the ring (O(n))" },
      { operation: "front / back / first / last", bound: "O(1)" },
      { operation: "get / set", bound: "O(1)", note: "(head + index) & mask" },
      { operation: "insert / remove", bound: "O(n)", note: "flattens and rebuilds the ring" },
      { operation: "unshift / shift", bound: "O(1) amortized", note: "aliases of pushFront/popFront" },
      { operation: "indexOf / lastIndexOf", bound: "O(n)", note: "allocates a flat copy first" },
      { operation: "slice", bound: "O(n)", note: "flattens the whole ring, not O(k)" },
      { operation: "splice", bound: "O(n)" },
      { operation: "reverse / sort", bound: "O(n) / O(n log n)", note: "flat copy + ring rebuild" },
      { operation: "merge", bound: "O(m)", note: "m = incoming values, one pushBack each" },
      { operation: "split", bound: "O(n)", note: "both halves are rebuilt" },
      { operation: "toArray / iteration", bound: "O(n)" },
      { operation: "clear", bound: "O(1)", note: "resets to a fresh 8-slot ring" },
    ],
    caveats: [
      "push/pop are amortized O(1), not worst-case: a full ring doubles (O(n) copy) and a ring below 1/4 occupancy halves.",
      "insert/remove/splice/reverse/sort flatten the ring and rebuild it, so they cost O(n) even at an end.",
      "undefined is rejected as an element value — the library reserves undefined as its \"absent\" sentinel.",
      "The ring capacity is not public API; the visualizer reads the private slot array to draw it and labels the view accordingly.",
      "Iteration snapshots the ring; mutating during a for-of loop throws ConcurrentModificationError.",
    ],
    tags: ["deque", "queue", "stack", "ring buffer", "array", "double-ended"],
  },

  factory: {
    create: () => {
      const deque = new ArrayDeque<unknown>();
      deque.pushBack(2);
      deque.pushBack(6);
      deque.pushBack(7);
      deque.pushFront(4);
      deque.pushFront(1);
      deque.pushFront(9);
      return deque;
    },
    initialState:
      "Six values in an 8-slot ring: 2, 6, 7 pushed at the back and 9, 1, 4 pushed at the front, so logical order is 9, 1, 4, 2, 6, 7 and the head sits at slot 5.",
  },

  methods: [
    {
      name: "pushFront",
      signature: "pushFront(value: T): void",
      doc: "Insert a value at the front in O(1) amortized by moving the head offset back one slot.",
      params: [valueParam],
      invoke: (deque, args) => deque.pushFront(arg(args, 0, "value")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "pushBack",
      signature: "pushBack(value: T): void",
      doc: "Append a value at the back in O(1) amortized.",
      params: [valueParam],
      invoke: (deque, args) => deque.pushBack(arg(args, 0, "value")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "popFront",
      signature: "popFront(): T | undefined",
      doc: "Remove and return the front element, or undefined when empty.",
      invoke: (deque) => deque.popFront(),
      mutates: true,
    },
    {
      name: "popBack",
      signature: "popBack(): T | undefined",
      doc: "Remove and return the back element, or undefined when empty.",
      invoke: (deque) => deque.popBack(),
      mutates: true,
    },
    {
      name: "front",
      signature: "front(): T | undefined",
      doc: "Return the front element without removing it.",
      invoke: (deque) => deque.front(),
    },
    {
      name: "back",
      signature: "back(): T | undefined",
      doc: "Return the back element without removing it.",
      invoke: (deque) => deque.back(),
    },
    ...(listLikeMethods<ArrayDeque<unknown>>("ArrayDeque") as MethodDescriptor<ArrayDeque<unknown>>[]),
    ...(containerMethods<ArrayDeque<unknown>>() as MethodDescriptor<ArrayDeque<unknown>>[]),
  ],

  statics: [deserializeStatic("ArrayDeque", (json) => ArrayDeque.deserialize(json))],

  visualizer: {
    view: "Ring-buffer slots",
    note:
      "Slots are drawn in physical order. The head offset and slot array are private fields, so the ring is read reflectively; if they are unavailable the strip falls back to logical toArray() order.",
    render(host, deque) {
      const slots = readPrivateArray<unknown>(deque, "_values");
      const head = readPrivate<number>(deque, "_head");
      const logical = deque.toArray();

      if (!slots || typeof head !== "number") {
        renderSequence(host, cellsFromValues(logical), {
          maxCells: 40,
          caption: `logical order (front → back), ${logical.length} element(s)`,
          pointers:
            logical.length === 0
              ? []
              : [
                  { index: 0, label: "front", tone: "accent" },
                  ...(logical.length > 1
                    ? [{ index: logical.length - 1, label: "back", tone: "good" as const }]
                    : []),
                ],
          emptyLabel: "empty deque",
        });
        return;
      }

      const capacity = slots.length;
      const cells: SequenceCellInput[] = Array.from({ length: capacity }, (_unused, slot) => {
        const value = slots[slot];
        return value === undefined
          ? { label: "·", tone: "dim" as const, title: `slot ${slot}: empty` }
          : { label: labelOf(value), title: `slot ${slot}: ${labelOf(value)}` };
      });
      const pointers: SequencePointer[] = [];
      if (deque.size > 0) {
        pointers.push({ index: head, label: "head", tone: "accent" });
        const tail = (head + deque.size - 1) % capacity;
        if (tail !== head) pointers.push({ index: tail, label: "tail", tone: "good" });
      }
      renderSequence(host, cells, {
        maxCells: 64,
        indices: true,
        pointers,
        caption: `logical order (front → back): ${
          logical.length === 0 ? "(empty)" : logical.map(labelOf).join(" → ")
        } · capacity ${capacity} · head offset ${head}`,
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (deque) => {
    const capacity = readPrivateArray<unknown>(deque, "_values")?.length;
    const head = readPrivate<number>(deque, "_head");
    return [
      {
        label: "capacity",
        value: capacity === undefined ? "not exposed" : `${capacity} slots`,
        hint: "power of two; doubles when full, halves below 1/4 occupancy (min 8)",
      },
      {
        label: "head offset",
        value: head === undefined ? "not exposed" : String(head),
        hint: "physical slot holding logical index 0",
      },
      { label: "front", value: show(deque.front()) },
      { label: "back", value: show(deque.back()) },
      { label: "version", value: String(deque.version), hint: "mutation counter used by snapshot iterators" },
    ];
  },
});
