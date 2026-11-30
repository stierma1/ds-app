/**
 * ArrayQueue — FIFO adapter over the library's ring-buffer-backed queue.
 */
import { ArrayQueue } from "@ds/lists/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { cellsFromValues, labelOf, renderSequence } from "../../viz/index.ts";
import { containerMethods, deserializeStatic, valueParam } from "./shared.ts";

const show = (value: unknown): string => (value === undefined ? "—" : labelOf(value));

export const arrayQueue = defineStructure<ArrayQueue<unknown>>({
  meta: {
    id: "array-queue",
    name: "ArrayQueue",
    module: "lists",
    phase: 1,
    family: "FIFO queue",
    summary:
      "First-in, first-out queue over a ring buffer: O(1) amortized enqueue at the back and dequeue at the front, plus peek at the oldest element.",
    useCases:
      "ArrayQueue is the default FIFO: task schedulers, breadth-first search frontiers, producer/consumer buffers and rate-limited pipelines where elements leave in arrival order. It keeps everything in one contiguous ring, so enqueue and dequeue only move an offset instead of shifting the array — the O(n) cost that makes ArrayList.shift unusable for queues. Compared with LinkedQueue, the trade is resize spikes against allocation: an ArrayQueue occasionally copies O(n) slots when the ring grows or shrinks, while a LinkedQueue pays one object allocation per enqueue but never copies. Prefer ArrayQueue for throughput and predictable memory; switch to LinkedQueue when a latency-sensitive path cannot tolerate an O(n) pause, or when the queue grows and shrinks around a large high-water mark and you do not want a big ring retained. Neither supports random access: peek only exposes the head.",
    complexity: [
      { operation: "enqueue", bound: "O(1) amortized", note: "O(n) when the ring doubles" },
      { operation: "dequeue", bound: "O(1) amortized", note: "may halve the ring (O(n))" },
      { operation: "peek", bound: "O(1)" },
      { operation: "isEmpty / size", bound: "O(1)" },
      { operation: "toArray / iteration", bound: "O(n)", note: "front → back" },
      { operation: "clear", bound: "O(1)" },
      { operation: "serialize / validate", bound: "O(n)" },
    ],
    caveats: [
      "enqueue and dequeue are amortized O(1): a ring resize copies every live slot in one call.",
      "dequeue() and peek() return undefined on an empty queue; undefined is also a rejected element value, so an empty result is unambiguous.",
      "No random access — only the front element can be read without draining the queue.",
      "A queue that once held many elements keeps its ring until occupancy drops below 1/4, so peak memory can linger.",
      "Iteration snapshots; mutating mid-loop throws ConcurrentModificationError.",
    ],
    tags: ["queue", "fifo", "array", "ring buffer", "buffer"],
  },

  factory: {
    create: () => {
      const queue = new ArrayQueue<unknown>();
      for (const value of [2, 4, 6, 8, 10]) queue.enqueue(value);
      return queue;
    },
    initialState:
      "Five values enqueued in order 2, 4, 6, 8, 10, so the front is 2 and the next dequeue returns it.",
  },

  methods: [
    {
      name: "enqueue",
      signature: "enqueue(value: T): void",
      doc: "Add a value at the back of the queue in O(1) amortized.",
      params: [valueParam],
      invoke: (queue, args) => queue.enqueue(arg(args, 0, "value")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "dequeue",
      signature: "dequeue(): T | undefined",
      doc: "Remove and return the front value, or undefined when the queue is empty.",
      invoke: (queue) => queue.dequeue(),
      mutates: true,
    },
    {
      name: "peek",
      signature: "peek(): T | undefined",
      doc: "Return the front value without removing it, or undefined when empty.",
      invoke: (queue) => queue.peek(),
    },
    ...containerMethods<ArrayQueue<unknown>>(),
  ],

  statics: [deserializeStatic("ArrayQueue", (json) => ArrayQueue.deserialize(json))],

  visualizer: {
    view: "Queue strip (front → back)",
    render(host, queue) {
      const values = queue.toArray();
      renderSequence(host, cellsFromValues(values), {
        maxCells: 40,
        caption:
          values.length === 0
            ? "empty queue"
            : `front → back · ${values.length} element(s) · dequeue takes the leftmost cell`,
        pointers:
          values.length === 0
            ? []
            : [
                { index: 0, label: "front", tone: "accent" },
                ...(values.length > 1
                  ? [{ index: values.length - 1, label: "back", tone: "good" as const }]
                  : []),
              ],
        emptyLabel: "empty queue",
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (queue) => [
    { label: "front", value: show(queue.peek()), hint: "next value dequeued" },
    { label: "back", value: show(queue.toArray()[queue.size - 1]) },
    { label: "depth", value: String(queue.size) },
    {
      label: "storage",
      value: "ring buffer (wrapped ArrayDeque)",
      hint: "capacity is not exposed; resizes are amortized",
    },
  ],
});
