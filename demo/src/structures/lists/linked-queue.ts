/**
 * LinkedQueue — FIFO queue over the library's private singly linked chain.
 *
 * The chain nodes are not reachable from outside the class, so the drawing is
 * reconstructed from toArray() and says so.
 */
import { LinkedQueue } from "@ds/lists/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { labelOf, renderLinked } from "../../viz/index.ts";
import { containerMethods, deserializeStatic, valueParam } from "./shared.ts";

const show = (value: unknown): string => (value === undefined ? "—" : labelOf(value));

export const linkedQueue = defineStructure<LinkedQueue<unknown>>({
  meta: {
    id: "linked-queue",
    name: "LinkedQueue",
    module: "lists",
    phase: 1,
    family: "Linked FIFO queue",
    summary:
      "First-in, first-out queue over a singly linked chain with head and tail pointers: enqueue and dequeue are O(1) worst case, never amortized.",
    useCases:
      "LinkedQueue is the choice when queue latency must be flat: enqueue links a new node at the tail and dequeue unlinks the head, so no operation ever copies an array or pauses for a resize. That makes it a better fit than ArrayQueue in real-time-ish pipelines, event loops with hard latency budgets, or queues whose size swings widely between a tiny working set and a large high-water mark (the chain shrinks immediately instead of retaining a big ring). The cost is one node allocation per element, plus pointer chasing and worse cache locality during iteration, which usually makes ArrayQueue faster in raw throughput. Like ArrayQueue it exposes no random access: peek only shows the front value. Pick it when worst-case per-operation cost matters more than constant factors and memory fragmentation.",
    complexity: [
      { operation: "enqueue", bound: "O(1) worst case", note: "tail pointer; one node allocation" },
      { operation: "dequeue", bound: "O(1) worst case" },
      { operation: "peek", bound: "O(1)" },
      { operation: "isEmpty / size", bound: "O(1)" },
      { operation: "toArray / iteration", bound: "O(n)", note: "walks the chain into a snapshot" },
      { operation: "clear", bound: "O(1)", note: "drops the chain" },
      { operation: "serialize / validate", bound: "O(n)" },
    ],
    caveats: [
      "Every enqueue allocates a node object; a long-lived queue produces allocation pressure that an array-backed queue does not.",
      "No random access and no O(1) size-ordered traversal: toArray() is the only way to read the whole queue.",
      "dequeue() and peek() return undefined on an empty queue.",
      "Iteration copies the chain into an array first, so it is O(n) up front and ignores later mutations by throwing ConcurrentModificationError.",
      "The head/tail node objects are private; the drawing is reconstructed from toArray().",
    ],
    tags: ["queue", "fifo", "linked list", "pointer", "worst case"],
  },

  factory: {
    create: () => {
      const queue = new LinkedQueue<unknown>();
      for (const value of [7, 14, 21, 28]) queue.enqueue(value);
      return queue;
    },
    initialState:
      "Four values enqueued as 7, 14, 21, 28 — a four-node chain whose head is 7 and whose tail is 28.",
  },

  methods: [
    {
      name: "enqueue",
      signature: "enqueue(value: T): void",
      doc: "Link a new node at the tail in O(1) worst case.",
      params: [valueParam],
      invoke: (queue, args) => queue.enqueue(arg(args, 0, "value")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "dequeue",
      signature: "dequeue(): T | undefined",
      doc: "Unlink and return the head value, or undefined when the queue is empty.",
      invoke: (queue) => queue.dequeue(),
      mutates: true,
    },
    {
      name: "peek",
      signature: "peek(): T | undefined",
      doc: "Return the head value without unlinking it, or undefined when empty.",
      invoke: (queue) => queue.peek(),
    },
    ...containerMethods<LinkedQueue<unknown>>(),
  ],

  statics: [deserializeStatic("LinkedQueue", (json) => LinkedQueue.deserialize(json))],

  visualizer: {
    view: "Node chain (front → back)",
    note:
      "Reconstructed from toArray(): LinkedQueue keeps its head/tail node objects private, so this is the FIFO value chain in order, not the live node graph.",
    render(host, queue) {
      const values = queue.toArray();
      renderLinked(
        host,
        values.map((value, index) => ({ label: labelOf(value), sub: `[${index}]` })),
        {
          head: "head",
          tail: "tail",
          maxNodes: 24,
          caption: `front → back · ${values.length} node(s) · dequeue unlinks the head`,
          emptyLabel: "empty queue",
        },
      );
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (queue) => {
    const values = queue.toArray();
    return [
      { label: "front", value: show(queue.peek()), hint: "next value dequeued" },
      { label: "back", value: show(values[values.length - 1]), hint: "tail node value" },
      { label: "nodes", value: String(queue.size), hint: "one allocation per enqueue" },
      { label: "resizes", value: "none", hint: "the chain never copies on growth" },
    ];
  },
});
