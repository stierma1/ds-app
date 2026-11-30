/**
 * CircularList — DoublyLinkedList plus rotate(); the wraparound link back to the
 * head is the point of the drawing.
 */
import { CircularList } from "@ds/lists/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { MethodDescriptor } from "../../registry/types.ts";
import { labelOf, renderLinked } from "../../viz/index.ts";
import {
  containerMethods,
  deserializeStatic,
  indexParam,
  listLikeMethods,
} from "./shared.ts";

const show = (value: unknown): string => (value === undefined ? "—" : labelOf(value));

const rotateMethod: MethodDescriptor<CircularList<unknown>> = {
  name: "rotate",
  signature: "rotate(steps: number): this",
  doc: "Rotate right by steps positions — the last steps elements move to the front — then return this.",
  params: [
    indexParam(
      "How many positions to rotate: positive moves the tail toward the front, negative moves the head toward the back; only steps mod size matters.",
      "steps",
    ),
  ],
  invoke: (list, args) => list.rotate(arg<number>(args, 0, "steps")),
  resultKind: "this",
  mutates: true,
  note: "O(n - (steps mod n)): the list relinks four pointers but must walk to the split node first.",
};

export const circularList = defineStructure<CircularList<unknown>>({
  meta: {
    id: "circular-list",
    name: "CircularList",
    module: "lists",
    phase: 1,
    family: "Rotatable doubly linked list",
    summary:
      "DoublyLinkedList whose head can be rotated in place: rotate(steps) moves the last steps elements to the front by relinking four pointers around the sentinel.",
    useCases:
      "CircularList is for sequences with a distinguished front that keeps moving — round-robin schedulers, carousels and ring buffers implemented as lists, turn order in games, and any loop where the same elements are revisited starting at a different element each pass. Instead of dequeuing and re-enqueuing k elements (2k operations, each with its own bookkeeping), rotate(k) moves the last k elements to the front by walking to the new seam and relinking the sentinel in one pass, leaving node identity, values and iteration order intact. Everything else is inherited from DoublyLinkedList: O(1) at both ends, O(min(index, n - index)) by-index access, a sentinel-based circular layout that already wraps. The trade-off is that split() is overridden to flatten and rebuild both halves in O(n) — the parent relinks in place — so if you split often and rotate rarely, plain DoublyLinkedList is the better pick. Rotation is also O(n - (steps mod n)): it is a relink, not an O(1) offset like ArrayDeque's head pointer, so prefer ArrayDeque when the moving front is the only requirement.",
    complexity: [
      { operation: "rotate", bound: "O(n - (steps mod n))", note: "right rotation: walk to the seam, then 4 relinks" },
      { operation: "push / pop / unshift / shift", bound: "O(1)" },
      { operation: "get / set", bound: "O(min(index, n - index))", note: "walk from the nearer end" },
      { operation: "insert / remove", bound: "O(1) at an end, else O(min(index, n - index))" },
      { operation: "first / last", bound: "O(1)" },
      { operation: "indexOf / lastIndexOf / slice", bound: "O(n)", note: "flattens to an array first" },
      { operation: "splice / reverse", bound: "O(n)" },
      { operation: "sort", bound: "O(n log n)" },
      { operation: "merge", bound: "O(m)" },
      { operation: "split", bound: "O(n)", note: "both halves rebuilt (parent relinks)" },
      { operation: "toArray / iteration", bound: "O(n)" },
    ],
    caveats: [
      "rotate(k) moves the last k elements to the front (a right rotation) and costs O(n - (k mod n)): a walk plus a relink, not an O(1) head-offset change — ArrayDeque is the O(1) choice for a moving front.",
      "split() is overridden here and rebuilds both halves in O(n); DoublyLinkedList.split relinks in O(min(index, n - index)).",
      "Rotating by a multiple of the size is a no-op and returns early without touching the list.",
      "All by-index operations still walk from the nearer end; there is no random access.",
      "The nodes are private; the drawing is reconstructed from toArray(), and the dashed cycle arrow marks the wraparound link.",
    ],
    tags: ["linked list", "circular", "rotate", "round robin", "doubly linked"],
  },

  factory: {
    create: () => {
      const list = new CircularList<unknown>();
      for (const value of [3, 1, 4, 1, 5]) list.push(value);
      return list;
    },
    initialState:
      "Five values pushed as 3, 1, 4, 1, 5; the list is a closed ring around a sentinel, so the dashed arrow from the last node back to the first is a real link.",
  },

  methods: [
    ...(listLikeMethods<CircularList<unknown>>("CircularList") as ReturnType<
      typeof listLikeMethods<CircularList<unknown>>
    >),
    rotateMethod,
    ...containerMethods<CircularList<unknown>>(),
  ],

  statics: [deserializeStatic("CircularList", (json) => CircularList.deserialize(json))],

  visualizer: {
    view: "Circular chain (wraparound link)",
    note:
      "Reconstructed from toArray(): the nodes are private, so the chain is drawn in logical order and the dashed cycle arrow stands for the last node's real next link back to the head.",
    render(host, list) {
      const values = list.toArray();
      renderLinked(
        host,
        values.map((value, index) => ({ label: labelOf(value), sub: `[${index}]` })),
        {
          head: "head",
          tail: "tail",
          prev: true,
          cycle: true,
          maxNodes: 24,
          caption: `ring of ${values.length} node(s) · rotate(k) moves the last k nodes to the front without copying`,
          emptyLabel: "empty list",
        },
      );
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (list) => [
    { label: "head", value: show(list.first()) },
    { label: "tail", value: show(list.last()) },
    { label: "closed ring", value: "yes", hint: "the sentinel's prev also points at the tail" },
    { label: "rotate cost", value: "O(n - steps mod n)", hint: "a relink after a walk, not an O(1) offset" },
    { label: "version", value: String(list.version) },
  ],
});
