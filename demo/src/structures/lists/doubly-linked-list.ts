/**
 * DoublyLinkedList — doubly linked ring around a sentinel, drawn with prev and
 * next arrows.
 */
import { DoublyLinkedList } from "@ds/lists/index.ts";
import { defineStructure } from "../../registry/types.ts";
import { labelOf, renderLinked } from "../../viz/index.ts";
import { containerMethods, deserializeStatic, listLikeMethods } from "./shared.ts";

const show = (value: unknown): string => (value === undefined ? "—" : labelOf(value));

export const doublyLinkedList = defineStructure<DoublyLinkedList<unknown>>({
  meta: {
    id: "doubly-linked-list",
    name: "DoublyLinkedList",
    module: "lists",
    phase: 1,
    family: "Doubly linked list",
    summary:
      "Circular doubly linked list around a sentinel node: O(1) insertion and removal at both ends, O(min(index, n - index)) by-index access, and in-place relinking for split and reverse.",
    useCases:
      "DoublyLinkedList is the general-purpose linked list: when you need O(1) push/pop/unshift/shift at both ends and you also mutate the middle by index, it is the implementation to pick. Because nodeAt() starts from the nearer end, get/set/insert/remove cost O(min(index, n - index)) rather than the O(index) of a singly linked list, and pop() is O(1) instead of O(n) thanks to the sentinel's prev link. split() relinks the two halves in place (O(min(index, n - index))) and reverse() swaps pointers without allocating, which makes it a good deque for LRU-style caches and for algorithms that repeatedly split and concatenate sequences. The cost is one extra pointer per node over SinglyLinkedList, plus poorer cache locality than any array-backed list: iteration chases two links per node, and indexOf/lastIndexOf/slice/splice/sort flatten the list to an array first. If you need O(1) random access rather than O(1) ends, use ArrayDeque; if you need compact storage with the same linked-list asymptotics, CursorList stores the links in parallel arrays.",
    complexity: [
      { operation: "push / pop / unshift / shift", bound: "O(1)", note: "sentinel relink" },
      { operation: "get / set", bound: "O(min(index, n - index))", note: "walks from the nearer end" },
      { operation: "insert", bound: "O(1) at an end, else O(min(index, n - index))", note: "then an O(1) relink" },
      { operation: "remove", bound: "O(1) at an end, else O(min(index, n - index))" },
      { operation: "first / last", bound: "O(1)" },
      { operation: "indexOf / lastIndexOf", bound: "O(n)", note: "copies to an array before scanning" },
      { operation: "slice", bound: "O(n)", note: "copies the whole list" },
      { operation: "splice", bound: "O(n)", note: "flattens and rebuilds every node" },
      { operation: "reverse", bound: "O(n)", note: "swaps prev/next in place, no allocation" },
      { operation: "sort", bound: "O(n log n)", note: "flat copy, then rebuilds every node" },
      { operation: "merge", bound: "O(m)", note: "m = incoming values" },
      { operation: "split", bound: "O(min(index, n - index))", note: "relinks both sentinels, no copy" },
      { operation: "toArray / iteration / validate", bound: "O(n)" },
      { operation: "clear", bound: "O(1)", note: "resets the sentinel" },
    ],
    caveats: [
      "Every by-index operation is a walk from the nearer end — there is no O(1) random access.",
      "indexOf, lastIndexOf, slice, splice and sort flatten the list to an array first, so they are O(n) and allocate.",
      "splice() and sort() rebuild every node, invalidating node identity; split() and reverse() relink in place.",
      "One extra prev pointer per node versus SinglyLinkedList.",
      "The head/sentinel node objects are private; the drawing is reconstructed from toArray().",
      "Iteration snapshots; mutating mid-loop throws ConcurrentModificationError.",
    ],
    tags: ["linked list", "doubly linked", "sentinel", "list", "deque", "sequence"],
  },

  factory: {
    create: () => {
      const list = new DoublyLinkedList<unknown>();
      for (const value of [3, 1, 4, 1, 5, 9]) list.push(value);
      return list;
    },
    initialState:
      "Six nodes pushed in order 3, 1, 4, 1, 5, 9; the dashed arrows under the chain are the prev links back to the sentinel.",
  },

  methods: [
    ...(listLikeMethods<DoublyLinkedList<unknown>>("DoublyLinkedList") as ReturnType<
      typeof listLikeMethods<DoublyLinkedList<unknown>>
    >),
    ...containerMethods<DoublyLinkedList<unknown>>(),
  ],

  statics: [deserializeStatic("DoublyLinkedList", (json) => DoublyLinkedList.deserialize(json))],

  visualizer: {
    view: "Doubly linked chain (next + prev)",
    note:
      "Reconstructed from toArray(): the nodes are private, so the solid arrows follow the logical next chain and the dashed arrows show the corresponding prev links.",
    render(host, list) {
      const values = list.toArray();
      renderLinked(
        host,
        values.map((value, index) => ({ label: labelOf(value), sub: `[${index}]` })),
        {
          head: "head",
          tail: "tail",
          prev: true,
          maxNodes: 24,
          caption: `doubly linked ring · ${values.length} node(s) · solid = next, dashed = prev`,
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
    { label: "links per node", value: "2 (next + prev)" },
    { label: "pop cost", value: "O(1)", hint: "sentinel.prev is the tail" },
    { label: "version", value: String(list.version) },
  ],
});
