/**
 * SinglyLinkedList — one forward link per node, head + tail pointers.
 */
import { SinglyLinkedList } from "@ds/lists/index.ts";
import { defineStructure } from "../../registry/types.ts";
import { labelOf, renderLinked } from "../../viz/index.ts";
import { containerMethods, deserializeStatic, listLikeMethods } from "./shared.ts";

const show = (value: unknown): string => (value === undefined ? "—" : labelOf(value));

export const singlyLinkedList = defineStructure<SinglyLinkedList<unknown>>({
  meta: {
    id: "singly-linked-list",
    name: "SinglyLinkedList",
    module: "lists",
    phase: 1,
    family: "Singly linked list",
    summary:
      "Linked list with one forward pointer per node and head/tail references: O(1) push, unshift and shift, but O(n) pop and forward-only index walks.",
    useCases:
      "SinglyLinkedList is the cheapest linked list to store: one value and one pointer per node, with no sentinel and no back link. Reach for it when the access pattern is forward-only and front-heavy — streaming through a chain you build once, pushing at the tail, consuming from the head, or splitting at an index (which relinks instead of copying). It is the right list when memory per element matters and you never need to walk backwards. The sharp edge versus DoublyLinkedList is pop(): without a prev pointer it must walk from the head to find the new tail, so removing at the back is O(n) while the doubly linked version is O(1). By-index get/set/insert/remove also always walk from the head, so the back of the list is the worst case rather than the best, and there is no reverse traversal at all. Against ArrayList, the win is O(1) relinking at the front instead of shifting every element; the loss is cache locality and O(index) indexing.",
    complexity: [
      { operation: "push", bound: "O(1)", note: "via the tail pointer" },
      { operation: "pop", bound: "O(n)", note: "no prev pointer: walks to the new tail" },
      { operation: "unshift / shift", bound: "O(1)" },
      { operation: "get / set", bound: "O(index)", note: "forward walk from the head only" },
      { operation: "insert", bound: "O(1) at an end, else O(index)" },
      { operation: "remove", bound: "O(1) at the head, else O(index) — O(n) at the tail" },
      { operation: "first / last", bound: "O(1)" },
      { operation: "indexOf", bound: "O(n)", note: "no allocation" },
      { operation: "lastIndexOf / slice", bound: "O(n)", note: "copies to an array first" },
      { operation: "splice", bound: "O(n)", note: "rebuilds every node" },
      { operation: "reverse", bound: "O(n)", note: "flips links in place, no allocation" },
      { operation: "sort", bound: "O(n log n)", note: "flat copy, then rebuilds every node" },
      { operation: "merge", bound: "O(m)", note: "m = incoming values" },
      { operation: "split", bound: "O(index)", note: "relinks; the right half reuses nodes" },
      { operation: "toArray / iteration", bound: "O(n)" },
    ],
    caveats: [
      "pop() is O(n): with no prev pointer it walks from the head to find the new tail — use DoublyLinkedList if the back is hot.",
      "There is no backward traversal; last() is O(1) only because a tail pointer is kept.",
      "splice() and sort() flatten to an array and rebuild every node, so they invalidate node identity.",
      "undefined is rejected as an element value — the library reserves it as the \"absent\" sentinel.",
      "The head/tail node objects are private; the drawing is reconstructed from toArray().",
      "Iteration snapshots; mutating mid-loop throws ConcurrentModificationError.",
    ],
    tags: ["linked list", "singly linked", "pointer", "list", "sequence"],
  },

  factory: {
    create: () => {
      const list = new SinglyLinkedList<unknown>();
      for (const value of [3, 1, 4, 1, 5, 9]) list.push(value);
      return list;
    },
    initialState:
      "Six nodes pushed in order 3, 1, 4, 1, 5, 9 — the duplicate 1 makes indexOf and lastIndexOf differ.",
  },

  methods: [
    ...(listLikeMethods<SinglyLinkedList<unknown>>("SinglyLinkedList") as ReturnType<
      typeof listLikeMethods<SinglyLinkedList<unknown>>
    >),
    ...containerMethods<SinglyLinkedList<unknown>>(),
  ],

  statics: [deserializeStatic("SinglyLinkedList", (json) => SinglyLinkedList.deserialize(json))],

  visualizer: {
    view: "Node chain (forward links)",
    note:
      "Reconstructed from toArray(): the nodes are private, so this shows the forward value chain with logical indices, not the live node objects.",
    render(host, list) {
      const values = list.toArray();
      renderLinked(
        host,
        values.map((value, index) => ({ label: labelOf(value), sub: `[${index}]` })),
        {
          head: "head",
          tail: "tail",
          maxNodes: 24,
          caption: `forward chain · ${values.length} node(s) · every walk starts at the head`,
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
    { label: "links per node", value: "1 (next)", hint: "DoublyLinkedList keeps 2" },
    { label: "pop cost", value: "O(n)", hint: "no prev pointer to find the new tail" },
    { label: "version", value: String(list.version) },
  ],
});
