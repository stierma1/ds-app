/**
 * SortedLinkedList — sorted set over a singly linked chain; every lookup is a
 * linear scan, but insertion never shifts elements.
 */
import { SortedLinkedList } from "@ds/lists/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import type { StaticMethodDescriptor } from "../../registry/types.ts";
import { labelOf, renderLinked } from "../../viz/index.ts";
import type { ComparatorFn } from "./shared.ts";
import {
  compareParam,
  containerMethods,
  valueParam,
  valuesParam,
} from "./shared.ts";

const show = (value: unknown): string => (value === undefined ? "—" : labelOf(value));

const deserializeStatic: StaticMethodDescriptor = {
  name: "deserialize",
  signature:
    "static deserialize<T>(json: unknown, compare?: (a, b) => number): SortedLinkedList<T>",
  doc: "Rebuild a SortedLinkedList from a serialize() record, adding each value through the comparator.",
  params: [
    {
      name: "json",
      type: "string | object",
      required: true,
      kind: "json",
      placeholder: '{"type":"SortedLinkedList","version":1,"values":[1,2,3]}',
      description: "Serialized SortedLinkedList record (string or already-parsed object).",
    },
    compareParam,
  ],
  invoke: (args) =>
    SortedLinkedList.deserialize(arg(args, 0, "json"), optArg<ComparatorFn>(args, 1)),
  returnsInstance: true,
};

export const sortedLinkedList = defineStructure<SortedLinkedList<unknown>>({
  meta: {
    id: "sorted-linked-list",
    name: "SortedLinkedList",
    module: "lists",
    phase: 1,
    family: "Sorted linked set",
    summary:
      "Sorted set over a singly linked chain with a tail pointer: insertion splices a node instead of shifting elements, but every lookup is a linear scan.",
    useCases:
      "SortedLinkedList trades SortedList's O(n) element shift for an O(p) pointer walk, where p is the rank of the value being touched. That can pay off in two narrow cases: lists small enough that the walk is trivial, and insert patterns clustered near the front (repeatedly adding new minima), where the walk is short and the array version would move everything. It also keeps node identity stable across inserts, unlike the array-backed list, which is useful when a caller holds an iterator-like reference while the set grows. Everywhere else SortedList wins: find/indexOf are binary searches there and linear scans here, appending a new maximum still walks all n nodes despite the tail pointer (the pointer only serves max()), and merge rebuilds every node. There is no at(): the chain cannot answer rank queries faster than a walk, so the API deliberately omits the operation. Choose this when you must avoid bulk memory moves and your inserts are front-heavy; choose SortedList for essentially every other sorted-set workload.",
    complexity: [
      { operation: "add", bound: "O(p)", note: "p = rank of the value; O(n) worst case, including a new maximum" },
      { operation: "remove", bound: "O(p)" },
      { operation: "find / indexOf", bound: "O(p)", note: "linear scan; SortedList is O(log n)" },
      { operation: "min", bound: "O(1)", note: "head" },
      { operation: "max", bound: "O(1)", note: "tail pointer" },
      { operation: "merge", bound: "O(m log m + n + m)", note: "sorts the batch, then rebuilds every node" },
      { operation: "toArray / iteration / validate", bound: "O(n)" },
      { operation: "clear", bound: "O(1)", note: "drops the chain" },
      { operation: "serialize", bound: "O(n)" },
    ],
    caveats: [
      "Every lookup is a linear scan from the head, so the tail of the list is the worst case — SortedList's binary search is missing here.",
      "Appending a new maximum still walks all n nodes; the tail pointer only makes max() O(1).",
      "add() splices a node (no element shift) but returns false when a comparator-equal value is already present.",
      "There is no at(): rank access would be a walk, so the API omits it.",
      "merge() flattens the chain and rebuilds every node, invalidating node identity.",
      "The nodes are private; the drawing is reconstructed from toArray().",
    ],
    tags: ["sorted list", "ordered set", "linked list", "no shift", "linear scan"],
  },

  factory: {
    create: () => {
      const list = new SortedLinkedList<unknown>();
      for (const value of [42, 7, 19, 3, 88, 19]) list.add(value);
      return list;
    },
    initialState:
      "Seeded by adding 42, 7, 19, 3, 88, 19 — the duplicate 19 is rejected, leaving the chain 3 → 7 → 19 → 42 → 88.",
  },

  methods: [
    {
      name: "add",
      signature: "add(value: T): boolean",
      doc: "Walk to the sorted position, splice a node, and return false when an equal value already exists.",
      params: [valueParam],
      invoke: (list, args) => list.add(arg(args, 0, "value")),
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "remove",
      signature: "remove(value: T): boolean",
      doc: "Scan to a matching node, unlink it, and return whether one was found.",
      params: [valueParam],
      invoke: (list, args) => list.remove(arg(args, 0, "value")),
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "find",
      signature: "find(value: T): T | undefined",
      doc: "Scan for a value and return the stored element, or undefined.",
      params: [valueParam],
      invoke: (list, args) => list.find(arg(args, 0, "value")),
    },
    {
      name: "min",
      signature: "min(): T | undefined",
      doc: "Return the smallest element (the head), or undefined when empty.",
      invoke: (list) => list.min(),
    },
    {
      name: "max",
      signature: "max(): T | undefined",
      doc: "Return the largest element via the tail pointer, or undefined when empty.",
      invoke: (list) => list.max(),
    },
    {
      name: "indexOf",
      signature: "indexOf(value: T): number",
      doc: "Scan from the head and return the rank of a value, or -1 when absent.",
      params: [valueParam],
      invoke: (list, args) => list.indexOf(arg(args, 0, "value")),
    },
    {
      name: "merge",
      signature: "merge(other: Iterable<T>): this",
      doc: "Merge a batch in one pass (batch sorted first, existing element wins on ties) and return this.",
      params: [valuesParam("other", "[10, 19, 50]", "JSON array of values to merge; ties keep the stored element.")],
      invoke: (list, args) => list.merge(arg<unknown[]>(args, 0, "other")),
      resultKind: "this",
      mutates: true,
    },
    ...containerMethods<SortedLinkedList<unknown>>(),
  ],

  statics: [deserializeStatic],

  visualizer: {
    view: "Sorted node chain",
    note:
      "Reconstructed from toArray(): the chain nodes are private, so values are drawn in ascending comparator order from min (head) to max (tail).",
    render(host, list) {
      const values = list.toArray();
      renderLinked(
        host,
        values.map((value) => ({ label: labelOf(value), sub: "→" })),
        {
          head: "min",
          tail: "max",
          maxNodes: 24,
          caption: `ascending · ${values.length} distinct node(s) · every lookup scans from the head`,
          emptyLabel: "empty sorted list",
        },
      );
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (list) => [
    { label: "min", value: show(list.min()), hint: "head node" },
    { label: "max", value: show(list.max()), hint: "tail node" },
    { label: "comparator", value: "library default", hint: "numbers numerically, strings lexicographically" },
    { label: "at(i)", value: "not provided", hint: "rank access would be a walk; use SortedList" },
    { label: "version", value: String(list.version) },
  ],
});
