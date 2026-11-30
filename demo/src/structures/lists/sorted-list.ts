/**
 * SortedList — sorted set over a plain array, with binary-search lookups.
 */
import { SortedList } from "@ds/lists/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import type { StaticMethodDescriptor } from "../../registry/types.ts";
import { cellsFromValues, labelOf, renderSequence } from "../../viz/index.ts";
import type { ComparatorFn } from "./shared.ts";
import {
  compareParam,
  containerMethods,
  indexParam,
  valueParam,
  valuesParam,
} from "./shared.ts";

const show = (value: unknown): string => (value === undefined ? "—" : labelOf(value));

const deserializeStatic: StaticMethodDescriptor = {
  name: "deserialize",
  signature: "static deserialize<T>(json: unknown, compare?: (a, b) => number): SortedList<T>",
  doc: "Rebuild a SortedList from a serialize() record, adding each value through the comparator.",
  params: [
    {
      name: "json",
      type: "string | object",
      required: true,
      kind: "json",
      placeholder: '{"type":"SortedList","version":1,"values":[1,2,3]}',
      description: "Serialized SortedList record (string or already-parsed object).",
    },
    compareParam,
  ],
  invoke: (args) =>
    SortedList.deserialize(arg(args, 0, "json"), optArg<ComparatorFn>(args, 1)),
  returnsInstance: true,
};

export const sortedList = defineStructure<SortedList<unknown>>({
  meta: {
    id: "sorted-list",
    name: "SortedList",
    module: "lists",
    phase: 1,
    family: "Sorted array set",
    summary:
      "Sorted set over a plain array kept in comparator order: O(log n) binary-search lookup by value, O(1) min/max/at, and O(n) insertion because of the element shift.",
    useCases:
      "SortedList is the right default when you need an ordered set that supports rank access as well as value lookup: leaderboards, time-ordered event buffers, deduplicated ordered output, and interval endpoints. It keeps one sorted array, so find/indexOf are binary searches (O(log n) comparisons), min/max/at are O(1) array reads, and iteration is a linear scan in order — all with no per-element overhead. The trade-off is insertion and removal: add() finds the position in O(log n) but then splices, moving O(n) elements, so a workload of many interleaved inserts is O(n²) overall. SortedLinkedList avoids the element shift but pays O(rank) comparisons on every lookup, so it only wins for small lists or inserts clustered near the front; a balanced tree or skip list is the real answer when inserts dominate and you also need O(log n) order statistics. Duplicates are rejected by comparator equality, which makes add() a sorted-set insert rather than a sorted multiset append.",
    complexity: [
      { operation: "add", bound: "O(log n) search + O(n) shift", note: "false on a comparator-equal duplicate" },
      { operation: "remove", bound: "O(log n) search + O(n) shift" },
      { operation: "find / indexOf", bound: "O(log n)", note: "binary search on the backing array" },
      { operation: "min / max / at", bound: "O(1)", note: "at is by rank, not by value" },
      { operation: "merge", bound: "O(m log m + n + m)", note: "sorts the batch, then one linear merge" },
      { operation: "toArray / iteration / validate", bound: "O(n)" },
      { operation: "clear", bound: "O(1)" },
      { operation: "serialize", bound: "O(n)" },
    ],
    caveats: [
      "add() and remove() splice the backing array, so each is O(n) in the worst case — many interleaved inserts are O(n²) overall.",
      "add() returns false and changes nothing when the value compares equal to an existing element (sorted set, not multiset).",
      "The default comparator handles number, bigint, string, Date and valueOf primitives and throws TypeError for null, undefined, plain objects or mixed types — supply a comparator for anything else.",
      "at(index) is positional rank, not a value lookup; it is not available on SortedLinkedList.",
      "undefined is rejected as an element value.",
    ],
    tags: ["sorted list", "ordered set", "binary search", "array", "rank"],
  },

  factory: {
    create: () => {
      const list = new SortedList<unknown>();
      for (const value of [42, 7, 19, 3, 88, 19]) list.add(value);
      return list;
    },
    initialState:
      "Seeded by adding 42, 7, 19, 3, 88, 19 — the second 19 is rejected, so five ascending values remain: 3, 7, 19, 42, 88.",
  },

  methods: [
    {
      name: "add",
      signature: "add(value: T): boolean",
      doc: "Insert a value in sorted position; returns false when a comparator-equal value is already present.",
      params: [valueParam],
      invoke: (list, args) => list.add(arg(args, 0, "value")),
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "remove",
      signature: "remove(value: T): boolean",
      doc: "Remove the element equal to a value and return whether one was found.",
      params: [valueParam],
      invoke: (list, args) => list.remove(arg(args, 0, "value")),
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "find",
      signature: "find(value: T): T | undefined",
      doc: "Binary-search for a value and return the stored element (not the probe), or undefined.",
      params: [valueParam],
      invoke: (list, args) => list.find(arg(args, 0, "value")),
    },
    {
      name: "min",
      signature: "min(): T | undefined",
      doc: "Return the smallest element, or undefined when empty.",
      invoke: (list) => list.min(),
    },
    {
      name: "max",
      signature: "max(): T | undefined",
      doc: "Return the largest element, or undefined when empty.",
      invoke: (list) => list.max(),
    },
    {
      name: "indexOf",
      signature: "indexOf(value: T): number",
      doc: "Return the rank of a value via binary search, or -1 when absent.",
      params: [valueParam],
      invoke: (list, args) => list.indexOf(arg(args, 0, "value")),
    },
    {
      name: "at",
      signature: "at(index: number): T | undefined",
      doc: "Return the element at a rank (0-based), or undefined when out of range.",
      params: [indexParam("Rank to read; SortedLinkedList has no equivalent.")],
      invoke: (list, args) => list.at(arg<number>(args, 0, "index")),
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
    ...containerMethods<SortedList<unknown>>(),
  ],

  statics: [deserializeStatic],

  visualizer: {
    view: "Sorted array strip",
    note:
      "Drawn from toArray(), which is already in comparator order — the backing array is not exposed, but the order is guaranteed by validate().",
    render(host, list) {
      const values = list.toArray();
      renderSequence(host, cellsFromValues(values), {
        maxCells: 48,
        caption:
          values.length === 0
            ? "empty sorted list"
            : `ascending rank · ${values.length} distinct value(s) · at(i) reads by rank`,
        pointers:
          values.length === 0
            ? []
            : [
                { index: 0, label: "min", tone: "accent" },
                ...(values.length > 1
                  ? [{ index: values.length - 1, label: "max", tone: "good" as const }]
                  : []),
              ],
        emptyLabel: "empty sorted list",
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (list) => [
    { label: "min", value: show(list.min()) },
    { label: "max", value: show(list.max()) },
    { label: "comparator", value: "library default", hint: "numbers numerically, strings lexicographically" },
    { label: "backing store", value: "one sorted array", hint: "insert/remove shift elements" },
    { label: "version", value: String(list.version) },
  ],
});
