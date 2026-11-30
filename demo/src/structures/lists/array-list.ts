/**
 * REFERENCE ADAPTER — copy this file's shape for every new structure.
 *
 * It shows the whole contract in one place:
 *  - metadata with a real use-case paragraph, complexity table and caveats
 *  - a deterministic factory with a documented initial state
 *  - every public instance method wired to the UI (params -> invoke -> result hint)
 *  - static/factory entry points
 *  - an honest visualization plus derived state
 */
import { ArrayList } from "@ds/lists/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import { cellsFromValues, renderSequence } from "../../viz/index.ts";

const SEED_VALUES: readonly number[] = [3, 1, 4, 1, 5, 9, 2, 6];

const indexParam = (description: string, name = "index"): ParamDescriptor => ({
  name,
  type: "number",
  required: true,
  kind: "integer",
  placeholder: "0",
  description,
});

const valueParam: ParamDescriptor = {
  name: "value",
  type: "T",
  required: true,
  kind: "value",
  placeholder: "42, \"text\", true, {…}",
  description:
    "Element to insert. JSON is parsed (numbers, booleans, null, arrays, objects); plain text stays a string.",
};

const optionalIndexParam = (name: string, description: string): ParamDescriptor => ({
  name,
  type: "number",
  required: false,
  kind: "integer",
  default: "undefined",
  placeholder: "(optional)",
  description,
});

const compareParam: ParamDescriptor = {
  name: "compare",
  type: "(a, b) => number",
  required: false,
  kind: "enum",
  default: "default",
  choices: [
    { label: "default (JS string order)", value: "default" },
    { label: "numeric ascending", value: "asc" },
    { label: "numeric descending", value: "desc" },
    { label: "string length", value: "length" },
  ],
  description: "Comparator used for the in-place stable sort.",
  parse: (raw) => {
    switch (raw) {
      case "asc":
        return (a: unknown, b: unknown) => Number(a) - Number(b);
      case "desc":
        return (a: unknown, b: unknown) => Number(b) - Number(a);
      case "length":
        return (a: unknown, b: unknown) => String(a).length - String(b).length;
      default:
        return undefined;
    }
  },
};

const streamNote =
  "Returns a fresh snapshot iterator. Mutating the list before consuming it throws ConcurrentModificationError.";

export const arrayList = defineStructure<ArrayList<unknown>>({
  meta: {
    id: "array-list",
    name: "ArrayList",
    module: "lists",
    phase: 1,
    family: "Array-backed list",
    summary:
      "Growable list backed by a plain JavaScript array, with O(1) indexed get/set and amortized O(1) push/pop at the back.",
    useCases:
      "Reach for ArrayList when the access pattern is index-heavy: random reads and writes, in-place scans, and append/pop at the end. Because the elements live in one contiguous backing array, iteration and slice() walk memory in order and are typically the fastest option in this library for bulk scans, and it is the natural backing store for a stack or an array-backed heap. Prefer ArrayDeque when both ends must be O(1) — unshift/shift here move every element — and prefer a linked list when you need stable node identity or O(1) splicing at a known node. Insertion in the middle is O(n), so a workload dominated by middle inserts is better served by a balanced tree or a skip list. In application code this is the default sequence: choose it first, and move to a specialised structure only when a measured hot path demands it.",
    complexity: [
      { operation: "get / set", bound: "O(1)", note: "direct array index" },
      { operation: "push / pop", bound: "O(1) amortized", note: "engine-managed array growth" },
      { operation: "insert / remove", bound: "O(n - index)", note: "splice shifts every later element" },
      { operation: "unshift / shift", bound: "O(n)", note: "every element moves one slot" },
      { operation: "first / last", bound: "O(1)" },
      { operation: "indexOf / lastIndexOf", bound: "O(n)", note: "linear scan, no copy" },
      { operation: "slice", bound: "O(k)", note: "k = returned elements" },
      { operation: "splice", bound: "O(n)" },
      { operation: "sort", bound: "O(n log n)", note: "in-place, stable engine sort" },
      { operation: "split", bound: "O(n - index)", note: "tail is spliced off, left half not copied" },
      { operation: "merge", bound: "O(m)", note: "m = incoming values" },
      { operation: "toArray / serialize", bound: "O(n)" },
      { operation: "clear", bound: "O(1)", note: "drops the backing array" },
      { operation: "iteration", bound: "O(n)", note: "snapshot copy up front" },
    ],
    caveats: [
      "insert/remove/unshift/shift are O(n): they splice the backing array instead of relinking nodes.",
      "undefined is rejected as an element value — the library reserves undefined as its \"absent\" sentinel.",
      "Iteration snapshots the list; mutating during a for-of loop throws ConcurrentModificationError.",
      "merge(other) does NOT consume other (unlike heap merge): the values are copied in.",
    ],
    tags: ["array", "list", "sequence", "random access", "stack"],
  },

  factory: {
    create: () => {
      const list = new ArrayList<unknown>();
      for (const value of SEED_VALUES) list.push(value);
      return list;
    },
    initialState:
      "Seeded with 3, 1, 4, 1, 5, 9, 2, 6 — duplicates are deliberate, so indexOf and lastIndexOf differ.",
  },

  methods: [
    {
      name: "get",
      signature: "get(index: number): T | undefined",
      doc: "Return the element at a 0-based index, or undefined when out of range.",
      params: [indexParam("Position to read; out-of-range returns undefined.")],
      invoke: (list, args) => list.get(arg<number>(args, 0, "index")),
    },
    {
      name: "set",
      signature: "set(index: number, value: T): T",
      doc: "Overwrite the element at an index and return the previous value.",
      params: [indexParam("Position to overwrite; must be in range or RangeError is thrown."), valueParam],
      invoke: (list, args) => list.set(arg(args, 0, "index"), arg(args, 1, "value")),
      mutates: true,
    },
    {
      name: "insert",
      signature: "insert(index: number, value: T): void",
      doc: "Insert a value before an index, shifting every later element up one slot.",
      params: [
        indexParam("Insertion point; index === size appends."),
        valueParam,
      ],
      invoke: (list, args) => list.insert(arg(args, 0, "index"), arg(args, 1, "value")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "remove",
      signature: "remove(index: number): T | undefined",
      doc: "Remove and return the element at an index, or undefined when out of range.",
      params: [indexParam("Position to remove.")],
      invoke: (list, args) => list.remove(arg<number>(args, 0, "index")),
      mutates: true,
    },
    {
      name: "push",
      signature: "push(value: T): void",
      doc: "Append a value at the back in amortized O(1).",
      params: [valueParam],
      invoke: (list, args) => list.push(arg(args, 0, "value")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "pop",
      signature: "pop(): T | undefined",
      doc: "Remove and return the last element, or undefined when empty.",
      invoke: (list) => list.pop(),
      mutates: true,
    },
    {
      name: "unshift",
      signature: "unshift(value: T): void",
      doc: "Prepend a value, shifting every element up one slot (O(n)).",
      params: [valueParam],
      invoke: (list, args) => list.unshift(arg(args, 0, "value")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "shift",
      signature: "shift(): T | undefined",
      doc: "Remove and return the first element, shifting every later element down (O(n)).",
      invoke: (list) => list.shift(),
      mutates: true,
    },
    {
      name: "first",
      signature: "first(): T | undefined",
      doc: "Return the first element without removing it.",
      invoke: (list) => list.first(),
    },
    {
      name: "last",
      signature: "last(): T | undefined",
      doc: "Return the last element without removing it.",
      invoke: (list) => list.last(),
    },
    {
      name: "indexOf",
      signature: "indexOf(value: T, from?: number): number",
      doc: "Return the first index of a value, or -1; an optional start index skips earlier elements.",
      params: [
        valueParam,
        optionalIndexParam("from", "First index to search from; negative values count from the end."),
      ],
      invoke: (list, args) => list.indexOf(arg(args, 0, "value"), optArg(args, 1)),
    },
    {
      name: "lastIndexOf",
      signature: "lastIndexOf(value: T, from?: number): number",
      doc: "Return the last index of a value, or -1; an optional start index limits the search.",
      params: [
        valueParam,
        optionalIndexParam("from", "Index to search backwards from."),
      ],
      invoke: (list, args) => list.lastIndexOf(arg(args, 0, "value"), optArg(args, 1)),
    },
    {
      name: "slice",
      signature: "slice(start?: number, end?: number): T[]",
      doc: "Return a shallow copy of a range, as a fresh array.",
      params: [
        optionalIndexParam("start", "Inclusive start; defaults to 0."),
        optionalIndexParam("end", "Exclusive end; defaults to size."),
      ],
      invoke: (list, args) => list.slice(optArg(args, 0), optArg(args, 1)),
      resultKind: "list",
    },
    {
      name: "splice",
      signature: "splice(start: number, deleteCount?: number, ...items: T[]): T[]",
      doc: "Remove deleteCount elements at start and insert items there, returning the removed elements.",
      params: [
        indexParam("Start position; negative values count from the end.", "start"),
        optionalIndexParam("deleteCount", "How many to remove; omit to remove everything from start on."),
        {
          name: "items",
          type: "T[]",
          required: false,
          kind: "json",
          default: "[]",
          placeholder: "[7, 8]",
          description: "JSON array of values to insert at start.",
        },
      ],
      invoke: (list, args) => {
        const items = optArg<unknown[]>(args, 2) ?? [];
        return list.splice(arg(args, 0, "start"), optArg(args, 1), ...items);
      },
      resultKind: "list",
      mutates: true,
    },
    {
      name: "reverse",
      signature: "reverse(): this",
      doc: "Reverse the list in place and return it.",
      invoke: (list) => list.reverse(),
      resultKind: "this",
      mutates: true,
    },
    {
      name: "sort",
      signature: "sort(compare?: (a, b) => number): this",
      doc: "Stable in-place sort with an optional comparator; without one, JS string order is used.",
      params: [compareParam],
      invoke: (list, args) => list.sort(optArg(args, 0)),
      resultKind: "this",
      mutates: true,
    },
    {
      name: "merge",
      signature: "merge(other: Iterable<T>): this",
      doc: "Append every value from another iterable (elements are copied; other is not consumed).",
      params: [
        {
          name: "other",
          type: "Iterable<T>",
          required: true,
          kind: "json",
          placeholder: "[10, 11]",
          description: "JSON array of values to append.",
        },
      ],
      invoke: (list, args) => list.merge(arg<unknown[]>(args, 0, "other")),
      resultKind: "this",
      mutates: true,
    },
    {
      name: "split",
      signature: "split(index: number): ArrayList<T>",
      doc: "Split at an index: the tail becomes a new list, the original keeps the head.",
      params: [indexParam("Split point; the element at index moves to the new right-hand list.")],
      invoke: (list, args) => list.split(arg(args, 0, "index")),
      returnsInstance: true,
      mutates: true,
      note: "Returns a new live ArrayList — use “Make live” to inspect it.",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Remove every element and drop the backing array.",
      invoke: (list) => list.clear(),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "Return true when the list holds no elements.",
      invoke: (list) => list.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Return a fresh shallow copy of the contents.",
      invoke: (list) => list.toArray(),
      resultKind: "list",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Return a versioned JSON record that deserialize() can read back.",
      invoke: (list) => list.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check internal invariants; returns true or a description of the first violation.",
      invoke: (list) => list.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Return a snapshot iterator over the elements in order.",
      invoke: (list) => list[Symbol.iterator](),
      resultKind: "iterator",
      note: streamNote,
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json: unknown): ArrayList<T>",
      doc: "Rebuild a list from the JSON record produced by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"ArrayList","version":1,"values":[1,2,3]}',
          description: "Serialized ArrayList record (string or already-parsed object).",
        },
      ],
      invoke: (args) => ArrayList.deserialize(arg(args, 0, "json")),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Array strip",
    render(host, list) {
      const values = list.toArray();
      renderSequence(host, cellsFromValues(values), {
        maxCells: 48,
        emptyLabel: "empty list",
        pointers:
          values.length === 0
            ? []
            : [
                { index: 0, label: "head", tone: "accent" },
                ...(values.length > 1
                  ? [{ index: values.length - 1, label: "tail", tone: "good" as const }]
                  : []),
              ],
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (list) => [
    { label: "version", value: String(list.version), hint: "mutation counter used by snapshot iterators" },
    { label: "backing", value: "single contiguous array", hint: "iterator copies it up front" },
  ],
});
