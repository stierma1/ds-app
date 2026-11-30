/**
 * HashSet — the module's set, a wrapper over HashMap<E, true>.
 *
 * It is registered here (in hash-tables) exactly once; the `sets` module does not register it
 * again. The drawing shows the backing bucket array, because that is where the set algebra's cost
 * actually comes from.
 */
import { HashSet } from "@ds/hash-tables/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { MethodDescriptor, ParamDescriptor } from "../../registry/types.ts";
import { cellsFromValues, renderGrid, renderSequence } from "../../viz/index.ts";
import {
  compose,
  DEMO_CAPACITY,
  demoHash,
  deserializeStatic,
  fmt,
  hashOf,
  lastOp,
  loadLine,
  readBuckets,
  readField,
  recordOp,
  shortLabel,
} from "./common.ts";
import type { BucketEntry } from "./common.ts";

const SEED_VALUES: readonly number[] = [3, 11, 19, 6, 14, 22, 1];
const MAX_LOAD = 0.9;

const otherParam: ParamDescriptor = {
  name: "other",
  type: "Iterable<E>",
  required: true,
  kind: "json",
  placeholder: "[1, 3, 99]",
  description: "JSON array of elements. It is copied into a temporary HashSet for most operations.",
};

function elementParam(description: string): ParamDescriptor {
  return {
    name: "value",
    type: "E",
    required: true,
    kind: "value",
    placeholder: "3",
    description,
  };
}

interface BackingView {
  capacity: number;
  buckets: BucketEntry[][] | null;
  map: object;
}

/** The backing HashMap is private but its bucket array is the honest picture of the set. */
function backingView(set: object): BackingView | null {
  const map = readField(set, "_map");
  if (typeof map !== "object" || map === null) return null;
  const capacity = readField(map, "capacity");
  if (typeof capacity !== "number") return null;
  return { capacity, buckets: readBuckets(map), map };
}

const setMethods: readonly MethodDescriptor<HashSet<unknown>>[] = [
  {
    name: "add",
    signature: "add(value: E): boolean",
    doc: "Insert an element; returns false when it was already a member.",
    params: [elementParam("Element to add. Two chain lookups plus one hash per call.")],
    invoke: (set, args) => {
      const value = arg(args, 0, "value");
      recordOp(set, { op: "add", key: value });
      return set.add(value);
    },
    resultKind: "boolean",
    mutates: true,
  },
  {
    name: "delete",
    signature: "delete(value: E): boolean",
    doc: "Remove an element; returns false when it was not a member.",
    params: [elementParam("Element to remove.")],
    invoke: (set, args) => {
      const value = arg(args, 0, "value");
      recordOp(set, { op: "delete", key: value });
      return set.delete(value);
    },
    resultKind: "boolean",
    mutates: true,
  },
  {
    name: "has",
    signature: "has(value: E): boolean",
    doc: "Membership test against the backing hash map.",
    params: [elementParam("Element to look up.")],
    invoke: (set, args) => {
      const value = arg(args, 0, "value");
      recordOp(set, { op: "has", key: value });
      return set.has(value);
    },
    resultKind: "boolean",
  },
  {
    name: "clear",
    signature: "clear(): void",
    doc: "Remove every element; the backing map keeps its capacity.",
    invoke: (set) => {
      recordOp(set, { op: "clear" });
      return set.clear();
    },
    resultKind: "void",
    mutates: true,
  },
  {
    name: "union",
    signature: "union(other: Iterable<E>): HashSet<E>",
    doc: "Fresh set with every element of this set and of other.",
    params: [otherParam],
    invoke: (set, args) => set.union(arg<unknown[]>(args, 0, "other")),
    returnsInstance: true,
    note: "Returns a NEW set — use “Make live” to inspect it. The receiver is unchanged.",
  },
  {
    name: "intersection",
    signature: "intersection(other: Iterable<E>): HashSet<E>",
    doc: "Fresh set with the elements present in both; other is copied first.",
    params: [otherParam],
    invoke: (set, args) => set.intersection(arg<unknown[]>(args, 0, "other")),
    returnsInstance: true,
  },
  {
    name: "difference",
    signature: "difference(other: Iterable<E>): HashSet<E>",
    doc: "Fresh set with the elements of this set that are not in other.",
    params: [otherParam],
    invoke: (set, args) => set.difference(arg<unknown[]>(args, 0, "other")),
    returnsInstance: true,
  },
  {
    name: "symmetricDifference",
    signature: "symmetricDifference(other: Iterable<E>): HashSet<E>",
    doc: "Fresh set with the elements in exactly one of the two sets.",
    params: [otherParam],
    invoke: (set, args) => set.symmetricDifference(arg<unknown[]>(args, 0, "other")),
    returnsInstance: true,
  },
  {
    name: "isSubsetOf",
    signature: "isSubsetOf(other: Iterable<E>): boolean",
    doc: "True when every element of this set is in other.",
    params: [otherParam],
    invoke: (set, args) => set.isSubsetOf(arg<unknown[]>(args, 0, "other")),
    resultKind: "boolean",
  },
  {
    name: "isSupersetOf",
    signature: "isSupersetOf(other: Iterable<E>): boolean",
    doc: "True when every element of other is in this set; the cheapest comparison (no allocation).",
    params: [otherParam],
    invoke: (set, args) => set.isSupersetOf(arg<unknown[]>(args, 0, "other")),
    resultKind: "boolean",
  },
  {
    name: "equals",
    signature: "equals(other: Iterable<E>): boolean",
    doc: "True when both sets hold exactly the same elements.",
    params: [otherParam],
    invoke: (set, args) => set.equals(arg<unknown[]>(args, 0, "other")),
    resultKind: "boolean",
  },
  {
    name: "toArray",
    signature: "toArray(): E[]",
    doc: "Fresh array of the members in bucket order.",
    invoke: (set) => set.toArray(),
    resultKind: "list",
  },
  {
    name: "values",
    signature: "values(): IterableIterator<E>",
    doc: "Snapshot iterator over the members.",
    invoke: (set) => set.values(),
    resultKind: "iterator",
    note: "Snapshots toArray() first; mutating the set before draining it throws ConcurrentModificationError.",
  },
  {
    name: "keys",
    signature: "keys(): IterableIterator<E>",
    doc: "Alias for values().",
    invoke: (set) => set.keys(),
    resultKind: "iterator",
    note: "Snapshots toArray() first; mutating the set before draining it throws ConcurrentModificationError.",
  },
  {
    name: "isEmpty",
    signature: "isEmpty(): boolean",
    doc: "Return true when the set holds no elements.",
    invoke: (set) => set.isEmpty(),
    resultKind: "boolean",
  },
  {
    name: "validate",
    signature: "validate(): true | string",
    doc: "Check that the backing map is valid and that its size matches the set.",
    invoke: (set) => set.validate(),
  },
  {
    name: "serialize",
    signature: "serialize(): string",
    doc: "JSON record with the members; the backing layout is rebuilt on deserialize.",
    invoke: (set) => set.serialize(),
    resultKind: "string",
  },
  {
    name: "[Symbol.iterator]()",
    signature: "[Symbol.iterator](): IterableIterator<E>",
    doc: "Iterate the members; an alias for values().",
    invoke: (set) => set[Symbol.iterator](),
    resultKind: "iterator",
    note: "Snapshots toArray() first; mutating the set before draining it throws ConcurrentModificationError.",
  },
];

export const hashSet = defineStructure<HashSet<unknown>>({
  meta: {
    id: "hash-set",
    name: "HashSet",
    module: "hash-tables",
    phase: 2,
    family: "Chained hash set",
    summary:
      "Set of unique elements backed by a HashMap<E, true>: expected O(1) add/has/delete plus union, intersection, difference and subset tests that all return fresh sets.",
    useCases:
      "HashSet is the default membership set when order is irrelevant and the universe is unbounded: expected O(1) add, has and delete, no comparator to supply, and the full algebra (union, intersection, difference, symmetricDifference, subset and equality) already implemented. It is the right choice for de-duplicating a stream, for tracking visited nodes in a graph traversal, and for the `not in` side of a join. The trade-off against BitSet is density: BitSet stores one bit per universe element and does word-parallel algebra, but only for small dense integer universes, while HashSet stores a full map entry per element and scales to arbitrary values. Against SortedArraySet it gives up O(log n) ordered access and O(1) min/max in exchange for O(1) inserts. Every binary operation copies its argument into a temporary set, so pass a de-duplicated collection when `other` is large; choose HashSet when membership is the question and order is not.",
    complexity: [
      { operation: "add", bound: "O(1) expected", note: "has() then set(): two lookups, two hashes" },
      { operation: "has / delete", bound: "O(1) expected", note: "O(n) worst on a degenerate chain" },
      { operation: "union / intersection / difference", bound: "O(n + m) expected", note: "most copy other into a temporary set first" },
      { operation: "isSubsetOf", bound: "O(n + m) expected", note: "materializes other even when the size check rejects" },
      { operation: "isSupersetOf", bound: "O(m) expected", note: "one has() per element, no allocation" },
      { operation: "equals", bound: "O(n + 2m) expected", note: "copies other, then isSubsetOf copies the copy" },
      { operation: "toArray", bound: "O(n + capacity)", note: "three passes: entry snapshot, key projection, spread" },
    ],
    caveats: [
      "Every algebraic operation returns a NEW HashSet; none mutates the receiver.",
      "union/intersection/difference/symmetricDifference/isSubsetOf/equals copy `other` into a temporary HashSet first — expensive for large arguments.",
      "add() performs two lookups and hashes the element twice.",
      "Iteration follows bucket order and is a snapshot; capacity never shrinks after growth.",
    ],
    tags: ["set", "hash set", "membership", "set algebra", "expected O(1)"],
  },

  factory: {
    create: () => {
      const set = new HashSet<unknown>({
        capacity: DEMO_CAPACITY,
        loadFactor: MAX_LOAD,
        hash: demoHash,
      });
      for (const value of SEED_VALUES) set.add(value);
      return set;
    },
    initialState:
      "7 integer members at capacity 8, max load 0.90, backing HashMap<E, true>. The demo hash keeps low bits, so 3/11/19 share a chain — try union([1, 3, 99]) and make the result live.",
  },

  methods: setMethods,

  statics: [
    deserializeStatic("static deserialize<E>(json): HashSet<E>", (json) => HashSet.deserialize(json, { hash: demoHash })),
  ],

  visualizer: {
    view: "Backing bucket array + members",
    note: "Reads the backing HashMap's bucket array (read-only): a set is exactly its keys, so the chains are the set's real storage.",
    render(host, set) {
      const last = lastOp(set);
      const view = backingView(set);
      const values = set.toArray();
      const blocks = [
        {
          title: "members in bucket order",
          render: (parent: HTMLElement) =>
            renderSequence(parent, cellsFromValues(values), {
              maxCells: 48,
              emptyLabel: "empty set",
              pointers: values
                .map((value, index) =>
                  last !== undefined && last.key !== undefined && Object.is(value, last.key)
                    ? [{ index, label: "last value", tone: "hot" as const }]
                    : [],
                )
                .flat(),
            }),
        },
      ];
      if (view === null || view.buckets === null) {
        blocks.push({
          title: "backing buckets not readable",
          render: (parent: HTMLElement) =>
            renderGrid(parent, values.map((value) => [shortLabel(value)]), {
              headers: ["member"],
              caption: "This instance does not expose a readable bucket array.",
              emptyLabel: "empty set",
            }),
        });
      } else {
        const viewBuckets = view.buckets;
        const hash =
          last === undefined || last.key === undefined ? null : hashOf(view.map, last.key);
        const bucketIndex = hash === null ? null : hash & (view.capacity - 1);
        blocks.push({
          title: `${loadLine(set.size, view.capacity, MAX_LOAD)} · backing HashMap`,
          render: (parent: HTMLElement) =>
            renderGrid(
              parent,
              viewBuckets.map((bucket, index) => [
                String(index),
                bucket.length === 0
                  ? "—"
                  : bucket.map((entry) => shortLabel(entry.key)).join(" → "),
                String(bucket.length),
                bucketIndex === index ? `← ${last?.op}(${shortLabel(last?.key)})` : "",
              ]),
              {
                headers: ["bucket", "chain", "n", "last op"],
                highlightRows: bucketIndex === null ? [] : [bucketIndex],
                caption:
                  hash === null
                    ? "run add/has/delete to mark the bucket that element hashes to."
                    : `${last?.op}(${shortLabel(last?.key)}) → hash ${hash} → bucket ${hash & (view.capacity - 1)}`,
                maxRows: 64,
                emptyLabel: "no buckets",
              },
            ),
        });
      }
      compose(host, blocks);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (set) => {
    const last = lastOp(set);
    const view = backingView(set);
    const buckets = view?.buckets ?? [];
    const collisions = buckets.reduce((total, bucket) => total + Math.max(0, bucket.length - 1), 0);
    const longest = buckets.reduce((max, bucket) => Math.max(max, bucket.length), 0);
    const hash = view === null || last === undefined || last.key === undefined ? null : hashOf(view.map, last.key);
    return [
      { label: "size", value: String(set.size) },
      { label: "backing capacity", value: view === null ? "—" : String(view.capacity) },
      {
        label: "fill ratio",
        value: view === null ? "—" : fmt(view.capacity === 0 ? 0 : set.size / view.capacity, 3),
        hint: "size / backing capacity",
      },
      { label: "collisions", value: String(collisions) },
      { label: "longest chain", value: String(longest) },
      {
        label: "last bucket",
        value: hash === null || view === null ? "—" : `${hash & (view.capacity - 1)}`,
      },
      { label: "algebra", value: "returns new sets", hint: "union/intersection/difference never mutate the receiver" },
    ];
  },
});
