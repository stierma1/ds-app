/**
 * PHASE 6 — RangeTree adapter (Part 17, id `interval-range-tree`).
 *
 * This is the 1-D range tree, not the 2-D one (that lives at `interval-range-tree-d`). Keys are kept
 * in a live sorted array; the page draws that array, the closed query bracket and the reported span,
 * and reads the real `sorted` / `entries` fields so a duplicate key's tie order is visible.
 */
import { RangeTree } from "@ds/interval-trees/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import { labelOf } from "../../viz/index.ts";
import {
  createQueryMemory,
  formatValues,
  labels,
  numberParam,
  seededNumbers,
  trimNumber,
  valueParam,
} from "./shared.ts";
import { renderCells, subHost } from "./one-d.ts";

const SEED_COUNT = 10;
const SEED_MIN = 0;
const SEED_MAX = 40;

interface SortedEntryView {
  key: number;
  value: unknown;
  seq: number;
  active: boolean;
}

function sortedOf(tree: RangeTree<unknown>): SortedEntryView[] {
  const sorted = (tree as unknown as { sorted?: SortedEntryView[] }).sorted;
  if (!Array.isArray(sorted)) return [];
  return sorted.filter((entry) => entry.active !== false);
}

type RangeQuery = { kind: "range"; lo: number; hi: number; hits: unknown[]; start: number; end: number };

const queryMemory = createQueryMemory<RangeQuery>();

function describe(query: RangeQuery | undefined): string {
  if (query === undefined) return "no query yet";
  return `range([${trimNumber(query.lo)}, ${trimNumber(query.hi)}]) → ${query.hits.length} value${query.hits.length === 1 ? "" : "s"}`;
}

const loParam = numberParam("lo", "number", "Inclusive lower key bound.", { integer: false, placeholder: "5" });
const hiParam = numberParam("hi", "number", "Inclusive upper key bound.", { integer: false, placeholder: "25" });

export const intervalRangeTree = defineStructure<RangeTree<unknown>>({
  meta: {
    id: "interval-range-tree",
    name: "RangeTree",
    module: "interval-trees",
    phase: 6,
    family: "1-D range reporting (sorted array)",
    summary:
      "A one-dimensional \"range tree\" that is really a sorted array: keys are kept in (key, insertion order) order, so a closed range query is one binary search followed by a linear report of the matching span.",
    useCases:
      "Mostly a teaching/building block structure: in one dimension a range tree degenerates to a sorted array, and that is exactly what this is. For a static or rarely-changing key set, it is the right tool for \"report every key in [a, b]\" — O(log n + k) with contiguous memory. Each insert or delete splices the array in O(n), so for a key set that changes often use a balanced search tree or B-tree (ordered map) with the same O(log n + k) query and O(log n) updates. It is also the last level of the multi-dimensional range tree (RangeTreeD), whose nodes carry sorted arrays like this one.",
    complexity: [
      { operation: "build", bound: "O(n log n)", note: "one sort of the key view" },
      { operation: "insert", bound: "O(n)", note: "binary search, then a sorted splice" },
      { operation: "delete", bound: "O(log n + n)", note: "O(1) expected deletion-index lookup + binary search on (key, insertion order); the splice is O(n); tombstone compaction is amortized" },
      { operation: "range(lo, hi)", bound: "O(log n + k)", note: "one binary search plus the reported span" },
      { operation: "size / isEmpty", bound: "O(1)" },
      { operation: "toArray", bound: "O(n)", note: "ascending key order, ties in insertion order" },
      { operation: "serialize", bound: "O(n)", note: "insertion order" },
      { operation: "validate", bound: "O(n log n)", note: "re-sorts the live entries and checks the deletion index" },
    ],
    caveats: [
      "A closed range `[lo, hi]` includes both endpoints; `lo > hi` throws RangeError instead of returning empty.",
      "This Part 17 `RangeTree` is one-dimensional. The d-dimensional range tree is a different class (`RangeTreeD`) and is registered separately as `interval-range-tree-d`.",
      "insert() is O(n) because it splices into the sorted view — build() in bulk when possible.",
      "delete(key, value?) removes the earliest-inserted live match; values compare like Map keys (SameValueZero), so a stored NaN can be deleted by value. A per-key, per-value deletion index finds the match without scanning duplicates of the key, but the array splice still makes delete O(n).",
      "toArray() and range() both return ascending key order (ties in insertion order); serialize() writes insertion order.",
    ],
    tags: ["range tree", "range search", "1-D", "sorted array", "reporting", "database index"],
  },

  factory: {
    create: (ctx) => {
      const tree = new RangeTree<unknown>();
      const keys = seededNumbers(ctx.seed, SEED_COUNT, SEED_MIN, SEED_MAX);
      const names = labels(SEED_COUNT);
      // Insert out of key order so the sorted view is visibly doing work.
      const order = keys.map((key, index) => ({ key, index })).sort((a, b) => b.index - a.index);
      for (const { key, index } of order) tree.insert(key, names[index] as string);
      const lo = Math.min(...keys) + 4;
      const hi = lo + 16;
      const hits = tree.range(lo, hi);
      const sorted = sortedOf(tree);
      const start = sorted.findIndex((entry) => entry.key >= lo);
      const end = sorted.reduce((last, entry, index) => (entry.key <= hi ? index : last), -1);
      queryMemory.remember(tree, { kind: "range", lo, hi, hits, start, end });
      return tree;
    },
    initialState:
      "10 seeded keys in [0, 40] labelled A–J, inserted in reverse key order, then range([min+4, min+20]) so the sorted array and the reported span are painted from the first frame.",
  },

  methods: [
    {
      name: "build",
      signature: "build(points: Iterable<[number, T]>): void",
      doc: "Replace the contents with `[key, value]` pairs and sort the key view in one pass.",
      params: [
        {
          name: "points",
          type: "[number, T][]",
          required: true,
          kind: "json",
          placeholder: '[[3, "A"], [9, "B"], [15, "C"]]',
          description: "JSON array of [key, value] pairs.",
        },
      ],
      invoke: (tree, args) => {
        const raw = arg<unknown>(args, 0, "points");
        if (!Array.isArray(raw)) throw new TypeError("points must be a JSON array of [key, value] pairs");
        const pairs = raw.map((item, index) => {
          if (!Array.isArray(item) || item.length !== 2 || typeof item[0] !== "number") {
            throw new TypeError(`points[${index}] must be [key, value]`);
          }
          return [item[0], item[1]] as [number, unknown];
        });
        const result = tree.build(pairs);
        queryMemory.remember(tree, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "insert",
      signature: "insert(key: number, value: T): void",
      doc: "Insert one key/value pair; the sorted view is spliced in place so later queries never rebuild.",
      params: [
        numberParam("key", "number", "Numeric key.", { integer: false, placeholder: "12" }),
        valueParam(),
      ],
      invoke: (tree, args) => {
        const result = tree.insert(arg<number>(args, 0, "key"), arg(args, 1, "value"));
        queryMemory.remember(tree, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "delete",
      signature: "delete(key: number, value?: T): boolean",
      doc: "Remove the earliest-inserted entry at this key (optionally only one whose value matches, compared like a Map key so NaN matches NaN).",
      params: [
        numberParam("key", "number", "Key to remove.", { integer: false, placeholder: "12" }),
        {
          name: "value",
          type: "T",
          required: false,
          kind: "value",
          placeholder: "(optional)",
          description: "When given, only an entry with this exact value is removed.",
        },
      ],
      invoke: (tree, args) => {
        const result = tree.delete(arg<number>(args, 0, "key"), optArg(args, 1));
        queryMemory.remember(tree, undefined);
        return result;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "range",
      signature: "range(lo: number, hi: number): T[]",
      doc: "Report every value whose key lies in the closed range [lo, hi], in key order.",
      params: [loParam, hiParam],
      invoke: (tree, args) => {
        const lo = arg<number>(args, 0, "lo");
        const hi = arg<number>(args, 1, "hi");
        const hits = tree.range(lo, hi);
        const sorted = sortedOf(tree);
        const start = sorted.findIndex((entry) => entry.key >= lo);
        const end = sorted.reduce((last, entry, index) => (entry.key <= hi ? index : last), -1);
        queryMemory.remember(tree, { kind: "range", lo, hi, hits, start, end });
        return hits;
      },
      resultKind: "list",
      formatResult: (value) => formatValues(value),
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Number of live key/value pairs.",
      invoke: (tree) => tree.size,
      resultKind: "number",
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True when the index is empty.",
      invoke: (tree) => tree.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Discard every key and reset the sorted view.",
      invoke: (tree) => {
        const result = tree.clear();
        queryMemory.remember(tree, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Copy the values in insertion order.",
      invoke: (tree) => tree.toArray(),
      resultKind: "list",
      formatResult: (value) => formatValues(value),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit the versioned JSON record that static deserialize() reads back.",
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the size counter, the sorted order and every stored key.",
      invoke: (tree) => tree.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Iterate a snapshot of the values in insertion order.",
      invoke: (tree) => tree[Symbol.iterator](),
      resultKind: "iterator",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json: unknown): RangeTree<T>",
      doc: "Rebuild from the JSON record produced by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"RangeTree","version":1,"entries":[[3,"A"]]}',
          description: "Serialized RangeTree record.",
        },
      ],
      invoke: (args) => RangeTree.deserialize(args[0]),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Sorted keys + reported span",
    note: "Real structure: the key strip is the live private `sorted` view (duplicate keys keep their insertion order), so the two binary searches and the reported span are drawn where they really land. Results are the library's return value.",
    render(host, tree) {
      host.replaceChildren();
      const sorted = sortedOf(tree);
      const query = queryMemory.recall(tree);
      const arrayHost = subHost(host);
      if (sorted.length === 0) {
        renderCells(arrayHost, { rows: [], emptyLabel: "empty range tree — insert a key or run build()" });
        return;
      }
      const hitLabels = new Set((query?.hits ?? []).map((value) => labelOf(value)));
      const inSpan = (index: number): boolean =>
        query !== undefined && index >= Math.max(0, query.start) && index <= query.end;

      renderCells(arrayHost, {
        caption:
          `range tree (1-D) · ${tree.size} key${tree.size === 1 ? "" : "s"} in sorted order · ${describe(query)}` +
          (query === undefined ? "" : ` · reported span ${Math.max(0, query.start)}…${query.end}`),
        rows: [
          {
            label: "key",
            cells: sorted.map((entry, index) => ({
              text: trimNumber(entry.key),
              tone: inSpan(index) ? ("hot" as const) : ("normal" as const),
              title: `${labelOf(entry.value)} @ ${trimNumber(entry.key)} (insertion #${entry.seq})`,
            })),
          },
          {
            label: "value",
            cells: sorted.map((entry, index) => ({
              text: labelOf(entry.value),
              tone: hitLabels.has(labelOf(entry.value)) ? ("good" as const) : ("normal" as const),
            })),
          },
          {
            label: "query",
            cells: sorted.map((_entry, index) => ({
              text: inSpan(index) ? "▮" : "",
              tone: inSpan(index) ? ("hot" as const) : ("normal" as const),
            })),
          },
        ],
        colLabels: sorted.map((_entry, index) => String(index)),
        minWidth: 480,
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    const sorted = sortedOf(tree);
    const query = queryMemory.recall(tree);
    return [
      { label: "size", value: String(tree.size) },
      { label: "min key", value: sorted.length === 0 ? "—" : trimNumber((sorted[0] as SortedEntryView).key) },
      { label: "max key", value: sorted.length === 0 ? "—" : trimNumber((sorted[sorted.length - 1] as SortedEntryView).key) },
      { label: "reported span", value: query === undefined ? "—" : `${Math.max(0, query.start)}…${query.end}`, hint: "indices in the sorted view" },
      { label: "last query", value: describe(query), hint: query === undefined ? "no query yet" : `${query.hits.length} result(s) highlighted` },
    ];
  },
});
