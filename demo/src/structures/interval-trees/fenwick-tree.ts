/**
 * PHASE 6 — BinaryIndexedTree / FenwickTree adapter (Part 17, id `fenwick-tree`).
 *
 * The class is exported as both `BinaryIndexedTree` and `FenwickTree`; this page is its single
 * registry entry, and both spellings appear in the summary and tags.
 *
 * The drawing is the real 1-indexed backing array (`_tree`), with the `i += i & -i` / `i -= i & -i`
 * progression numbered in the order the library accumulates it.
 */
import { BinaryIndexedTree } from "@ds/interval-trees/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { labelOf } from "../../viz/index.ts";
import {
  createQueryMemory,
  numberParam,
  parseNumberArray,
  seededNumbers,
  trimNumber,
  valuesParam,
} from "./shared.ts";
import { renderCells, subHost } from "./one-d.ts";

const SEED_COUNT = 12;
const SEED_MIN = 1;
const SEED_MAX = 9;

interface FenwickView {
  _values?: number[];
  _tree?: number[];
}

function internals(tree: BinaryIndexedTree<number>): { values: number[]; cells: number[] } {
  const view = tree as unknown as FenwickView;
  return {
    values: Array.isArray(view._values) ? view._values : [],
    cells: Array.isArray(view._tree) ? view._tree : [],
  };
}

/** The 1-based positions `prefix(end)` visits, in order. */
function prefixPath(end: number): number[] {
  const path: number[] = [];
  for (let position = end; position > 0; position -= position & -position) path.push(position);
  return path;
}

/** The 1-based positions `update(index, delta)` repairs, in order. */
function updatePath(index: number, size: number): number[] {
  const path: number[] = [];
  for (let position = index + 1; position <= size; position += position & -position) path.push(position);
  return path;
}

type FenwickQuery =
  | { kind: "prefix"; end: number; total: number; path: number[] }
  | { kind: "range"; lo: number; hi: number; total: number; hiPath: number[]; loPath: number[] }
  | { kind: "update"; index: number; delta: number; path: number[] }
  | { kind: "lowerBound"; target: number; index: number };

const queryMemory = createQueryMemory<FenwickQuery>();

function describe(query: FenwickQuery | undefined): string {
  if (query === undefined) return "no query yet";
  switch (query.kind) {
    case "prefix":
      return `prefix(${query.end}) → ${trimNumber(query.total)} · ${query.path.length} cell${query.path.length === 1 ? "" : "s"}`;
    case "range":
      return `query([${query.lo}, ${query.hi})) → ${trimNumber(query.total)} · ${query.hiPath.length}+${query.loPath.length} cells`;
    case "update":
      return `update(${query.index}, +${trimNumber(query.delta)}) · repairs ${query.path.length} cell${query.path.length === 1 ? "" : "s"}`;
    case "lowerBound":
      return `lowerBound(${trimNumber(query.target)}) → ${query.index}`;
  }
}

const indexParam = numberParam("index", "integer", "Zero-based element index (the drawing shows the 1-based tree index).", {
  defaultValue: "0",
  placeholder: "5",
});
const deltaParam = numberParam("delta", "number", "Amount added to that element.", { integer: false, placeholder: "4" });
const loParam = numberParam("lo", "integer", "Inclusive lower index; ranges are half-open [lo, hi).", {
  defaultValue: "0",
  placeholder: "2",
});
const hiParam = numberParam("hi", "integer", "Exclusive upper index.", { defaultValue: "4", placeholder: "9" });
const endParam = numberParam("end", "integer", "Prefix length: sums the first `end` elements.", {
  defaultValue: "4",
  placeholder: "8",
});

export const fenwickTree = defineStructure<BinaryIndexedTree<number>>({
  meta: {
    id: "fenwick-tree",
    name: "BinaryIndexedTree",
    module: "interval-trees",
    phase: 6,
    family: "Fenwick tree (prefix sums, dynamic)",
    summary:
      "`BinaryIndexedTree`, also exported as `FenwickTree`: an array where cell i stores the sum of the (i & -i) elements ending at i, so prefix sums, range sums and point updates each take O(log n) with O(n) memory. Best at dynamic prefix sums.",
    useCases:
      "Default choice for prefix and range sums over an array with point updates: running totals, frequency counts and cumulative histograms, plus rank/select over counts — lowerBound finds the first index whose prefix reaches a target, which gives the k-th smallest element of a mutable multiset of small integers and is the standard way to count inversions. It works for any invertible group (sum, xor) and is smaller and simpler than a segment tree. Use a segment tree instead for non-invertible aggregates (min, max) or range assignments; use a plain prefix-sum array if the values never change (O(1) queries, O(n) updates).",
    complexity: [
      { operation: "build", bound: "O(n)", note: "linear in-place construction" },
      { operation: "update(index, delta)", bound: "O(log n)", note: "i += i & -i" },
      { operation: "prefix(end)", bound: "O(log n)", note: "i -= i & -i" },
      { operation: "query(lo, hi)", bound: "O(log n)", note: "prefix(hi) − prefix(lo)" },
      { operation: "lowerBound(target)", bound: "O(log n)", note: "binary lifting; needs non-negative finite numeric values" },
      { operation: "size / isEmpty", bound: "O(1)" },
      { operation: "toArray", bound: "O(n)" },
      { operation: "serialize", bound: "O(n)" },
      { operation: "validate", bound: "O(n)" },
    ],
    caveats: [
      "Only invertible aggregates: the default group is numeric addition with subtraction, so range sums work; min/max have no inverse and belong in a segment tree.",
      "With the default group, values and deltas must be finite numbers (TypeError for NaN and infinities, which have no inverse), and an update that would overflow throws RangeError without changing anything.",
      "lowerBound() requires a finite numeric target and throws TypeError while any stored value is negative or non-numeric, since the prefix is then not monotone.",
      "Updates take a delta, not a new value: call update(index, newValue - oldValue) to assign.",
      "Range sums are prefix differences, so with floats they inherit cancellation error from large neighbouring values.",
      "Ranges are half-open [lo, hi); the tree itself is 1-indexed internally while every public index is 0-based. The alias `FenwickTree` is the exact same class, registered once under `fenwick-tree`.",
    ],
    tags: ["fenwick tree", "binary indexed tree", "FenwickTree", "prefix sum", "range sum", "lower bound", "order statistic"],
  },

  factory: {
    create: (ctx) => {
      const values = seededNumbers(ctx.seed, SEED_COUNT, SEED_MIN, SEED_MAX);
      const tree = new BinaryIndexedTree<number>(values);
      const lo = 2;
      const hi = 9;
      const total = tree.query(lo, hi);
      queryMemory.remember(tree, {
        kind: "range",
        lo,
        hi,
        total,
        hiPath: prefixPath(hi),
        loPath: prefixPath(lo),
      });
      return tree;
    },
    initialState:
      "12 seeded positive values in [1, 9] built in O(n), then query([2, 9)) so the two prefix walks (hi then lo) are numbered on the 1-indexed tree cells.",
  },

  methods: [
    {
      name: "build",
      signature: "build(values: Iterable<T>): void",
      doc: "Rebuild the tree from values in O(n); the previous contents are discarded.",
      params: [valuesParam("values", "JSON number array; non-negative values keep lowerBound runnable.")],
      invoke: (tree, args) => {
        const result = tree.build(parseNumberArray(arg(args, 0, "values")));
        queryMemory.remember(tree, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "update",
      signature: "update(index: number, delta: T): void",
      doc: "Add delta to element `index` and repair the O(log n) cells that cover it.",
      params: [indexParam, deltaParam],
      invoke: (tree, args) => {
        const index = arg<number>(args, 0, "index");
        const delta = arg<number>(args, 1, "delta");
        const result = tree.update(index, delta);
        queryMemory.remember(tree, { kind: "update", index, delta, path: updatePath(index, tree.size) });
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "prefix",
      signature: "prefix(end: number): T",
      doc: "Sum the first `end` elements (the half-open prefix [0, end)).",
      params: [endParam],
      invoke: (tree, args) => {
        const end = arg<number>(args, 0, "end");
        const total = tree.prefix(end);
        queryMemory.remember(tree, { kind: "prefix", end, total, path: prefixPath(end) });
        return total;
      },
      resultKind: "number",
    },
    {
      name: "query",
      signature: "query(lo: number, hi: number): T",
      doc: "Sum the half-open range [lo, hi) as prefix(hi) − prefix(lo).",
      params: [loParam, hiParam],
      invoke: (tree, args) => {
        const lo = arg<number>(args, 0, "lo");
        const hi = arg<number>(args, 1, "hi");
        const total = tree.query(lo, hi);
        queryMemory.remember(tree, {
          kind: "range",
          lo,
          hi,
          total,
          hiPath: prefixPath(hi),
          loPath: prefixPath(lo),
        });
        return total;
      },
      resultKind: "number",
    },
    {
      name: "lowerBound",
      signature: "lowerBound(target: T): number",
      doc: "Smallest zero-based index whose prefix reaches `target`, or size when no prefix does.",
      params: [numberParam("target", "number", "Target prefix sum; requires non-negative values.", { integer: false, placeholder: "10" })],
      invoke: (tree, args) => {
        const target = arg<number>(args, 0, "target");
        const index = tree.lowerBound(target);
        queryMemory.remember(tree, { kind: "lowerBound", target, index });
        return index;
      },
      resultKind: "number",
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Number of elements.",
      invoke: (tree) => tree.size,
      resultKind: "number",
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True when the tree holds no elements.",
      invoke: (tree) => tree.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Discard every element and reset the backing array.",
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
      doc: "Copy the element values in index order.",
      invoke: (tree) => tree.toArray(),
      resultKind: "list",
      formatResult: (value) => (Array.isArray(value) ? value.map((item) => labelOf(item)).join(", ") : labelOf(value)),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit a JSON record of the element values.",
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the size counter and every Fenwick cell against a fresh accumulation.",
      invoke: (tree) => tree.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Iterate a snapshot of the element values.",
      invoke: (tree) => tree[Symbol.iterator](),
      resultKind: "iterator",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json: unknown, options?): FenwickTree<T>",
      doc: "Rebuild the tree from serialize() output; pass add/subtract for a non-numeric group.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"FenwickTree","version":1,"values":[3,1,4,1,5]}',
          description: "Serialized FenwickTree record.",
        },
      ],
      invoke: (args) => BinaryIndexedTree.deserialize<number>(args[0]),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Indexed cells + i & -i walk",
    note: "Real structure: the cells are the live 1-indexed `_tree` array and the element row the live `_values`. The numbered walk is recomputed with the library's own `i -= i & -i` rule, so a highlighted cell is one the query actually accumulates.",
    render(host, tree) {
      host.replaceChildren();
      const { values, cells } = internals(tree);
      const query = queryMemory.recall(tree);
      if (cells.length === 0) {
        renderCells(subHost(host), { rows: [], emptyLabel: "empty Fenwick tree — build([...]) or run build()" });
        return;
      }

      const hiOrder = new Map<number, number>();
      const loOrder = new Map<number, number>();
      if (query !== undefined && query.kind === "range") {
        query.hiPath.forEach((position, index) => hiOrder.set(position, index + 1));
        query.loPath.forEach((position, index) => loOrder.set(position, index + 1));
      } else if (query !== undefined && query.kind === "prefix") {
        query.path.forEach((position, index) => hiOrder.set(position, index + 1));
      } else if (query !== undefined && query.kind === "update") {
        query.path.forEach((position, index) => hiOrder.set(position, index + 1));
      }

      const treeHost = subHost(host);
      const treeRow = cells.map((value, position) => {
        const hi = hiOrder.get(position);
        const lo = loOrder.get(position);
        if (position === 0) {
          return {
            text: "·",
            tone: "dim" as const,
            title: "cell 0 is the unused identity slot of the 1-indexed tree",
          };
        }
        return {
          text: trimNumber(value),
          tone: hi !== undefined ? ("hot" as const) : lo !== undefined ? ("good" as const) : ("normal" as const),
          title: `tree[${position}] covers elements ${position - (position & -position)}…${position - 1}`,
        };
      });
      const walkRow = cells.map((_value, position) => {
        const hi = hiOrder.get(position);
        const lo = loOrder.get(position);
        const label = hi !== undefined ? `+${hi}` : lo !== undefined ? `−${lo}` : "";
        return {
          text: label,
          tone: hi !== undefined ? ("hot" as const) : lo !== undefined ? ("good" as const) : ("normal" as const),
        };
      });
      renderCells(treeHost, {
        caption:
          `Fenwick tree · 1-indexed cells · ${describe(query)}` +
          (query?.kind === "range" ? " · +k is the hi prefix walk, −k is the lo prefix walk subtracted from it" : ""),
        rows: [
          { label: "tree[i]", cells: treeRow },
          { label: "walk", cells: walkRow },
        ],
        colLabels: cells.map((_value, position) => String(position)),
        minWidth: 560,
      });

      const baseHost = subHost(host);
      renderCells(baseHost, {
        caption: "elements (0-based) · a range sum is the sum of these values, not of the cells above",
        rows: [
          {
            label: "value",
            cells: values.map((value, index) => ({
              text: trimNumber(value),
              tone:
                query !== undefined && query.kind === "range" && index >= query.lo && index < query.hi
                  ? ("good" as const)
                  : query !== undefined && query.kind === "update" && index === query.index
                    ? ("hot" as const)
                    : ("normal" as const),
              title: `element ${index} (tree cell ${index + 1})`,
            })),
          },
        ],
        colLabels: values.map((_value, index) => String(index)),
        minWidth: 420,
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    const { values, cells } = internals(tree);
    const query = queryMemory.recall(tree);
    return [
      { label: "size", value: String(tree.size) },
      { label: "cells", value: String(Math.max(0, cells.length - 1)), hint: "1-indexed backing array" },
      { label: "levels", value: String(values.length > 0 ? Math.floor(Math.log2(values.length)) + 1 : 0) },
      { label: "prefix total", value: values.length === 0 ? "—" : trimNumber(tree.prefix(values.length)) },
      { label: "last query", value: describe(query), hint: query === undefined ? "no query yet" : "highlighted cells are the ones accumulated" },
    ];
  },
});
