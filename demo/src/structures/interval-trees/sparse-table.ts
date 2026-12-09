/**
 * PHASE 6 — SparseTable adapter (Part 17, id `sparse-table`).
 *
 * Draws the real k×n block table from the live private `_levels`. The teaching point is the query:
 * an RMQ reads exactly two overlapping power-of-two windows, whose union covers the range. Those two
 * cells (and nothing else) are highlighted.
 */
import { SparseTable } from "@ds/interval-trees/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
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
const SEED_MAX = 30;

interface LevelsView {
  _values?: number[];
  _levels?: number[][];
}

function internals(tree: SparseTable<number>): { values: number[]; levels: number[][] } {
  const view = tree as unknown as LevelsView;
  return {
    values: Array.isArray(view._values) ? view._values : [],
    levels: Array.isArray(view._levels) ? view._levels : [],
  };
}

type SparseQuery = { kind: "query"; lo: number; hi: number; value: number; level: number; left: number; right: number };

const queryMemory = createQueryMemory<SparseQuery>();

function describe(query: SparseQuery | undefined): string {
  if (query === undefined) return "no query yet";
  return `query([${query.lo}, ${query.hi})) → ${trimNumber(query.value)} · level ${query.level} reads [${query.left}, ${query.left + 2 ** query.level}) and [${query.right}, ${query.right + 2 ** query.level})`;
}

const loParam = numberParam("lo", "integer", "Inclusive lower index; ranges are half-open [lo, hi).", {
  defaultValue: "0",
  placeholder: "3",
});
const hiParam = numberParam("hi", "integer", "Exclusive upper index.", {
  defaultValue: "4",
  placeholder: "9",
});

export const sparseTable = defineStructure<SparseTable<number>>({
  meta: {
    id: "sparse-table",
    name: "SparseTable",
    module: "interval-trees",
    phase: 6,
    family: "Static idempotent range aggregate",
    summary:
      "A static table of every power-of-two window aggregate: an idempotent query (min, max, gcd, bitwise and/or) combines two overlapping blocks in O(1) after an O(n log n) build. Best at many range queries over an array that never changes.",
    useCases:
      "Default choice for static range-min/max (or gcd, bitwise and/or) queries: build once, then answer each query in O(1) — the standard tool inside LCA (Euler tour + RMQ) and suffix-array LCP queries. It only works for idempotent aggregates, so not for sums (use a prefix-sum array when static, a Fenwick tree when values change). It has no update path at all; the moment the array mutates, switch to a segment tree, which pays O(log n) per query but supports updates. Memory is O(n log n), so for very large arrays a segment tree (O(n)) or a block-decomposed RMQ may be preferable.",
    complexity: [
      { operation: "build", bound: "O(n log n)", note: "every power-of-two window" },
      { operation: "query(lo, hi)", bound: "O(1)", note: "two overlapping blocks of length 2^⌊log2(hi-lo)⌋" },
      { operation: "update", bound: "not supported", note: "static: build() replaces the contents" },
      { operation: "size / isEmpty", bound: "O(1)" },
      { operation: "toArray", bound: "O(n)", note: "copy of the base values" },
      { operation: "serialize", bound: "O(n)", note: "base values only; the table is rebuilt" },
      { operation: "validate", bound: "O(n log n)" },
    ],
    caveats: [
      "Static: there is no update() or delete(). To change one value you must call build() again, which costs O(n log n).",
      "Memory is O(n log n) — about log2(n) copies of the array — which matters when n is large or the values are wide.",
      "The O(1) query is only correct for an idempotent aggregate, where combine(x, x) = x, so overlapping the two blocks is safe. Sums are not idempotent; use a Fenwick tree or prefix sums instead.",
      "Ranges are half-open [lo, hi); an empty range returns the identity (Infinity for the default numeric min).",
      "The default aggregate is numeric minimum and accepts only numbers, not NaN (TypeError otherwise); pass `combine` and `identity` for max, gcd, or any other idempotent operation.",
    ],
    tags: ["sparse table", "rmq", "range minimum", "static", "idempotent", "O(1) query", "competitive programming"],
  },

  factory: {
    create: (ctx) => {
      const values = seededNumbers(ctx.seed, SEED_COUNT, SEED_MIN, SEED_MAX);
      const table = new SparseTable<number>();
      table.build(values);
      const lo = 3;
      const hi = 9;
      const value = table.query(lo, hi);
      const level = 31 - Math.clz32(hi - lo);
      queryMemory.remember(table, { kind: "query", lo, hi, value, level, left: lo, right: hi - 2 ** level });
      return table;
    },
    initialState:
      "12 seeded values in [1, 30] built into a sparse table (default minimum aggregate), then query([3, 9)) so the two overlapping blocks of length 4 are highlighted.",
  },

  methods: [
    {
      name: "build",
      signature: "build(values: Iterable<T>): void",
      doc: "Replace the contents and rebuild every power-of-two window in O(n log n).",
      params: [valuesParam("values", "JSON number array; the static base values.")],
      invoke: (table, args) => {
        const result = table.build(parseNumberArray(arg(args, 0, "values")));
        queryMemory.remember(table, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "query",
      signature: "query(lo: number, hi: number): T",
      doc: "Idempotent aggregate over the half-open range [lo, hi) in O(1), reading two overlapping blocks.",
      params: [loParam, hiParam],
      invoke: (table, args) => {
        const lo = arg<number>(args, 0, "lo");
        const hi = arg<number>(args, 1, "hi");
        const value = table.query(lo, hi);
        const length = hi - lo;
        if (length > 0) {
          const level = 31 - Math.clz32(length);
          queryMemory.remember(table, {
            kind: "query",
            lo,
            hi,
            value,
            level,
            left: lo,
            right: hi - 2 ** level,
          });
        } else {
          queryMemory.remember(table, undefined);
        }
        return value;
      },
      resultKind: "number",
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Number of base values.",
      invoke: (table) => table.size,
      resultKind: "number",
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True when the table holds no values.",
      invoke: (table) => table.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Discard every value and level.",
      invoke: (table) => {
        const result = table.clear();
        queryMemory.remember(table, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Copy the base values.",
      invoke: (table) => table.toArray(),
      resultKind: "list",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit a JSON record of the base values.",
      invoke: (table) => table.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the size counter and every stored window aggregate.",
      invoke: (table) => table.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Iterate a snapshot of the base values.",
      invoke: (table) => table[Symbol.iterator](),
      resultKind: "iterator",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json: unknown, options?): SparseTable<T>",
      doc: "Rebuild the table from serialize() output; pass `combine`/`identity` for a non-default aggregate.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"SparseTable","version":1,"values":[3,1,4,1,5]}',
          description: "Serialized SparseTable record.",
        },
      ],
      invoke: (args) => SparseTable.deserialize<number>(args[0]),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "k×n block table",
    note: "Real structure: every row is a live level from the private `_levels` array (row k holds windows of length 2^k). The two highlighted cells are exactly the pair `query` combines; because the aggregate is idempotent their overlap is harmless — that is the teaching point.",
    render(host, table) {
      host.replaceChildren();
      const { values, levels } = internals(table);
      const query = queryMemory.recall(table);
      if (values.length === 0 || levels.length === 0) {
        renderCells(subHost(host), { rows: [], emptyLabel: "empty sparse table — build([...]) or run build()" });
        return;
      }

      const tableHost = subHost(host);
      const rows = levels.map((level, depth) => ({
        label: `2^${depth}`,
        cells: level.map((value, index) => {
          const isLeft = query !== undefined && depth === query.level && index === query.left;
          const isRight = query !== undefined && depth === query.level && index === query.right;
          return {
            text: trimNumber(value),
            tone: isLeft || isRight ? ("hot" as const) : depth === 0 ? ("normal" as const) : ("dim" as const),
            title: `level ${depth}, start ${index} → [${index}, ${index + 2 ** depth})`,
          };
        }),
      }));
      renderCells(tableHost, {
        caption:
          `sparse table · ${values.length} values · ${levels.length} levels · ${describe(query)}`,
        rows,
        colLabels: values.map((_value, index) => String(index)),
        minWidth: 560,
      });

      const baseHost = subHost(host);
      renderCells(baseHost, {
        caption: "base array · highlighted cells are inside the query range",
        rows: [
          {
            label: "value",
            cells: values.map((value, index) => ({
              text: trimNumber(value),
              tone:
                query !== undefined && index >= query.lo && index < query.hi
                  ? ("good" as const)
                  : ("normal" as const),
              title: `index ${index}`,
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

  deriveState: (table) => {
    const { values, levels } = internals(table);
    const query = queryMemory.recall(table);
    return [
      { label: "size", value: String(table.size) },
      { label: "levels", value: String(levels.length), hint: "⌊log2 n⌋ + 1 rows" },
      { label: "cells", value: String(levels.reduce((total, level) => total + level.length, 0)) },
      { label: "static", value: "yes", hint: "no update(); rebuild is the only mutation" },
      { label: "last query", value: describe(query), hint: query === undefined ? "no query yet" : `window length ${2 ** query.level}` },
    ];
  },
});
