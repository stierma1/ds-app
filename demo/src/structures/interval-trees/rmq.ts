/**
 * PHASE 6 — RangeMinimumQuery adapter (Part 17, id `rmq`).
 *
 * `RMQ` is an alias of `RangeMinimumQuery` and is named on the page but not registered separately.
 *
 * The class stores, for every power-of-two window, the INDEX of the leftmost minimum. The drawing
 * shows the real `_levels` (indices, not values) so the two-block query is visible, plus the returned
 * index and value.
 */
import { RangeMinimumQuery } from "@ds/interval-trees/index.ts";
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
const SEED_MIN = 2;
const SEED_MAX = 40;

interface RmqView {
  _values?: number[];
  _levels?: number[][];
}

function internals(tree: RangeMinimumQuery<number>): { values: number[]; levels: number[][] } {
  const view = tree as unknown as RmqView;
  return {
    values: Array.isArray(view._values) ? view._values : [],
    levels: Array.isArray(view._levels) ? view._levels : [],
  };
}

type RmqQuery = { kind: "query"; lo: number; hi: number; index: number; value: number; level: number; right: number };

const queryMemory = createQueryMemory<RmqQuery>();

function describe(query: RmqQuery | undefined): string {
  if (query === undefined) return "no query yet";
  return `query([${query.lo}, ${query.hi})) → index ${query.index} · value ${trimNumber(query.value)} · blocks at level ${query.level}: [${query.lo}] and [${query.right}]`;
}

const loParam = numberParam("lo", "integer", "Inclusive lower index; ranges are half-open [lo, hi).", {
  defaultValue: "0",
  placeholder: "3",
});
const hiParam = numberParam("hi", "integer", "Exclusive upper index; must be greater than lo.", {
  defaultValue: "4",
  placeholder: "9",
});

export const rmq = defineStructure<RangeMinimumQuery<number>>({
  meta: {
    id: "rmq",
    name: "RMQ",
    module: "interval-trees",
    phase: 6,
    family: "Static range-minimum index",
    summary:
      "RangeMinimumQuery — also exported as `RMQ` — a sparse table of the leftmost-minimum INDEX of every power-of-two window, so it returns the position of the minimum (not just its value) in O(1) after an O(n log n) build.",
    useCases:
      "Default choice for static range-minimum queries when you need the position: the LCA reduction (minimum depth on an Euler tour gives the ancestor's index), suffix-array LCP queries, and \"where in this range is the lowest value\". It needs only a comparator (no identity), and ties resolve to the leftmost minimum. If you only need the value of an idempotent aggregate (min, max, gcd), SparseTable is the same technique without the index indirection. Both are static; for a mutating array use a segment tree with O(log n) queries (storing (value, index) pairs if you need the position).",
    complexity: [
      { operation: "build", bound: "O(n log n)", note: "leftmost-minimum index per power-of-two window" },
      { operation: "query(lo, hi)", bound: "O(1)", note: "two overlapping blocks, leftmost tie wins" },
      { operation: "minimum(lo, hi)", bound: "O(1)", note: "query() then one array read" },
      { operation: "update", bound: "not supported", note: "static: rebuild via build()" },
      { operation: "length", bound: "O(1)" },
      { operation: "toArray", bound: "O(n)" },
      { operation: "serialize", bound: "O(n)", note: "indexed values only" },
      { operation: "validate", bound: "O(n log n)" },
    ],
    caveats: [
      "Static: there is no update or delete; call build() again to change the array.",
      "query() returns a zero-based INDEX, not the value — use minimum() when you want the value.",
      "An empty range is a RangeError here (unlike SparseTable, which returns the identity), because there is no smallest index of an empty set.",
      "Ties always resolve to the leftmost minimum. A reversed comparator turns it into a range-MAXIMUM query (still leftmost on ties); it does not make ties resolve to the right.",
      "The default numeric comparator rejects NaN; pass `compare` for other element types.",
      "`RMQ` and `RangeMinimumQuery` are the same class; this demo registers it once, under `rmq`.",
    ],
    tags: ["rmq", "range minimum query", "RangeMinimumQuery", "argmin", "static", "LCA", "competitive programming"],
  },

  factory: {
    create: (ctx) => {
      const values = seededNumbers(ctx.seed, SEED_COUNT, SEED_MIN, SEED_MAX);
      const tree = new RangeMinimumQuery<number>(values);
      const lo = 3;
      const hi = 9;
      const index = tree.query(lo, hi);
      const level = 31 - Math.clz32(hi - lo);
      queryMemory.remember(tree, {
        kind: "query",
        lo,
        hi,
        index,
        value: values[index] as number,
        level,
        right: hi - 2 ** level,
      });
      return tree;
    },
    initialState:
      "12 seeded values in [2, 40] built into an RMQ index, then query([3, 9)) so the two blocks (level 2, starting at 3 and 5) and the returned argmin are highlighted.",
  },

  methods: [
    {
      name: "build",
      signature: "build(values: Iterable<T>): void",
      doc: "Replace the indexed values and rebuild every power-of-two window minimum.",
      params: [valuesParam("values", "JSON number array; the static indexed values.")],
      invoke: (tree, args) => {
        const result = tree.build(parseNumberArray(arg(args, 0, "values")));
        queryMemory.remember(tree, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "query",
      signature: "query(lo: number, hi: number): number",
      doc: "Zero-based index of the leftmost minimum in the non-empty half-open range [lo, hi).",
      params: [loParam, hiParam],
      invoke: (tree, args) => {
        const lo = arg<number>(args, 0, "lo");
        const hi = arg<number>(args, 1, "hi");
        const index = tree.query(lo, hi);
        const values = tree.toArray();
        const level = 31 - Math.clz32(hi - lo);
        queryMemory.remember(tree, {
          kind: "query",
          lo,
          hi,
          index,
          value: values[index] as number,
          level,
          right: hi - 2 ** level,
        });
        return index;
      },
      resultKind: "number",
    },
    {
      name: "minimum",
      signature: "minimum(lo: number, hi: number): T",
      doc: "Value of the leftmost minimum in [lo, hi).",
      params: [loParam, hiParam],
      invoke: (tree, args) => {
        const lo = arg<number>(args, 0, "lo");
        const hi = arg<number>(args, 1, "hi");
        const index = tree.query(lo, hi);
        const values = tree.toArray();
        const level = 31 - Math.clz32(hi - lo);
        queryMemory.remember(tree, {
          kind: "query",
          lo,
          hi,
          index,
          value: values[index] as number,
          level,
          right: hi - 2 ** level,
        });
        return tree.minimum(lo, hi);
      },
      resultKind: "number",
    },
    {
      name: "length",
      signature: "get length(): number",
      doc: "Number of indexed values.",
      invoke: (tree) => tree.length,
      resultKind: "number",
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Copy the indexed values.",
      invoke: (tree) => tree.toArray(),
      resultKind: "list",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check every level against a fresh leftmost-minimum fold.",
      invoke: (tree) => tree.validate(),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit a JSON record of the indexed values.",
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json: unknown, options?): RangeMinimumQuery<T>",
      doc: "Rebuild from serialize() output; pass `compare` to keep a custom ordering.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"RangeMinimumQuery","version":1,"values":[3,1,4,1,5]}',
          description: "Serialized RangeMinimumQuery record.",
        },
      ],
      invoke: (args) => RangeMinimumQuery.deserialize<number>(args[0]),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Array + two blocks + argmin",
    note: "Real structure: the level rows are the live private `_levels` array, which stores INDICES (each cell is the leftmost minimum of that window). The two highlighted cells are the pair `query` combines; the returned index/value are the library's return value.",
    render(host, tree) {
      host.replaceChildren();
      const { values, levels } = internals(tree);
      const query = queryMemory.recall(tree);
      if (values.length === 0 || levels.length === 0) {
        renderCells(subHost(host), { rows: [], emptyLabel: "empty RMQ — build([...]) or run build()" });
        return;
      }

      const valueHost = subHost(host);
      renderCells(valueHost, {
        caption: `RMQ · ${values.length} values · ${describe(query)}`,
        rows: [
          {
            label: "value",
            cells: values.map((value, index) => ({
              text: trimNumber(value),
              tone:
                query !== undefined && index === query.index
                  ? ("hot" as const)
                  : query !== undefined && index >= query.lo && index < query.hi
                    ? ("good" as const)
                    : ("normal" as const),
              title: `index ${index}`,
            })),
          },
          {
            label: "query",
            cells: values.map((_value, index) => ({
              text: query !== undefined && index >= query.lo && index < query.hi ? "▮" : "",
              tone: query !== undefined && index >= query.lo && index < query.hi ? ("good" as const) : ("normal" as const),
            })),
          },
        ],
        colLabels: values.map((_value, index) => String(index)),
        minWidth: 520,
      });

      const levelHost = subHost(host);
      renderCells(levelHost, {
        caption:
          "levels of stored indices (row k = leftmost argmin of every window of length 2^k) · the two hot cells are read, then compared once",
        rows: levels.map((level, depth) => ({
          label: `2^${depth}`,
          cells: level.map((index, start) => ({
            text: String(index),
            tone:
              query !== undefined && depth === query.level && start === query.lo
                ? ("hot" as const)
                : query !== undefined && depth === query.level && start === query.right
                  ? ("hot" as const)
                  : depth === 0
                    ? ("normal" as const)
                    : ("dim" as const),
            title: `level ${depth}, window [${start}, ${start + 2 ** depth}) → argmin ${index}`,
          })),
        })),
        colLabels: values.map((_value, index) => String(index)),
        minWidth: 560,
      });

      const resultHost = subHost(host);
      renderCells(resultHost, {
        caption: query === undefined ? "no query yet" : "returned minimum: index, then value",
        rows: [
          {
            label: "result",
            cells:
              query === undefined
                ? []
                : [
                    { text: `index ${query.index}`, tone: "hot" as const },
                    { text: `value ${trimNumber(query.value)}`, tone: "hot" as const },
                    {
                      text: `level ${query.level} · blocks [${query.lo}, ${query.lo + 2 ** query.level}) ∪ [${query.right}, ${query.right + 2 ** query.level})`,
                    },
                  ],
          },
        ],
        minWidth: 460,
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    const { values, levels } = internals(tree);
    const query = queryMemory.recall(tree);
    return [
      { label: "length", value: String(tree.length) },
      { label: "levels", value: String(levels.length), hint: "⌊log2 n⌋ + 1" },
      { label: "static", value: "yes", hint: "no update(); rebuild is the only mutation" },
      { label: "tie rule", value: "leftmost minimum" },
      { label: "last query", value: describe(query), hint: query === undefined ? "no query yet" : `${query.index} → ${trimNumber(query.value)}` },
    ];
  },
});
