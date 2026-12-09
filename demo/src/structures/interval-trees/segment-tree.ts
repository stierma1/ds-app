/**
 * PHASE 6 — SegmentTree adapter (Part 17, id `segment-tree`).
 *
 * Draws the REAL binary tree: the flat `_tree` array is walked with the same heap layout the
 * library uses (`node`, `2*node`, `2*node+1`), so every rectangle is a stored aggregate with its
 * true `[l, r]` span. A query highlights the canonical nodes it actually decomposed into.
 */
import { SegmentTree } from "@ds/interval-trees/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import {
  createQueryMemory,
  formatValues,
  numberParam,
  parseNumberArray,
  seededNumbers,
  trimNumber,
  valuesParam,
} from "./shared.ts";
import { renderCells, renderTreeDiagram, subHost } from "./one-d.ts";
import type { TreeNodeSpec } from "./one-d.ts";

const SEED_COUNT = 12;
const SEED_MIN = 1;
const SEED_MAX = 20;

const OPTIONS = {
  combine: (a: number, b: number): number => a + b,
  identity: 0,
  apply: (aggregate: number, update: number, length: number): number => aggregate + update * length,
  compose: (previous: number, next: number): number => previous + next,
};

interface TreeView {
  _tree?: number[];
  _lazy?: Array<number | undefined>;
  _length?: number;
}

function internals(tree: SegmentTree<number>): { nodes: number[]; lazy: Array<number | undefined>; length: number } {
  const view = tree as unknown as TreeView;
  return {
    nodes: Array.isArray(view._tree) ? view._tree : [],
    lazy: Array.isArray(view._lazy) ? view._lazy : [],
    length: typeof view._length === "number" ? view._length : 0,
  };
}

function heightOf(length: number): number {
  if (length <= 0) return 0;
  return Math.ceil(Math.log2(length)) + 1;
}

/** Canonical nodes covering the half-open `[lo, hi)`, mirroring the library's query recursion. */
function canonicalNodes(length: number, lo: number, hi: number): number[] {
  const found: number[] = [];
  if (length <= 0) return found;
  const walk = (node: number, left: number, right: number): void => {
    if (lo <= left && right < hi) {
      found.push(node);
      return;
    }
    const mid = (left + right) >> 1;
    if (hi <= mid + 1) walk(node * 2, left, mid);
    else if (lo > mid) walk(node * 2 + 1, mid + 1, right);
    else {
      walk(node * 2, left, mid);
      walk(node * 2 + 1, mid + 1, right);
    }
  };
  walk(1, 0, length - 1);
  return found;
}

function treeNodes(length: number, nodes: readonly number[], highlighted: Set<number>): {
  specs: TreeNodeSpec[];
  edges: Array<[string, string]>;
} {
  const specs: TreeNodeSpec[] = [];
  const edges: Array<[string, string]> = [];
  if (length <= 0) return { specs, edges };
  const walk = (node: number, left: number, right: number): void => {
    const aggregate = nodes[node];
    if (aggregate === undefined) return;
    specs.push({
      key: String(node),
      x: ((left + right + 1) / 2) / length,
      depth: Math.floor(Math.log2(node)),
      label: `[${left},${right}]`,
      sub: trimNumber(aggregate),
      tone: highlighted.has(node) ? "hot" : "normal",
    });
    if (left === right) return;
    const mid = (left + right) >> 1;
    const leftChild = node * 2;
    const rightChild = leftChild + 1;
    walk(leftChild, left, mid);
    walk(rightChild, mid + 1, right);
    if (nodes[leftChild] !== undefined) edges.push([String(node), String(leftChild)]);
    if (nodes[rightChild] !== undefined) edges.push([String(node), String(rightChild)]);
  };
  walk(1, 0, length - 1);
  return { specs, edges };
}

type SegmentQuery =
  | { kind: "query"; lo: number; hi: number; value: number; nodes: number[] }
  | { kind: "update"; index: number; value: number }
  | { kind: "rangeUpdate"; lo: number; hi: number; delta: number };

const queryMemory = createQueryMemory<SegmentQuery>();

function describe(query: SegmentQuery | undefined): string {
  if (query === undefined) return "no query yet";
  switch (query.kind) {
    case "query":
      return `query([${query.lo}, ${query.hi})) → ${trimNumber(query.value)} · ${query.nodes.length} canonical node${query.nodes.length === 1 ? "" : "s"}`;
    case "update":
      return `update(${query.index}, ${trimNumber(query.value)})`;
    case "rangeUpdate":
      return `rangeUpdate([${query.lo}, ${query.hi}), +${trimNumber(query.delta)})`;
  }
}

const indexParam = numberParam("index", "integer", "Zero-based leaf index.", {
  defaultValue: "0",
  placeholder: "0",
});

const loParam = numberParam("lo", "integer", "Inclusive lower bound; ranges are half-open [lo, hi).", {
  defaultValue: "0",
  placeholder: "0",
});

const hiParam = numberParam("hi", "integer", "Exclusive upper bound.", {
  defaultValue: "4",
  placeholder: "6",
});

export const segmentTree = defineStructure<SegmentTree<number>>({
  meta: {
    id: "segment-tree",
    name: "SegmentTree",
    module: "interval-trees",
    phase: 6,
    family: "Aggregate segment tree (dynamic, lazy)",
    summary:
      "A binary tree over an array where each node caches the aggregate of its span, so any half-open range query folds O(log n) canonical nodes and a point update repairs one root path; lazy tags add O(log n) range updates. Best at range aggregates that are not invertible (min, max, gcd) or that need range updates.",
    useCases:
      "Default choice for range aggregates over a mutable array when the aggregate is not a simple sum: range min/max, gcd, or any associative combine with an identity, and for range updates (add to or assign over a whole range) via lazy propagation. It is also the workhorse inside sweep-line algorithms, e.g. maintaining covered length while computing the area of a union of rectangles. For plain prefix/range sums with point updates, a Fenwick tree is smaller and simpler; for a static array with an idempotent query (min, max, gcd), a sparse table answers in O(1) instead of O(log n). Choose the segment tree when you need updates and a non-invertible aggregate, or range updates of any kind.",
    complexity: [
      { operation: "build", bound: "O(n)", note: "one post-order pass over a 4n+4 array; no power-of-two pad" },
      { operation: "update (point)", bound: "O(log n)", note: "replaces one value; pushes pending lazy tags on the path" },
      { operation: "query(range)", bound: "O(log n)", note: "≤ 2 log n canonical nodes" },
      { operation: "rangeUpdate", bound: "O(log n)", note: "lazy apply/compose" },
      { operation: "size / isEmpty", bound: "O(1)" },
      { operation: "toArray", bound: "O(n)", note: "materialises leaves through pending lazy tags" },
      { operation: "serialize", bound: "O(n)", note: "logical leaves only; lazy state is not serialized" },
      { operation: "validate", bound: "O(n)" },
    ],
    caveats: [
      "Ranges are half-open `[lo, hi)`; `query(lo, lo)` returns the identity, not an error.",
      "The default aggregate is numeric addition (numbers only, TypeError otherwise); any other aggregate (min, max, gcd, matrix product) needs `combine` and `identity`.",
      "The default numeric tree supports rangeUpdate as range add. With a custom `combine`, rangeUpdate needs `apply` and `compose` too, otherwise it throws UnsupportedError; this demo supplies range-add callbacks.",
      "The node array is 4n+4 rather than a padded power of two, so the tree is a real binary tree but not a complete one — the drawing shows the actual shape.",
      "Lazy tags are not serialized: serialize()/deserialize() round-trips the logical leaf values, which is what a fresh tree should contain.",
    ],
    tags: ["segment tree", "range query", "aggregate", "lazy propagation", "range update", "rmq"],
  },

  factory: {
    create: (ctx) => {
      const values = seededNumbers(ctx.seed, SEED_COUNT, SEED_MIN, SEED_MAX);
      const tree = new SegmentTree<number>(OPTIONS);
      tree.build(values);
      const query = tree.query(2, 8);
      queryMemory.remember(tree, {
        kind: "query",
        lo: 2,
        hi: 8,
        value: query,
        nodes: canonicalNodes(values.length, 2, 8),
      });
      return tree;
    },
    initialState:
      "12 seeded values in [1, 20] summed into a segment tree (default addition aggregate, lazy add enabled), then query([2, 8)) so the first paint shows the canonical nodes it folded.",
  },

  methods: [
    {
      name: "build",
      signature: "build(values: Iterable<T>): void",
      doc: "Replace the contents with these leaf values and rebuild every node aggregate in O(n).",
      params: [valuesParam("values", "JSON number array; becomes the leaf order.")],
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
      signature: "update(index: number, value: T): void",
      doc: "Replace one leaf and repair the O(log n) ancestors, pushing pending lazy tags first.",
      params: [
        indexParam,
        numberParam("value", "number", "New value for the leaf.", { integer: false, placeholder: "7" }),
      ],
      invoke: (tree, args) => {
        const index = arg<number>(args, 0, "index");
        const value = arg<number>(args, 1, "value");
        const result = tree.update(index, value);
        queryMemory.remember(tree, { kind: "update", index, value });
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "query",
      signature: "query(lo: number, hi: number): T",
      doc: "Fold the aggregate over the half-open range [lo, hi); an empty range returns the identity.",
      params: [loParam, hiParam],
      invoke: (tree, args) => {
        const lo = arg<number>(args, 0, "lo");
        const hi = arg<number>(args, 1, "hi");
        const value = tree.query(lo, hi);
        queryMemory.remember(tree, {
          kind: "query",
          lo,
          hi,
          value,
          nodes: canonicalNodes(tree.size, lo, hi),
        });
        return value;
      },
      resultKind: "number",
    },
    {
      name: "rangeUpdate",
      signature: "rangeUpdate(lo: number, hi: number, value: T): void",
      doc: "Add `value` to every leaf in [lo, hi) using the lazy apply/compose callbacks supplied at construction.",
      params: [
        loParam,
        hiParam,
        numberParam("value", "number", "Delta applied to each leaf in the range.", { integer: false, placeholder: "5" }),
      ],
      invoke: (tree, args) => {
        const lo = arg<number>(args, 0, "lo");
        const hi = arg<number>(args, 1, "hi");
        const delta = arg<number>(args, 2, "value");
        const result = tree.rangeUpdate(lo, hi, delta);
        queryMemory.remember(tree, { kind: "rangeUpdate", lo, hi, delta });
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Number of leaves.",
      invoke: (tree) => tree.size,
      resultKind: "number",
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True when the tree has no leaves.",
      invoke: (tree) => tree.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Discard every value and pending lazy update.",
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
      doc: "Materialise the logical leaf values after every pending range update.",
      invoke: (tree) => tree.toArray(),
      resultKind: "list",
      formatResult: (value) => formatValues(value),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit a JSON record of the logical leaf values.",
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the size counter, every node aggregate and every lazy tag against a fresh fold.",
      invoke: (tree) => tree.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Iterate a snapshot of the logical leaf values.",
      invoke: (tree) => tree[Symbol.iterator](),
      resultKind: "iterator",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json: unknown, options?): SegmentTree<T>",
      doc: "Rebuild the tree from serialize() output; pass the same aggregate options to keep rangeUpdate runnable.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"SegmentTree","version":1,"values":[3,1,4,1,5]}',
          description: "Serialized SegmentTree record.",
        },
      ],
      invoke: (args) => SegmentTree.deserialize<number>(args[0], OPTIONS),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Real binary tree + canonical nodes",
    note: "Real structure: the node rectangles come from the live private `_tree` array with the library's heap layout and `[l, r]` spans, not from a reconstruction. Highlighted nodes are the canonical decomposition of the last query, computed with the library's own recursion; results are its return value.",
    render(host, tree) {
      host.replaceChildren();
      const { nodes, lazy, length } = internals(tree);
      const query = queryMemory.recall(tree);
      const highlighted = new Set(query !== undefined && query.kind === "query" ? query.nodes : []);
      const { specs, edges } = treeNodes(length, nodes, highlighted);
      const leaves = tree.toArray();
      const lazyCount = lazy.filter((tag) => tag !== undefined).length;

      const treeHost = subHost(host);
      renderTreeDiagram(treeHost, {
        caption:
          length === 0
            ? "segment tree · empty"
            : `segment tree · ${length} leaves · depth ${heightOf(length)} · ${describe(query)} · ${lazyCount} live lazy tag${lazyCount === 1 ? "" : "s"}`,
        nodes: specs,
        edges,
        nodeWidth: 64,
        levelHeight: 58,
        minWidth: 660,
        emptyLabel: "empty segment tree — build([...]) or run build()",
      });
      if (specs.length === 0) return;

      const arrayHost = subHost(host);
      renderCells(arrayHost, {
        caption: "logical leaves (after pending range updates) · highlighted indices are inside the last query range",
        rows: [
          {
            label: "value",
            cells: leaves.map((value, index) => ({
              text: trimNumber(value),
              tone:
                query !== undefined && query.kind === "query" && index >= query.lo && index < query.hi
                  ? ("good" as const)
                  : query !== undefined && query.kind === "update" && index === query.index
                    ? ("hot" as const)
                    : ("normal" as const),
            })),
          },
        ],
        colLabels: leaves.map((_unused, index) => String(index)),
        minWidth: 420,
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    const { nodes, lazy, length } = internals(tree);
    const query = queryMemory.recall(tree);
    return [
      { label: "size", value: String(tree.size) },
      { label: "depth", value: String(heightOf(length)), hint: "array-backed tree depth for these many leaves" },
      { label: "allocated nodes", value: String(Math.max(0, nodes.length - 4)), hint: "4n+4 flat array, minus the unused prefix" },
      { label: "lazy tags", value: String(lazy.filter((tag) => tag !== undefined).length) },
      { label: "last query", value: describe(query), hint: query === undefined ? "no query yet" : `${query.kind === "query" ? query.nodes.length : 0} canonical node(s) highlighted` },
    ];
  },
});
