/**
 * PHASE 7 — PQTree adapter.
 *
 * PQ-trees represent the family of permutations in which a sequence of subsets must each appear
 * consecutively. `reduce` is the algorithm: it rewrites the tree so every admissible order puts
 * the new subset in one block, or proves none exists (the tree becomes null). The drawing is the
 * REAL post-reduction tree: P-nodes (unordered children) are circles, Q-nodes (ordered children)
 * are rectangles, and the last requested subset is highlighted as far as it remains identifiable.
 */
import { PQTree, hasConsecutiveOnes, isIntervalGraph, testPlanarity } from "@ds/pq-trees/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { StaticMethodDescriptor } from "../../registry/types.ts";
import {
  buildGraph,
  columnsParam,
  constraintsOf,
  edgesParam,
  frontierOf,
  pqRootOf,
  pqStats,
  recallSubset,
  rememberSubset,
  renderPQTree,
  rowsParam,
  subsetParam,
  universeParam,
  verticesParam,
} from "./shared.ts";
import { renderEmpty } from "../../viz/index.ts";

const UNIVERSE = 9;

const spec = (value: unknown): string => {
  if (value === undefined) return "undefined";
  if (Array.isArray(value)) return `[${value.join(", ")}]`;
  if (typeof value === "boolean") return String(value);
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
};

const statics: StaticMethodDescriptor[] = [
  {
    name: "hasConsecutiveOnes",
    signature: "hasConsecutiveOnes(rows, columns): number[] | undefined",
    doc: "Order the columns so every row's ones are consecutive via repeated PQ reductions; undefined when no such order exists.",
    params: [rowsParam, columnsParam],
    invoke: (args) => {
      const raw = arg<unknown>(args, 0, "rows");
      if (!Array.isArray(raw)) throw new TypeError("rows must be an array of arrays");
      return hasConsecutiveOnes(
        raw.map((row, index) => {
          if (!Array.isArray(row)) throw new TypeError(`rows[${index}] must be an array of column indices`);
          return row as number[];
        }),
        arg<number>(args, 1, "columns"),
      );
    },
    formatResult: (value) =>
      value === undefined ? "no column order makes every row consecutive" : `column order: [${(value as number[]).join(", ")}]`,
  },
  {
    name: "isIntervalGraph",
    signature: "isIntervalGraph(graph): boolean",
    doc: "Interval graphs are exactly the graphs with a consecutive-ones ordering of their maximal cliques, so this runs the PQ reduction on the clique matrix.",
    params: [verticesParam, edgesParam],
    invoke: (args) => isIntervalGraph(buildGraph(arg<number>(args, 0, "vertices"), args[1])),
    resultKind: "boolean",
  },
  {
    name: "testPlanarity",
    signature: "testPlanarity(graph): PlanarityResult",
    doc: "Planarity test (PQ-tree based) on a real graph; reports the boolean, and the obstruction edges when non-planar.",
    params: [verticesParam, edgesParam],
    invoke: (args) => testPlanarity(buildGraph(arg<number>(args, 0, "vertices"), args[1])),
    formatResult: (value) => {
      const result = value as { planar: boolean; obstruction?: unknown[] };
      if (result.planar) return "planar (embedding computed)";
      return `not planar — obstruction with ${result.obstruction?.length ?? 0} edge(s)`;
    },
  },
];

export const pqTree = defineStructure<PQTree>({
  meta: {
    id: "pq-tree",
    name: "PQTree",
    module: "pq-trees",
    phase: 7,
    family: "Consecutive-ones / ordering constraint tree",
    summary:
      "Booth and Lueker's PQ-tree stores a family of permutations of n elements and supports one operation: restrict the family to orders in which a given subset is consecutive, in time linear in the subset's boundary size.",
    useCases:
      "PQ-trees are the canonical linear-time engine behind consecutive-ones testing (does a 0/1 matrix have a column order making every row a single run?), interval-graph recognition (which is the same question on the maximal-clique matrix), and planarity testing via the PC-tree/planarity reductions. They also appear in VLSI placement and sequencing—grouping gates or tasks so related items stay adjacent—and in assembling DNA contigs from adjacency constraints. The trade-off is against brute force: testing candidate orders costs O(n! · m) or, at best, a clever exponential search, while a PQ-tree reduces each constraint in O(n) amortized and answers the whole family at once. Once constraints change structurally (not just another subset), or when the family is a general partial order rather than consecutive-blocks, a PQ-tree does not apply; and a reduction is destructive, so the previous family must be re-built from the frontier if it is needed again.",
    complexity: [
      { operation: "reduce (add a consecutive-subset constraint)", bound: "O(n + |S|) amortized", note: "the linear-time Booth–Lueker reduction; returns false and nulls the tree on contradiction" },
      { operation: "frontier", bound: "O(n)", note: "one representative permutation" },
      { operation: "permutationCount", bound: "O(n) first call, O(1) after", note: "BigInt count of all represented permutations; reset by the next reduction" },
      { operation: "isNull / validate", bound: "O(1) / O(n)" },
      { operation: "build (constructor)", bound: "O(n)", note: "one P-node over n leaves, or P(fixedExtreme, P(others)) with fixedExtreme" },
    ],
    caveats: [
      "`reduce` is destructive: it rewrites the tree in place. The previous family is gone; rebuild from a saved frontier or keep a copy if you need to undo. There is no inverse operation.",
      "A failed reduction nulls the tree permanently (`isNull()` becomes true and later reductions return false); this demo shows that state instead of hiding it.",
      "Empty, singleton and universal subsets impose no constraint and return true without touching the tree.",
      "The BigInt permutation count can be enormous (n!); it is exact, not a float estimate.",
      "The page's highlight is computed on the post-reduction tree: leaves of the last requested subset are hot, and a node's badge `k/s` counts how many subset elements remain under it. The library does not expose the internal pertinent roots, so this is the closest honest view of the reduction.",
    ],
    tags: ["pq-tree", "consecutive ones", "interval graph", "planarity", "ordering", "booth lueker"],
  },
  factory: {
    create() {
      const tree = new PQTree(UNIVERSE);
      // Three feasible constraints establish a block structure {1,2,3,4}, {6,7}.
      for (const subset of [[2, 3, 4], [6, 7], [1, 2, 3]]) {
        tree.reduce(subset);
      }
      rememberSubset(tree, [6, 7]);
      return tree;
    },
    initialState:
      "9 elements reduced by three subsets — [2,3,4], [6,7], [1,2,3] — so the tree already contains P- and Q-nodes; the last subset [6,7] is highlighted.",
  },
  methods: [
    {
      name: "reduce",
      signature: "reduce(subset): boolean",
      doc: "Restrict the represented orders so `subset` is one consecutive block; false (and a null tree) when impossible.",
      params: [subsetParam],
      invoke: (tree, args) => {
        const raw = arg<unknown>(args, 0, "subset");
        if (!Array.isArray(raw)) throw new TypeError("subset must be an array of element indices");
        const subset = raw.map((element) => {
          if (typeof element !== "number" || !Number.isInteger(element)) throw new TypeError("subset elements must be integers");
          return element;
        });
        rememberSubset(tree, subset);
        return tree.reduce(subset);
      },
      resultKind: "boolean",
      mutates: true,
      note: "Destructive: the previous tree shape is replaced by the reduced one.",
    },
    {
      name: "frontier",
      signature: "frontier(): number[]",
      doc: "One currently permitted permutation (a leaf order of the real tree).",
      invoke: (tree) => tree.frontier(),
      resultKind: "list",
    },
    {
      name: "permutationCount",
      signature: "get permutationCount(): bigint",
      doc: "How many permutations the tree still represents.",
      invoke: (tree) => tree.permutationCount,
      resultKind: "string",
      formatResult: (value) => `${String(value)} permutations`,
    },
    { name: "universe", signature: "readonly universe: number", doc: "Number of elements.", invoke: (tree) => tree.universe, resultKind: "number" },
    { name: "kind", signature: "readonly kind: 'pq'", doc: "Tree kind (linear consecutiveness).", invoke: (tree) => tree.kind, resultKind: "string" },
    { name: "isNull", signature: "isNull(): boolean", doc: "True once a reduction proved no permutation remains.", invoke: (tree) => tree.isNull(), resultKind: "boolean" },
    { name: "validate", signature: "validate(): true | string", doc: "Check tree shape, element coverage and that every earlier constraint is still consecutive.", invoke: (tree) => tree.validate() },
  ],
  statics,
  visualizer: {
    view: "Real PQ tree: P circles, Q rectangles, reduction highlight",
    note: "Real tree from `_root`. After a successful reduce the tree has already been rewritten, so the hot leaves/badges show where the last subset ended up, not the pre-reduction pertinent roots (the library does not expose those).",
    render(host, tree) {
      const root = pqRootOf(tree);
      const subset = recallSubset(tree);
      const stats = pqStats(root);
      const constraints = constraintsOf(tree);
      if (root === null) {
        renderEmpty(
          host,
          tree.isNull()
            ? `NULL tree — some constraint is unsatisfiable (permutations left: 0). Costs: O(n) reduction, destructive.`
            : "empty PQ-tree",
        );
        return;
      }
      renderPQTree(host, root, {
        subset,
        nullTree: tree.isNull(),
        caption: `PQ-tree · ${tree.universe} elements · ${String(tree.permutationCount)} permutation(s) · ${stats.pNodes} P + ${stats.qNodes} Q nodes · height ${stats.height} · ${constraints.length} constraint(s) · last subset [${(subset ?? []).join(", ")}]`,
        frontier: frontierOf(root),
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },
  deriveState: (tree) => {
    const root = pqRootOf(tree);
    const stats = pqStats(root);
    const subset = recallSubset(tree);
    const constraints = constraintsOf(tree);
    return [
      { label: "universe", value: String(tree.universe) },
      { label: "permutations", value: String(tree.permutationCount), hint: "BigInt; 0 when the tree is null" },
      { label: "height", value: String(stats.height) },
      { label: "nodes", value: `${stats.nodes} (${stats.pNodes} P, ${stats.qNodes} Q, ${stats.leaves} leaves)` },
      { label: "tree collapsed", value: tree.isNull() ? "yes — no order remains" : "no" },
      { label: "constraints applied", value: String(constraints.length), hint: constraints.map((item) => `[${item.join(",")}]`).join(" ") },
      { label: "last subset", value: subset === undefined ? "—" : `[${subset.join(", ")}]` },
      { label: "frontier", value: `[${frontierOf(root).join(" ")}]` },
    ];
  },
});
