/**
 * PHASE 7 — PCTree adapter.
 *
 * The circular analogue of the PQ-tree: a subset is admissible when its elements form one
 * circular arc. The library represents a circular order by one PQ-tree per cut, so the page
 * draws two real things — the representative circular order (from `frontier()`) and the real
 * PQ-tree for cut 0 (from `_trees[0]`). Reducing a subset shrinks both.
 */
import { PCTree } from "@ds/pq-trees/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import {
  constraintsOf,
  frontierOf,
  pcRootsOf,
  pqStats,
  recallSubset,
  rememberSubset,
  renderPCCircle,
  renderPQTree,
  subsetParam,
} from "./shared.ts";
import { renderEmpty } from "../../viz/index.ts";

const UNIVERSE = 8;

export const pcTree = defineStructure<PCTree>({
  meta: {
    id: "pc-tree",
    name: "PCTree",
    module: "pq-trees",
    phase: 7,
    family: "Circular ordering constraint tree",
    summary:
      "The PC-tree is the circular version of the PQ-tree: its admissible orders are circular permutations, so a subset is a constraint only when it forms one circular arc, and a single cut converts the problem into an ordinary PQ reduction.",
    useCases:
      "PC-trees handle circular consecutiveness: rotating schedules where a crew's shifts must be adjacent around the clock, ring topologies in network design, DNA contigs whose ends join into a cycle, and circular VLSI placement. They are also the representation used by modern linear-time planarity testers (the PC-tree planarity algorithm maintains circular vertex orders around faces). The trade-off is against a PQ-tree: a PQ-tree is enough when the order has a definite start and end and is cheaper to reason about, while a PC-tree must break the circle per cut (one PQ-tree each) and pays for that with more state; using a PC-tree for linear data over-accepts orders that wrap around, which is wrong for interval graphs but right for rotations.",
    complexity: [
      { operation: "reduce (circular subset)", bound: "O(n) per cut, O(n²) for the whole PC representation", note: "the library keeps one PQ-tree per cut and reduces each; the union is the circular family" },
      { operation: "frontier", bound: "O(n)", note: "one representative circular order" },
      { operation: "permutationCount", bound: "O(n) first call, O(1) after", note: "sums the per-cut PQ counts; each circular order is counted once per cut" },
      { operation: "isNull / validate", bound: "O(1) / O(n)" },
      { operation: "build", bound: "O(n²)", note: "one PQ-tree of n−1 elements per cut" },
    ],
    caveats: [
      "Circularity changes the semantics: a set that is split into two runs at the chosen cut is still admissible if it forms one arc around the circle. Do not use a PC-tree where linear consecutiveness is required.",
      "The implementation keeps n PQ-trees, so memory is Θ(n²) and a reduction costs O(n) per cut — the price of the simple per-cut encoding.",
      "`reduce` is destructive to every cut's tree; there is no undo, and a contradiction nulls the whole PC-tree.",
      "Only the cut-0 PQ-tree is drawn; the other n−1 trees are real but omitted for legibility (the caption reports how many cuts remain).",
      "The circular diagram is the representative frontier, not all represented circular orders.",
    ],
    tags: ["pc-tree", "pq-tree", "circular order", "consecutive ones", "planarity", "rotation"],
  },
  factory: {
    create() {
      const tree = new PCTree(UNIVERSE);
      for (const subset of [[2, 3, 4], [6, 7]]) {
        tree.reduce(subset);
      }
      rememberSubset(tree, [6, 7]);
      return tree;
    },
    initialState:
      "8 elements in a circular order, reduced by [2,3,4] and [6,7]; the circle shows the representative order with the last subset highlighted, and the cut-0 PQ-tree is drawn below it.",
  },
  methods: [
    {
      name: "reduce",
      signature: "reduce(subset): boolean",
      doc: "Restrict the circular orders so `subset` is one arc; false when no circular order remains.",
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
    },
    {
      name: "frontier",
      signature: "frontier(): number[]",
      doc: "One currently permitted circular order, starting at the cut-0 element.",
      invoke: (tree) => tree.frontier(),
      resultKind: "list",
    },
    {
      name: "permutationCount",
      signature: "get permutationCount(): bigint",
      doc: "Number of circular orders still represented (summed over the per-cut PQ-trees).",
      invoke: (tree) => tree.permutationCount,
      resultKind: "string",
      formatResult: (value) => `${String(value)} circular order(s)`,
    },
    { name: "universe", signature: "readonly universe: number", doc: "Number of elements on the circle.", invoke: (tree) => tree.universe, resultKind: "number" },
    { name: "kind", signature: "readonly kind: 'pc'", doc: "Tree kind (circular consecutiveness).", invoke: (tree) => tree.kind, resultKind: "string" },
    { name: "isNull", signature: "isNull(): boolean", doc: "True once a reduction proved no circular order remains.", invoke: (tree) => tree.isNull(), resultKind: "boolean" },
    { name: "validate", signature: "validate(): true | string", doc: "Check every cut's PQ-tree and all earlier circular constraints.", invoke: (tree) => tree.validate() },
  ],
  statics: [],
  visualizer: {
    view: "Circular order + real cut-0 PQ-tree",
    note: "Real internals: the ring is the library's representative frontier, and the tree below is `_trees[0]` — one of the n per-cut PQ-trees the PC-tree maintains. The other cuts are real but not drawn.",
    render(host, tree) {
      const roots = pcRootsOf(tree);
      const order = tree.frontier();
      const subset = recallSubset(tree);
      host.replaceChildren();
      if (order.length === 0 || roots.length === 0 || tree.isNull()) {
        renderEmpty(host, "PC-tree is NULL — no circular order remains after the last reduction");
        return;
      }
      const top = document.createElement("div");
      const bottom = document.createElement("div");
      host.append(top, bottom);
      renderPCCircle(
        top,
        order,
        subset ?? [],
        `PC-tree · ${tree.universe} elements on the circle · ${String(tree.permutationCount)} circular order(s) · last subset [${(subset ?? []).join(", ")}]`,
      );
      const root = roots[0] ?? null;
      const stats = pqStats(root);
      if (root === null) {
        renderEmpty(bottom, "cut-0 tree is null");
        return;
      }
      renderPQTree(bottom, root, {
        subset,
        nullTree: tree.isNull(),
        caption: `cut-0 PQ-tree (of ${roots.length} non-null cuts) · ${stats.pNodes} P + ${stats.qNodes} Q nodes · height ${stats.height} · frontier [${frontierOf(root).join(" ")}]`,
        frontier: frontierOf(root),
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },
  deriveState: (tree) => {
    const roots = pcRootsOf(tree);
    const root = roots[0] ?? null;
    const stats = pqStats(root);
    const constraints = constraintsOf(tree);
    const subset = recallSubset(tree);
    return [
      { label: "universe", value: String(tree.universe) },
      { label: "circular orders", value: String(tree.permutationCount), hint: "BigInt sum over the per-cut PQ-trees" },
      { label: "non-null cuts", value: `${roots.length} of ${tree.universe}`, hint: "one PQ-tree per cut of the circle" },
      { label: "cut-0 nodes", value: `${stats.nodes} (${stats.pNodes} P, ${stats.qNodes} Q)`, hint: `height ${stats.height}` },
      { label: "tree collapsed", value: tree.isNull() ? "yes — no circular order remains" : "no" },
      { label: "constraints applied", value: String(constraints.length), hint: constraints.map((item) => `[${item.join(",")}]`).join(" ") },
      { label: "last subset", value: subset === undefined ? "—" : `[${subset.join(", ")}]` },
      { label: "frontier", value: `[${tree.frontier().join(" ")}]` },
    ];
  },
});
