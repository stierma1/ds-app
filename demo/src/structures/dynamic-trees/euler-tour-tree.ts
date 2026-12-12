/**
 * Euler-tour tree — the subtree-oriented dynamic forest.
 *
 * The library's `EulerTourTree` is implemented over the same preferred-path splay machinery as the
 * link-cut tree (it is an LCT subclass), not over a literal Euler-tour treap. This page is honest
 * about that: it draws a logical DFS Euler tour of the represented forest, shows that a subtree is a
 * contiguous range of that tour, and states in `note` that the sequence is the logical
 * linearisation, not the class's internal storage.
 */
import { EulerTourTree } from "@ds/dynamic-trees/index.ts";
import type { MethodDescriptor, StructureDefinition } from "../../registry/types.ts";
import { defineStructure } from "../../registry/types.ts";
import { renderSequence } from "../../viz/index.ts";
import {
  buildTree,
  createLinkCutTree,
  linkCutMethods,
  preferredEdgesOf,
  renderLinkCut,
  TREE_OPTIONS,
  treePathNodes,
  type Tree,
} from "./link-cut-tree.ts";
import {
  appendFoot,
  appendGrid,
  appendLegend,
  appendTreeLog,
  drawForest,
  eulerTourOf,
  forestFields,
  lastQuery,
  nodeLabel,
  readForest,
  rememberQuery,
  type ForestInternals,
} from "./shared.ts";

const PATH_UNSUPPORTED = new Set(["lca", "pathAggregate", "pathUpdate", "pathLength"]);

const methods: readonly MethodDescriptor<Tree>[] = linkCutMethods.map((method) => {
  if (!PATH_UNSUPPORTED.has(method.name)) return method;
  return {
    ...method,
    doc: `${method.doc} EulerTourTree throws UnsupportedError for path queries.`,
    note: "This override throws UnsupportedError by design: an Euler-tour tree maintains subtrees, not root-to-node paths.",
    resultKind: "auto" as const,
  };
});

function createEulerTourTree(): Tree {
  return buildTree(() => new EulerTourTree<number, number>(TREE_OPTIONS)).tree;
}

export const eulerTourTree: StructureDefinition<Tree> = defineStructure<Tree>({
  meta: {
    id: "euler-tour-tree",
    name: "EulerTourTree",
    module: "dynamic-trees",
    phase: 7,
    family: "Subtree-oriented dynamic forest (Euler tour)",
    summary:
      "A dynamic forest that maintains subtree and tree aggregates under link and cut, linearising each tree with an Euler tour so a subtree becomes a contiguous sequence range.",
    useCases:
      "Euler-tour trees are the right tool when the question is about subtrees rather than paths: compilers and dataflow analyses that summarise a dynamically changing syntax or dominance tree, databases and document stores that aggregate over a subtree of a hierarchy, and network tools that track the size or cost of every region below a node. They also appear in dynamic connectivity implementations, where a spanning forest stored as Euler tours answers component-size queries in logarithmic time, and in version-control systems that need subtree summaries of a commit graph. The key structural fact is that a rooted subtree occupies one contiguous interval of the Euler tour, so subtree updates and queries become interval operations. The trade-off against a link-cut tree is interface, not asymptotics: an Euler-tour tree exposes reroot/subtree aggregates but cannot answer path aggregates or LCA, which the library enforces by throwing UnsupportedError. A top tree supports both, at the cost of a much heavier cluster structure.",
    complexity: [
      { operation: "makeNode / deleteNode", bound: "O(1)", note: "deleteNode requires an isolated node" },
      { operation: "link / cut", bound: "O(log n) amortized" },
      { operation: "connected / findRoot / parent", bound: "O(log n) amortized" },
      { operation: "reroot / evert", bound: "O(log n) amortized" },
      { operation: "subtreeAggregate / subtreeSize", bound: "O(log n) amortized", note: "the Euler-tour interval" },
      { operation: "treeAggregate", bound: "O(log n) amortized" },
      { operation: "pathAggregate / pathLength / pathUpdate / lca", bound: "unsupported", note: "throws UnsupportedError" },
      { operation: "set", bound: "O(log n) amortized" },
      { operation: "validate", bound: "O(n α(n))" },
    ],
    caveats: [
      "This implementation is not a treap over an Euler tour: it reuses the link-cut preferred-path splays, so bounds are O(log n) amortized and the `seed` option is ignored.",
      "Path queries and LCA are impossible through this interface; the overrides throw UnsupportedError.",
      "Subtree orientation follows the current root; an `evert` changes which nodes count as descendants.",
      "The drawn Euler tour is a logical DFS linearisation of the represented forest, reconstructed from adjacency, not the class's physical storage.",
    ],
    tags: ["euler tour", "dynamic forest", "subtree aggregate", "link-cut", "reroot"],
    state: "plain",
  },

  factory: {
    create: createEulerTourTree,
    initialState:
      "7 nodes A–G in one rooted tree: A with B, C; B with D, E; C with F, G. The Euler tour is A B D B E B A C F C G C A, so subtree(B) is the contiguous range covering B, D, E.",
  },

  methods,

  visualizer: {
    view: "Euler tour + subtree range",
    note: "The class is implemented over preferred-path splays rather than an Euler-tour treap, so the tour drawn here is the logical DFS linearisation of the represented forest (reconstructed from the live adjacency). The bold subtree range is the interval a real Euler-tour tree would store.",
    render(host, tree, ctx) {
      const forest: ForestInternals = readForest(tree);
      const tour = eulerTourOf(forest);
      const query = lastQuery(tree);
      const queried = query?.nodes[0];
      const range = queried === undefined ? undefined : tour.range.get(queried);
      const inRange = new Set<number>();
      if (range !== undefined) {
        for (let index = range[0]; index <= range[1]; index += 1) {
          const entry = tour.entries[index];
          if (entry !== undefined) inRange.add(entry.node);
        }
      }
      drawForest(host, forest, {
        caption:
          range === undefined
            ? `EulerTourTree — ${tour.entries.length} tour entries over ${forest.values.size} nodes`
            : `EulerTourTree — subtree(${nodeLabel(queried as number)}) is tour positions ${range[0]}–${range[1]} (${range[1] - range[0] + 1} entries)`,
        preferred: preferredEdgesOf(tree, forest),
        hotNodes: [...inRange],
        dashNonPreferred: true,
        height: 320,
      });

      const cells = tour.entries.map((entry, index) => ({
        label: nodeLabel(entry.node),
        sub: entry.kind,
        tone: range !== undefined && index >= range[0] && index <= range[1] ? ("hot" as const) : ("normal" as const),
      }));
      const box = host.ownerDocument.createElement("div");
      host.append(box);
      renderSequence(box, cells, {
        caption: "Euler tour (entry/exit records); a rooted subtree is one contiguous range",
        indices: true,
        maxCells: 40,
      });

      const rangeRows = [...tour.range.entries()]
        .sort((left, right) => left[0] - right[0])
        .map(([id, interval]) => [
          nodeLabel(id),
          interval[0],
          interval[1],
          interval[1] - interval[0] + 1,
        ]);
      appendGrid(host, rangeRows, {
        caption: "subtree ranges (contiguous in the tour)",
        headers: ["node", "first", "last", "entries"],
        highlightRows: queried === undefined ? [] : rangeRows.map((row, index) => (row[0] === nodeLabel(queried) ? index : -1)).filter((index) => index >= 0),
      });

      appendLegend(host, [
        { label: "contiguous subtree range", color: "#ffb454", shape: "square" },
        { label: "non-preferred / path-parent edge", color: "#4cc2ff", shape: "dashed" },
      ]);
      appendTreeLog(host, tree);
      appendFoot(
        host,
        "Path queries (lca, pathAggregate, pathLength, pathUpdate) throw UnsupportedError on this structure — run one to see the contract.",
      );
    },
  },

  deriveState(instance) {
    const forest = readForest(instance);
    const tour = eulerTourOf(forest);
    return forestFields(instance, [
      { label: "Euler tour length", value: `${tour.entries.length} entries`, hint: "2n − components" },
      { label: "subtree ranges", value: String(tour.range.size) },
    ]);
  },
});

/** Export for the Node harness; the ETT page reuses the link-cut method surface. */
export { createEulerTourTree, treePathNodes, createLinkCutTree };
