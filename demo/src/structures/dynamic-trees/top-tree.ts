/**
 * Top tree — the universal cluster interface.
 *
 * The library's `TopTree` reuses the preferred-path machinery: preferred paths are the compress
 * clusters and each node's hanging paths form its rake cluster. This page draws both: compress
 * clusters are boxes around preferred paths, rake clusters are labelled boxes on the node they hang
 * from, and dashed pointers are the path-parent links between them. A queried path highlights every
 * cluster it touches.
 */
import { TopTree } from "@ds/dynamic-trees/index.ts";
import type { StructureDefinition } from "../../registry/types.ts";
import { defineStructure } from "../../registry/types.ts";
import {
  buildTree,
  linkCutMethods,
  preferredEdgesOf,
  renderLinkCut,
  TREE_OPTIONS,
  type Tree,
} from "./link-cut-tree.ts";
import {
  appendFoot,
  appendGrid,
  appendLegend,
  appendTreeLog,
  clusterText,
  drawForest,
  eulerTourOf,
  forestFields,
  lastQuery,
  nodeLabelOf,
  readAux,
  readForest,
} from "./shared.ts";
import type { ClusterBox } from "./shared.ts";

function createTopTree(): Tree {
  return buildTree(() => new TopTree<number, number>(TREE_OPTIONS)).tree;
}

export const topTree: StructureDefinition<Tree> = defineStructure<Tree>({
  meta: {
    id: "top-tree",
    name: "TopTree",
    module: "dynamic-trees",
    phase: 7,
    family: "Cluster-based dynamic forest (compress + rake)",
    summary:
      "A dynamic forest exposing both path and subtree aggregates through rake and compress clusters, so one structure answers every O(log n) query a link-cut or Euler-tour tree can answer alone.",
    useCases:
      "Top trees are the general-purpose dynamic-tree structure: reach for them when a single application needs both path queries (bottleneck, sum, maximum) and subtree summaries while links and cuts continue, as in dynamic MST with subtree constraints, network flow maintenance and dynamic planarity or connectivity algorithms. They also fit compilers and databases that must aggregate over a changing hierarchy in both directions, and geometric or clustering applications that maintain a merge tree. The cluster abstraction is the selling point: any associative summary over a path, a subtree or a whole tree can be maintained by recombining rake and compress clusters along the boundary of each update. The trade-off is implementation weight and constants: a top tree is harder to implement and usually slower than a link-cut tree for pure path queries, and an Euler-tour tree is simpler for pure subtree queries. This build reuses preferred paths for compress clusters and virtual splays for rake clusters, which keeps the interface universal at link-cut-like constants.",
    complexity: [
      { operation: "makeNode / deleteNode", bound: "O(1)", note: "deleteNode requires an isolated node" },
      { operation: "link / cut", bound: "O(log n) amortized", note: "one compress/rake rebalance" },
      { operation: "pathAggregate / pathLength / pathUpdate", bound: "O(log n) amortized", note: "compress clusters" },
      { operation: "subtreeAggregate / subtreeSize / treeAggregate", bound: "O(log n) amortized", note: "rake clusters" },
      { operation: "lca / evert / reroot / connected", bound: "O(log n) amortized" },
      { operation: "set", bound: "O(log n) amortized" },
      { operation: "validate", bound: "O(n α(n))" },
    ],
    caveats: [
      "Subtree and tree aggregates combine nodes in an unspecified order, so they are meaningful for commutative monoids only.",
      "Bounds are amortized, not worst case, and the structure needs a rooted representation for path and LCA queries.",
      "In this build the cluster hierarchy is realised through preferred paths plus virtual splay trees; the drawing reads those internals rather than a separate cluster tree.",
      "Path aggregates are undefined when the endpoints are disconnected (RangeError).",
    ],
    tags: ["top tree", "clusters", "rake", "compress", "dynamic forest", "path and subtree"],
    state: "plain",
  },

  factory: {
    create: createTopTree,
    initialState:
      "7 nodes A–G in one tree. Preferred paths form the compress clusters (A–B and A–C after the seed), and each node's hanging paths are its rake cluster: E is raked at B, F and G at C. Query a path to highlight every cluster it touches.",
  },

  methods: linkCutMethods,

  visualizer: {
    view: "Compress + rake clusters",
    note: "Compress clusters are the real preferred-path splay groups; rake clusters are read from the auxiliary roots' path-parent pointers (`vRoot`/parent links on the live nodes). The cluster table lists both, and queried path nodes are highlighted together with the clusters containing them.",
    render(host, tree, ctx) {
      const forest = readForest(tree);
      const aux = readAux(tree);
      const query = lastQuery(tree);
      const queryNodes = new Set(query?.nodes ?? []);
      const preferred = preferredEdgesOf(tree, forest);
      const boxes: ClusterBox[] = [];
      if (aux !== undefined) {
        let index = 1;
        for (const [root, members] of [...aux.groups.entries()].sort((left, right) => left[0] - right[0])) {
          const touched = members.some((id) => queryNodes.has(id));
          boxes.push({
            nodes: members,
            label: `compress P${index}${touched ? " · queried" : ""}`,
            tone: touched ? "hot" : "normal",
          });
          index += 1;
        }
        for (const [owner, children] of aux.hanging) {
          boxes.push({
            nodes: [owner],
            label: `rake ×${children.length}`,
            tone: queryNodes.has(owner) ? "hot" : "dim",
            dashed: true,
          });
        }
      }

      drawForest(host, forest, {
        caption: `TopTree — ${aux?.groups.size ?? 0} compress clusters, ${aux?.pathParent.size ?? 0} rake hooks${query === undefined ? "" : ` · ${query.text}`}`,
        preferred,
        pathParent: aux?.pathParent,
        hotNodes: query?.nodes,
        boxes,
        dashNonPreferred: true,
        height: 340,
      });

      const rows: (string | number)[][] = [];
      if (aux !== undefined) {
        const groups = [...aux.groups.entries()].sort((left, right) => left[0] - right[0]);
        groups.forEach(([root, members], index) => {
          const sum = members.reduce((total, id) => total + Number(forest.values.get(id) ?? 0), 0);
          rows.push([
            `compress P${index + 1}`,
            members.map((id) => nodeLabelOf(tree, id)).join(" "),
            members.length,
            sum,
            aux.pathParent.get(root) === undefined ? "root of a tree" : `hook → ${nodeLabelOf(tree, aux.pathParent.get(root) as number)}`,
          ]);
        });
        for (const [owner, children] of [...aux.hanging.entries()].sort((left, right) => left[0] - right[0])) {
          rows.push([
            `rake at ${nodeLabelOf(tree, owner)}`,
            children.map((id) => nodeLabelOf(tree, id)).join(" "),
            children.length,
            children.reduce((total, id) => total + Number(forest.values.get(id) ?? 0), 0),
            "hanging preferred paths",
          ]);
        }
      }
      appendGrid(host, rows, {
        caption: "cluster table — compress clusters hold paths, rake clusters hold hanging paths",
        headers: ["cluster", "members (path roots)", "size", "value sum", "hook"],
        maxRows: 20,
      });

      const tour = eulerTourOf(forest);
      appendGrid(
        host,
        clusterText(aux ?? { nodes: new Map(), auxRootOf: new Map(), groups: new Map(), pathParent: new Map(), hanging: new Map() }, tree).map((text) => [text]),
        { caption: `tree linearisation (${tour.entries.length} Euler-tour entries)`, headers: ["preferred path"] },
      );

      appendLegend(host, [
        { label: "compress cluster (preferred path)", color: "#ffb454", shape: "square" },
        { label: "rake cluster", color: "#4cc2ff", shape: "dashed" },
        { label: "queried path", color: "#ffb454", shape: "dot" },
      ]);
      appendTreeLog(host, tree);
      appendFoot(
        host,
        "Both path and subtree aggregates are supported here, unlike the Euler-tour page. Cluster aggregates are O(log n) amortized and combine nodes in an unspecified order.",
      );
    },
  },

  deriveState(instance) {
    const forest = readForest(instance);
    const aux = readAux(instance);
    const tour = eulerTourOf(forest);
    return forestFields(instance, [
      { label: "compress clusters", value: String(aux?.groups.size ?? 0) },
      { label: "rake clusters", value: String(aux?.hanging.size ?? 0) },
      { label: "Euler-tour entries", value: String(tour.entries.length) },
    ]);
  },
});

/** Unused import guard: link-cut rendering is available for side-by-side comparisons. */
export { renderLinkCut };
