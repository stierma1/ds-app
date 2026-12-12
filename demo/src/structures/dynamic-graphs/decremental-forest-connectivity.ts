/**
 * Decremental (delete-only) connectivity — a spanning forest in an Euler-tour tree, with the
 * smaller side of each cut scanned for a replacement edge.
 *
 * This adapter reads the real maintained spanning forest (`_treeEdgeIds`) so the drawing shows the
 * actual tree edges, and it diffs the tree-edge set around a deletion to expose the replacement the
 * structure chose. The graph may only shrink after `seal()`.
 */
import { DecrementalForestConnectivity } from "@ds/dynamic-graphs/index.ts";
import type { Vertex } from "@ds/graphs/index.ts";
import type { StructureDefinition } from "../../registry/types.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import {
  appendFoot,
  appendForestLegend,
  appendGrid,
  appendOperationLog,
  applyUpdate,
  drawGraph,
  graphFields,
  lastOperation,
  readEdges,
  readModel,
  setText,
  spanningForestOf,
  type DynamicGraphLike,
  type ReadEdge,
} from "./shared.ts";

const VERTICES: readonly string[] = ["A", "B", "C", "D", "E", "F", "G"];
/**
 * Insertion order matters: it becomes the initial spanning forest. C–D is a tree edge and B–D is
 * the non-tree edge that replaces it, so deleting C–D keeps the graph connected.
 */
const SEED: readonly (readonly [string, string, number])[] = [
  ["A", "B", 4],
  ["B", "C", 1],
  ["C", "A", 2],
  ["C", "D", 5],
  ["B", "D", 7],
  ["D", "E", 2],
  ["D", "F", 2],
  ["F", "G", 3],
];

type Decremental = DecrementalForestConnectivity;

function seedGraph(): Decremental {
  const graph = new DecrementalForestConnectivity();
  for (const vertex of VERTICES) graph.addVertex(vertex);
  for (const [from, to, weight] of SEED) graph.addEdge(from, to, weight);
  graph.seal();
  return graph;
}

function treeIds(graph: object): Set<number> {
  const ids = (graph as unknown as { _treeEdgeIds?: Set<number> })._treeEdgeIds;
  return new Set(ids ?? []);
}

function forestOf(graph: object, edges: readonly ReadEdge[]): ReadEdge[] {
  const ids = treeIds(graph);
  return edges.filter((edge) => ids.has(edge.id));
}

export const decrementalForestConnectivity: StructureDefinition<Decremental> =
  defineStructure<Decremental>({
    meta: {
      id: "decremental-forest-connectivity",
      name: "DecrementalForestConnectivity",
      module: "dynamic-graphs",
      phase: 7,
      family: "Delete-only connectivity (spanning forest)",
      summary:
        "Connectivity for a graph that only loses edges: a spanning forest is maintained in an Euler-tour tree, and each tree-edge deletion scans the smaller side of the cut for a replacement.",
      useCases:
        "Decremental connectivity is the right model for network resilience analysis: a topology is captured once and then links fail one at a time, and the operator needs to know when a region becomes disconnected. It also fits failure simulation in reliability engineering and the contraction phase of offline dynamic-connectivity algorithms, where edges are removed in reverse. Because the structure starts from a complete forest, each deletion costs O(s) where s is the size of the smaller side of the cut, which is much better than rebuilding connectivity from scratch. The trade-off is that the graph can only shrink after sealing: there is no way to add an edge once the delete phase starts. Use DynamicConnectivity when links can come back, or IncrementalConnectivity when the graph only grows.",
      complexity: [
        { operation: "build (seed edges)", bound: "O(m log n) amortized", note: "before seal(), edges may arrive" },
        { operation: "seal", bound: "O(1)", note: "ends the build phase permanently" },
        { operation: "removeEdge (non-tree)", bound: "O(1)", note: "the forest is unchanged" },
        {
          operation: "removeEdge (tree edge)",
          bound: "O(s + log n)",
          note: "s = smaller side of the cut, scanned for the lightest replacement",
        },
        { operation: "connected", bound: "O(log n) amortized", note: "Euler-tour tree connectivity" },
        { operation: "componentSize", bound: "O(log n) amortized", note: "tree aggregate" },
        { operation: "addEdge after seal", bound: "unsupported", note: "throws UnsupportedError" },
        { operation: "validate", bound: "O(n + m)" },
      ],
      caveats: [
        "Delete-only: the first removeEdge seals the structure and every later addEdge throws UnsupportedError.",
        "A tree-edge deletion scans the smaller side of the cut, so one unlucky cut on a path graph can cost O(n).",
        "Replacement selection is by lightest weight, even though connectivity alone does not need weights.",
        "The maintained forest is internal; this page reads `_treeEdgeIds` for the drawing rather than guessing.",
      ],
      tags: ["decremental", "connectivity", "spanning forest", "euler-tour tree", "delete-only"],
      state: "plain",
    },

    factory: {
      create: seedGraph,
      initialState:
        "7 vertices, already sealed: A–B–C triangle joined to D–E–F–G through tree edge C–D, with B–D as the non-tree replacement. Delete C–D to watch the forest swap in B–D; delete B–D next and the graph splits.",
    },

    methods: [
      {
        name: "seal",
        signature: "seal(): void",
        doc: "Permanently end the build phase, after which only deletions are allowed.",
        invoke: (graph) =>
          applyUpdate(graph, () => graph.seal(), (result) => ({
            kind: "seal",
            text: "seal() → delete-only phase",
            nodes: [],
            edges: [],
          })),
        resultKind: "void",
        mutates: true,
      },
      {
        name: "sealed",
        signature: "get sealed: boolean",
        doc: "True once the build phase has ended.",
        invoke: (graph) => graph.sealed,
        resultKind: "boolean",
      },
      {
        name: "componentCount",
        signature: "get componentCount: number",
        doc: "Number of connected components in the maintained forest.",
        invoke: (graph) => graph.componentCount,
        resultKind: "number",
      },
      {
        name: "connected",
        signature: "connected(u: Vertex, v: Vertex): boolean",
        doc: "Connectivity query answered by the Euler-tour tree.",
        params: [
          { name: "u", type: "Vertex", required: true, kind: "string", default: "A" },
          { name: "v", type: "Vertex", required: true, kind: "string", default: "G" },
        ],
        invoke: (graph, args) => graph.connected(arg(args, 0, "u"), arg(args, 1, "v")),
        resultKind: "boolean",
      },
      {
        name: "componentSize",
        signature: "componentSize(v: Vertex): number",
        doc: "Number of vertices in v's component, from a tree aggregate.",
        params: [{ name: "v", type: "Vertex", required: true, kind: "string", default: "A" }],
        invoke: (graph, args) => graph.componentSize(arg(args, 0, "v")),
        resultKind: "number",
      },
      {
        name: "removeEdge",
        signature: "removeEdge(from: Vertex, to: Vertex): boolean",
        doc: "Delete an edge; a tree edge is replaced by the lightest crossing non-tree edge if one exists.",
        params: [
          { name: "from", type: "Vertex", required: true, kind: "string", default: "C" },
          { name: "to", type: "Vertex", required: true, kind: "string", default: "D" },
        ],
        invoke: (graph, args) => {
          const from = arg<string>(args, 0, "from");
          const to = arg<string>(args, 1, "to");
          const before = treeIds(graph);
          const known = readEdges(graph).find(
            (edge) =>
              (edge.from === from && edge.to === to) || (edge.from === to && edge.to === from),
          );
          const beforeCount = graph.componentCount;
          return applyUpdate(
            graph,
            () => graph.removeEdge(from, to),
            (removed) => {
              if (!removed) {
                return {
                  kind: "delete",
                  text: `delete ${from}–${to}: no such edge`,
                  nodes: [from, to],
                  edges: [],
                };
              }
              const after = treeIds(graph);
              const addedId = [...after].find((id) => !before.has(id));
              const replacement = readEdges(graph).find((edge) => edge.id === addedId);
              const freed = known !== undefined && before.has(known.id);
              const suffix =
                replacement !== undefined
                  ? ` → replacement ${replacement.from}–${replacement.to} (${replacement.weight})`
                  : freed
                    ? " → no crossing edge, component split"
                    : " → non-tree edge, forest unchanged";
              return {
                kind: "delete",
                text: `delete ${from}–${to}${known === undefined ? "" : ` (${known.weight})`} → ${beforeCount} → ${graph.componentCount} components${suffix}`,
                nodes: [from, to],
                edges:
                  replacement === undefined
                    ? []
                    : [{ from: replacement.from, to: replacement.to }],
              };
            },
          );
        },
        resultKind: "boolean",
        mutates: true,
      },
      {
        name: "addEdge",
        signature: "addEdge(from: Vertex, to: Vertex, weight?: number): boolean",
        doc: "Only legal before sealing; afterwards it throws UnsupportedError.",
        params: [
          { name: "from", type: "Vertex", required: true, kind: "string", default: "A" },
          { name: "to", type: "Vertex", required: true, kind: "string", default: "G" },
          { name: "weight", type: "number", required: false, kind: "number" },
        ],
        invoke: (graph, args) =>
          graph.addEdge(
            arg<string>(args, 0, "from"),
            arg<string>(args, 1, "to"),
            optArg<number>(args, 2),
          ),
        resultKind: "boolean",
        note: "Sealed from the factory, so this throws by design — it demonstrates the delete-only contract.",
      },
      {
        name: "hasVertex",
        signature: "hasVertex(vertex: Vertex): boolean",
        doc: "Membership test for a vertex handle.",
        params: [{ name: "vertex", type: "Vertex", required: true, kind: "string", default: "A" }],
        invoke: (graph, args) => graph.hasVertex(arg(args, 0, "vertex")),
        resultKind: "boolean",
      },
      {
        name: "hasEdge",
        signature: "hasEdge(from: Vertex, to: Vertex): boolean",
        doc: "True when a live edge joins the endpoints.",
        params: [
          { name: "from", type: "Vertex", required: true, kind: "string", default: "C" },
          { name: "to", type: "Vertex", required: true, kind: "string", default: "D" },
        ],
        invoke: (graph, args) => graph.hasEdge(arg(args, 0, "from"), arg(args, 1, "to")),
        resultKind: "boolean",
      },
      {
        name: "degree",
        signature: "degree(vertex: Vertex): number",
        doc: "Number of incident live edges.",
        params: [{ name: "vertex", type: "Vertex", required: true, kind: "string", default: "C" }],
        invoke: (graph, args) => graph.degree(arg(args, 0, "vertex")),
        resultKind: "number",
      },
      {
        name: "vertices",
        signature: "vertices(): IterableIterator<Vertex>",
        doc: "Snapshot of every vertex.",
        invoke: (graph) => graph.vertices(),
        resultKind: "iterator",
      },
      {
        name: "edges",
        signature: "edges(): IterableIterator<Edge>",
        doc: "Snapshot of every live edge.",
        invoke: (graph) => graph.edges(),
        resultKind: "iterator",
      },
      {
        name: "neighbors",
        signature: "neighbors(vertex: Vertex): IterableIterator<Vertex>",
        doc: "Neighbours of a vertex.",
        params: [{ name: "vertex", type: "Vertex", required: true, kind: "string", default: "D" }],
        invoke: (graph, args) => graph.neighbors(arg(args, 0, "vertex")),
        resultKind: "iterator",
      },
      {
        name: "incidentEdges",
        signature: "incidentEdges(vertex: Vertex): IterableIterator<Edge>",
        doc: "Live edges incident to a vertex.",
        params: [{ name: "vertex", type: "Vertex", required: true, kind: "string", default: "D" }],
        invoke: (graph, args) => graph.incidentEdges(arg(args, 0, "vertex")),
        resultKind: "iterator",
      },
      {
        name: "order",
        signature: "get order: number",
        doc: "Live vertex count.",
        invoke: (graph) => graph.order,
        resultKind: "number",
      },
      {
        name: "size",
        signature: "get size: number",
        doc: "Live edge count.",
        invoke: (graph) => graph.size,
        resultKind: "number",
      },
      {
        name: "validate",
        signature: "validate(): true | string",
        doc: "Checks the graph and the spanning forest against a fresh union-find.",
        invoke: (graph) => graph.validate(),
        resultKind: "auto",
      },
    ],

    visualizer: {
      view: "Maintained spanning forest + cut components",
      note: "Forest edges are read from the structure's internal `_treeEdgeIds`; all other edges are the non-tree candidates it scans on a deletion.",
      render(host, graph, ctx) {
        const model = readModel(graph as DynamicGraphLike);
        const forest = forestOf(graph, model.edges);
        const last = lastOperation(graph);
        const [from, to] = [last?.nodes[0], last?.nodes[1]];
        const componentOf = (vertex: Vertex | undefined): Vertex[] =>
          vertex === undefined
            ? []
            : (model.components.groups[model.components.index.get(vertex) ?? -1] ?? []);
        const hot = componentOf(from);
        const good = componentOf(to);
        const affected = new Set([...hot, ...good]);
        const dim = model.vertices.filter((vertex) => !affected.has(vertex));

        drawGraph(host, model, {
          seed: ctx.seed,
          caption: `DecrementalForestConnectivity — ${graph.componentCount} components, ${forest.length}/${model.edges.length} edges are in the maintained forest`,
          forest,
          hotEdges: last?.edges,
          hotVertices: hot,
          goodVertices: good,
          dimVertices: dim,
          dashNonForest: true,
          showWeights: true,
        });

        const rows = model.components.groups.map((group, index) => [
          `C${index + 1}`,
          group.length,
          setText(group),
        ]);
        appendGrid(host, rows, {
          caption: "components after the last cut (hot = from's side, green = to's side)",
          headers: ["component", "size", "vertices"],
          highlightRows: from === undefined ? [] : [model.components.index.get(from) ?? 0],
        });
        appendForestLegend(host, {
          forest: "maintained tree edges (Euler-tour forest)",
          other: "non-tree edge (replacement candidate)",
        });
        appendOperationLog(host, graph);
        appendFoot(
          host,
          forest.length === model.vertices.length - graph.componentCount
            ? `Spanning-forest invariant holds: ${forest.length} tree edges over ${model.vertices.length} vertices with ${graph.componentCount} components.`
            : "Spanning-forest edge count differs from n − components — check the operation log.",
        );
      },
    },

    deriveState(instance) {
      const model = readModel(instance as DynamicGraphLike);
      const forest = forestOf(instance, model.edges);
      return graphFields(instance as DynamicGraphLike, model, [
        { label: "sealed", value: String(instance.sealed) },
        { label: "spanning-forest edges", value: String(forest.length), hint: "real `_treeEdgeIds`" },
        { label: "non-tree edges", value: String(model.edges.length - forest.length) },
        { label: "component sizes", value: model.components.groups.map((group) => group.length).join(" / ") },
      ]);
    },
  });

/** Exported for the Node harness: a fresh sealed instance. */
export { seedGraph as createDecremental, spanningForestOf };
