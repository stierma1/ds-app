/**
 * CSR — immutable compressed sparse row graph, built with `CSR.from(graph)`.
 *
 * Seeded with the directed dependency graph so topological order, Dijkstra, SCC and
 * max flow run on the cheapest input the library has; the three parallel arrays are
 * the teaching point.
 */
import { AdjacencyList, CSR } from "@ds/graphs/index.ts";
import type { Graph, Vertex } from "@ds/graphs/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { disposeGraph, htmlEl, renderGrid } from "../../viz/index.ts";
import { algorithmMethods, generatorStatics } from "./algorithms.ts";
import { describeGraph, graphCoreMethods } from "./core.ts";
import {
  DEMO_VERTICES,
  DIRECTED_SEED,
  UNDIRECTED_SEED,
  graphSnapshot,
  makeLiveable,
  renderGraphPanel,
  seedGraph,
  v,
} from "./shared.ts";

const SHOWN_SLOTS = 64;

interface CsrArrays {
  vertices: Vertex[];
  offsets: number[];
  targets: number[];
  weights: number[];
  slots: number;
}

/**
 * Reconstruct the out-CSR arrays through the public contract. `CSR` keeps its
 * Int32Arrays private, but the layout is fully determined by the vertex order and
 * the edge set, and rows are sorted by target index — the same invariant `CSR.from`
 * builds, so the tables show the real shape (not private state).
 */
function csrArrays(graph: Graph): CsrArrays {
  const vertices = [...graph.vertices()];
  const index = new Map(vertices.map((vertex, position) => [vertex, position] as const));
  const counts = new Array<number>(vertices.length).fill(0);
  const entries: Array<{ from: number; to: number; weight: number }> = [];
  for (const edge of graph.edges()) {
    const from = index.get(edge.from);
    const to = index.get(edge.to);
    if (from === undefined || to === undefined) continue;
    entries.push({ from, to, weight: edge.weight });
    counts[from] += 1;
    if (!graph.directed && from !== to) {
      entries.push({ from: to, to: from, weight: edge.weight });
      counts[to] += 1;
    }
  }
  const offsets = [0];
  for (const count of counts) offsets.push(offsets[offsets.length - 1] + count);
  entries.sort((a, b) => a.from - b.from || a.to - b.to);
  return {
    vertices,
    offsets,
    targets: entries.map((entry) => entry.to),
    weights: entries.map((entry) => entry.weight),
    slots: entries.length,
  };
}

/** Render one parallel array as a single-row grid, capped by slot count. */
function arrayGrid(
  host: HTMLElement,
  caption: string,
  values: readonly number[],
  headers: readonly string[],
): void {
  if (values.length === 0) {
    host.append(htmlEl("div", { className: "viz-caption", text: `${caption}: empty` }));
    return;
  }
  const shown = values.slice(0, SHOWN_SLOTS);
  const hidden = values.length - shown.length;
  renderGrid(host, [shown], {
    caption:
      hidden > 0
        ? `${caption} — first ${shown.length} of ${values.length} slots (${hidden} not shown)`
        : caption,
    headers: headers.slice(0, SHOWN_SLOTS),
    maxRows: 1,
  });
}

export const csr = defineStructure<CSR>({
  meta: {
    id: "csr",
    name: "CSR",
    module: "graphs",
    phase: 1,
    state: "plain",
    family: "Compressed sparse row (immutable)",
    summary:
      "Immutable compressed sparse row graph: contiguous Int32Arrays of offsets and targets plus shared Edge references, built once with CSR.from(graph) for the smallest memory and the fastest algorithm input.",
    useCases:
      "CSR is the representation you switch to after the graph stops changing: routing tables baked from an OSM extract, a dependency graph snapshotted at build time, a social graph loaded once and queried for weeks. Because each vertex's neighbours are one contiguous slice, traversal is cache-friendly and degree is an O(1) offset subtraction; edges() is a plain array copy with no dedupe pass, which makes CSR the cheapest input to bfs, Dijkstra, PageRank-style sweeps and every other whole-graph algorithm in this module. It is typically 3–5× smaller than an adjacency list and orders of magnitude smaller than a dense matrix on a sparse graph, which is what makes memory-mapped and out-of-core graph analytics practical. The price is immutability: every addVertex/addEdge/removeEdge throws UnsupportedError, so an update means mutating a source graph and rebuilding with CSR.from in O(V+E). Membership tests are O(log deg) binary searches (rows are sorted) rather than O(1), and neighbours() yields vertex-index order, not edge-insertion order — so it is a read-optimised index, not a working graph.",
    complexity: [
      { operation: "CSR.from(graph)", bound: "O(V+E)", note: "two-pass counting build, plus the source's vertices()/edges() cost" },
      { operation: "addVertex / removeVertex / addEdge / removeEdge", bound: "throws", note: "UnsupportedError — immutable by design" },
      { operation: "hasEdge / getEdge", bound: "O(log deg)", note: "binary search over a sorted contiguous row" },
      { operation: "neighbors / incidentEdges", bound: "O(deg)", note: "one slice walk, no pointer chasing" },
      { operation: "degree / inDegree / outDegree", bound: "O(1)", note: "offset subtraction" },
      { operation: "vertices / edges", bound: "O(V) / O(E)", note: "cheapest edges() of the four (no dedupe)" },
      { operation: "memory", bound: "O(V+E)", note: "4 bytes per adjacency slot + one Edge reference" },
      { operation: "bfs / dfs", bound: "O(V+E)", note: "lowest constant of the four representations" },
      { operation: "dijkstra / aStar", bound: "O((V+E) log V)" },
      { operation: "floydWarshall", bound: "O(V³) time, O(V²) space" },
      { operation: "minimumSpanningTree", bound: "O(E log V)" },
      { operation: "transpose / clone", bound: "O(V+E)", note: "rebuilds the arrays" },
    ],
    caveats: [
      "Immutable: addVertex, removeVertex, addEdge and removeEdge always throw UnsupportedError. Rebuild with CSR.from(sourceGraph) — those four buttons are disabled here on purpose.",
      "No public constructor: use CSR.from(graph) or CSR.deserialize(json).",
      "rows are sorted by target index, so neighbors() yields vertex-index order rather than edge-insertion order — hasEdge relies on that invariant.",
      "Vertex and edge `data` payloads are not retained by the array build (serialize() drops vertex data), so CSR is for topology and weights, not metadata storage.",
      "This seeded instance is DIRECTED; the lowlink algorithms (bridges, articulationPoints, biconnectedComponents) and minimumSpanningTree need an undirected source graph before you rebuild the CSR.",
      "twoSat takes clauses as JSON pairs of 1-based literals, e.g. [[1, 2], [-1, 3]]; negative literals are negated and 0 is rejected.",
      "DFS, topological sort, SCC and the lowlink passes are iterative, so a million-vertex chain cannot overflow the call stack — the textbook recursive versions can.",
    ],
    tags: ["graph", "csr", "compressed sparse row", "immutable", "cache friendly", "analytics"],
  },

  factory: {
    create: () => {
      const source = new AdjacencyList(true);
      seedGraph(source, DEMO_VERTICES, DIRECTED_SEED);
      return CSR.from(source);
    },
    initialState:
      "CSR built once from the directed 8-vertex dependency graph (12 arcs, cost = weight). Mutations are impossible by design — rebuild from a source graph or a generator.",
  },

  methods: [
    ...graphCoreMethods<CSR>({
      immutableNote:
        "CSR is immutable: this call throws UnsupportedError. Rebuild with CSR.from(graph) or a generator in Statics.",
    }),
    ...algorithmMethods<CSR>(),
  ],

  statics: [
    {
      name: "from",
      signature: "static from(graph: Graph): CSR",
      doc: "Build a CSR index from any Graph in O(V+E). Edge objects are shared with the source.",
      params: [
        {
          name: "source",
          type: "Graph",
          required: true,
          kind: "enum",
          default: "seeded directed graph",
          choices: [
            { label: "directed seeded graph (default)", value: "directed" },
            { label: "undirected seeded graph", value: "undirected" },
          ],
          description: "Which seeded graph to index; both are 8 vertices with weights.",
        },
      ],
      invoke: (args) => {
        const undirected = args[0] === "undirected";
        const source = new AdjacencyList(!undirected);
        seedGraph(source, DEMO_VERTICES, undirected ? UNDIRECTED_SEED : DIRECTED_SEED);
        return makeLiveable(CSR.from(source));
      },
      returnsInstance: true,
      formatResult: (value) => `CSR.from(source)\n${describeGraph(value as Graph)}`,
    },
    {
      name: "deserialize",
      signature: "static deserialize(json: unknown): CSR",
      doc: "Rebuild a CSR index from the JSON record produced by serialize(); O(V+E).",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"CSR","version":1,"directed":true,"vertices":[]}',
          description: "Serialized CSR record.",
        },
      ],
      invoke: (args) => makeLiveable(CSR.deserialize(arg(args, 0, "json"))),
      returnsInstance: true,
      formatResult: (value) => describeGraph(value as Graph),
    },
    ...generatorStatics({
      className: "CSR",
      create: (directed) => new AdjacencyList(directed),
      wrap: (source) => CSR.from(source),
      defaultDirected: true,
    }),
  ],

  visualizer: {
    view: "CSR arrays + graph",
    note: "CSR's Int32Arrays are private, so the three tables are reconstructed through the public vertex/edge contract using the same sorted-row layout CSR.from builds — they are the real shape, not private state. The drawing itself and the algorithm highlights are live.",
    render(host, graph, ctx) {
      renderGraphPanel(host, graph, {
        seed: ctx.seed,
        caption: `CSR · ${graph.order} vertices · ${graph.size} edges · ${graph.directed ? "directed" : "undirected"} · immutable index`,
        above(box, live) {
          const arrays = csrArrays(live);
          const indexHost = htmlEl("div");
          box.append(indexHost);
          arrayGrid(
            indexHost,
            `offsets — ${arrays.offsets.length} Int32 slots (prefix sums of out-degree)`,
            arrays.offsets,
            arrays.offsets.map((_, index) => String(index)),
          );
          const targetHost = htmlEl("div");
          box.append(targetHost);
          arrayGrid(
            targetHost,
            `targets — ${arrays.slots} Int32 slots (${live.directed ? "E" : "2E"})`,
            arrays.targets,
            arrays.targets.map((_, index) => String(index)),
          );
          const weightHost = htmlEl("div");
          box.append(weightHost);
          arrayGrid(
            weightHost,
            `weights — ${arrays.slots} number slots, parallel to targets`,
            arrays.weights,
            arrays.weights.map((_, index) => String(index)),
          );
          box.append(
            htmlEl("div", {
              className: "viz-caption",
              text: `vertex row order: ${arrays.vertices.map(v).join(", ")} · vertex v owns targets[offsets[v] … offsets[v+1])`,
            }),
          );
        },
      });
    },
    dispose(host) {
      disposeGraph(host);
    },
  },

  deriveState: (graph) => {
    const slots = [...graph.edges()].reduce(
      (sum, edge) => sum + (graph.directed || edge.from === edge.to ? 1 : 2),
      0,
    );
    const bytes = 4 * (graph.order + 1) + 4 * slots + 8 * slots;
    const matrixBytes = graph.order * graph.order * 8;
    return [
      ...graphSnapshot(graph),
      { label: "adjacency slots", value: String(slots), hint: graph.directed ? "E" : "2E (self-loops once)" },
      {
        label: "index arrays",
        value: `≈ ${(bytes / 1024).toFixed(1)} KiB`,
        hint: "out offsets + targets + Edge refs (the in-copy doubles this)",
      },
      {
        label: "vs matrix, same V",
        value: `${(matrixBytes / 1024).toFixed(1)} KiB`,
        hint: `CSR is ${(matrixBytes / Math.max(1, bytes)).toFixed(1)}× smaller here`,
      },
      { label: "mutability", value: "immutable", hint: "rebuild with CSR.from(graph)" },
    ];
  },
});
