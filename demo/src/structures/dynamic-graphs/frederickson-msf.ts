/**
 * FredericksonMSF — the alternative Part-29 MSF surface exposed by the library.
 *
 * In this build `FredericksonMSF extends DynamicMSF` with no overrides, so the honest page is a
 * side-by-side of the two surfaces plus the structural caveat: the classic Frederickson
 * O(log n / log log n) update bound is not realised by this implementation. The same real forest
 * internals and swap capture are reused from `dynamic-msf.ts`.
 */
import { FredericksonMSF } from "@ds/dynamic-graphs/index.ts";
import type { StructureDefinition } from "../../registry/types.ts";
import { defineStructure } from "../../registry/types.ts";
import {
  createMsfGraph,
  msfMethods,
  msfState,
  renderMsf,
  type Msf,
} from "./dynamic-msf.ts";
import { MSF_SEED } from "./dynamic-msf.ts";
import { appendFoot, appendGrid } from "./shared.ts";

function createFrederickson(): Msf {
  const graph = new FredericksonMSF();
  for (const [from, to, weight] of MSF_SEED) graph.addEdge(from, to, weight);
  return graph;
}

export const fredericksonMsf: StructureDefinition<Msf> = defineStructure<Msf>({
  meta: {
    id: "frederickson-msf",
    name: "FredericksonMSF",
    module: "dynamic-graphs",
    phase: 7,
    family: "Alternative dynamic MSF surface",
    summary:
      "The library's second dynamic-MSF surface, offering the same weighted-spanning-forest operations as DynamicMSF through a separate class name.",
    useCases:
      "This page exists to compare MSF maintenance strategies: reach for it when an application or a paper uses the Frederickson naming for a dynamic minimum spanning forest, or when you want to swap the MSF engine behind a stable API. In theoretical use, Frederickson's structure is the classic answer for polylogarithmic update time with linear space, and it is the reference point against which simpler link-cut-tree MSF implementations are measured. In this build the class shares DynamicMSF's implementation, so the practical advice is identical: use it for network design under link churn, cluster maintenance and dynamic spanning-forest certificates. If deletions dominate and the cuts are small, the simpler O(s) replacement scan is often faster in practice than the asymptotically superior structure; if the graph only grows, a static Kruskal rebuild is simpler still.",
    complexity: [
      { operation: "addEdge", bound: "O(log n) amortized", note: "shared link-cut implementation" },
      {
        operation: "removeEdge (forest edge)",
        bound: "O(s + log n)",
        note: "s = smaller side of the cut; the classical Frederickson bound is not realised here",
      },
      { operation: "removeEdge (non-forest)", bound: "O(1)" },
      { operation: "weight", bound: "O(1)", note: "exact accumulator" },
      { operation: "forestEdges", bound: "O(k log k)" },
      { operation: "validate", bound: "O(n + m log m)" },
    ],
    caveats: [
      "In this library FredericksonMSF is an empty subclass of DynamicMSF: every operation, bound and internal is shared, so the classical O(log n / log log n) update time is advertised by the literature but not achieved by this build.",
      "Deleting a forest edge costs O(s + log n); a cut with a large smaller side is the practical worst case.",
      "The class name is the only observable difference from DynamicMSF — do not expect a different forest on the same input and insertion order.",
    ],
    tags: ["frederickson", "dynamic mst", "minimum spanning forest", "comparison", "link-cut tree"],
    state: "plain",
  },

  factory: {
    create: createFrederickson,
    initialState:
      "The same 7-vertex, 9-edge weighted graph as DynamicMSF, so the two pages can be compared operation for operation. Delete C–D to force the B–D 7 replacement and watch the weight move 15 → 17.",
  },

  methods: msfMethods,

  visualizer: {
    view: "MSF (bold) + implementation comparison",
    note: "Same real `_treeEdgeIds` forest as the DynamicMSF page. The comparison rows are the documented cost model; FredericksonMSF is an alias of DynamicMSF in this build, so only the classical bound differs — not the measured behaviour.",
    render(host, graph, ctx) {
      renderMsf(host, graph, ctx.seed, "FredericksonMSF");
      appendGrid(
        host,
        [
          ["insertion", "O(log n) amortized", "O(log n) amortized", "shared code"],
          ["cycle swap", "O(log n) amortized", "O(log n) amortized", "shared code"],
          [
            "forest-edge deletion",
            "O(s + log n)",
            "O(log n / log log n) classical",
            "this build scans the smaller side",
          ],
          ["memory", "O(n + m_tree)", "O(n) classical", "edge node per forest edge"],
          ["class hierarchy", "DynamicMSF", "FredericksonMSF extends DynamicMSF", "no overrides"],
        ],
        {
          caption: "update-cost comparison — implementation as shipped vs. the classical Frederickson bound",
          headers: ["operation", "DynamicMSF (this build)", "Frederickson (classical)", "note"],
        },
      );
      appendFoot(
        host,
        "Both columns run the same code here. The classical Frederickson guarantee is an asymptotic target, not a property of this subclass; use the swap rows above as the measured truth.",
      );
    },
  },

  deriveState(instance) {
    const fields = msfState(instance);
    return [
      ...fields,
      { label: "engine", value: "DynamicMSF (shared)", hint: "FredericksonMSF adds no overrides" },
    ];
  },
});

/** Keep the seed factory referenced for parity with the DynamicMSF page. */
export const referenceMsfFactory = createMsfGraph;
