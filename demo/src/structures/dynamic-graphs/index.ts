/**
 * WORKSTREAM W9 — Phase 7 — Dynamic Graphs
 *
 * Seven adapters over the library's dynamic-graph module. Every page draws the live graph and the
 * maintained forest/MSF where the class exposes it, plus the panels that make dynamism legible: the
 * component table, the distance matrix, the edge swap and the operation log.
 */
import type { StructureGroup } from "../../registry/types.ts";
import { decrementalForestConnectivity } from "./decremental-forest-connectivity.ts";
import { dynamicApsp } from "./dynamic-apsp.ts";
import { dynamicConnectivity } from "./dynamic-connectivity.ts";
import { dynamicMsf } from "./dynamic-msf.ts";
import { fredericksonMsf } from "./frederickson-msf.ts";
import { incrementalConnectivity } from "./incremental-connectivity.ts";
import { incrementalSssp } from "./incremental-sssp.ts";

export const group: StructureGroup = {
  module: "dynamic-graphs",
  phase: 7,
  title: "Dynamic Graphs",
  blurb:
    "Connectivity, spanning forests and shortest paths under edge insertions and deletions, including decremental and Frederickson-style MSF maintenance.",
  owner: "W9",
  structures: [
    decrementalForestConnectivity,
    dynamicApsp,
    dynamicConnectivity,
    dynamicMsf,
    fredericksonMsf,
    incrementalConnectivity,
    incrementalSssp,
  ],
};
