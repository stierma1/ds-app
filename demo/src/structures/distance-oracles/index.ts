/**
 * WORKSTREAM W9 — Phase 7 — Distance Oracles
 *
 * Owner: W9 builder. This file and every file under demo/src/structures/distance-oracles/
 * belong to W9.
 *
 * Module notes
 * ------------
 * `buildSpanner` and `landmarkOracle` are statics on the landmark oracle page.
 *
 * Target structures (2), one file each, registered below in this order:
 *   - landmark-oracle
 *   - thorup-zwick-oracle
 */
import type { StructureGroup } from "../../registry/types.ts";
import { landmarkOraclePage } from "./landmark-oracle.ts";
import { thorupZwickOraclePage } from "./thorup-zwick.ts";

export const group: StructureGroup = {
  module: "distance-oracles",
  phase: 7,
  title: "Distance Oracles",
  blurb:
    "Landmark and Thorup–Zwick oracles that preprocess a graph so approximate distances answer in constant time with near-linear space.",
  owner: "W9",
  structures: [landmarkOraclePage, thorupZwickOraclePage],
};
