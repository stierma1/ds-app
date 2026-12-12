/**
 * WORKSTREAM W9 — Phase 7 — Spatiotemporal Indexes
 *
 * Owner: W9 builder. This file and every file under demo/src/structures/spatiotemporal/
 * belong to W9.
 *
 * Module notes
 * ------------
 * The 16 motion-box helpers are statics on the TPR-tree page, not pages.
 *
 * Target structures (4), one file each, registered below in this order:
 *   - historical-r-tree
 *   - tpr-star-tree
 *   - tpr-tree
 *   - three-d-r-tree
 */
import type { StructureGroup } from "../../registry/types.ts";
import { historicalRTree } from "./historical-r-tree.ts";
import { threeDRTree } from "./three-d-r-tree.ts";
import { tprStarTree } from "./tpr-star-tree.ts";
import { tprTree } from "./tpr-tree.ts";

export const group: StructureGroup = {
  module: "spatiotemporal",
  phase: 7,
  title: "Spatiotemporal Indexes",
  blurb:
    "R-tree variants for moving objects and history: TPR-trees, TPR*, the historical R-tree and the 3-D R-tree.",
  owner: "W9",
  structures: [historicalRTree, tprStarTree, tprTree, threeDRTree],
};
