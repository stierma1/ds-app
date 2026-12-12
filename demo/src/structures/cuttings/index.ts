/**
 * WORKSTREAM W9 — Phase 7 — Cuttings & Partition Trees
 *
 * Owner: W9 builder. This file and every file under demo/src/structures/cuttings/
 * belong to W9.
 *
 * Module notes
 * ------------
 * The seven `build*` factories are statics on the natural pages, not pages themselves.
 *
 * Target structures (3), one file each, registered below in this order:
 *   - cutting-partition-tree
 *   - hierarchical-cutting
 *   - partition-tree
 */
import type { StructureGroup } from "../../registry/types.ts";
import { cuttingPartitionTree } from "./cutting-partition-tree.ts";
import { hierarchicalCutting } from "./hierarchical-cutting.ts";
import { partitionTree } from "./partition-tree.ts";

export const group: StructureGroup = {
  module: "cuttings",
  phase: 7,
  title: "Cuttings & Partition Trees",
  blurb:
    "ε-cuttings, hierarchical cuttings, partition trees and the cutting-partition tree for simplex range searching and point location in arrangements.",
  owner: "W9",
  structures: [cuttingPartitionTree, hierarchicalCutting, partitionTree],
};
