/**
 * WORKSTREAM W9 — Phase 7 — PQ-Trees & Interval Graphs
 *
 * Owner: W9 builder. This file and every file under demo/src/structures/pq-trees/
 * belong to W9.
 *
 * Module notes
 * ------------
 * `hasConsecutiveOnes`, `isIntervalGraph` and `testPlanarity` are statics on the PQ-tree page.
 *
 * Target structures (2), one file each, registered below in this order:
 *   - pc-tree
 *   - pq-tree
 */
import type { StructureGroup } from "../../registry/types.ts";
import { pcTree } from "./pc-tree.ts";
import { pqTree } from "./pq-tree.ts";

export const group: StructureGroup = {
  module: "pq-trees",
  phase: 7,
  title: "PQ-Trees & Interval Graphs",
  blurb:
    "PQ-trees and PC-trees for consecutive-ones and planarity recognition, with the interval-graph and planarity tests that use them.",
  owner: "W9",
  structures: [pcTree, pqTree],
};
