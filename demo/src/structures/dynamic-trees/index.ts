/**
 * WORKSTREAM W9 — Phase 7 — Dynamic Trees
 *
 * Three adapters over link/cut forests. The drawing is read from the live auxiliary nodes, so the
 * pages show the real preferred-path decomposition, Euler-tour linearisation and compress/rake
 * clusters instead of a reconstructed guess.
 */
import type { StructureGroup } from "../../registry/types.ts";
import { eulerTourTree } from "./euler-tour-tree.ts";
import { linkCutTree } from "./link-cut-tree.ts";
import { topTree } from "./top-tree.ts";

export const group: StructureGroup = {
  module: "dynamic-trees",
  phase: 7,
  title: "Dynamic Trees",
  blurb:
    "Link-cut trees, Euler-tour trees and top trees for path and subtree aggregates on a forest that changes by link and cut.",
  owner: "W9",
  structures: [eulerTourTree, linkCutTree, topTree],
};
