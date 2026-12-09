/**
 * WORKSTREAM W8 — Phase 6: R-trees & bounding volumes.
 *
 * Target ids (6): `rtree`, `rplus-tree`, `rstar-tree`, `hilbert-rtree`, `str-tree`, `bvh`.
 *
 * Module notes
 * ------------
 * The library's `src/r-trees/` exports six distinct classes plus nine geometry helpers. Every
 * class keeps its node hierarchy in a protected `root` field (reachable at runtime), so the
 * drawings are the real MBR/AABB tree rather than a reconstruction.
 *
 * Shared UI plumbing (root access, node walking, box parsing, query memory, hierarchy drawing
 * and the geometry statics) lives in `shared.ts`; the six adapters are separate files.
 */
import type { StructureGroup } from "../../registry/types.ts";
import { bvh } from "./bvh.ts";
import { hilbertRTree } from "./hilbert-rtree.ts";
import { rplusTree } from "./rplus-tree.ts";
import { rstarTree } from "./rstar-tree.ts";
import { rtree } from "./rtree.ts";
import { strTree } from "./str-tree.ts";

export const group: StructureGroup = {
  module: "r-trees",
  phase: 6,
  title: "R-Trees & Bounding Volumes",
  blurb:
    "R-tree, R+ tree, R* tree, Hilbert and STR bulk-loaded R-trees, plus the bounding volume hierarchy.",
  owner: "W8",
  structures: [rtree, rplusTree, rstarTree, hilbertRTree, strTree, bvh],
};
