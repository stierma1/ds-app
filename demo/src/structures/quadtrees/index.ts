/**
 * WORKSTREAM W8 — Phase 6: Quadtrees & octrees.
 *
 * Four structures, one file each: the point-driven quadtree, the point-region (PR) bucket
 * quadtree, the Morton-code linear quadtree, and the 3-D octree.
 * Shared internals-reading and Morton helpers live in `quad-viz.ts`; drawing primitives are
 * reused from `../spatial/spatial-viz.ts`.
 */
import type { StructureGroup } from "../../registry/types.ts";
import { linearQuadtree } from "./linear-quadtree.ts";
import { octree } from "./octree.ts";
import { pointQuadtree } from "./point-quadtree.ts";
import { prQuadtree } from "./pr-quadtree.ts";

export const group: StructureGroup = {
  module: "quadtrees",
  phase: 6,
  title: "Quadtrees & Octrees",
  blurb:
    "Point, PR and linear quadtrees in 2-D plus the octree in 3-D for spatial subdivision.",
  owner: "W8",
  structures: [pointQuadtree, prQuadtree, linearQuadtree, octree],
};
