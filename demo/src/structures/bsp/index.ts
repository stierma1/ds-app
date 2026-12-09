/**
 * WORKSTREAM W8 — Phase 6: BSP trees.
 *
 * Target ids (1): `bsp-tree`.
 *
 * `src/bsp/` exports `BSPTree` plus polygon helpers (`classifyPolygon`, `splitPolygon`,
 * `signedDistance`, `planeDistance`, `normalizePlane`, ...) that adapters expose as statics.
 */
import type { StructureGroup } from "../../registry/types.ts";
import { bspTree } from "./bsp-tree.ts";

export const group: StructureGroup = {
  module: "bsp",
  phase: 6,
  title: "BSP Trees",
  blurb:
    "Binary space partitioning over polygons: exact solid classification, painter's-order traversal, clipping and CSG.",
  owner: "W8",
  structures: [bspTree],
};
