/**
 * WORKSTREAM W3 — Heaps, Leftist & Skew Heaps
 *
 * Owner: W3 builder (Skew Heaps). This file and every file under
 * demo/src/structures/skew-heaps/ belong to W3. Do not edit the shell, the
 * registry contract, shared viz, or another workstream's directory.
 *
 * HOW TO ADD A STRUCTURE
 *   1. Create demo/src/structures/skew-heaps/<structure-id>.ts by copying the shape of
 *      demo/src/structures/lists/array-list.ts.
 *   2. Import it below and add ONE entry to `structures`.
 *   3. Run `npm run typecheck && npm run build` inside demo/.
 *
 * Target for this module: 2 structures. Currently registered: 2.
 *
 * NOTES FOR THIS MODULE
 * Same destructive-merge rule as all meldable heaps. `RecursiveSkewHeap` and
 * `SkewHeap` share the public surface; give them distinct ids and an honest note that
 * the drawn tree is rebuilt from level-order content.
 */
import type { StructureGroup } from "../../registry/types.ts";
import { recursiveSkewHeap } from "./recursive-skew-heap.ts";
import { skewHeap } from "./skew-heap.ts";

export const group: StructureGroup = {
  module: "skew-heaps",
  phase: 3,
  title: "Skew Heaps",
  blurb:
    "Self-adjusting meldable heaps, recursive and iterative.",
  owner: "W3",
  structures: [skewHeap, recursiveSkewHeap],
};
