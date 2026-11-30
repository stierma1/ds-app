/**
 * WORKSTREAM W3 — Heaps, Leftist & Skew Heaps
 *
 * Owner: W3 builder (Leftist Heaps). This file and every file under
 * demo/src/structures/leftist-trees/ belong to W3. Do not edit the shell, the
 * registry contract, shared viz, or another workstream's directory.
 *
 * HOW TO ADD A STRUCTURE
 *   1. Create demo/src/structures/leftist-trees/<structure-id>.ts by copying the shape of
 *      demo/src/structures/lists/array-list.ts.
 *   2. Import it below and add ONE entry to `structures`.
 *   3. Run `npm run typecheck && npm run build` inside demo/.
 *
 * Target for this module: 3 structures. Currently registered: 3.
 *
 * NOTES FOR THIS MODULE
 * `merge()` and the double-ended `join()`/`split()` are destructive: the argument is
 * consumed. The leftist trees expose no nodes, so use `treeFromHeapArray` on the
 * level-order content or an ordered-layout view, and say so in `visualizer.note`.
 */
import type { StructureGroup } from "../../registry/types.ts";
import { doubleEndedLeftistTree } from "./double-ended-leftist-tree.ts";
import { leftistHeap } from "./leftist-heap.ts";
import { weightBiasedLeftistHeap } from "./weight-biased-leftist-heap.ts";

export const group: StructureGroup = {
  module: "leftist-trees",
  phase: 3,
  title: "Leftist Heaps",
  blurb:
    "Height- and weight-biased leftist heaps plus the double-ended leftist tree.",
  owner: "W3",
  structures: [leftistHeap, weightBiasedLeftistHeap, doubleEndedLeftistTree],
};
