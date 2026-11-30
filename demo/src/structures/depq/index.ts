/**
 * WORKSTREAM W4 — DEPQs & Prefix Codes
 *
 * Owner: W4 builder (Double-Ended Priority Queues). This file and every file under
 * demo/src/structures/depq/ belong to W4. Do not edit the shell, the
 * registry contract, shared viz, or another workstream's directory.
 *
 * HOW TO ADD A STRUCTURE
 *   1. Create demo/src/structures/depq/<structure-id>.ts by copying the shape of
 *      demo/src/structures/lists/array-list.ts.
 *   2. Import it below and add ONE entry to `structures`.
 *   3. Run `npm run typecheck && npm run build` inside demo/.
 *
 * Target for this module: 7 structures. Currently registered: 7.
 *
 * NOTES FOR THIS MODULE
 * DEPQ surface is `push/popMin/popMax/peekMin/peekMax/getMin/getMax`, not `peek/pop`.
 * Shared method/viz plumbing lives in ./shared.ts. Array-backed structures draw the real
 * level-order tree (children 2i+1 / 2i+2); the ones with a private root draw a labelled
 * logical view and say so in `visualizer.note`.
 */
import type { StructureGroup } from "../../registry/types.ts";
import { balancedTreeDepq } from "./balanced-tree-depq.ts";
import { deap } from "./deap.ts";
import { intervalHeap } from "./interval-heap.ts";
import { minMaxHeap } from "./min-max-heap.ts";
import { sortedArrayDepq } from "./sorted-array-depq.ts";
import { symmetricMinMaxHeap } from "./symmetric-min-max-heap.ts";
import { twoHeapDepq } from "./two-heap-depq.ts";

export const group: StructureGroup = {
  module: "depq",
  phase: 3,
  title: "Double-Ended Priority Queues",
  blurb:
    "Deap, interval heap, min-max heap, symmetric min-max heap, sorted-array and two-heap DEPQs.",
  owner: "W4",
  structures: [
    minMaxHeap,
    deap,
    intervalHeap,
    symmetricMinMaxHeap,
    twoHeapDepq,
    sortedArrayDepq,
    balancedTreeDepq,
  ],
};
