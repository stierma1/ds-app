/**
 * WORKSTREAM W5 — Balanced, Splay, Randomized & Finger Trees
 *
 * Owner: W5 builder (Randomized Structures). This file and every file under
 * demo/src/structures/randomized/ belong to W5. Do not edit the shell, the
 * registry contract, shared viz, or another workstream's directory.
 *
 * HOW TO ADD A STRUCTURE
 *   1. Create demo/src/structures/randomized/<structure-id>.ts by copying the shape of
 *      demo/src/structures/lists/array-list.ts.
 *   2. Import it below and add ONE entry to `structures`.
 *   3. Run `npm run typecheck && npm run build` inside demo/.
 *
 * Target for this module: 4 structures. Currently registered: 4.
 *
 * NOTES FOR THIS MODULE
 * Pass `{ rng: <integer seed> }` as the second constructor argument so demos are
 * reproducible. `SkipList` exposes `get level`, so a tower view is possible; Treap and
 * RandomizedBST expose ordered content only. `RandomizedMeldableHeap.merge` is
 * destructive — see the heap notes.
 */
import { randomizedMeldableHeap } from "./randomized-meldable-heap.ts";
import { randomizedBst } from "./randomized-bst.ts";
import { skipList } from "./skip-list.ts";
import { treap } from "./treap.ts";
import type { StructureGroup } from "../../registry/types.ts";

export const group: StructureGroup = {
  module: "randomized",
  phase: 4,
  title: "Randomized Structures",
  blurb:
    "Treap, randomized BST, randomized meldable heap and skip list.",
  owner: "W5",
  structures: [
    treap,
    randomizedBst,
    skipList,
    randomizedMeldableHeap,
  ],
};
