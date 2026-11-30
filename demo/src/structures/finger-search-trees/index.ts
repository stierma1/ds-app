/**
 * WORKSTREAM W5 — Balanced, Splay, Randomized & Finger Trees
 *
 * Owner: W5 builder (Finger Search Trees). This file and every file under
 * demo/src/structures/finger-search-trees/ belong to W5. Do not edit the shell, the
 * registry contract, shared viz, or another workstream's directory.
 *
 * HOW TO ADD A STRUCTURE
 *   1. Create demo/src/structures/finger-search-trees/<structure-id>.ts by copying the shape of
 *      demo/src/structures/lists/array-list.ts.
 *   2. Import it below and add ONE entry to `structures`.
 *   3. Run `npm run typecheck && npm run build` inside demo/.
 *
 * Target for this module: 2 structures. Currently registered: 2.
 *
 * NOTES FOR THIS MODULE
 * Finger operations (`addBefore`/`addAfter`/`find`/`moveToFront`-style APIs) are
 * stateful. Ordered content plus a highlighted finger position is the honest view;
 * show the finger index in `deriveState`. Read the class comments for the exact
 * finger handle type before wiring methods.
 */
import { fingerTreap } from "./finger-treap.ts";
import { levelLinkedTree } from "./level-linked-tree.ts";
import type { StructureGroup } from "../../registry/types.ts";

export const group: StructureGroup = {
  module: "finger-search-trees",
  phase: 4,
  title: "Finger Search Trees",
  blurb:
    "Finger treap and level-linked tree with locality-aware search.",
  owner: "W5",
  structures: [
    levelLinkedTree,
    fingerTreap,
  ],
};
