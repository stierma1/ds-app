/**
 * WORKSTREAM W5 — Balanced, Splay, Randomized & Finger Trees
 *
 * Owner: W5 builder (Balanced Trees). This file and every file under
 * demo/src/structures/balanced-trees/ belong to W5. Do not edit the shell, the
 * registry contract, shared viz, or another workstream's directory.
 *
 * HOW TO ADD A STRUCTURE
 *   1. Create demo/src/structures/balanced-trees/<structure-id>.ts by copying the shape of
 *      demo/src/structures/lists/array-list.ts.
 *   2. Import it below and add ONE entry to `structures`.
 *   3. Run `npm run typecheck && npm run build` inside demo/.
 *
 * Target for this module: 3 structures. Currently registered: 3.
 *
 * NOTES FOR THIS MODULE
 * None of these expose nodes: only ordered content (`toArray`, `entries`, `range`),
 * `height` and `serialize()`. `treeFromOrdered` gives a valid balanced layout; label
 * it "logical view" in `visualizer.note` and NEVER claim it is the real shape. Put the
 * true `height` and node count in `deriveState`. Ordered maps take a comparator as the
 * first constructor argument.
 */
import { avlTree } from "./avl-tree.ts";
import { redBlackTree } from "./red-black-tree.ts";
import { weightBalancedTree } from "./weight-balanced-tree.ts";
import type { StructureGroup } from "../../registry/types.ts";

export const group: StructureGroup = {
  module: "balanced-trees",
  phase: 4,
  title: "Balanced Trees",
  blurb:
    "AVL, red-black and weight-balanced search trees.",
  owner: "W5",
  structures: [
    avlTree,
    redBlackTree,
    weightBalancedTree,
  ],
};
