/**
 * WORKSTREAM W6 — B-Trees, Tries & Suffix Indexes
 *
 * Owner: W6 builder (B-Trees). This file and every file under
 * demo/src/structures/b-trees/ belong to W6.
 *
 * Module notes
 * ------------
 * No public node access: the family exposes ordered content, `height`, `order`, `minFill` and
 * `serialize()`, and serialize() carries the ENTRIES ONLY (verified — see `pages.ts`). Each
 * adapter therefore draws the real page tree by reading the instance's private `_root` field
 * defensively, and falls back to an honest logical view when it is unavailable, saying so in
 * `visualizer.note`.
 *
 * `AsyncBTree`/`PromiseBTree` are Promise-only mirrors: their methods are registered here but
 * marked `runnable: false` so the demo never fakes a synchronous result.
 */
import type { StructureGroup } from "../../registry/types.ts";
import { bPlusTree } from "./b-plus-tree.ts";
import { bStarTree } from "./b-star-tree.ts";
import { bTree } from "./b-tree.ts";
import { twoThreeFourTree } from "./two-three-four-tree.ts";

export const group: StructureGroup = {
  module: "b-trees",
  phase: 4,
  title: "B-Trees",
  blurb:
    "B-tree, B+ tree, B* tree, 2-3-4 tree and the simulated disk page store they are all modelled on.",
  owner: "W6",
  structures: [bTree, bPlusTree, bStarTree, twoThreeFourTree],
};
