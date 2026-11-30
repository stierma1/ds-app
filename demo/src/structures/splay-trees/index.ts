/**
 * WORKSTREAM W5 — Balanced, Splay, Randomized & Finger Trees
 *
 * Owner: W5 builder (Splay Trees). This file and every file under
 * demo/src/structures/splay-trees/ belong to W5. Do not edit the shell, the
 * registry contract, shared viz, or another workstream's directory.
 *
 * HOW TO ADD A STRUCTURE
 *   1. Create demo/src/structures/splay-trees/<structure-id>.ts by copying the shape of
 *      demo/src/structures/lists/array-list.ts.
 *   2. Import it below and add ONE entry to `structures`.
 *   3. Run `npm run typecheck && npm run build` inside demo/.
 *
 * Target for this module: 2 structures. Currently registered: 2.
 *
 * NOTES FOR THIS MODULE
 * `SplayTree` exposes a raw `get root(): unknown`, so a real node view is possible but
 * needs a defensive cast and a shape check; `TopDownSplayTree` may be similar. Prefer
 * the ordered fallback unless the exposed root is a documented node type. After every
 * operation the shape changes — the tree renderer's animation makes the rotation
 * visible without extra work.
 */
import { splayTree } from "./splay-tree.ts";
import { topDownSplayTree } from "./top-down-splay-tree.ts";
import type { StructureGroup } from "../../registry/types.ts";

export const group: StructureGroup = {
  module: "splay-trees",
  phase: 4,
  title: "Splay Trees",
  blurb:
    "Bottom-up and top-down self-adjusting search trees.",
  owner: "W5",
  structures: [
    splayTree,
    topDownSplayTree,
  ],
};
