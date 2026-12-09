/**
 * WORKSTREAM W8 — Phase 6: Approximate indexes.
 *
 * Target ids (4): `annulus-index`, `approximate-kd-tree`, `bbd-tree`, `epsilon-kernel`.
 *
 * Module notes
 * ------------
 * `src/approximate/` exports four DISTINCT classes plus one helper:
 *
 *   ApproximateKdTree, BBDTree, AnnulusIndex, EpsilonKernel, expandBounds
 *
 * `AnnulusIndex` extends `BBDTree` and only adds a serialized type tag; it exposes no
 * witness/well-separated-pair API, so its adapter draws the inherited BBD decomposition plus
 * the real annulus query instead of inventing pairs. `EpsilonKernel` is NOT an
 * `ApproximateIndexBase` and has no `insert`/`delete`: it builds a subset (a core-set) and
 * exposes extent/diameter/width/minimum-enclosing-ball. `expandBounds` is surfaced as a static
 * on the approximate kd-tree, where it is the box-search expansion.
 *
 * Shared UI plumbing (query memory, exact brute-force checks used only to measure the ε
 * ratio, 2-D hull helpers) lives in `common.ts`; drawing uses `../spatial/spatial-viz.ts`.
 */
import type { StructureGroup } from "../../registry/types.ts";
import { annulusIndex } from "./annulus-index.ts";
import { approximateKdTree } from "./approximate-kd-tree.ts";
import { bbdTree } from "./bbd-tree.ts";
import { epsilonKernel } from "./epsilon-kernel.ts";

export const group: StructureGroup = {
  module: "approximate",
  phase: 6,
  title: "Approximate Indexes",
  blurb:
    "Approximate kd-tree, BBD-tree and annulus index for ε-approximate nearest-neighbour and shell queries, plus the ε-kernel core-set for extent, diameter and width.",
  owner: "W8",
  structures: [approximateKdTree, bbdTree, annulusIndex, epsilonKernel],
};
