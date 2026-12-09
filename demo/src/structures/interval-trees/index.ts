/**
 * WORKSTREAM W8 — Phase 6: Interval & range trees.
 *
 * Registered ids (10), in teaching order:
 *   `augmented-interval-tree`, `centered-interval-tree`, `interval-segment-tree`, `segment-tree`,
 *   `interval-range-tree`, `priority-search-tree`, `sparse-table`, `fenwick-tree`, `rmq`,
 *   `interval-range-tree-d`.
 *
 * Aliases are named on their page but deliberately not registered as separate ids — the registry
 * throws on duplicate ids and an alias would be the same class twice:
 *   `IntervalTree` ≡ `CenteredIntervalTree`, `FenwickTree` ≡ `BinaryIndexedTree`,
 *   `RangeMinimumQuery` ≡ `RMQ`, `RangeTree2D` ≡ `RangeTreeD`.
 *
 * ⚠️ `interval-range-tree-d` is the deliberate id for this module's `RangeTreeD`/`RangeTree2D`;
 * the `spatial` module already owns the id `range-tree-d`. Do not reuse it here.
 *
 * Each adapter reads the live structure (protected `entries`, private `_root`/`_tree`/`_levels`/
 * `_coordinates`/`sorted`) where it exists and says so in its visualizer `note`. The 1-D drawings
 * use `one-d.ts`; the two 2-D pages reuse `../spatial/spatial-viz.ts`.
 */
import type { StructureGroup } from "../../registry/types.ts";
import { augmentedIntervalTree } from "./augmented-interval-tree.ts";
import { centeredIntervalTree } from "./centered-interval-tree.ts";
import { fenwickTree } from "./fenwick-tree.ts";
import { intervalRangeTree } from "./interval-range-tree.ts";
import { intervalRangeTreeD } from "./interval-range-tree-d.ts";
import { intervalSegmentTree } from "./interval-segment-tree.ts";
import { prioritySearchTree } from "./priority-search-tree.ts";
import { rmq } from "./rmq.ts";
import { segmentTree } from "./segment-tree.ts";
import { sparseTable } from "./sparse-table.ts";

export const group: StructureGroup = {
  module: "interval-trees",
  phase: 6,
  title: "Interval & Range Trees",
  blurb:
    "Augmented and centered interval trees, segment trees, range trees, priority search trees, sparse tables, Fenwick trees and RMQ.",
  owner: "W8",
  structures: [
    augmentedIntervalTree,
    centeredIntervalTree,
    intervalSegmentTree,
    segmentTree,
    intervalRangeTree,
    prioritySearchTree,
    sparseTable,
    fenwickTree,
    rmq,
    intervalRangeTreeD,
  ],
};
