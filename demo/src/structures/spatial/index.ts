/**
 * WORKSTREAM W7 — Phase 6: Spatial Point Indexes.
 *
 * Owner: W7 (spatial). This folder and every file under demo/src/structures/spatial/ belong
 * to W7.
 *
 * Module notes
 * ------------
 * The library's `src/spatial/` exports seven distinct indexes:
 *
 *   KdTree, RangeTreeD, VantagePointTree, MetricTree, BallTree, CoverTree, SpatialHash
 *
 * so the module registers seven structures. `MetricTree` is a median-split metric tree, not a
 * Burkhard–Keller tree, and no `BKTree` alias is exported.
 *
 * Every index is a `PointIndex<T>` over `readonly number[]` points with a fixed `dimensions`,
 * built with `{ dimensions, metric?, leafSize? }`. Shared UI plumbing lives in `shared.ts`
 * (point parsing, last-query memory, statics) and every drawing helper lives in
 * `spatial-viz.ts`. Both are stable; import them, do not copy them.
 *
 * Two adapters are live here (kd-tree, range-tree-d); the remaining five are the next
 * workstream's work and will use the same two files.
 */
import type { StructureGroup } from "../../registry/types.ts";
import { ballTree } from "./ball-tree.ts";
import { coverTree } from "./cover-tree.ts";
import { kdTree } from "./kd-tree.ts";
import { metricTree } from "./metric-tree.ts";
import { rangeTreeD } from "./range-tree.ts";
import { spatialHash } from "./spatial-hash.ts";
import { vantagePointTree } from "./vantage-point-tree.ts";

export const group: StructureGroup = {
  module: "spatial",
  phase: 6,
  title: "Spatial Point Indexes",
  blurb:
    "kd-tree, range tree, vantage-point tree, metric tree, ball tree, cover tree and spatial hash for nearest-neighbour and range queries.",
  owner: "W7",
  structures: [kdTree, rangeTreeD, vantagePointTree, metricTree, ballTree, coverTree, spatialHash],
};
