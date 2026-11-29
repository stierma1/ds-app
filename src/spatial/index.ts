export { BallTree } from "./ball-tree.ts";
export { CoverTree } from "./cover-tree.ts";
export { KdTree } from "./kd-tree.ts";
export {
  MetricTree,
  MetricTree as BKTree,
  MetricTree as BurkhardKellerTree,
} from "./metric-tree.ts";
export { RangeTreeD } from "./range-tree.ts";
export { SpatialHash } from "./spatial-hash.ts";
export { VantagePointTree } from "./vantage-point-tree.ts";
export {
  euclideanDistance,
  euclideanDistanceSquared,
} from "./geometry.ts";
export type {
  Metric,
  PointIndex,
  PointIndexOptions,
  SpatialHashOptions,
} from "./types.ts";
export type { Bounds, NearestResult, Point } from "../core/index.ts";
