export { BSPTree } from "./bsp-tree.ts";
export {
  classifyPolygon,
  clonePolygon,
  dot,
  longestEdgeSquared,
  normalizePlane,
  normalizePolygon,
  planeDistance,
  planeIsNormalized,
  pointsEqual,
  polygonDimensions,
  signedDistance,
  splitPolygon,
  validateFreeQueryPoint,
  validatePoint,
} from "./geometry.ts";
export type { PolygonSplit } from "./geometry.ts";
export type {
  BSPOptions,
  BSPTree as BSPTreeContract,
  Classification,
  Plane,
  Polygon,
  SplitterStrategy,
} from "./types.ts";
