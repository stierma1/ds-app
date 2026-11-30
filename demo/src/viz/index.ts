/** Public surface of the shared visualization toolkit. */
export { theme, toneColors } from "./theme.ts";
export type { Theme } from "./theme.ts";

export {
  arrowMarker,
  captionEl,
  clamp,
  clearHost,
  haloText,
  hostWidth,
  htmlEl,
  labelOf,
  renderEmpty,
  round,
  setAttrs,
  setCaption,
  svgEl,
  svgRoot,
  truncate,
  uid,
  SVG_NS,
} from "./svg.ts";

export {
  animateLayout,
  disposeLayout,
  easeOutCubic,
  lerpPoint,
  prefersReducedMotion,
  previousPositions,
  rememberPositions,
} from "./animate.ts";
export type { Point } from "./animate.ts";

export {
  disposeTree,
  renderTree,
  treeFromBinaryRoot,
  treeFromGeneralRoot,
  treeFromHeapArray,
  treeFromOrdered,
} from "./tree.ts";
export type {
  ExtractOptions,
  GeneralNodeLike,
  TreeExtractResult,
  TreeNodeLike,
  TreeNodeSpec,
  TreeRenderOptions,
} from "./tree.ts";

export { disposeGraph, graphFromGraphLike, renderGraph } from "./graph.ts";
export type {
  GraphEdgeSpec,
  GraphExtractResult,
  GraphLikeLike,
  GraphNodeSpec,
  GraphRenderOptions,
} from "./graph.ts";

export { cellsFromValues, renderSequence } from "./sequence.ts";
export type {
  SequenceCell,
  SequenceCellInput,
  SequenceOptions,
  SequencePointer,
} from "./sequence.ts";

export { renderBars } from "./bars.ts";
export type { BarSpec, BarsOptions } from "./bars.ts";

export { renderGrid } from "./grid.ts";
export type { GridOptions, GridValue } from "./grid.ts";

export { disposeLinked, renderLinked } from "./linked.ts";
export type { LinkedNodeSpec, LinkedOptions } from "./linked.ts";

export { renderText } from "./text.ts";
export type { TextOptions } from "./text.ts";

export { clearLegend, renderLegend } from "./legend.ts";
export type { LegendItem } from "./legend.ts";
