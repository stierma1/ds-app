/**
 * WORKSTREAM W8 — Phase 6: Planar graphs & point location.
 *
 * Target ids (2): `planar-graph`, `trapezoidal-map`.
 *
 * `src/pslg/` exports `PlanarGraph` (a DCEL: vertices, half-edges, twins, faces) and the free
 * function `buildTrapezoidalMap(segments, options)` returning a `TrapezoidalMap`.
 */
import type { StructureGroup } from "../../registry/types.ts";
import { planarGraph } from "./planar-graph.ts";
import { trapezoidalMap } from "./trapezoidal-map.ts";

export const group: StructureGroup = {
  module: "pslg",
  phase: 6,
  title: "Planar Graphs & Point Location",
  blurb:
    "Doubly connected edge list (DCEL) with triangulation, overlay and point location, plus a trapezoidal map over non-crossing segments.",
  owner: "W8",
  structures: [planarGraph, trapezoidalMap],
};
