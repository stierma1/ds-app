/**
 * WORKSTREAM W9 — Phase 7 — Kinetic Structures
 *
 * Owner: W9 builder. This file and every file under demo/src/structures/kinetic/
 * belong to W9.
 *
 * Module notes
 * ------------
 * State is a function of time. Certificates fail at known times, so the visualizer should show the
next failure time and the event queue as well as the current state.
 *
 * Target structures (4), one file each, registered below in this order:
 *   - kinetic-convex-hull
 *   - kinetic-heap
 *   - kinetic-sorted-list
 *   - kinetic-tournament
 */
import type { StructureGroup } from "../../registry/types.ts";
import { kineticConvexHull } from "./kinetic-convex-hull.ts";
import { kineticHeap } from "./kinetic-heap.ts";
import { kineticSortedList } from "./kinetic-sorted-list.ts";
import { kineticTournament } from "./kinetic-tournament.ts";

export const group: StructureGroup = {
  module: "kinetic",
  phase: 7,
  title: "Kinetic Structures",
  blurb:
    "Kinetic sorted lists, heaps, tournament trees and convex hulls that maintain their state through certificate failures as points move.",
  owner: "W9",
  structures: [kineticConvexHull, kineticHeap, kineticSortedList, kineticTournament],
};
