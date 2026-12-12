/**
 * WORKSTREAM W9 — Phase 7 — Cache-Oblivious Structures
 *
 * Owner: W9 builder. This file and every file under demo/src/structures/cache-oblivious/
 * belong to W9.
 *
 * Module notes
 * ------------
 * Every structure here is judged by transfers rather than comparisons; `simulated-block-model`
 * is the meter the others are measured with, and `funnelSort` is a static on the funnel heap page.
 *
 * Registered structures (5), in teaching order:
 *   - cache-oblivious-b-tree
 *   - funnel-heap
 *   - packed-memory-array
 *   - simulated-block-model
 *   - veb-layout-tree
 *
 * Each adapter reads the live internals where they exist (`_array`/`_data`/`_counts`/`_routers`,
 * `_funnel`, `_cache`, `_keys`/`_left`/`_right`) and says so in its visualizer `note`. The block
 * strips cut those real arrays into B-slot cache blocks, and the transfer counters are read from
 * the instances' own `SimulatedBlockModel` — a pass-through recorder installed on the model the
 * factory created supplies the per-operation "which blocks" detail, because the model has no
 * history API of its own.
 */
import type { StructureGroup } from "../../registry/types.ts";
import { cacheObliviousBTree } from "./cache-oblivious-b-tree.ts";
import { funnelHeap } from "./funnel-heap.ts";
import { packedMemoryArray } from "./packed-memory-array.ts";
import { simulatedBlockModel } from "./simulated-block-model.ts";
import { vebLayoutTree } from "./veb-layout-tree.ts";

export const group: StructureGroup = {
  module: "cache-oblivious",
  phase: 7,
  title: "Cache-Oblivious Structures",
  blurb:
    "Structures whose layout is tuned for the memory hierarchy without knowing the cache size: recursive blocking, funnel heaps, packed arrays and the block-model simulator.",
  owner: "W9",
  structures: [
    cacheObliviousBTree,
    funnelHeap,
    packedMemoryArray,
    simulatedBlockModel,
    vebLayoutTree,
  ],
};
