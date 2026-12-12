/**
 * WORKSTREAM W9 — Phase 7 — External-Memory Structures
 *
 * Owner: W9 builder. This file and every file under demo/src/structures/external-memory/
 * belong to W9.
 *
 * Module notes
 * ------------
 * Everything here runs over a `MemoryBlockStore`, so the counters (`pageCount`, `reads`, `writes`,
 * `blockTransfers`) are the live device's, not simulations. The pages draw the structures' own
 * buffered pages and indexes, reading them with the store's non-counting `peek` where the public
 * API cannot enumerate them, and every page reports the last operation's counter delta.
 *
 * Registered structures (5), in teaching order:
 *   - buffer-tree
 *   - external-interval-tree
 *   - external-priority-queue
 *   - external-priority-search-tree
 *   - memory-block-store
 *
 * `externalSort` is a static on the buffer-tree page; `memory-block-store` is the device-level view
 * the other four are measured against.
 */
import type { StructureGroup } from "../../registry/types.ts";
import { bufferTree } from "./buffer-tree.ts";
import { externalIntervalTree } from "./external-interval-tree.ts";
import { externalPriorityQueue } from "./external-priority-queue.ts";
import { externalPrioritySearchTree } from "./external-priority-search-tree.ts";
import { memoryBlockStore } from "./memory-block-store.ts";

export const group: StructureGroup = {
  module: "external-memory",
  phase: 7,
  title: "External-Memory Structures",
  blurb:
    "Block-store structures whose cost is measured in page transfers: buffered B-trees, external interval and priority-search indexes, an external priority queue, and the block device they share.",
  owner: "W9",
  structures: [
    bufferTree,
    externalIntervalTree,
    externalPriorityQueue,
    externalPrioritySearchTree,
    memoryBlockStore,
  ],
};
