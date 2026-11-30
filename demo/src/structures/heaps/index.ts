/**
 * WORKSTREAM W3 — Heaps, Leftist & Skew Heaps
 *
 * Owner: W3 builder (Heaps). This file and every file under
 * demo/src/structures/heaps/ belong to W3. Do not edit the shell, the
 * registry contract, shared viz, or another workstream's directory.
 *
 * HOW TO ADD A STRUCTURE
 *   1. Create demo/src/structures/heaps/<structure-id>.ts by copying the shape of
 *      demo/src/structures/lists/array-list.ts.
 *   2. Import it below and add ONE entry to `structures`.
 *   3. Run `npm run typecheck && npm run build` inside demo/.
 *
 * Target for this module: 11 structures. Currently registered: 11.
 *
 * NOTES FOR THIS MODULE
 * A binary heap's `toArray()` is level order, so `treeFromHeapArray` reconstructs the
 * true shape with no node access; `renderBars` is the compact alternative. MELDABLE
 * heaps consume their argument: `merge(other)` leaves `other` throwing ConsumedError.
 * Never reuse a merged-away instance in the UI — rebuild it or swap the live instance.
 * `FibonacciHeap.push`/`PairingHeap.push` return a HeapHandle needed by `decreaseKey`;
 * keep handles in a module-level map for that method.
 */
import type { StructureGroup } from "../../registry/types.ts";
import { binaryHeap } from "./binary-heap.ts";
import { binomialHeap } from "./binomial-heap.ts";
import { bucketQueue } from "./bucket-queue.ts";
import { calendarQueue } from "./calendar-queue.ts";
import { daryHeap } from "./d-ary-heap.ts";
import { fibonacciHeap } from "./fibonacci-heap.ts";
import { indexedBinaryHeap } from "./indexed-binary-heap.ts";
import { pairingHeap } from "./pairing-heap.ts";
import { radixHeap } from "./radix-heap.ts";
import { sortedArrayHeap } from "./sorted-array-heap.ts";
import { timingWheel } from "./timing-wheel.ts";

export const group: StructureGroup = {
  module: "heaps",
  phase: 3,
  title: "Heaps",
  blurb:
    "Binary, d-ary, binomial, Fibonacci, pairing, indexed, bucket/radix and timer queues.",
  owner: "W3",
  structures: [
    binaryHeap,
    daryHeap,
    sortedArrayHeap,
    binomialHeap,
    pairingHeap,
    fibonacciHeap,
    indexedBinaryHeap,
    bucketQueue,
    radixHeap,
    calendarQueue,
    timingWheel,
  ],
};
