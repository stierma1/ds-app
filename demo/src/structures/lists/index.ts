/**
 * WORKSTREAM W1 — Phase 1: Lists, Trees & Graphs.
 *
 * `array-list.ts` is the W0 REFERENCE adapter and must not be rewritten.
 * W1 owns the remaining 15 lists structures: add files here and extend `structures`.
 * Target for this module: 16 (1 already registered).
 */
import type { StructureGroup } from "../../registry/types.ts";
import { arrayDeque } from "./array-deque.ts";
import { arrayList } from "./array-list.ts";
import { arrayQueue } from "./array-queue.ts";
import { arrayStack } from "./array-stack.ts";
import { circularList } from "./circular-list.ts";
import { cursorList } from "./cursor-list.ts";
import { doublyLinkedList } from "./doubly-linked-list.ts";
import { generalizedList } from "./generalized-list.ts";
import { linkedQueue } from "./linked-queue.ts";
import { orderMaintenanceList } from "./order-maintenance-list.ts";
import { orthogonalList } from "./orthogonal-list.ts";
import { singlyLinkedList } from "./singly-linked-list.ts";
import { sortedLinkedList } from "./sorted-linked-list.ts";
import { sortedList } from "./sorted-list.ts";
import { sparseMatrix } from "./sparse-matrix.ts";
import { xorLinkedList } from "./xor-linked-list.ts";

export const group: StructureGroup = {
  module: "lists",
  phase: 1,
  title: "Lists & Sequences",
  blurb:
    "Index-addressed arrays, deques, stacks, queues, linked lists, cursor and order-maintenance lists, sparse matrices.",
  owner: "W0",
  structures: [
    arrayList,
    arrayDeque,
    arrayStack,
    arrayQueue,
    linkedQueue,
    cursorList,
    singlyLinkedList,
    doublyLinkedList,
    circularList,
    xorLinkedList,
    sortedList,
    sortedLinkedList,
    orderMaintenanceList,
    sparseMatrix,
    generalizedList,
    orthogonalList,
  ],
};
