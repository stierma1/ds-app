/**
 * WORKSTREAM W9 — Phase 7 — Integer-Key Structures
 *
 * Owner: W9 builder. This file and every file under demo/src/structures/integer-keys/
 * belong to W9.
 *
 * Module notes
 * ------------
 * The universe is bounded, which is the whole point: these beat comparison search trees only when
 * keys are machine integers and the universe is not much larger than n.
 *
 * Target structures (5), one file each, registered below in this order:
 *   - fusion-tree
 *   - integer-priority-queue
 *   - van-emde-boas-tree
 *   - x-fast-trie
 *   - y-fast-trie
 */
import type { StructureGroup } from "../../registry/types.ts";
import { fusionTree } from "./fusion-tree.ts";
import { integerPriorityQueue } from "./priority-queue.ts";
import { vanEmdeBoasTree } from "./van-emde-boas.ts";
import { xFastTrie } from "./x-fast-trie.ts";
import { yFastTrie } from "./y-fast-trie.ts";

export const group: StructureGroup = {
  module: "integer-keys",
  phase: 7,
  title: "Integer-Key Structures",
  blurb:
    "van Emde Boas trees, x-fast and y-fast tries, fusion trees and integer priority queues for bounded-universe keys in o(log n).",
  owner: "W9",
  structures: [fusionTree, integerPriorityQueue, vanEmdeBoasTree, xFastTrie, yFastTrie],
};
