/**
 * WORKSTREAM W2 — Sets & Filters
 *
 * Owner: W2 builder (Sets & Filters). This file and every file under
 * demo/src/structures/sets/ belong to W2. Do not edit the shell, the registry
 * contract, shared viz, or another workstream's directory.
 *
 * Target for this module: 12 structures. HashSet is NOT registered here — it lives
 * in hash-tables and is registered exactly once, there.
 *
 * NOTES FOR THIS MODULE
 * The Bloom/cuckoo filters are NOT Containers: no toArray(), no iterator. They carry
 * `meta.state: "plain"` and are drawn from the bit/counter/bucket state that their
 * serialize() publishes. UnionFind/QuickUnion/WeightedUnionFind draw real parent
 * pointers (read-only — calling find() would compress the path and change the picture).
 */
import type { StructureGroup } from "../../registry/types.ts";

import { unionFind } from "./union-find.ts";
import { bitSet } from "./bitset.ts";
import { sortedArraySet } from "./sorted-array-set.ts";
import { intervalSet } from "./interval-set.ts";
import { quickFind } from "./quick-find.ts";
import { quickUnion } from "./quick-union.ts";
import { weightedUnionFind } from "./weighted-union-find.ts";
import {
  bloomFilter,
  countingBloomFilter,
  partitionedBloomFilter,
  scalableBloomFilter,
} from "./bloom-filter.ts";
import { cuckooFilter } from "./cuckoo-filter.ts";

export const group: StructureGroup = {
  module: "sets",
  phase: 2,
  title: "Sets & Filters",
  blurb:
    "Bit sets, interval sets, sorted array sets, union-find variants, Bloom and cuckoo filters.",
  owner: "W2",
  structures: [
    quickFind,
    quickUnion,
    unionFind,
    weightedUnionFind,
    bitSet,
    sortedArraySet,
    intervalSet,
    bloomFilter,
    partitionedBloomFilter,
    countingBloomFilter,
    scalableBloomFilter,
    cuckooFilter,
  ],
};
