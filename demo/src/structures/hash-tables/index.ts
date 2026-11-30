/**
 * WORKSTREAM W2 — Hash Tables & Sets
 *
 * Owner: W2 builder (Hash Tables). This file and every file under
 * demo/src/structures/hash-tables/ belong to W2. Do not edit the shell, the
 * registry contract, shared viz, or another workstream's directory.
 *
 * Target for this module: 13 structures. Currently registered: 13.
 *
 * NOTES FOR THIS MODULE
 * `PerfectHashing` has a PRIVATE constructor — build it with
 * `PerfectHashing.build(entries, options)` in the factory (and in a static if the
 * options are user-visible). Bucket views: `renderGrid`, or `renderBars` for load
 * per bucket. `SeparateChaining` and `HashMap` expose buckets; the open-addressing
 * tables expose only their public probe operations, so label those views as logical.
 *
 * What landed here: every adapter draws the real bucket/slot array (chaining and
 * RobinHood read the bucket field read-only; open addressing, coalesced, cuckoo and
 * extendible read the layout that serialize() publishes), plus the last operation's
 * chain or probe sequence computed from the stored hash function.
 */
import type { StructureGroup } from "../../registry/types.ts";

import { separateChaining } from "./separate-chaining.ts";
import { hashMap } from "./hash-map.ts";
import { orderedHashMap } from "./ordered-hash-map.ts";
import { linearProbing } from "./linear-probing.ts";
import { quadraticProbing } from "./quadratic-probing.ts";
import { doubleHashing } from "./double-hashing.ts";
import { coalescedHashing } from "./coalesced-hashing.ts";
import { robinHood } from "./robin-hood.ts";
import { cuckooHashing } from "./cuckoo-hashing.ts";
import { universalHashing } from "./universal-hashing.ts";
import { extendibleHashing } from "./extendible-hashing.ts";
import { perfectHashing } from "./perfect-hashing.ts";
import { hashSet } from "./hash-set.ts";

export const group: StructureGroup = {
  module: "hash-tables",
  phase: 2,
  title: "Hash Tables",
  blurb:
    "Separate chaining, open addressing, coalesced, cuckoo, robin hood, extendible, universal and perfect hashing.",
  owner: "W2",
  structures: [
    separateChaining,
    hashMap,
    orderedHashMap,
    linearProbing,
    quadraticProbing,
    doubleHashing,
    coalescedHashing,
    robinHood,
    cuckooHashing,
    universalHashing,
    extendibleHashing,
    perfectHashing,
    hashSet,
  ],
};
