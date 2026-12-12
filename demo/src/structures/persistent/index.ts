/**
 * WORKSTREAM W9 — Phase 7 — Persistent Structures
 *
 * Registered ids (6), in teaching order:
 *   - fully-persistent-map
 *   - partially-persistent-map
 *   - persistent-deque
 *   - persistent-list
 *   - persistent-map
 *   - persistent-vector
 *
 * Do not confuse persistence with concurrency: every version is an immutable
 * root, and old versions stay readable (and, for full persistence, updatable).
 * Each adapter reads the real `_root`/`_roots`/`_parents` AVL nodes and stamps
 * node `#id`s by object identity so shared vs copied nodes are literal.
 */
import type { StructureGroup } from "../../registry/types.ts";
import { fullyPersistentMap } from "./fully-persistent-map.ts";
import { partiallyPersistentMap } from "./partially-persistent-map.ts";
import { persistentDeque } from "./persistent-deque.ts";
import { persistentList } from "./persistent-list.ts";
import { persistentMap } from "./persistent-map.ts";
import { persistentVector } from "./persistent-vector.ts";

export const group: StructureGroup = {
  module: "persistent",
  phase: 7,
  title: "Persistent Structures",
  blurb:
    "Partially and fully persistent maps, lists, vectors and deques that keep every past version reachable after an update.",
  owner: "W9",
  structures: [
    fullyPersistentMap,
    partiallyPersistentMap,
    persistentDeque,
    persistentList,
    persistentMap,
    persistentVector,
  ],
};
