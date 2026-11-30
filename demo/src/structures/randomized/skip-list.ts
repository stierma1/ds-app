/**
 * SkipList adapter — the best visualization in the randomized module.
 *
 * `SkipList` exposes `get level` / `get height` publicly, and keeps the real node chains in
 * its internal `_head` sentinel (`forward[i]` = next node at level i, `span[i]` = bottom-level
 * distance). The tower view reads those chains and draws the actual express lanes, so the
 * drawing is exact, not reconstructed. It degrades to an empty state if the internals are
 * ever renamed.
 */
import { SkipList } from "@ds/randomized/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { renderEmpty } from "../../viz/index.ts";
import {
  formatKeyList,
  isConsumed,
  orderedMapMethods,
} from "../balanced-trees/shared.ts";
import { FALLBACK_SEED, renderSkipTower, seedOf, skipLevels } from "./shared.ts";

const SEED_KEYS: readonly number[] = [50, 30, 70, 20, 40, 60, 80, 10, 25, 35, 45, 65];

const seedValue = (key: unknown): string => `v${String(key)}`;

function buildSeeded(seed: number): SkipList<unknown, unknown> {
  const list = new SkipList<unknown, unknown>(undefined, { rng: seed });
  for (const key of SEED_KEYS) list.set(key, seedValue(key));
  return list;
}

export const skipList = defineStructure<SkipList<unknown, unknown>>({
  meta: {
    id: "skip-list",
    name: "SkipList",
    module: "randomized",
    phase: 4,
    family: "Randomized level-linked list",
    summary:
      "Ordered map made of a hierarchy of linked lists: every key sits on level 0 and is promoted to level i+1 with probability 1/2, so search can skip over whole runs and costs O(log n) expected while updates touch only local pointers.",
    useCases:
      "The skip list is the ordered map to choose when concurrency or local pointer updates matter: insertion and deletion splice a handful of forward pointers at the node's levels instead of restructuring a tree, which is why lock-free and concurrent ordered maps (Java's ConcurrentSkipListMap, Redis sorted sets, LevelDB's memtable) are built on it. It also wins when you want level-wise range scans or ordered iteration while the structure is still being mutated, and its expected O(log n) bound needs no rotations, colours or rebalancing. The cost is memory: about two forward pointers per key on average, plus a head sentinel with MAX_LEVEL pointers. Compared with a treap the constants are larger and the shape is not a binary tree, but the update path is shorter and much easier to make concurrent. Choose a skip list for concurrent or range-scan-heavy ordered maps; choose a treap for a compact single-threaded expected-balanced tree; choose red-black for a worst-case guarantee.",
    complexity: [
      { operation: "search (get/has)", bound: "O(log n) expected", note: "descends from the top level; O(n) worst case" },
      { operation: "insert (set)", bound: "O(log n) expected", note: "level drawn from the seeded rng" },
      { operation: "delete", bound: "O(log n) expected" },
      { operation: "level / height", bound: "O(1)", note: "level is the highest active index; height = level + 1" },
      { operation: "at / indexOf", bound: "O(log n) expected", note: "forward spans store bottom-level distances" },
      { operation: "min / max", bound: "O(1) / O(log n)", note: "head→forward[0] is the minimum" },
      { operation: "predecessor / successor", bound: "O(log n) expected" },
      { operation: "range", bound: "O(log n + k)", note: "locate one endpoint, then walk level 0" },
      { operation: "iteration / toArray", bound: "O(n)", note: "level-0 walk, already sorted" },
      { operation: "serialize", bound: "O(n)", note: "levels and spans are not serialized" },
      { operation: "space", bound: "O(n) expected", note: "≈ 2 forward pointers per key" },
    ],
    caveats: [
      "Randomized levels make the bounds expected, not worst-case, and the seed is part of the demo state (shown in the State panel).",
      "Levels and spans are internal and not serialized: deserialize() rebuilds the list with fresh levels, so a round-trip can produce a different tower.",
      "The tower view reads the internal `_head` sentinel because the class exposes `level` but no node chains; if that layout ever changes the view falls back to an empty state rather than guessing.",
      "Levels are chosen once, at insertion; overwriting an existing value does not re-roll a level.",
      "undefined is rejected as a key or value; iterators are snapshots and throw ConcurrentModificationError if the list is mutated mid-iteration.",
    ],
    tags: ["skip list", "randomized", "ordered map", "levels", "range scan", "concurrent"],
  },

  factory: {
    create: (ctx) => buildSeeded(ctx.seed),
    initialState:
      "Seeded with keys 10, 20, 25, 30, 35, 40, 45, 50, 60, 65, 70, 80 (values \"v<key>\"), inserted as 50, 30, 70, 20, 40, 60, 80, 10, 25, 35, 45, 65. Levels are drawn from the shell's per-id seed (shown in the State panel), so the tower is reproducible.",
  },

  methods: [
    ...orderedMapMethods<SkipList<unknown, unknown>>(),
    {
      name: "level",
      signature: "get level(): number",
      doc: "Highest active level index: 0 when the list is empty, otherwise the number of the top express lane.",
      invoke: (list) => list.level,
      resultKind: "number",
      note: "Level 0 holds every key; each higher level is a sparser express lane.",
    },
    {
      name: "height",
      signature: "get height(): number",
      doc: "Number of active levels: 0 when empty, otherwise level + 1.",
      invoke: (list) => list.height,
      resultKind: "number",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<K, V>(json, compare?, options?): SkipList<K, V>",
      doc: "Rebuild from serialize() output; the level structure is re-drawn with a fixed fallback seed.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"SkipList","version":1,"entries":[[1,"a"]]}',
          description: "Serialized SkipList record; levels are re-drawn so the tower is reproducible.",
        },
      ],
      invoke: (args) => SkipList.deserialize(arg(args, 0, "json"), undefined, { rng: FALLBACK_SEED }),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Skip-list tower (real levels)",
    note:
      "This is the REAL structure: one row per level (top first), a box for every node promoted to that level, solid horizontal arrows for next pointers (express lanes skip columns), and dashed vertical arrows for down pointers. It is read from the list's internal head sentinel because SkipList exposes `level` but not its node chains; the bottom row is the complete ordered content, with ranks shown as #0…#n−1.",
    render(host, list) {
      if (isConsumed(list)) {
        renderEmpty(host, "instance unavailable — press Reset state");
        return;
      }
      const levels = skipLevels(list);
      if (levels === null) {
        renderEmpty(host, "skip-list level chains are not in the expected internal layout");
        return;
      }
      renderSkipTower(
        host,
        levels,
        `${list.size} keys · ${list.height} level${list.height === 1 ? "" : "s"} · p = 1/2 · seed ${seedOf(list)}`,
      );
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (list) => {
    if (isConsumed(list)) {
      return [{ label: "state", value: "unavailable — press Reset state" }];
    }
    const levels = skipLevels(list) ?? [];
    const bottom = levels.length === 0 ? [] : levels[levels.length - 1].keys;
    return [
      { label: "level (top index)", value: String(list.level), hint: "0 when empty; each level is a linked list" },
      { label: "height (levels)", value: String(list.height), hint: "level + 1" },
      { label: "size", value: String(list.size) },
      { label: "rng seed", value: seedOf(list), hint: "same seed + same inserts → same promotion pattern" },
      { label: "nodes per level (top→bottom)", value: levels.map((level) => `L${level.level}:${level.keys.length}`).join("  ") },
      { label: "keys (level 0)", value: formatKeyList(bottom, 16) },
      { label: "head / tail", value: bottom.length === 0 ? "—" : `${String(bottom[0])} … ${String(bottom[bottom.length - 1])}` },
    ];
  },
});
