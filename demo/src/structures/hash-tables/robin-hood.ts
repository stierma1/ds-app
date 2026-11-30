/**
 * RobinHood — linear probing with displacement: a newcomer that has probed further than the
 * resident it meets takes the slot, and the resident moves on. Deletion is backward-shift, so
 * there are no tombstones at all.
 *
 * The drawing reads the slot array (read-only) and shows each entry's probe distance; the last
 * lookup's search path is highlighted, including the early stop that Robin Hood allows.
 */
import { RobinHood } from "@ds/hash-tables/index.ts";
import { defineStructure } from "../../registry/types.ts";
import { renderBars, renderGrid } from "../../viz/index.ts";
import {
  compose,
  DEMO_CAPACITY,
  demoHash,
  deserializeStatic,
  fmt,
  hashOf,
  lastOp,
  loadLine,
  mapMethods,
  MAX_DRAW_CAPACITY,
  readSlots,
  shortLabel,
  STATE_GLYPH,
} from "./common.ts";
import type { BucketEntry, MapSurface } from "./common.ts";

const SEED_KEYS: readonly number[] = [3, 11, 19, 6, 14, 2, 35];
const MAX_LOAD = 0.9;

function distanceOf(index: number, hash: number, capacity: number): number {
  return (index - (hash & (capacity - 1)) + capacity) & (capacity - 1);
}

/** The search get() performs, including Robin Hood's "resident is closer to home" early stop. */
function searchPath(
  slots: readonly (BucketEntry | null)[],
  capacity: number,
  hash: number,
  key: unknown,
): { path: number[]; found: boolean; stoppedEarly: boolean } {
  const mask = capacity - 1;
  const path: number[] = [];
  let index = hash & mask;
  let distance = 0;
  for (let attempt = 0; attempt < capacity; attempt += 1) {
    const entry = slots[index];
    if (entry === null) {
      path.push(index);
      return { path, found: false, stoppedEarly: false };
    }
    if (distance > distanceOf(index, entry.hash ?? 0, capacity)) {
      return { path, found: false, stoppedEarly: true };
    }
    path.push(index);
    if (entry.hash === hash && Object.is(entry.key, key)) {
      return { path, found: true, stoppedEarly: false };
    }
    index = (index + 1) & mask;
    distance += 1;
  }
  return { path, found: false, stoppedEarly: false };
}

export function renderRobinHood(
  host: HTMLElement,
  map: MapSurface<unknown, unknown>,
  instance: object,
): void {
  const capacity = map.capacity;
  const slots = readSlots(instance);
  if (slots === null) {
    compose(host, [
      {
        title: `${loadLine(map.size, capacity, map.loadFactor)} · slot array not drawn`,
        render: (parent) =>
          renderGrid(
            parent,
            map.toArray().map(([key, value]) => [shortLabel(key), shortLabel(value)]),
            {
              headers: ["key", "value"],
              caption:
                capacity > MAX_DRAW_CAPACITY
                  ? `capacity ${capacity} is too large to enumerate here.`
                  : "This instance does not expose a readable slot array; showing the entry list.",
              emptyLabel: "empty table",
            },
          ),
      },
    ]);
    return;
  }

  const last = lastOp(instance);
  const hash = last === undefined || last.key === undefined ? null : hashOf(instance, last.key);
  const search =
    hash === null || last?.key === undefined
      ? null
      : searchPath(slots, capacity, hash, last.key);
  const path = search?.path ?? [];
  const pathSet = new Map<number, number>();
  path.forEach((index, position) => pathSet.set(index, position));

  const rows = slots.map((slot, index) => {
    if (slot === null) {
      return [String(index), STATE_GLYPH.empty, "—", "—", "", "", pathSet.has(index) ? `#${pathSet.get(index)}` : ""];
    }
    const slotHash = slot.hash ?? 0;
    return [
      String(index),
      STATE_GLYPH.occupied,
      shortLabel(slot.key),
      shortLabel(slot.value),
      String(slotHash & (capacity - 1)),
      String(distanceOf(index, slotHash, capacity)),
      pathSet.has(index) ? `#${pathSet.get(index)}` : "",
    ];
  });

  const caption =
    search === null
      ? "run get/has/delete to trace a search: home slot, then each displacement step."
      : `${last?.op}(${shortLabel(last?.key)}) · hash ${hash} · home ${(hash as number) & (capacity - 1)} · ${search.found ? "hit" : search.stoppedEarly ? "miss (stopped: resident is closer to home)" : "miss (empty slot)"} after ${search.path.length} slot${search.path.length === 1 ? "" : "s"}`;

  const distances = slots.map((slot, index) =>
    slot === null ? 0 : distanceOf(index, slot.hash ?? 0, capacity),
  );
  const histogram = new Array<number>(Math.min(capacity, 16)).fill(0);
  for (const distance of distances) {
    if (distance > 0) histogram[Math.min(distance, histogram.length - 1)] += 1;
  }

  compose(host, [
    {
      title: `${loadLine(map.size, capacity, map.loadFactor)} · no tombstones (backward-shift deletes)${last?.detail === undefined ? "" : ` · ${last.detail}`}`,
      render: (parent) =>
        renderGrid(parent, rows, {
          headers: ["slot", "state", "key", "value", "home", "dist", "search"],
          caption,
          highlightRows: path,
          maxRows: 64,
          emptyLabel: "no slots",
        }),
    },
    {
      title: "displaced entries by probe distance",
      render: (parent) =>
        renderBars(
          parent,
          histogram.map((count, distance) => ({
            value: count,
            label: String(distance),
            tone: distance >= 4 ? ("bad" as const) : distance >= 2 ? ("hot" as const) : ("normal" as const),
            caption: `${count} entr${count === 1 ? "y" : "ies"} at distance ${distance}`,
          })),
          {
            height: 130,
            caption:
              "Robin Hood's point: distances stay short and even, so misses terminate early instead of walking a long run.",
          },
        ),
    },
  ]);
}

export const robinHood = defineStructure<RobinHood<unknown, unknown>>({
  meta: {
    id: "robin-hood",
    name: "RobinHood",
    module: "hash-tables",
    phase: 2,
    family: "Open addressing (Robin Hood linear probe)",
    summary:
      "Linear-probing table with Robin Hood displacement — a newcomer that has travelled further than the resident takes its slot and pushes it on — plus backward-shift deletion, so there are no tombstones.",
    useCases:
      "RobinHood is the open-addressing table to reach for when the workload mixes inserts with deletes and the load factor runs hot. Because deletion shifts the rest of the cluster backwards instead of writing a tombstone, lookup times do not decay after heavy deleting the way LinearProbing's do, and there is no purge rehash to pay for. Displacement equalizes probe distances, which keeps the maximum and the variance of probe lengths small even near the load cap, and lets an unsuccessful lookup stop as soon as it meets a resident that is closer to home than the search has travelled. The costs are memory (one entry object per key instead of parallel arrays) and a fresh insert hashing the key twice. Choose it over LinearProbing whenever deletes are frequent; choose chaining when the load factor must exceed 1 or keys are expensive objects.",
    complexity: [
      { operation: "get / has", bound: "O(1) expected", note: "O(capacity) worst; misses may stop early" },
      { operation: "set", bound: "O(1) expected", note: "one lookup probe plus a placement probe that may shift a run" },
      { operation: "delete", bound: "O(1) expected", note: "backward-shift; O(cluster length), no tombstone" },
      { operation: "growth", bound: "O(n + capacity)", note: "doubles when size + 1 exceeds capacity × loadFactor" },
      { operation: "reserve", bound: "O(n + capacity)", note: "entry count; never shrinks" },
      { operation: "iteration", bound: "O(capacity)", note: "scans the slot array" },
    ],
    caveats: [
      "Costs one entry object per key: more memory and worse locality than the parallel-array probe tables.",
      "A fresh insert hashes the key twice (once to look it up, once to place it).",
      "Deletion shifts following entries one slot toward home, so a delete can cost O(cluster length) rather than O(1) pointer work.",
      "loadFactor must stay below 1, and capacity never shrinks after growth.",
    ],
    tags: ["hash table", "robin hood", "open addressing", "no tombstones", "low variance"],
  },

  factory: {
    create: () => {
      const table = new RobinHood<unknown, unknown>({
        capacity: DEMO_CAPACITY,
        loadFactor: MAX_LOAD,
        hash: demoHash,
      });
      for (const key of SEED_KEYS) table.set(key, key * 10);
      return table;
    },
    initialState:
      "7 integer keys at capacity 8, max load 0.90. Inserting 35 (home 3) stole slot 6 from key 6, which was pushed to slot 0 — the displacement is visible as dist > 0.",
  },

  methods: mapMethods<unknown, unknown>(),

  statics: [
    deserializeStatic("static deserialize<K, V>(json): RobinHood<K, V>", (json) => RobinHood.deserialize(json, { hash: demoHash }),
    ),
  ],

  visualizer: {
    view: "Slot array (with probe distance)",
    note: "Reads the slot array directly (read-only). dist is how far the entry sits from its home slot; highlighted rows are the last search path.",
    render(host, table) {
      renderRobinHood(host, table, table);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (table) => {
    const slots = readSlots(table);
    const capacity = table.capacity;
    let maxDistance = 0;
    let displaced = 0;
    let total = 0;
    for (let index = 0; index < (slots?.length ?? 0); index += 1) {
      const slot = slots?.[index] ?? null;
      if (slot === null) continue;
      const distance = distanceOf(index, slot.hash ?? 0, capacity);
      maxDistance = Math.max(maxDistance, distance);
      if (distance > 0) displaced += 1;
      total += distance + 1;
    }
    const last = lastOp(table);
    const hash = last === undefined || last.key === undefined ? null : hashOf(table, last.key);
    const search =
      slots === null || hash === null || last?.key === undefined
        ? null
        : searchPath(slots, capacity, hash, last.key);
    return [
      { label: "capacity", value: String(capacity) },
      {
        label: "fill ratio",
        value: fmt(capacity === 0 ? 0 : table.size / capacity, 3),
        hint: "size / capacity",
      },
      { label: "max load factor", value: fmt(table.loadFactor) },
      { label: "tombstones", value: "0", hint: "deletion shifts the cluster instead" },
      { label: "max probe distance", value: String(maxDistance) },
      {
        label: "mean probes (hit)",
        value: fmt(table.size === 0 ? 0 : total / table.size),
      },
      { label: "displaced entries", value: `${displaced} / ${table.size}` },
      {
        label: "last search",
        value:
          search === null
            ? "—"
            : `${search.path.length} slots ${search.found ? "→ hit" : search.stoppedEarly ? "→ early miss" : "→ miss"}`,
      },
    ];
  },
});
