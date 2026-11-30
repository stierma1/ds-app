/**
 * CoalescedHashing — open addressing where collisions are linked through a parallel `next` array
 * instead of being re-probed. A new collider takes the next empty cell found by a roving cursor, so
 * chains from different home slots merge (they coalesce) — which the drawing makes visible.
 */
import { CoalescedHashing } from "@ds/hash-tables/index.ts";
import { defineStructure } from "../../registry/types.ts";
import { renderGrid } from "../../viz/index.ts";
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
  readLayoutRecord,
  shortLabel,
  STATE_GLYPH,
} from "./common.ts";
import type { MapSurface } from "./common.ts";

const SEED_KEYS: readonly number[] = [3, 11, 19, 6, 14, 1];
const MAX_LOAD = 0.9;

interface CoalescedSlot {
  index: number;
  state: "occupied" | "empty" | "deleted";
  key?: unknown;
  value?: unknown;
  hash?: number;
  next: number;
}

interface CoalescedView {
  slots: CoalescedSlot[];
  freeCursor: number;
}

const STATE_NAMES = ["empty", "occupied", "deleted"] as const;

function readCoalesced(instance: object, capacity: number): CoalescedView | null {
  const layout = readLayoutRecord(instance, capacity);
  if (layout === null) return null;
  const states = layout.states;
  const links = layout.links;
  const entries = layout.entries;
  const freeCursor = layout.freeCursor;
  if (!Array.isArray(states) || !Array.isArray(links) || !Array.isArray(entries)) return null;
  if (states.length !== capacity) return null;
  const slots: CoalescedSlot[] = states.map((state, index) => ({
    index,
    state: STATE_NAMES[state as number] ?? "empty",
    next: -1,
  }));
  for (const link of links) {
    if (!Array.isArray(link) || link.length !== 2) return null;
    const slot = slots[link[0] as number];
    if (slot === undefined) return null;
    slot.next = link[1] as number;
  }
  for (const entry of entries) {
    if (!Array.isArray(entry) || entry.length !== 4) return null;
    const slot = slots[entry[0] as number];
    if (slot === undefined) return null;
    slot.key = entry[1];
    slot.value = entry[2];
    slot.hash = entry[3] as number;
  }
  return { slots, freeCursor: typeof freeCursor === "number" ? freeCursor : -1 };
}

/** Follow `next` from a key's home slot, exactly as get() does. */
function chainOf(
  view: CoalescedView,
  hash: number,
  key: unknown,
  capacity: number,
): { path: number[]; found: boolean } {
  const path: number[] = [];
  let index = hash & (capacity - 1);
  let guard = 0;
  while (index !== -1 && guard <= capacity) {
    path.push(index);
    const slot = view.slots[index];
    if (slot === undefined) break;
    if (slot.state === "occupied" && slot.hash === hash && Object.is(slot.key, key)) {
      return { path, found: true };
    }
    index = slot.next;
    guard += 1;
  }
  return { path, found: false };
}

function longestChain(view: CoalescedView, capacity: number): number {
  let longest = 0;
  for (const slot of view.slots) {
    if (slot.state === "empty") continue;
    const home = (slot.hash ?? 0) & (capacity - 1);
    let index = home;
    let length = 0;
    while (index !== -1 && length <= capacity) {
      length += 1;
      index = view.slots[index]?.next ?? -1;
    }
    longest = Math.max(longest, length);
  }
  return longest;
}

export function renderCoalesced(
  host: HTMLElement,
  map: MapSurface<unknown, unknown>,
  instance: object,
): void {
  const capacity = map.capacity;
  const view = readCoalesced(instance, capacity);
  if (view === null) {
    compose(host, [
      {
        title: `${loadLine(map.size, capacity, map.loadFactor)} · slot array not drawn`,
        render: (parent) =>
          renderGrid(
            parent,
            [[String(map.size), String(capacity)]],
            {
              headers: ["size", "capacity"],
              caption:
                capacity > MAX_DRAW_CAPACITY
                  ? `capacity ${capacity} is too large to enumerate here.`
                  : "This instance does not expose a readable layout.",
              emptyLabel: "empty table",
            },
          ),
      },
    ]);
    return;
  }

  const last = lastOp(instance);
  const hash = last === undefined || last.key === undefined ? null : hashOf(instance, last.key);
  const chain =
    hash === null || last?.key === undefined
      ? null
      : chainOf(view, hash, last.key, capacity);
  const path = chain?.path ?? [];
  const pathSet = new Map<number, number>();
  path.forEach((index, position) => pathSet.set(index, position));

  const rows = view.slots.map((slot) => [
    String(slot.index),
    slot.state === "deleted" ? STATE_GLYPH.tombstone : STATE_GLYPH[slot.state],
    slot.key === undefined ? "—" : shortLabel(slot.key),
    slot.value === undefined ? "—" : shortLabel(slot.value),
    slot.hash === undefined ? "" : String(slot.hash & (capacity - 1)),
    slot.next === -1 ? "—" : String(slot.next),
    pathSet.has(slot.index) ? `#${pathSet.get(slot.index)}` : "",
  ]);

  const caption =
    hash === null
      ? "run get/set/has to highlight the next-chain it follows"
      : `${last?.op}(${shortLabel(last?.key)}) · hash ${hash} · home ${hash & (capacity - 1)} · chain ${path.join(" → ") || "—"} · ${chain?.found === true ? "hit" : "miss"}`;

  const deleted = view.slots.filter((slot) => slot.state === "deleted").length;

  compose(host, [
    {
      title: `${loadLine(map.size, capacity, map.loadFactor)} · ${deleted} deleted cell${deleted === 1 ? "" : "s"} · free cursor ${view.freeCursor}${last?.detail === undefined ? "" : ` · ${last.detail}`}`,
      render: (parent) =>
        renderGrid(parent, rows, {
          headers: ["slot", "state", "key", "value", "home", "next", "chain"],
          caption,
          highlightRows: path,
          maxRows: 64,
          emptyLabel: "no slots",
        }),
    },
    {
      title: "how a collider is placed",
      render: (parent) =>
        renderGrid(
          parent,
          [
            ["home cell", "the first entry with this hash takes its home slot directly"],
            ["collision", "walk the whole home chain, then append the new entry to the next EMPTY cell found by the roving cursor"],
            ["coalescing", "that empty cell may belong to another home slot's chain, so the two chains merge and share a tail"],
            ["delete", "marks the cell × but keeps its link; the cell is only reused when it is a later key's home"],
          ],
          { headers: ["case", "behaviour"] },
        ),
    },
  ]);
}

export const coalescedHashing = defineStructure<CoalescedHashing<unknown, unknown>>({
  meta: {
    id: "coalesced-hashing",
    name: "CoalescedHashing",
    module: "hash-tables",
    phase: 2,
    family: "Open addressing with linked chains",
    summary:
      "Open-addressing table whose collisions are linked through a parallel next-index array rather than re-probed: a new collider takes the next empty cell and is spliced onto its home chain.",
    useCases:
      "Coalesced hashing is a deliberate hybrid: it keeps the compact parallel-array storage of open addressing but follows index links like chaining, so a lookup costs one index hop per colliding entry instead of a probe sequence. That makes it attractive when the table is memory-mapped or serialized and you want no per-bucket arrays and no tombstones, while still avoiding the cache-unfriendly scatter of double hashing. The trade-off is that chains from different home slots merge — the second collision in a region can attach to a chain it did not start — so a hot home slot makes other keys pay for its tail. Deleted cells keep their link and count toward the load factor until a rehash, exactly like tombstones. Prefer SeparateChaining when you want clean per-bucket deletion, or LinearProbing when you want the simplest probe arithmetic. Choose coalesced hashing for a compact, serializable table with predictable link-walk lookups.",
    complexity: [
      { operation: "get / has", bound: "O(1) expected", note: "O(n) worst along one merged chain" },
      { operation: "set", bound: "O(1) expected", note: "walks the home chain, then the free-slot cursor (amortized O(1))" },
      { operation: "delete", bound: "O(1) expected", note: "marks the cell deleted but keeps its link" },
      { operation: "purge / growth", bound: "O(n + capacity)" },
      { operation: "reserve", bound: "O(n + capacity)", note: "entry count; also drops deleted cells" },
      { operation: "iteration", bound: "O(n + capacity)" },
    ],
    caveats: [
      "Chains merge: an entry appended to another home slot's chain lengthens lookups for keys that never collided.",
      "Deleted cells keep their next link, count toward the load factor, and are only reused when they are a later key's home slot.",
      "The roving free-slot cursor makes a single insert potentially sweep the whole array, even though it is amortized O(1).",
      "Capacity never shrinks, and a poor hash produces one long merged chain with O(n) lookups.",
    ],
    tags: ["hash table", "coalesced hashing", "linked chains", "open addressing", "compact"],
  },

  factory: {
    create: () => {
      const table = new CoalescedHashing<unknown, unknown>({
        capacity: DEMO_CAPACITY,
        loadFactor: MAX_LOAD,
        hash: demoHash,
      });
      for (const key of SEED_KEYS) table.set(key, key * 10);
      return table;
    },
    initialState:
      "6 integer keys at capacity 8, max load 0.90. 3/11/19 share home 3 and are linked 3→0→1; key 1 has home 1, which 19 already occupies, so key 1 is appended at slot 4 and the chain from home 1 is 1→4 — 19's chain now runs 3→0→1→4.",
  },

  methods: mapMethods<unknown, unknown>(),

  statics: [
    deserializeStatic("static deserialize<K, V>(json): CoalescedHashing<K, V>", (json) => CoalescedHashing.deserialize(json, { hash: demoHash }),
    ),
  ],

  visualizer: {
    view: "Slot array + next links",
    note: "Draws the real slot array and next-index array from serialize(): the chain column numbers each hop the last lookup followed.",
    render(host, table) {
      renderCoalesced(host, table, table);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (table) => {
    const view = readCoalesced(table, table.capacity);
    const deleted = view === null ? 0 : view.slots.filter((slot) => slot.state === "deleted").length;
    const last = lastOp(table);
    const hash = last === undefined || last.key === undefined ? null : hashOf(table, last.key);
    const chain =
      view === null || hash === null || last?.key === undefined
        ? null
        : chainOf(view, hash, last.key, table.capacity);
    return [
      { label: "capacity", value: String(table.capacity) },
      {
        label: "fill ratio",
        value: fmt(table.capacity === 0 ? 0 : table.size / table.capacity, 3),
        hint: "size / capacity",
      },
      { label: "max load factor", value: fmt(table.loadFactor) },
      { label: "deleted cells", value: String(deleted), hint: "kept in the chain until a rehash" },
      {
        label: "longest chain",
        value: view === null ? "—" : String(longestChain(view, table.capacity)),
        hint: "merged chains can be longer than any one home slot's collisions",
      },
      { label: "free cursor", value: view === null ? "—" : String(view.freeCursor) },
      {
        label: "last chain",
        value: chain === null ? "—" : `${chain.path.length} hops ${chain.found ? "→ hit" : "→ miss"}`,
      },
    ];
  },
});
