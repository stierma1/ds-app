/**
 * CursorList — linked list stored in parallel arrays.
 *
 * This adapter deliberately draws the cursor arena (slot, value, next, prev, free
 * flag) rather than the sequence: the free list and the 1-based cursor ids are the
 * whole point of the structure. The arena arrays are private, so they are read
 * reflectively and the view degrades to a logical strip when they are missing.
 */
import { CursorList } from "@ds/lists/index.ts";
import { defineStructure } from "../../registry/types.ts";
import { cellsFromValues, labelOf, renderGrid, renderSequence } from "../../viz/index.ts";
import type { GridValue } from "../../viz/index.ts";
import {
  containerMethods,
  deserializeStatic,
  listLikeMethods,
  readPrivate,
  readPrivateArray,
} from "./shared.ts";

interface Arena {
  values: unknown[];
  next: number[];
  prev: number[];
  freeHead: number;
  head: number;
  tail: number;
}

function readArena(list: CursorList<unknown>): Arena | undefined {
  const values = readPrivateArray<unknown>(list, "_values");
  const next = readPrivateArray<number>(list, "_next");
  const prev = readPrivateArray<number>(list, "_prev");
  const freeHead = readPrivate<number>(list, "_freeHead");
  const head = readPrivate<number>(list, "_head");
  const tail = readPrivate<number>(list, "_tail");
  if (
    !values ||
    !next ||
    !prev ||
    typeof freeHead !== "number" ||
    typeof head !== "number" ||
    typeof tail !== "number"
  ) {
    return undefined;
  }
  return { values, next, prev, freeHead, head, tail };
}

/** 1-based cursor ids of the live chain, in list order. */
function liveIds(arena: Arena, size: number): number[] {
  const ids: number[] = [];
  let id = arena.head;
  while (id !== 0 && ids.length <= size) {
    ids.push(id);
    id = arena.next[id - 1] ?? 0;
  }
  return ids;
}

/** 1-based cursor ids on the free list (the free chain reuses `_next`). */
function freeIds(arena: Arena): number[] {
  const ids: number[] = [];
  let id = arena.freeHead;
  while (id !== 0 && ids.length <= arena.values.length) {
    ids.push(id);
    id = arena.next[id - 1] ?? 0;
  }
  return ids;
}

export const cursorList = defineStructure<CursorList<unknown>>({
  meta: {
    id: "cursor-list",
    name: "CursorList",
    module: "lists",
    phase: 1,
    family: "Cursor-based linked list",
    summary:
      "Doubly linked list stored in three parallel arrays (value, next, prev) addressed by 1-based integer cursors, with a free list that recycles removed slots.",
    useCases:
      "CursorList gives the asymptotic profile of DoublyLinkedList — O(1) at both ends and O(min(index, n - index)) by-index access — without allocating a node object per element. That matters in memory-constrained or allocation-sensitive settings (thousands of small lists, engines without a compacting GC, or a hot loop where per-node overhead dominates), because three numbers per element replace an object header, two references and a value slot. Removed slots go on a free list and the very next insert reuses them, so steady-state churn does not grow the arena. The trade-off is that the arena never shrinks on its own: after a spike, the arrays keep their peak length until clear() or a rebuild, whereas DoublyLinkedList returns freed nodes to the garbage collector. It is also strictly less ergonomic — every operation is an integer index into parallel arrays, and reverse/sort/splice/split rebuild the whole arena (O(n)) where DoublyLinkedList relinks. Use CursorList when allocation count or memory density is the constraint, and DoublyLinkedList otherwise.",
    complexity: [
      { operation: "push / pop / unshift / shift", bound: "O(1)", note: "relink at head or tail, recycle a slot" },
      { operation: "get / set", bound: "O(min(index, n - index))", note: "walks from the nearer end" },
      { operation: "insert", bound: "O(1) at an end, else O(min(index, n - index))", note: "plus O(1) slot allocation" },
      { operation: "remove", bound: "O(1) at an end, else O(min(index, n - index))", note: "slot goes on the free list" },
      { operation: "first / last", bound: "O(1)" },
      { operation: "indexOf / lastIndexOf", bound: "O(n)", note: "copies to an array before scanning" },
      { operation: "slice", bound: "O(n)", note: "copies the whole list" },
      { operation: "splice / reverse", bound: "O(n)", note: "flattens and rebuilds the arena" },
      { operation: "sort", bound: "O(n log n)" },
      { operation: "merge", bound: "O(m)", note: "m = incoming values" },
      { operation: "split", bound: "O(n)", note: "both halves rebuilt" },
      { operation: "toArray / iteration / validate", bound: "O(n)" },
      { operation: "clear", bound: "O(1)", note: "drops the arena arrays" },
    ],
    caveats: [
      "The arena never shrinks: remove() frees a slot onto the free list, so peak capacity is retained until clear() or a rebuild.",
      "reverse/sort/splice/split rebuild the whole arena (new cursor ids); a cursor id is only meaningful for the current arena state.",
      "Every by-index operation is a walk from the nearer end — there is no O(1) random access.",
      "undefined is rejected as an element value; a free slot's value is undefined by design.",
      "The cursor arrays are private in the library; the visualizer reads them reflectively and says so.",
    ],
    tags: ["linked list", "cursor", "arena", "free list", "array-backed", "doubly linked"],
  },

  factory: {
    create: () => {
      const list = new CursorList<unknown>();
      for (const value of [3, 1, 4, 1, 5, 9, 2]) list.push(value);
      list.remove(2);
      return list;
    },
    initialState:
      "Seeded with 3, 1, 4, 1, 5, 9, 2, then index 2 removed: six values are live across seven arena slots and slot 3 sits on the free list.",
  },

  methods: [
    ...(listLikeMethods<CursorList<unknown>>("CursorList") as ReturnType<
      typeof listLikeMethods<CursorList<unknown>>
    >),
    ...containerMethods<CursorList<unknown>>(),
  ],

  statics: [deserializeStatic("CursorList", (json) => CursorList.deserialize(json))],

  visualizer: {
    view: "Cursor arena + free list",
    note:
      "The arena arrays, head/tail cursors and free-list head are private in the library, so this table is read reflectively. Ids are 1-based; a free slot's next cell is its link in the free chain.",
    render(host, list) {
      const arena = readArena(list);
      if (!arena) {
        renderSequence(host, cellsFromValues(list.toArray()), {
          maxCells: 40,
          caption: `logical order · ${list.size} element(s) · arena not readable, showing toArray()`,
          emptyLabel: "empty list",
        });
        return;
      }
      const live = liveIds(arena, list.size);
      const free = freeIds(arena);
      const liveSet = new Set(live);
      const freeSet = new Set(free);
      const slots = arena.values.length;
      const rows: GridValue[][] = [];
      const highlights: Array<readonly [number, number]> = [];
      for (let id = 1; id <= slots; id += 1) {
        const isLive = liveSet.has(id);
        const isFree = freeSet.has(id);
        rows.push([
          isLive ? labelOf(arena.values[id - 1]) : "·",
          arena.next[id - 1] ?? 0,
          arena.prev[id - 1] ?? 0,
          isLive ? "live" : isFree ? "free" : "orphan",
        ]);
        if (isLive) {
          highlights.push([id - 1, 0], [id - 1, 1], [id - 1, 2], [id - 1, 3]);
        }
      }
      renderGrid(host, rows, {
        headers: ["value", "next", "prev", "state"],
        rowHeaders: Array.from({ length: slots }, (_unused, index) => `#${index + 1}`),
        highlightCells: highlights,
        caption: `live order: ${
          live.length === 0 ? "(empty)" : live.map((id) => labelOf(arena.values[id - 1])).join(" → ")
        } · free list: ${free.length === 0 ? "∅" : free.map((id) => `#${id}`).join(" → ")} · ${slots} slot(s), ${live.length} live`,
        maxRows: 40,
        emptyLabel: "empty arena",
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (list) => {
    const arena = readArena(list);
    if (!arena) {
      return [{ label: "arena", value: "not readable", hint: "private cursor arrays are unavailable" }];
    }
    const live = liveIds(arena, list.size);
    const free = freeIds(arena);
    return [
      { label: "arena slots", value: String(arena.values.length), hint: "never shrinks on remove()" },
      { label: "live slots", value: String(live.length) },
      { label: "free slots", value: String(free.length), hint: "recycled by the next insert" },
      { label: "free-list head", value: arena.freeHead === 0 ? "∅" : `#${arena.freeHead}` },
      { label: "head cursor", value: arena.head === 0 ? "∅" : `#${arena.head}` },
      { label: "tail cursor", value: arena.tail === 0 ? "∅" : `#${arena.tail}` },
      { label: "version", value: String(list.version) },
    ];
  },
});
