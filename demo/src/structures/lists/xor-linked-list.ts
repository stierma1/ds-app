/**
 * XorLinkedList — arena of values plus one packed link word per node.
 *
 * The drawing shows the packed `prev ^ next` word and the prev/next ids decoded by
 * walking from the head, because that asymmetry (one word of storage, but a decode
 * needs the neighbour you came from) is the honest story of the structure.
 */
import { XorLinkedList } from "@ds/lists/index.ts";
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
  links: number[];
  freeNext: number[];
  freeHead: number;
  head: number;
  tail: number;
}

function readArena(list: XorLinkedList<unknown>): Arena | undefined {
  const values = readPrivateArray<unknown>(list, "_values");
  const links = readPrivateArray<number>(list, "_links");
  const freeNext = readPrivateArray<number>(list, "_freeNext");
  const freeHead = readPrivate<number>(list, "_freeHead");
  const head = readPrivate<number>(list, "_head");
  const tail = readPrivate<number>(list, "_tail");
  if (
    !values ||
    !links ||
    !freeNext ||
    typeof freeHead !== "number" ||
    typeof head !== "number" ||
    typeof tail !== "number"
  ) {
    return undefined;
  }
  return { values, links, freeNext, freeHead, head, tail };
}

interface DecodedNode {
  id: number;
  prev: number;
  next: number;
}

/** Decode the living chain exactly the way the class does: carry the id you came from. */
function decodeLive(arena: Arena, size: number): DecodedNode[] {
  const nodes: DecodedNode[] = [];
  let prev = 0;
  let id = arena.head;
  while (id !== 0 && nodes.length <= size) {
    const next = (arena.links[id - 1] ?? 0) ^ prev;
    nodes.push({ id, prev, next });
    prev = id;
    id = next;
  }
  return nodes;
}

function freeIds(arena: Arena): number[] {
  const ids: number[] = [];
  let id = arena.freeHead;
  while (id !== 0 && ids.length <= arena.values.length) {
    ids.push(id);
    id = arena.freeNext[id - 1] ?? 0;
  }
  return ids;
}

export const xorLinkedList = defineStructure<XorLinkedList<unknown>>({
  meta: {
    id: "xor-linked-list",
    name: "XorLinkedList",
    module: "lists",
    phase: 1,
    family: "XOR-linked arena list",
    summary:
      "Doubly linked list in which each node stores one link word — the XOR of its neighbours' cursor ids — halving link storage versus CursorList, at the cost of index-only access.",
    useCases:
      "XorLinkedList is a memory-density play: where CursorList needs two integers of link storage per node, this stores a single prev ^ next word, which is roughly 4-8 bytes saved per element in a typed-array-backed arena. That is worth it in embedded or cache-sensitive code, or when a very large number of short lists must fit in a fixed memory budget. The saving is paid for in access pattern: a link can only be decoded when you already know the id you arrived from, so there is no way to step from a bare id — every walk carries a (prev, id) pair, which rules out backward traversal without a second pass and makes the code harder to debug. Access is therefore strictly positional: ends are O(1), by-index work is O(min(index, n - index)) with one XOR per hop, and indexOf/slice/splice flatten to arrays exactly like the other linked lists. Prefer CursorList when two link words are affordable (it is simpler and allows unlink-by-node), and DoublyLinkedList when object-per-node allocation is acceptable. This one is for the case where the link words themselves are the bottleneck.",
    complexity: [
      { operation: "push / pop / unshift / shift", bound: "O(1)", note: "ends are known by id" },
      { operation: "get / set", bound: "O(min(index, n - index))", note: "XOR walk from the nearer end" },
      { operation: "insert / remove", bound: "O(1) at an end, else O(min(index, n - index))", note: "two link patches" },
      { operation: "first / last", bound: "O(1)" },
      { operation: "indexOf / lastIndexOf / slice", bound: "O(n)", note: "flattens to an array first" },
      { operation: "splice / reverse", bound: "O(n)", note: "rebuilds the arena" },
      { operation: "sort", bound: "O(n log n)" },
      { operation: "merge", bound: "O(m)" },
      { operation: "split", bound: "O(n)", note: "both halves rebuilt" },
      { operation: "toArray / iteration", bound: "O(n)", note: "one XOR per hop, carrying prev" },
      { operation: "validate", bound: "O(n²)", note: "cycle detection uses Array.includes per hop" },
    ],
    caveats: [
      "A link word cannot be decoded from a bare id: you must know the id you came from, so there is no backward step without a second forward pass.",
      "Access is positional only — there is no node handle or cursor lookup, unlike CursorList.",
      "The arena never shrinks: removed slots go on the free list and are reused.",
      "reverse/sort/splice/split rebuild the arena from a flat copy (O(n)).",
      "validate() is O(n²) on large lists because cycle detection scans an array on every hop.",
      "The arena arrays are private in the library; the visualizer reads them reflectively and says so.",
    ],
    tags: ["linked list", "xor", "arena", "memory", "free list", "doubly linked"],
  },

  factory: {
    create: () => {
      const list = new XorLinkedList<unknown>();
      for (const value of [5, 8, 13, 21, 34]) list.push(value);
      list.remove(1);
      return list;
    },
    initialState:
      "Seeded with 5, 8, 13, 21, 34, then index 1 removed: four nodes are live in five arena slots, slot 2 is on the free list, and every live link word is prev XOR next.",
  },

  methods: [
    ...(listLikeMethods<XorLinkedList<unknown>>("XorLinkedList") as ReturnType<
      typeof listLikeMethods<XorLinkedList<unknown>>
    >),
    ...containerMethods<XorLinkedList<unknown>>(),
  ],

  statics: [deserializeStatic("XorLinkedList", (json) => XorLinkedList.deserialize(json))],

  visualizer: {
    view: "XOR arena (packed link words)",
    note:
      "The arena, link words and free-list head are private in the library, so this table is read reflectively. `link` is the stored word prev XOR next; `prev`/`next` are decoded by walking from the head carrying the id you came from — the pointer trick that makes the packing work.",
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
      const live = decodeLive(arena, list.size);
      const free = new Set(freeIds(arena));
      const decoded = new Map(live.map((node) => [node.id, node]));
      const rows: GridValue[][] = [];
      const highlights: Array<readonly [number, number]> = [];
      for (let id = 1; id <= arena.values.length; id += 1) {
        const node = decoded.get(id);
        rows.push([
          node ? labelOf(arena.values[id - 1]) : "·",
          arena.links[id - 1] ?? 0,
          node ? node.prev : "—",
          node ? node.next : "—",
          node ? "live" : free.has(id) ? "free" : "orphan",
        ]);
        if (node) highlights.push([id - 1, 0], [id - 1, 1], [id - 1, 2], [id - 1, 3], [id - 1, 4]);
      }
      renderGrid(host, rows, {
        headers: ["value", "link (prev^next)", "prev", "next", "state"],
        rowHeaders: Array.from({ length: arena.values.length }, (_unused, index) => `#${index + 1}`),
        highlightCells: highlights,
        caption: `live order: ${
          live.length === 0
            ? "(empty)"
            : live.map((node) => labelOf(arena.values[node.id - 1])).join(" → ")
        } · free list: ${
          free.size === 0 ? "∅" : [...free].map((id) => `#${id}`).join(" → ")
        } · head #${arena.head === 0 ? "∅" : arena.head} · tail #${
          arena.tail === 0 ? "∅" : arena.tail
        }`,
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
      return [{ label: "arena", value: "not readable", hint: "private arena arrays are unavailable" }];
    }
    const live = decodeLive(arena, list.size);
    const free = freeIds(arena);
    return [
      { label: "arena slots", value: String(arena.values.length) },
      { label: "live slots", value: String(live.length) },
      { label: "free slots", value: String(free.length), hint: "recycled through the free list" },
      {
        label: "link words",
        value: `${arena.links.length} (one per slot)`,
        hint: "half of CursorList's two integers per node",
      },
      { label: "free-list head", value: arena.freeHead === 0 ? "∅" : `#${arena.freeHead}` },
      { label: "head / tail", value: `#${arena.head === 0 ? "∅" : arena.head} / #${arena.tail === 0 ? "∅" : arena.tail}` },
      { label: "version", value: String(list.version) },
    ];
  },
});
