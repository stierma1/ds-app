/**
 * PHASE 7 — PersistentList adapter (id `persistent-list`).
 *
 * A persistent singly linked list is nothing but shared cons cells. The page
 * walks the real `_head` chain of every retained list version and stamps each
 * cell with an `#id`, so "push allocates exactly one cell and shares its whole
 * tail" is a picture rather than a claim: the newest row has one hot cell and
 * every other cell repeats an id from the row above.
 */
import { PersistentList } from "@ds/persistent/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { VizContext } from "../../registry/types.ts";
import {
  chainOf,
  intParam,
  linkInstance,
  valueParam,
} from "./shared.ts";
import type { CellRowSpec } from "../interval-trees/one-d.ts";
import { renderCells } from "../interval-trees/one-d.ts";

interface Cell {
  value: unknown;
  next: Cell | null;
  size: number;
}

type List = PersistentList<string>;

function headOf(list: object): Cell | null {
  const head = (list as { _head?: unknown })._head;
  return typeof head === "object" && head !== null && "value" in head ? (head as Cell) : null;
}

function cellsOf(list: object): Cell[] {
  const cells: Cell[] = [];
  for (let cell = headOf(list); cell !== null; cell = cell.next) {
    cells.push(cell);
  }
  return cells;
}

/** Assign cell ids oldest version first, so shared cells keep one id. */
function assignCellIds(lists: readonly object[]): Map<Cell, number> {
  const ids = new Map<Cell, number>();
  let next = 1;
  for (const list of lists) {
    for (const cell of cellsOf(list)) {
      if (!ids.has(cell)) {
        ids.set(cell, next);
        next += 1;
      }
    }
  }
  return ids;
}

function paint(host: HTMLElement, list: List, ctx: VizContext): void {
  host.replaceChildren();
  const chain = chainOf(list);
  const versions = [...chain].reverse();
  const ids = assignCellIds(versions);
  const rows: CellRowSpec[] = versions.map((version, index) => {
    const cells = cellsOf(version);
    const parent = index > 0 ? new Set(cellsOf(versions[index - 1] as object)) : new Set<Cell>();
    return {
      label: `v${index} n=${cells.length}`,
      cells: cells.map((cell) => ({
        text: `${String(cell.value)} #${ids.get(cell) ?? 0}`,
        tone: parent.has(cell) ? ("dim" as const) : ("hot" as const),
        title: `cell #${ids.get(cell) ?? 0} · chain length below including this cell: ${cell.size}`,
      })),
    };
  });
  const newest = cellsOf(list);
  const distinct = ids.size;
  const stored = versions.reduce((total, version) => total + cellsOf(version).length, 0);

  renderCells(host, {
    caption: `${versions.length} list versions · newest v${versions.length - 1} has ${newest.length} cells; hot cells are new allocations, dim cells are shared with the previous version · ${distinct} cells hold ${stored} slots`,
    rows,
    colLabels: Array.from({ length: Math.max(0, ...rows.map((row) => row.cells.length)) }, (_unused, index) => `i=${index}`),
    minWidth: 520,
  });

  const facts = document.createElement("div");
  facts.textContent = `head → ${newest.map((cell) => String(cell.value)).join(" → ") || "(empty)"}   ·   push prepends in O(1); pop drops the head and shares the rest.`;
  facts.setAttribute("style", "font-size:11px;color:#93a1b1;padding:4px 6px;font-family:ui-monospace,Menlo,monospace");
  host.append(facts);
}

export const persistentList = defineStructure<List>({
  meta: {
    id: "persistent-list",
    name: "PersistentList",
    module: "persistent",
    phase: 7,
    family: "Immutable cons list",
    summary:
      "A persistent singly linked list: push prepends one new cons cell, pop returns the tail, and every version shares the entire untouched suffix.",
    useCases:
      "The canonical cheap snapshot: undo stacks, parser backtracking, free-monoid accumulators and immutable event logs all want O(1) push plus an old value that never changes. Because the tail is literally the same chain of cells, a thousand snapshots of a growing list cost one cell each — the trade-off against an array-backed list is that random access is O(i) instead of O(1) and cache locality is poor. Compared with a persistent vector, the list wins on simplicity and O(1) push/pop at the head but loses positional reads and append; use it when you only ever consume the newest end. `push` prepends, so iteration is newest-first — the opposite of an append-only log's usual reading order.",
    complexity: [
      { operation: "push", bound: "O(1)", note: "allocates exactly one cons cell" },
      { operation: "pop", bound: "O(1)", note: "returns the shared tail; empty returns the receiver" },
      { operation: "peek", bound: "O(1)" },
      { operation: "get(i)", bound: "O(i)", note: "walks from the head; no indexing array" },
      { operation: "toArray / iterate", bound: "O(n)" },
      { operation: "space per version", bound: "O(1) cells", note: "the whole tail is shared" },
    ],
    caveats: [
      "`push` prepends, so `toArray()` is newest-first; an append-style log needs a reverse or a different structure.",
      "`get(i)` is O(i) — this is not an indexed sequence.",
      "`clear()` throws `UnsupportedError`: there is no in-place mutation, use `PersistentList.empty()`.",
      "Cons cells live as long as any version that reaches them, so a retained snapshot pins the whole suffix in memory.",
    ],
    tags: ["persistent", "cons list", "linked list", "immutable", "structural sharing", "undo"],
  },

  factory: {
    create: (ctx) => {
      const words = ["alpha", "beta", "gamma", "delta", "epsilon"];
      let list = PersistentList.empty<string>();
      const chain: List[] = [list];
      for (let index = 0; index < 4; index++) {
        list = list.push(words[(index + ctx.seed) % words.length] as string);
        chain.push(list);
      }
      for (let index = 1; index < chain.length; index++) {
        linkInstance(chain[index], chain[index - 1]);
      }
      return list;
    },
    initialState:
      "five versions of a cons list built by four pushes (v0 empty, head = most recent push). Each version is one new cell plus the shared tail, which is exactly what the rows show.",
  },

  methods: [
    {
      name: "push",
      signature: "push(value: T): PersistentList<T>",
      doc: "Return a new list with `value` at the head, sharing this list's entire chain.",
      params: [valueParam("value", "Value to prepend.")],
      invoke: (list, args) => {
        const next = list.push(arg<string>(args, 0, "value"));
        linkInstance(next, list);
        return next;
      },
      resultKind: "this",
      returnsInstance: true,
    },
    {
      name: "pop",
      signature: "pop(): PersistentList<T>",
      doc: "Return the tail; popping an empty list returns the receiver unchanged.",
      invoke: (list) => {
        const next = list.pop();
        linkInstance(next, list);
        return next;
      },
      resultKind: "this",
      returnsInstance: true,
    },
    {
      name: "peek",
      signature: "peek(): T | undefined",
      doc: "The most recently pushed value.",
      invoke: (list) => list.peek(),
      resultKind: "scalar",
    },
    {
      name: "get",
      signature: "get(index: number): T | undefined",
      doc: "Positional read from the head; O(index) and undefined past the end.",
      params: [intParam("index", "number", "0-based distance from the head.", "0")],
      invoke: (list, args) => list.get(arg<number>(args, 0, "index")),
      resultKind: "scalar",
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Number of values in this version.",
      invoke: (list) => list.size,
      resultKind: "number",
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True for the empty list.",
      invoke: (list) => list.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "All values head-first (newest first).",
      invoke: (list) => list.toArray(),
      resultKind: "list",
      formatResult: (value) => (Array.isArray(value) ? value.map(String).join(" → ") : String(value)),
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Immutable structures have no in-place clear; this always throws UnsupportedError.",
      invoke: (list) => list.clear(),
      resultKind: "void",
      runnable: false,
      note: "Documented to throw: use PersistentList.empty() instead.",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Walk the chain checking cells, cached sizes and cycle freedom.",
      invoke: (list) => list.validate(),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit the values head-first as JSON.",
      invoke: (list) => list.serialize(),
      resultKind: "string",
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Iterate a head-first snapshot.",
      invoke: (list) => list[Symbol.iterator](),
      resultKind: "iterator",
    },
  ],

  statics: [
    {
      name: "empty",
      signature: "static empty<T>(): PersistentList<T>",
      doc: "The empty list (the shared root of every chain).",
      invoke: () => PersistentList.empty<string>(),
      returnsInstance: true,
    },
    {
      name: "from",
      signature: "static from<T>(values: Iterable<T>): PersistentList<T>",
      doc: "Build a list from values; the first element becomes the head.",
      params: [
        {
          name: "values",
          type: "T[]",
          required: true,
          kind: "json",
          placeholder: '["a","b","c"]',
          description: "JSON array; the first value ends up at the head.",
        },
      ],
      invoke: (args) => PersistentList.from<string>(args[0] as string[]),
      returnsInstance: true,
    },
    {
      name: "deserialize",
      signature: "static deserialize<T>(json: unknown): PersistentList<T>",
      doc: "Rebuild a list from serialize() output.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"PersistentList","values":["a","b"]}',
          description: "Serialized PersistentList record.",
        },
      ],
      invoke: (args) => PersistentList.deserialize<string>(args[0]),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Shared cons-cell rows",
    note: "Real structure: every row is the live `_head` chain of one retained list version, and cell `#id`s are object identities assigned across versions. A dim cell is the same object as the cell above it; a hot cell is the one allocation that push (or pop) made.",
    render(host, list, ctx) {
      paint(host, list, ctx);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (list) => {
    const chain = chainOf(list);
    const versions = [...chain].reverse();
    const stored = versions.reduce((total, version) => total + cellsOf(version).length, 0);
    const newest = cellsOf(list);
    return [
      { label: "size", value: String(list.size) },
      { label: "versions retained", value: String(chain.length), hint: "the library exposes only the head; the page keeps the chain" },
      { label: "distinct cells", value: String(assignCellIds(versions).size) },
      { label: "shared slots", value: `${stored - assignCellIds(versions).size} / ${stored}` },
      { label: "head", value: newest.length === 0 ? "(empty)" : String(newest[0]?.value) },
      { label: "last cell", value: newest.length === 0 ? "—" : String(newest[newest.length - 1]?.value) },
    ];
  },
});
