/**
 * PHASE 7 — PersistentDeque adapter (id `persistent-deque`).
 *
 * Okasaki's real-time deque is two lazy streams (`_front` and `_back`) plus
 * cached half sizes and a schedule per half. The streams memoise their
 * suspensions, and their internal cells are not part of the public surface, so
 * the contents are read through `toArray()` and the halves are split with the
 * real `_frontSize`/`_backSize`; the `note` says so. Sharing between versions is
 * measured by comparing consecutive retained arrays (common prefix and suffix),
 * which is exactly the cells an endpoint update did not need to touch.
 */
import { PersistentDeque } from "@ds/persistent/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { VizContext } from "../../registry/types.ts";
import {
  chainOf,
  linkInstance,
  seededInts,
  valueParam,
} from "./shared.ts";
import type { CellRowSpec } from "../interval-trees/one-d.ts";
import { renderCells } from "../interval-trees/one-d.ts";

interface DequeView {
  _frontSize: number;
  _backSize: number;
}

type Deque = PersistentDeque<number>;

function viewOf(deque: object): DequeView {
  const view = deque as unknown as Partial<DequeView>;
  return {
    _frontSize: typeof view._frontSize === "number" ? view._frontSize : 0,
    _backSize: typeof view._backSize === "number" ? view._backSize : 0,
  };
}

/** Longest common prefix and suffix of two arrays (used to measure sharing). */
function sharedEdges(a: readonly number[], b: readonly number[]): { prefix: number; suffix: number } {
  let prefix = 0;
  while (prefix < a.length && prefix < b.length && a[prefix] === b[prefix]) prefix++;
  let suffix = 0;
  while (
    suffix < a.length - prefix &&
    suffix < b.length - prefix &&
    a[a.length - 1 - suffix] === b[b.length - 1 - suffix]
  ) {
    suffix++;
  }
  return { prefix, suffix };
}

function paint(host: HTMLElement, deque: Deque, ctx: VizContext): void {
  host.replaceChildren();
  const chain = chainOf(deque);
  const versions = [...chain].reverse();
  const arrays = versions.map((version) => (version as Deque).toArray());
  const rows: CellRowSpec[] = versions.map((version, index) => {
    const values = arrays[index] as number[];
    const view = viewOf(version);
    const parent = index > 0 ? (arrays[index - 1] as number[]) : [];
    const shared = index > 0 ? sharedEdges(values, parent) : { prefix: 0, suffix: 0 };
    return {
      label: `v${index} f${view._frontSize}/b${view._backSize}`,
      cells: values.map((value, position) => {
        const isShared = position < shared.prefix || position >= values.length - shared.suffix;
        return {
          text: String(value),
          tone: isShared ? ("dim" as const) : ("hot" as const),
          title: `position ${position} · ${position < view._frontSize ? "front half" : "back half"} · ${isShared ? "shared with v" + (index - 1) : "changed by this update"}`,
        };
      }),
    };
  });
  const newest = viewOf(deque);
  const changedHost = subHostRows(host, rows, newest);

  const facts = document.createElement("div");
  facts.textContent = `front half (${newest._frontSize}) feeds popFront; back half (${newest._backSize}) feeds popBack — both are memoised lazy streams, so old versions replay the same suspensions instead of copying values.`;
  facts.setAttribute("style", "font-size:11px;color:#93a1b1;padding:4px 6px");
  changedHost.append(facts);
}

function subHostRows(host: HTMLElement, rows: readonly CellRowSpec[], newest: DequeView): HTMLElement {
  const container = document.createElement("div");
  host.append(container);
  renderCells(container, {
    caption: `${rows.length} deque versions · hot cells changed in that version, dim cells are the shared prefix/suffix · the newest deque keeps its two halves balanced (front ${newest._frontSize}, back ${newest._backSize})`,
    rows,
    colLabels: Array.from({ length: Math.max(0, ...rows.map((row) => row.cells.length)) }, (_unused, index) => String(index)),
    minWidth: 520,
  });
  return container;
}

export const persistentDeque = defineStructure<Deque>({
  meta: {
    id: "persistent-deque",
    name: "PersistentDeque",
    module: "persistent",
    phase: 7,
    family: "Immutable double-ended queue",
    summary:
      "An immutable double-ended queue built from two memoised lazy streams, giving worst-case O(1) push, pop and endpoint reads on every version, including old ones.",
    useCases:
      "Persistent deques are the structure behind undo/redo that can grow at both ends, sliding-window folds, and breadth-first searches that must keep the queue of an earlier step. Splitting the sequence into a front and a reversed back stream keeps every endpoint operation O(1) worst case even when a suspension is forced later, and memoisation means an old version that is replayed does not redo the work. The trade-off against a persistent vector is constant-time ends for every operation but no random access and a fair amount of lazy-stream machinery; against a mutable ring buffer it is O(1) per operation on *all* versions instead of destructive overwrite. Choose it when snapshots of a work queue matter more than indexing into it.",
    complexity: [
      { operation: "pushFront / pushBack", bound: "O(1) worst case" },
      { operation: "popFront / popBack", bound: "O(1) worst case", note: "amortisation is hidden by the real-time schedule" },
      { operation: "front / back", bound: "O(1)" },
      { operation: "size / isEmpty", bound: "O(1)", note: "cached half sizes" },
      { operation: "toArray / iterate", bound: "O(n)", note: "forces the suspensions once" },
      { operation: "space per version", bound: "O(1) amortised cells", note: "shared streams; a forced cell is memoised for all versions" },
    ],
    caveats: [
      "Persistence costs memory: every retained version keeps its own pair of stream roots, and a suspension that a version forced stays cached for all versions that share it.",
      "There is no random access and no `get(i)`; `toArray()` is the only whole-sequence view.",
      "The library exposes the two halves only through `_frontSize`/`_backSize`; lazy stream cells are private, so this page reconstructs positions from `toArray()` and says so in its note.",
      "`clear()` throws UnsupportedError — deques are immutable.",
    ],
    tags: ["persistent", "deque", "lazy streams", "okasaki", "immutable", "real-time"],
  },

  factory: {
    create: (ctx) => {
      const values = seededInts(ctx.seed, 4, 1, 40);
      let deque = PersistentDeque.empty<number>();
      const chain: Deque[] = [deque];
      for (const value of values) {
        deque = deque.pushBack(value);
        chain.push(deque);
      }
      deque = deque.pushFront(7);
      chain.push(deque);
      deque = deque.popBack();
      chain.push(deque);
      for (let index = 1; index < chain.length; index++) {
        linkInstance(chain[index], chain[index - 1]);
      }
      return deque;
    },
    initialState:
      "seven versions: four pushBacks, one pushFront and one popBack. The newest deque has a small front half (1) and a larger back half, and the dim cells show the prefix/suffix the last update shared with its parent.",
  },

  methods: [
    {
      name: "pushFront",
      signature: "pushFront(value: T): PersistentDeque<T>",
      doc: "Return a new deque with `value` at the front.",
      params: [valueParam("value", "Value to add at the front.")],
      invoke: (deque, args) => {
        const next = deque.pushFront(arg<number>(args, 0, "value"));
        linkInstance(next, deque);
        return next;
      },
      resultKind: "this",
      returnsInstance: true,
    },
    {
      name: "pushBack",
      signature: "pushBack(value: T): PersistentDeque<T>",
      doc: "Return a new deque with `value` at the back.",
      params: [valueParam("value", "Value to add at the back.")],
      invoke: (deque, args) => {
        const next = deque.pushBack(arg<number>(args, 0, "value"));
        linkInstance(next, deque);
        return next;
      },
      resultKind: "this",
      returnsInstance: true,
    },
    {
      name: "popFront",
      signature: "popFront(): PersistentDeque<T>",
      doc: "Return a new deque without its front value; empty stays itself.",
      invoke: (deque) => {
        const next = deque.popFront();
        linkInstance(next, deque);
        return next;
      },
      resultKind: "this",
      returnsInstance: true,
    },
    {
      name: "popBack",
      signature: "popBack(): PersistentDeque<T>",
      doc: "Return a new deque without its back value; empty stays itself.",
      invoke: (deque) => {
        const next = deque.popBack();
        linkInstance(next, deque);
        return next;
      },
      resultKind: "this",
      returnsInstance: true,
    },
    {
      name: "front",
      signature: "front(): T | undefined",
      doc: "The front value.",
      invoke: (deque) => deque.front(),
      resultKind: "scalar",
    },
    {
      name: "back",
      signature: "back(): T | undefined",
      doc: "The back value.",
      invoke: (deque) => deque.back(),
      resultKind: "scalar",
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Number of values in this version.",
      invoke: (deque) => deque.size,
      resultKind: "number",
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True for the empty deque.",
      invoke: (deque) => deque.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Front-to-back snapshot; forces any pending suspensions.",
      invoke: (deque) => deque.toArray(),
      resultKind: "list",
      formatResult: (value) => (Array.isArray(value) ? value.join(" ") : String(value)),
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Immutable structures have no in-place clear; this always throws UnsupportedError.",
      invoke: (deque) => deque.clear(),
      resultKind: "void",
      runnable: false,
      note: "Documented to throw: use PersistentDeque.empty() instead.",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check both half sizes, the balance factor and each schedule (walks and forces the streams).",
      invoke: (deque) => deque.validate(),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit the front-to-back values as JSON.",
      invoke: (deque) => deque.serialize(),
      resultKind: "string",
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Iterate a front-to-back snapshot.",
      invoke: (deque) => deque[Symbol.iterator](),
      resultKind: "iterator",
    },
  ],

  statics: [
    {
      name: "empty",
      signature: "static empty<T>(): PersistentDeque<T>",
      doc: "The empty deque.",
      invoke: () => PersistentDeque.empty<number>(),
      returnsInstance: true,
    },
    {
      name: "from",
      signature: "static from<T>(values: Iterable<T>): PersistentDeque<T>",
      doc: "Build a deque by pushBack in iteration order.",
      params: [
        {
          name: "values",
          type: "T[]",
          required: true,
          kind: "json",
          placeholder: "[1,2,3]",
          description: "JSON array of values.",
        },
      ],
      invoke: (args) => PersistentDeque.from<number>(args[0] as number[]),
      returnsInstance: true,
    },
    {
      name: "deserialize",
      signature: "static deserialize<T>(json: unknown): PersistentDeque<T>",
      doc: "Restore a deque from serialize() output.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"PersistentDeque","values":[1,2,3]}',
          description: "Serialized PersistentDeque record.",
        },
      ],
      invoke: (args) => PersistentDeque.deserialize<number>(args[0]),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Version rows + front/back halves",
    note: "Partly reconstructed: contents come from `toArray()` and the halves from the real `_frontSize`/`_backSize`; the lazy stream cells themselves are private, so shared prefix/suffix lengths are measured by comparing consecutive arrays rather than by object identity.",
    render(host, deque, ctx) {
      paint(host, deque, ctx);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (deque) => {
    const chain = chainOf(deque);
    const view = viewOf(deque);
    const newest = deque.toArray();
    const previous = chain.length > 1 ? (chain[1] as Deque).toArray() : [];
    const shared = chain.length > 1 ? sharedEdges(newest, previous) : { prefix: 0, suffix: 0 };
    return [
      { label: "size", value: String(deque.size) },
      { label: "front half", value: String(view._frontSize) },
      { label: "back half", value: String(view._backSize) },
      { label: "versions retained", value: String(chain.length) },
      { label: "shared with parent", value: `${shared.prefix} prefix + ${shared.suffix} suffix` },
      { label: "front / back", value: `${String(deque.front() ?? "—")} / ${String(deque.back() ?? "—")}` },
    ];
  },
});
