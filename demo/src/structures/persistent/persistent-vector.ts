/**
 * PHASE 7 — PersistentVector adapter (id `persistent-vector`).
 *
 * Draws the real bitmapped trie: `_root` is a 32-way `VectorNode` whose slots
 * hold either child nodes or (at the bottom level) plain leaf arrays, and
 * `_tail` is the separate rightmost buffer. Every node object is stamped with
 * an `#id` across the retained version chain, so after a `set` the copied root,
 * the copied leaf and the untouched siblings are all identifiable.
 */
import { PersistentVector } from "@ds/persistent/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { VizContext } from "../../registry/types.ts";
import {
  chainOf,
  intParam,
  linkInstance,
  seededInts,
  valueParam,
} from "./shared.ts";
import type { CellRowSpec } from "../interval-trees/one-d.ts";
import { renderCells, subHost } from "../interval-trees/one-d.ts";

interface VectorNode {
  array: unknown[];
}

interface VectorView {
  _count: number;
  _shift: number;
  _root: VectorNode;
  _tail: unknown[];
}

type Vector = PersistentVector<number>;

function isVectorNode(value: unknown): value is VectorNode {
  return (
    typeof value === "object" &&
    value !== null &&
    !Array.isArray(value) &&
    Array.isArray((value as VectorNode).array)
  );
}

function viewOf(vector: object): VectorView {
  const view = vector as unknown as Partial<VectorView>;
  return {
    _count: typeof view._count === "number" ? view._count : 0,
    _shift: typeof view._shift === "number" ? view._shift : 5,
    _root: isVectorNode(view._root) ? view._root : { array: [] },
    _tail: Array.isArray(view._tail) ? view._tail : [],
  };
}

/** Every object a vector reaches: internal nodes, leaf arrays and the tail array. */
function objectsOf(vector: object): object[] {
  const view = viewOf(vector);
  const objects: object[] = [view._root, view._tail];
  const queue: VectorNode[] = [view._root];
  while (queue.length > 0) {
    const node = queue.shift() as VectorNode;
    for (const child of node.array) {
      if (isVectorNode(child)) {
        objects.push(child);
        queue.push(child);
      } else if (Array.isArray(child)) {
        objects.push(child);
      }
    }
  }
  return objects;
}

function assignIds(vectors: readonly object[]): Map<object, number> {
  const ids = new Map<object, number>();
  let next = 1;
  for (const vector of vectors) {
    for (const object of objectsOf(vector)) {
      if (!ids.has(object)) {
        ids.set(object, next);
        next += 1;
      }
    }
  }
  return ids;
}

/** Rows for one vector: one row per 32-way node, one per leaf array, one for the tail. */
function rowsFor(vector: object, ids: ReadonlyMap<object, number>, copied: ReadonlySet<object>): CellRowSpec[] {
  const view = viewOf(vector);
  const rows: CellRowSpec[] = [];
  const leafRows: CellRowSpec[] = [];
  const queue: Array<{ node: VectorNode; depth: number }> = [{ node: view._root, depth: 0 }];
  while (queue.length > 0) {
    const { node, depth } = queue.shift() as { node: VectorNode; depth: number };
    const fresh = copied.has(node);
    rows.push({
      label: `#${ids.get(node) ?? 0}${depth === 0 ? " root" : ` d${depth}`}`,
      cells: Array.from({ length: 32 }, (_unused, slot) => {
        const child = node.array[slot];
        if (child === undefined || child === null) {
          return { text: "·", tone: "dim" as const };
        }
        const childId = ids.get(child as object) ?? 0;
        if (isVectorNode(child)) {
          queue.push({ node: child, depth: depth + 1 });
          return {
            text: `#${childId}`,
            tone: (copied.has(child) ? "hot" : "normal") as "hot" | "normal",
            title: `internal node #${childId}`,
          };
        }
        if (Array.isArray(child)) {
          leafRows.push({
            label: `leaf #${childId}`,
            cells: Array.from({ length: 32 }, (_unused, index) => {
              const value = child[index];
              return value === undefined
                ? { text: "·", tone: "dim" as const }
                : { text: String(value), tone: (copied.has(child) ? "hot" : "normal") as "hot" | "normal" };
            }),
          });
          return {
            text: `#${childId}`,
            tone: (copied.has(child) ? "hot" : "normal") as "hot" | "normal",
            title: `leaf array #${childId} (${child.filter((value) => value !== undefined).length} values)`,
          };
        }
        return { text: String(child), tone: fresh ? ("hot" as const) : ("normal" as const) };
      }),
    });
  }
  rows.push(...leafRows);
  rows.push({
    label: `tail #${ids.get(view._tail) ?? 0}`,
    cells:
      view._tail.length === 0
        ? [{ text: "·", tone: "dim" as const }]
        : view._tail.map((value) => ({
            text: String(value),
            tone: (copied.has(view._tail) ? "hot" : "normal") as "hot" | "normal",
          })),
  });
  return rows;
}

function paint(host: HTMLElement, vector: Vector, ctx: VizContext): void {
  host.replaceChildren();
  const chain = chainOf(vector);
  const versions = [...chain].reverse();
  const ids = assignIds(versions);
  const previous = versions.length > 1 ? (versions[versions.length - 2] as object) : undefined;
  const previousObjects = previous === undefined ? new Set<object>() : new Set(objectsOf(previous));
  const currentObjects = objectsOf(vector);
  const copied = new Set(currentObjects.filter((object) => !previousObjects.has(object)));
  const view = viewOf(vector);

  const cellsHost = subHost(host);
  renderCells(cellsHost, {
    caption: `vector v${versions.length - 1} · ${view._count} items · shift ${view._shift} · copied ${copied.size} object${copied.size === 1 ? "" : "s"} on the last update (hot), shared ${currentObjects.length - copied.size} · cells are 32-way slots; leaf/tail rows hold values`,
    rows: rowsFor(vector, ids, copied),
    colLabels: Array.from({ length: 32 }, (_unused, slot) => String(slot)),
    minWidth: 780,
    cellWidth: 36,
    cellHeight: 24,
  });

  const factHost = subHost(host);
  const facts = [
    `trie nodes: ${currentObjects.filter((object) => isVectorNode(object)).length}`,
    `leaf arrays: ${currentObjects.filter((object) => Array.isArray(object) && object !== view._tail).length}`,
    `tail buffer: ${view._tail.length} value${view._tail.length === 1 ? "" : "s"}`,
    `indexing: get(i) descends ${"shift/5"} levels`,
  ];
  const line = document.createElement("div");
  line.textContent = facts.join("   ·   ");
  line.setAttribute("style", "font-size:11px;color:#93a1b1;padding:4px 6px;font-family:ui-monospace,Menlo,monospace");
  factHost.append(line);
}

export const persistentVector = defineStructure<Vector>({
  meta: {
    id: "persistent-vector",
    name: "PersistentVector",
    module: "persistent",
    phase: 7,
    family: "Immutable bitmapped vector",
    summary:
      "A Clojure-style persistent vector: a 32-way radix trie plus a tail buffer, where get/set cost O(log_32 n) and an update copies only the touched path of nodes.",
    useCases:
      "Use it wherever you want an array's API with value semantics: undo history, time-travel state, incremental UI snapshots, or a pure-functional buffer shared between threads. Indexed access is O(log_32 n) — at most ~7 node hops for a billion elements — and a set copies one leaf plus its ancestors while every sibling subtree is shared, so versions cost O(log_32 n) rather than O(n). That is the trade-off against copying an array per edit (O(n) time and memory, but contiguous and cache-friendly) and against a cons list (O(1) head operations but O(i) indexing and no tail sharing). Push/pop only touch the right spine and the tail buffer, which is why appending is near-O(1) amortised even though the structure is a trie.",
    complexity: [
      { operation: "get(i) / set(i, v)", bound: "O(log_32 n)", note: "at most one node per 5 bits, plus the tail buffer" },
      { operation: "push / pop", bound: "O(log_32 n)", note: "copies the right spine and the (≤32-value) tail" },
      { operation: "size / isEmpty", bound: "O(1)" },
      { operation: "toArray / iterate", bound: "O(n)" },
      { operation: "space per version", bound: "O(log_32 n) nodes", note: "untouched subtrees are shared" },
    ],
    caveats: [
      "Persistence costs memory: every retained version pins the copied path plus the shared subtrees, and the tail buffer is copied (up to 32 values) on each push/pop/set.",
      "`set` throws `RangeError` past the end; `get` returns `undefined` instead.",
      "`clear()` throws `UnsupportedError`; use `PersistentVector.empty()`.",
      "The trie is wide but shallow — a 70-element vector already has a root with leaf children, and the drawing shows leaf arrays as their own rows rather than nesting them visually.",
    ],
    tags: ["persistent", "immutable", "radix trie", "vector", "structural sharing", "clojure"],
  },

  factory: {
    create: (ctx) => {
      const values = seededInts(ctx.seed, 70, 1, 99);
      let vector = PersistentVector.from<number>(values);
      const chain: Vector[] = [vector];
      for (const [index, value] of [[5, 100], [37, 200], [69, 300]] as Array<[number, number]>) {
        vector = vector.set(index, value);
        chain.push(vector);
      }
      vector = vector.push(400);
      chain.push(vector);
      for (let index = 1; index < chain.length; index++) {
        linkInstance(chain[index], chain[index - 1]);
      }
      return vector;
    },
    initialState:
      "71 values in a 32-way trie (seed 70 pushes, then set(5), set(37), set(69) and one push). The last update is a push, so exactly the right spine and the new tail are hot while both leaf arrays and the old tail are shared.",
  },

  methods: [
    {
      name: "get",
      signature: "get(index: number): T | undefined",
      doc: "Read one index, descending the trie in O(log_32 n).",
      params: [intParam("index", "number", "0-based index.", "5")],
      invoke: (vector, args) => vector.get(arg<number>(args, 0, "index")),
      resultKind: "scalar",
    },
    {
      name: "set",
      signature: "set(index: number, value: T): PersistentVector<T>",
      doc: "Return a new vector with `index` replaced, copying only that path.",
      params: [
        intParam("index", "number", "0-based index; must be in range.", "5"),
        { name: "value", type: "number", required: true, kind: "number", placeholder: "42", description: "New value." },
      ],
      invoke: (vector, args) => {
        const next = vector.set(arg<number>(args, 0, "index"), arg<number>(args, 1, "value"));
        linkInstance(next, vector);
        return next;
      },
      resultKind: "this",
      returnsInstance: true,
    },
    {
      name: "push",
      signature: "push(value: T): PersistentVector<T>",
      doc: "Return a new vector with `value` appended, copying the right spine and the tail.",
      params: [valueParam("value", "Value to append.")],
      invoke: (vector, args) => {
        const next = vector.push(arg<number>(args, 0, "value"));
        linkInstance(next, vector);
        return next;
      },
      resultKind: "this",
      returnsInstance: true,
    },
    {
      name: "pop",
      signature: "pop(): PersistentVector<T>",
      doc: "Return a new vector without its last value; empty stays itself.",
      invoke: (vector) => {
        const next = vector.pop();
        linkInstance(next, vector);
        return next;
      },
      resultKind: "this",
      returnsInstance: true,
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Number of values.",
      invoke: (vector) => vector.size,
      resultKind: "number",
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True for the empty vector.",
      invoke: (vector) => vector.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Materialise the values in index order.",
      invoke: (vector) => vector.toArray(),
      resultKind: "list",
      formatResult: (value) => (Array.isArray(value) ? value.join(" ") : String(value)),
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Immutable structures have no in-place clear; this always throws UnsupportedError.",
      invoke: (vector) => vector.clear(),
      resultKind: "void",
      runnable: false,
      note: "Documented to throw: use PersistentVector.empty() instead.",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check every leaf, the trie/tail boundary and the cached count.",
      invoke: (vector) => vector.validate(),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit the values as JSON.",
      invoke: (vector) => vector.serialize(),
      resultKind: "string",
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Iterate the values in index order.",
      invoke: (vector) => vector[Symbol.iterator](),
      resultKind: "iterator",
    },
  ],

  statics: [
    {
      name: "empty",
      signature: "static empty<T>(): PersistentVector<T>",
      doc: "The empty vector.",
      invoke: () => PersistentVector.empty<number>(),
      returnsInstance: true,
    },
    {
      name: "from",
      signature: "static from<T>(values: Iterable<T>): PersistentVector<T>",
      doc: "Push each value in iteration order.",
      params: [
        {
          name: "values",
          type: "T[]",
          required: true,
          kind: "json",
          placeholder: "[1,2,3,4]",
          description: "JSON array of values.",
        },
      ],
      invoke: (args) => PersistentVector.from<number>(args[0] as number[]),
      returnsInstance: true,
    },
    {
      name: "deserialize",
      signature: "static deserialize<T>(json: unknown): PersistentVector<T>",
      doc: "Restore a vector from serialize() output.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"PersistentVector","values":[1,2,3]}',
          description: "Serialized PersistentVector record.",
        },
      ],
      invoke: (args) => PersistentVector.deserialize<number>(args[0]),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Real 32-way trie + tail",
    note: "Real structure: rows are the live `_root` VectorNodes (32 slots each), the leaf arrays under them, and the `_tail` buffer; slot text is a child node id or a value. Object ids are shared across the retained chain, so a hot object is one the last mutation allocated.",
    render(host, vector, ctx) {
      paint(host, vector, ctx);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (vector) => {
    const chain = chainOf(vector);
    const versions = [...chain].reverse();
    const view = viewOf(vector);
    const objects = objectsOf(vector);
    return [
      { label: "size", value: String(vector.size) },
      { label: "versions retained", value: String(chain.length) },
      { label: "shift", value: String(view._shift), hint: "5 bits per trie level" },
      { label: "trie nodes", value: String(objects.filter((object) => isVectorNode(object)).length) },
      { label: "leaf arrays", value: String(objects.filter((object) => Array.isArray(object) && object !== view._tail).length) },
      { label: "tail length", value: String(view._tail.length) },
      { label: "distinct objects", value: String(assignIds(versions).size) },
    ];
  },
});
