/**
 * DoubleEndedLeftistTree — a min-leftist tree and a max-leftist tree over the same elements,
 * with each element stored as a pair of twin nodes. Eager twin deletion (parent pointers make
 * arbitrary node removal O(log n)) means neither tree ever holds a stale entry. The page draws
 * BOTH trees, because the two ends are the whole point.
 */
import { DoubleEndedLeftistTree } from "@ds/leftist-trees/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { TreeNodeSpec } from "../../viz/index.ts";
import { cellsFromValues, labelOf, renderGrid, renderSequence, renderTree } from "../../viz/index.ts";
import type { GridValue } from "../../viz/index.ts";
import type { VizSection } from "./common.ts";
import {
  SEED_VALUES,
  compareParam,
  mergeValuesParam,
  readInternal,
  renderSections,
  rightSpine,
  treeHeight,
  valueParam,
} from "./common.ts";

interface TwinNodeLike {
  value: unknown;
  left: TwinNodeLike | null;
  right: TwinNodeLike | null;
  parent: TwinNodeLike | null;
  rank: number;
  twin: TwinNodeLike;
}

interface ParentTreeLike {
  root: TwinNodeLike | null;
}

function minRoot(heap: DoubleEndedLeftistTree<unknown>): TwinNodeLike | null {
  return readInternal<ParentTreeLike>(heap, "_min")?.root ?? null;
}

function maxRoot(heap: DoubleEndedLeftistTree<unknown>): TwinNodeLike | null {
  return readInternal<ParentTreeLike>(heap, "_max")?.root ?? null;
}

function specOf(node: TwinNodeLike, path: string, side: "min" | "max"): TreeNodeSpec {
  const children: TreeNodeSpec[] = [];
  if (node.left) children.push(specOf(node.left, `${path}.L`, side));
  if (node.right) children.push(specOf(node.right, `${path}.R`, side));
  const isRoot = path === "root";
  return {
    key: `${side}-${path}`,
    label: labelOf(node.value),
    badge: `r${node.rank}`,
    children,
    highlight: isRoot,
    tone: isRoot ? (side === "min" ? "hot" : "good") : "normal",
  };
}

function twinRows(heap: DoubleEndedLeftistTree<unknown>): GridValue[][] {
  const root = minRoot(heap);
  if (!root) return [];
  const rows: GridValue[][] = [];
  const stack: TwinNodeLike[] = [root];
  while (stack.length > 0 && rows.length < 40) {
    const node = stack.pop() as TwinNodeLike;
    rows.push([
      labelOf(node.value),
      node.rank,
      node.twin.rank,
      node.twin.parent === null ? "max root" : "in max tree",
      node.twin.twin === node ? "twin ok" : "twin broken",
    ]);
    if (node.right) stack.push(node.right);
    if (node.left) stack.push(node.left);
  }
  return rows;
}

export const doubleEndedLeftistTree = defineStructure<DoubleEndedLeftistTree<unknown>>({
  meta: {
    id: "double-ended-leftist-tree",
    name: "DoubleEndedLeftistTree",
    module: "leftist-trees",
    phase: 3,
    family: "Double-ended leftist tree",
    summary:
      "Double-ended priority queue built from a min-leftist tree and a max-leftist tree over twin nodes: O(1) peekMin/peekMax and O(log n) worst-case push, popMin, popMax and meld.",
    useCases:
      "Reach for a double-ended leftist tree when a problem needs both ends of the priority order and a meld — sweep algorithms that repeatedly take the cheapest and the most expensive pending item, interval and scheduling problems that discard either the earliest or the latest deadline, or branch-and-bound that expands from both extremes. Storing each element as a twin pair means removal at one end deletes the partner node eagerly through parent pointers, so the other tree never accumulates stale entries and needs no tombstone check on pop; the price is two nodes per element and an O(log n) fix-up in both trees per removal. The nearest alternative is a min-max heap or an interval heap, which keeps one array and one copy per element and still gives O(log n) at both ends, but cannot meld two queues; a pair of ordinary heaps with lazy deletion is simpler but grows with dead entries and has amortized rather than worst-case behaviour. Here both peeks are O(1) worst case and both pops plus meld are O(log n) worst case. It does not support decreaseKey, and merge only accepts another DoubleEndedLeftistTree.",
    complexity: [
      { operation: "push", bound: "O(log n) worst case", note: "inserts one node into each internal tree" },
      { operation: "popMin / popMax", bound: "O(log n) worst case", note: "remove the root and its twin via parent pointers" },
      { operation: "peekMin / peekMax", bound: "O(1) worst case", note: "each tree's root" },
      { operation: "peek / pop", bound: "O(1) / O(log n)", note: "aliases for the min end" },
      { operation: "merge(other)", bound: "O(log n) worst case", note: "melds both internal trees; `other` is consumed" },
      { operation: "decreaseKey", bound: "not supported" },
      { operation: "build(values)", bound: "O(n)", note: "bottom-up build of both trees from the same twin pairs" },
      { operation: "rank", bound: "O(1)", note: "null-path length of the min-tree root" },
    ],
    caveats: [
      "Every element exists twice (one node per tree), so memory is 2n nodes plus the twin/parent links — that duplication is what buys O(log n) arbitrary removal without tombstones.",
      "popMin and popMax each remove exactly one element; with one element left, both return it and the second returns undefined.",
      "merge(other) consumes its operand and only accepts another DoubleEndedLeftistTree; mixing classes throws UnsupportedError.",
      "There is no decreaseKey.",
      "Iteration and toArray() walk the MIN tree in pre-order, so they are neither sorted nor double-ended.",
      "The two trees are separate shapes over the same values: identical values can sit at different depths on each side.",
    ],
    tags: ["heap", "priority queue", "double-ended", "leftist", "meldable", "depq"],
  },

  factory: {
    create: () => {
      const tree = new DoubleEndedLeftistTree<unknown>();
      for (const value of SEED_VALUES) tree.push(value);
      return tree;
    },
    initialState:
      "Ten values pushed (55, 11, 42, 3, 29, 63, 8, 17, 71, 24). The left tree is ordered ascending (root 3), the right tree descending (root 71); every value appears in both.",
  },

  methods: [
    {
      name: "push",
      signature: "push(value: T): void",
      doc: "Insert twin nodes into the min tree and the max tree, O(log n) worst case each.",
      params: [valueParam],
      invoke: (tree, args) => tree.push(arg(args, 0, "value")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "pop",
      signature: "pop(): T | undefined",
      doc: "Alias for popMin(): remove the minimum and its twin.",
      invoke: (tree) => tree.pop(),
      mutates: true,
    },
    {
      name: "popMin",
      signature: "popMin(): T | undefined",
      doc: "Remove the min-tree root and delete its twin from the max tree.",
      invoke: (tree) => tree.popMin(),
      mutates: true,
    },
    {
      name: "popMax",
      signature: "popMax(): T | undefined",
      doc: "Remove the max-tree root and delete its twin from the min tree.",
      invoke: (tree) => tree.popMax(),
      mutates: true,
    },
    {
      name: "peek",
      signature: "peek(): T | undefined",
      doc: "Alias for peekMin().",
      invoke: (tree) => tree.peek(),
    },
    {
      name: "peekMin",
      signature: "peekMin(): T | undefined",
      doc: "Read the min-tree root in O(1) worst case.",
      invoke: (tree) => tree.peekMin(),
    },
    {
      name: "peekMax",
      signature: "peekMax(): T | undefined",
      doc: "Read the max-tree root in O(1) worst case.",
      invoke: (tree) => tree.peekMax(),
    },
    {
      name: "merge",
      signature: "merge(other: DoubleEndedLeftistTree<T>): DoubleEndedLeftistTree<T>",
      doc: "Meld both internal trees in O(log n) worst case; the argument is consumed.",
      params: [mergeValuesParam],
      invoke: (tree, args) => {
        const values = arg<unknown[]>(args, 0, "values");
        const other = new DoubleEndedLeftistTree<unknown>(tree.compare);
        for (const value of values) other.push(value);
        return tree.merge(other);
      },
      resultKind: "this",
      mutates: true,
      note: "A disposable tree of the same class is built from the JSON values and consumed by the meld.",
    },
    {
      name: "build",
      signature: "build(values: Iterable<T>): void",
      doc: "Replace the contents, building both internal trees bottom-up from the same twin pairs.",
      params: [mergeValuesParam],
      invoke: (tree, args) => tree.build(arg<unknown[]>(args, 0, "values")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "rank",
      signature: "get rank(): number",
      doc: "Return the null-path length of the min-tree root (0 when empty).",
      invoke: (tree) => tree.rank,
      resultKind: "number",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop both internal trees.",
      invoke: (tree) => tree.clear(),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "Return true when the tree holds no elements.",
      invoke: (tree) => tree.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Return a fresh array in min-tree pre-order (not sorted).",
      invoke: (tree) => tree.toArray(),
      resultKind: "list",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Return the versioned JSON record that deserialize() reads back.",
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Validate both trees, the twin links, and the size.",
      invoke: (tree) => tree.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Return a snapshot iterator over the min tree in pre-order.",
      invoke: (tree) => tree[Symbol.iterator](),
      resultKind: "iterator",
      note: "Snapshot iterator: mutating the tree mid-iteration throws ConcurrentModificationError.",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json, compare?): DoubleEndedLeftistTree<T>",
      doc: "Rebuild both trees from a serialize() record.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"DoubleEndedLeftistTree","version":1,"values":[3,8,11]}',
          description: "Serialized DoubleEndedLeftistTree record (string or already-parsed object).",
        },
        compareParam,
      ],
      invoke: (args) =>
        DoubleEndedLeftistTree.deserialize(arg(args, 0, "json"), args[1] as ((a: unknown, b: unknown) => number) | undefined),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Min tree + max tree (twin nodes)",
    note: "No public node accessor: both internal trees are read through a guarded read-only cast, so these are the real shapes. If a root cannot be read, that side falls back to its pre-order content instead of inventing a shape. The two trees hold the same values in different arrangements — that duplication is the design, not a redraw mistake.",
    render(host, tree) {
      const min = minRoot(tree);
      const max = maxRoot(tree);
      const sections: VizSection[] = [
        {
          title: `Min end — root ${min ? labelOf(min.value) : "—"}`,
          hint: "root = minimum; badge r[k] = rank",
          draw: (into) => {
            if (!min && tree.size > 0) {
              renderSequence(into, cellsFromValues(tree.toArray()), { maxCells: 48 });
              return;
            }
            renderTree(into, min ? specOf(min, "root", "min") : null, {
              levelGap: 76,
              siblingGap: 46,
              maxNodes: 160,
            });
          },
        },
        {
          title: `Max end — root ${max ? labelOf(max.value) : "—"}`,
          hint: "the same elements under the reversed comparator",
          draw: (into) => {
            if (!max && tree.size > 0) {
              renderSequence(into, cellsFromValues(tree.toArray()), { maxCells: 48 });
              return;
            }
            renderTree(into, max ? specOf(max, "root", "max") : null, {
              levelGap: 76,
              siblingGap: 46,
              maxNodes: 160,
            });
          },
        },
      ];
      if (min) {
        sections.push({
          title: "Twin links",
          hint: "each element is two nodes; removing either one deletes the other eagerly",
          draw: (into) => {
            renderGrid(into, twinRows(tree), {
              headers: ["value", "min rank", "max rank", "twin place", "check"],
              maxRows: 40,
            });
          },
        });
      }
      renderSections(host, sections);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    const min = minRoot(tree);
    const max = maxRoot(tree);
    return [
      { label: "peekMin()", value: tree.peekMin() === undefined ? "— (empty)" : labelOf(tree.peekMin()) },
      { label: "peekMax()", value: tree.peekMax() === undefined ? "— (empty)" : labelOf(tree.peekMax()) },
      { label: "rank", value: String(tree.rank), hint: "null-path length of the min-tree root" },
      { label: "min height", value: String(treeHeight(min)), hint: "computed from the drawn tree" },
      { label: "size", value: String(tree.size), hint: "2n twin nodes exist in memory" },
      { label: "right spine", value: min ? String(rightSpine(min).length) : "0" },
    ];
  },
});
