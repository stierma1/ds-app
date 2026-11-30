/**
 * PairingHeap — a meldable multiway tree with left-child / right-sibling links. push and merge
 * are O(1); pop pairs the root's children in two passes. `push` returns a HeapHandle, which
 * cannot cross the DOM boundary, so this adapter keeps the live handle list itself and lets the
 * user name a handle by a stable label (`h1`, `h2`, …) — the value→handle table is part of the view.
 */
import { PairingHeap } from "@ds/heaps/index.ts";
import type { HeapHandle } from "@ds/heaps/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import type { TreeNodeSpec } from "../../viz/index.ts";
import { cellsFromValues, labelOf, renderGrid, renderSequence, renderTree } from "../../viz/index.ts";
import {
  SEED_VALUES,
  compareParam,
  mergeValuesParam,
  peekField,
  readInternal,
  renderSections,
  valueParam,
} from "./common.ts";

/** The parts of a PairingNode this page reads. Nodes are never mutated by the demo. */
interface PairingNodeLike {
  value: unknown;
  parent: PairingNodeLike | null;
  next: PairingNodeLike | null;
  firstChild: PairingNodeLike | null;
  pushedBefore: PairingNodeLike | null;
  pushedAfter: PairingNodeLike | null;
}

const LABEL_LIMIT = 200;

/** Live nodes in push order — exactly the set of valid handles, oldest first. */
function liveNodes(heap: PairingHeap<unknown>): PairingNodeLike[] | null {
  const order = readInternal<{ first: PairingNodeLike | null }>(heap, "_pushed");
  if (!order) return null;
  const nodes: PairingNodeLike[] = [];
  let node: PairingNodeLike | null = order.first;
  while (node !== null && nodes.length < LABEL_LIMIT) {
    nodes.push(node);
    node = node.pushedAfter;
  }
  return nodes;
}

function handleLabel(index: number): string {
  return `h${index + 1}`;
}

function findNodeByLabel(
  nodes: readonly PairingNodeLike[],
  label: string,
): { node: PairingNodeLike; index: number } | null {
  const match = /^h(\d+)$/i.exec(label.trim());
  if (!match) return null;
  const index = Number(match[1]) - 1;
  const node = nodes[index];
  return node ? { node, index } : null;
}

/** Which path the last decreaseKey() took — set by invoke, read by formatResult. */
let lastTargetPath = "";

function childCount(node: PairingNodeLike): number {
  let count = 0;
  for (let child = node.firstChild; child !== null && count < LABEL_LIMIT; child = child.next) {
    count += 1;
  }
  return count;
}

function nodeSpec(node: PairingNodeLike, path: string, depth = 0): TreeNodeSpec {
  const children: TreeNodeSpec[] = [];
  if (depth < 24) {
    let index = 0;
    for (let child = node.firstChild; child !== null && index < 64; child = child.next) {
      children.push(nodeSpec(child, `${path}.${index}`, depth + 1));
      index += 1;
    }
  }
  return {
    key: path,
    label: labelOf(node.value),
    badge: `${childCount(node)}ch`,
    children,
    highlight: path === "n",
    tone: path === "n" ? "hot" : "normal",
  };
}

const targetParam: ParamDescriptor = {
  name: "target",
  type: "HeapHandle<T> | T",
  required: true,
  kind: "value",
  placeholder: "h3 or 42",
  description:
    "Handle label from the table (h1, h2, …) to exercise the real HeapHandle path, or a value. A plain value builds the library's lazy value index and targets the most recently pushed match.",
};

export const pairingHeap = defineStructure<PairingHeap<unknown>>({
  meta: {
    id: "pairing-heap",
    name: "PairingHeap",
    module: "heaps",
    phase: 3,
    family: "Meldable multiway heap (pairing)",
    summary:
      "Pairing heap: an O(1) push and O(1) merge by a single link, with pop pairing the root's children two-pass in O(log n) amortized time and a handle-based decreaseKey.",
    useCases:
      "The pairing heap is the pragmatic meldable priority queue: push, merge and decreaseKey start with one comparison and one link, so the constant factors are small and the implementation is short. Compared with a binary heap it wins whenever queues are melded often (multiway merges, event fusion, meldable schedulers) because merging is O(1) instead of O(n + m), and it wins on memory locality for decreaseKey-heavy work because there is no per-node rank or mark bookkeeping. Compared with the Fibonacci heap it gives up the O(1) amortized decreaseKey — here it is O(log n) amortized — but it has far smaller constants in practice, which is why pairing heaps often beat Fibonacci heaps in benchmarks despite the weaker bound. The catch is that the bounds are amortized, so a single pop can do O(n) work even though the sequence is cheap; if you need worst-case latency, use a binomial heap or a balanced tree instead. This implementation also gives you a HeapHandle from push, which is the only way to name an element for delete and the cheapest way to decreaseKey.",
    complexity: [
      { operation: "push", bound: "O(1)", note: "create a singleton and link it with the root; returns a handle" },
      { operation: "pop", bound: "O(log n) amortized", note: "two-pass pairing of the root's children; O(n) worst case" },
      { operation: "peek", bound: "O(1)", note: "root value" },
      { operation: "merge(other)", bound: "O(1)", note: "one link; O(min distinct) extra only if a value index exists" },
      { operation: "decreaseKey(handle, v)", bound: "O(log n) amortized", note: "cut the node and link it at the root" },
      { operation: "delete(handle)", bound: "O(log n) amortized", note: "cut, pair the children, link back" },
      { operation: "build(values)", bound: "O(n)", note: "n O(1) pushes" },
      { operation: "height", bound: "O(n)", note: "walks every node to find the deepest level" },
    ],
    caveats: [
      "push returns a HeapHandle. Handles are live objects and cannot be sent through a form: this page labels them h1, h2, … in push order and resolves the label for you.",
      "A handle goes stale when its element leaves the heap (pop, delete, clear, build, or a merge that consumes the other heap); decreaseKey/delete then return false rather than throwing.",
      "A handle from a different live heap throws TypeError — the label table only ever contains handles of this instance.",
      "decreaseKey(value, newValue) is a convenience that uses a lazily built value index and targets the most recently pushed node holding that value, so duplicates are ambiguous.",
      "merge(other) consumes its operand and only accepts another PairingHeap; a foreign heap throws UnsupportedError.",
      "All bounds are amortized: one pop can cost O(n).",
    ],
    tags: ["heap", "priority queue", "meldable", "pairing", "handle", "decrease-key"],
  },

  factory: {
    create: () => {
      const heap = new PairingHeap<unknown>();
      for (const value of SEED_VALUES) heap.push(value);
      return heap;
    },
    initialState:
      "Ten values pushed (55, 11, 42, 3, 29, 63, 8, 17, 71, 24). Each push returned a handle; the handle table beside it is the live handle set in push order, labelled h1…h10.",
  },

  methods: [
    {
      name: "push",
      signature: "push(value: T): HeapHandle<T>",
      doc: "Create a singleton, link it with the root in O(1), and return its handle.",
      params: [valueParam],
      invoke: (heap, args) => heap.push(arg(args, 0, "value")),
      mutates: true,
      formatResult: (value, heap) => {
        const nodes = liveNodes(heap);
        const handle = value as PairingNodeLike;
        const index = nodes ? nodes.indexOf(handle) : -1;
        const label = index >= 0 ? handleLabel(index) : "h?";
        return `HeapHandle ${label}  →  value ${labelOf(handle?.value)}\n\nHandle stored in the adapter's table; use the label with decreaseKey/delete. Handles are not serialized.`;
      },
    },
    {
      name: "pop",
      signature: "pop(): T | undefined",
      doc: "Remove the root, detach its children, and meld them back with two-pass pairing.",
      invoke: (heap) => heap.pop(),
      mutates: true,
    },
    {
      name: "peek",
      signature: "peek(): T | undefined",
      doc: "Read the root value without removing it.",
      invoke: (heap) => heap.peek(),
    },
    {
      name: "decreaseKey",
      signature: "decreaseKey(target: HeapHandle<T> | T, newValue: T): boolean",
      doc: "Lower an element to newValue: cut it from its parent and link it at the root.",
      params: [
        targetParam,
        {
          name: "newValue",
          type: "T",
          required: true,
          kind: "value",
          placeholder: "1",
          description: "New, smaller element value (a larger value returns false).",
        },
      ],
      invoke: (heap, args) => {
        const target = arg(args, 0, "target");
        const newValue = arg(args, 1, "newValue");
        const nodes = liveNodes(heap);
        let handle: PairingNodeLike | undefined;
        if (typeof target === "string" && nodes) {
          const found = findNodeByLabel(nodes, target);
          if (found) {
            handle = found.node;
            lastTargetPath = `real HeapHandle ${handleLabel(found.index)}`;
          }
        }
        if (!handle && nodes) {
          for (let index = nodes.length - 1; index >= 0; index -= 1) {
            if (Object.is(nodes[index].value, target)) {
              handle = nodes[index];
              lastTargetPath = `real HeapHandle ${handleLabel(index)} (matched by value)`;
              break;
            }
          }
        }
        if (!handle) {
          lastTargetPath = "value argument (library value index)";
        }
        return heap.decreaseKey((handle ?? target) as HeapHandle<unknown>, newValue);
      },
      resultKind: "boolean",
      mutates: true,
      formatResult: (value, heap) =>
        `${String(value)}  →  ${lastTargetPath}; peek() is now ${heap.peek() === undefined ? "—" : labelOf(heap.peek())}`,
      note: "Type a label (h3) to pass the real handle, or a value to use the library's lazy value index.",
    },
    {
      name: "delete",
      signature: "delete(handle: HeapHandle<T>): boolean",
      doc: "Remove the element behind a handle, pairing its children back into the tree.",
      params: [
        {
          name: "handle",
          type: "HeapHandle<T>",
          required: true,
          kind: "string",
          placeholder: "h3",
          description: "Label of a live handle from the table (h1, h2, …).",
        },
      ],
      invoke: (heap, args) => {
        const label = arg<string>(args, 0, "handle");
        const nodes = liveNodes(heap);
        if (!nodes) {
          throw new Error(
            "handle labels are unavailable: the demo could not read the heap's internal nodes. Use decreaseKey with a value instead.",
          );
        }
        const found = findNodeByLabel(nodes, label);
        if (!found) {
          throw new TypeError(
            `no live handle labelled ${label}; valid labels: ${nodes.map((_, index) => handleLabel(index)).join(", ") || "(none)"}`,
          );
        }
        return heap.delete(found.node);
      },
      resultKind: "boolean",
      mutates: true,
      note: "A stale handle (its element already popped) returns false instead of throwing.",
    },
    {
      name: "merge",
      signature: "merge(other: Heap<T>): PairingHeap<T>",
      doc: "Link two pairing heaps with a single comparison; the argument is consumed.",
      params: [mergeValuesParam],
      invoke: (heap, args) => {
        const values = arg<unknown[]>(args, 0, "values");
        const other = new PairingHeap<unknown>(heap.compare);
        for (const value of values) other.push(value);
        return heap.merge(other);
      },
      resultKind: "this",
      mutates: true,
      note: "The disposable heap's handles die with it; only this instance's labels survive the merge.",
    },
    {
      name: "hasValueIndex",
      signature: "get hasValueIndex(): boolean",
      doc: "Return true once a value-based decreaseKey has built the lazy value index.",
      invoke: (heap) => heap.hasValueIndex,
      resultKind: "boolean",
    },
    {
      name: "height",
      signature: "get height(): number",
      doc: "Return the depth of the deepest node (an O(n) walk — pairing trees store no height).",
      invoke: (heap) => heap.height,
      resultKind: "number",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every element and retire every handle.",
      invoke: (heap) => heap.clear(),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "Return true when the heap holds no elements.",
      invoke: (heap) => heap.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Return a fresh array in pre-order (children last-to-first).",
      invoke: (heap) => heap.toArray(),
      resultKind: "list",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Return the versioned JSON record; handles are not serialized.",
      invoke: (heap) => heap.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check heap order, links, size, owners, the push-order list, and the value index.",
      invoke: (heap) => heap.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Return a snapshot iterator in pre-order.",
      invoke: (heap) => heap[Symbol.iterator](),
      resultKind: "iterator",
      note: "Snapshot iterator: mutating the heap mid-iteration throws ConcurrentModificationError.",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json, compare?): PairingHeap<T>",
      doc: "Rebuild a heap from a serialize() record; handles are not restored (new ones are issued).",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"PairingHeap","version":1,"values":[1,2,3]}',
          description: "Serialized PairingHeap record (string or already-parsed object).",
        },
        compareParam,
      ],
      invoke: (args) => PairingHeap.deserialize(arg(args, 0, "json"), args[1] as ((a: unknown, b: unknown) => number) | undefined),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Pairing tree + live handle table",
    note: "The public API exposes no node accessor; this view reads the internal root and push-order list through a guarded read-only cast, so the tree and the handle table are the real ones. Fallback if unavailable: values only, no tree.",
    render(host, heap) {
      const nodes = liveNodes(heap);
      const root = readInternal<PairingNodeLike>(heap, "_root");
      renderSections(host, [
        {
          title: "Pairing tree",
          hint: "root = minimum; badge = number of children. Children are a right-sibling list.",
          draw: (into) => {
            if (!root) {
              if (heap.size > 0) {
                renderSequence(into, cellsFromValues(heap.toArray()), { maxCells: 48 });
                return;
              }
              renderTree(into, null);
              return;
            }
            renderTree(into, nodeSpec(root, "n"), { siblingGap: 46, levelGap: 74, maxNodes: 160 });
          },
        },
        {
          title: "Live handles (value → handle)",
          hint: nodes ? "labels h1…hn in push order; these are the objects push returned" : "internal push-order list unavailable",
          draw: (into) => {
            if (!nodes) {
              renderGrid(into, [], { emptyLabel: "handle table unavailable" });
              return;
            }
            const rows = nodes.map((node, index) => [
              handleLabel(index),
              labelOf(node.value),
              node === root ? "root" : node.parent ? "child" : "detached",
              childCount(node),
            ]);
            renderGrid(into, rows, {
              headers: ["label", "value", "position", "children"],
              maxRows: 40,
              highlightRows: nodes.map((node, index) => (node === root ? index : -1)).filter((index) => index >= 0),
            });
          },
        },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (heap) => {
    const nodes = liveNodes(heap);
    const root = readInternal<PairingNodeLike>(heap, "_root");
    return [
      { label: "size", value: String(heap.size) },
      peekField("peek()", heap.peek()),
      { label: "height", value: `${heap.height}`, hint: "O(n) walk; pairing trees store no height" },
      { label: "live handles", value: nodes ? String(nodes.length) : "unknown", hint: "push-order list = valid decreaseKey/delete targets" },
      { label: "root children", value: root ? String(childCount(root)) : "0", hint: "pop pairs these in two passes" },
      { label: "value index", value: heap.hasValueIndex ? "built" : "lazy (not built)", hint: "value-based decreaseKey builds it" },
    ];
  },
});
