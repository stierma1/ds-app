/**
 * FibonacciHeap — a circular root list of heap-ordered trees with lazy consolidation. Push and
 * merge are O(1), and decreaseKey is O(1) amortized through cuts and cascading cuts; the
 * restructuring is deferred to pop. The page draws the root list and the marked/degree state
 * that makes the amortized analysis work, plus the live handle table.
 */
import { FibonacciHeap } from "@ds/heaps/index.ts";
import type { HeapHandle } from "@ds/heaps/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import type { TreeNodeSpec } from "../../viz/index.ts";
import { cellsFromValues, labelOf, renderGrid, renderSequence, renderTree } from "../../viz/index.ts";
import {
  SEED_VALUES,
  compareParam,
  forestSpec,
  mergeValuesParam,
  peekField,
  readInternal,
  renderSections,
  valueParam,
} from "./common.ts";

interface FibonacciNodeLike {
  value: unknown;
  degree: number;
  marked: boolean;
  parent: FibonacciNodeLike | null;
  child: FibonacciNodeLike | null;
  left: FibonacciNodeLike;
  right: FibonacciNodeLike;
  pushedBefore: FibonacciNodeLike | null;
  pushedAfter: FibonacciNodeLike | null;
}

const NODE_LIMIT = 240;

function liveNodes(heap: FibonacciHeap<unknown>): FibonacciNodeLike[] | null {
  const order = readInternal<{ first: FibonacciNodeLike | null }>(heap, "_pushed");
  if (!order) return null;
  const nodes: FibonacciNodeLike[] = [];
  let node: FibonacciNodeLike | null = order.first;
  while (node !== null && nodes.length < NODE_LIMIT) {
    nodes.push(node);
    node = node.pushedAfter;
  }
  return nodes;
}

function roots(heap: FibonacciHeap<unknown>): FibonacciNodeLike[] | null {
  const root = readInternal<FibonacciNodeLike>(heap, "_root");
  if (!root) return null;
  const out: FibonacciNodeLike[] = [];
  let node: FibonacciNodeLike = root;
  do {
    out.push(node);
    node = node.right;
  } while (node !== root && out.length < NODE_LIMIT);
  return out;
}

function minNode(heap: FibonacciHeap<unknown>): FibonacciNodeLike | null {
  return readInternal<FibonacciNodeLike>(heap, "_min");
}

function handleLabel(index: number): string {
  return `h${index + 1}`;
}

function findNodeByLabel(
  nodes: readonly FibonacciNodeLike[],
  label: string,
): { node: FibonacciNodeLike; index: number } | null {
  const match = /^h(\d+)$/i.exec(label.trim());
  if (!match) return null;
  const index = Number(match[1]) - 1;
  const node = nodes[index];
  return node ? { node, index } : null;
}

let lastTargetPath = "";

function nodeSpec(
  node: FibonacciNodeLike,
  path: string,
  isMin: boolean,
  depth = 0,
): TreeNodeSpec {
  const children: TreeNodeSpec[] = [];
  if (depth < 24 && node.child) {
    let child: FibonacciNodeLike = node.child;
    let index = 0;
    do {
      children.push(nodeSpec(child, `${path}.${index}`, false, depth + 1));
      child = child.right;
      index += 1;
    } while (child !== node.child && index < 64);
  }
  return {
    key: path,
    label: labelOf(node.value),
    badge: `d${node.degree}${node.marked ? "•" : ""}`,
    children,
    highlight: isMin,
    tone: isMin ? "hot" : node.marked ? "dim" : "normal",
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

export const fibonacciHeap = defineStructure<FibonacciHeap<unknown>>({
  meta: {
    id: "fibonacci-heap",
    name: "FibonacciHeap",
    module: "heaps",
    phase: 3,
    family: "Meldable heap (lazy Fibonacci forest)",
    summary:
      "Fibonacci heap: a circular root list of heap-ordered trees with deferred consolidation — O(1) push and merge, O(1) amortized decreaseKey, and O(log n) amortized pop.",
    useCases:
      "The Fibonacci heap exists for one operation: decreaseKey in O(1) amortized time, which makes it the textbook choice for Dijkstra and Prim on dense graphs where each edge relaxation may lower a key. Push and merge are also O(1), so it is an excellent meldable queue when you are willing to pay at pop time: consolidation links roots of equal degree all at once, and the potential argument spreads that cost over the operations that created the roots. The price is constant factors and complexity: nodes carry parent, child, left/right sibling pointers and a mark bit, which makes it several times slower than a binary or pairing heap for push/pop-only workloads, and the bounds are amortized, so one pop can be expensive. Pairing heaps are the usual practical alternative — weaker decreaseKey bound (O(log n) amortized) but much smaller constants — and indexed binary heaps are the simple choice when keys are integers and you just need O(log n) decreaseKey. Choose this when the algorithm's complexity proof depends on O(1) decreaseKey, or when melding dominates and you can tolerate lazy cleanup.",
    complexity: [
      { operation: "push", bound: "O(1)", note: "splice a singleton into the root list; returns a handle" },
      { operation: "pop", bound: "O(log n) amortized", note: "consolidate roots of equal degree" },
      { operation: "peek", bound: "O(1)", note: "cached minimum pointer" },
      { operation: "merge(other)", bound: "O(1)", note: "splice two root lists; folding value indexes costs extra" },
      { operation: "decreaseKey(handle, v)", bound: "O(1) amortized", note: "cut + cascading cuts to the root list" },
      { operation: "delete(handle)", bound: "O(log n) amortized", note: "cut to the root list, then pop" },
      { operation: "build(values)", bound: "O(n)", note: "n O(1) pushes" },
      { operation: "height", bound: "O(n)", note: "walks the forest; no cached height" },
    ],
    caveats: [
      "push returns a HeapHandle. Handles cannot cross the UI boundary, so this page labels them h1, h2, … in push order and resolves labels for you.",
      "Handles go stale when the element leaves the heap (pop, delete, clear, build, or a merge that consumes the other heap); decreaseKey/delete then return false instead of throwing.",
      "All bounds are amortized. push is O(1) but pop pays for the deferred consolidation, and one pop can touch many roots.",
      "merge(other) consumes its operand and only accepts another FibonacciHeap; a foreign heap throws UnsupportedError.",
      "The mark bit and degree shown on the badges are what the amortized analysis charges for; they are maintained lazily, so the drawn shape is the state *between* consolidations.",
      "Iteration is a pre-order forest walk, not sorted order.",
    ],
    tags: ["heap", "priority queue", "meldable", "fibonacci", "decrease-key", "amortized"],
  },

  factory: {
    create: () => {
      const heap = new FibonacciHeap<unknown>();
      for (const value of SEED_VALUES) heap.push(value);
      return heap;
    },
    initialState:
      "Ten values pushed (55, 11, 42, 3, 29, 63, 8, 17, 71, 24). Nothing has been popped, so no consolidation has run: the root list holds ten singleton trees, which is the lazy state Fibonacci heaps deliberately allow.",
  },

  methods: [
    {
      name: "push",
      signature: "push(value: T): HeapHandle<T>",
      doc: "Splice a singleton into the root list and return its handle in O(1).",
      params: [valueParam],
      invoke: (heap, args) => heap.push(arg(args, 0, "value")),
      mutates: true,
      formatResult: (value, heap) => {
        const nodes = liveNodes(heap);
        const handle = value as FibonacciNodeLike;
        const index = nodes ? nodes.indexOf(handle) : -1;
        const label = index >= 0 ? handleLabel(index) : "h?";
        return `HeapHandle ${label}  →  value ${labelOf(handle?.value)}\n\nStored in the adapter's table; use the label with decreaseKey/delete. Handles are not serialized.`;
      },
    },
    {
      name: "pop",
      signature: "pop(): T | undefined",
      doc: "Remove the minimum, promote its children to the root list, and consolidate equal degrees.",
      invoke: (heap) => heap.pop(),
      mutates: true,
      note: "This is where the deferred work happens: watch the root list shrink as equal degrees link.",
    },
    {
      name: "peek",
      signature: "peek(): T | undefined",
      doc: "Read the cached minimum root without removing it.",
      invoke: (heap) => heap.peek(),
    },
    {
      name: "decreaseKey",
      signature: "decreaseKey(target: HeapHandle<T> | T, newValue: T): boolean",
      doc: "Lower an element to newValue, cutting it to the root list with cascading cuts.",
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
        let handle: FibonacciNodeLike | undefined;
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
      doc: "Cut the handle's element to the root list and pop it in O(log n) amortized.",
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
    },
    {
      name: "merge",
      signature: "merge(other: Heap<T>): FibonacciHeap<T>",
      doc: "Splice two root lists in O(1); the argument is consumed.",
      params: [mergeValuesParam],
      invoke: (heap, args) => {
        const values = arg<unknown[]>(args, 0, "values");
        const other = new FibonacciHeap<unknown>(heap.compare);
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
      doc: "Return the depth of the deepest node across all trees (O(n) walk).",
      invoke: (heap) => heap.height,
      resultKind: "number",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop the forest and retire every handle.",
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
      doc: "Return a fresh array in pre-order forest order.",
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
      doc: "Check circular lists, degrees, heap order, size, owners, and the value index.",
      invoke: (heap) => heap.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Return a snapshot iterator in pre-order forest order.",
      invoke: (heap) => heap[Symbol.iterator](),
      resultKind: "iterator",
      note: "Snapshot iterator: mutating the heap mid-iteration throws ConcurrentModificationError.",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json, compare?): FibonacciHeap<T>",
      doc: "Rebuild a heap from a serialize() record; handles are not restored.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"FibonacciHeap","version":1,"values":[1,2,3]}',
          description: "Serialized FibonacciHeap record (string or already-parsed object).",
        },
        compareParam,
      ],
      invoke: (args) => FibonacciHeap.deserialize(arg(args, 0, "json"), args[1] as ((a: unknown, b: unknown) => number) | undefined),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Root list forest + live handle table",
    note: "No public node accessor: the forest, degrees and mark bits are read from the heap's internal root list through a guarded read-only cast, so the drawn shape is the real (lazily unconsolidated) state. Fallback if unavailable: no tree, values only.",
    render(host, heap) {
      const nodes = liveNodes(heap);
      const rootList = roots(heap);
      const min = minNode(heap);
      renderSections(host, [
        {
          title: "Root list (circular, in link order)",
          hint: "badge d[degree]• = marked. Equal degrees are only linked during pop (consolidation).",
          draw: (into) => {
            if (!rootList || rootList.length === 0) {
              if (heap.size > 0) {
                renderSequence(into, cellsFromValues(heap.toArray()), { maxCells: 48 });
                return;
              }
              renderTree(into, null);
              return;
            }
            const spec = forestSpec(
              "roots",
              rootList.map((node, index) => nodeSpec(node, `r${index}`, node === min)),
            );
            renderTree(into, spec, { levelGap: 74, siblingGap: 46, maxNodes: 160 });
          },
        },
        {
          title: "Live handles (value → handle)",
          hint: nodes ? "labels h1…hn in push order" : "internal push-order list unavailable",
          draw: (into) => {
            if (!nodes) {
              renderGrid(into, [], { emptyLabel: "handle table unavailable" });
              return;
            }
            const rows = nodes.map((node, index) => [
              handleLabel(index),
              labelOf(node.value),
              node === min ? "min" : node.parent ? "child" : "root",
              node.degree,
              node.marked ? "marked" : "—",
            ]);
            renderGrid(into, rows, {
              headers: ["label", "value", "place", "degree", "mark"],
              maxRows: 40,
              highlightRows: nodes.map((node, index) => (node === min ? index : -1)).filter((index) => index >= 0),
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
    const rootList = roots(heap);
    const nodes = liveNodes(heap);
    const marked = nodes ? nodes.filter((node) => node.marked).length : null;
    const degrees = rootList ? rootList.map((node) => node.degree) : [];
    return [
      { label: "size", value: String(heap.size) },
      peekField("peek()", heap.peek()),
      { label: "roots", value: rootList ? String(rootList.length) : "unknown", hint: "root-list length before consolidation" },
      { label: "root degrees", value: degrees.length === 0 ? "—" : degrees.join(", "), hint: "pop links equal degrees" },
      { label: "marked nodes", value: marked === null ? "unknown" : String(marked), hint: "cascading cuts charge these to decreaseKey" },
      { label: "height", value: String(heap.height) },
      { label: "value index", value: heap.hasValueIndex ? "built" : "lazy (not built)" },
    ];
  },
});
