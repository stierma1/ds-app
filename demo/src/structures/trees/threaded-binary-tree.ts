/**
 * ThreadedBinaryTree — a BST whose nodes also form a doubly linked in-order list.
 *
 * The whole point is the thread, so the visualizer is a dedicated renderer: the real
 * binary layout with dashed arcs drawn from each node's live `rightThread` (and the
 * focused node's `leftThread`). A plain BST drawing would hide the only thing that makes
 * this structure different.
 */
import { ThreadedBinaryTree } from "@ds/trees/index.ts";
import type { ThreadedNode } from "@ds/trees/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { htmlEl, labelOf } from "../../viz/index.ts";
import {
  compareParam,
  countBinaryLeaves,
  describeBstNode,
  inOrderKeys,
  keysText,
  type BstNode,
} from "./shared.ts";
import {
  bstMethods,
  nodeFor,
  recordStepFocus,
  searchFocus,
  stepFocus,
} from "./ordered-map-methods.ts";
import { renderThreadedTree } from "./threaded-view.ts";

type ThreadedAny = ThreadedNode<unknown, unknown>;

/** Level-order insertion: 7 nodes, height 2, 6 successor + 6 predecessor threads. */
const SEED_KEYS: readonly number[] = [50, 30, 70, 20, 40, 60, 80];

const asThreaded = (node: unknown): ThreadedAny => node as ThreadedAny;

function describeThreadedNode(node: ThreadedAny): string {
  return [
    describeBstNode(node as unknown as BstNode),
    `rightThread=${node.rightThread === null ? "null" : labelOf(node.rightThread.key)}`,
    `leftThread=${node.leftThread === null ? "null" : labelOf(node.leftThread.key)}`,
  ].join(" · ");
}

interface ThreadStats {
  nodes: number;
  rightThreads: number;
  leftThreads: number;
  chain: unknown[];
  chainClosed: boolean;
}

/** Count non-null threads and walk the successor chain — both use only public API. */
function threadStats(tree: ThreadedBinaryTree<unknown, unknown>): ThreadStats {
  let nodes = 0;
  let rightThreads = 0;
  let leftThreads = 0;
  const stack: ThreadedAny[] = tree.root === null ? [] : [asThreaded(tree.root)];
  while (stack.length > 0) {
    const node = stack.pop()!;
    nodes += 1;
    if (node.rightThread !== null) rightThreads += 1;
    if (node.leftThread !== null) leftThreads += 1;
    if (node.left !== null) stack.push(asThreaded(node.left));
    if (node.right !== null) stack.push(asThreaded(node.right));
  }
  const chain: unknown[] = [];
  let node: BstNode | null = tree.minNode();
  let guard = 0;
  while (node !== null && guard <= tree.size) {
    chain.push(node.key);
    node = tree.successorNode(node) as BstNode | null;
    guard += 1;
  }
  return { nodes, rightThreads, leftThreads, chain, chainClosed: node === null };
}

const threadedNeighborMethods = [
  {
    name: "successorNode",
    signature: "successorNode(node: TreeNode<[K, V]>): TreeNode<[K, V]> | null",
    doc: "O(1) in-order successor: one ownership check and a rightThread read, with no descent and no stack.",
    params: [
      {
        name: "key",
        type: "K",
        required: true,
        kind: "value" as const,
        placeholder: "40",
        description: "Key of the node to step from; the adapter resolves it to the live node object.",
      },
    ],
    invoke: (tree: ThreadedBinaryTree<unknown, unknown>, args: readonly unknown[]) => {
      const key = arg(args, 0, "key");
      const target = asThreaded(nodeFor(tree, key));
      const result = tree.successorNode(target);
      recordStepFocus(tree, {
        from: key,
        to: result === null ? null : (result as BstNode).key,
        direction: "successor",
      });
      return result;
    },
    resultKind: "custom" as const,
    formatResult: (value: unknown) =>
      value === null
        ? "null   // no successor: this was the maximum"
        : describeThreadedNode(asThreaded(value)),
    note: "Takes a node object, unlike successor(key); the page resolves your key to the live node.",
  },
  {
    name: "predecessorNode",
    signature: "predecessorNode(node: TreeNode<[K, V]>): TreeNode<[K, V]> | null",
    doc: "O(1) in-order predecessor: one ownership check and a leftThread read.",
    params: [
      {
        name: "key",
        type: "K",
        required: true,
        kind: "value" as const,
        placeholder: "40",
        description: "Key of the node to step from; the adapter resolves it to the live node object.",
      },
    ],
    invoke: (tree: ThreadedBinaryTree<unknown, unknown>, args: readonly unknown[]) => {
      const key = arg(args, 0, "key");
      const target = asThreaded(nodeFor(tree, key));
      const result = tree.predecessorNode(target);
      recordStepFocus(tree, {
        from: key,
        to: result === null ? null : (result as BstNode).key,
        direction: "predecessor",
      });
      return result;
    },
    resultKind: "custom" as const,
    formatResult: (value: unknown) =>
      value === null
        ? "null   // no predecessor: this was the minimum"
        : describeThreadedNode(asThreaded(value)),
    note: "Takes a node object, unlike predecessor(key); the page resolves your key to the live node.",
  },
  {
    name: "threadWalk",
    signature: "minNode() then successorNode() until null (composed demo)",
    doc: "Walk the whole in-order thread chain forward in O(n) total, with no recursion and no stack.",
    invoke: (tree: ThreadedBinaryTree<unknown, unknown>) => {
      const stats = threadStats(tree);
      return {
        steps: stats.chain.length,
        keys: stats.chain,
        closed: stats.chainClosed,
        note: "each step is an O(1) rightThread read after the first minNode() descent",
      };
    },
    resultKind: "json" as const,
    note: "Adapter demo, composed from minNode() + successorNode(); not an extra library API.",
  },
];


export const threadedBinaryTree = defineStructure<ThreadedBinaryTree<unknown, unknown>>({
  meta: {
    id: "threaded-binary-tree",
    name: "Threaded Binary Tree",
    module: "trees",
    phase: 1,
    family: "Thread-linked ordered map",
    summary:
      "BinarySearchTree whose nodes carry explicit leftThread/rightThread pointers to their in-order predecessor and successor, so neighbor steps are O(1) without a parent pointer or a stack.",
    useCases:
      "Use a threaded tree when the dominant operation is stepping through the sorted order one node at a time and you cannot afford a stack: an iterator or cursor over an ordered index, a database-style scan that must resume at the next key, or a memory-constrained setting where an explicit traversal stack is the expensive part. A plain BST already has parent pointers here, so the base class can step in amortized O(1) across a full sweep, but a single step is O(h) worst case and repeated random steps pay it every time; the threads make every single step O(1) unconditionally. The cost is memory and bookkeeping: two extra pointer fields per node, and every insert or delete must patch the neighbors (this implementation does it in O(1) from the predecessor/successor the search already found, so no post-pass traversal is needed). Prefer a plain BinarySearchTree when memory per node matters and you iterate in bulk, and prefer a balanced tree when the input may be sorted — threading does not rebalance, so a spine still makes get/set/delete O(n).",
    complexity: [
      { operation: "successorNode / predecessorNode", bound: "O(1)", note: "one ownership check plus a thread read — no descent, no stack" },
      { operation: "thread maintenance on insert / delete", bound: "O(1)", note: "neighbors found for free by the base search" },
      { operation: "get / has / set / delete", bound: "O(h)", note: "unchanged from BinarySearchTree; h ∈ [log n, n]" },
      { operation: "successor / predecessor (by key)", bound: "O(h)", note: "these do NOT use the threads" },
      { operation: "min / max / minNode / maxNode", bound: "O(h)", note: "spine walks" },
      { operation: "full in-order walk via threads", bound: "O(n)", note: "n-1 O(1) steps after one minNode descent" },
      { operation: "entries / keys / values / range", bound: "O(n) or O(h + k)", note: "base-class snapshots; the threads are not used" },
      { operation: "at / indexOf", bound: "O(h)", note: "subtree sizes still maintained" },
      { operation: "serialize", bound: "O(n)", note: "sorted entries only — threads are not stored" },
      { operation: "deserialize", bound: "O(n log n)", note: "median-first inserts rebuild a balanced tree and re-thread it" },
    ],
    caveats: [
      "successorNode/predecessorNode take NODE objects, unlike successor(key)/predecessor(key) which take keys. This page resolves a key to the live node.",
      "Threads live in two extra fields (leftThread/rightThread) alongside left/right/parent — this is not the classic null-slot-reuse scheme, so expect ~2 pointers more per node than a plain BST.",
      "Threads are maintained incrementally on insert/delete by the base-class hooks; there is no separate build-then-thread pass, and a node built outside the tree has null threads.",
      "serialize() stores only the sorted entries: the shape AND the threads are lost. deserialize() rebuilds a balanced tree median-first and re-threads it, so a round-trip changes the drawing.",
      "Threading does not rebalance: inserting sorted keys still degenerates to a path, and keyed operations stay O(n).",
      "A node handle is only valid while it belongs to the tree: delete() and clear() invalidate it and successorNode() then throws TypeError.",
    ],
    tags: ["tree", "bst", "threaded", "in-order successor", "iterator", "cursor", "O(1) step"],
  },

  factory: {
    create: () => {
      const tree = new ThreadedBinaryTree<unknown, unknown>();
      for (const key of SEED_KEYS) tree.set(key, `v${key}`);
      return tree;
    },
    initialState:
      "7 keys inserted in level order (50, 30, 70, 20, 40, 60, 80): height 2, in-order 20 · 30 · 40 · 50 · 60 · 70 · 80, with 6 successor + 6 predecessor threads.",
  },

  methods: [
    ...bstMethods.filter((method) => method.name !== "serialize" && method.name !== "validate"),
    ...threadedNeighborMethods,
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit the sorted entries as JSON — neither the shape nor the threads are stored.",
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check BST invariants, then sweep the thread chain verifying every left/right thread pointer.",
      invoke: (tree) => tree.validate(),
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<K, V>(json: unknown, compare?): ThreadedBinaryTree<K, V>",
      doc: "Rebuild a balanced threaded tree from serialize() output; threads are re-created by the insert hooks.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"ThreadedBinaryTree","version":1,"entries":[[20,"v20"],…]}',
          description: "Serialized threaded tree record (paste the output of serialize()).",
        },
        compareParam,
      ],
      invoke: (args) =>
        ThreadedBinaryTree.deserialize<unknown, unknown>(args[0], args[1] as never),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Tree + in-order threads",
    note: "Drawn from tree.root; dashed green arcs are the real rightThread pointers (in-order successors) read off the live ThreadedNodes, and the focused node also shows its leftThread in blue. This is the structure, not an annotation invented from ordered entries.",
    render(host, tree) {
      const step = stepFocus(tree);
      const search = searchFocus(tree);
      const focusKey = step?.from ?? search?.target;
      const order = inOrderKeys(tree);
      const stats = threadStats(tree);
      const parts = [
        `${stats.nodes} node${stats.nodes === 1 ? "" : "s"}`,
        `height ${tree.height}`,
        `${stats.rightThreads} rightThreads · ${stats.leftThreads} leftThreads`,
        `in-order chain ${keysText(order, 10)}`,
      ];
      if (step !== undefined) {
        parts.push(
          `${step.direction} of ${labelOf(step.from)} → ${step.to === null ? "null (edge of the order)" : labelOf(step.to)}`,
        );
      }
      if (search !== undefined) {
        parts.push(`last descent for ${labelOf(search.target)}: ${keysText(search.keys, 6)}`);
      }
      const info = renderThreadedTree(host, asThreadedOrNull(tree.root), {
        caption: parts.join(" · "),
        focusKey,
        focusDirection: step?.direction,
        maxNodes: 80,
      });
      if (info.truncated || info.hidden > 0) {
        const note = htmlEl("p", { className: "viz-note" });
        note.textContent = `${info.truncated ? `first ${info.count} of ${stats.nodes} nodes shown` : `${info.count} nodes shown`}${
          info.hidden > 0 ? ` · ${info.hidden} thread${info.hidden === 1 ? "" : "s"} leave the visible subset` : ""
        }.`;
        host.append(note);
      }
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    const stats = threadStats(tree);
    const order = inOrderKeys(tree);
    return [
      { label: "size", value: String(tree.size), hint: "O(1) — counted per insert/delete" },
      { label: "height", value: String(tree.height), hint: "threads do not rebalance: sorted input still builds a spine" },
      { label: "root", value: tree.root === null ? "null" : labelOf(tree.root.key) },
      { label: "leaves", value: String(countBinaryLeaves(tree.root)) },
      { label: "threads", value: `${stats.rightThreads} right · ${stats.leftThreads} left`, hint: "non-null thread pointers (2 per node at most)" },
      { label: "thread chain", value: keysText(stats.chain, 14), hint: "minNode() then repeated successorNode(); no recursion" },
      { label: "chain closed", value: String(stats.chainClosed), hint: "true when the walk ended at the maximum" },
      { label: "in-order", value: keysText(order, 14) },
      { label: "validate", value: String(tree.validate()), hint: "includes a full thread-pointer sweep" },
    ];
  },
});

function asThreadedOrNull(node: BstNode | null): ThreadedAny | null {
  return node === null ? null : asThreaded(node);
}
