/**
 * OrderedMap method descriptors shared by BinarySearchTree and ThreadedBinaryTree.
 *
 * Both classes expose the same surface (ThreadedBinaryTree only overrides successorNode /
 * predecessorNode / serialize / validate), so the descriptors are written once and every
 * `invoke` calls the instance method — virtual dispatch picks up the threaded overrides.
 * The two node-neighbor methods are exported separately so the threaded page can replace
 * them with its O(1) versions.
 */
import type { BinarySearchTree } from "@ds/trees/index.ts";
import { arg, optArg } from "../../registry/types.ts";
import type { MethodDescriptor, ParamDescriptor } from "../../registry/types.ts";
import { labelOf } from "../../viz/index.ts";
import {
  describeBstNode,
  descentPath,
  entryText,
  keyParam,
  optionalKeyParam,
  valueParam,
} from "./shared.ts";
import type { BstNode } from "./shared.ts";

type Tree = BinarySearchTree<unknown, unknown>;

/* -------------------------------------------------------------------------- */
/* Per-instance focus so the drawing can annotate the last query               */
/* -------------------------------------------------------------------------- */

export interface SearchFocus {
  keys: unknown[];
  target: unknown;
  found: boolean;
  version: number;
}

export interface StepFocus {
  from: unknown;
  to: unknown | null;
  direction: "successor" | "predecessor";
  version: number;
}

const SEARCH = new WeakMap<Tree, SearchFocus>();
const STEP = new WeakMap<Tree, StepFocus>();

/** The last get/has/set/delete descent, or undefined after the tree changed. */
export function searchFocus(tree: Tree): SearchFocus | undefined {
  const focus = SEARCH.get(tree);
  return focus !== undefined && focus.version === tree.version ? focus : undefined;
}

/** The last predecessorNode/successorNode step, or undefined after the tree changed. */
export function stepFocus(tree: Tree): StepFocus | undefined {
  const focus = STEP.get(tree);
  return focus !== undefined && focus.version === tree.version ? focus : undefined;
}

function recordSearch(tree: Tree, target: unknown, keys: unknown[], found: boolean): void {
  SEARCH.set(tree, { keys, target, found, version: tree.version });
}

/** Record a node-neighbor step so the visualizer can annotate from → to. */
export function recordStepFocus(tree: Tree, focus: Omit<StepFocus, "version">): void {
  STEP.set(tree, { ...focus, version: tree.version });
}

/* -------------------------------------------------------------------------- */
/* Descriptor helpers                                                          */
/* -------------------------------------------------------------------------- */

const formatEntry = (value: unknown): string =>
  value === undefined ? "undefined   // no such entry" : entryText(value);

const formatNode = (value: unknown): string =>
  value === null || value === undefined ? "null   // no such node" : describeBstNode(value as BstNode);

const boundParam = (name: "loBound" | "hiBound", label: string): ParamDescriptor => ({
  name,
  type: '"inclusive" | "exclusive"',
  required: false,
  kind: "enum",
  default: "inclusive",
  choices: [
    { label: "inclusive", value: "inclusive" },
    { label: "exclusive", value: "exclusive" },
  ],
  description: `Whether the ${label} bound itself is included.`,
});

const indexParam: ParamDescriptor = {
  name: "index",
  type: "number",
  required: true,
  kind: "integer",
  placeholder: "0",
  description: "0-based rank; out-of-range returns undefined.",
};

/* -------------------------------------------------------------------------- */
/* The base method list                                                        */
/* -------------------------------------------------------------------------- */

export const bstMethods: readonly MethodDescriptor<Tree>[] = [
  {
    name: "root",
    signature: "get root(): BSTNode<K, V> | null",
    doc: "Return the live root node (key, value, subtree size, links) or null.",
    invoke: (tree) => tree.root,
    resultKind: "custom",
    formatResult: (value) =>
      value === null
        ? "null   // empty tree"
        : describeBstNode(value as BstNode),
  },
  {
    name: "height",
    signature: "get height(): number",
    doc: "Longest root-to-leaf edge count (-1 when empty); watch it climb on sorted input.",
    invoke: (tree) => tree.height,
    resultKind: "number",
  },
  {
    name: "size",
    signature: "get size(): number",
    doc: "Cached node count — O(1) here, unlike BinaryTree.",
    invoke: (tree) => tree.size,
    resultKind: "number",
  },
  {
    name: "set",
    signature: "set(key: K, value: V): this",
    doc: "Insert or overwrite a key in O(h), recording the descent path in the drawing.",
    params: [
      keyParam("Key to insert or update. undefined/null are rejected by the library."),
      valueParam(),
    ],
    invoke: (tree, args) => {
      const key = arg(args, 0, "key");
      const value = arg(args, 1, "value");
      const path = descentPath(tree, key);
      const result = tree.set(key, value);
      recordSearch(tree, key, path.keys, true);
      return result;
    },
    resultKind: "this",
    mutates: true,
  },
  {
    name: "get",
    signature: "get(key: K): V | undefined",
    doc: "Look up a key in O(h) and highlight the keys it compared against.",
    params: [keyParam("Key to look up; absent keys return undefined.")],
    invoke: (tree, args) => {
      const key = arg(args, 0, "key");
      const path = descentPath(tree, key);
      const result = tree.get(key);
      recordSearch(tree, key, path.keys, path.found);
      return result;
    },
  },
  {
    name: "has",
    signature: "has(key: K): boolean",
    doc: "Membership test with the same O(h) descent as get().",
    params: [keyParam("Key to test.")],
    invoke: (tree, args) => {
      const key = arg(args, 0, "key");
      const path = descentPath(tree, key);
      const result = tree.has(key);
      recordSearch(tree, key, path.keys, path.found);
      return result;
    },
    resultKind: "boolean",
  },
  {
    name: "delete",
    signature: "delete(key: K): boolean",
    doc: "Remove a key in O(h); returns false when it was absent.",
    params: [keyParam("Key to remove.")],
    invoke: (tree, args) => {
      const key = arg(args, 0, "key");
      const path = descentPath(tree, key);
      const result = tree.delete(key);
      recordSearch(tree, key, path.keys, result);
      return result;
    },
    resultKind: "boolean",
    mutates: true,
  },
  {
    name: "min",
    signature: "min(): [K, V] | undefined",
    doc: "Leftmost entry — the smallest key — in O(h).",
    invoke: (tree) => tree.min(),
    formatResult: formatEntry,
  },
  {
    name: "max",
    signature: "max(): [K, V] | undefined",
    doc: "Rightmost entry — the largest key — in O(h).",
    invoke: (tree) => tree.max(),
    formatResult: formatEntry,
  },
  {
    name: "minNode",
    signature: "minNode(): BSTNode<K, V> | null",
    doc: "Return the live minimum node (with subtree size and links), not just its entry.",
    invoke: (tree) => tree.minNode(),
    formatResult: formatNode,
  },
  {
    name: "maxNode",
    signature: "maxNode(): BSTNode<K, V> | null",
    doc: "Return the live maximum node.",
    invoke: (tree) => tree.maxNode(),
    formatResult: formatNode,
  },
  {
    name: "predecessor",
    signature: "predecessor(key: K): [K, V] | undefined",
    doc: "Largest entry strictly below a key; works even when the key is absent.",
    params: [keyParam("Bound key; the result is strictly less than it.")],
    invoke: (tree, args) => tree.predecessor(arg(args, 0, "key")),
    formatResult: formatEntry,
  },
  {
    name: "successor",
    signature: "successor(key: K): [K, V] | undefined",
    doc: "Smallest entry strictly above a key; works even when the key is absent.",
    params: [keyParam("Bound key; the result is strictly greater than it.")],
    invoke: (tree, args) => tree.successor(arg(args, 0, "key")),
    formatResult: formatEntry,
  },
  {
    name: "at",
    signature: "at(index: number): [K, V] | undefined",
    doc: "Select the entry at a 0-based rank in O(h) using per-node subtree sizes.",
    params: [indexParam],
    invoke: (tree, args) => tree.at(arg(args, 0, "index")),
    formatResult: formatEntry,
  },
  {
    name: "indexOf",
    signature: "indexOf(key: K): number",
    doc: "Rank of a key in O(h) (number of smaller keys), or -1 when absent.",
    params: [keyParam("Key whose in-order rank to compute.")],
    invoke: (tree, args) => tree.indexOf(arg(args, 0, "key")),
    resultKind: "number",
  },
  {
    name: "range",
    signature: "range(lo?: K, hi?: K, options?: RangeOptions<K>): IterableIterator<[K, V]>",
    doc: "Iterate the entries between two bounds in O(h + k), honoring inclusive/exclusive ends.",
    params: [
      optionalKeyParam("lo", "Lower bound; blank means from the minimum."),
      optionalKeyParam("hi", "Upper bound; blank means to the maximum."),
      boundParam("loBound", "lower"),
      boundParam("hiBound", "upper"),
    ],
    invoke: (tree, args) => {
      const lo = optArg(args, 0);
      const hi = optArg(args, 1);
      const loBound = optArg<"inclusive" | "exclusive">(args, 2) ?? "inclusive";
      const hiBound = optArg<"inclusive" | "exclusive">(args, 3) ?? "inclusive";
      return tree.range(lo, hi, { lo: loBound, hi: hiBound });
    },
    resultKind: "iterator",
    note: "Materializes the k entries before returning the snapshot iterator; lo > hi yields nothing.",
  },
  {
    name: "keys",
    signature: "keys(): IterableIterator<K>",
    doc: "Iterate every key in ascending order.",
    invoke: (tree) => tree.keys(),
    resultKind: "iterator",
  },
  {
    name: "values",
    signature: "values(): IterableIterator<V>",
    doc: "Iterate every mapped value in key order.",
    invoke: (tree) => tree.values(),
    resultKind: "iterator",
  },
  {
    name: "entries",
    signature: "entries(): IterableIterator<[K, V]>",
    doc: "Iterate [key, value] pairs in key order.",
    invoke: (tree) => tree.entries(),
    resultKind: "iterator",
  },
  {
    name: "preorder",
    signature: "preorder(): IterableIterator<[K, V]>",
    doc: "Root, left, right — the insertion-shaped walk.",
    invoke: (tree) => tree.preorder(),
    resultKind: "iterator",
  },
  {
    name: "inorder",
    signature: "inorder(): IterableIterator<[K, V]>",
    doc: "Left, root, right — identical to entries(): the sorted traversal.",
    invoke: (tree) => tree.inorder(),
    resultKind: "iterator",
    note: "Alias for entries(); the rank badges in the drawing are this order.",
  },
  {
    name: "postorder",
    signature: "postorder(): IterableIterator<[K, V]>",
    doc: "Left, right, root — children before parents.",
    invoke: (tree) => tree.postorder(),
    resultKind: "iterator",
  },
  {
    name: "levelOrder",
    signature: "levelOrder(): IterableIterator<[K, V]>",
    doc: "Breadth-first by depth — the shape of the drawing, row by row.",
    invoke: (tree) => tree.levelOrder(),
    resultKind: "iterator",
  },
  {
    name: "eulerTour",
    signature: "eulerTour(): IterableIterator<[K, V]>",
    doc: "Full Euler tour, 2n-1 entries: each node on entry and on every return.",
    invoke: (tree) => tree.eulerTour(),
    resultKind: "iterator",
  },
  {
    name: "clear",
    signature: "clear(): void",
    doc: "Drop the root and invalidate every outstanding node handle (O(1)).",
    invoke: (tree) => tree.clear(),
    resultKind: "void",
    mutates: true,
  },
  {
    name: "isEmpty",
    signature: "isEmpty(): boolean",
    doc: "True when the tree holds no nodes.",
    invoke: (tree) => tree.isEmpty(),
    resultKind: "boolean",
  },
  {
    name: "toArray",
    signature: "toArray(): Array<[K, V]>",
    doc: "In-order snapshot of every entry, sorted by key.",
    invoke: (tree) => tree.toArray(),
    resultKind: "list",
  },
  {
    name: "serialize",
    signature: "serialize(): string",
    doc: "Emit the sorted entry list as JSON — the shape itself is not stored.",
    invoke: (tree) => tree.serialize(),
    resultKind: "string",
  },
  {
    name: "validate",
    signature: "validate(): true | string",
    doc: "Check ordering, parent links and subtree sizes; returns true or the first violation.",
    invoke: (tree) => tree.validate(),
  },
  {
    name: "[Symbol.iterator]()",
    signature: "[Symbol.iterator](): IterableIterator<[K, V]>",
    doc: "Iterate the entries in key order via a snapshot iterator.",
    invoke: (tree) => tree[Symbol.iterator](),
    resultKind: "iterator",
  },
];

/** The base (non-threaded) node-neighbor steps: an O(h) walk after an O(1) ownership check. */
export const bstNodeNeighborMethods: readonly MethodDescriptor<Tree>[] = [
  {
    name: "predecessorNode",
    signature: "predecessorNode(node: TreeNode<[K, V]>): TreeNode<[K, V]> | null",
    doc: "Step to the in-order predecessor of a NODE (not a key): left subtree's max, else the nearest left-turn ancestor.",
    params: [keyParam("Key of the node to step from; resolved to the live node object.")],
    invoke: (tree, args) => {
      const key = arg(args, 0, "key");
      const node = nodeFor(tree, key);
      const result = tree.predecessorNode(node);
      recordStepFocus(tree, { from: key, to: result === null ? null : result.value[0], direction: "predecessor" });
      return result;
    },
    formatResult: formatNode,
    note: "Takes a node object, unlike predecessor(key). The page resolves your key to the live node.",
  },
  {
    name: "successorNode",
    signature: "successorNode(node: TreeNode<[K, V]>): TreeNode<[K, V]> | null",
    doc: "Step to the in-order successor of a NODE: right subtree's min, else the nearest right-turn ancestor.",
    params: [keyParam("Key of the node to step from; resolved to the live node object.")],
    invoke: (tree, args) => {
      const key = arg(args, 0, "key");
      const node = nodeFor(tree, key);
      const result = tree.successorNode(node);
      recordStepFocus(tree, { from: key, to: result === null ? null : result.value[0], direction: "successor" });
      return result;
    },
    formatResult: formatNode,
    note: "Takes a node object, unlike successor(key). The page resolves your key to the live node.",
  },
];

/** O(h) key -> live node resolution with a readable error for the node-taking methods. */
export function nodeFor(tree: Tree, key: unknown): BstNode {
  let node = tree.root;
  while (node !== null) {
    const comparison = tree.compare(key, node.key);
    if (comparison === 0) return node;
    node = comparison < 0 ? node.left : node.right;
  }
  throw new TypeError(`no node with key ${labelOf(key)}`);
}
