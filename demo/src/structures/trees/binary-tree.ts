/**
 * BinaryTree — the plain, unordered binary tree with real node access.
 *
 * This page draws the live node graph (`tree.root` with left/right/parent) and folds in
 * the module's LCA index: `buildLca(tree, method)` snapshots the same tree and the query
 * methods below run against that cached index.
 */
import { BinaryTree, buildLca, deserializeLca } from "@ds/trees/index.ts";
import type { TreeNode } from "@ds/trees/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import { disposeTree, labelOf, renderTree, treeFromBinaryRoot } from "../../viz/index.ts";
import {
  countBinaryLeaves,
  describeTreeNode,
  elementParam,
  findBinaryNode,
  sameValue,
} from "./shared.ts";
import {
  lcaCacheStatus,
  lcaCurrent,
  lcaFor,
  lcaMethodParam,
  lcaNode,
} from "./lca-support.ts";
import type { LcaMethod } from "./lca-support.ts";

/** Perfect 7-node tree: root 8, children 4/12, leaves 2, 6, 10, 14. */
const SEED_VALUES: ReadonlyArray<number | null> = [8, 4, 12, 2, 6, 10, 14];

const valuesParam: ParamDescriptor = {
  name: "values",
  type: "Array<T | null>",
  required: true,
  kind: "json",
  placeholder: "[8, 4, 12, 2, 6, 10, 14]",
  description:
    "Level-order array with null holes. The first value is the root; children are filled breadth-first.",
};

/** Remember the last LCA query so the drawing can annotate a / b / LCA. */
interface LcaFocus {
  a: unknown;
  b?: unknown;
  lca: unknown;
  version: number;
}

const FOCUS = new WeakMap<BinaryTree<unknown>, LcaFocus>();

function setFocus(tree: BinaryTree<unknown>, focus: Omit<LcaFocus, "version">): void {
  FOCUS.set(tree, { ...focus, version: tree.version });
}

function currentFocus(tree: BinaryTree<unknown>): LcaFocus | undefined {
  const focus = FOCUS.get(tree);
  return focus !== undefined && focus.version === tree.version ? focus : undefined;
}

/** A "complete" tree fills every level except possibly the last, left to right. */
function isComplete(root: TreeNode<unknown> | null): boolean {
  if (root === null) return true;
  const queue: Array<TreeNode<unknown> | null> = [root];
  let seenGap = false;
  for (let index = 0; index < queue.length; index += 1) {
    const node = queue[index];
    if (node === null) {
      seenGap = true;
      continue;
    }
    if (seenGap) return false;
    queue.push(node.left, node.right);
  }
  return true;
}

export const binaryTree = defineStructure<BinaryTree<unknown>>({
  meta: {
    id: "binary-tree",
    name: "Binary Tree",
    module: "trees",
    phase: 1,
    family: "Pointer-linked binary tree",
    summary:
      "Unordered binary tree of node records with left, right and parent pointers; every operation is a full walk because nothing is cached and nothing is ordered.",
    useCases:
      "Use BinaryTree as the teaching and reference shape: it is the smallest structure that makes pre/in/post/level order, the Euler tour, subtree links and parent pointers concrete, and it is what a parser, an expression evaluator or a heap-style layout is built from before ordering rules are added. It is also the natural host for the module's LCA index, because lowest-common-ancestor preprocessing only needs a parent-linked tree, not a search tree. The trade-off is that it gives you nothing for free: there is no key order, so a lookup is O(n) rather than the O(h) a BinarySearchTree gets, and there is no cached count, so even size and height re-walk the nodes. Reach for BinarySearchTree when keys must be ordered and found, for GeneralTree when a node needs more than two children, and for an array-backed heap when the shape is fixed and complete. In practice you choose BinaryTree when the shape itself — not a key — is the data, for example a syntax tree you traverse in a documented order.",
    complexity: [
      { operation: "root", bound: "O(1)", note: "live node pointer" },
      { operation: "size", bound: "O(n)", note: "no cached count — walks every call" },
      { operation: "height", bound: "O(n)", note: "level sweep; -1 on an empty tree" },
      { operation: "preorder / inorder / postorder", bound: "O(n)", note: "iterative, materialized snapshot" },
      { operation: "levelOrder", bound: "O(n)", note: "BFS, index cursor instead of shift()" },
      { operation: "eulerTour", bound: "O(n)", note: "2n-1 values, iterative frame stack" },
      { operation: "clear", bound: "O(1)", note: "drops the root, no per-node work" },
      { operation: "serialize / toArray", bound: "O(n)" },
      { operation: "validate", bound: "O(n)", note: "checks parents, cycles, undefined values" },
      { operation: "buildLca (euler-rmq)", bound: "O(n log n) build", note: "then O(1) per lca()" },
      { operation: "buildLca (binary-lifting)", bound: "O(n log D) build", note: "then O(log D) per lca()" },
      { operation: "lca / distance / depth", bound: "O(1) or O(log D)", note: "depends on the built method" },
      { operation: "isAncestor", bound: "O(D)", note: "climbs the flat parent array, ignores the tables" },
    ],
    caveats: [
      "No ordering and no cached size: size, height and validate each walk all n nodes per call.",
      "There is no insert/delete API — the tree adopts a node graph via the constructor, fromComplete() or deserialize().",
      "All traversals materialize an O(n) array before returning the snapshot iterator; none is lazy.",
      "Only clear() bumps the version: nodes edited directly through tree.root are invisible to iterators and to buildLca's staleness check.",
      "An LCA snapshot is immutable: after a version-bumping mutation its queries throw ConcurrentModificationError, and this page rebuilds the index transparently (O(n log n) for euler-rmq).",
      "makeNode(value, parent) is the module's exported node-record factory: it allocates a standalone {value, left, right, parent} record with both children null and does not attach it to any tree — the same helper fromComplete() uses to wire a level-order array into nodes.",
    ],
    tags: ["tree", "binary tree", "traversal", "euler tour", "lca", "node access"],
  },

  factory: {
    create: () => BinaryTree.fromComplete<unknown>([...SEED_VALUES]),
    initialState:
      "Perfect 7-node tree from fromComplete([8, 4, 12, 2, 6, 10, 14]): root 8, height 2, four leaves at depth 2.",
  },

  methods: [
    {
      name: "root",
      signature: "get root(): TreeNode<T> | null",
      doc: "Return the live root node with its left, right and parent links (null when empty).",
      invoke: (tree) => tree.root,
      resultKind: "custom",
      formatResult: (value) =>
        value === null ? "null" : describeTreeNode(value as TreeNode<unknown>, "root"),
    },
    {
      name: "height",
      signature: "get height(): number",
      doc: "Return the number of edges on the longest root-to-leaf path (-1 when empty).",
      invoke: (tree) => tree.height,
      resultKind: "number",
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Count the nodes with a full walk; BinaryTree caches no count.",
      invoke: (tree) => tree.size,
      resultKind: "number",
    },
    {
      name: "preorder",
      signature: "preorder(): IterableIterator<T>",
      doc: "Root, left, right — iterative with an explicit stack, returned as a snapshot.",
      invoke: (tree) => tree.preorder(),
      resultKind: "iterator",
    },
    {
      name: "inorder",
      signature: "inorder(): IterableIterator<T>",
      doc: "Left, root, right — a snapshot walk; on this unordered tree it is not sorted.",
      invoke: (tree) => tree.inorder(),
      resultKind: "iterator",
    },
    {
      name: "postorder",
      signature: "postorder(): IterableIterator<T>",
      doc: "Left, right, root — children before their parent.",
      invoke: (tree) => tree.postorder(),
      resultKind: "iterator",
    },
    {
      name: "levelOrder",
      signature: "levelOrder(): IterableIterator<T>",
      doc: "Breadth-first, one level at a time (the order fromComplete() consumes).",
      invoke: (tree) => tree.levelOrder(),
      resultKind: "iterator",
    },
    {
      name: "eulerTour",
      signature: "eulerTour(): IterableIterator<T>",
      doc: "Full Euler tour: each node once on entry and again on every return (2n-1 values).",
      invoke: (tree) => tree.eulerTour(),
      resultKind: "iterator",
      note: "2n-1 values for n nodes — the sequence the LCA sparse table is built from.",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop the root pointer (O(1)) and bump the version, invalidating snapshots.",
      invoke: (tree) => tree.clear(),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "Check the root pointer only — O(1), unlike size.",
      invoke: (tree) => tree.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Preorder values as a fresh array.",
      invoke: (tree) => tree.toArray(),
      resultKind: "list",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit a versioned JSON record of values, parent indices and sides.",
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check parent links, cycles and undefined values; returns true or the first violation.",
      invoke: (tree) => tree.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Iterate in preorder via a snapshot iterator.",
      invoke: (tree) => tree[Symbol.iterator](),
      resultKind: "iterator",
      note: "Snapshot iterator: clear() after creating it throws ConcurrentModificationError.",
    },

    /* ----- LCA index over the SAME live tree ---------------------------------- */
    {
      name: "buildLca",
      signature: "buildLca(tree, method?): LowestCommonAncestor<T>",
      doc: "Snapshot the live tree into an LCA index and report its size, node order and depths.",
      params: [lcaMethodParam],
      invoke: (tree, args) => {
        const method = optArg<LcaMethod>(args, 0) ?? "euler-rmq";
        const handle = lcaFor(tree, method);
        return {
          method: handle.method,
          rebuilt: handle.rebuilt,
          size: handle.index.size,
          root: handle.index.nodes.length === 0 ? null : handle.index.nodes[0].value,
          validate: handle.index.validate(),
          nodes: handle.index.nodes.map((node) => node.value),
          depths: handle.index.nodes.map((node) => handle.index.depth(node)),
        };
      },
      resultKind: "json",
      note: "The index is cached per live instance and rebuilt when the tree's version moves.",
    },
    {
      name: "lca",
      signature: "lca(a: TreeNode<T>, b: TreeNode<T>): TreeNode<T>",
      doc: "Lowest common ancestor of two nodes, resolved here by value and highlighted in the drawing.",
      params: [
        elementParam("Value of the first node (must exist in the tree).", "a"),
        elementParam("Value of the second node (must exist in the tree).", "b"),
      ],
      invoke: (tree, args) => {
        const a = arg(args, 0, "a");
        const b = arg(args, 1, "b");
        const handle = lcaCurrent(tree);
        const nodeA = lcaNode(tree, a, "a");
        const nodeB = lcaNode(tree, b, "b");
        const ancestor = handle.index.lca(nodeA, nodeB);
        setFocus(tree, { a, b, lca: ancestor.value });
        return `lca(${labelOf(a)}, ${labelOf(b)}) = ${labelOf(ancestor.value)}   // depth ${handle.index.depth(ancestor)} · distance ${handle.index.distance(nodeA, nodeB)}`;
      },
      resultKind: "string",
    },
    {
      name: "lcaDistance",
      signature: "distance(a: TreeNode<T>, b: TreeNode<T>): number",
      doc: "Number of edges between two nodes via their LCA.",
      params: [
        elementParam("Value of the first node.", "a"),
        elementParam("Value of the second node.", "b"),
      ],
      invoke: (tree, args) => {
        const a = arg(args, 0, "a");
        const b = arg(args, 1, "b");
        const handle = lcaCurrent(tree);
        const nodeA = lcaNode(tree, a, "a");
        const nodeB = lcaNode(tree, b, "b");
        setFocus(tree, { a, b, lca: handle.index.lca(nodeA, nodeB).value });
        return handle.index.distance(nodeA, nodeB);
      },
      resultKind: "number",
    },
    {
      name: "lcaDepth",
      signature: "depth(node: TreeNode<T>): number",
      doc: "Root depth of a node from the precomputed depth array (0 for the root).",
      params: [elementParam("Value of the node to measure.", "node")],
      invoke: (tree, args) => {
        const value = arg(args, 0, "node");
        const node = lcaNode(tree, value, "node");
        setFocus(tree, { a: value, lca: value });
        return lcaCurrent(tree).index.depth(node);
      },
      resultKind: "number",
    },
    {
      name: "lcaIsAncestor",
      signature: "isAncestor(ancestor: TreeNode<T>, node: TreeNode<T>): boolean",
      doc: "True when the first node lies on the root path of the second (a node is its own ancestor).",
      params: [
        elementParam("Value of the candidate ancestor.", "ancestor"),
        elementParam("Value of the descendant node.", "node"),
      ],
      invoke: (tree, args) => {
        const ancestorValue = arg(args, 0, "ancestor");
        const nodeValue = arg(args, 1, "node");
        const handle = lcaCurrent(tree);
        const ancestor = lcaNode(tree, ancestorValue, "ancestor");
        const node = lcaNode(tree, nodeValue, "node");
        setFocus(tree, { a: ancestorValue, b: nodeValue, lca: ancestorValue });
        return handle.index.isAncestor(ancestor, node);
      },
      resultKind: "boolean",
    },
    {
      name: "lcaSerialize",
      signature: "serialize(): string",
      doc: "Serialize the cached LCA snapshot (method, values, flat parents, child lists).",
      invoke: (tree) => lcaCurrent(tree).index.serialize(),
      resultKind: "string",
      note: "Feed the output to the deserializeLca static to rebuild a detached query index.",
    },
    {
      name: "lcaValidate",
      signature: "validate(): true | string",
      doc: "Check parent, depth, child-list and Euler-tour consistency of the cached index.",
      invoke: (tree) => lcaCurrent(tree).index.validate(),
    },
  ],

  statics: [
    {
      name: "fromComplete",
      signature: "static fromComplete<T>(values: Array<T | null>): BinaryTree<T>",
      doc: "Build a complete tree from a level-order array with null holes.",
      params: [valuesParam],
      invoke: (args) => BinaryTree.fromComplete<unknown>(arg(args, 0, "values")),
      returnsInstance: true,
    },
    {
      name: "deserialize",
      signature: "static deserialize<T>(json: unknown): BinaryTree<T>",
      doc: "Rebuild a tree from the JSON record produced by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"BinaryTree","version":1,"nodes":[…]}',
          description: "Serialized BinaryTree record (paste the output of serialize()).",
        },
      ],
      invoke: (args) => BinaryTree.deserialize<unknown>(arg(args, 0, "json")),
      returnsInstance: true,
    },
    {
      name: "buildLca",
      signature: "static buildLca(tree, method?): LowestCommonAncestor<T>",
      doc: "Build a throwaway tree from a level-order array, index it, and answer one LCA query.",
      params: [
        valuesParam,
        lcaMethodParam,
        elementParam("Value of the first query node.", "a"),
        elementParam("Value of the second query node.", "b"),
      ],
      invoke: (args) => {
        const values = arg<Array<unknown | null>>(args, 0, "values");
        const method = optArg<LcaMethod>(args, 1) ?? "euler-rmq";
        const tree = BinaryTree.fromComplete<unknown>(values);
        const index = buildLca<unknown>(tree, method);
        const a = findBinaryNode(tree.root, arg(args, 2, "a"));
        const b = findBinaryNode(tree.root, arg(args, 3, "b"));
        if (a === null || b === null) {
          throw new TypeError("a and b must both be nodes of the built tree");
        }
        return {
          method,
          size: index.size,
          builtTree: tree.toArray(),
          lca: index.lca(a, b).value,
          distance: index.distance(a, b),
          depthA: index.depth(a),
          depthB: index.depth(b),
          validate: index.validate(),
        };
      },
      resultKind: "json",
    },
    {
      name: "deserializeLca",
      signature: "static deserializeLca<T>(json: unknown): LowestCommonAncestor<T>",
      doc: "Rebuild a detached LCA index from its serialized form.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"LowestCommonAncestor","version":1,"method":"euler-rmq",…}',
          description: "Paste the output of lcaSerialize() (or of buildLca().serialize()).",
        },
      ],
      invoke: (args) => {
        const index = deserializeLca<unknown>(arg(args, 0, "json"));
        const record = JSON.parse(index.serialize()) as { method?: string };
        return {
          method: record.method,
          size: index.size,
          root: index.nodes.length === 0 ? null : index.nodes[0].value,
          validate: index.validate(),
        };
      },
      resultKind: "json",
    },
  ],

  visualizer: {
    view: "Live node graph",
    note: "Drawn straight from tree.root ({ value, left, right, parent }) — real child links, no reconstruction. Badges mark the last LCA query: a, b and LCA.",
    render(host, tree) {
      const focus = currentFocus(tree);
      const extracted = treeFromBinaryRoot<unknown>(tree.root, {
        maxNodes: 120,
        label: (value) => labelOf(value),
        highlight: focus
          ? (value) =>
              sameValue(value, focus.a) ||
              sameValue(value, focus.lca) ||
              (focus.b !== undefined && sameValue(value, focus.b))
          : undefined,
        badge: focus
          ? (value) =>
              sameValue(value, focus.lca)
                ? "LCA"
                : sameValue(value, focus.a)
                  ? "a"
                  : focus.b !== undefined && sameValue(value, focus.b)
                    ? "b"
                    : undefined
          : undefined,
      });
      const parts = [
        `${extracted.count} node${extracted.count === 1 ? "" : "s"} drawn`,
        `height ${tree.height}`,
        `root ${tree.root === null ? "null" : labelOf(tree.root.value)}`,
      ];
      if (extracted.truncated) {
        parts.push(`first ${extracted.count} of ${tree.size} shown — the rest is hidden`);
      }
      if (focus !== undefined) {
        parts.push(
          focus.b === undefined
            ? `focus ${labelOf(focus.a)}`
            : `a=${labelOf(focus.a)} · b=${labelOf(focus.b)} · LCA=${labelOf(focus.lca)}`,
        );
      }
      renderTree(host, extracted.spec, { maxNodes: 120, caption: parts.join(" · ") });
    },
    dispose(host) {
      disposeTree(host);
    },
  },

  deriveState: (tree) => {
    const leaves = countBinaryLeaves(tree.root);
    return [
      { label: "size", value: String(tree.size), hint: "O(n) walk — no cached count" },
      { label: "height", value: String(tree.height), hint: "-1 when empty" },
      { label: "root", value: tree.root === null ? "null" : labelOf(tree.root.value) },
      { label: "leaves", value: String(leaves) },
      {
        label: "shape",
        value: tree.root === null ? "empty" : isComplete(tree.root) ? "complete" : "not complete",
        hint: "fromComplete() fills levels left to right",
      },
      { label: "in-order", value: `${[...tree.inorder()].map((value) => labelOf(value)).join(" · ") || "—"}` },
      { label: "LCA index", value: lcaCacheStatus(tree), hint: "cached per instance; rebuilt when the version moves" },
    ];
  },
});
