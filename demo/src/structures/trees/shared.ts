/**
 * Helpers shared by the four trees adapters.
 *
 * Everything here works on the REAL node objects the library exposes
 * (`tree.root` -> { value, left, right, parent }), so the visualizers can draw the
 * true shape instead of reconstructing one. The only adapter-level state is
 * per-instance (WeakMap), used to remember the last query so the visualization can
 * highlight it.
 */
import type { BinarySearchTree, TreeNode } from "@ds/trees/index.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import { labelOf } from "../../viz/index.ts";

/** Concrete BST node type; `BinarySearchTree<unknown, unknown>` is the adapter instance type. */
export type BstNode = NonNullable<BinarySearchTree<unknown, unknown>["root"]>;

/* -------------------------------------------------------------------------- */
/* Parameter descriptors                                                       */
/* -------------------------------------------------------------------------- */

/** A required key. Uses `value` so `40` arrives as a number and `k7` stays a string. */
export const keyParam = (
  description = "Key to look up. JSON is parsed (40 -> number, \"a\" -> string); plain text stays a string.",
  name = "key",
): ParamDescriptor => ({
  name,
  type: "K",
  required: true,
  kind: "value",
  placeholder: "40",
  description,
});

/** An optional key (only meaningful for the LCA/range-style helpers). */
export const optionalKeyParam = (name: string, description: string): ParamDescriptor => ({
  name,
  type: "K",
  required: false,
  kind: "value",
  default: "undefined",
  placeholder: "(optional)",
  description,
});

/** A required mapped value. */
export const valueParam = (
  description = "Value to store for the key. JSON is parsed; plain text stays a string.",
  name = "value",
): ParamDescriptor => ({
  name,
  type: "V",
  required: true,
  kind: "value",
  placeholder: '"v40"',
  description,
});

/** A required generic element value (plain BinaryTree / GeneralTree nodes). */
export const elementParam = (
  description = "Node value. JSON is parsed (numbers, booleans, …); plain text stays a string.",
  name = "value",
): ParamDescriptor => ({
  name,
  type: "T",
  required: true,
  kind: "value",
  placeholder: '42, "text", true',
  description,
});

/**
 * Comparator choice for the static deserialize() entry points (the constructor takes a
 * comparator; the live instance keeps the one it was built with).
 */
export const compareParam: ParamDescriptor = {
  name: "compare",
  type: "(a, b) => number",
  required: false,
  kind: "enum",
  default: "default (natural order)",
  choices: [
    { label: "default (natural order)", value: "default" },
    { label: "numeric (Number(a) - Number(b))", value: "numeric" },
    { label: "descending numeric", value: "descending" },
    { label: "case-insensitive string", value: "ci-text" },
  ],
  description: "Comparator handed to the constructor; needed for mixed or object keys.",
  parse: (raw) => {
    switch (raw) {
      case "numeric":
        return (a: unknown, b: unknown) => Number(a) - Number(b);
      case "descending":
        return (a: unknown, b: unknown) => Number(b) - Number(a);
      case "ci-text":
        return (a: unknown, b: unknown) => String(a).toLowerCase().localeCompare(String(b).toLowerCase());
      default:
        return undefined;
    }
  },
};

/**
 * A node reference, written as the stable label shown in the State panel / node badges
 * ("node#3 (Eng)"). A bare number or "#3" is accepted too, and falls back to a unique
 * value match. Node-taking methods need an object, which a text field cannot carry, so
 * the adapter resolves this label to the live node.
 */
export const nodeRefParam = (description: string, name = "node"): ParamDescriptor => ({
  name,
  type: "node label",
  required: true,
  kind: "string",
  placeholder: "node#3 (Eng)",
  description,
});

/* -------------------------------------------------------------------------- */
/* Value helpers                                                               */
/* -------------------------------------------------------------------------- */

/** Equality used to re-find a node from the value echoed back by a previous call. */
export function sameValue(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true;
  if (a === null || b === null || a === undefined || b === undefined) return false;
  if (typeof a === "object" || typeof b === "object") {
    try {
      return JSON.stringify(a) === JSON.stringify(b);
    } catch {
      return false;
    }
  }
  return String(a) === String(b);
}

/** Depth-first (preorder) search for a node holding `value`; null when absent. */
export function findBinaryNode(
  root: TreeNode<unknown> | null,
  value: unknown,
): TreeNode<unknown> | null {
  const stack: TreeNode<unknown>[] = root === null ? [] : [root];
  while (stack.length > 0) {
    const node = stack.pop()!;
    if (sameValue(node.value, value)) return node;
    if (node.right !== null) stack.push(node.right);
    if (node.left !== null) stack.push(node.left);
  }
  return null;
}

/** Level count of leaves in a binary node graph (no recursion). */
export function countBinaryLeaves(root: TreeNode<unknown> | null): number {
  let leaves = 0;
  const stack: TreeNode<unknown>[] = root === null ? [] : [root];
  while (stack.length > 0) {
    const node = stack.pop()!;
    if (node.left === null && node.right === null) leaves += 1;
    if (node.right !== null) stack.push(node.right);
    if (node.left !== null) stack.push(node.left);
  }
  return leaves;
}

/** One-line description of a plain binary node, for results that return node objects. */
export function describeTreeNode(node: TreeNode<unknown>, label = "node"): string {
  return [
    `${label}(${labelOf(node.value)})`,
    `left=${node.left === null ? "null" : labelOf(node.left.value)}`,
    `right=${node.right === null ? "null" : labelOf(node.right.value)}`,
    `parent=${node.parent === null ? "null" : labelOf(node.parent.value)}`,
  ].join(" · ");
}

/* -------------------------------------------------------------------------- */
/* BST helpers                                                                 */
/* -------------------------------------------------------------------------- */

/** O(h) descent to the node holding `key`, or null. Mirrors the library's search path. */
export function nodeByKey(
  tree: BinarySearchTree<unknown, unknown>,
  key: unknown,
): BstNode | null {
  let node = tree.root;
  while (node !== null) {
    const comparison = tree.compare(key, node.key);
    if (comparison === 0) return node;
    node = comparison < 0 ? node.left : node.right;
  }
  return null;
}

/**
 * The keys the library's `get`/`has`/`delete` descent compares against, so the page can
 * draw the actual search path. Throws the same TypeError `compare` would.
 */
export function descentPath(
  tree: BinarySearchTree<unknown, unknown>,
  key: unknown,
): { keys: unknown[]; found: boolean } {
  const keys: unknown[] = [];
  let node = tree.root;
  while (node !== null) {
    keys.push(node.key);
    const comparison = tree.compare(key, node.key);
    if (comparison === 0) return { keys, found: true };
    node = comparison < 0 ? node.left : node.right;
  }
  return { keys, found: false };
}

/** One-line description of a BST node: key, mapped value, subtree size and neighbors. */
export function describeBstNode(node: BstNode): string {
  return [
    `node key=${labelOf(node.key)}`,
    `value=${labelOf(node.data)}`,
    `subtreeSize=${node.size}`,
    `left=${node.left === null ? "null" : labelOf(node.left.key)}`,
    `right=${node.right === null ? "null" : labelOf(node.right.key)}`,
    `parent=${node.parent === null ? "null" : labelOf(node.parent.key)}`,
  ].join(" · ");
}

/** `20 => "v20"` for one [key, value] entry. */
export function entryText(entry: unknown): string {
  if (Array.isArray(entry) && entry.length === 2) {
    return `${labelOf(entry[0])} => ${labelOf(entry[1])}`;
  }
  return labelOf(entry);
}

/** In-order keys of a BST, as a label list (the library's `toArray()` order). */
export function inOrderKeys(tree: BinarySearchTree<unknown, unknown>): unknown[] {
  return tree.toArray().map(([key]) => key);
}

/** Caption fragment: `20 · 30 · 40 · … (+4)`. */
export function keysText(keys: readonly unknown[], max = 12): string {
  if (keys.length === 0) return "—";
  const head = keys.slice(0, max).map((key) => labelOf(key));
  return `${head.join(" · ")}${keys.length > max ? ` · … (+${keys.length - max})` : ""}`;
}

/** True when the in-order sequence is strictly increasing under `tree.compare`. */
export function isSortedInOrder(tree: BinarySearchTree<unknown, unknown>): boolean {
  const keys = inOrderKeys(tree);
  for (let index = 1; index < keys.length; index += 1) {
    if (tree.compare(keys[index - 1] as never, keys[index] as never) >= 0) return false;
  }
  return true;
}
