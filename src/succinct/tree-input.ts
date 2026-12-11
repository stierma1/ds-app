import { assertInteger } from "../core/index.ts";
import type { GeneralTree, TreeNode } from "../trees/types.ts";

/** Validated adjacency representation shared by the succinct tree builders. */
export interface TreeInput {
  size: number;
  /** -1 for an empty tree. */
  root: number;
  children: number[][];
}

/** O(n): validates a `parents[v]` array (`-1` marks the root) and builds adjacency. */
export function inputFromParentArray(
  parents: ArrayLike<number>,
): TreeInput {
  const size = parents.length;
  if (size === 0) {
    return { size: 0, root: -1, children: [] };
  }
  const children: number[][] = new Array(size);
  for (let index = 0; index < size; index++) {
    children[index] = [];
  }
  let root = -1;
  for (let node = 0; node < size; node++) {
    const parent = parents[node] as number;
    assertInteger(parent, `parents[${node}]`);
    if (parent === -1) {
      if (root !== -1) {
        throw new RangeError("tree must have exactly one root");
      }
      root = node;
      continue;
    }
    if (parent < 0 || parent >= size) {
      throw new RangeError("parent is out of range");
    }
    if (parent === node) {
      throw new RangeError("a node cannot be its own parent");
    }
    (children[parent] as number[]).push(node);
  }
  if (root === -1) {
    throw new RangeError("tree must have exactly one root");
  }
  const seen = new Uint8Array(size);
  seen[root] = 1;
  const stack = [root];
  let reached = 0;
  while (stack.length > 0) {
    const node = stack.pop() as number;
    reached++;
    for (const child of children[node] as number[]) {
      if (seen[child] === 1) {
        throw new RangeError("tree contains a cycle or a duplicate edge");
      }
      seen[child] = 1;
      stack.push(child);
    }
  }
  if (reached !== size) {
    throw new RangeError("tree is not connected to its root");
  }
  return { size, root, children };
}

/** O(n): validates a children-list representation. */
export function inputFromChildren(
  lists: readonly (readonly number[])[],
): TreeInput {
  const size = lists.length;
  if (size === 0) {
    return { size: 0, root: -1, children: [] };
  }
  const parents = new Int32Array(size).fill(-2);
  for (let node = 0; node < size; node++) {
    const list = lists[node] as readonly number[];
    for (const child of list) {
      assertInteger(child, `children[${node}]`);
      if (child < 0 || child >= size) {
        throw new RangeError("child is out of range");
      }
      if (child === node) {
        throw new RangeError("a node cannot be its own child");
      }
      if ((parents[child] as number) !== -2) {
        throw new RangeError("a node has more than one parent");
      }
      parents[child] = node;
    }
  }
  let root = -1;
  for (let node = 0; node < size; node++) {
    if ((parents[node] as number) === -2) {
      if (root !== -1) {
        throw new RangeError("tree must have exactly one root");
      }
      root = node;
    }
  }
  if (root === -1) {
    throw new RangeError("tree must have exactly one root");
  }
  parents[root] = -1;
  return inputFromParentArray(parents);
}

/** O(n): copies a Part 2 `GeneralTree` into an integer adjacency list. */
export function inputFromGeneralTree(
  tree: GeneralTree<unknown>,
): TreeInput {
  const root = tree.root;
  if (root === null) {
    return { size: 0, root: -1, children: [] };
  }
  const ids = new Map<TreeNode<unknown>, number>();
  const nodes: TreeNode<unknown>[] = [];
  const parents: number[] = [];
  const register = (node: TreeNode<unknown>, parent: number): void => {
    if (ids.has(node)) {
      throw new RangeError("tree contains a duplicate node");
    }
    ids.set(node, nodes.length);
    nodes.push(node);
    parents.push(parent);
  };
  register(root, -1);
  for (let cursor = 0; cursor < nodes.length; cursor++) {
    const node = nodes[cursor] as TreeNode<unknown>;
    const children = tree.children(node);
    for (const child of children) {
      register(child, cursor);
    }
  }
  return inputFromParentArray(parents);
}
