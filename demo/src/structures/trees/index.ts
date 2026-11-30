/**
 * WORKSTREAM W1 — Trees
 *
 * Owner: W1 builder (Trees). This file and every file under
 * demo/src/structures/trees/ belong to W1. Do not edit the shell, the
 * registry contract, shared viz, or another workstream's directory.
 *
 * Registered (4/4):
 *   binary-tree            reference shape + the LCA index (statics + live queries)
 *   binary-search-tree     ordered map, order statistics, visible search path
 *   general-tree           multi-way tree with a stable node#N label registry
 *   threaded-binary-tree   BST + dashed in-order thread arcs, O(1) node steps
 */
import type { StructureGroup } from "../../registry/types.ts";
import { binaryTree } from "./binary-tree.ts";
import { binarySearchTree } from "./binary-search-tree.ts";
import { generalTree } from "./general-tree.ts";
import { threadedBinaryTree } from "./threaded-binary-tree.ts";

export const group: StructureGroup = {
  module: "trees",
  phase: 1,
  title: "Trees",
  blurb:
    "Binary trees, binary search trees, general trees, threaded trees, plus the LCA index.",
  owner: "W1",
  structures: [binaryTree, binarySearchTree, generalTree, threadedBinaryTree],
};
