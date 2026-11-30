/**
 * LCA index support for the BinaryTree adapter.
 *
 * `buildLca(tree, method)` returns an immutable query index over a snapshot of the live
 * tree, and every query throws ConcurrentModificationError once the tree's version
 * changes. The UI wants to keep querying after an edit, so this module caches one index
 * per live instance and transparently rebuilds it when the version moves — the staleness
 * behaviour itself is still surfaced (see the caveats and the State panel row).
 */
import { buildLca } from "@ds/trees/index.ts";
import type { BinaryTree, LowestCommonAncestor, TreeNode } from "@ds/trees/index.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import { labelOf } from "../../viz/index.ts";
import { findBinaryNode } from "./shared.ts";

export type LcaMethod = "euler-rmq" | "binary-lifting";

export const lcaMethodParam: ParamDescriptor = {
  name: "method",
  type: '"euler-rmq" | "binary-lifting"',
  required: false,
  kind: "enum",
  default: "euler-rmq",
  choices: [
    { label: "euler-rmq (O(n log n) build, O(1) query)", value: "euler-rmq" },
    { label: "binary-lifting (O(n log D) build, O(log D) query)", value: "binary-lifting" },
  ],
  description: "Preprocessing method: Euler tour + sparse table, or jump tables only.",
  parse: (raw) => (raw === "binary-lifting" ? "binary-lifting" : "euler-rmq"),
};

interface CachedLca {
  index: LowestCommonAncestor<unknown>;
  method: LcaMethod;
  version: number;
}

export interface LcaHandle extends CachedLca {
  /** True when the index had to be (re)built for this call. */
  rebuilt: boolean;
}

const CACHE = new WeakMap<BinaryTree<unknown>, CachedLca>();

/**
 * Return the cached index for `tree`, building a new one when it is missing, built with
 * another method, or stale (the tree was mutated after the snapshot).
 */
export function lcaFor(tree: BinaryTree<unknown>, method: LcaMethod = "euler-rmq"): LcaHandle {
  const cached = CACHE.get(tree);
  if (cached !== undefined && cached.method === method && cached.version === tree.version) {
    return { ...cached, rebuilt: false };
  }
  const index = buildLca<unknown>(tree, method);
  const entry: CachedLca = { index, method, version: tree.version };
  CACHE.set(tree, entry);
  return { ...entry, rebuilt: true };
}

/** Reuse whatever index is current (any method), otherwise build the default one. */
export function lcaCurrent(tree: BinaryTree<unknown>): LcaHandle {
  const cached = CACHE.get(tree);
  if (cached !== undefined && cached.version === tree.version) {
    return { ...cached, rebuilt: false };
  }
  return lcaFor(tree, "euler-rmq");
}

/** Human-readable cache state for the State panel. */
export function lcaCacheStatus(tree: BinaryTree<unknown>): string {
  const cached = CACHE.get(tree);
  if (cached === undefined) return "none built yet";
  if (cached.version !== tree.version) {
    return `${cached.method} · stale at version ${cached.version} (tree is ${tree.version}) — next query rebuilds`;
  }
  return `${cached.method} · ${cached.index.size} nodes · version ${cached.version}`;
}

/** Resolve a node by value for the LCA queries, with a useful error message. */
export function lcaNode(
  tree: BinaryTree<unknown>,
  value: unknown,
  name: string,
): TreeNode<unknown> {
  const node = findBinaryNode(tree.root, value);
  if (node === null) {
    throw new TypeError(`${name}=${labelOf(value)} is not a node of this tree`);
  }
  return node;
}

/** Short description of the index, used by buildLca / deserializeLca results. */
export function lcaSummary(index: LowestCommonAncestor<unknown>, method: LcaMethod): string {
  return [
    `method ${method}`,
    `${index.size} node${index.size === 1 ? "" : "s"}`,
    `root ${index.nodes.length === 0 ? "none" : labelOf(index.nodes[0].value)}`,
    `validate ${String(index.validate())}`,
  ].join(" · ");
}
