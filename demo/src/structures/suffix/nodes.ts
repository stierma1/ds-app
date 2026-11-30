/**
 * Node access for `SuffixTree` (Ukkonen).
 *
 * `SuffixTree` has no public node accessor, and its `serialize()` carries only
 * `{type, version, text, options}` — no nodes. It keeps the tree in a private `root` field whose
 * nodes are `{ start, end, leaf, children: Map<number, node>, leafCount, leafStart }`. Edge labels
 * are NOT stored: an edge is a `[start, end]` range into the encoded text, so the label is
 * recovered by slicing the (public) `text`. Leaves carry `end = -1` because their edge runs to the
 * end of the text; the sentinel is drawn as `␀`.
 *
 * If the field is absent this returns null and the adapter falls back to the suffix table.
 */
import type { TreeNodeSpec } from "../../viz/index.ts";

export interface SuffixTreeNode {
  start: number;
  end: number;
  leaf: boolean;
  children: Map<number, SuffixTreeNode>;
  leafCount?: number;
  leafStart?: number;
}

export function readTreeRoot(tree: unknown): SuffixTreeNode | null {
  if (typeof tree !== "object" || tree === null) return null;
  const root = (tree as { root?: unknown }).root;
  if (typeof root !== "object" || root === null) return null;
  const node = root as SuffixTreeNode;
  if (!(node.children instanceof Map) || typeof node.start !== "number") return null;
  return node;
}

function sentinel(terminator: string): string {
  return terminator === "\0" ? "␀" : terminator;
}

/**
 * Edge label of a node (the substring from its parent), with the sentinel kept visible.
 *
 * Careful: `start`/`end` are the encoded range for an INTERNAL node, but a leaf's `start` is the
 * extension position at which the leaf was created, not its suffix start — `finish()` computes the
 * real suffix start into `leafStart`, so leaves must be sliced from there.
 */
export function edgeText(node: SuffixTreeNode, text: string, terminator: string): string {
  if (node.leaf) {
    const from = node.leafStart ?? node.start;
    return `${text.slice(from)}${sentinel(terminator)}`;
  }
  return text.slice(node.start, node.end + 1);
}

export interface SuffixTreeSpec {
  spec: TreeNodeSpec | null;
  nodes: number;
  depth: number;
  leaves: number;
  truncated: boolean;
  /** Leaves of the last matched pattern, for the caption. */
  matchedLeaves: number;
}

function orderedChildren(node: SuffixTreeNode): SuffixTreeNode[] {
  return [...node.children.keys()]
    .sort((left, right) => left - right)
    .map((key) => node.children.get(key))
    .filter((child): child is SuffixTreeNode => child !== undefined);
}

/**
 * Walk the tree with a pattern the way `findNode` does: whole edges at a time, possibly ending
 * inside an edge. Returns the visited nodes and whether the pattern ended mid-edge.
 */
export function matchNodes(
  root: SuffixTreeNode,
  text: string,
  terminator: string,
  pattern: string,
): { visited: Set<SuffixTreeNode>; endedInsideEdge: boolean; found: boolean } {
  const visited = new Set<SuffixTreeNode>();
  if (pattern.length === 0) return { visited, endedInsideEdge: false, found: true };
  let node = root;
  let position = 0;
  while (position < pattern.length) {
    const remaining = pattern.slice(position);
    let next: SuffixTreeNode | undefined;
    for (const child of orderedChildren(node)) {
      const label = edgeText(child, text, terminator);
      if (label.startsWith(remaining[0] as string)) {
        next = child;
        break;
      }
    }
    if (!next) return { visited, endedInsideEdge: false, found: false };
    const label = edgeText(next, text, terminator);
    const shared = Math.min(label.length, remaining.length);
    for (let offset = 0; offset < shared; offset += 1) {
      if (label[offset] !== remaining[offset]) return { visited, endedInsideEdge: false, found: false };
    }
    visited.add(next);
    if (shared === remaining.length) {
      return { visited, endedInsideEdge: shared < label.length, found: true };
    }
    position += shared;
    node = next;
  }
  return { visited, endedInsideEdge: false, found: true };
}

/** Build the real suffix-tree drawing, highlighting the nodes a pattern walk visited. */
export function treeSpec(
  root: SuffixTreeNode,
  text: string,
  terminator: string,
  options: { pattern?: string; leafStarts?: readonly number[]; maxNodes?: number } = {},
): SuffixTreeSpec {
  const maxNodes = options.maxNodes ?? 200;
  const match = options.pattern
    ? matchNodes(root, text, terminator, options.pattern)
    : { visited: new Set<SuffixTreeNode>(), endedInsideEdge: false, found: false };
  const leafStarts = new Set(options.leafStarts ?? []);
  let nodes = 0;
  let depth = 0;
  let leaves = 0;
  let matchedLeaves = 0;
  let truncated = false;

  const convert = (node: SuffixTreeNode, path: string, level: number): TreeNodeSpec => {
    nodes += 1;
    depth = Math.max(depth, level);
    let childLeaves = 0;
    const children: TreeNodeSpec[] = [];
    let index = 0;
    for (const child of orderedChildren(node)) {
      if (nodes >= maxNodes) {
        truncated = true;
        break;
      }
      children.push(convert(child, `${path}.${index}`, level + 1));
      childLeaves += child.leaf ? 1 : (child.leafCount ?? 0);
      index += 1;
    }
    if (node.leaf) {
      leaves += 1;
      if (match.visited.has(node)) matchedLeaves += 1;
    }
    const isMatch =
      match.visited.has(node) || (node.leaf && leafStarts.has(node.leafStart ?? node.start));
    return {
      key: path,
      label: path === "root" ? "∅" : edgeText(node, text, terminator),
      badge: node.leaf ? `@${node.leafStart ?? node.start}` : `${node.leafCount ?? childLeaves}`,
      highlight: isMatch,
      tone: isMatch ? "hot" : node.leaf ? "dim" : "normal",
      children,
    };
  };

  return {
    spec: convert(root, "root", 0),
    nodes,
    depth,
    leaves,
    truncated,
    matchedLeaves,
  };
}
