/**
 * Link-cut tree — the star page of the module.
 *
 * Draws the represented forest plus the real preferred-path decomposition: auxiliary splay groups
 * are compress clusters (bold solid edges), and each auxiliary root's `parent` pointer is a
 * path-parent pointer (dashed). Every query is highlighted on the represented tree.
 *
 * Reading the decomposition is read-only: `readAux` walks the live auxiliary nodes' `parent`/`left`/
 * `right` fields. Calling `access()` from the visualizer would rewrite what it is trying to show.
 */
import { LinkCutTree } from "@ds/dynamic-trees/index.ts";
import type { NodeId } from "@ds/dynamic-trees/index.ts";
import type { MethodDescriptor, StructureDefinition, SnapshotField } from "../../registry/types.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import type { TreeQuery } from "./shared.ts";
import {
  appendFoot,
  appendGrid,
  appendLegend,
  appendTreeLog,
  clusterText,
  drawForest,
  forestFields,
  lastQuery,
  layoutForest,
  nodeLabel,
  nodeLabelOf,
  pairKey,
  readAux,
  readForest,
  rememberQuery,
  shortJson,
  applyTreeMutation,
  type ForestInternals,
} from "./shared.ts";

export type Tree = LinkCutTree<number, number>;

/** Node value → aggregate: a sum, with a lazy add and an inverse so subtree sums stay O(log n). */
export const TREE_OPTIONS = {
  measure: (value: number): number => value,
  combine: (left: number, right: number): number => left + right,
  identity: 0,
  apply: (aggregate: number, delta: number, count: number): number => aggregate + delta * count,
  compose: (first: number, second: number): number => first + second,
  inverse: (value: number): number => -value,
  equals: (left: number, right: number): boolean => Math.abs(left - right) < 1e-9,
  seed: 0x5eed_11,
};

/** Seeded 7-node tree: A with children B, C; B with D, E; C with F, G. Values 1..7. */
export function buildTree(make: () => Tree): { tree: Tree; ids: NodeId[] } {
  const tree = make();
  const ids: NodeId[] = [];
  for (let index = 0; index < 7; index += 1) ids.push(tree.makeNode(index + 1));
  const links: Array<[number, number]> = [
    [1, 0],
    [2, 0],
    [3, 1],
    [4, 1],
    [5, 2],
    [6, 2],
  ];
  for (const [child, parent] of links) tree.link(ids[child], ids[parent]);
  // Establish a visible preferred path through the tree without recording a query. EulerTourTree
  // rejects path queries by design, so its page starts with the preferred paths left by `link`.
  try {
    tree.pathLength(ids[3], ids[6]);
  } catch {
    // Euler-tour trees have no path interface; nothing to establish.
  }
  return { tree, ids };
}

export function createLinkCutTree(): Tree {
  return buildTree(() => new LinkCutTree<number, number>(TREE_OPTIONS)).tree;
}

/** Unique represented-tree path between two nodes (adjacency BFS; no structure calls). */
export function treePathNodes(forest: ForestInternals, from: NodeId, to: NodeId): NodeId[] {
  const previous = new Map<NodeId, NodeId | null>([[from, null]]);
  const queue: NodeId[] = [from];
  for (let head = 0; head < queue.length; head += 1) {
    const node = queue[head];
    if (node === to) break;
    for (const next of forest.adjacency.get(node) ?? []) {
      if (!previous.has(next)) {
        previous.set(next, node);
        queue.push(next);
      }
    }
  }
  if (!previous.has(to)) return [];
  const path: NodeId[] = [];
  let current: NodeId | null = to;
  while (current !== null) {
    path.push(current);
    current = previous.get(current) ?? null;
  }
  return path.reverse();
}

/** Descendants of `node` under the display orientation (root = smallest id per component). */
export function subtreeNodes(forest: ForestInternals, node: NodeId): NodeId[] {
  const layout = layoutForest(forest, 720);
  const result: NodeId[] = [];
  const stack: NodeId[] = [node];
  const seen = new Set<NodeId>([node]);
  while (stack.length > 0) {
    const current = stack.pop() as NodeId;
    result.push(current);
    for (const child of forest.adjacency.get(current) ?? []) {
      if (seen.has(child) || layout.parents.get(child) !== current) continue;
      seen.add(child);
      stack.push(child);
    }
  }
  return result;
}

/** Compress-cluster membership: edges whose endpoints share an auxiliary splay. */
export function preferredEdgesOf(instance: object, forest: ForestInternals): Set<string> {
  const aux = readAux(instance);
  const preferred = new Set<string>();
  if (aux === undefined) return preferred;
  for (const [id, neighbors] of forest.adjacency) {
    for (const other of neighbors) {
      if (id >= other) continue;
      if (aux.auxRootOf.get(id) === aux.auxRootOf.get(other)) {
        preferred.add(pairKey(id, other));
      }
    }
  }
  return preferred;
}

function queryOf(kind: string, text: string, nodes: readonly NodeId[]): TreeQuery {
  return { kind, text, nodes };
}

function pathQuery(tree: Tree, kind: string, a: NodeId, b: NodeId, label: string): void {
  const forest = readForest(tree);
  const path = treePathNodes(forest, a, b);
  rememberQuery(tree, queryOf(kind, `${label} ${nodeLabelOf(tree, a)}–${nodeLabelOf(tree, b)} (${path.length} nodes on the represented path)`, path));
}

export const linkCutMethods: readonly MethodDescriptor<Tree>[] = [
  {
    name: "makeNode",
    signature: "makeNode(value: number): NodeId",
    doc: "Create an isolated node holding a numeric value and return its stable handle.",
    params: [{ name: "value", type: "number", required: true, kind: "number", default: "8" }],
    invoke: (tree, args) => {
      const value = arg<number>(args, 0, "value");
      return applyTreeMutation(
        tree,
        () => tree.makeNode(value),
        (id) => `makeNode(${value}) → ${nodeLabelOf(tree, id)} (${String(id)}), isolated`,
      );
    },
    resultKind: "number",
    mutates: true,
  },
  {
    name: "deleteNode",
    signature: "deleteNode(v: NodeId): boolean",
    doc: "Remove an isolated node; false when it still has an incident edge.",
    params: [{ name: "v", type: "NodeId", required: true, kind: "integer", default: "0" }],
    invoke: (tree, args) => {
      const id = arg<number>(args, 0, "v");
      return applyTreeMutation(
        tree,
        () => tree.deleteNode(id),
        (removed) => (removed ? `deleteNode(${nodeLabelOf(tree, id)})` : `deleteNode(${nodeLabelOf(tree, id)}): still has an edge`),
      );
    },
    resultKind: "boolean",
    mutates: true,
  },
  {
    name: "link",
    signature: "link(child: NodeId, parent: NodeId): boolean",
    doc: "Hang the root of one tree below a node of another tree; false when already connected.",
    params: [
      { name: "child", type: "NodeId", required: true, kind: "integer", default: "4" },
      { name: "parent", type: "NodeId", required: true, kind: "integer", default: "5" },
    ],
    invoke: (tree, args) => {
      const child = arg<number>(args, 0, "child");
      const parent = arg<number>(args, 1, "parent");
      return applyTreeMutation(
        tree,
        () => tree.link(child, parent),
        (linked) =>
          linked
            ? `link ${nodeLabelOf(tree, child)} under ${nodeLabelOf(tree, parent)}`
            : `link ${nodeLabelOf(tree, child)} under ${nodeLabelOf(tree, parent)}: already connected`,
      );
    },
    resultKind: "boolean",
    mutates: true,
  },
  {
    name: "cut",
    signature: "cut(child: NodeId): boolean",
    doc: "Cut the edge from a node to its represented parent, splitting the tree.",
    params: [{ name: "child", type: "NodeId", required: true, kind: "integer", default: "1" }],
    invoke: (tree, args) => {
      const child = arg<number>(args, 0, "child");
      return applyTreeMutation(
        tree,
        () => tree.cut(child),
        (cut) => (cut ? `cut ${nodeLabelOf(tree, child)} from its parent` : `cut ${nodeLabelOf(tree, child)}: no parent (root)`),
      );
    },
    resultKind: "boolean",
    mutates: true,
  },
  {
    name: "connected",
    signature: "connected(a: NodeId, b: NodeId): boolean",
    doc: "True when both handles are in the same represented tree.",
    params: [
      { name: "a", type: "NodeId", required: true, kind: "integer", default: "3" },
      { name: "b", type: "NodeId", required: true, kind: "integer", default: "6" },
    ],
    invoke: (tree, args) => tree.connected(arg(args, 0, "a"), arg(args, 1, "b")),
    resultKind: "boolean",
  },
  {
    name: "findRoot",
    signature: "findRoot(v: NodeId): NodeId",
    doc: "The current represented root of v's tree.",
    params: [{ name: "v", type: "NodeId", required: true, kind: "integer", default: "4" }],
    invoke: (tree, args) => {
      const id = arg<number>(args, 0, "v");
      const root = tree.findRoot(id);
      rememberQuery(tree, queryOf("findRoot", `findRoot(${nodeLabelOf(tree, id)}) = ${nodeLabelOf(tree, root)}`, [id, root]));
      return root;
    },
    resultKind: "number",
  },
  {
    name: "parent",
    signature: "parent(v: NodeId): NodeId | undefined",
    doc: "The represented parent under the current root, or undefined for a root.",
    params: [{ name: "v", type: "NodeId", required: true, kind: "integer", default: "4" }],
    invoke: (tree, args) => {
      const id = arg<number>(args, 0, "v");
      const parent = tree.parent(id);
      if (parent !== undefined) {
        rememberQuery(tree, queryOf("parent", `parent(${nodeLabelOf(tree, id)}) = ${nodeLabelOf(tree, parent)}`, [id, parent]));
      }
      return parent;
    },
    resultKind: "number",
  },
  {
    name: "get",
    signature: "get(v: NodeId): number",
    doc: "Read the stored value of a node.",
    params: [{ name: "v", type: "NodeId", required: true, kind: "integer", default: "0" }],
    invoke: (tree, args) => tree.get(arg(args, 0, "v")),
    resultKind: "number",
  },
  {
    name: "set",
    signature: "set(v: NodeId, value: number): void",
    doc: "Replace a node's value and reprice the aggregates above it.",
    params: [
      { name: "v", type: "NodeId", required: true, kind: "integer", default: "0" },
      { name: "value", type: "number", required: true, kind: "number", default: "10" },
    ],
    invoke: (tree, args) => {
      const id = arg<number>(args, 0, "v");
      const value = arg<number>(args, 1, "value");
      return applyTreeMutation(
        tree,
        () => tree.set(id, value),
        () => `set ${nodeLabelOf(tree, id)} = ${value}`,
      );
    },
    resultKind: "void",
    mutates: true,
  },
  {
    name: "evert",
    signature: "evert(v: NodeId): void",
    doc: "Make v the represented root of its tree (lazy path reversal).",
    params: [{ name: "v", type: "NodeId", required: true, kind: "integer", default: "6" }],
    invoke: (tree, args) => {
      const id = arg<number>(args, 0, "v");
      return applyTreeMutation(
        tree,
        () => tree.evert(id),
        () => `evert(${nodeLabelOf(tree, id)}) → new root`,
      );
    },
    resultKind: "void",
    mutates: true,
  },
  {
    name: "lca",
    signature: "lca(a: NodeId, b: NodeId): NodeId | undefined",
    doc: "Lowest common ancestor under the current root, or undefined when disconnected.",
    params: [
      { name: "a", type: "NodeId", required: true, kind: "integer", default: "4" },
      { name: "b", type: "NodeId", required: true, kind: "integer", default: "5" },
    ],
    invoke: (tree, args) => {
      const a = arg<number>(args, 0, "a");
      const b = arg<number>(args, 1, "b");
      const lca = tree.lca(a, b);
      const forest = readForest(tree);
      const nodes = lca === undefined ? [] : [a, b, lca];
      rememberQuery(
        tree,
        queryOf("lca", lca === undefined ? `lca(${nodeLabelOf(tree, a)}, ${nodeLabelOf(tree, b)}) = disconnected` : `lca(${nodeLabelOf(tree, a)}, ${nodeLabelOf(tree, b)}) = ${nodeLabelOf(tree, lca)}`, nodes),
      );
      return lca;
    },
    resultKind: "number",
  },
  {
    name: "pathAggregate",
    signature: "pathAggregate(a: NodeId, b: NodeId): number",
    doc: "Sum of node values along the a-to-b path, in order.",
    params: [
      { name: "a", type: "NodeId", required: true, kind: "integer", default: "3" },
      { name: "b", type: "NodeId", required: true, kind: "integer", default: "6" },
    ],
    invoke: (tree, args) => {
      const a = arg<number>(args, 0, "a");
      const b = arg<number>(args, 1, "b");
      pathQuery(tree, "path", a, b, "pathAggregate");
      return tree.pathAggregate(a, b);
    },
    resultKind: "number",
  },
  {
    name: "pathUpdate",
    signature: "pathUpdate(a: NodeId, b: NodeId, delta: number): void",
    doc: "Lazily add delta to every node value on the a-to-b path.",
    params: [
      { name: "a", type: "NodeId", required: true, kind: "integer", default: "3" },
      { name: "b", type: "NodeId", required: true, kind: "integer", default: "6" },
      { name: "delta", type: "number", required: true, kind: "number", default: "1" },
    ],
    invoke: (tree, args) => {
      const a = arg<number>(args, 0, "a");
      const b = arg<number>(args, 1, "b");
      const delta = arg<number>(args, 2, "delta");
      return applyTreeMutation(
        tree,
        () => tree.pathUpdate(a, b, delta),
        () => `pathUpdate ${nodeLabelOf(tree, a)}–${nodeLabelOf(tree, b)} ${delta >= 0 ? "+" : ""}${delta}`,
      );
    },
    resultKind: "void",
    mutates: true,
  },
  {
    name: "pathLength",
    signature: "pathLength(a: NodeId, b: NodeId): number",
    doc: "Number of edges on the a-to-b path.",
    params: [
      { name: "a", type: "NodeId", required: true, kind: "integer", default: "3" },
      { name: "b", type: "NodeId", required: true, kind: "integer", default: "6" },
    ],
    invoke: (tree, args) => {
      const a = arg<number>(args, 0, "a");
      const b = arg<number>(args, 1, "b");
      pathQuery(tree, "path", a, b, "pathLength");
      return tree.pathLength(a, b);
    },
    resultKind: "number",
  },
  {
    name: "reroot",
    signature: "reroot(v: NodeId): void",
    doc: "Subtree-interface root change (alias of evert).",
    params: [{ name: "v", type: "NodeId", required: true, kind: "integer", default: "6" }],
    invoke: (tree, args) => {
      const id = arg<number>(args, 0, "v");
      return applyTreeMutation(
        tree,
        () => tree.reroot(id),
        () => `reroot(${nodeLabelOf(tree, id)})`,
      );
    },
    resultKind: "void",
    mutates: true,
  },
  {
    name: "subtreeAggregate",
    signature: "subtreeAggregate(v: NodeId): number",
    doc: "Sum of node values in v's rooted subtree.",
    params: [{ name: "v", type: "NodeId", required: true, kind: "integer", default: "1" }],
    invoke: (tree, args) => {
      const id = arg<number>(args, 0, "v");
      const forest = readForest(tree);
      const nodes = subtreeNodes(forest, id);
      rememberQuery(tree, queryOf("subtree", `subtree(${nodeLabelOf(tree, id)}) — ${nodes.length} node(s), display orientation`, nodes));
      return tree.subtreeAggregate(id);
    },
    resultKind: "number",
  },
  {
    name: "subtreeSize",
    signature: "subtreeSize(v: NodeId): number",
    doc: "Number of nodes in v's rooted subtree.",
    params: [{ name: "v", type: "NodeId", required: true, kind: "integer", default: "1" }],
    invoke: (tree, args) => {
      const id = arg<number>(args, 0, "v");
      const forest = readForest(tree);
      const nodes = subtreeNodes(forest, id);
      rememberQuery(tree, queryOf("subtree", `subtreeSize(${nodeLabelOf(tree, id)}) — ${nodes.length} node(s)`, nodes));
      return tree.subtreeSize(id);
    },
    resultKind: "number",
  },
  {
    name: "treeAggregate",
    signature: "treeAggregate(v: NodeId): number",
    doc: "Sum of every node value in v's tree.",
    params: [{ name: "v", type: "NodeId", required: true, kind: "integer", default: "0" }],
    invoke: (tree, args) => tree.treeAggregate(arg(args, 0, "v")),
    resultKind: "number",
  },
  {
    name: "size",
    signature: "get size: number",
    doc: "Number of live nodes.",
    invoke: (tree) => tree.size,
    resultKind: "number",
  },
  {
    name: "treeCount",
    signature: "get treeCount: number",
    doc: "Number of represented trees.",
    invoke: (tree) => tree.treeCount,
    resultKind: "number",
  },
  {
    name: "serialize",
    signature: "serialize(): string",
    doc: "Serializes the nodes and the current rooted orientation.",
    invoke: (tree) => shortJson(tree.serialize()),
    resultKind: "string",
  },
  {
    name: "validate",
    signature: "validate(): true | string",
    doc: "Checks values, adjacency, acyclicity and the component count.",
    invoke: (tree) => tree.validate(),
    resultKind: "auto",
  },
];

/** Shared visualizer: represented tree + preferred-path decomposition + query highlight. */
export function renderLinkCut(
  host: HTMLElement,
  tree: Tree,
  seed: number,
  title: string,
): void {
  const forest = readForest(tree);
  const aux = readAux(tree);
  const query = lastQuery(tree);
  const preferred = preferredEdgesOf(tree, forest);
  const queryNodes = new Set(query?.nodes ?? []);
  const boxes = [];
  if (aux !== undefined) {
    let index = 1;
    for (const [root, members] of [...aux.groups.entries()].sort((left, right) => left[0] - right[0])) {
      const touched = members.some((id) => queryNodes.has(id));
      boxes.push({
        nodes: members,
        label: `P${index}${touched ? " · queried" : ""}`,
        tone: touched ? ("hot" as const) : ("normal" as const),
      });
      index += 1;
    }
  }
  const badges = new Map<number, string>();
  if (aux !== undefined) {
    for (const [owner, children] of aux.hanging) {
      badges.set(owner, `rake ×${children.length}`);
    }
  }

  drawForest(host, forest, {
    caption: `${title} — ${aux?.groups.size ?? 0} preferred paths, ${aux?.pathParent.size ?? 0} path-parent pointers${query === undefined ? "" : ` · ${query.text}`}`,
    preferred,
    pathParent: aux?.pathParent,
    hotNodes: query?.nodes,
    boxes,
    badges,
    dashNonPreferred: true,
    height: 330,
  });

  const rows = [...forest.values.keys()].sort((left, right) => left - right).map((id) => [
    nodeLabel(id),
    String(forest.values.get(id) ?? "—"),
    aux === undefined ? "—" : `P${[...aux.groups.keys()].sort((a, b) => a - b).indexOf(aux.auxRootOf.get(id) ?? -1) + 1}`,
    aux?.pathParent.has(id) ? `→ ${nodeLabel(aux.pathParent.get(id) as number)}` : "—",
  ]);
  appendGrid(host, rows, {
    caption: "auxiliary decomposition (P = preferred path / compress cluster; path-parent = dashed pointer)",
    headers: ["node", "value", "path", "path-parent"],
    maxRows: 16,
  });

  if (aux !== undefined) {
    const groupRows = clusterText(aux, tree).map((text) => [text]);
    appendGrid(host, groupRows, { caption: "preferred paths in splay order-independent groups", headers: ["group"] });
  }

  appendLegend(host, [
    { label: "preferred edge (compress cluster)", color: "#ffb454", shape: "line" },
    { label: "path-parent pointer / non-preferred edge", color: "#4cc2ff", shape: "dashed" },
    { label: "queried path", color: "#ffb454", shape: "dot" },
  ]);
  appendTreeLog(host, tree);
  appendFoot(
    host,
    "All operations are O(log n) amortized. `access` makes the root-to-node path preferred; the drawing shows the decomposition left by your last operation, not a canonical one.",
  );
}

export function linkCutState(instance: Tree): readonly SnapshotField[] {
  const forest = readForest(instance);
  const aux = readAux(instance);
  return forestFields(instance, [
    { label: "roots", value: String(forest.treeCount) },
    { label: "preferred paths", value: String(aux?.groups.size ?? 0) },
  ]);
}

export const linkCutTree: StructureDefinition<Tree> = defineStructure<Tree>({
  meta: {
    id: "link-cut-tree",
    name: "LinkCutTree",
    module: "dynamic-trees",
    phase: 7,
    family: "Preferred-path dynamic forest (splay-based)",
    summary:
      "A dynamic forest with link, cut, evert and O(log n) amortized path aggregates, stored as preferred paths in splay trees with path-parent pointers between them.",
    useCases:
      "Link-cut trees are the classic substrate for dynamic trees in network algorithms: they maintain a spanning forest while links are added and removed, and they answer path maxima, sums and minimum-edge queries that dynamic MST and bottleneck-path problems need. They also appear in compilers and dataflow analysis for dynamic dominator trees, in version-control and merge tools that maintain edit-history trees, and in flow algorithms where paths are augmented and edges saturated. Because preferred paths are splay trees, an `access` costs only the paths that changed, which keeps every operation amortized logarithmic without any balancing-case code. The trade-off against an Euler-tour tree is interface: a link-cut tree answers path queries and exposes root changes, while an Euler-tour tree is better for subtree aggregates and cannot answer path queries at all. Against a top tree, the link-cut tree is simpler and faster in practice but does not maintain arbitrary cluster aggregates.",
    complexity: [
      { operation: "makeNode / deleteNode", bound: "O(1)", note: "deleteNode requires an isolated node" },
      { operation: "link / cut", bound: "O(log n) amortized" },
      { operation: "connected / findRoot / parent", bound: "O(log n) amortized" },
      { operation: "evert / reroot", bound: "O(log n) amortized", note: "lazy path reversal" },
      { operation: "pathAggregate / pathLength / pathUpdate", bound: "O(log n) amortized" },
      { operation: "lca", bound: "O(log n) amortized" },
      { operation: "subtreeAggregate / subtreeSize / treeAggregate", bound: "O(log n) amortized", note: "virtual-subtree augmentation" },
      { operation: "set", bound: "O(log n) amortized", note: "reprices the node" },
      { operation: "validate", bound: "O(n α(n))" },
    ],
    caveats: [
      "Bounds are amortized, not worst case: one unlucky access can cost O(n) while the sequence stays logarithmic.",
      "The tree must be rooted for `parent`, `lca` and subtree queries; `evert`/`reroot` change that root.",
      "`deleteNode` only accepts an isolated node; cut first.",
      "Path and subtree semantics depend on the current root, so a drawing that assumes the display root can disagree with `lca` after an `evert`.",
      "The class keeps its auxiliary nodes private; this page reads the live `nodes` map to show the real preferred paths, and never calls access() while drawing.",
    ],
    tags: ["link-cut tree", "preferred paths", "splay", "dynamic forest", "path aggregate"],
    state: "plain",
  },

  factory: {
    create: createLinkCutTree,
    initialState:
      "7 nodes (A–G, values 1–7) in one tree: A with B, C; B with D, E; C with F, G. The factory ran pathLength(D, G), so D–B–A–C–G is one preferred path and E, F are raked below B and C.",
  },

  methods: linkCutMethods,

  visualizer: {
    view: "Represented tree + preferred paths",
    note: "Preferred paths are read from the live auxiliary splay nodes: two nodes are on one preferred path iff they share an auxiliary root. Path-parent pointers are the auxiliary roots' parent links. The drawing is read-only and reflects the state left by your last operation.",
    render(host, tree, ctx) {
      renderLinkCut(host, tree, ctx.seed, "LinkCutTree");
    },
  },

  deriveState(instance) {
    return linkCutState(instance);
  },
});
