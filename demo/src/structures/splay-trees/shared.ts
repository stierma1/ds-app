/**
 * Splay-specific adapter helpers (shared by `splay-tree.ts` and `top-down-splay-tree.ts`).
 *
 * Both classes document `get root(): unknown | null` as "the raw root node, exposed for
 * teaching and invariant inspection", so — unlike the balanced trees — the demo can draw
 * the REAL pointer layout. The node shape was verified against the library:
 *
 *   SplayTree (bottom-up):        { key, value, left, right, parent, size }
 *   TopDownSplayTree:             { key, value, left, right, size }
 *
 * `size` is the cached subtree node count, which is real data (not invented balance
 * metadata), so it is safe to show as a badge. Maintained through rotations, it is a
 * useful teaching signal: after a splay the root's size is the whole tree.
 */
import type { TreeNodeSpec } from "../../viz/index.ts";
import { labelOf, renderEmpty, renderTree } from "../../viz/index.ts";
import { clearVizCaptions } from "../balanced-trees/shared.ts";

export interface RawSplayNode {
  key: unknown;
  value: unknown;
  left: RawSplayNode | null;
  right: RawSplayNode | null;
  parent?: RawSplayNode | null;
  size?: number;
}

export interface SplayLike {
  readonly root: unknown;
  readonly size: number;
  readonly compare: (a: unknown, b: unknown) => number;
}

/** Defensive narrowing of the documented-but-untyped `root` getter. */
export function asSplayRoot(value: unknown): RawSplayNode | null {
  if (value === null || typeof value !== "object") return null;
  const node = value as Partial<RawSplayNode>;
  if (typeof node.key === "undefined") return null;
  if (!("left" in node) || !("right" in node)) return null;
  return node as RawSplayNode;
}

/** O(n): height in edges measured from the exposed root (-1 for null). */
export function splayHeight(root: RawSplayNode | null): number {
  if (root === null) return -1;
  let maximum = 0;
  const stack: Array<{ node: RawSplayNode; depth: number }> = [{ node: root, depth: 0 }];
  while (stack.length > 0) {
    const { node, depth } = stack.pop() as { node: RawSplayNode; depth: number };
    if (depth > maximum) maximum = depth;
    if (node.left) stack.push({ node: node.left, depth: depth + 1 });
    if (node.right) stack.push({ node: node.right, depth: depth + 1 });
  }
  return maximum;
}

/* -------------------------------------------------------------------------- */
/* Last access path                                                            */
/* -------------------------------------------------------------------------- */

interface Access {
  key: unknown;
  /** Keys visited by the descent, from the old root down to the last node touched. */
  path: readonly unknown[];
}

const accessLog = new WeakMap<object, Access>();

/**
 * The splay path a search for `key` would take, read from the exposed root with the tree's
 * own comparator. Recorded BEFORE the operation so the annotation describes the descent
 * that the splay is about to restructure.
 */
export function descentPath(tree: SplayLike, key: unknown): unknown[] {
  const path: unknown[] = [];
  let node = asSplayRoot(tree.root);
  while (node !== null) {
    path.push(node.key);
    const comparison = tree.compare(key, node.key);
    if (comparison === 0) break;
    node = comparison < 0 ? node.left : node.right;
  }
  return path;
}

/** Record the descent for `key` around a mutating call. */
export function recordAccess<T>(tree: SplayLike & object, key: unknown, run: () => T): T {
  const path = descentPath(tree, key);
  const value = run();
  accessLog.set(tree, { key, path });
  return value;
}

/** Key of the leftmost/rightmost node of the exposed root, or undefined when empty. */
export function extremeKey(root: RawSplayNode | null, side: "min" | "max"): unknown {
  let node = root;
  let last: unknown;
  while (node !== null) {
    last = node.key;
    node = side === "min" ? node.left : node.right;
  }
  return last;
}

export function lastAccess(tree: object): Access | undefined {
  return accessLog.get(tree);
}

/** Caption fragment describing the last access. */
export function lastAccessText(tree: object): string {
  const access = lastAccess(tree);
  if (!access) return "no access yet — run get/set/has/delete/splay to see a path";
  if (access.path.length === 0) return `last operation: ${labelOf(access.key)}`;
  return `last splay path: ${access.path.map((key) => labelOf(key)).join(" → ")}`;
}

/* -------------------------------------------------------------------------- */
/* Real node view                                                              */
/* -------------------------------------------------------------------------- */

function toSpec(
  node: RawSplayNode,
  path: string,
  isRoot: boolean,
  pathKeys: readonly string[],
): TreeNodeSpec {
  const label = labelOf(node.key);
  const onPath = pathKeys.includes(label);
  return {
    key: path,
    label,
    badge: typeof node.size === "number" ? String(node.size) : undefined,
    highlight: isRoot,
    tone: isRoot ? "hot" : onPath ? "good" : "normal",
    children: [node.left, node.right]
      .map((child, index) =>
        child === null ? null : toSpec(child, `${path}.${index === 0 ? "L" : "R"}`, false, pathKeys),
      )
      .filter((child): child is TreeNodeSpec => child !== null),
  };
}

/**
 * Draw the real tree. Node badges are the cached subtree sizes; the root is hot and the
 * keys on the recorded access path are highlighted, which shows where the splay moved them.
 */
export function renderSplayTree(host: HTMLElement, tree: SplayLike & object): void {
  if (tree.size === 0) {
    renderEmpty(host, "empty splay tree");
    return;
  }
  const root = asSplayRoot(tree.root);
  if (root === null) {
    renderEmpty(host, "root is not a splay node — nothing to draw");
    return;
  }
  const access = lastAccess(tree);
  const pathKeys = (access?.path ?? []).map((key) => labelOf(key));
  const height = splayHeight(root);
  const spec = toSpec(root, "root", true, pathKeys);
  clearVizCaptions(host);
  renderTree(host, spec, {
    maxNodes: 120,
    nodeRadius: 18,
    siblingGap: 46,
    caption: `real pointer layout · root ${labelOf(root.key)} · height ${height} · badge = subtree size · ${lastAccessText(tree)}`,
  });
}

/** One-line description of the exposed root for the `root` method's result. */
export function describeRoot(tree: SplayLike): string {
  const root = asSplayRoot(tree.root);
  if (root === null) return "null   // empty tree";
  return [
    "SplayNode {",
    `  key:   ${labelOf(root.key)},`,
    `  value: ${labelOf(root.value)},`,
    `  size:  ${root.size ?? "(not exposed)"},`,
    `  left:  ${root.left === null ? "null" : labelOf(root.left.key)},`,
    `  right: ${root.right === null ? "null" : labelOf(root.right.key)},`,
    "}",
    "",
    "// raw node from the documented `get root()` getter; nothing is synthesised.",
  ].join("\n");
}
