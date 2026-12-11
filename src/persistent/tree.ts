import type { Comparator } from "../core/index.ts";

/**
 * Immutable AVL node. `height` is the subtree height (a leaf has height 1),
 * `size` caches the subtree count, and `version` is the map version that
 * created the node (always 0 for plain persistent maps). Nodes are never
 * mutated, so every version can share untouched subtrees.
 */
export class PersistentNode<K, V> {
  readonly key: K;
  readonly value: V;
  readonly version: number;
  readonly left: PersistentNode<K, V> | null;
  readonly right: PersistentNode<K, V> | null;
  readonly height: number;
  readonly size: number;

  constructor(
    key: K,
    value: V,
    version: number,
    left: PersistentNode<K, V> | null,
    right: PersistentNode<K, V> | null,
  ) {
    this.key = key;
    this.value = value;
    this.version = version;
    this.left = left;
    this.right = right;
    const leftHeight = left === null ? 0 : left.height;
    const rightHeight = right === null ? 0 : right.height;
    this.height = 1 + (leftHeight > rightHeight ? leftHeight : rightHeight);
    this.size = 1 + (left === null ? 0 : left.size) + (right === null ? 0 : right.size);
  }
}

type Tree<K, V> = PersistentNode<K, V> | null;

function heightOf<K, V>(node: Tree<K, V>): number {
  return node === null ? 0 : node.height;
}

/** O(1): a fresh node at `version` with `node`'s entry and the given children. */
function withChildren<K, V>(
  node: PersistentNode<K, V>,
  left: Tree<K, V>,
  right: Tree<K, V>,
  version: number,
): PersistentNode<K, V> {
  return new PersistentNode<K, V>(node.key, node.value, version, left, right);
}

/**
 * O(1): builds a node from `node`'s entry and two subtrees whose heights differ
 * by at most 2, applying the single or double rotation that restores the AVL
 * balance. Every node it creates is stamped with `version`.
 */
function balance<K, V>(
  node: PersistentNode<K, V>,
  left: Tree<K, V>,
  right: Tree<K, V>,
  version: number,
): PersistentNode<K, V> {
  const leftHeight = heightOf(left);
  const rightHeight = heightOf(right);
  if (leftHeight > rightHeight + 1) {
    const l = left as PersistentNode<K, V>;
    if (heightOf(l.left) >= heightOf(l.right)) {
      return withChildren(l, l.left, withChildren(node, l.right, right, version), version);
    }
    const lr = l.right as PersistentNode<K, V>;
    return withChildren(
      lr,
      withChildren(l, l.left, lr.left, version),
      withChildren(node, lr.right, right, version),
      version,
    );
  }
  if (rightHeight > leftHeight + 1) {
    const r = right as PersistentNode<K, V>;
    if (heightOf(r.right) >= heightOf(r.left)) {
      return withChildren(r, withChildren(node, left, r.left, version), r.right, version);
    }
    const rl = r.left as PersistentNode<K, V>;
    return withChildren(
      rl,
      withChildren(node, left, rl.left, version),
      withChildren(r, rl.right, r.right, version),
      version,
    );
  }
  return withChildren(node, left, right, version);
}

export interface InsertResult<K, V> {
  root: PersistentNode<K, V>;
  added: boolean;
}

export interface RemoveResult<K, V> {
  root: PersistentNode<K, V> | null;
  deleted: boolean;
}

/**
 * O(log n) worst case: inserts or replaces `key`, copying only the search path
 * plus at most two rotated nodes. Recursion depth is the AVL height,
 * at most ~1.44 log2 n.
 */
export function insertNode<K, V>(
  compare: Comparator<K>,
  root: Tree<K, V>,
  key: K,
  value: V,
  version: number,
): InsertResult<K, V> {
  if (root === null) {
    return {
      root: new PersistentNode<K, V>(key, value, version, null, null),
      added: true,
    };
  }
  const comparison = compare(key, root.key);
  if (comparison === 0) {
    return {
      root: new PersistentNode<K, V>(root.key, value, version, root.left, root.right),
      added: false,
    };
  }
  if (comparison < 0) {
    const inserted = insertNode(compare, root.left, key, value, version);
    return {
      root: balance(root, inserted.root, root.right, version),
      added: inserted.added,
    };
  }
  const inserted = insertNode(compare, root.right, key, value, version);
  return {
    root: balance(root, root.left, inserted.root, version),
    added: inserted.added,
  };
}

/** O(log n): removes the leftmost node, returning it and the rebalanced rest. */
function removeMin<K, V>(
  node: PersistentNode<K, V>,
  version: number,
): { min: PersistentNode<K, V>; rest: Tree<K, V> } {
  if (node.left === null) {
    return { min: node, rest: node.right };
  }
  const removed = removeMin(node.left, version);
  return { min: removed.min, rest: balance(node, removed.rest, node.right, version) };
}

/** O(log n) worst case: removes `key`, copying only the search path. */
export function removeNode<K, V>(
  compare: Comparator<K>,
  root: Tree<K, V>,
  key: K,
  version: number,
): RemoveResult<K, V> {
  if (root === null) {
    return { root: null, deleted: false };
  }
  const comparison = compare(key, root.key);
  if (comparison < 0) {
    const removed = removeNode(compare, root.left, key, version);
    if (!removed.deleted) {
      return { root, deleted: false };
    }
    return { root: balance(root, removed.root, root.right, version), deleted: true };
  }
  if (comparison > 0) {
    const removed = removeNode(compare, root.right, key, version);
    if (!removed.deleted) {
      return { root, deleted: false };
    }
    return { root: balance(root, root.left, removed.root, version), deleted: true };
  }
  if (root.left === null) {
    return { root: root.right, deleted: true };
  }
  if (root.right === null) {
    return { root: root.left, deleted: true };
  }
  const { min, rest } = removeMin(root.right, version);
  return { root: balance(min, root.left, rest, version), deleted: true };
}

/** O(log n): the node for `key`, or null. */
export function findNode<K, V>(
  compare: Comparator<K>,
  root: Tree<K, V>,
  key: K,
): PersistentNode<K, V> | null {
  let node = root;
  while (node !== null) {
    const comparison = compare(key, node.key);
    if (comparison === 0) {
      return node;
    }
    node = comparison < 0 ? node.left : node.right;
  }
  return null;
}

/** O(log n): the leftmost entry. */
export function minNode<K, V>(root: Tree<K, V>): PersistentNode<K, V> | null {
  if (root === null) {
    return null;
  }
  let node = root;
  while (node.left !== null) {
    node = node.left;
  }
  return node;
}

/** O(log n): the rightmost entry. */
export function maxNode<K, V>(root: Tree<K, V>): PersistentNode<K, V> | null {
  if (root === null) {
    return null;
  }
  let node = root;
  while (node.right !== null) {
    node = node.right;
  }
  return node;
}

/** O(n) total, O(log n) extra space: ascending in-order entries. */
export function* entriesOf<K, V>(root: Tree<K, V>): IterableIterator<[K, V]> {
  yield* rangeOf<K, V>(null, root, undefined, undefined);
}

/**
 * O(log n + k): ascending entries in the closed range [lo, hi]. Iterative, so
 * each step is O(1) amortized instead of paying a generator frame per level.
 * `compare` may be null only when both bounds are undefined.
 */
export function* rangeOf<K, V>(
  compare: Comparator<K> | null,
  root: Tree<K, V>,
  lo: K | undefined,
  hi: K | undefined,
): IterableIterator<[K, V]> {
  const stack: PersistentNode<K, V>[] = [];
  let node = root;
  for (;;) {
    while (node !== null) {
      if (lo !== undefined && compare!(node.key, lo) < 0) {
        node = node.right;
      } else {
        stack.push(node);
        node = node.left;
      }
    }
    const next = stack.pop();
    if (next === undefined) {
      return;
    }
    if (hi !== undefined && compare!(next.key, hi) > 0) {
      return;
    }
    yield [next.key, next.value];
    node = next.right;
  }
}

/** Per-node summary memoized by {@link validateTree}. */
interface Summary<K> {
  min: K;
  max: K;
}

/**
 * O(distinct nodes): checks BST order, AVL balance, cached heights and sizes,
 * defined keys and values, and node timestamps. Each node is checked once even
 * when `seen` is shared across versions whose trees share subtrees; the checks
 * are context-free (a subtree's order is summarized by its min/max key).
 * `maxVersion` bounds the root timestamp, and every child must be at most as
 * new as its parent, so no node is newer than the version that reaches it.
 */
export function validateTree<K, V>(
  compare: Comparator<K>,
  root: Tree<K, V>,
  maxVersion?: number,
  seen: Map<PersistentNode<K, V>, Summary<K>> = new Map(),
): true | string {
  if (root === null) {
    return true;
  }
  if (maxVersion !== undefined && root.version > maxVersion) {
    return `node timestamp ${root.version} exceeds version ${maxVersion}`;
  }
  // Post-order without recursion: a node is summarized once both children are.
  const stack: PersistentNode<K, V>[] = [root];
  while (stack.length > 0) {
    const node = stack[stack.length - 1] as PersistentNode<K, V>;
    if (seen.has(node)) {
      stack.pop();
      continue;
    }
    const pendingLeft = node.left !== null && !seen.has(node.left);
    const pendingRight = node.right !== null && !seen.has(node.right);
    if (pendingLeft || pendingRight) {
      if (stack.length > 2 * (heightOf(root) + 2)) {
        return "tree is deeper than its cached height (cycle or corrupt height)";
      }
      if (pendingLeft) {
        stack.push(node.left as PersistentNode<K, V>);
      }
      if (pendingRight) {
        stack.push(node.right as PersistentNode<K, V>);
      }
      continue;
    }
    stack.pop();
    const status = checkNode(compare, node, seen);
    if (typeof status === "string") {
      return status;
    }
    seen.set(node, status);
  }
  return true;
}

function checkNode<K, V>(
  compare: Comparator<K>,
  node: PersistentNode<K, V>,
  seen: Map<PersistentNode<K, V>, Summary<K>>,
): Summary<K> | string {
  if (node.key === undefined) {
    return "node key is undefined";
  }
  if (node.value === undefined) {
    return "node value is undefined";
  }
  if (!Number.isSafeInteger(node.version) || node.version < 0) {
    return "node version is invalid";
  }
  let min: K = node.key;
  let max: K = node.key;
  for (const child of [node.left, node.right]) {
    if (child !== null && child.version > node.version) {
      return `child timestamp ${child.version} is newer than parent ${node.version}`;
    }
  }
  if (node.left !== null) {
    const left = seen.get(node.left) as Summary<K>;
    if (compare(left.max, node.key) >= 0) {
      return "left subtree does not sort before its parent";
    }
    min = left.min;
  }
  if (node.right !== null) {
    const right = seen.get(node.right) as Summary<K>;
    if (compare(right.min, node.key) <= 0) {
      return "right subtree does not sort after its parent";
    }
    max = right.max;
  }
  const leftHeight = heightOf(node.left);
  const rightHeight = heightOf(node.right);
  if (node.height !== 1 + Math.max(leftHeight, rightHeight)) {
    return `cached height ${node.height} does not match subtree height`;
  }
  if (Math.abs(leftHeight - rightHeight) > 1) {
    return "node violates the AVL balance invariant";
  }
  const expectedSize =
    1 + (node.left === null ? 0 : node.left.size) + (node.right === null ? 0 : node.right.size);
  if (node.size !== expectedSize) {
    return `cached size ${node.size} does not match subtree size ${expectedSize}`;
  }
  return { min, max };
}

/**
 * O(n): builds a perfectly balanced tree at `version` from entries already
 * sorted strictly ascending under the map's comparator. Recursion depth is
 * O(log n).
 */
export function buildRootFromEntries<K, V>(
  entries: ReadonlyArray<readonly [K, V]>,
  version: number,
): PersistentNode<K, V> | null {
  function build(lo: number, hi: number): PersistentNode<K, V> | null {
    if (lo >= hi) {
      return null;
    }
    const mid = (lo + hi) >>> 1;
    const [key, value] = entries[mid] as readonly [K, V];
    return new PersistentNode<K, V>(key, value, version, build(lo, mid), build(mid + 1, hi));
  }
  return build(0, entries.length);
}
