import type { Comparator } from "../core/index.ts";

/**
 * Immutable treap node. `priority` gives the heap order (smaller nearer the
 * root), `size` caches the subtree count, and `version` is the map version
 * that created the node (always 0 for plain persistent maps). Nodes are never
 * mutated, so every version can share untouched subtrees.
 */
export class PersistentNode<K, V> {
  readonly key: K;
  readonly value: V;
  readonly priority: number;
  readonly version: number;
  readonly left: PersistentNode<K, V> | null;
  readonly right: PersistentNode<K, V> | null;
  readonly size: number;

  constructor(
    key: K,
    value: V,
    priority: number,
    version: number,
    left: PersistentNode<K, V> | null,
    right: PersistentNode<K, V> | null,
  ) {
    this.key = key;
    this.value = value;
    this.priority = priority;
    this.version = version;
    this.left = left;
    this.right = right;
    this.size = 1 + (left === null ? 0 : left.size) + (right === null ? 0 : right.size);
  }
}

/** O(1): deterministic 32-bit priority for insertion counter `counter`. */
export function priorityFor(counter: number): number {
  let value = (counter + 0x9e37_79b9) >>> 0;
  value = Math.imul(value ^ (value >>> 16), 0x21f0_aaad) >>> 0;
  value = Math.imul(value ^ (value >>> 15), 0x735a_2d97) >>> 0;
  return (value ^ (value >>> 15)) >>> 0;
}

/** O(1): twice the same SplitMix round to spread low counters over 53 bits. */
export function widePriorityFor(counter: number): number {
  const high = priorityFor(counter);
  const low = priorityFor(counter ^ 0x85eb_ca6b);
  return high * 0x20_0000 + (low >>> 11);
}

/** O(1): promotes the left child. */
function rotateRight<K, V>(
  node: PersistentNode<K, V>,
  version: number,
): PersistentNode<K, V> {
  const left = node.left as PersistentNode<K, V>;
  return new PersistentNode<K, V>(
    left.key,
    left.value,
    left.priority,
    version,
    left.left,
    new PersistentNode<K, V>(
      node.key,
      node.value,
      node.priority,
      version,
      left.right,
      node.right,
    ),
  );
}

/** O(1): promotes the right child. */
function rotateLeft<K, V>(
  node: PersistentNode<K, V>,
  version: number,
): PersistentNode<K, V> {
  const right = node.right as PersistentNode<K, V>;
  return new PersistentNode<K, V>(
    right.key,
    right.value,
    right.priority,
    version,
    new PersistentNode<K, V>(
      node.key,
      node.value,
      node.priority,
      version,
      node.left,
      right.left,
    ),
    right.right,
  );
}

/**
 * O(log n) expected: inserts or replaces `key`, copying only the search path.
 * `priority` is used only when a fresh node is created.
 */
export interface InsertResult<K, V> {
  root: PersistentNode<K, V>;
  added: boolean;
}

export interface RemoveResult<K, V> {
  root: PersistentNode<K, V> | null;
  deleted: boolean;
}

export function insertNode<K, V>(
  compare: Comparator<K>,
  root: PersistentNode<K, V> | null,
  key: K,
  value: V,
  priority: number,
  version: number,
): InsertResult<K, V> {
  if (root === null) {
    return {
      root: new PersistentNode<K, V>(key, value, priority, version, null, null),
      added: true,
    };
  }
  const comparison = compare(key, root.key);
  if (comparison === 0) {
    return {
      root: new PersistentNode<K, V>(
        root.key,
        value,
        root.priority,
        version,
        root.left,
        root.right,
      ),
      added: false,
    };
  }
  if (comparison < 0) {
    const inserted = insertNode(
      compare,
      root.left,
      key,
      value,
      priority,
      version,
    );
    let node = new PersistentNode<K, V>(
      root.key,
      root.value,
      root.priority,
      version,
      inserted.root,
      root.right,
    );
    if (inserted.root.priority < node.priority) {
      node = rotateRight(node, version);
    }
    return { root: node, added: inserted.added };
  }
  const inserted = insertNode(
    compare,
    root.right,
    key,
    value,
    priority,
    version,
  );
  let node = new PersistentNode<K, V>(
    root.key,
    root.value,
    root.priority,
    version,
    root.left,
    inserted.root,
  );
  if (inserted.root.priority < node.priority) {
    node = rotateLeft(node, version);
  }
  return { root: node, added: inserted.added };
}

/** O(log n) expected: melds two subtrees whose key ranges do not overlap. */
function mergeNodes<K, V>(
  left: PersistentNode<K, V> | null,
  right: PersistentNode<K, V> | null,
  version: number,
): PersistentNode<K, V> | null {
  if (left === null) {
    return right;
  }
  if (right === null) {
    return left;
  }
  if (left.priority < right.priority) {
    return new PersistentNode<K, V>(
      left.key,
      left.value,
      left.priority,
      version,
      left.left,
      mergeNodes(left.right, right, version),
    );
  }
  return new PersistentNode<K, V>(
    right.key,
    right.value,
    right.priority,
    version,
    mergeNodes(left, right.left, version),
    right.right,
  );
}

/** O(log n) expected: removes `key`, copying only the search path. */
export function removeNode<K, V>(
  compare: Comparator<K>,
  root: PersistentNode<K, V> | null,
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
    return {
      root: new PersistentNode<K, V>(
        root.key,
        root.value,
        root.priority,
        version,
        removed.root,
        root.right,
      ),
      deleted: true,
    };
  }
  if (comparison > 0) {
    const removed = removeNode(compare, root.right, key, version);
    if (!removed.deleted) {
      return { root, deleted: false };
    }
    return {
      root: new PersistentNode<K, V>(
        root.key,
        root.value,
        root.priority,
        version,
        root.left,
        removed.root,
      ),
      deleted: true,
    };
  }
  return {
    root: mergeNodes(root.left, root.right, version),
    deleted: true,
  };
}

/** O(log n) expected: the node for `key`, or null. */
export function findNode<K, V>(
  compare: Comparator<K>,
  root: PersistentNode<K, V> | null,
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

/** O(log n) expected: the leftmost entry. */
export function minNode<K, V>(
  root: PersistentNode<K, V> | null,
): PersistentNode<K, V> | null {
  if (root === null) {
    return null;
  }
  let node = root;
  while (node.left !== null) {
    node = node.left;
  }
  return node;
}

/** O(log n) expected: the rightmost entry. */
export function maxNode<K, V>(
  root: PersistentNode<K, V> | null,
): PersistentNode<K, V> | null {
  if (root === null) {
    return null;
  }
  let node = root;
  while (node.right !== null) {
    node = node.right;
  }
  return node;
}

/** O(n): ascending in-order entries. */
export function* entriesOf<K, V>(
  root: PersistentNode<K, V> | null,
): IterableIterator<[K, V]> {
  if (root === null) {
    return;
  }
  yield* entriesOf(root.left);
  yield [root.key, root.value];
  yield* entriesOf(root.right);
}

/** O(log n + k): ascending entries in the closed range [lo, hi]. */
export function* rangeOf<K, V>(
  compare: Comparator<K>,
  root: PersistentNode<K, V> | null,
  lo: K | undefined,
  hi: K | undefined,
): IterableIterator<[K, V]> {
  if (root === null) {
    return;
  }
  if (lo === undefined || compare(root.key, lo) > 0) {
    yield* rangeOf(compare, root.left, lo, hi);
  }
  if (
    (lo === undefined || compare(root.key, lo) >= 0) &&
    (hi === undefined || compare(root.key, hi) <= 0)
  ) {
    yield [root.key, root.value];
  }
  if (hi === undefined || compare(root.key, hi) < 0) {
    yield* rangeOf(compare, root.right, lo, hi);
  }
}

/**
 * O(n): checks BST order, treap heap order, cached sizes, defined keys and
 * values, and node timestamps. `maxVersion` bounds every timestamp, and every
 * child must be at most as new as its parent.
 */
export function validateTree<K, V>(
  compare: Comparator<K>,
  root: PersistentNode<K, V> | null,
  maxVersion?: number,
): true | string {
  let previous!: K;
  let seen = false;
  let count = 0;

  function visit(
    node: PersistentNode<K, V> | null,
    parentVersion: number | undefined,
  ): true | string {
    if (node === null) {
      return true;
    }
    if (node.key === undefined) {
      return "node key is undefined";
    }
    if (node.value === undefined) {
      return "node value is undefined";
    }
    if (!Number.isFinite(node.priority)) {
      return "node priority is not finite";
    }
    if (!Number.isSafeInteger(node.version) || node.version < 0) {
      return "node version is invalid";
    }
    if (maxVersion !== undefined && node.version > maxVersion) {
      return `node timestamp ${node.version} exceeds version ${maxVersion}`;
    }
    if (parentVersion !== undefined && node.version > parentVersion) {
      return `child timestamp ${node.version} is newer than parent ${parentVersion}`;
    }
    if (node.left !== null && compare(node.left.key, node.key) >= 0) {
      return "left child does not sort before its parent";
    }
    if (node.right !== null && compare(node.right.key, node.key) <= 0) {
      return "right child does not sort after its parent";
    }
    if (node.left !== null && node.left.priority < node.priority) {
      return "left child violates heap order";
    }
    if (node.right !== null && node.right.priority < node.priority) {
      return "right child violates heap order";
    }
    const expectedSize =
      1 +
      (node.left === null ? 0 : node.left.size) +
      (node.right === null ? 0 : node.right.size);
    if (node.size !== expectedSize) {
      return `cached size ${node.size} does not match subtree size ${expectedSize}`;
    }
    const leftStatus = visit(node.left, node.version);
    if (leftStatus !== true) {
      return leftStatus;
    }
    if (seen && compare(previous, node.key) >= 0) {
      return "keys are not strictly increasing";
    }
    previous = node.key;
    seen = true;
    count++;
    return visit(node.right, node.version);
  }

  const status = visit(root, undefined);
  if (status !== true) {
    return status;
  }
  const expected = root === null ? 0 : root.size;
  if (count !== expected) {
    return `visited ${count} nodes but the root reports ${expected}`;
  }
  return true;
}

/** O(n log n) expected: rebuilds a tree from sorted entries at `version`. */
export function buildRootFromEntries<K, V>(
  compare: Comparator<K>,
  entries: ReadonlyArray<readonly [K, V]>,
  version: number,
  startCounter: number,
): { root: PersistentNode<K, V> | null; nextCounter: number } {
  let root: PersistentNode<K, V> | null = null;
  let counter = startCounter;
  for (const [key, value] of entries) {
    const inserted: InsertResult<K, V> = insertNode(
      compare,
      root,
      key,
      value,
      widePriorityFor(counter),
      version,
    );
    root = inserted.root;
    if (inserted.added) {
      counter++;
    }
  }
  return { root, nextCounter: counter };
}
