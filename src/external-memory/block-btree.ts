import type { BlockStore } from "./types.ts";

/** One entry of an external augmented B-tree. */
export interface BlockTreeEntry {
  /** Primary numeric search key. */
  readonly key: number;
  /** Insertion order; breaks ties between equal keys. */
  readonly seq: number;
  /** Secondary measure stored in the subtree augmentation. */
  readonly aux: number;
}

interface BlockTreeNode<E extends BlockTreeEntry> {
  leaf: boolean;
  entries: E[];
  children: Array<BlockTreeNode<E>>;
  /** Upper bounds; `separators[i]` bounds child `i` and has length `children.length - 1`. */
  separators: number[];
  minKey: number;
  maxKey: number;
  minAux: number;
  maxAux: number;
  count: number;
  block: number;
}

const EMPTY = new ArrayBuffer(0);

/**
 * In-memory implementation of an external augmented B-tree. Each node is one
 * simulated block of at most `B` entries and at most `B` children. Leaves are
 * ordered by `(key, seq)`; every node caches its key interval and the minimum
 * and maximum `aux` of its subtree so interval and priority-search queries can
 * prune whole blocks.
 *
 * The tree is used by {@link ExternalIntervalTree} (where `key = lo` and
 * `aux = hi`) and {@link ExternalPrioritySearchTree} (where `key = x` and
 * `aux = y`). It is not exported from the package.
 */
export class BlockBTree<E extends BlockTreeEntry> {
  private readonly _store: BlockStore;
  private readonly _compare: (left: E, right: E) => number;
  private readonly _validateEntry: ((entry: E) => string | undefined) | undefined;
  private readonly _maxEntries: number;
  private readonly _maxChildren: number;
  private _root: BlockTreeNode<E> | null = null;
  private _size = 0;

  constructor(
    store: BlockStore,
    compare: (left: E, right: E) => number,
    validateEntry?: (entry: E) => string | undefined,
  ) {
    this._store = store;
    this._compare = compare;
    this._validateEntry = validateEntry;
    this._maxEntries = Math.max(2, store.blockSize);
    this._maxChildren = Math.max(2, store.blockSize);
  }

  /** O(1): number of stored entries. */
  get size(): number {
    return this._size;
  }

  /** O((1 / B) log_B(n / B) + splits): inserts one entry at a leaf. */
  insert(entry: E): void {
    if (this._root === null) {
      this._root = this._newLeaf();
      this._root.entries.push(entry);
      this._update(this._root);
      this._writeNode(this._root);
      this._size = 1;
      return;
    }
    const path: Array<BlockTreeNode<E>> = [];
    let node = this._root;
    while (!node.leaf) {
      this._readNode(node);
      path.push(node);
      node = node.children[this._route(node, entry.key)] as BlockTreeNode<E>;
    }
    this._readNode(node);
    const position = this._leafPosition(node.entries, entry);
    node.entries.splice(position, 0, entry);
    this._update(node);
    this._writeNode(node);
    this._size++;
    this._splitUp(node, path);
  }

  /**
   * O((1 / B) log_B(n / B) + matches): removes the earliest entry with the
   * given key for which `match` returns true.
   */
  deleteFirst(key: number, match: (entry: E) => boolean): E | undefined {
    if (this._root === null) {
      return undefined;
    }
    const result = this._deleteIn(this._root, key, match);
    if (result === undefined) {
      return undefined;
    }
    this._size--;
    while (this._root !== null && !this._root.leaf) {
      if (this._root.children.length === 0) {
        this._root = null;
      } else if (this._root.children.length === 1) {
        this._root = this._root.children[0] as BlockTreeNode<E>;
      } else {
        break;
      }
    }
    if (this._root !== null && this._root.leaf && this._root.entries.length === 0) {
      this._root = null;
    }
    return result;
  }

  /**
   * O(blocks visited + reported nodes): visits the nodes accepted by `canVisit`
   * left to right and collects the entries accepted by `predicate`.
   */
  collect(
    predicate: (entry: E) => boolean,
    canVisit: (node: {
      readonly minKey: number;
      readonly maxKey: number;
      readonly minAux: number;
      readonly maxAux: number;
    }) => boolean,
  ): E[] {
    const result: E[] = [];
    if (this._root === null || !canVisit(this._root)) {
      return result;
    }
    this._readNode(this._root);
    this._collectIn(this._root, predicate, canVisit, result);
    return result;
  }

  /** O(n): checks ordering, occupancy, separators, augmentations, and entry validity. */
  validate(): true | string {
    let counted = 0;
    const visit = (
      node: BlockTreeNode<E>,
      isRoot: boolean,
    ): string | true => {
      if (node.leaf) {
        if (!isRoot && node.entries.length === 0) {
          return "an underfull leaf has no entries";
        }
        if (node.entries.length > this._maxEntries) {
          return "a leaf exceeds the block capacity";
        }
        for (let index = 0; index < node.entries.length; index++) {
          const entry = node.entries[index] as E;
          if (!Number.isFinite(entry.key)) {
            return "a stored key is not finite";
          }
          if (!Number.isFinite(entry.aux)) {
            return "a stored measure is not finite";
          }
          if (index > 0 && this._compare(node.entries[index - 1] as E, entry) >= 0) {
            return "leaf entries are not strictly ordered";
          }
          const message = this._validateEntry?.(entry);
          if (message !== undefined) {
            return message;
          }
        }
        counted += node.entries.length;
        const cacheError = this._cacheError(node);
        if (cacheError !== undefined) {
          return cacheError;
        }
        return true;
      }
      if (!isRoot && node.children.length === 0) {
        return "an underfull internal node has no children";
      }
      if (node.children.length > this._maxChildren) {
        return "an internal node exceeds the fan-out";
      }
      if (node.separators.length !== node.children.length - 1) {
        return "separator count does not match the child count";
      }
      for (let index = 0; index < node.children.length; index++) {
        const child = node.children[index] as BlockTreeNode<E>;
        if (index > 0) {
          const separator = node.separators[index - 1] as number;
          if (!Number.isFinite(separator)) {
            return "a separator is not finite";
          }
          if (child.minKey < separator) {
            return "a separator does not bound its right child";
          }
          const left = node.children[index - 1] as BlockTreeNode<E>;
          if (left.maxKey > separator) {
            return "a separator does not bound its left child";
          }
        }
        const result = visit(child, false);
        if (result !== true) {
          return result;
        }
      }
      const cacheError = this._cacheError(node);
      if (cacheError !== undefined) {
        return cacheError;
      }
      return true;
    };

    if (this._root === null) {
      return this._size === 0 ? true : `size is ${this._size} but the tree is empty`;
    }
    const result = visit(this._root, true);
    if (result !== true) {
      return result;
    }
    if (counted !== this._size) {
      return `size is ${this._size} but ${counted} entries are stored`;
    }
    return true;
  }

  private _cacheError(node: BlockTreeNode<E>): string | undefined {
    let minKey = Number.POSITIVE_INFINITY;
    let maxKey = Number.NEGATIVE_INFINITY;
    let minAux = Number.POSITIVE_INFINITY;
    let maxAux = Number.NEGATIVE_INFINITY;
    let count = 0;
    if (node.leaf) {
      for (const entry of node.entries) {
        minKey = Math.min(minKey, entry.key);
        maxKey = Math.max(maxKey, entry.key);
        minAux = Math.min(minAux, entry.aux);
        maxAux = Math.max(maxAux, entry.aux);
      }
      count = node.entries.length;
    } else {
      for (const child of node.children) {
        minKey = Math.min(minKey, child.minKey);
        maxKey = Math.max(maxKey, child.maxKey);
        minAux = Math.min(minAux, child.minAux);
        maxAux = Math.max(maxAux, child.maxAux);
        count += child.count;
      }
    }
    if (
      node.minKey !== minKey ||
      node.maxKey !== maxKey ||
      node.minAux !== minAux ||
      node.maxAux !== maxAux ||
      node.count !== count
    ) {
      return "cached subtree bounds or count are stale";
    }
    return undefined;
  }

  private _newLeaf(): BlockTreeNode<E> {
    return {
      leaf: true,
      entries: [],
      children: [],
      separators: [],
      minKey: Number.POSITIVE_INFINITY,
      maxKey: Number.NEGATIVE_INFINITY,
      minAux: Number.POSITIVE_INFINITY,
      maxAux: Number.NEGATIVE_INFINITY,
      count: 0,
      block: this._store.allocate(),
    };
  }

  private _newInternal(
    children: Array<BlockTreeNode<E>>,
    separators: number[],
  ): BlockTreeNode<E> {
    const node: BlockTreeNode<E> = {
      leaf: false,
      entries: [],
      children,
      separators,
      minKey: Number.POSITIVE_INFINITY,
      maxKey: Number.NEGATIVE_INFINITY,
      minAux: Number.POSITIVE_INFINITY,
      maxAux: Number.NEGATIVE_INFINITY,
      count: 0,
      block: this._store.allocate(),
    };
    this._update(node);
    return node;
  }

  private _readNode(node: BlockTreeNode<E>): void {
    this._store.read(node.block);
  }

  private _writeNode(node: BlockTreeNode<E>): void {
    this._store.write(node.block, EMPTY);
  }

  private _update(node: BlockTreeNode<E>): void {
    if (node.leaf) {
      let minKey = Number.POSITIVE_INFINITY;
      let maxKey = Number.NEGATIVE_INFINITY;
      let minAux = Number.POSITIVE_INFINITY;
      let maxAux = Number.NEGATIVE_INFINITY;
      for (const entry of node.entries) {
        minKey = Math.min(minKey, entry.key);
        maxKey = Math.max(maxKey, entry.key);
        minAux = Math.min(minAux, entry.aux);
        maxAux = Math.max(maxAux, entry.aux);
      }
      node.minKey = minKey;
      node.maxKey = maxKey;
      node.minAux = minAux;
      node.maxAux = maxAux;
      node.count = node.entries.length;
      return;
    }
    let minKey = Number.POSITIVE_INFINITY;
    let maxKey = Number.NEGATIVE_INFINITY;
    let minAux = Number.POSITIVE_INFINITY;
    let maxAux = Number.NEGATIVE_INFINITY;
    let count = 0;
    for (const child of node.children) {
      minKey = Math.min(minKey, child.minKey);
      maxKey = Math.max(maxKey, child.maxKey);
      minAux = Math.min(minAux, child.minAux);
      maxAux = Math.max(maxAux, child.maxAux);
      count += child.count;
    }
    node.minKey = minKey;
    node.maxKey = maxKey;
    node.minAux = minAux;
    node.maxAux = maxAux;
    node.count = count;
  }

  /** O(1): first child whose upper separator is greater than `key`, else the last child. */
  private _route(node: BlockTreeNode<E>, key: number): number {
    let low = 0;
    let high = node.separators.length;
    while (low < high) {
      const middle = (low + high) >> 1;
      if ((node.separators[middle] as number) <= key) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }
    return Math.min(low, node.children.length - 1);
  }

  private _leafPosition(entries: E[], entry: E): number {
    let low = 0;
    let high = entries.length;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (this._compare(entries[middle] as E, entry) < 0) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }
    return low;
  }

  private _splitUp(node: BlockTreeNode<E>, path: Array<BlockTreeNode<E>>): void {
    let current = node;
    while (this._oversized(current)) {
      const parent = path.pop();
      if (parent === undefined) {
        const split = this._split(current);
        this._root = this._newInternal(
          [current, split.node],
          [split.boundary],
        );
        this._writeNode(this._root);
        break;
      }
      const index = parent.children.indexOf(current);
      const split = this._split(current);
      parent.children.splice(index + 1, 0, split.node);
      parent.separators.splice(index, 0, split.boundary);
      this._update(parent);
      this._writeNode(parent);
      current = parent;
    }
    for (let index = path.length - 1; index >= 0; index--) {
      const ancestor = path[index] as BlockTreeNode<E>;
      this._update(ancestor);
      this._writeNode(ancestor);
    }
  }

  private _oversized(node: BlockTreeNode<E>): boolean {
    return node.leaf
      ? node.entries.length > this._maxEntries
      : node.children.length > this._maxChildren;
  }

  private _split(node: BlockTreeNode<E>): {
    node: BlockTreeNode<E>;
    boundary: number;
  } {
    if (node.leaf) {
      const middle = Math.ceil(node.entries.length / 2);
      const rightEntries = node.entries.splice(middle);
      const boundary = (node.entries[node.entries.length - 1] as E).key;
      this._update(node);
      this._writeNode(node);
      const right = this._newLeaf();
      right.entries = rightEntries;
      this._update(right);
      this._writeNode(right);
      return { node: right, boundary };
    }
    const middle = Math.ceil(node.children.length / 2);
    const boundary = node.separators[middle - 1] as number;
    const rightChildren = node.children.splice(middle);
    const rightSeparators = node.separators.splice(middle);
    node.separators.splice(middle - 1, 1);
    this._update(node);
    this._writeNode(node);
    const right = this._newInternal(rightChildren, rightSeparators);
    this._writeNode(right);
    return { node: right, boundary };
  }

  private _deleteIn(
    node: BlockTreeNode<E>,
    key: number,
    match: (entry: E) => boolean,
  ): E | undefined {
    if (node.leaf) {
      this._readNode(node);
      let low = 0;
      let high = node.entries.length;
      while (low < high) {
        const middle = (low + high) >> 1;
        if ((node.entries[middle] as E).key < key) {
          low = middle + 1;
        } else {
          high = middle;
        }
      }
      for (let index = low; index < node.entries.length; index++) {
        const entry = node.entries[index] as E;
        if (entry.key !== key) {
          break;
        }
        if (!match(entry)) {
          continue;
        }
        node.entries.splice(index, 1);
        this._update(node);
        this._writeNode(node);
        return entry;
      }
      return undefined;
    }
    this._readNode(node);
    for (let index = 0; index < node.children.length; index++) {
      const child = node.children[index] as BlockTreeNode<E>;
      if (child.count === 0 || key < child.minKey || key > child.maxKey) {
        continue;
      }
      const result = this._deleteIn(child, key, match);
      if (result === undefined) {
        continue;
      }
      const empty = child.leaf
        ? child.entries.length === 0
        : child.children.length === 0;
      if (empty) {
        node.children.splice(index, 1);
        if (node.separators.length > 0) {
          node.separators.splice(
            Math.min(index, node.separators.length - 1),
            1,
          );
        }
      }
      this._update(node);
      this._writeNode(node);
      return result;
    }
    return undefined;
  }

  private _collectIn(
    node: BlockTreeNode<E>,
    predicate: (entry: E) => boolean,
    canVisit: (node: {
      readonly minKey: number;
      readonly maxKey: number;
      readonly minAux: number;
      readonly maxAux: number;
    }) => boolean,
    result: E[],
  ): void {
    if (node.leaf) {
      for (const entry of node.entries) {
        if (predicate(entry)) {
          result.push(entry);
        }
      }
      return;
    }
    for (const child of node.children) {
      if (canVisit(child)) {
        this._readNode(child);
        this._collectIn(child, predicate, canVisit, result);
      }
    }
  }
}
