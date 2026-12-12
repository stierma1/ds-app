import {
  assertDefined,
  resolveComparator,
} from "../core/index.ts";
import type { Comparator } from "../core/index.ts";
import {
  resolveExternalOptions,
} from "./util.ts";
import type {
  BlockStore,
  BufferTree as BufferTreeContract,
  ExternalOptions,
} from "./types.ts";

type Operation<K, V> =
  | { readonly kind: "insert"; readonly key: K; readonly value: V }
  | { readonly kind: "delete"; readonly key: K };

interface BufferNode<K, V> {
  leaf: boolean;
  /** Pending operations at this node, applied in FIFO order. */
  buffer: Operation<K, V>[];
  /** Sorted entries for a leaf. */
  entries: Array<[K, V]>;
  /** Children for an internal node. */
  children: Array<BufferNode<K, V>>;
  /** Upper key bounds; `separators[i]` bounds child `i` and has length `children.length - 1`. */
  separators: K[];
  /** Simulated storage block for this node. */
  block: number;
}

function isExternalOptions(value: unknown): value is ExternalOptions {
  return (
    value !== null &&
    typeof value === "object" &&
    (value as ExternalOptions).store !== undefined
  );
}

/**
 * Buffer tree over a {@link BlockStore}. Each internal node keeps a buffer of
 * up to `M` pending operations and has `floor(M / B)` children; leaves hold at
 * most `B` entries. Insertions and deletions append to the root buffer; a full
 * buffer is pushed one level down, so an operation pays `O(1 / B)` transfers
 * per level and `O((1 / B) log_{M/B}(n / B))` amortized overall.
 *
 * `size`, `query`, `rangeQuery`, and `validate` flush the pending buffers so
 * they observe every buffered operation.
 */
export class BufferTree<K, V = K> implements BufferTreeContract<K, V> {
  readonly compare: Comparator<K>;
  private readonly _store: BlockStore;
  private readonly _maxEntries: number;
  private readonly _maxChildren: number;
  private readonly _bufferCapacity: number;
  private readonly _leafBuffer: number;
  private _root: BufferNode<K, V>;
  private _size = 0;
  private _pendingOperations = 0;

  constructor(compare: Comparator<K>, options: ExternalOptions | BlockStore);
  constructor(options: ExternalOptions & { compare?: Comparator<K> });
  constructor(
    compareOrOptions: Comparator<K> | (ExternalOptions & { compare?: Comparator<K> }),
    options?: ExternalOptions | BlockStore,
  ) {
    const fromOptions = typeof compareOrOptions === "function" ? undefined : compareOrOptions;
    this.compare = resolveComparator(
      typeof compareOrOptions === "function" ? compareOrOptions : fromOptions?.compare,
    );
    const resolved = resolveExternalOptions(fromOptions ?? options);
    this._store = resolved.store;
    this._maxEntries = Math.max(1, resolved.store.blockSize);
    this._maxChildren = Math.max(
      2,
      Math.floor(resolved.store.memorySize / resolved.store.blockSize),
    );
    this._bufferCapacity = Math.max(2, resolved.store.memorySize);
    this._leafBuffer = Math.max(2, this._maxEntries);
    this._root = this._newLeaf();
  }

  /** O(1) after flushing: number of live keys. */
  get size(): number {
    this.flush();
    return this._size;
  }

  /** O(1): queues an insertion; a full root buffer is pushed down immediately. */
  insert(key: K, value: V): void {
    assertDefined(key, "key");
    assertDefined(value, "value");
    this._root.buffer.push({ kind: "insert", key, value });
    this._pendingOperations++;
    this._afterBuffer();
  }

  /** O(1): queues a deletion. Deleting an absent key is a no-op. */
  delete(key: K): void {
    assertDefined(key, "key");
    this._root.buffer.push({ kind: "delete", key });
    this._pendingOperations++;
    this._afterBuffer();
  }

  /**
   * O((1 / B) log_{M/B}(n / B)) amortized: empties the buffers needed to answer
   * the lookup, then searches the leaf level. The result is a promise because a
   * buffered update is applied when its buffer is emptied.
   */
  async query(key: K): Promise<V | undefined> {
    assertDefined(key, "key");
    this.flush();
    return this._lookup(key);
  }

  /**
   * O((1 / B) log_{M/B}(n / B) + k / B) amortized: flushes, then scans the
   * leaves between `lo` and `hi` in ascending key order.
   */
  async rangeQuery(lo: K, hi: K): Promise<Array<[K, V]>> {
    this.flush();
    if (this.compare(lo, hi) > 0) {
      return [];
    }
    const result: Array<[K, V]> = [];
    this._scan(this._root, lo, hi, result);
    return result;
  }

  /** O(n / B) worst case: empties every buffer and applies all pending operations in order. */
  flush(): void {
    if (this._pendingOperations === 0) {
      return;
    }
    this._flushAll(this._root);
    this._normalize();
  }

  /** O(1): the smallest live entry, or `undefined` when the tree is empty. */
  minimum(): [K, V] | undefined {
    this.flush();
    let node = this._root;
    while (!node.leaf) {
      this._readNode(node);
      node = node.children[0] as BufferNode<K, V>;
    }
    this._readNode(node);
    return node.entries[0];
  }

  /**
   * O((1 / B) log_{M/B}(n / B)) amortized: removes and returns the smallest
   * entry. Pending buffers are emptied only if an update is still in flight;
   * once the tree is clean, each extraction walks one root-to-leaf path.
   */
  takeMinimum(): [K, V] | undefined {
    this.flush();
    const path: Array<BufferNode<K, V>> = [];
    let node = this._root;
    while (!node.leaf) {
      this._readNode(node);
      path.push(node);
      node = node.children[0] as BufferNode<K, V>;
    }
    this._readNode(node);
    const entry = node.entries.shift();
    if (entry === undefined) {
      return undefined;
    }
    this._size--;
    this._writeNode(node);
    let child = node;
    while (
      path.length > 0 &&
      (child.leaf ? child.entries.length === 0 : child.children.length === 0)
    ) {
      const parent = path.pop() as BufferNode<K, V>;
      parent.children.shift();
      if (parent.separators.length > 0) {
        parent.separators.shift();
      }
      this._writeNode(parent);
      child = parent;
    }
    this._normalize();
    return entry;
  }

  /** O(n): flushes, then checks ordering, occupancy, buffers, separators, and the size counter. */
  validate(): true | string {
    this.flush();
    let counted = 0;
    let previousKey: K | undefined;
    let hasPrevious = false;

    const visitLeaf = (node: BufferNode<K, V>): string | true => {
      if (node.buffer.length !== 0) {
        return "a leaf buffer is not empty";
      }
      if (node !== this._root && node.entries.length === 0) {
        return "an underfull leaf has no entries";
      }
      if (node.entries.length > this._maxEntries) {
        return "a leaf exceeds the block capacity";
      }
      for (const [key, value] of node.entries) {
        if (key === undefined) {
          return "a stored key is undefined";
        }
        if (value === undefined) {
          return "a stored value is undefined";
        }
        if (hasPrevious && this.compare(previousKey as K, key) >= 0) {
          return "leaf entries are not strictly ordered";
        }
        previousKey = key;
        hasPrevious = true;
        counted++;
      }
      return true;
    };

    const visit = (node: BufferNode<K, V>): string | true => {
      if (node.leaf) {
        return visitLeaf(node);
      }
      if (node.buffer.length !== 0) {
        return "an internal buffer is not empty";
      }
      if (node.children.length === 0) {
        return "an underfull internal node has no children";
      }
      if (node.children.length > this._maxChildren) {
        return "an internal node exceeds the fan-out";
      }
      if (node.separators.length !== node.children.length - 1) {
        return "separator count does not match the child count";
      }
      for (let index = 0; index < node.children.length; index++) {
        const child = node.children[index] as BufferNode<K, V>;
        if (index > 0) {
          const min = this._minKey(child);
          if (min === undefined || this.compare(min, node.separators[index - 1] as K) <= 0) {
            return "a separator does not bound its right child";
          }
        }
        if (index < node.children.length - 1) {
          const max = this._maxKey(child);
          if (max === undefined || this.compare(max, node.separators[index] as K) > 0) {
            return "a separator does not bound its left child";
          }
        }
        const result = visit(child);
        if (result !== true) {
          return result;
        }
      }
      return true;
    };

    const result = visit(this._root);
    if (result !== true) {
      return result;
    }
    if (counted !== this._size) {
      return `size is ${this._size} but ${counted} entries are stored`;
    }
    return true;
  }

  private _afterBuffer(): void {
    if (this._root.buffer.length >= this._bufferCapacity) {
      this._flushNode(this._root);
    }
    this._normalize();
  }

  private _newLeaf(): BufferNode<K, V> {
    return {
      leaf: true,
      buffer: [],
      entries: [],
      children: [],
      separators: [],
      block: this._store.allocate(),
    };
  }

  private _newInternal(
    children: Array<BufferNode<K, V>>,
    separators: K[],
  ): BufferNode<K, V> {
    return {
      leaf: false,
      buffer: [],
      entries: [],
      children,
      separators,
      block: this._store.allocate(),
    };
  }

  private _readNode(node: BufferNode<K, V>): void {
    this._store.read(node.block);
  }

  private _writeNode(node: BufferNode<K, V>): void {
    this._store.write(node.block, new ArrayBuffer(0));
  }

  private _route(node: BufferNode<K, V>, key: K): number {
    let low = 0;
    let high = node.separators.length;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (this.compare(key, node.separators[middle] as K) > 0) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }
    return Math.min(low, node.children.length - 1);
  }

  private _flushNode(node: BufferNode<K, V>): void {
    if (node.leaf) {
      this._applyLeaf(node);
      return;
    }
    if (node.buffer.length === 0) {
      return;
    }
    this._readNode(node);
    const operations = node.buffer;
    node.buffer = [];
    const touched = new Set<number>();
    for (const operation of operations) {
      const index = this._route(node, operation.key);
      const child = node.children[index] as BufferNode<K, V>;
      child.buffer.push(operation);
      if (!touched.has(child.block)) {
        touched.add(child.block);
        this._writeNode(child);
      }
      const capacity = child.leaf ? this._leafBuffer : this._bufferCapacity;
      if (child.buffer.length >= capacity) {
        this._flushNode(child);
        if (this._oversized(child)) {
          this._splitChild(node, index);
        }
      }
    }
    this._writeNode(node);
  }

  private _applyLeaf(node: BufferNode<K, V>): void {
    if (node.buffer.length === 0) {
      return;
    }
    this._readNode(node);
    const applied = node.buffer.length;
    for (const operation of node.buffer) {
      const position = this._lowerBound(node.entries, operation.key);
      const found = position < node.entries.length &&
        this.compare((node.entries[position] as [K, V])[0], operation.key) === 0;
      if (operation.kind === "insert") {
        if (found) {
          (node.entries[position] as [K, V])[1] = operation.value;
        } else {
          node.entries.splice(position, 0, [operation.key, operation.value]);
          this._size++;
        }
      } else if (found) {
        node.entries.splice(position, 1);
        this._size--;
      }
    }
    node.buffer = [];
    this._pendingOperations -= applied;
    this._writeNode(node);
  }

  private _lowerBound(entries: Array<[K, V]>, key: K): number {
    let low = 0;
    let high = entries.length;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (this.compare((entries[middle] as [K, V])[0], key) < 0) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }
    return low;
  }

  private _flushAll(node: BufferNode<K, V>): void {
    this._flushNode(node);
    if (node.leaf) {
      return;
    }
    for (let index = 0; index < node.children.length; ) {
      const child = node.children[index] as BufferNode<K, V>;
      this._flushAll(child);
      if (this._oversized(child)) {
        this._splitChild(node, index);
      } else {
        index++;
      }
    }
    this._removeEmptyChildren(node);
  }

  private _normalize(): void {
    let guard = 0;
    while (guard++ < 1_000_000) {
      if (this._root.leaf) {
        if (!this._oversized(this._root)) {
          return;
        }
        const right = this._splitNode(this._root);
        this._root = this._newInternal(
          [this._root, right.node],
          [right.boundary as K],
        );
        continue;
      }
      if (this._root.children.length === 0) {
        this._root = this._newLeaf();
        continue;
      }
      if (this._root.children.length === 1) {
        this._root = this._root.children[0] as BufferNode<K, V>;
        continue;
      }
      if (this._oversized(this._root)) {
        const right = this._splitNode(this._root);
        this._root = this._newInternal(
          [this._root, right.node],
          [right.boundary as K],
        );
        continue;
      }
      let oversizedChild = -1;
      for (let index = 0; index < this._root.children.length; index++) {
        if (this._oversized(this._root.children[index] as BufferNode<K, V>)) {
          oversizedChild = index;
          break;
        }
      }
      if (oversizedChild < 0) {
        return;
      }
      this._splitChild(this._root, oversizedChild);
    }
    throw new Error("BufferTree normalization did not converge");
  }

  private _oversized(node: BufferNode<K, V>): boolean {
    return node.leaf
      ? node.entries.length > this._maxEntries
      : node.children.length > this._maxChildren;
  }

  private _splitChild(parent: BufferNode<K, V>, index: number): void {
    const child = parent.children[index] as BufferNode<K, V>;
    if (!this._oversized(child)) {
      return;
    }
    const result = this._splitNode(child);
    parent.children.splice(index + 1, 0, result.node);
    parent.separators.splice(index, 0, result.boundary as K);
    this._writeNode(parent);
  }

  private _splitNode(node: BufferNode<K, V>): {
    node: BufferNode<K, V>;
    boundary: K | number;
  } {
    if (node.leaf) {
      const middle = Math.ceil(node.entries.length / 2);
      const rightEntries = node.entries.splice(middle);
      const boundary = (node.entries[node.entries.length - 1] as [K, V])[0];
      this._writeNode(node);
      const right = this._newLeaf();
      right.entries = rightEntries;
      this._writeNode(right);
      return { node: right, boundary };
    }
    const middle = Math.ceil(node.children.length / 2);
    const boundary = node.separators[middle - 1] as K;
    const rightChildren = node.children.splice(middle);
    const rightSeparators = node.separators.splice(middle);
    node.separators.splice(middle - 1, 1);
    this._writeNode(node);
    const right = this._newInternal(rightChildren, rightSeparators);
    this._writeNode(right);
    return { node: right, boundary };
  }

  private _removeEmptyChildren(node: BufferNode<K, V>): void {
    for (let index = node.children.length - 1; index >= 0; index--) {
      const child = node.children[index] as BufferNode<K, V>;
      const empty = child.leaf
        ? child.entries.length === 0
        : child.children.length === 0;
      if (!empty) {
        continue;
      }
      node.children.splice(index, 1);
      if (node.separators.length > 0) {
        node.separators.splice(Math.min(index, node.separators.length - 1), 1);
      }
      this._writeNode(node);
    }
  }

  private _maxKey(node: BufferNode<K, V>): K | undefined {
    let current = node;
    while (!current.leaf) {
      this._readNode(current);
      current = current.children[current.children.length - 1] as BufferNode<K, V>;
    }
    this._readNode(current);
    const last = current.entries[current.entries.length - 1];
    return last === undefined ? undefined : last[0];
  }

  private _minKey(node: BufferNode<K, V>): K | undefined {
    let current = node;
    while (!current.leaf) {
      this._readNode(current);
      current = current.children[0] as BufferNode<K, V>;
    }
    this._readNode(current);
    const first = current.entries[0];
    return first === undefined ? undefined : first[0];
  }

  private _lookup(key: K): V | undefined {
    let node = this._root;
    while (!node.leaf) {
      this._readNode(node);
      node = node.children[this._route(node, key)] as BufferNode<K, V>;
    }
    this._readNode(node);
    const position = this._lowerBound(node.entries, key);
    const entry = node.entries[position];
    if (entry === undefined || this.compare(entry[0], key) !== 0) {
      return undefined;
    }
    return entry[1];
  }

  private _scan(
    node: BufferNode<K, V>,
    lo: K,
    hi: K,
    result: Array<[K, V]>,
  ): void {
    if (node.leaf) {
      this._readNode(node);
      for (const entry of node.entries) {
        if (this.compare(entry[0], lo) < 0) {
          continue;
        }
        if (this.compare(entry[0], hi) > 0) {
          break;
        }
        result.push([entry[0], entry[1]]);
      }
      return;
    }
    this._readNode(node);
    for (let index = 0; index < node.children.length; index++) {
      if (index < node.separators.length) {
        const separator = node.separators[index] as K;
        if (this.compare(separator, lo) < 0) {
          continue;
        }
      }
      if (index > 0) {
        const separator = node.separators[index - 1] as K;
        if (this.compare(separator, hi) >= 0) {
          continue;
        }
      }
      this._scan(
        node.children[index] as BufferNode<K, V>,
        lo,
        hi,
        result,
      );
    }
  }
}
