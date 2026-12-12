import { resolveComparator } from "../core/index.ts";
import type { Comparator } from "../core/index.ts";
import { assertEncodable, BlockIO } from "./codec.ts";
import type { BlockImage } from "./codec.ts";
import { resolveExternalOptions } from "./util.ts";
import type {
  BlockStore,
  BufferTree as BufferTreeContract,
  ExternalOptions,
} from "./types.ts";

const INSERT = 0;
const DELETE = 1;
const QUERY = 2;
const RANGE = 3;

/** A buffered operation; `t` is a global timestamp that orders operations. */
interface Op<K, V> {
  kind: number;
  t: number;
  key: K;
  /** Insert value. */
  value?: V;
  /** Range upper bound. */
  hi?: K;
  /** Query id for point and range queries. */
  qid?: number;
}

/** Location of a buffer: a FIFO linked list of blocks of at most `B` operations. */
interface BufferInfo {
  head: number;
  tail: number;
  count: number;
  /** Operations in the tail block. */
  fill: number;
}

/** Child descriptor stored in the parent's node record. */
interface Kid<K> extends BufferInfo {
  id: number;
  leaf: boolean;
  /** Upper key bound; absent for the last child. */
  hasSep: boolean;
  sep: K | undefined;
  /** Whether some buffer strictly below this child is non-empty. */
  below: boolean;
}

/** An internal node: a chain of blocks holding at most `B` child descriptors each. */
interface NodeRecord<K> {
  id: number;
  chain: number[];
  /** 0 when the children are leaves. */
  level: number;
  kids: Array<Kid<K>>;
  /** Set when `kids` changed since the record was loaded (it must be written back). */
  dirty?: boolean;
}

interface Collector<K, V> {
  pending: number;
  range: boolean;
  value: V | undefined;
  entries: Array<[K, V]>;
  resolve: (value: never) => void;
  reject: (error: unknown) => void;
}

interface LeftmostRequest<K, V> {
  /** Entries to remove from the front (0 = peek). */
  limit: number;
  taken: Array<[K, V]>;
  peeked: [K, V] | undefined;
}

const NODE = "N";
const LEAF = "L";
const BUFFER = "U";

function emptyBuffer(): BufferInfo {
  return { head: -1, tail: -1, count: 0, fill: 0 };
}

/**
 * Buffer tree (Arge) whose nodes, leaves, and buffers all live in a
 * {@link BlockStore}. Internal nodes have up to `f = max(4, floor(M / B))`
 * children and a buffer of pending operations stored as a linked list of
 * blocks; leaves are single blocks of at most `B` sorted entries. Each child
 * descriptor in a parent's record carries the child's buffer location, so
 * appending to a child's buffer costs `O(1 + ops / B)` transfers without
 * reading the child.
 *
 * Updates and queries are timestamped and appended to the root buffer (one
 * in-memory block, then disk). When a buffer holds more than `M` operations
 * it is emptied: read in chunks of `M`, partitioned among the children, and
 * appended to their buffers; children that overflow are emptied in turn. At
 * the leaf level a chunk is applied to the leaves it touches, oldest first
 * per key, so same-key operations take effect in issue order and every query
 * sees exactly the updates issued before it. An emptying of `X` operations
 * costs `O(X / B + f)` transfers, so each operation pays `O(1 / B)` per level
 * and `O((1 / B) log_{M/B}(n / B))` amortized overall.
 *
 * `query` and `rangeQuery` enqueue the query and return a promise that
 * resolves when the query reaches the leaves. Queries issued in one
 * synchronous batch share a single automatic `flush()` scheduled as a
 * microtask (if nothing else empties their buffers first); awaiting each
 * query before issuing the next forces one flush per query.
 *
 * Memory: the root's staging block, one chunk of `M` operations, the touched
 * leaves, and one node record per level of the current emptying path, i.e.
 * `O(M)` elements. Emptied leaves and nodes are freed; when the leaf and node
 * blocks exceed `8 * ceil(n / B) + 8` the tree is flushed and rebuilt from its
 * leaves in `O(n / B)` transfers, keeping space `O(n / B)` plus the buffers.
 *
 * Keys and values must be encodable (see `codec.ts`); results are structural
 * copies.
 */
export class BufferTree<K, V = K> implements BufferTreeContract<K, V> {
  readonly compare: Comparator<K>;
  private readonly _io: BlockIO;
  private readonly _blockSize: number;
  private readonly _fanout: number;
  private readonly _capacity: number;
  private _rootId: number;
  private _rootBuffer: BufferInfo = emptyBuffer();
  private _staging: Array<Op<K, V>> = [];
  private _size = 0;
  private _leafCount = 0;
  private _blocks = 0;
  /** Blocks currently holding buffered operations (excluded from the space trigger). */
  private _bufferBlocks = 0;
  private _nextTime = 0;
  private _nextQuery = 0;
  /** Operations (of every kind, counting range copies) held in buffers. */
  private _buffered = 0;
  private _probe: { key: K } | undefined;
  private readonly _collectors = new Map<number, Collector<K, V>>();
  private _flushScheduled = false;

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
    this._io = new BlockIO(resolved.store);
    this._blockSize = resolved.store.blockSize;
    // A fan-out of at least 4 keeps both halves of a split at two or more
    // children, so the height stays logarithmic when M / B is 2 or 3.
    this._fanout = Math.max(4, Math.floor(resolved.store.memorySize / resolved.store.blockSize));
    this._capacity = resolved.store.memorySize;
    this._rootId = this._allocate();
    this._writeNode({ id: this._rootId, chain: [this._rootId], level: 0, kids: [] });
  }

  /** Number of live keys. Flushes first, because buffered updates may be no-ops. */
  get size(): number {
    this.flush();
    return this._size;
  }

  /** O((1 / B) log_{M/B}(n / B)) amortized transfers: buffers an insertion (replacing an equal key). */
  insert(key: K, value: V): void {
    this._checkKey(key, "key");
    assertEncodable(value, "value");
    this._enqueue({ kind: INSERT, t: this._nextTime++, key, value });
  }

  /** O((1 / B) log_{M/B}(n / B)) amortized transfers: buffers a deletion. Deleting an absent key is a no-op. */
  delete(key: K): void {
    this._checkKey(key, "key");
    this._enqueue({ kind: DELETE, t: this._nextTime++, key });
  }

  /**
   * O((1 / B) log_{M/B}(n / B)) amortized transfers, batched: buffers the
   * lookup and resolves with the value as of this call once the query reaches
   * its leaf.
   */
  query(key: K): Promise<V | undefined> {
    this._checkKey(key, "key");
    return this._enqueueQuery({ kind: QUERY, t: this._nextTime++, key }, false) as Promise<V | undefined>;
  }

  /**
   * O((1 / B) log_{M/B}(n / B) + k / B) amortized transfers, batched: buffers
   * the range lookup and resolves with the entries in `[lo, hi]` as of this
   * call, in ascending key order.
   */
  rangeQuery(lo: K, hi: K): Promise<Array<[K, V]>> {
    this._checkKey(lo, "lo");
    this._checkKey(hi, "hi");
    if (this.compare(lo, hi) > 0) {
      return Promise.resolve([]);
    }
    return this._enqueueQuery({ kind: RANGE, t: this._nextTime++, key: lo, hi }, true) as Promise<Array<[K, V]>>;
  }

  /**
   * Empties every non-empty buffer and applies all pending operations in
   * issue order, resolving every pending query. Costs `O(X / B + f)` per
   * non-empty buffer of `X` operations, at most `O(n / B)` overall.
   */
  flush(): void {
    if (this._buffered === 0) {
      return;
    }
    this._emptyRoot("all", undefined);
    this._afterEmptying();
  }

  /**
   * O(h * M / B) transfers worst case, amortized over the elements a priority
   * queue extracts: empties the buffers on the leftmost root-to-leaf path and
   * returns the smallest entry, or `undefined` when the tree is empty.
   */
  minimum(): [K, V] | undefined {
    const request: LeftmostRequest<K, V> = { limit: 0, taken: [], peeked: undefined };
    // A leftmost subtree emptied by buffered deletions is removed; retry on the next one.
    while (request.peeked === undefined && (this._size > 0 || this._buffered > 0)) {
      this._leftmost(request);
    }
    return request.peeked;
  }

  /** Like {@link minimum}, but removes and returns the smallest entry. */
  takeMinimum(): [K, V] | undefined {
    return this._takeSmallest(1)[0];
  }

  /**
   * Validates the buffers (FIFO timestamps, newer than every descendant
   * buffer, correctly routed), flushes, then checks ordering, occupancy,
   * separators, uniform depth, the size counter, and that every allocated
   * block is reachable. Block inspections use the store's non-counting
   * `peek` when available, so only the flush itself is counted.
   */
  validate(): true | string {
    try {
      const bufferError = this._checkBuffers();
      if (bufferError !== undefined) {
        return bufferError;
      }
      this.flush();
      return this._checkTree();
    } catch (error) {
      if (error instanceof TypeError) {
        return error.message;
      }
      throw error;
    }
  }

  // -------------------------------------------------------------------------
  // Internal API for ExternalPriorityQueue.
  // -------------------------------------------------------------------------

  /** Number of applied live entries (excludes operations still buffered). */
  get _appliedSize(): number {
    return this._size;
  }

  /** Operations still held in buffers. */
  get _bufferedCount(): number {
    return this._buffered;
  }

  /** Smallest applied entry, read with uncounted inspections (for `validate`). */
  _peekMinimum(): [K, V] | undefined {
    let record = this._loadNode(this._rootId, true);
    while (record.kids.length > 0) {
      const kid = record.kids[0] as Kid<K>;
      if (kid.leaf) {
        return this._readLeaf(kid.id, true)[0];
      }
      record = this._loadNode(kid.id, true);
    }
    return undefined;
  }

  /**
   * Removes up to `limit` of the smallest entries, emptying the leftmost path
   * as often as needed. Amortized `O((1 / B) log_{M/B}(n / B))` transfers per
   * returned entry when `limit = Θ(M)`.
   */
  _takeSmallest(limit: number): Array<[K, V]> {
    const taken: Array<[K, V]> = [];
    while (taken.length < limit && (this._size > 0 || this._buffered > 0)) {
      const request: LeftmostRequest<K, V> = { limit: limit - taken.length, taken: [], peeked: undefined };
      this._leftmost(request);
      for (const entry of request.taken) {
        taken.push(entry);
      }
    }
    return taken;
  }

  // -------------------------------------------------------------------------
  // Buffering.
  // -------------------------------------------------------------------------

  private _checkKey(key: K, name: string): void {
    assertEncodable(key, name);
    if (this._probe === undefined) {
      this.compare(key, key);
      this._probe = { key };
    } else {
      this.compare(key, this._probe.key);
    }
  }

  private _enqueue(op: Op<K, V>): void {
    this._staging.push(op);
    this._buffered++;
    if (this._staging.length >= this._blockSize) {
      this._appendOps(this._rootBuffer, this._staging);
      this._staging = [];
    }
    if (this._rootBuffer.count >= this._capacity) {
      this._emptyRoot("capacity", undefined);
      this._afterEmptying();
    }
  }

  private _enqueueQuery(op: Op<K, V>, range: boolean): Promise<unknown> {
    const qid = this._nextQuery++;
    op.qid = qid;
    const promise = new Promise<unknown>((resolve, reject) => {
      this._collectors.set(qid, {
        pending: 1,
        range,
        value: undefined,
        entries: [],
        resolve: resolve as (value: never) => void,
        reject,
      });
    });
    this._enqueue(op);
    if (this._collectors.has(qid) && !this._flushScheduled) {
      this._flushScheduled = true;
      queueMicrotask(() => {
        this._flushScheduled = false;
        if (this._collectors.size === 0) {
          return;
        }
        try {
          this.flush();
        } catch (error) {
          for (const collector of this._collectors.values()) {
            collector.reject(error);
          }
          this._collectors.clear();
        }
      });
    }
    return promise;
  }

  private _afterEmptying(): void {
    if (this._blocks - this._bufferBlocks > 8 * Math.ceil(this._size / this._blockSize) + 8) {
      if (this._buffered > 0) {
        this._emptyRoot("all", undefined);
      }
      this._rebuild();
    }
  }

  // -------------------------------------------------------------------------
  // Block-level helpers.
  // -------------------------------------------------------------------------

  private _allocate(): number {
    this._blocks++;
    return this._io.allocate();
  }

  private _release(id: number): void {
    this._blocks--;
    this._io.free(id);
  }

  private _encodeOp(op: Op<K, V>): unknown[] {
    switch (op.kind) {
      case INSERT:
        return [INSERT, op.t, op.key, op.value];
      case DELETE:
        return [DELETE, op.t, op.key];
      case QUERY:
        return [QUERY, op.t, op.key, op.qid];
      default:
        return [RANGE, op.t, op.key, op.hi, op.qid];
    }
  }

  private _decodeOp(block: number, item: unknown): Op<K, V> {
    if (!Array.isArray(item) || !Number.isInteger(item[0]) || !Number.isInteger(item[1])) {
      throw new TypeError(`invalid block payload in block ${block}: malformed operation`);
    }
    const kind = item[0] as number;
    const expected = kind === INSERT ? 4 : kind === DELETE ? 3 : kind === QUERY ? 4 : kind === RANGE ? 5 : -1;
    if (item.length !== expected) {
      throw new TypeError(`invalid block payload in block ${block}: malformed operation`);
    }
    const op: Op<K, V> = { kind, t: item[1] as number, key: item[2] as K };
    if (kind === INSERT) {
      op.value = item[3] as V;
    } else if (kind === QUERY) {
      op.qid = item[3] as number;
    } else if (kind === RANGE) {
      op.hi = item[3] as K;
      op.qid = item[4] as number;
    }
    return op;
  }

  private _readBlock(id: number, tag: string, peek: boolean): BlockImage {
    const image = peek ? this._io.peek(id) : this._io.read(id);
    if (image.tag !== tag) {
      throw new TypeError(`invalid block payload in block ${id}: expected a ${tag === NODE ? "node" : tag === LEAF ? "leaf" : "buffer"} block`);
    }
    return image;
  }

  private _readLeaf(id: number, peek = false): Array<[K, V]> {
    const image = this._readBlock(id, LEAF, peek);
    for (const item of image.items) {
      if (!Array.isArray(item) || item.length !== 2) {
        throw new TypeError(`invalid block payload in block ${id}: malformed leaf entry`);
      }
    }
    return image.items as Array<[K, V]>;
  }

  private _writeLeaf(id: number, entries: Array<[K, V]>): void {
    this._io.write(id, LEAF, -1, null, entries);
  }

  private _loadNode(id: number, peek = false): NodeRecord<K> {
    const chain: number[] = [];
    const kids: Array<Kid<K>> = [];
    let level = -1;
    let block = id;
    while (block >= 0) {
      if (chain.length > 0 && chain.includes(block)) {
        throw new TypeError(`invalid block payload in block ${block}: node chain loops`);
      }
      const image = this._readBlock(block, NODE, peek);
      if (chain.length === 0) {
        if (!Number.isInteger(image.meta) || (image.meta as number) < 0) {
          throw new TypeError(`invalid block payload in block ${block}: malformed node level`);
        }
        level = image.meta as number;
      }
      chain.push(block);
      for (const item of image.items) {
        kids.push(this._decodeKid(block, item));
      }
      block = image.next;
    }
    return { id, chain, level, kids };
  }

  private _decodeKid(block: number, item: unknown): Kid<K> {
    if (
      !Array.isArray(item) ||
      item.length !== 8 ||
      !Number.isInteger(item[0]) ||
      !(item[1] === 0 || (Array.isArray(item[1]) && item[1].length === 1)) ||
      !item.slice(2, 6).every((value) => Number.isInteger(value)) ||
      (item[6] !== 0 && item[6] !== 1) ||
      (item[7] !== 0 && item[7] !== 1)
    ) {
      throw new TypeError(`invalid block payload in block ${block}: malformed child descriptor`);
    }
    const hasSep = item[1] !== 0;
    return {
      id: item[0] as number,
      hasSep,
      sep: hasSep ? ((item[1] as unknown[])[0] as K) : undefined,
      head: item[2] as number,
      tail: item[3] as number,
      count: item[4] as number,
      fill: item[5] as number,
      leaf: item[6] === 1,
      below: item[7] === 1,
    };
  }

  /** Writes a node record, growing or shrinking its block chain to `ceil(kids / B)` blocks. */
  private _writeNode(record: NodeRecord<K>): void {
    const items = record.kids.map((kid, index) => [
      kid.id,
      index === record.kids.length - 1 || !kid.hasSep ? 0 : [kid.sep],
      kid.head,
      kid.tail,
      kid.count,
      kid.fill,
      kid.leaf ? 1 : 0,
      kid.below ? 1 : 0,
    ]);
    const blocks = Math.max(1, Math.ceil(items.length / this._blockSize));
    while (record.chain.length < blocks) {
      record.chain.push(this._allocate());
    }
    while (record.chain.length > blocks) {
      this._release(record.chain.pop() as number);
    }
    for (let index = 0; index < blocks; index++) {
      this._io.write(
        record.chain[index] as number,
        NODE,
        index + 1 < blocks ? (record.chain[index + 1] as number) : -1,
        index === 0 ? record.level : null,
        items.slice(index * this._blockSize, (index + 1) * this._blockSize),
      );
    }
  }

  private _freeNode(record: NodeRecord<K>): void {
    for (const block of record.chain) {
      this._release(block);
    }
    record.chain = [];
  }

  /** Appends operations to a FIFO buffer: `O(1 + ops / B)` transfers. */
  private _appendOps(buffer: BufferInfo, ops: Array<Op<K, V>>): void {
    if (ops.length === 0) {
      return;
    }
    const encoded = ops.map((op) => this._encodeOp(op));
    let position = 0;
    let firstNew = -1;
    const remainingAfterTail = (): number => encoded.length - position;
    if (buffer.tail >= 0) {
      const image = this._readBlock(buffer.tail, BUFFER, false);
      const items = image.items.slice();
      const room = this._blockSize - items.length;
      const take = Math.min(room, encoded.length);
      for (let index = 0; index < take; index++) {
        items.push(encoded[index]);
      }
      position = take;
      if (remainingAfterTail() > 0) {
        firstNew = this._allocate();
        this._bufferBlocks++;
      }
      this._io.write(buffer.tail, BUFFER, firstNew, null, items);
      buffer.fill = items.length;
    }
    if (remainingAfterTail() > 0) {
      const blocks = Math.ceil(remainingAfterTail() / this._blockSize);
      const ids: number[] = [];
      for (let index = 0; index < blocks; index++) {
        if (index === 0 && firstNew >= 0) {
          ids.push(firstNew);
        } else {
          ids.push(this._allocate());
          this._bufferBlocks++;
        }
      }
      for (let index = 0; index < blocks; index++) {
        const items = encoded.slice(position, position + this._blockSize);
        position += items.length;
        this._io.write(ids[index] as number, BUFFER, index + 1 < blocks ? (ids[index + 1] as number) : -1, null, items);
        buffer.fill = items.length;
      }
      if (buffer.head < 0) {
        buffer.head = ids[0] as number;
      }
      buffer.tail = ids[ids.length - 1] as number;
    }
    buffer.count += ops.length;
  }

  /**
   * Reads a buffer oldest-first in chunks of about `M` operations, freeing
   * each block once read; `extra` (already in memory and newest) ends the
   * last chunk. The buffer is left empty.
   */
  private *_drain(buffer: BufferInfo, extra: Array<Op<K, V>>): Generator<Array<Op<K, V>>> {
    let block = buffer.head;
    let chunk: Array<Op<K, V>> = [];
    buffer.head = -1;
    buffer.tail = -1;
    buffer.count = 0;
    buffer.fill = 0;
    while (block >= 0) {
      const image = this._readBlock(block, BUFFER, false);
      for (const item of image.items) {
        chunk.push(this._decodeOp(block, item));
      }
      this._release(block);
      this._bufferBlocks--;
      block = image.next;
      if (chunk.length >= this._capacity) {
        yield chunk;
        chunk = [];
      }
    }
    for (const op of extra) {
      chunk.push(op);
    }
    if (chunk.length > 0) {
      yield chunk;
    }
  }

  // -------------------------------------------------------------------------
  // Buffer emptying.
  // -------------------------------------------------------------------------

  /** Index of the child whose key interval `(sep[i-1], sep[i]]` holds `key`. */
  private _route(kids: Array<Kid<K>>, key: K): number {
    let low = 0;
    let high = kids.length - 1;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (this.compare(key, (kids[middle] as Kid<K>).sep as K) > 0) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }
    return low;
  }

  private _emptyRoot(mode: "capacity" | "all" | "leftmost", request: LeftmostRequest<K, V> | undefined): void {
    let record = this._loadNode(this._rootId);
    const staging = this._staging;
    this._staging = [];
    const rootBufferBefore = this._rootBuffer.count + staging.length;
    this._emptyNode(record, this._rootBuffer, staging, mode, request);
    let rootChanged = rootBufferBefore > 0;
    for (;;) {
      if (record.kids.length > this._fanout) {
        const pieces = this._splitNode(record, false, undefined);
        const id = this._allocate();
        record = { id, chain: [id], level: record.level + 1, kids: pieces, dirty: true };
        this._rootId = id;
        continue;
      }
      if (record.level > 0 && record.kids.length === 1 && this._rootBuffer.count === 0) {
        const child = record.kids[0] as Kid<K>;
        this._freeNode(record);
        this._rootId = child.id;
        this._rootBuffer = { head: child.head, tail: child.tail, count: child.count, fill: child.fill };
        record = this._loadNode(child.id);
        rootChanged = true;
        continue;
      }
      if (record.level > 0 && record.kids.length === 0) {
        record.level = 0;
        record.dirty = true;
      }
      break;
    }
    if (rootChanged || record.dirty === true) {
      this._writeNode(record);
    }
  }

  /**
   * Empties `buffer` (the buffer of `record`) into the children. `capacity`
   * mode then empties children holding more than `M` operations, `all` mode
   * every child with a non-empty buffer, and `leftmost` mode additionally the
   * leftmost child, serving `request` at the leaf level. `record` is updated
   * in memory; the caller writes or splits it.
   */
  private _emptyNode(
    record: NodeRecord<K>,
    buffer: BufferInfo,
    extra: Array<Op<K, V>>,
    mode: "capacity" | "all" | "leftmost",
    request: LeftmostRequest<K, V> | undefined,
  ): void {
    for (const chunk of this._drain(buffer, extra)) {
      if (record.level === 0) {
        this._applyToLeaves(record, chunk);
        continue;
      }
      this._distribute(record, chunk);
      for (let index = 0; index < record.kids.length; ) {
        const kid = record.kids[index] as Kid<K>;
        index += kid.count > this._capacity ? this._emptyChild(record, index, "capacity", undefined) : 1;
      }
    }
    if (record.level === 0) {
      if (mode === "leftmost" && request !== undefined) {
        this._serveLeftmost(record, request);
      }
      return;
    }
    if (mode === "all") {
      for (let index = 0; index < record.kids.length; ) {
        const kid = record.kids[index] as Kid<K>;
        index += kid.count > 0 || kid.below ? this._emptyChild(record, index, "all", undefined) : 1;
      }
    } else if (mode === "leftmost" && record.kids.length > 0) {
      this._emptyChild(record, 0, "leftmost", request);
    }
  }

  /** Empties child `index` and splices its replacement descriptors in; returns their count. */
  private _emptyChild(
    record: NodeRecord<K>,
    index: number,
    mode: "capacity" | "all" | "leftmost",
    request: LeftmostRequest<K, V> | undefined,
  ): number {
    const kid = record.kids[index] as Kid<K>;
    const child = this._loadNode(kid.id);
    const buffer: BufferInfo = { head: kid.head, tail: kid.tail, count: kid.count, fill: kid.fill };
    this._emptyNode(child, buffer, [], mode, request);
    const replacement = this._splitNode(child, kid.hasSep, kid.sep);
    this._replaceKid(record, index, replacement);
    return replacement.length;
  }

  private _replaceKid(record: NodeRecord<K>, index: number, replacement: Array<Kid<K>>): void {
    const old = record.kids[index] as Kid<K>;
    const only = replacement[0];
    if (
      replacement.length === 1 &&
      only !== undefined &&
      only.id === old.id &&
      only.hasSep === old.hasSep &&
      only.sep === old.sep &&
      only.below === old.below &&
      only.count === old.count &&
      only.head === old.head &&
      only.tail === old.tail &&
      only.fill === old.fill
    ) {
      return;
    }
    record.dirty = true;
    const wasLast = index === record.kids.length - 1;
    record.kids.splice(index, 1, ...replacement);
    if (replacement.length === 0 && wasLast && record.kids.length > 0) {
      const last = record.kids[record.kids.length - 1] as Kid<K>;
      last.hasSep = false;
      last.sep = undefined;
    }
  }

  /**
   * Writes `record` (its buffer is empty), splitting it into pieces of at most
   * `f` children; frees it when it has no children. Returns the descriptors
   * that replace it in its parent.
   */
  private _splitNode(record: NodeRecord<K>, hasSep: boolean, sep: K | undefined): Array<Kid<K>> {
    if (record.kids.length === 0) {
      this._freeNode(record);
      return [];
    }
    if (record.dirty !== true && record.kids.length <= this._fanout) {
      // Unchanged since it was loaded (e.g. a clean node on the leftmost path).
      return [{
        id: record.id,
        leaf: false,
        hasSep,
        sep,
        below: record.kids.some((kid) => !kid.leaf && (kid.count > 0 || kid.below)),
        ...emptyBuffer(),
      }];
    }
    const pieces = Math.ceil(record.kids.length / this._fanout);
    const result: Array<Kid<K>> = [];
    const kids = record.kids;
    let start = 0;
    for (let piece = 0; piece < pieces; piece++) {
      const end = Math.round(((piece + 1) * kids.length) / pieces);
      const slice = kids.slice(start, end);
      start = end;
      const target: NodeRecord<K> =
        piece === 0
          ? { id: record.id, chain: record.chain, level: record.level, kids: slice }
          : { id: -1, chain: [], level: record.level, kids: slice };
      if (piece > 0) {
        target.id = this._allocate();
        target.chain = [target.id];
      }
      this._writeNode(target);
      if (piece === 0) {
        record.chain = target.chain;
      }
      const last = slice[slice.length - 1] as Kid<K>;
      const isFinal = piece === pieces - 1;
      result.push({
        id: target.id,
        leaf: false,
        hasSep: isFinal ? hasSep : true,
        sep: isFinal ? sep : last.sep,
        below: slice.some((kid) => !kid.leaf && (kid.count > 0 || kid.below)),
        ...emptyBuffer(),
      });
    }
    return result;
  }

  /** Partitions a chunk among the children and appends each part to its child's buffer. */
  private _distribute(record: NodeRecord<K>, chunk: Array<Op<K, V>>): void {
    if (record.kids.length === 0) {
      // Every child was emptied by deletions while this buffer still held
      // operations: start a fresh, empty child one level down.
      const id = this._allocate();
      this._writeNode({ id, chain: [id], level: record.level - 1, kids: [] });
      record.kids.push({ id, leaf: false, hasSep: false, sep: undefined, below: false, ...emptyBuffer() });
      record.dirty = true;
    }
    const parts = new Map<number, Array<Op<K, V>>>();
    const add = (index: number, op: Op<K, V>): void => {
      let part = parts.get(index);
      if (part === undefined) {
        part = [];
        parts.set(index, part);
      }
      part.push(op);
    };
    for (const op of chunk) {
      if (op.kind === RANGE) {
        const first = this._route(record.kids, op.key);
        const last = this._route(record.kids, op.hi as K);
        const copies = last - first + 1;
        this._buffered += copies - 1;
        (this._collectors.get(op.qid as number) as Collector<K, V>).pending += copies - 1;
        for (let index = first; index <= last; index++) {
          add(index, op);
        }
      } else {
        add(this._route(record.kids, op.key), op);
      }
    }
    for (const [index, part] of parts) {
      this._appendOps(record.kids[index] as Kid<K>, part);
    }
    record.dirty = true;
  }

  /** Applies a chunk to the leaves of a level-0 node, splitting and freeing leaves as needed. */
  private _applyToLeaves(record: NodeRecord<K>, chunk: Array<Op<K, V>>): void {
    if (record.kids.length === 0) {
      record.kids.push({ id: -1, leaf: true, hasSep: false, sep: undefined, below: false, ...emptyBuffer() });
    }
    const groups = new Map<number, Array<Op<K, V>>>();
    const add = (index: number, op: Op<K, V>): void => {
      let group = groups.get(index);
      if (group === undefined) {
        group = [];
        groups.set(index, group);
      }
      group.push(op);
    };
    for (const op of chunk) {
      if (op.kind === RANGE) {
        const first = this._route(record.kids, op.key);
        const last = this._route(record.kids, op.hi as K);
        const copies = last - first + 1;
        this._buffered += copies - 1;
        (this._collectors.get(op.qid as number) as Collector<K, V>).pending += copies - 1;
        for (let index = first; index <= last; index++) {
          add(index, op);
        }
      } else {
        add(this._route(record.kids, op.key), op);
      }
    }
    const touched = [...groups.keys()].sort((a, b) => b - a);
    for (const index of touched) {
      const kid = record.kids[index] as Kid<K>;
      const ops = groups.get(index) as Array<Op<K, V>>;
      const before = kid.id >= 0 ? this._readLeaf(kid.id) : [];
      const after = this._applyGroup(before, ops);
      this._size += after.length - before.length;
      this._buffered -= ops.length;
      this._replaceKid(record, index, this._storeLeaf(kid, after));
    }
    if (record.kids.length === 1 && (record.kids[0] as Kid<K>).id < 0) {
      record.kids.length = 0;
    }
  }

  /** Writes a leaf's new entries as one or more leaves of at most `B`; returns their descriptors. */
  private _storeLeaf(kid: Kid<K>, entries: Array<[K, V]>): Array<Kid<K>> {
    if (entries.length === 0) {
      if (kid.id >= 0) {
        this._release(kid.id);
        this._leafCount--;
      }
      return [];
    }
    const pieces = Math.ceil(entries.length / this._blockSize);
    const result: Array<Kid<K>> = [];
    let start = 0;
    for (let piece = 0; piece < pieces; piece++) {
      const end = Math.round(((piece + 1) * entries.length) / pieces);
      const slice = entries.slice(start, end);
      start = end;
      let id: number;
      if (piece === 0 && kid.id >= 0) {
        id = kid.id;
      } else {
        id = this._allocate();
        this._leafCount++;
      }
      this._writeLeaf(id, slice);
      const isFinal = piece === pieces - 1;
      result.push({
        id,
        leaf: true,
        hasSep: isFinal ? kid.hasSep : true,
        sep: isFinal ? kid.sep : (slice[slice.length - 1] as [K, V])[0],
        below: false,
        ...emptyBuffer(),
      });
    }
    return result;
  }

  /**
   * Applies time-ordered operations to one leaf's sorted entries. Updates are
   * grouped by key (stable, so each group stays in issue order) and the last
   * update of a group decides the key's fate; queries read the state as of
   * their timestamp.
   */
  private _applyGroup(entries: Array<[K, V]>, ops: Array<Op<K, V>>): Array<[K, V]> {
    const compare = this.compare;
    const updates = ops.filter((op) => op.kind === INSERT || op.kind === DELETE);
    updates.sort((a, b) => compare(a.key, b.key) || a.t - b.t);
    const groups: Array<{ key: K; ops: Array<Op<K, V>> }> = [];
    for (const op of updates) {
      const group = groups[groups.length - 1];
      if (group !== undefined && compare(group.key, op.key) === 0) {
        group.ops.push(op);
      } else {
        groups.push({ key: op.key, ops: [op] });
      }
    }

    const stateAt = (group: { ops: Array<Op<K, V>> } | undefined, base: [K, V] | undefined, time: number): V | undefined => {
      let state = base === undefined ? undefined : base[1];
      if (group !== undefined) {
        for (const op of group.ops) {
          if (op.t > time) {
            break;
          }
          state = op.kind === INSERT ? op.value : undefined;
        }
      }
      return state;
    };
    const findIn = <T>(list: T[], key: K, keyOf: (item: T) => K): number => {
      let low = 0;
      let high = list.length;
      while (low < high) {
        const middle = (low + high) >> 1;
        if (compare(keyOf(list[middle] as T), key) < 0) {
          low = middle + 1;
        } else {
          high = middle;
        }
      }
      return low;
    };

    for (const op of ops) {
      if (op.kind === QUERY) {
        const g = findIn(groups, op.key, (group) => group.key);
        const group = g < groups.length && compare((groups[g] as { key: K }).key, op.key) === 0 ? groups[g] : undefined;
        const e = findIn(entries, op.key, (entry) => entry[0]);
        const base = e < entries.length && compare((entries[e] as [K, V])[0], op.key) === 0 ? entries[e] : undefined;
        const value = stateAt(group, base, op.t);
        this._deliver(op.qid as number, (collector) => {
          collector.value = value;
        });
      } else if (op.kind === RANGE) {
        const hi = op.hi as K;
        let g = findIn(groups, op.key, (group) => group.key);
        let e = findIn(entries, op.key, (entry) => entry[0]);
        const found: Array<[K, V]> = [];
        for (;;) {
          const groupKey = g < groups.length ? (groups[g] as { key: K }).key : undefined;
          const entryKey = e < entries.length ? (entries[e] as [K, V])[0] : undefined;
          const groupIn = g < groups.length && compare(groupKey as K, hi) <= 0;
          const entryIn = e < entries.length && compare(entryKey as K, hi) <= 0;
          if (!groupIn && !entryIn) {
            break;
          }
          let order: number;
          if (!groupIn) {
            order = 1;
          } else if (!entryIn) {
            order = -1;
          } else {
            order = compare(groupKey as K, entryKey as K);
          }
          const key = order <= 0 ? (groupKey as K) : (entryKey as K);
          const group = order <= 0 ? groups[g] : undefined;
          const base = order >= 0 ? entries[e] : undefined;
          const value = stateAt(group, base, op.t);
          if (value !== undefined) {
            found.push([key, value]);
          }
          if (order <= 0) {
            g++;
          }
          if (order >= 0) {
            e++;
          }
        }
        this._deliver(op.qid as number, (collector) => {
          for (const entry of found) {
            collector.entries.push(entry);
          }
        });
      }
    }

    if (groups.length === 0) {
      return entries;
    }
    const result: Array<[K, V]> = [];
    let e = 0;
    for (const group of groups) {
      while (e < entries.length && compare((entries[e] as [K, V])[0], group.key) < 0) {
        result.push(entries[e] as [K, V]);
        e++;
      }
      if (e < entries.length && compare((entries[e] as [K, V])[0], group.key) === 0) {
        e++;
      }
      const last = group.ops[group.ops.length - 1] as Op<K, V>;
      if (last.kind === INSERT) {
        result.push([group.key, last.value as V]);
      }
    }
    while (e < entries.length) {
      result.push(entries[e] as [K, V]);
      e++;
    }
    return result;
  }

  private _deliver(qid: number, update: (collector: Collector<K, V>) => void): void {
    const collector = this._collectors.get(qid);
    if (collector === undefined) {
      return;
    }
    update(collector);
    collector.pending--;
    if (collector.pending === 0) {
      this._collectors.delete(qid);
      if (collector.range) {
        collector.entries.sort((a, b) => this.compare(a[0], b[0]));
        collector.resolve(collector.entries as never);
      } else {
        collector.resolve(collector.value as never);
      }
    }
  }

  // -------------------------------------------------------------------------
  // Leftmost path (minimum / priority queue).
  // -------------------------------------------------------------------------

  private _leftmost(request: LeftmostRequest<K, V>): void {
    this._emptyRoot("leftmost", request);
    this._afterEmptying();
  }

  private _serveLeftmost(record: NodeRecord<K>, request: LeftmostRequest<K, V>): void {
    if (request.limit === 0) {
      if (record.kids.length > 0) {
        request.peeked = this._readLeaf((record.kids[0] as Kid<K>).id)[0];
      }
      return;
    }
    while (record.kids.length > 0 && request.taken.length < request.limit) {
      const kid = record.kids[0] as Kid<K>;
      const entries = this._readLeaf(kid.id);
      const need = request.limit - request.taken.length;
      if (entries.length <= need) {
        for (const entry of entries) {
          request.taken.push(entry);
        }
        this._size -= entries.length;
        this._release(kid.id);
        this._leafCount--;
        this._replaceKid(record, 0, []);
      } else {
        for (const entry of entries.splice(0, need)) {
          request.taken.push(entry);
        }
        this._size -= need;
        this._writeLeaf(kid.id, entries);
      }
    }
  }

  // -------------------------------------------------------------------------
  // Global rebuild.
  // -------------------------------------------------------------------------

  /** O(n / B) transfers: rewrites the (flushed) tree with full leaves and full nodes. */
  private _rebuild(): void {
    const levels: Array<Array<Kid<K>>> = [];
    let pending: Array<[K, V]> = [];
    const pushKid = (level: number, kid: Kid<K>): void => {
      const items = levels[level] ?? (levels[level] = []);
      if (items.length === this._fanout) {
        const id = this._allocate();
        this._writeNode({ id, chain: [id], level, kids: items });
        levels[level] = [];
        pushKid(level + 1, { id, leaf: false, hasSep: true, sep: (items[items.length - 1] as Kid<K>).sep, below: false, ...emptyBuffer() });
      }
      (levels[level] as Array<Kid<K>>).push(kid);
    };
    const emitLeaf = (entries: Array<[K, V]>): void => {
      const id = this._allocate();
      this._leafCount++;
      this._writeLeaf(id, entries);
      pushKid(0, { id, leaf: true, hasSep: true, sep: (entries[entries.length - 1] as [K, V])[0], below: false, ...emptyBuffer() });
    };
    const drain = (id: number): void => {
      const record = this._loadNode(id);
      for (const kid of record.kids) {
        if (kid.leaf) {
          for (const entry of this._readLeaf(kid.id)) {
            pending.push(entry);
            if (pending.length === this._blockSize) {
              emitLeaf(pending);
              pending = [];
            }
          }
          this._release(kid.id);
          this._leafCount--;
        } else {
          drain(kid.id);
        }
      }
      this._freeNode(record);
    };
    drain(this._rootId);
    if (pending.length > 0) {
      emitLeaf(pending);
    }
    let level = 0;
    for (;;) {
      const items = levels[level] ?? [];
      if (level >= levels.length - 1) {
        const id = this._allocate();
        this._rootId = id;
        this._rootBuffer = emptyBuffer();
        this._writeNode({ id, chain: [id], level, kids: items });
        return;
      }
      if (items.length > 0) {
        const id = this._allocate();
        this._writeNode({ id, chain: [id], level, kids: items });
        pushKid(level + 1, { id, leaf: false, hasSep: true, sep: (items[items.length - 1] as Kid<K>).sep, below: false, ...emptyBuffer() });
      }
      level++;
    }
  }

  // -------------------------------------------------------------------------
  // Validation.
  // -------------------------------------------------------------------------

  /** Checks buffer structure and timestamp order without counting transfers. */
  private _checkBuffers(): string | undefined {
    const visit = (
      record: NodeRecord<K>,
      buffer: BufferInfo,
      staged: Array<Op<K, V>>,
      lower: { key: K } | undefined,
      upper: { key: K } | undefined,
      newerThan: number,
    ): string | undefined => {
      const times: number[] = [];
      let block = buffer.head;
      let count = 0;
      let lastBlock = -1;
      let lastFill = 0;
      const seen = new Set<number>();
      while (block >= 0) {
        if (seen.has(block)) {
          return "a buffer chain loops";
        }
        seen.add(block);
        const image = this._readBlock(block, BUFFER, true);
        if (image.items.length === 0) {
          return "a buffer block is empty";
        }
        for (const item of image.items) {
          const op = this._decodeOp(block, item);
          times.push(op.t);
          const message = this._checkRouting(op, lower, upper);
          if (message !== undefined) {
            return message;
          }
        }
        count += image.items.length;
        lastBlock = block;
        lastFill = image.items.length;
        block = image.next;
      }
      if (count !== buffer.count || lastBlock !== buffer.tail || (count > 0 && lastFill !== buffer.fill)) {
        return "a buffer descriptor does not match its blocks";
      }
      for (const op of staged) {
        times.push(op.t);
      }
      for (let index = 0; index < times.length; index++) {
        if ((index > 0 && (times[index] as number) <= (times[index - 1] as number)) || (times[index] as number) >= newerThan) {
          return "a buffer is out of order";
        }
      }
      const oldest = times.length > 0 ? Math.min(newerThan, times[0] as number) : newerThan;
      let previous = lower;
      for (let index = 0; index < record.kids.length; index++) {
        const kid = record.kids[index] as Kid<K>;
        const bound = index === record.kids.length - 1 ? upper : { key: kid.sep as K };
        if (!kid.leaf) {
          const childRecord = this._loadNode(kid.id, true);
          if (!kid.below && childRecord.kids.some((grandchild) => !grandchild.leaf && (grandchild.count > 0 || grandchild.below))) {
            return "a child hides a non-empty buffer below it";
          }
          const message = visit(childRecord, kid, [], previous, bound, oldest);
          if (message !== undefined) {
            return message;
          }
        } else if (kid.count !== 0 || kid.head !== -1) {
          return "a leaf has a buffer";
        }
        previous = bound;
      }
      return undefined;
    };
    return visit(this._loadNode(this._rootId, true), this._rootBuffer, this._staging, undefined, undefined, Number.POSITIVE_INFINITY);
  }

  private _checkRouting(op: Op<K, V>, lower: { key: K } | undefined, upper: { key: K } | undefined): string | undefined {
    const low = op.key;
    const high = op.kind === RANGE ? (op.hi as K) : op.key;
    if (lower !== undefined && this.compare(high, lower.key) <= 0) {
      return "a buffered operation is routed outside its node";
    }
    if (upper !== undefined && this.compare(low, upper.key) > 0) {
      return "a buffered operation is routed outside its node";
    }
    return undefined;
  }

  /** Checks a flushed tree without counting transfers. */
  private _checkTree(): true | string {
    const seen = new Set<number>();
    let counted = 0;
    let leaves = 0;
    let previous: { key: K } | undefined;
    let leafDepth = -1;
    const visit = (id: number, depth: number, lower: { key: K } | undefined, upper: { key: K } | undefined, isRoot: boolean, expectedLevel: number): string | undefined => {
      const record = this._loadNode(id, true);
      for (const block of record.chain) {
        if (seen.has(block)) {
          return `block ${block} is referenced twice`;
        }
        seen.add(block);
      }
      if (expectedLevel >= 0 && record.level !== expectedLevel) {
        return "node levels are inconsistent";
      }
      if (record.chain.length !== Math.max(1, Math.ceil(record.kids.length / this._blockSize))) {
        return "a node record spans the wrong number of blocks";
      }
      if (!isRoot && record.kids.length === 0) {
        return "an underfull internal node has no children";
      }
      if (record.kids.length > this._fanout) {
        return "an internal node exceeds the fan-out";
      }
      let low = lower;
      for (let index = 0; index < record.kids.length; index++) {
        const kid = record.kids[index] as Kid<K>;
        const last = index === record.kids.length - 1;
        if (last === kid.hasSep) {
          return "separator count does not match the child count";
        }
        if (kid.count !== 0 || kid.head !== -1 || kid.tail !== -1 || kid.below) {
          return "a buffer is not empty after flushing";
        }
        if (kid.leaf !== (record.level === 0)) {
          return "node levels are inconsistent";
        }
        const high = last ? upper : { key: kid.sep as K };
        if (!last && low !== undefined && this.compare(kid.sep as K, low.key) <= 0) {
          return "separators are out of order";
        }
        if (!last && upper !== undefined && this.compare(kid.sep as K, upper.key) > 0) {
          return "separators are out of order";
        }
        if (kid.leaf) {
          if (seen.has(kid.id)) {
            return `block ${kid.id} is referenced twice`;
          }
          seen.add(kid.id);
          leaves++;
          if (leafDepth < 0) {
            leafDepth = depth + 1;
          } else if (leafDepth !== depth + 1) {
            return "leaves are not all at the same depth";
          }
          const entries = this._readLeaf(kid.id, true);
          if (entries.length === 0) {
            return "an underfull leaf has no entries";
          }
          for (const [key, value] of entries) {
            if (key === undefined || value === undefined) {
              return "a stored key or value is undefined";
            }
            if (previous !== undefined && this.compare(previous.key, key) >= 0) {
              return "leaf entries are not strictly ordered";
            }
            if ((low !== undefined && this.compare(key, low.key) <= 0) || (high !== undefined && this.compare(key, high.key) > 0)) {
              return "a separator does not bound its child";
            }
            previous = { key };
            counted++;
          }
        } else {
          const message = visit(kid.id, depth + 1, low, high, false, record.level - 1);
          if (message !== undefined) {
            return message;
          }
        }
        low = high;
      }
      return undefined;
    };
    const message = visit(this._rootId, 0, undefined, undefined, true, -1);
    if (message !== undefined) {
      return message;
    }
    if (counted !== this._size) {
      return `size is ${this._size} but ${counted} entries are stored`;
    }
    if (leaves !== this._leafCount) {
      return `leaf count is ${this._leafCount} but ${leaves} leaves are reachable`;
    }
    if (seen.size !== this._blocks) {
      return `${this._blocks} blocks are allocated but ${seen.size} are reachable`;
    }
    return true;
  }
}
