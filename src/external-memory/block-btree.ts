import { BlockIO } from "./codec.ts";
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

/** Subtree summary kept by a parent for each child, so pruning needs no child read. */
export interface BlockSummary {
  readonly minKey: number;
  readonly maxKey: number;
  readonly minAux: number;
  readonly maxAux: number;
}

/** Converts entries to and from block items. `decode` throws `TypeError` on malformed items. */
export interface BlockEntryCodec<E extends BlockTreeEntry> {
  encode(entry: E): unknown[];
  decode(item: unknown): E;
}

interface Kid extends BlockSummary {
  id: number;
  /** Upper key bound for this child; `null` for the last child. */
  sep: number | null;
  minKey: number;
  maxKey: number;
  minAux: number;
  maxAux: number;
  count: number;
  leaf: boolean;
}

const LEAF = "BL";
const NODE = "BI";
const CONTINUATION = "BC";

/** Child descriptors of one internal node plus the blocks that hold them. */
type KidList = Kid[] & { chain?: number[] };

const EMPTY_SUMMARY = {
  minKey: Number.POSITIVE_INFINITY,
  maxKey: Number.NEGATIVE_INFINITY,
  minAux: Number.POSITIVE_INFINITY,
  maxAux: Number.NEGATIVE_INFINITY,
};

/**
 * External augmented B-tree whose nodes live in a {@link BlockStore}. A leaf is
 * one block of at most `B` entries ordered by `(key, seq)`; an
 * internal node holds at most `f = max(4, B)` child descriptors (one block when
 * `B >= 4`), each carrying the child's block id, upper separator, entry count,
 * and subtree bounds on `key` and `aux`.
 * Because the bounds live in the parent, a query decides which children to
 * visit without reading them. Only the root descriptor is kept in memory.
 *
 * Insert and delete read and write one root-to-leaf path: `O(log_B n)`
 * transfers. Deletions free emptied blocks; when the block count exceeds
 * `8 * ceil(n / B) + 8` the tree is rebuilt from its leaves in `O(n / B)`
 * transfers (amortized `O(1 / B)` per deletion), keeping space `O(n / B)` and
 * height `O(log_B n)`.
 *
 * The tree is used by {@link ExternalIntervalTree} (where `key = lo` and
 * `aux = hi`) and {@link ExternalPrioritySearchTree} (where `key = x` and
 * `aux = y`). It is not exported from the package.
 */
export class BlockBTree<E extends BlockTreeEntry> {
  private readonly _io: BlockIO;
  private readonly _compare: (left: E, right: E) => number;
  private readonly _codec: BlockEntryCodec<E>;
  private readonly _validateEntry: ((entry: E) => string | undefined) | undefined;
  private readonly _maxEntries: number;
  private readonly _maxChildren: number;
  private _root: Kid | null = null;
  private _blocks = 0;

  constructor(
    store: BlockStore,
    compare: (left: E, right: E) => number,
    codec: BlockEntryCodec<E>,
    validateEntry?: (entry: E) => string | undefined,
  ) {
    this._io = new BlockIO(store);
    this._compare = compare;
    this._codec = codec;
    this._validateEntry = validateEntry;
    this._maxEntries = store.blockSize;
    // A fan-out of at least 4 keeps every split half at two or more children,
    // so the height stays logarithmic even when B is 2 or 3 (a node then spans
    // ceil(4 / B) blocks).
    this._maxChildren = Math.max(4, store.blockSize);
  }

  /** O(1): number of stored entries. */
  get size(): number {
    return this._root === null ? 0 : this._root.count;
  }

  /** O(log_B n) transfers: inserts one entry at a leaf and splits upward. */
  insert(entry: E): void {
    if (this._root === null) {
      const id = this._allocate();
      this._writeLeaf(id, [entry]);
      this._root = { id, sep: null, leaf: true, ...summarizeEntries([entry]) };
      return;
    }
    const path: Array<{ id: number; kids: Kid[]; index: number }> = [];
    let current = this._root;
    while (!current.leaf) {
      const kids = this._readNode(current.id, false);
      const index = route(kids, entry.key);
      path.push({ id: current.id, kids, index });
      current = kids[index] as Kid;
    }
    const entries = this._readLeaf(current.id, false);
    entries.splice(this._leafPosition(entries, entry), 0, entry);
    let replacement = this._storeLeaf(current.id, entries, current.sep);
    for (let level = path.length - 1; level >= 0; level--) {
      const frame = path[level] as { id: number; kids: Kid[]; index: number };
      frame.kids.splice(frame.index, 1, ...replacement);
      const parent = path[level - 1];
      const sep = parent === undefined ? null : (parent.kids[parent.index] as Kid).sep;
      replacement = this._storeNode(frame.id, frame.kids, sep, (frame.kids as KidList).chain);
    }
    this._setRoot(replacement);
  }

  /**
   * O(log_B n + blocks holding `key`) transfers: removes the earliest entry
   * with the given key for which `match` returns true.
   */
  deleteFirst(key: number, match: (entry: E) => boolean): E | undefined {
    if (this._root === null || key < this._root.minKey || key > this._root.maxKey) {
      return undefined;
    }
    const result = this._deleteIn(this._root, key, match);
    if (result === undefined) {
      return undefined;
    }
    const root = this._root;
    if (root.count === 0) {
      this._release(root.id);
      this._root = null;
    } else {
      this._collapseRoot();
      this._maybeRebuild();
    }
    return result;
  }

  /**
   * O(blocks visited) transfers: visits, left to right, the children whose
   * summary `canVisit` accepts and collects the entries `predicate` accepts.
   */
  collect(
    predicate: (entry: E) => boolean,
    canVisit: (summary: BlockSummary) => boolean,
  ): E[] {
    const result: E[] = [];
    if (this._root !== null && canVisit(this._root)) {
      this._collectIn(this._root, predicate, canVisit, result);
    }
    return result;
  }

  /**
   * O(n / B) block inspections, none of them counted when the store has
   * `peek`: checks block payloads, ordering, occupancy, separators, cached
   * summaries, uniform depth, and entry validity.
   */
  validate(): true | string {
    if (this._root === null) {
      return this._blocks === 0 ? true : `${this._blocks} blocks are allocated but the tree is empty`;
    }
    const seen = new Set<number>();
    let leafDepth = -1;
    let counted = 0;
    const visit = (kid: Kid, depth: number, lower: number, upper: number, isRoot: boolean): string | undefined => {
      if (seen.has(kid.id)) {
        return `block ${kid.id} is referenced twice`;
      }
      seen.add(kid.id);
      if (kid.leaf) {
        if (leafDepth < 0) {
          leafDepth = depth;
        } else if (leafDepth !== depth) {
          return "leaves are not all at the same depth";
        }
        const entries = this._readLeaf(kid.id, true);
        if (!isRoot && entries.length === 0) {
          return "an underfull leaf has no entries";
        }
        for (let index = 0; index < entries.length; index++) {
          const entry = entries[index] as E;
          if (!Number.isFinite(entry.key)) {
            return "a stored key is not finite";
          }
          if (!Number.isFinite(entry.aux)) {
            return "a stored measure is not finite";
          }
          if (index > 0 && this._compare(entries[index - 1] as E, entry) >= 0) {
            return "leaf entries are not strictly ordered";
          }
          if (entry.key < lower || entry.key > upper) {
            return "a separator does not bound its child";
          }
          const message = this._validateEntry?.(entry);
          if (message !== undefined) {
            return message;
          }
        }
        counted += entries.length;
        return summaryError(kid, summarizeEntries(entries));
      }
      const kids = this._readNode(kid.id, true);
      for (const block of (kids.chain ?? []).slice(1)) {
        if (seen.has(block)) {
          return `block ${block} is referenced twice`;
        }
        seen.add(block);
      }
      if ((kids.chain ?? []).length !== Math.max(1, Math.ceil(kids.length / this._io.blockSize))) {
        return "a node spans the wrong number of blocks";
      }
      if (kids.length > this._maxChildren) {
        return "an internal node exceeds the fan-out";
      }
      if (!isRoot && kids.length === 0) {
        return "an underfull internal node has no children";
      }
      if (isRoot && kids.length < 2) {
        return "the root has fewer than two children";
      }
      let previous = lower;
      for (let index = 0; index < kids.length; index++) {
        const child = kids[index] as Kid;
        const last = index === kids.length - 1;
        if (last !== (child.sep === null)) {
          return "separator count does not match the child count";
        }
        const bound = child.sep === null ? upper : child.sep;
        if (!Number.isFinite(bound) && child.sep !== null) {
          return "a separator is not finite";
        }
        if (bound < previous || bound > upper) {
          return "separators are out of order";
        }
        const message = visit(child, depth + 1, previous, bound, false);
        if (message !== undefined) {
          return message;
        }
        previous = bound;
      }
      return summaryError(kid, summarizeKids(kids));
    };
    try {
      const message = visit(this._root, 0, Number.NEGATIVE_INFINITY, Number.POSITIVE_INFINITY, true);
      if (message !== undefined) {
        return message;
      }
    } catch (error) {
      if (error instanceof TypeError) {
        return error.message;
      }
      throw error;
    }
    if (counted !== this._root.count) {
      return `size is ${this._root.count} but ${counted} entries are stored`;
    }
    if (seen.size !== this._blocks) {
      return `${this._blocks} blocks are allocated but ${seen.size} are reachable`;
    }
    return true;
  }

  private _allocate(): number {
    this._blocks++;
    return this._io.allocate();
  }

  private _release(id: number): void {
    this._blocks--;
    this._io.free(id);
  }

  private _readLeaf(id: number, peek: boolean): E[] {
    const image = peek ? this._io.peek(id) : this._io.read(id);
    if (image.tag !== LEAF) {
      throw new TypeError(`invalid block payload in block ${id}: expected a leaf`);
    }
    return image.items.map((item) => this._codec.decode(item));
  }

  private _writeLeaf(id: number, entries: E[]): void {
    this._io.write(id, LEAF, -1, null, entries.map((entry) => this._codec.encode(entry)));
  }

  /** Reads an internal node (head block plus continuation blocks listed in its metadata). */
  private _readNode(id: number, peek: boolean): KidList {
    const image = peek ? this._io.peek(id) : this._io.read(id);
    if (image.tag !== NODE) {
      throw new TypeError(`invalid block payload in block ${id}: expected an internal node`);
    }
    const continuation = image.meta;
    if (!Array.isArray(continuation) || !continuation.every((block) => Number.isInteger(block))) {
      throw new TypeError(`invalid block payload in block ${id}: malformed node chain`);
    }
    const kids: KidList = image.items.map((item) => decodeKid(id, item));
    for (const block of continuation as number[]) {
      const part = peek ? this._io.peek(block) : this._io.read(block);
      if (part.tag !== CONTINUATION) {
        throw new TypeError(`invalid block payload in block ${block}: expected a node continuation`);
      }
      for (const item of part.items) {
        kids.push(decodeKid(block, item));
      }
    }
    kids.chain = [id, ...(continuation as number[])];
    return kids;
  }

  /** Writes an internal node over `ceil(kids / B)` blocks, reusing `chain` (head first). */
  private _writeNode(id: number, kids: Kid[], chain: number[] = [id]): void {
    const items = kids.map((kid, index) => [
      kid.id,
      index === kids.length - 1 ? null : kid.sep,
      kid.minKey,
      kid.maxKey,
      kid.minAux,
      kid.maxAux,
      kid.count,
      kid.leaf ? 1 : 0,
    ]);
    const B = this._io.blockSize;
    const blocks = Math.max(1, Math.ceil(items.length / B));
    const ids = chain.slice();
    while (ids.length < blocks) {
      ids.push(this._allocate());
    }
    while (ids.length > blocks) {
      this._release(ids.pop() as number);
    }
    this._io.write(id, NODE, -1, ids.slice(1), items.slice(0, B));
    for (let index = 1; index < blocks; index++) {
      this._io.write(ids[index] as number, CONTINUATION, -1, null, items.slice(index * B, (index + 1) * B));
    }
  }

  /** Frees every block of an internal node. */
  private _releaseNode(kids: KidList, id: number): void {
    for (const block of kids.chain ?? [id]) {
      this._release(block);
    }
  }

  /** Writes a leaf, splitting it in halves when it exceeds `B`; returns its descriptors. */
  private _storeLeaf(id: number, entries: E[], sep: number | null): Kid[] {
    if (entries.length <= this._maxEntries) {
      this._writeLeaf(id, entries);
      return [{ id, sep, leaf: true, ...summarizeEntries(entries) }];
    }
    const middle = Math.ceil(entries.length / 2);
    const left = entries.slice(0, middle);
    const right = entries.slice(middle);
    const rightId = this._allocate();
    this._writeLeaf(id, left);
    this._writeLeaf(rightId, right);
    return [
      { id, sep: (left[left.length - 1] as E).key, leaf: true, ...summarizeEntries(left) },
      { id: rightId, sep, leaf: true, ...summarizeEntries(right) },
    ];
  }

  /** Writes an internal node, splitting it in halves when it exceeds the fan-out. */
  private _storeNode(id: number, kids: Kid[], sep: number | null, chain?: number[]): Kid[] {
    if (kids.length <= this._maxChildren) {
      this._writeNode(id, kids, chain);
      return [{ id, sep, leaf: false, ...summarizeKids(kids) }];
    }
    const middle = Math.ceil(kids.length / 2);
    const left = kids.slice(0, middle);
    const right = kids.slice(middle);
    const boundary = (left[left.length - 1] as Kid).sep as number;
    const rightId = this._allocate();
    this._writeNode(id, left, chain);
    this._writeNode(rightId, right);
    return [
      { id, sep: boundary, leaf: false, ...summarizeKids(left) },
      { id: rightId, sep, leaf: false, ...summarizeKids(right) },
    ];
  }

  private _setRoot(replacement: Kid[]): void {
    let kids = replacement;
    while (kids.length > 1) {
      kids = this._storeNode(this._allocate(), kids, null);
    }
    this._root = { ...(kids[0] as Kid), sep: null };
  }

  private _collapseRoot(): void {
    while (this._root !== null && !this._root.leaf) {
      const kids = this._readNode(this._root.id, false);
      if (kids.length !== 1) {
        return;
      }
      this._releaseNode(kids, this._root.id);
      this._root = { ...(kids[0] as Kid), sep: null };
    }
  }

  private _deleteIn(kid: Kid, key: number, match: (entry: E) => boolean): E | undefined {
    if (kid.leaf) {
      const entries = this._readLeaf(kid.id, false);
      let low = 0;
      let high = entries.length;
      while (low < high) {
        const middle = (low + high) >> 1;
        if ((entries[middle] as E).key < key) {
          low = middle + 1;
        } else {
          high = middle;
        }
      }
      for (let index = low; index < entries.length; index++) {
        const entry = entries[index] as E;
        if (entry.key !== key) {
          break;
        }
        if (!match(entry)) {
          continue;
        }
        entries.splice(index, 1);
        if (entries.length > 0) {
          this._writeLeaf(kid.id, entries);
        }
        Object.assign(kid, summarizeEntries(entries));
        return entry;
      }
      return undefined;
    }
    const kids = this._readNode(kid.id, false);
    for (let index = 0; index < kids.length; index++) {
      const child = kids[index] as Kid;
      if (child.count === 0 || key < child.minKey || key > child.maxKey) {
        continue;
      }
      const result = this._deleteIn(child, key, match);
      if (result === undefined) {
        continue;
      }
      if (child.count === 0) {
        this._release(child.id);
        kids.splice(index, 1);
        if (index === kids.length && kids.length > 0) {
          (kids[kids.length - 1] as Kid).sep = null;
        }
      }
      if (kids.length > 0) {
        this._writeNode(kid.id, kids, kids.chain);
      } else {
        // The caller frees the head block; free the continuation blocks here.
        for (const block of (kids.chain ?? []).slice(1)) {
          this._release(block);
        }
      }
      Object.assign(kid, summarizeKids(kids));
      return result;
    }
    return undefined;
  }

  private _collectIn(
    kid: Kid,
    predicate: (entry: E) => boolean,
    canVisit: (summary: BlockSummary) => boolean,
    result: E[],
  ): void {
    if (kid.leaf) {
      for (const entry of this._readLeaf(kid.id, false)) {
        if (predicate(entry)) {
          result.push(entry);
        }
      }
      return;
    }
    for (const child of this._readNode(kid.id, false)) {
      if (canVisit(child)) {
        this._collectIn(child, predicate, canVisit, result);
      }
    }
  }

  private _maybeRebuild(): void {
    const root = this._root;
    if (root === null || this._blocks <= 8 * Math.ceil(root.count / this._maxEntries) + 8) {
      return;
    }
    const levels: Kid[][] = [];
    let pending: E[] = [];
    const pushKid = (level: number, kid: Kid): void => {
      const items = levels[level] ?? (levels[level] = []);
      if (items.length === this._maxChildren) {
        const id = this._allocate();
        this._writeNode(id, items);
        levels[level] = [];
        pushKid(level + 1, { id, sep: (items[items.length - 1] as Kid).sep, leaf: false, ...summarizeKids(items) });
      }
      (levels[level] as Kid[]).push(kid);
    };
    const emitLeaf = (entries: E[]): void => {
      const id = this._allocate();
      this._writeLeaf(id, entries);
      pushKid(0, { id, sep: (entries[entries.length - 1] as E).key, leaf: true, ...summarizeEntries(entries) });
    };
    const drain = (kid: Kid): void => {
      if (kid.leaf) {
        for (const entry of this._readLeaf(kid.id, false)) {
          pending.push(entry);
          if (pending.length === this._maxEntries) {
            emitLeaf(pending);
            pending = [];
          }
        }
        this._release(kid.id);
      } else {
        const kids = this._readNode(kid.id, false);
        for (const child of kids) {
          drain(child);
        }
        this._releaseNode(kids, kid.id);
      }
    };
    drain(root);
    if (pending.length > 0) {
      emitLeaf(pending);
    }
    for (let level = 0; level < levels.length; level++) {
      const items = levels[level] as Kid[];
      if (level === levels.length - 1 && items.length === 1) {
        this._root = { ...(items[0] as Kid), sep: null };
        return;
      }
      if (items.length === 0) {
        continue;
      }
      const id = this._allocate();
      this._writeNode(id, items);
      const kid: Kid = { id, sep: (items[items.length - 1] as Kid).sep, leaf: false, ...summarizeKids(items) };
      if (level === levels.length - 1) {
        this._root = { ...kid, sep: null };
        return;
      }
      pushKid(level + 1, kid);
    }
  }

  /** First position whose entry is not less than `entry`. */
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
}

/** First child whose upper separator is greater than `key`, else the last child. */
function route(kids: Kid[], key: number): number {
  let low = 0;
  let high = kids.length - 1;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (((kids[middle] as Kid).sep as number) <= key) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  return low;
}

function summarizeEntries<E extends BlockTreeEntry>(entries: E[]): BlockSummary & { count: number } {
  const summary = { ...EMPTY_SUMMARY, count: entries.length };
  for (const entry of entries) {
    if (entry.key < summary.minKey) summary.minKey = entry.key;
    if (entry.key > summary.maxKey) summary.maxKey = entry.key;
    if (entry.aux < summary.minAux) summary.minAux = entry.aux;
    if (entry.aux > summary.maxAux) summary.maxAux = entry.aux;
  }
  return summary;
}

function summarizeKids(kids: Kid[]): BlockSummary & { count: number } {
  const summary = { ...EMPTY_SUMMARY, count: 0 };
  for (const kid of kids) {
    if (kid.minKey < summary.minKey) summary.minKey = kid.minKey;
    if (kid.maxKey > summary.maxKey) summary.maxKey = kid.maxKey;
    if (kid.minAux < summary.minAux) summary.minAux = kid.minAux;
    if (kid.maxAux > summary.maxAux) summary.maxAux = kid.maxAux;
    summary.count += kid.count;
  }
  return summary;
}

function summaryError(kid: Kid, actual: BlockSummary & { count: number }): string | undefined {
  if (
    kid.minKey !== actual.minKey ||
    kid.maxKey !== actual.maxKey ||
    kid.minAux !== actual.minAux ||
    kid.maxAux !== actual.maxAux ||
    kid.count !== actual.count
  ) {
    return "cached subtree bounds or count are stale";
  }
  return undefined;
}

function decodeKid(block: number, item: unknown): Kid {
  if (
    !Array.isArray(item) ||
    item.length !== 8 ||
    !Number.isInteger(item[0]) ||
    !(item[1] === null || typeof item[1] === "number") ||
    !item.slice(2, 7).every((value) => typeof value === "number") ||
    !Number.isInteger(item[6]) ||
    (item[7] !== 0 && item[7] !== 1)
  ) {
    throw new TypeError(`invalid block payload in block ${block}: malformed child descriptor`);
  }
  return {
    id: item[0] as number,
    sep: item[1] as number | null,
    minKey: item[2] as number,
    maxKey: item[3] as number,
    minAux: item[4] as number,
    maxAux: item[5] as number,
    count: item[6] as number,
    leaf: item[7] === 1,
  };
}
