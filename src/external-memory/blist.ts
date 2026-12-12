import { asKey, compareKeys } from "./pager.ts";
import type { Key, Pager } from "./pager.ts";

/** Describes the entries of one {@link BList}. Keys must be unique. */
export interface ListSpec<E> {
  /** Two-letter tag prefix for the list's blocks. */
  readonly name: string;
  /** Number of components of every key. */
  readonly keyLength: number;
  key(entry: E): Key;
  encode(entry: E): unknown;
  /** Throws TypeError on a malformed item. */
  decode(item: unknown): E;
}

/** `[root, height, count, firstLeaf]`; `root = -1` for an empty list. Embedded in parent records. */
export type ListDesc = [number, number, number, number];

export const EMPTY_LIST: ListDesc = [-1, 0, 0, -1];

/** O(1): checks and copies a list descriptor read from a block. */
export function asListDesc(value: unknown, where: string): ListDesc {
  if (!Array.isArray(value) || value.length !== 4 || !value.every((item) => Number.isInteger(item))) {
    throw new TypeError(`invalid block payload: malformed list descriptor in ${where}`);
  }
  return value.slice() as ListDesc;
}

interface Kid {
  id: number;
  /** Upper bound (inclusive) of the keys in the child's subtree. */
  sep: number[];
}

/**
 * A B+-tree over a {@link Pager} whose root descriptor lives in a parent
 * record rather than in memory, so a structure can own many lists. Leaves hold
 * at most `B` entries (at least `max(1, floor(B/2))` unless the leaf is the
 * root) and are linked left to right; internal nodes hold `F = max(4, B)`
 * children (at least `max(2, floor(F/2))`), spanning `ceil(F/B)` blocks.
 *
 * Insert and remove cost `O(log_B n)` transfers. A scan from the first leaf
 * reports `r` entries in `O(1 + r/B)` transfers; a scan from a key adds the
 * `O(log_B n)` descent. {@link build} writes a list from sorted input in
 * `O(n/B)` transfers, and {@link free} releases it reading only internal nodes.
 */
export class BList<E> {
  readonly spec: ListSpec<E>;
  private readonly _pager: Pager;
  private readonly _B: number;
  private readonly _F: number;
  private readonly _minLeaf: number;
  private readonly _minFan: number;
  private readonly _leafTag: string;
  private readonly _nodeTag: string;

  constructor(pager: Pager, spec: ListSpec<E>) {
    this._pager = pager;
    this.spec = spec;
    this._B = pager.B;
    this._F = Math.max(4, pager.B);
    this._minLeaf = Math.max(1, Math.floor(pager.B / 2));
    this._minFan = Math.max(2, Math.floor(this._F / 2));
    this._leafTag = `${spec.name}L`;
    this._nodeTag = `${spec.name}N`;
  }

  /** O(log_B n): inserts an entry whose key is not present. Returns the new descriptor. */
  insert(desc: ListDesc, entry: E): ListDesc {
    const key = this.spec.key(entry);
    if (desc[0] < 0) {
      const id = this._pager.allocate();
      this._writeLeaf(id, [entry], -1);
      return [id, 0, 1, id];
    }
    const path: Array<{ kids: Kid[]; chain: number[]; index: number }> = [];
    let id = desc[0];
    for (let height = desc[1]; height > 0; height--) {
      const { kids, chain } = this._readNode(id, false);
      let index = route(kids, key);
      if (index < 0) {
        index = kids.length - 1;
        (kids[index] as Kid).sep = key.slice();
      }
      path.push({ kids, chain, index });
      id = (kids[index] as Kid).id;
    }
    const leaf = this._readLeaf(id, false);
    const entries = leaf.entries;
    entries.splice(this._position(entries, key), 0, entry);
    let replacement: Kid[];
    if (entries.length <= this._B) {
      this._writeLeaf(id, entries, leaf.next);
      replacement = [];
    } else {
      const middle = Math.ceil(entries.length / 2);
      const rightId = this._pager.allocate();
      const left = entries.slice(0, middle);
      const right = entries.slice(middle);
      this._writeLeaf(rightId, right, leaf.next);
      this._writeLeaf(id, left, rightId);
      replacement = [
        { id, sep: this.spec.key(left[left.length - 1] as E).slice() },
        { id: rightId, sep: this.spec.key(right[right.length - 1] as E).slice() },
      ];
    }
    for (let level = path.length - 1; level >= 0; level--) {
      const frame = path[level] as { kids: Kid[]; chain: number[]; index: number };
      if (replacement.length === 2) {
        const old = frame.kids[frame.index] as Kid;
        (replacement[1] as Kid).sep = old.sep;
        frame.kids.splice(frame.index, 1, ...replacement);
      }
      replacement = [];
      if (frame.kids.length <= this._F) {
        this._writeNode(frame.chain, frame.kids, desc[1] - level);
      } else {
        const middle = Math.ceil(frame.kids.length / 2);
        const left = frame.kids.slice(0, middle);
        const right = frame.kids.slice(middle);
        const leftChain = this._writeNode(frame.chain, left, desc[1] - level);
        const rightChain = this._writeNode([this._pager.allocate()], right, desc[1] - level);
        replacement = [
          { id: leftChain[0] as number, sep: (left[left.length - 1] as Kid).sep },
          { id: rightChain[0] as number, sep: (right[right.length - 1] as Kid).sep },
        ];
      }
    }
    if (replacement.length === 2) {
      const chain = this._writeNode([this._pager.allocate()], replacement, desc[1] + 1);
      return [chain[0] as number, desc[1] + 1, desc[2] + 1, desc[3]];
    }
    return [desc[0], desc[1], desc[2] + 1, desc[3]];
  }

  /** O(log_B n): removes the entry with exactly `key`; returns it with the new descriptor. */
  remove(desc: ListDesc, key: Key): { desc: ListDesc; removed: E | undefined } {
    if (desc[0] < 0) return { desc, removed: undefined };
    const result = this._removeIn(desc[0], desc[1], key, true);
    if (result.removed === undefined) return { desc, removed: undefined };
    let root = desc[0];
    let height = desc[1];
    const count = desc[2] - 1;
    if (count === 0) {
      this._pager.free(root);
      return { desc: EMPTY_LIST.slice() as ListDesc, removed: result.removed };
    }
    if (height > 0 && result.size === 1) {
      const kids = result.kids as Kid[];
      this._pager.freeChain(result.chain as number[]);
      root = (kids[0] as Kid).id;
      height--;
    }
    return { desc: [root, height, count, desc[3]], removed: result.removed };
  }

  /** O(log_B n): the entry with exactly `key`, if present. */
  find(desc: ListDesc, key: Key): E | undefined {
    let found: E | undefined;
    this.scan(desc, key, (entry) => {
      if (compareKeys(this.spec.key(entry), key) === 0) found = entry;
      return false;
    });
    return found;
  }

  /**
   * Visits entries in key order starting at the first key `>= from` (at the
   * first leaf when `from` is null) until `visit` returns false.
   * `O(1 + r/B)` transfers from the first leaf, plus `O(log_B n)` from a key.
   */
  scan(desc: ListDesc, from: Key | null, visit: (entry: E) => boolean): void {
    if (desc[0] < 0) return;
    let id = desc[3];
    if (from !== null) {
      id = desc[0];
      for (let height = desc[1]; height > 0; height--) {
        const { kids } = this._readNode(id, false);
        const index = route(kids, from);
        if (index < 0) return;
        id = (kids[index] as Kid).id;
      }
    }
    let first = true;
    while (id >= 0) {
      const leaf = this._readLeaf(id, false);
      let start = 0;
      if (first && from !== null) start = this._position(leaf.entries, from);
      first = false;
      for (let index = start; index < leaf.entries.length; index++) {
        if (!visit(leaf.entries[index] as E)) return;
      }
      id = leaf.next;
    }
  }

  /** Iterates every entry in key order, one transfer per leaf. */
  *iterate(desc: ListDesc): Generator<E> {
    let id = desc[0] < 0 ? -1 : desc[3];
    while (id >= 0) {
      const leaf = this._readLeaf(id, false);
      for (const entry of leaf.entries) yield entry;
      id = leaf.next;
    }
  }

  /** Uncounted: the first entry (as a 0- or 1-element array), for validation. */
  peekFirst(desc: ListDesc): E[] {
    if (desc[0] < 0) return [];
    const leaf = this._readLeaf(desc[3], true);
    return leaf.entries.slice(0, 1);
  }

  /** Frees every block, reading only internal nodes (`O(n / (B F))` transfers). */
  free(desc: ListDesc): void {
    if (desc[0] < 0) return;
    const visit = (id: number, height: number): void => {
      if (height === 0) {
        this._pager.free(id);
        return;
      }
      const { kids, chain } = this._readNode(id, false);
      for (const kid of kids) visit(kid.id, height - 1);
      this._pager.freeChain(chain);
    };
    visit(desc[0], desc[1]);
  }

  /** Streams sorted entries into a new list in `O(n/B)` transfers (`O(B log_B n)` memory). */
  builder(): ListBuilder<E> {
    return new ListBuilder(this);
  }

  /** O(n/B): builds a list from entries sorted by key. */
  build(entries: Iterable<E>): ListDesc {
    const builder = this.builder();
    for (const entry of entries) builder.push(entry);
    return builder.finish();
  }

  /**
   * Uncounted inspection: checks ordering, separators, occupancy, uniform
   * depth, the leaf chain, the count, and each entry. Adds every block to
   * `seen`. Returns an error message or undefined.
   */
  validate(desc: ListDesc, seen: Set<number>, check?: (entry: E) => string | undefined): string | undefined {
    if (desc[0] < 0) return desc[2] === 0 ? undefined : "an empty list has a nonzero count";
    const leaves: number[] = [];
    const nexts: number[] = [];
    let counted = 0;
    const claim = (id: number): string | undefined => {
      if (seen.has(id)) return `block ${id} is referenced twice`;
      seen.add(id);
      return undefined;
    };
    const visit = (id: number, height: number, lower: number[] | null, upper: number[] | null, isRoot: boolean): string | undefined => {
      if (height === 0) {
        const problem = claim(id);
        if (problem !== undefined) return problem;
        const leaf = this._readLeaf(id, true);
        if (!isRoot && leaf.entries.length < this._minLeaf) return "a list leaf is underfull";
        if (isRoot && leaf.entries.length === 0) return "a list leaf is underfull (empty root)";
        let previous: Key | null = lower;
        for (const entry of leaf.entries) {
          const key = this.spec.key(entry);
          if (previous !== null && compareKeys(previous, key) >= 0) return "list entries are out of order";
          if (upper !== null && compareKeys(key, upper) > 0) return "a cached list separator does not bound its child";
          const message = check?.(entry);
          if (message !== undefined) return message;
          previous = key;
        }
        counted += leaf.entries.length;
        leaves.push(id);
        nexts.push(leaf.next);
        return undefined;
      }
      const { kids, chain } = this._readNode(id, true);
      for (const block of chain) {
        const problem = claim(block);
        if (problem !== undefined) return problem;
      }
      if (chain.length !== Math.max(1, Math.ceil(kids.length / this._B))) return "a list node spans the wrong number of blocks";
      if (kids.length > this._F) return "a list node exceeds the fan-out";
      if (isRoot ? kids.length < 2 : kids.length < this._minFan) return "a list node is underfull";
      let previous = lower;
      for (const kid of kids) {
        if (previous !== null && compareKeys(previous, kid.sep) >= 0) return "cached list separators are out of order";
        if (upper !== null && compareKeys(kid.sep, upper) > 0) return "a cached list separator exceeds its parent's";
        const message = visit(kid.id, height - 1, previous, kid.sep, false);
        if (message !== undefined) return message;
        previous = kid.sep;
      }
      return undefined;
    };
    const message = visit(desc[0], desc[1], null, null, true);
    if (message !== undefined) return message;
    if (counted !== desc[2]) return `a list holds ${counted} entries but records ${desc[2]}`;
    if (leaves[0] !== desc[3]) return "a list's first-leaf pointer is stale";
    for (let index = 0; index < leaves.length; index++) {
      const expected = index + 1 < leaves.length ? (leaves[index + 1] as number) : -1;
      if (nexts[index] !== expected) return "a list's leaf chain is broken";
    }
    return undefined;
  }

  // -- internals -----------------------------------------------------------

  /** @internal used by {@link ListBuilder}. */
  _writeLeaf(id: number, entries: E[], next: number): void {
    this._pager.write(id, this._leafTag, next, null, entries.map((entry) => this.spec.encode(entry)));
  }

  /** @internal used by {@link ListBuilder}. */
  _writeNode(chain: number[], kids: Kid[], height: number): number[] {
    return this._pager.writeChain(chain, this._nodeTag, height, kids.map((kid) => [kid.id, ...kid.sep]));
  }

  /** @internal */
  get _limits(): { B: number; F: number; pager: Pager } {
    return { B: this._B, F: this._F, pager: this._pager };
  }

  private _readLeaf(id: number, peek: boolean): { entries: E[]; next: number } {
    const image = this._pager.read(id, this._leafTag, peek);
    return { entries: image.items.map((item) => this.spec.decode(item)), next: image.next };
  }

  private _readNode(id: number, peek: boolean): { kids: Kid[]; chain: number[] } {
    const { items, chain } = this._pager.readChain(id, this._nodeTag, peek);
    const length = this.spec.keyLength;
    const kids = items.map((item) => {
      if (!Array.isArray(item) || item.length !== length + 1 || !Number.isInteger(item[0])) {
        throw new TypeError(`invalid block payload in block ${id}: malformed list child`);
      }
      return { id: item[0] as number, sep: asKey(item.slice(1), length, `block ${id}`) };
    });
    return { kids, chain };
  }

  private _position(entries: E[], key: Key): number {
    let low = 0;
    let high = entries.length;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (compareKeys(this.spec.key(entries[middle] as E), key) < 0) low = middle + 1;
      else high = middle;
    }
    return low;
  }

  private _removeIn(
    id: number,
    height: number,
    key: Key,
    isRoot: boolean,
  ): { removed: E | undefined; size: number; entries?: E[]; next?: number; kids?: Kid[]; chain?: number[] } {
    if (height === 0) {
      const leaf = this._readLeaf(id, false);
      const index = this._position(leaf.entries, key);
      const entry = leaf.entries[index];
      if (entry === undefined || compareKeys(this.spec.key(entry), key) !== 0) {
        return { removed: undefined, size: leaf.entries.length };
      }
      leaf.entries.splice(index, 1);
      if (leaf.entries.length >= this._minLeaf || (isRoot && leaf.entries.length > 0)) {
        this._writeLeaf(id, leaf.entries, leaf.next);
      }
      return { removed: entry, size: leaf.entries.length, entries: leaf.entries, next: leaf.next };
    }
    const { kids, chain } = this._readNode(id, false);
    const index = route(kids, key);
    if (index < 0) return { removed: undefined, size: kids.length };
    const child = kids[index] as Kid;
    const result = this._removeIn(child.id, height - 1, key, false);
    if (result.removed === undefined) return { removed: undefined, size: kids.length };
    const minimum = height - 1 === 0 ? this._minLeaf : this._minFan;
    if (result.size < minimum) {
      this._rebalance(kids, index, height - 1, result);
    }
    if (kids.length >= this._minFan || (isRoot && kids.length > 1)) {
      this._writeNode(chain, kids, height);
    }
    return { removed: result.removed, size: kids.length, kids, chain };
  }

  /** Merges or redistributes the underfull child at `index` with an adjacent sibling. */
  private _rebalance(
    kids: Kid[],
    index: number,
    childHeight: number,
    child: { entries?: E[]; next?: number; kids?: Kid[]; chain?: number[] },
  ): void {
    if (kids.length < 2) {
      // Only child of the root: the root collapses (or the list empties) above.
      if (childHeight === 0 && (child.entries as E[]).length > 0) {
        this._writeLeaf((kids[index] as Kid).id, child.entries as E[], child.next as number);
      } else if (childHeight > 0) {
        this._writeNode(child.chain as number[], child.kids as Kid[], childHeight);
      }
      return;
    }
    const sibling = index > 0 ? index - 1 : index + 1;
    const leftIndex = Math.min(index, sibling);
    const rightIndex = leftIndex + 1;
    const leftKid = kids[leftIndex] as Kid;
    const rightKid = kids[rightIndex] as Kid;
    if (childHeight === 0) {
      const mine = { entries: child.entries as E[], next: child.next as number };
      const other = this._readLeaf((kids[sibling] as Kid).id, false);
      const left = leftIndex === index ? mine : other;
      const right = leftIndex === index ? other : mine;
      const total = left.entries.length + right.entries.length;
      if (total <= this._B) {
        this._writeLeaf(leftKid.id, left.entries.concat(right.entries), right.next);
        this._pager.free(rightKid.id);
        leftKid.sep = rightKid.sep;
        kids.splice(rightIndex, 1);
      } else {
        const all = left.entries.concat(right.entries);
        const middle = Math.ceil(all.length / 2);
        const newLeft = all.slice(0, middle);
        this._writeLeaf(leftKid.id, newLeft, rightKid.id);
        this._writeLeaf(rightKid.id, all.slice(middle), right.next);
        leftKid.sep = this.spec.key(newLeft[newLeft.length - 1] as E).slice();
      }
      return;
    }
    const mine = { kids: child.kids as Kid[], chain: child.chain as number[] };
    const other = this._readNode((kids[sibling] as Kid).id, false);
    const left = leftIndex === index ? mine : other;
    const right = leftIndex === index ? other : mine;
    const all = left.kids.concat(right.kids);
    if (all.length <= this._F) {
      this._writeNode(left.chain, all, childHeight);
      this._pager.freeChain(right.chain);
      leftKid.sep = rightKid.sep;
      kids.splice(rightIndex, 1);
    } else {
      const middle = Math.ceil(all.length / 2);
      const newLeft = all.slice(0, middle);
      this._writeNode(left.chain, newLeft, childHeight);
      this._writeNode(right.chain, all.slice(middle), childHeight);
      leftKid.sep = (newLeft[newLeft.length - 1] as Kid).sep;
    }
  }
}

/** First child whose separator is `>= key`, or -1 when the key exceeds every separator. */
function route(kids: Kid[], key: Key): number {
  let low = 0;
  let high = kids.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (compareKeys((kids[middle] as Kid).sep, key) < 0) low = middle + 1;
    else high = middle;
  }
  return low < kids.length ? low : -1;
}

/** Streaming bottom-up builder for a {@link BList}; entries must arrive in key order. */
export class ListBuilder<E> {
  private readonly _list: BList<E>;
  private _buffer: E[] = [];
  private _nextLeaf = -1;
  private _first = -1;
  private _count = 0;
  private readonly _levels: Kid[][] = [];
  private readonly _emitted: boolean[] = [];

  constructor(list: BList<E>) {
    this._list = list;
  }

  get count(): number {
    return this._count;
  }

  push(entry: E): void {
    this._buffer.push(entry);
    this._count++;
    const { B } = this._list._limits;
    if (this._buffer.length === 2 * B) {
      this._emitLeaf(this._buffer.splice(0, B), false);
    }
  }

  finish(): ListDesc {
    const { B, F, pager } = this._list._limits;
    if (this._count === 0) return EMPTY_LIST.slice() as ListDesc;
    const rest = this._buffer;
    this._buffer = [];
    if (rest.length <= B) {
      this._emitLeaf(rest, true);
    } else {
      const middle = Math.ceil(rest.length / 2);
      this._emitLeaf(rest.slice(0, middle), false);
      this._emitLeaf(rest.slice(middle), true);
    }
    for (let level = 1; ; level++) {
      const items = this._levels[level] ?? [];
      const top = this._emitted[level] !== true;
      if (top && items.length === 1) {
        return [(items[0] as Kid).id, level - 1, this._count, this._first];
      }
      if (items.length <= F) {
        const chain = this._list._writeNode([pager.allocate()], items, level);
        if (top) return [chain[0] as number, level, this._count, this._first];
        this._push(level + 1, { id: chain[0] as number, sep: (items[items.length - 1] as Kid).sep }, false);
      } else {
        const parts = Math.ceil(items.length / F);
        const pieces: Kid[][] = [];
        for (let index = 0, start = 0; index < parts; index++) {
          const end = Math.round(((index + 1) * items.length) / parts);
          pieces.push(items.slice(start, end));
          start = end;
        }
        for (const part of pieces) {
          const chain = this._list._writeNode([pager.allocate()], part, level);
          this._push(level + 1, { id: chain[0] as number, sep: (part[part.length - 1] as Kid).sep }, false);
        }
      }
    }
  }

  private _emitLeaf(entries: E[], last: boolean): void {
    const { pager } = this._list._limits;
    const id = this._nextLeaf >= 0 ? this._nextLeaf : pager.allocate();
    const next = last ? -1 : pager.allocate();
    this._nextLeaf = next;
    if (this._first < 0) this._first = id;
    this._list._writeLeaf(id, entries, next);
    this._push(1, { id, sep: this._list.spec.key(entries[entries.length - 1] as E).slice() }, true);
  }

  private _push(level: number, kid: Kid, eager: boolean): void {
    const { F, pager } = this._list._limits;
    const items = this._levels[level] ?? (this._levels[level] = []);
    items.push(kid);
    if (eager && items.length === 2 * F) {
      const part = items.splice(0, F);
      const chain = this._list._writeNode([pager.allocate()], part, level);
      this._emitted[level] = true;
      this._push(level + 1, { id: chain[0] as number, sep: (part[part.length - 1] as Kid).sep }, true);
    }
  }
}
