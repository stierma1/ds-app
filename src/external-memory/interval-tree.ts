import { BList, EMPTY_LIST, asListDesc } from "./blist.ts";
import type { ListDesc, ListSpec } from "./blist.ts";
import { assertEncodable, sameEncoding } from "./codec.ts";
import { Pager, RunWriter, asKey, compareKeys, consumeRun, externalSorted } from "./pager.ts";
import type { Key } from "./pager.ts";
import { EMPTY_UNDERFLOW, Underflow, asUnderflowDesc, compareSlabItems } from "./underflow.ts";
import type { SlabItem, UnderflowDesc } from "./underflow.ts";
import { resolveExternalOptions, validateBounds, validateFinite } from "./util.ts";
import type { BlockStore, ExternalIntervalIndex, ExternalOptions } from "./types.ts";

/** A stored interval: `[lo, hi, seq, value]`. */
type Iv = [number, number, number, unknown];

const NODE = "AN";
const LEAF = "AL";
const KEYS = "AK";
const MULTI = "AM";
const INF: number[] = [Infinity, Infinity, Infinity];

function asInterval(item: unknown, where: string): Iv {
  if (
    !Array.isArray(item) ||
    item.length !== 4 ||
    typeof item[0] !== "number" ||
    typeof item[1] !== "number" ||
    !Number.isInteger(item[2])
  ) {
    throw new TypeError(`invalid block payload: malformed interval in ${where}`);
  }
  return item as Iv;
}

/** Endpoint keys: `[lo, 0, seq]` and `[hi, 2, seq]`; a query point is `[q, 1, 0]`. */
const lkey = (e: Iv): number[] => [e[0], 0, e[2]];
const rkey = (e: Iv): number[] => [e[1], 2, e[2]];

function spec(name: string, key: (e: Iv) => Key, keyLength: number): ListSpec<Iv> {
  return {
    name,
    keyLength,
    key,
    encode: (e) => e,
    decode: (item) => asInterval(item, `a ${name} list`),
  };
}

const LEFT = spec("AF", lkey, 3);
const RIGHT = spec("AR", (e) => [-e[1], -2, -e[2]], 3);
const SLAB = spec("AS", (e) => [e[2]], 1);
const INDEX = spec("AX", (e) => [e[0], e[1], e[2]], 3);

interface Kid {
  id: number;
  /** Exclusive upper boundary of the child's slab (`INF` for the last child). */
  sep: number[];
  weight: number;
  left: ListDesc;
  right: ListDesc;
  /** Small-multislab members covering this slab. */
  uc: number;
  /** Big-multislab members covering this slab. */
  bc: number;
  /** Smallest `lo` in the left list (Infinity when empty): a stab with a smaller point skips the list. */
  minLo: number;
  /** Largest `hi` in the right list (-Infinity when empty). */
  maxHi: number;
}

interface Multi {
  l: number;
  r: number;
  count: number;
  big: boolean;
  list: ListDesc;
}

interface Inner {
  id: number;
  level: number;
  chain: number[];
  kids: Kid[];
  msHead: number;
  uf: UnderflowDesc;
}

interface Frame {
  id: number;
  level: number;
  t: number;
}

interface Leaf {
  chain: number[];
  keysHead: number;
  intervals: Iv[];
}

const cellOf = (l: number, r: number): number => l * 65536 + r;

function routeKids(kids: readonly Kid[], key: Key): number {
  for (let index = 0; index < kids.length - 1; index++) {
    if (compareKeys(key, (kids[index] as Kid).sep) < 0) return index;
  }
  return kids.length - 1;
}

/**
 * External interval tree of Arge and Vitter, stored in a {@link BlockStore}.
 *
 * **Base tree.** A weight-balanced B-tree over the endpoint keys
 * `[lo, 0, seq]` and `[hi, 2, seq]` (a query point `q` is `[q, 1, 0]`, so the
 * closed interval contains `q` exactly when its left key < `q`'s key < its
 * right key, and duplicate endpoints never collide). With branching parameter
 * `a = max(2, floor(sqrt B))` and leaf parameter `k = max(B, 8)`, a
 * level-`l` node is split in two at a child boundary once its weight (number
 * of endpoint keys in its range) exceeds `2 k a^l`; fan-out is therefore at
 * most about `2a + 3 = O(sqrt B)` and the height `O(log_B n)`. Leaves keep
 * their endpoint keys (for median splits) and the intervals lying inside them.
 *
 * **Secondary lists.** An interval is stored at the highest node where its
 * endpoints fall in different slabs `i < j`: in the *left slab list* of `i`
 * (a {@link BList} ordered by left endpoint), the *right slab list* of `j`
 * (ordered by right endpoint, descending), and, when `j >= i + 2`, the
 * *multislab list* `[i+1, j-1]`. Multislab lists with at least `B` members are
 * B+-trees of their own; smaller ones live in the node's {@link Underflow}
 * corner structure (a list returns to it below `B/4` members). Each interval
 * is also kept in a global index ordered by `(lo, hi, seq)` that `delete` uses
 * to find the earliest match.
 *
 * **Stabbing** `q` walks one root-to-leaf path; at each node, in slab `t`, it
 * scans the prefix of the left list of `t` with `lo <= q`, the prefix of the
 * right list of `t` with `hi >= q`, every big multislab list covering `t`
 * (all members qualify) and the underflow structure — `O(1 + k_v / B)` per
 * node, `O(log_B n + k/B)` in total.
 *
 * **Updates.** Insert places the interval (`O(log_B n)`), then adds both
 * endpoint keys along their paths and splits overweight nodes; a split
 * touches only intervals with an endpoint in the split node's range
 * (`O(w/B)` transfers plus a sort of `O(w)` records) and happens once per
 * `Omega(w)` insertions below the node, so insertion is `O(log_B n)`
 * amortized. Delete removes the interval from its lists; endpoint keys stay
 * as dead weight until deletions outnumber the live intervals, when the tree
 * is rebuilt from the index (`O(n log_B n)`, amortized `O(log_B n)` per
 * deletion). Space is `O(n/B)` blocks.
 *
 * Results follow insertion order. Values must be encodable (see `codec.ts`)
 * and come back as structural copies; `delete(lo, hi, value)` matches values
 * by structural equality.
 */
export class ExternalIntervalTree<T> implements ExternalIntervalIndex<T> {
  private readonly _pager: Pager;
  private readonly _B: number;
  private readonly _a: number;
  private readonly _k: number;
  private readonly _left: BList<Iv>;
  private readonly _right: BList<Iv>;
  private readonly _slab: BList<Iv>;
  private readonly _index: BList<Iv>;
  private readonly _underflow: Underflow;
  private _indexDesc: ListDesc = EMPTY_LIST.slice() as ListDesc;
  private _root = -1;
  private _rootLevel = 0;
  private _rootWeight = 0;
  private _live = 0;
  private _dead = 0;
  private _nextSeq = 0;

  constructor(options: ExternalOptions | BlockStore) {
    const store = resolveExternalOptions(options).store;
    this._pager = new Pager(store);
    this._B = store.blockSize;
    this._a = Math.max(2, Math.floor(Math.sqrt(this._B)));
    this._k = Math.max(this._B, 8);
    this._left = new BList(this._pager, LEFT);
    this._right = new BList(this._pager, RIGHT);
    this._slab = new BList(this._pager, SLAB);
    this._index = new BList(this._pager, INDEX);
    this._underflow = new Underflow(this._pager);
  }

  /** O(1): number of stored intervals. */
  get size(): number {
    return this._live;
  }

  /** O(log_B n) amortized: inserts a closed interval and its value. */
  insert(lo: number, hi: number, value: T): void {
    validateBounds(lo, hi);
    assertEncodable(value, "value");
    if (value === undefined) throw new TypeError("value must not be undefined");
    const e: Iv = [lo, hi, this._nextSeq++, value];
    this._indexDesc = this._index.insert(this._indexDesc, e);
    this._live++;
    this._add(e);
  }

  /**
   * O(log_B n) amortized: removes the earliest interval with these endpoints
   * whose value structurally equals `value` (any value when omitted).
   */
  delete(lo: number, hi: number, value?: T): boolean {
    validateBounds(lo, hi);
    let found: Iv | undefined;
    this._index.scan(this._indexDesc, [lo, hi, -Infinity], (e) => {
      if (e[0] !== lo || e[1] !== hi) return false;
      if (value === undefined || sameEncoding(e[3], value)) {
        found = e;
        return false;
      }
      return true;
    });
    if (found === undefined) return false;
    this._indexDesc = this._index.remove(this._indexDesc, INDEX.key(found)).desc;
    this._unplace(found);
    this._live--;
    this._dead++;
    if (this._live === 0) {
      this._freeTree();
      this._dead = 0;
    } else if (this._dead > this._live) {
      this._rebuild();
    }
    return true;
  }

  /** O(log_B n + k/B): values whose closed interval contains `point`, in insertion order. */
  stab(point: number): T[] {
    validateFinite(point, "point");
    const found: Iv[] = [];
    if (this._root < 0) return [];
    const q: number[] = [point, 1, 0];
    let id = this._root;
    for (let level = this._rootLevel; level > 0; level--) {
      const node = this._readInner(id, level, false);
      const t = routeKids(node.kids, q);
      const kid = node.kids[t] as Kid;
      if (kid.minLo <= point) this._left.scan(kid.left, null, (e) => {
        if (e[0] > point) return false;
        found.push(e);
        return true;
      });
      if (kid.maxHi >= point) this._right.scan(kid.right, null, (e) => {
        if (e[1] < point) return false;
        found.push(e);
        return true;
      });
      if (kid.bc > 0) {
        for (const multi of this._readMulti(node.msHead, false).values()) {
          if (multi.big && multi.l <= t && t <= multi.r) {
            for (const e of this._slab.iterate(multi.list)) found.push(e);
          }
        }
      }
      if (kid.uc > 0) {
        this._underflow.query(node.uf, t, (item) => found.push([item[2], item[3], item[4], item[5]]));
      }
      id = kid.id;
    }
    for (const e of this._readLeaf(id, false).intervals) {
      if (e[0] <= point && point <= e[1]) found.push(e);
    }
    found.sort((left, right) => left[2] - right[2]);
    return found.map((e) => e[3] as T);
  }

  /** O(n/B) uncounted inspections: checks every node, list, and counter. */
  validate(): true | string {
    try {
      const message = this._validate();
      return message === undefined ? true : message;
    } catch (error) {
      if (error instanceof TypeError || error instanceof RangeError) return error.message;
      throw error;
    }
  }

  // -- placement -------------------------------------------------------------

  /**
   * O(log_B n) amortized: one descent stores `e` at the highest node that
   * separates its endpoints and adds both endpoint keys (weights and leaf key
   * lists) along their paths; overweight nodes are then split bottom-up.
   */
  private _add(e: Iv): void {
    if (this._root < 0) {
      const keys = this._pager.newChain(KEYS, null, []);
      const chain = this._pager.newChain(LEAF, keys[0], []);
      this._root = chain[0] as number;
      this._rootLevel = 0;
      this._rootWeight = 0;
    }
    const L = lkey(e);
    const R = rkey(e);
    this._rootWeight += 2;
    const paths: Array<{ key: number[]; path: Frame[]; weights: number[]; end: number }> = [];
    const descend = (id: number, level: number, keys: number[][], carry: Iv | null, prefix: Frame[], weights: number[]): void => {
      if (level === 0) {
        const leaf = this._readLeaf(id, false);
        const stored = this._readKeys(leaf.keysHead, false);
        for (const key of keys) {
          let position = 0;
          while (position < stored.keys.length && compareKeys(stored.keys[position] as number[], key) < 0) position++;
          stored.keys.splice(position, 0, key);
        }
        this._pager.writeChain(stored.chain, KEYS, null, stored.keys);
        if (carry !== null) {
          leaf.intervals.push(carry);
          this._writeLeaf(leaf);
        }
        paths.push({ key: keys[0] as number[], path: prefix, weights, end: id });
        return;
      }
      const node = this._readInner(id, level, false);
      let down = carry;
      if (carry !== null) {
        const i = routeKids(node.kids, L);
        const j = routeKids(node.kids, R);
        if (i !== j) {
          const left = node.kids[i] as Kid;
          const right = node.kids[j] as Kid;
          left.left = this._left.insert(left.left, carry);
          right.right = this._right.insert(right.right, carry);
          left.minLo = Math.min(left.minLo, carry[0]);
          right.maxHi = Math.max(right.maxHi, carry[1]);
          if (j >= i + 2) this._multiInsert(node, i + 1, j - 1, carry);
          down = null;
        }
      }
      const groups = new Map<number, number[][]>();
      for (const key of keys) {
        const t = routeKids(node.kids, key);
        (node.kids[t] as Kid).weight++;
        const group = groups.get(t);
        if (group === undefined) groups.set(t, [key]);
        else group.push(key);
      }
      this._writeInner(node);
      for (const [t, group] of groups) {
        const kid = node.kids[t] as Kid;
        descend(kid.id, level - 1, group, down, [...prefix, { id, level, t }], [...weights, kid.weight]);
      }
    };
    descend(this._root, this._rootLevel, [L, R], e, [], [this._rootWeight]);
    let restructured = false;
    for (let index = 0; index < paths.length; index++) {
      let { path, weights, end } = paths[index] as { key: number[]; path: Frame[]; weights: number[]; end: number };
      if (index > 0 && restructured) {
        ({ path, weights, end } = this._pathTo((paths[index] as { key: number[] }).key));
      }
      // Bottom-up over the path (inner nodes, then the leaf); a split leaves ancestors' weights unchanged.
      for (let depth = path.length; depth >= 0; depth--) {
        const level = depth === path.length ? 0 : (path[depth] as Frame).level;
        if ((weights[depth] as number) <= this._threshold(level)) continue;
        const id = depth === path.length ? end : (path[depth] as Frame).id;
        this._split(depth > 0 ? (path[depth - 1] as Frame) : null, { id, level });
        restructured = true;
      }
    }
  }

  /** O(log_B n): the root-to-leaf path of `key` with each node's weight. */
  private _pathTo(key: number[]): { path: Frame[]; weights: number[]; end: number } {
    const path: Frame[] = [];
    const weights = [this._rootWeight];
    let id = this._root;
    for (let level = this._rootLevel; level > 0; level--) {
      const node = this._readInner(id, level, false);
      const t = routeKids(node.kids, key);
      path.push({ id, level, t });
      weights.push((node.kids[t] as Kid).weight);
      id = (node.kids[t] as Kid).id;
    }
    return { path, weights, end: id };
  }

  /** O(1) transfers: recomputes a child's cached `minLo`/`maxHi` from the heads of its slab lists. */
  private _refreshBounds(kid: Kid): void {
    kid.minLo = Infinity;
    kid.maxHi = -Infinity;
    this._left.scan(kid.left, null, (e) => {
      kid.minLo = e[0];
      return false;
    });
    this._right.scan(kid.right, null, (e) => {
      kid.maxHi = e[1];
      return false;
    });
  }

  private _unplace(e: Iv): void {
    const L = lkey(e);
    const R = rkey(e);
    let id = this._root;
    for (let level = this._rootLevel; level > 0; level--) {
      const node = this._readInner(id, level, false);
      const i = routeKids(node.kids, L);
      const j = routeKids(node.kids, R);
      if (i === j) {
        id = (node.kids[i] as Kid).id;
        continue;
      }
      const left = node.kids[i] as Kid;
      const right = node.kids[j] as Kid;
      left.left = this._left.remove(left.left, L).desc;
      right.right = this._right.remove(right.right, RIGHT.key(e)).desc;
      if (e[0] === left.minLo) this._refreshBounds(left);
      if (e[1] === right.maxHi) this._refreshBounds(right);
      if (j >= i + 2) this._multiRemove(node, i + 1, j - 1, e);
      this._writeInner(node);
      return;
    }
    const leaf = this._readLeaf(id, false);
    const position = leaf.intervals.findIndex((other) => other[2] === e[2]);
    if (position < 0) throw new Error("internal: interval missing from its leaf");
    leaf.intervals.splice(position, 1);
    this._writeLeaf(leaf);
  }

  private _multiInsert(node: Inner, l: number, r: number, e: Iv): void {
    const multis = this._readMulti(node.msHead, false);
    const cell = cellOf(l, r);
    let multi = multis.get(cell);
    if (multi === undefined) {
      multi = { l, r, count: 0, big: false, list: EMPTY_LIST.slice() as ListDesc };
      multis.set(cell, multi);
    }
    multi.count++;
    if (multi.big) {
      multi.list = this._slab.insert(multi.list, e);
    } else if (multi.count >= this._B) {
      // Promote: move the members out of the underflow structure into a list of their own.
      const members: Iv[] = [e];
      const builder = this._underflow.builder(node.kids.length);
      for (const item of this._underflow.drain(node.uf)) {
        if (item[0] === l && item[1] === r) members.push([item[2], item[3], item[4], item[5]]);
        else builder.push(item);
      }
      node.uf = builder.finish();
      members.sort((x, y) => x[2] - y[2]);
      multi.list = this._slab.build(members);
      multi.big = true;
    } else {
      node.uf = this._underflow.update(node.uf, node.kids.length, [l, r, e[0], e[1], e[2], e[3]], null);
    }
    this._writeMulti(node, multis);
  }

  private _multiRemove(node: Inner, l: number, r: number, e: Iv): void {
    const multis = this._readMulti(node.msHead, false);
    const cell = cellOf(l, r);
    const multi = multis.get(cell);
    if (multi === undefined) throw new Error("internal: missing multislab list");
    multi.count--;
    if (multi.big) {
      multi.list = this._slab.remove(multi.list, [e[2]]).desc;
      if (multi.count > 0 && multi.count < Math.floor(this._B / 4)) {
        // Demote: the list rejoins the underflow structure.
        const members = [...this._slab.iterate(multi.list)];
        this._slab.free(multi.list);
        multi.list = EMPTY_LIST.slice() as ListDesc;
        multi.big = false;
        for (const m of members) {
          node.uf = this._underflow.update(node.uf, node.kids.length, [l, r, m[0], m[1], m[2], m[3]], null);
        }
      }
    } else {
      node.uf = this._underflow.update(node.uf, node.kids.length, null, [l, r, e[2]]);
    }
    if (multi.count === 0) {
      if (multi.big) this._slab.free(multi.list);
      multis.delete(cell);
    }
    this._writeMulti(node, multis);
  }

  // -- weights and splits ----------------------------------------------------

  private _threshold(level: number): number {
    return 2 * this._k * this._a ** level;
  }

  /** Splits `current` (child `parent.t` of `parent`, or the root) into two siblings. */
  private _split(parent: { id: number; level: number; t: number } | null, current: { id: number; level: number }): void {
    let parentId: number;
    let t: number;
    if (parent === null) {
      const chain = this._pager.newChain(NODE, [current.level + 1, -1, EMPTY_UNDERFLOW], [
        encodeKid({ id: current.id, sep: INF, weight: this._rootWeight, left: EMPTY_LIST.slice() as ListDesc, right: EMPTY_LIST.slice() as ListDesc, uc: 0, bc: 0, minLo: Infinity, maxHi: -Infinity }),
      ]);
      parentId = chain[0] as number;
      t = 0;
      this._root = parentId;
      this._rootLevel = current.level + 1;
    } else {
      parentId = parent.id;
      t = parent.t;
    }
    let beta: number[];
    let rightId: number;
    let weights: [number, number];
    let moversByLeft: Iterable<Iv>;
    let moversByRight: Iterable<Iv>;
    const cleanups: Array<() => void> = [];
    if (current.level === 0) {
      const leaf = this._readLeaf(current.id, false);
      const keys = this._readKeys(leaf.keysHead, false);
      const middle = Math.floor(keys.keys.length / 2);
      beta = keys.keys[middle] as number[];
      const stay: Iv[] = [];
      const go: Iv[] = [];
      const movers: Iv[] = [];
      for (const e of leaf.intervals) {
        if (compareKeys(rkey(e), beta) < 0) stay.push(e);
        else if (compareKeys(lkey(e), beta) >= 0) go.push(e);
        else movers.push(e);
      }
      this._pager.writeChain(keys.chain, KEYS, null, keys.keys.slice(0, middle));
      this._writeLeaf({ chain: leaf.chain, keysHead: leaf.keysHead, intervals: stay });
      const rightKeys = this._pager.newChain(KEYS, null, keys.keys.slice(middle));
      rightId = this._pager.newChain(LEAF, rightKeys[0], go.map((e) => e))[0] as number;
      weights = [middle, keys.keys.length - middle];
      moversByLeft = movers.slice().sort((x, y) => compareKeys(lkey(x), lkey(y)));
      moversByRight = movers.slice().sort((x, y) => compareKeys(rkey(y), rkey(x)));
    } else {
      const result = this._splitInner(current.id, current.level);
      beta = result.beta;
      rightId = result.rightId;
      weights = result.weights;
      const ml = result.moversLeft;
      const mr = result.moversRight;
      moversByLeft = this._left.iterate(ml);
      moversByRight = this._right.iterate(mr);
      cleanups.push(() => {
        this._left.free(ml);
        this._right.free(mr);
      });
    }
    this._fixParent(parentId, current.level + 1, t, beta, rightId, weights, moversByLeft, moversByRight);
    for (const cleanup of cleanups) cleanup();
  }

  /** Splits an internal node at the child boundary that best halves its weight. */
  private _splitInner(id: number, level: number): {
    beta: number[];
    rightId: number;
    weights: [number, number];
    moversLeft: ListDesc;
    moversRight: ListDesc;
  } {
    const node = this._readInner(id, level, false);
    const kids = node.kids;
    const total = kids.reduce((sum, kid) => sum + kid.weight, 0);
    let m = 1;
    let best = Infinity;
    let prefix = 0;
    for (let index = 1; index < kids.length; index++) {
      prefix += (kids[index - 1] as Kid).weight;
      const gap = Math.abs(prefix - total / 2);
      if (gap < best) {
        best = gap;
        m = index;
      }
    }
    const beta = (kids[m - 1] as Kid).sep;
    const moversLeft = this._left.builder();
    for (let index = 0; index < m; index++) {
      const kid = kids[index] as Kid;
      const keep = this._left.builder();
      for (const e of this._left.iterate(kid.left)) {
        if (compareKeys(rkey(e), beta) < 0) keep.push(e);
        else moversLeft.push(e);
      }
      this._left.free(kid.left);
      kid.left = keep.finish();
      this._refreshBounds(kid);
    }
    const moversRight = this._right.builder();
    for (let index = kids.length - 1; index >= m; index--) {
      const kid = kids[index] as Kid;
      const keep = this._right.builder();
      for (const e of this._right.iterate(kid.right)) {
        if (compareKeys(lkey(e), beta) >= 0) keep.push(e);
        else moversRight.push(e);
      }
      this._right.free(kid.right);
      kid.right = keep.finish();
      this._refreshBounds(kid);
    }
    const multis = this._readMulti(node.msHead, false);
    const leftMulti = new Map<number, Multi>();
    const rightMulti = new Map<number, Multi>();
    for (const multi of multis.values()) {
      if (multi.r <= m - 2) {
        leftMulti.set(cellOf(multi.l, multi.r), multi);
      } else if (multi.l >= m + 1) {
        const moved = { ...multi, l: multi.l - m, r: multi.r - m };
        rightMulti.set(cellOf(moved.l, moved.r), moved);
      } else if (multi.big) {
        this._slab.free(multi.list);
      }
    }
    const leftUf = this._underflow.builder(m);
    const rightUf = this._underflow.builder(kids.length - m);
    for (const item of this._underflow.drain(node.uf)) {
      if (item[1] <= m - 2) leftUf.push(item);
      else if (item[0] >= m + 1) rightUf.push([item[0] - m, item[1] - m, item[2], item[3], item[4], item[5]]);
    }
    const leftKids = kids.slice(0, m);
    const rightKids = kids.slice(m);
    (leftKids[leftKids.length - 1] as Kid).sep = INF;
    if (node.msHead >= 0) this._pager.freeChain(this._pager.chainIds(node.msHead, MULTI));
    const leftNode: Inner = { id, level, chain: node.chain, kids: leftKids, msHead: -1, uf: leftUf.finish() };
    const rightChain = [this._pager.allocate()];
    const rightNode: Inner = { id: rightChain[0] as number, level, chain: rightChain, kids: rightKids, msHead: -1, uf: rightUf.finish() };
    this._writeMulti(leftNode, leftMulti);
    this._writeMulti(rightNode, rightMulti);
    this._writeInner(leftNode);
    this._writeInner(rightNode);
    const weightLeft = leftKids.reduce((sum, kid) => sum + kid.weight, 0);
    return {
      beta,
      rightId: rightNode.id,
      weights: [weightLeft, total - weightLeft],
      moversLeft: moversLeft.finish(),
      moversRight: moversRight.finish(),
    };
  }

  /**
   * Slab `s` of `parent` has split at `beta` into `s` and `s + 1`: splits the
   * slab lists of `s`, merges in the movers (intervals crossing `beta`),
   * regroups the multislab membership of every interval with an endpoint in
   * the old slab, and reindexes the other multislab lists.
   */
  private _fixParent(
    parentId: number,
    level: number,
    s: number,
    beta: number[],
    rightId: number,
    weights: [number, number],
    moversByLeft: Iterable<Iv>,
    moversByRight: Iterable<Iv>,
  ): void {
    const node = this._readInner(parentId, level, false);
    const old = node.kids[s] as Kid;
    const kids = node.kids;
    const fresh: Kid = { id: rightId, sep: old.sep, weight: weights[1], left: EMPTY_LIST.slice() as ListDesc, right: EMPTY_LIST.slice() as ListDesc, uc: 0, bc: 0, minLo: Infinity, maxHi: -Infinity };
    const oldLeft = old.left;
    const oldRight = old.right;
    old.sep = beta;
    old.weight = weights[0];
    kids.splice(s + 1, 0, fresh);
    // The last child's boundary is open.
    (kids[kids.length - 1] as Kid).sep = INF;
    const records = new RunWriter(this._pager);
    const regroup = (e: Iv): void => {
      const i = routeKids(kids, lkey(e));
      const j = routeKids(kids, rkey(e));
      if (j >= i + 2) records.push([i + 1, j - 1, e[0], e[1], e[2], e[3]]);
    };
    {
      const stay = this._left.builder();
      const go = this._left.builder();
      const movers = moversByLeft[Symbol.iterator]();
      let mover = movers.next();
      for (const e of this._left.iterate(oldLeft)) {
        regroup(e);
        if (compareKeys(lkey(e), beta) < 0) {
          while (!mover.done && compareKeys(lkey(mover.value), lkey(e)) < 0) {
            stay.push(mover.value);
            mover = movers.next();
          }
          stay.push(e);
        } else {
          go.push(e);
        }
      }
      while (!mover.done) {
        stay.push(mover.value);
        mover = movers.next();
      }
      this._left.free(oldLeft);
      old.left = stay.finish();
      fresh.left = go.finish();
      this._refreshBounds(old);
      this._refreshBounds(fresh);
    }
    {
      const stay = this._right.builder();
      const go = this._right.builder();
      const movers = moversByRight[Symbol.iterator]();
      let mover = movers.next();
      for (const e of this._right.iterate(oldRight)) {
        regroup(e);
        if (compareKeys(rkey(e), beta) >= 0) {
          while (!mover.done && compareKeys(rkey(mover.value), rkey(e)) > 0) {
            go.push(mover.value);
            mover = movers.next();
          }
          go.push(e);
        } else {
          stay.push(e);
        }
      }
      while (!mover.done) {
        go.push(mover.value);
        mover = movers.next();
      }
      this._right.free(oldRight);
      old.right = stay.finish();
      fresh.right = go.finish();
      this._refreshBounds(old);
      this._refreshBounds(fresh);
    }
    // Reindex surviving multislab lists; drop those with an endpoint in the old slab.
    const multis = this._readMulti(node.msHead, false);
    const next = new Map<number, Multi>();
    const dropped = (l: number, r: number): boolean => l === s + 1 || r === s - 1;
    const remap = (l: number, r: number): [number, number] => [l + (l > s ? 1 : 0), r + (r >= s ? 1 : 0)];
    for (const multi of multis.values()) {
      if (dropped(multi.l, multi.r)) {
        if (multi.big) this._slab.free(multi.list);
        continue;
      }
      const [l, r] = remap(multi.l, multi.r);
      next.set(cellOf(l, r), { ...multi, l, r });
    }
    // New groups, sorted by (l, r, seq); groups of at least B become lists.
    const head = records.finish();
    const small = new RunWriter(this._pager);
    let group: SlabItem[] = [];
    let builder: ReturnType<BList<Iv>["builder"]> | null = null;
    const closeGroup = (): void => {
      if (group.length === 0 && builder === null) return;
      const first = (group[0] ?? null) as SlabItem | null;
      if (builder !== null) {
        for (const item of group) builder.push([item[2], item[3], item[4], item[5]]);
        const count = builder.count;
        const list = builder.finish();
        const l = groupCell[0];
        const r = groupCell[1];
        next.set(cellOf(l, r), { l, r, count, big: true, list });
      } else if (first !== null) {
        for (const item of group) small.push(item);
        next.set(cellOf(first[0], first[1]), { l: first[0], r: first[1], count: group.length, big: false, list: EMPTY_LIST.slice() as ListDesc });
      }
      group = [];
      builder = null;
    };
    let groupCell: [number, number] = [-1, -1];
    const source = head < 0 ? [] : (consumeRun(this._pager, head) as Iterable<SlabItem>);
    for (const item of externalSorted(this._pager, source, compareSlabItems)) {
      if (item[0] !== groupCell[0] || item[1] !== groupCell[1]) {
        closeGroup();
        groupCell = [item[0], item[1]];
      }
      group.push(item);
      if (group.length >= this._B) {
        if (builder === null) builder = this._slab.builder();
        for (const member of group) builder.push([member[2], member[3], member[4], member[5]]);
        group = [];
      }
    }
    closeGroup();
    const smallHead = small.finish();
    // Rebuild the underflow structure: surviving members (reindexed) merged with the new small groups.
    const ufBuilder = this._underflow.builder(kids.length);
    const extra = smallHead < 0 ? [][Symbol.iterator]() : (consumeRun(this._pager, smallHead) as Iterator<SlabItem>);
    let pending = extra.next();
    for (const item of this._underflow.drain(node.uf)) {
      if (dropped(item[0], item[1])) continue;
      const [l, r] = remap(item[0], item[1]);
      const moved: SlabItem = [l, r, item[2], item[3], item[4], item[5]];
      while (!pending.done && compareSlabItems(pending.value, moved) < 0) {
        ufBuilder.push(pending.value);
        pending = extra.next();
      }
      ufBuilder.push(moved);
    }
    while (!pending.done) {
      ufBuilder.push(pending.value);
      pending = extra.next();
    }
    node.uf = ufBuilder.finish();
    this._writeMulti(node, next);
    this._writeInner(node);
  }

  // -- rebuilding --------------------------------------------------------------

  private _rebuild(): void {
    this._freeTree();
    this._dead = 0;
    for (const e of this._index.iterate(this._indexDesc)) this._add(e);
  }

  private _freeTree(): void {
    if (this._root >= 0) this._freeSubtree(this._root, this._rootLevel);
    this._root = -1;
    this._rootLevel = 0;
    this._rootWeight = 0;
  }

  private _freeSubtree(id: number, level: number): void {
    if (level === 0) {
      const leaf = this._readLeaf(id, false);
      this._pager.freeChain(this._pager.chainIds(leaf.keysHead, KEYS));
      this._pager.freeChain(leaf.chain);
      return;
    }
    const node = this._readInner(id, level, false);
    for (const kid of node.kids) {
      this._left.free(kid.left);
      this._right.free(kid.right);
      this._freeSubtree(kid.id, level - 1);
    }
    for (const multi of this._readMulti(node.msHead, false).values()) {
      if (multi.big) this._slab.free(multi.list);
    }
    if (node.msHead >= 0) this._pager.freeChain(this._pager.chainIds(node.msHead, MULTI));
    this._underflow.free(node.uf);
    this._pager.freeChain(node.chain);
  }

  // -- block encoding --------------------------------------------------------

  private _readInner(id: number, level: number, peek: boolean): Inner {
    const { meta, items, chain } = this._pager.readChain(id, NODE, peek);
    if (!Array.isArray(meta) || meta.length !== 3 || meta[0] !== level || !Number.isInteger(meta[1])) {
      throw new TypeError(`invalid block payload in block ${id}: malformed interval-tree node header`);
    }
    return {
      id,
      level,
      chain,
      msHead: meta[1] as number,
      uf: asUnderflowDesc(meta[2], `block ${id}`),
      kids: items.map((item) => decodeKid(item, id)),
    };
  }

  private _writeInner(node: Inner): void {
    node.chain = this._pager.writeChain(node.chain, NODE, [node.level, node.msHead, node.uf], node.kids.map(encodeKid));
  }

  private _readLeaf(id: number, peek: boolean): Leaf {
    const { meta, items, chain } = this._pager.readChain(id, LEAF, peek);
    if (!Number.isInteger(meta)) throw new TypeError(`invalid block payload in block ${id}: malformed leaf header`);
    return { chain, keysHead: meta as number, intervals: items.map((item) => asInterval(item, `block ${id}`)) };
  }

  private _writeLeaf(leaf: Leaf): void {
    leaf.chain = this._pager.writeChain(leaf.chain, LEAF, leaf.keysHead, leaf.intervals);
  }

  private _readKeys(head: number, peek: boolean): { keys: number[][]; chain: number[] } {
    const { items, chain } = this._pager.readChain(head, KEYS, peek);
    return { keys: items.map((item) => asKey(item, 3, `block ${head}`)), chain };
  }

  private _readMulti(head: number, peek: boolean): Map<number, Multi> {
    const result = new Map<number, Multi>();
    if (head < 0) return result;
    const { items } = this._pager.readChain(head, MULTI, peek);
    for (const item of items) {
      if (!Array.isArray(item) || item.length !== 5 || !Number.isInteger(item[0]) || !Number.isInteger(item[1]) || !Number.isInteger(item[2]) || (item[3] !== 0 && item[3] !== 1)) {
        throw new TypeError(`invalid block payload in block ${head}: malformed multislab entry`);
      }
      const multi: Multi = {
        l: item[0] as number,
        r: item[1] as number,
        count: item[2] as number,
        big: item[3] === 1,
        list: asListDesc(item[4], `block ${head}`),
      };
      result.set(cellOf(multi.l, multi.r), multi);
    }
    return result;
  }

  /** Writes the multislab directory and refreshes every child's `uc`/`bc` counters. */
  private _writeMulti(node: Inner, multis: Map<number, Multi>): void {
    for (const kid of node.kids) {
      kid.uc = 0;
      kid.bc = 0;
    }
    const items: unknown[] = [];
    const sorted = [...multis.values()].sort((x, y) => x.l - y.l || x.r - y.r);
    for (const multi of sorted) {
      for (let t = multi.l; t <= multi.r; t++) {
        const kid = node.kids[t] as Kid;
        if (multi.big) kid.bc += multi.count;
        else kid.uc += multi.count;
      }
      items.push([multi.l, multi.r, multi.count, multi.big ? 1 : 0, multi.list]);
    }
    if (items.length === 0) {
      if (node.msHead >= 0) this._pager.freeChain(this._pager.chainIds(node.msHead, MULTI));
      node.msHead = -1;
    } else if (node.msHead >= 0) {
      this._pager.writeChain(this._pager.chainIds(node.msHead, MULTI), MULTI, null, items);
    } else {
      node.msHead = this._pager.newChain(MULTI, null, items)[0] as number;
    }
  }

  // -- validation ------------------------------------------------------------

  private _validate(): string | undefined {
    const seen = new Set<number>();
    const claimAll = (ids: number[]): string | undefined => {
      for (const id of ids) {
        if (seen.has(id)) return `block ${id} is referenced twice`;
        seen.add(id);
      }
      return undefined;
    };
    let indexCount = 0;
    let indexSum = 0;
    let indexSquares = 0;
    let message = this._index.validate(this._indexDesc, seen, (e) => {
      indexCount++;
      indexSum += e[2];
      indexSquares += e[2] * e[2];
      if (e[1] < e[0]) return "an interval ends before it starts";
      if (e[3] === undefined) return "an interval has an undefined value";
      if (e[2] >= this._nextSeq) return "an interval has a future sequence number";
      return undefined;
    });
    if (message !== undefined) return message;
    if (indexCount !== this._live) return `size is ${this._live} but the index holds ${indexCount} intervals`;
    let treeCount = 0;
    let treeSum = 0;
    let treeSquares = 0;
    let keyCount = 0;
    const count = (e: Iv): void => {
      treeCount++;
      treeSum += e[2];
      treeSquares += e[2] * e[2];
    };
    const inRange = (key: Key, low: Key | null, high: Key | null): boolean =>
      (low === null || compareKeys(key, low) >= 0) && (high === null || compareKeys(key, high) < 0);
    const visit = (id: number, level: number, low: Key | null, high: Key | null, weight: number, isRoot: boolean): string | undefined => {
      if (level === 0) {
        const leaf = this._readLeaf(id, true);
        const keys = this._readKeys(leaf.keysHead, true);
        const problem = claimAll([...leaf.chain, ...keys.chain]);
        if (problem !== undefined) return problem;
        if (keys.keys.length !== weight) return "a cached subtree weight is stale";
        for (let index = 0; index < keys.keys.length; index++) {
          const key = keys.keys[index] as number[];
          if (!inRange(key, low, high)) return "an endpoint key lies outside its leaf";
          if (index > 0 && compareKeys(keys.keys[index - 1] as number[], key) >= 0) return "leaf endpoint keys are out of order";
        }
        keyCount += keys.keys.length;
        for (const e of leaf.intervals) {
          if (!inRange(lkey(e), low, high) || !inRange(rkey(e), low, high)) return "an interval is stored in the wrong leaf";
          count(e);
        }
        if (!isRoot && leaf.intervals.length > this._k + 1) return "a leaf holds too many intervals";
        return undefined;
      }
      const node = this._readInner(id, level, true);
      const problem = claimAll(node.chain);
      if (problem !== undefined) return problem;
      const kids = node.kids;
      if (kids.length === 0) return "an interval-tree node is underfull (no children)";
      if (kids.reduce((sum, kid) => sum + kid.weight, 0) !== weight) return "a cached subtree weight is stale";
      const bounds: Array<Key | null> = [low];
      for (let index = 0; index < kids.length; index++) {
        const kid = kids[index] as Kid;
        const upper = index === kids.length - 1 ? high : kid.sep;
        if (index < kids.length - 1) {
          if (!inRange(kid.sep, low, high) && !(high !== null && compareKeys(kid.sep, high) === 0)) return "a slab boundary lies outside its node";
          if (index > 0 && compareKeys((kids[index - 1] as Kid).sep, kid.sep) >= 0) return "slab boundaries are out of order";
        } else if (compareKeys(kid.sep, INF) !== 0) {
          return "the last slab boundary is not open";
        }
        bounds.push(upper);
      }
      const slabOf = (key: Key): number => routeKids(kids, key);
      const multis = this._readMulti(node.msHead, true);
      if (node.msHead >= 0) {
        const problem2 = claimAll(this._pager.chainIds(node.msHead, MULTI));
        if (problem2 !== undefined) return problem2;
      }
      const expectedCells = new Map<number, number>();
      for (let index = 0; index < kids.length; index++) {
        const kid = kids[index] as Kid;
        let bad: string | undefined;
        bad = this._left.validate(kid.left, seen, (e) => {
          if (slabOf(lkey(e)) !== index || slabOf(rkey(e)) <= index || !inRange(rkey(e), low, high) || !inRange(lkey(e), low, high)) {
            return "an interval is in the wrong left slab list";
          }
          count(e);
          const j = slabOf(rkey(e));
          if (j >= index + 2) {
            const cell = cellOf(index + 1, j - 1);
            expectedCells.set(cell, (expectedCells.get(cell) ?? 0) + 1);
          }
          return undefined;
        });
        if (bad !== undefined) return bad;
        let rightCount = 0;
        bad = this._right.validate(kid.right, seen, (e) => {
          if (slabOf(rkey(e)) !== index || slabOf(lkey(e)) >= index || !inRange(lkey(e), low, high)) return "an interval is in the wrong right slab list";
          rightCount++;
          return undefined;
        });
        if (bad !== undefined) return bad;
      }
      const leftTotal = kids.reduce((sum, kid) => sum + kid.left[2], 0);
      const rightTotal = kids.reduce((sum, kid) => sum + kid.right[2], 0);
      if (leftTotal !== rightTotal) return "left and right slab lists disagree";
      const uc = kids.map(() => 0);
      const bc = kids.map(() => 0);
      const smallCounts = new Map<number, number>();
      for (const multi of multis.values()) {
        if (multi.l < 1 || multi.r > kids.length - 2 || multi.r < multi.l) return "a multislab entry has an invalid range";
        if (multi.count <= 0) return "a multislab entry is empty";
        if (expectedCells.get(cellOf(multi.l, multi.r)) !== multi.count) return "a cached multislab count is stale";
        for (let t2 = multi.l; t2 <= multi.r; t2++) {
          if (multi.big) bc[t2] = (bc[t2] as number) + multi.count;
          else uc[t2] = (uc[t2] as number) + multi.count;
        }
        if (multi.big) {
          const bad = this._slab.validate(multi.list, seen, (e) => {
            if (slabOf(lkey(e)) !== multi.l - 1 || slabOf(rkey(e)) !== multi.r + 1) return "an interval is in the wrong multislab list";
            return undefined;
          });
          if (bad !== undefined) return bad;
          if (multi.list[2] !== multi.count) return "a cached multislab count is stale";
        } else {
          smallCounts.set(cellOf(multi.l, multi.r), multi.count);
        }
      }
      for (const cell of expectedCells.keys()) {
        if (!multis.has(cell)) return "a multislab list is missing";
      }
      const members = this._underflow.inspect(node.uf, kids.length, seen);
      if (typeof members === "string") return members;
      const memberCounts = new Map<number, number>();
      for (const item of members) {
        const e: Iv = [item[2], item[3], item[4], item[5]];
        if (slabOf(lkey(e)) !== item[0] - 1 || slabOf(rkey(e)) !== item[1] + 1) return "an underflow member is in the wrong multislab";
        const cell = cellOf(item[0], item[1]);
        memberCounts.set(cell, (memberCounts.get(cell) ?? 0) + 1);
      }
      if (memberCounts.size !== smallCounts.size) return "the underflow structure disagrees with the multislab counts";
      for (const [cell, n] of smallCounts) {
        if (memberCounts.get(cell) !== n) return "the underflow structure disagrees with the multislab counts";
      }
      for (let index = 0; index < kids.length; index++) {
        const kid = kids[index] as Kid;
        if (kid.uc !== uc[index] || kid.bc !== bc[index]) return "a cached slab counter is stale";
        let minLo = Infinity;
        let maxHi = -Infinity;
        for (const e of this._left.peekFirst(kid.left)) minLo = e[0];
        for (const e of this._right.peekFirst(kid.right)) maxHi = e[1];
        if (kid.minLo !== minLo || kid.maxHi !== maxHi) return "cached slab bounds are stale";
        const result = visit(kid.id, level - 1, bounds[index] as Key | null, bounds[index + 1] as Key | null, kid.weight, false);
        if (result !== undefined) return result;
      }
      return undefined;
    };
    if (this._root >= 0) {
      message = visit(this._root, this._rootLevel, null, null, this._rootWeight, true);
      if (message !== undefined) return message;
    } else if (this._live !== 0) {
      return "intervals are recorded but the tree is empty";
    }
    if (treeCount !== indexCount || treeSum !== indexSum || treeSquares !== indexSquares) {
      return `the tree holds ${treeCount} intervals but the index holds ${indexCount}`;
    }
    if (keyCount !== 2 * (this._live + this._dead)) return "the endpoint-key count does not match the live and dead intervals";
    if (this._live > 0 && this._dead > this._live) return "deletions outnumber live intervals without a rebuild";
    if (seen.size !== this._pager.blocks) return `${this._pager.blocks} blocks are allocated but ${seen.size} are reachable`;
    return undefined;
  }
}

function encodeKid(kid: Kid): unknown[] {
  return [kid.id, ...kid.sep, kid.weight, kid.left, kid.right, kid.uc, kid.bc, kid.minLo, kid.maxHi];
}

function decodeKid(item: unknown, block: number): Kid {
  if (
    !Array.isArray(item) ||
    item.length !== 11 ||
    typeof item[9] !== "number" ||
    typeof item[10] !== "number" ||
    !Number.isInteger(item[0]) ||
    !Number.isInteger(item[4]) ||
    !Number.isInteger(item[7]) ||
    !Number.isInteger(item[8])
  ) {
    throw new TypeError(`invalid block payload in block ${block}: malformed child record`);
  }
  return {
    id: item[0] as number,
    sep: asKey(item.slice(1, 4), 3, `block ${block}`),
    weight: item[4] as number,
    left: asListDesc(item[5], `block ${block}`),
    right: asListDesc(item[6], `block ${block}`),
    uc: item[7] as number,
    bc: item[8] as number,
    minLo: item[9] as number,
    maxHi: item[10] as number,
  };
}
