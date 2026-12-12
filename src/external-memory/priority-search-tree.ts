import { BList, EMPTY_LIST } from "./blist.ts";
import type { ListDesc, ListSpec } from "./blist.ts";
import { assertEncodable } from "./codec.ts";
import { Pager, asKey, compareKeys } from "./pager.ts";
import type { Key } from "./pager.ts";
import { EMPTY_SWEEP, Sweep, asPoint, asSweepDesc, comparePriority, xkey } from "./sweep.ts";
import type { Pt, SweepDesc } from "./sweep.ts";
import { resolveExternalOptions, validateFinite } from "./util.ts";
import type {
  BlockStore,
  ExternalOptions,
  ExternalPrioritySearchTree as ExternalPrioritySearchTreeContract,
} from "./types.ts";

const NODE = "PN";
const LEAF = "PL";
const KEYS = "PK";
const YSET = "PY";
const INF: number[] = [Infinity, Infinity, Infinity];
const NONE: number[] = [Infinity, Infinity, Infinity];

const INDEX: ListSpec<Pt> = {
  name: "PX",
  keyLength: 3,
  key: xkey,
  encode: (p) => p,
  decode: (item) => asPoint(item, "the point index"),
};

interface Kid {
  id: number;
  /** Exclusive upper x-key boundary of the child's slab (`INF` for the last child). */
  sep: number[];
  weight: number;
  /** Block of the child's Y-set (-1 when empty). */
  yset: number;
  ycount: number;
  /** Priority `[y, x, seq]` of the Y-set's lowest and highest points (`NONE` when empty). */
  ymin: number[];
  ymax: number[];
  /** Live points stored below the Y-set, in the child's subtree. */
  below: number;
}

interface Inner {
  id: number;
  level: number;
  chain: number[];
  kids: Kid[];
  qs: SweepDesc;
}

interface Frame {
  id: number;
  level: number;
  t: number;
}

const prio = (p: Pt): number[] => [p[1], p[0], p[2]];

function routeKids(kids: readonly Kid[], key: Key): number {
  for (let index = 0; index < kids.length - 1; index++) {
    if (compareKeys(key, (kids[index] as Kid).sep) < 0) return index;
  }
  return kids.length - 1;
}

/**
 * External priority search tree of Arge, Samoladas, and Vitter, stored in a
 * {@link BlockStore}, for three-sided queries `xMin <= x <= xMax, y <= yMax`.
 *
 * **Base tree.** A weight-balanced B-tree over the point keys `[x, y, seq]`
 * with branching parameter `a = max(2, floor(B/2))` and leaf parameter
 * `k = max(B, 8)`: a level-`l` node splits at a child boundary once more than
 * `2 k a^l` keys fall in its range, so fan-out is `O(B)` and height
 * `O(log_B n)`. Leaves keep their keys (for median splits).
 *
 * **Y-sets.** Every node keeps, for each child `c`, a *Y-set*: the (at most)
 * `B` lowest points — by `(y, x, seq)` — of `c`'s subtree that are not stored
 * higher, in one block. A Y-set with fewer than `B` points means nothing is
 * stored below it. Points not in any Y-set sit in their leaf. The Y-sets of a
 * node's children (`O(B^2)` points) also live in the node's {@link Sweep}
 * query structure, which reports those in an x-range with `y <= yMax` in
 * `O(1 + k/B)` transfers.
 *
 * **Query.** From the root, at each node the query structure reports the
 * qualifying Y-set points of the children overlapping the x-range; a child is
 * entered only if its whole Y-set has `y <= yMax` (so, except on the two
 * boundary paths, `B` points were reported for it) and something is stored
 * below. Total `O(log_B n + k/B)`.
 *
 * **Updates.** Insert pushes the point down from the root, swapping it into a
 * Y-set when it is lower than that set's highest point (which continues
 * down), and adds its key along its path, splitting overweight nodes (a split
 * divides one Y-set and refills both halves from below, and rebuilds two query
 * structures: `O(w/B + B log_B n)` transfers once per `Omega(w)` insertions);
 * query-structure changes are buffered. Delete removes the point and refills
 * its Y-set from below along one path. Both are `O(log_B n)` amortized.
 * Deleted keys stay as dead weight until they outnumber the live points, when
 * the tree is rebuilt from a `(x, y, seq)` index that also finds the earliest
 * matching insertion for `delete`. Space is `O(n/B)` blocks.
 *
 * Duplicate points are allowed, `delete` retires the earliest matching
 * insertion, and results follow insertion order. Values must be encodable
 * (see `codec.ts`) and come back as structural copies.
 */
export class ExternalPrioritySearchTree<T> implements ExternalPrioritySearchTreeContract<T> {
  private readonly _pager: Pager;
  private readonly _B: number;
  private readonly _a: number;
  private readonly _k: number;
  private readonly _index: BList<Pt>;
  private readonly _sweep: Sweep;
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
    this._a = Math.max(2, Math.floor(this._B / 2));
    this._k = Math.max(this._B, 8);
    this._index = new BList(this._pager, INDEX);
    this._sweep = new Sweep(this._pager);
  }

  /** O(1): number of stored points. */
  get size(): number {
    return this._live;
  }

  /** O(log_B n) amortized: inserts a point and its value. */
  insert(x: number, y: number, value: T): void {
    validateFinite(x, "x");
    validateFinite(y, "y");
    assertEncodable(value, "value");
    if (value === undefined) throw new TypeError("value must not be undefined");
    const p: Pt = [x, y, this._nextSeq++, value];
    this._indexDesc = this._index.insert(this._indexDesc, p);
    this._live++;
    this._add(p);
  }

  /** O(log_B n) amortized: removes the earliest point with these coordinates. */
  delete(x: number, y: number): boolean {
    validateFinite(x, "x");
    validateFinite(y, "y");
    let found: Pt | undefined;
    this._index.scan(this._indexDesc, [x, y, -Infinity], (p) => {
      if (p[0] === x && p[1] === y) found = p;
      return false;
    });
    if (found === undefined) return false;
    this._indexDesc = this._index.remove(this._indexDesc, xkey(found)).desc;
    this._remove(found);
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

  /** O(log_B n + k/B): values in the closed three-sided window, in insertion order. */
  query3Sided(xMin: number, xMax: number, yMax: number): T[] {
    validateFinite(xMin, "xMin");
    validateFinite(xMax, "xMax");
    validateFinite(yMax, "yMax");
    if (xMin > xMax || this._root < 0) return [];
    const lo = [xMin, -Infinity, -Infinity];
    const hi = [xMax, Infinity, Infinity];
    const found: Pt[] = [];
    const stack: Array<[number, number]> = [[this._root, this._rootLevel]];
    while (stack.length > 0) {
      const [id, level] = stack.pop() as [number, number];
      if (level === 0) {
        for (const p of this._readLeaf(id, false).points) {
          if (p[0] >= xMin && p[0] <= xMax && p[1] <= yMax) found.push(p);
        }
        continue;
      }
      const node = this._readInner(id, level, false);
      const first = routeKids(node.kids, lo);
      const last = routeKids(node.kids, hi);
      let candidates = false;
      for (let c = first; c <= last; c++) {
        const kid = node.kids[c] as Kid;
        if (kid.ycount > 0 && (kid.ymin[0] as number) <= yMax) candidates = true;
      }
      if (candidates) this._sweep.query(node.qs, lo, hi, yMax, (p) => found.push(p));
      for (let c = last; c >= first; c--) {
        const kid = node.kids[c] as Kid;
        if (kid.below > 0 && (kid.ymax[0] as number) <= yMax) stack.push([kid.id, level - 1]);
      }
    }
    found.sort((left, right) => left[2] - right[2]);
    return found.map((p) => p[3] as T);
  }

  /** O(n/B) uncounted inspections: checks every node, Y-set, query structure, and counter. */
  validate(): true | string {
    try {
      const message = this._validate();
      return message === undefined ? true : message;
    } catch (error) {
      if (error instanceof TypeError || error instanceof RangeError) return error.message;
      throw error;
    }
  }

  // -- insertion -------------------------------------------------------------

  private _add(p: Pt): void {
    if (this._root < 0) {
      const keys = this._pager.newChain(KEYS, null, []);
      this._root = this._pager.newChain(LEAF, keys[0], [])[0] as number;
      this._rootLevel = 0;
      this._rootWeight = 0;
    }
    const key = xkey(p);
    this._rootWeight++;
    const path: Frame[] = [];
    const weights = [this._rootWeight];
    let id = this._root;
    let carry: Pt | null = p;
    let diverged: { id: number; level: number; point: Pt } | null = null;
    for (let level = this._rootLevel; level > 0; level--) {
      const node = this._readInner(id, level, false);
      const t = routeKids(node.kids, key);
      const kid = node.kids[t] as Kid;
      kid.weight++;
      if (carry !== null) {
        const c = routeKids(node.kids, xkey(carry));
        carry = this._pushStep(node, c, carry);
        if (carry !== null && c !== t) {
          diverged = { id: (node.kids[c] as Kid).id, level: level - 1, point: carry };
          carry = null;
        }
      }
      this._writeInner(node);
      path.push({ id, level, t });
      weights.push(kid.weight);
      id = kid.id;
    }
    const leaf = this._readLeaf(id, false);
    const stored = this._readKeys(leaf.keysHead, false);
    let position = 0;
    while (position < stored.keys.length && compareKeys(stored.keys[position] as number[], key) < 0) position++;
    stored.keys.splice(position, 0, key);
    this._pager.writeChain(stored.chain, KEYS, null, stored.keys);
    if (carry !== null) {
      leaf.points.push(carry);
      this._writeLeaf(leaf);
    }
    if (diverged !== null) this._pushFrom(diverged.id, diverged.level, diverged.point);
    for (let depth = path.length; depth >= 0; depth--) {
      const level = depth === path.length ? 0 : (path[depth] as Frame).level;
      if ((weights[depth] as number) <= this._threshold(level)) continue;
      const target = depth === path.length ? id : (path[depth] as Frame).id;
      this._split(depth > 0 ? (path[depth - 1] as Frame) : null, { id: target, level });
    }
  }

  /**
   * One push step at child `c` of `node`: stores `p` in the Y-set (returning
   * null), swaps it for the Y-set's highest point (returning that point), or
   * passes it down (returning `p`).
   */
  private _pushStep(node: Inner, c: number, p: Pt): Pt | null {
    const kid = node.kids[c] as Kid;
    if (kid.ycount < this._B) {
      const yset = this._readYset(kid);
      yset.splice(positionOf(yset, p), 0, p);
      this._writeYset(kid, yset);
      this._sweepUpdate(node, [[p, null]]);
      return null;
    }
    if (compareKeys(prio(p), kid.ymax) < 0) {
      const yset = this._readYset(kid);
      yset.splice(positionOf(yset, p), 0, p);
      const evicted = yset.pop() as Pt;
      this._writeYset(kid, yset);
      kid.below++;
      this._sweepUpdate(node, [[p, null], [null, evicted[2]]]);
      return evicted;
    }
    kid.below++;
    return p;
  }

  /** O(log_B n): pushes `p` into the subtree rooted at `id` (weights already counted). */
  private _pushFrom(id: number, level: number, p: Pt): void {
    let carry: Pt | null = p;
    while (level > 0 && carry !== null) {
      const node = this._readInner(id, level, false);
      const c = routeKids(node.kids, xkey(carry));
      carry = this._pushStep(node, c, carry);
      this._writeInner(node);
      id = (node.kids[c] as Kid).id;
      level--;
    }
    if (carry !== null) {
      const leaf = this._readLeaf(id, false);
      leaf.points.push(carry);
      this._writeLeaf(leaf);
    }
  }

  // -- deletion --------------------------------------------------------------

  private _remove(p: Pt): void {
    const key = xkey(p);
    let id = this._root;
    for (let level = this._rootLevel; level > 0; level--) {
      const node = this._readInner(id, level, false);
      const c = routeKids(node.kids, key);
      const kid = node.kids[c] as Kid;
      if (kid.ycount > 0 && compareKeys(prio(p), kid.ymax) <= 0) {
        const yset = this._readYset(kid);
        const position = yset.findIndex((other) => other[2] === p[2]);
        if (position < 0) throw new Error("internal: point missing from its Y-set");
        yset.splice(position, 1);
        let pulled: Pt | null = null;
        if (kid.below > 0) {
          pulled = this._pullMin(kid.id, level - 1);
          yset.push(pulled);
          kid.below--;
        }
        this._writeYset(kid, yset);
        this._sweepUpdate(node, pulled === null ? [[null, p[2]]] : [[null, p[2]], [pulled, null]]);
        this._writeInner(node);
        return;
      }
      kid.below--;
      this._writeInner(node);
      id = kid.id;
    }
    const leaf = this._readLeaf(id, false);
    const position = leaf.points.findIndex((other) => other[2] === p[2]);
    if (position < 0) throw new Error("internal: point missing from its leaf");
    leaf.points.splice(position, 1);
    this._writeLeaf(leaf);
  }

  /** O(log_B n): removes and returns the lowest point stored in the subtree rooted at `id`. */
  private _pullMin(id: number, level: number): Pt {
    if (level === 0) {
      const leaf = this._readLeaf(id, false);
      let best = 0;
      for (let index = 1; index < leaf.points.length; index++) {
        if (comparePriority(leaf.points[index] as Pt, leaf.points[best] as Pt) < 0) best = index;
      }
      const [point] = leaf.points.splice(best, 1);
      if (point === undefined) throw new Error("internal: pulled from an empty leaf");
      this._writeLeaf(leaf);
      return point;
    }
    const node = this._readInner(id, level, false);
    let best = -1;
    for (let index = 0; index < node.kids.length; index++) {
      const kid = node.kids[index] as Kid;
      if (kid.ycount > 0 && (best < 0 || compareKeys(kid.ymin, (node.kids[best] as Kid).ymin) < 0)) best = index;
    }
    if (best < 0) throw new Error("internal: pulled from an empty subtree");
    const kid = node.kids[best] as Kid;
    const yset = this._readYset(kid);
    const point = yset.shift() as Pt;
    let pulled: Pt | null = null;
    if (kid.below > 0) {
      pulled = this._pullMin(kid.id, level - 1);
      yset.push(pulled);
      kid.below--;
    }
    this._writeYset(kid, yset);
    this._sweepUpdate(node, pulled === null ? [[null, point[2]]] : [[null, point[2]], [pulled, null]]);
    this._writeInner(node);
    return point;
  }

  // -- splits ----------------------------------------------------------------

  private _threshold(level: number): number {
    return 2 * this._k * this._a ** level;
  }

  private _split(parent: Frame | null, current: { id: number; level: number }): void {
    let parentId: number;
    let t: number;
    if (parent === null) {
      let below: number;
      if (current.level === 0) {
        below = this._readLeaf(current.id, false).points.length;
      } else {
        below = this._readInner(current.id, current.level, false).kids.reduce((sum, kid) => sum + kid.ycount + kid.below, 0);
      }
      const kid: Kid = { id: current.id, sep: INF, weight: this._rootWeight, yset: -1, ycount: 0, ymin: NONE, ymax: NONE, below };
      parentId = this._pager.newChain(NODE, [current.level + 1, EMPTY_SWEEP], [encodeKid(kid)])[0] as number;
      t = 0;
      this._root = parentId;
      this._rootLevel = current.level + 1;
    } else {
      parentId = parent.id;
      t = parent.t;
    }
    const node = this._readInner(parentId, current.level + 1, false);
    const old = node.kids[t] as Kid;
    const yset = this._readYset(old);
    let beta: number[];
    let rightId: number;
    let weights: [number, number];
    let belowLeft: number;
    let belowRight: number;
    let pullLeft: () => Pt;
    let pullRight: () => Pt;
    if (current.level === 0) {
      const leaf = this._readLeaf(current.id, false);
      const stored = this._readKeys(leaf.keysHead, false);
      const middle = Math.floor(stored.keys.length / 2);
      beta = stored.keys[middle] as number[];
      const leftPoints = leaf.points.filter((p) => compareKeys(xkey(p), beta) < 0).sort(comparePriority);
      const rightPoints = leaf.points.filter((p) => compareKeys(xkey(p), beta) >= 0).sort(comparePriority);
      const ysetLeft = yset.filter((p) => compareKeys(xkey(p), beta) < 0);
      const ysetRight = yset.filter((p) => compareKeys(xkey(p), beta) >= 0);
      const pulledLeft: Pt[] = [];
      const pulledRight: Pt[] = [];
      while (ysetLeft.length + pulledLeft.length < this._B && leftPoints.length > 0) pulledLeft.push(leftPoints.shift() as Pt);
      while (ysetRight.length + pulledRight.length < this._B && rightPoints.length > 0) pulledRight.push(rightPoints.shift() as Pt);
      this._pager.writeChain(stored.chain, KEYS, null, stored.keys.slice(0, middle));
      this._writeLeaf({ chain: leaf.chain, keysHead: leaf.keysHead, points: leftPoints });
      const rightKeys = this._pager.newChain(KEYS, null, stored.keys.slice(middle));
      rightId = this._pager.newChain(LEAF, rightKeys[0], rightPoints)[0] as number;
      weights = [middle, stored.keys.length - middle];
      this._finishSplit(node, t, beta, rightId, weights, [ysetLeft.concat(pulledLeft), ysetRight.concat(pulledRight)], [leftPoints.length, rightPoints.length], pulledLeft.concat(pulledRight));
      return;
    }
    // Internal node: divide the children at the boundary that best halves the weight.
    const inner = this._readInner(current.id, current.level, false);
    const kids = inner.kids;
    const total = kids.reduce((sum, kid) => sum + kid.weight, 0);
    let m = 1;
    let best = Infinity;
    let prefix = 0;
    for (let index = 1; index < kids.length; index++) {
      prefix += (kids[index - 1] as Kid).weight;
      if (Math.abs(prefix - total / 2) < best) {
        best = Math.abs(prefix - total / 2);
        m = index;
      }
    }
    beta = (kids[m - 1] as Kid).sep;
    const leftKids = kids.slice(0, m);
    const rightKids = kids.slice(m);
    (leftKids[leftKids.length - 1] as Kid).sep = INF;
    this._sweep.free(inner.qs);
    const leftNode: Inner = { id: inner.id, level: inner.level, chain: inner.chain, kids: leftKids, qs: EMPTY_SWEEP.slice() as SweepDesc };
    const rightChain = [this._pager.allocate()];
    const rightNode: Inner = { id: rightChain[0] as number, level: inner.level, chain: rightChain, kids: rightKids, qs: EMPTY_SWEEP.slice() as SweepDesc };
    for (const part of [leftNode, rightNode]) {
      part.qs = this._sweep.rebuildFresh(EMPTY_SWEEP.slice() as SweepDesc, () => this._ysetPoints(part));
      this._writeInner(part);
    }
    rightId = rightNode.id;
    const weightLeft = leftKids.reduce((sum, kid) => sum + kid.weight, 0);
    weights = [weightLeft, total - weightLeft];
    belowLeft = leftKids.reduce((sum, kid) => sum + kid.ycount + kid.below, 0);
    belowRight = rightKids.reduce((sum, kid) => sum + kid.ycount + kid.below, 0);
    pullLeft = () => this._pullMin(leftNode.id, inner.level);
    pullRight = () => this._pullMin(rightNode.id, inner.level);
    const ysetLeft = yset.filter((p) => compareKeys(xkey(p), beta) < 0);
    const ysetRight = yset.filter((p) => compareKeys(xkey(p), beta) >= 0);
    const pulled: Pt[] = [];
    while (ysetLeft.length < this._B && belowLeft > 0) {
      const p = pullLeft();
      ysetLeft.push(p);
      pulled.push(p);
      belowLeft--;
    }
    while (ysetRight.length < this._B && belowRight > 0) {
      const p = pullRight();
      ysetRight.push(p);
      pulled.push(p);
      belowRight--;
    }
    this._finishSplit(node, t, beta, rightId, weights, [ysetLeft, ysetRight], [belowLeft, belowRight], pulled);
  }

  /** Replaces child `t` of `node` by the two halves of a split and records the refilled Y-sets. */
  private _finishSplit(
    node: Inner,
    t: number,
    beta: number[],
    rightId: number,
    weights: [number, number],
    ysets: [Pt[], Pt[]],
    below: [number, number],
    pulled: Pt[],
  ): void {
    const old = node.kids[t] as Kid;
    const fresh: Kid = { id: rightId, sep: old.sep, weight: weights[1], yset: -1, ycount: 0, ymin: NONE, ymax: NONE, below: below[1] };
    old.sep = beta;
    old.weight = weights[0];
    old.below = below[0];
    node.kids.splice(t + 1, 0, fresh);
    (node.kids[node.kids.length - 1] as Kid).sep = INF;
    this._writeYset(old, ysets[0]);
    this._writeYset(fresh, ysets[1]);
    if (pulled.length > 0) this._sweepUpdate(node, pulled.map((p): [Pt, null] => [p, null]));
    this._writeInner(node);
  }

  // -- rebuilding ------------------------------------------------------------

  private _rebuild(): void {
    this._freeTree();
    this._dead = 0;
    for (const p of this._index.iterate(this._indexDesc)) this._add(p);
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
      if (kid.yset >= 0) this._pager.free(kid.yset);
      this._freeSubtree(kid.id, level - 1);
    }
    this._sweep.free(node.qs);
    this._pager.freeChain(node.chain);
  }

  // -- blocks ----------------------------------------------------------------

  /** Buffers a query-structure update; a full buffer rebuilds it from the children's Y-sets. */
  private _sweepUpdate(node: Inner, ops: Array<[Pt | null, number | null]>): void {
    node.qs = this._sweep.update(node.qs, ops, () => this._ysetPoints(node));
  }

  /** The children's Y-set points in x order (one read per nonempty Y-set). */
  private *_ysetPoints(node: Inner): Generator<Pt> {
    for (const kid of node.kids) {
      if (kid.yset < 0) continue;
      const points = this._readYset(kid).sort((left, right) => compareKeys(xkey(left), xkey(right)));
      yield* points;
    }
  }

  private _readYset(kid: Kid, peek = false): Pt[] {
    if (kid.yset < 0) return [];
    return this._pager.read(kid.yset, YSET, peek).items.map((item) => asPoint(item, `block ${kid.yset}`));
  }

  /** Writes a Y-set (sorted by priority) and refreshes the child's summary. */
  private _writeYset(kid: Kid, yset: Pt[]): void {
    if (yset.length === 0) {
      if (kid.yset >= 0) this._pager.free(kid.yset);
      kid.yset = -1;
    } else {
      if (kid.yset < 0) kid.yset = this._pager.allocate();
      this._pager.write(kid.yset, YSET, -1, null, yset);
    }
    kid.ycount = yset.length;
    kid.ymin = yset.length > 0 ? prio(yset[0] as Pt) : NONE;
    kid.ymax = yset.length > 0 ? prio(yset[yset.length - 1] as Pt) : NONE;
  }

  private _readInner(id: number, level: number, peek: boolean): Inner {
    const { meta, items, chain } = this._pager.readChain(id, NODE, peek);
    if (!Array.isArray(meta) || meta.length !== 2 || meta[0] !== level) {
      throw new TypeError(`invalid block payload in block ${id}: malformed priority-search-tree node header`);
    }
    return { id, level, chain, qs: asSweepDesc(meta[1], `block ${id}`), kids: items.map((item) => decodeKid(item, id)) };
  }

  private _writeInner(node: Inner): void {
    node.chain = this._pager.writeChain(node.chain, NODE, [node.level, node.qs], node.kids.map(encodeKid));
  }

  private _readLeaf(id: number, peek: boolean): { chain: number[]; keysHead: number; points: Pt[] } {
    const { meta, items, chain } = this._pager.readChain(id, LEAF, peek);
    if (!Number.isInteger(meta)) throw new TypeError(`invalid block payload in block ${id}: malformed leaf header`);
    return { chain, keysHead: meta as number, points: items.map((item) => asPoint(item, `block ${id}`)) };
  }

  private _writeLeaf(leaf: { chain: number[]; keysHead: number; points: Pt[] }): void {
    leaf.chain = this._pager.writeChain(leaf.chain, LEAF, leaf.keysHead, leaf.points);
  }

  private _readKeys(head: number, peek: boolean): { keys: number[][]; chain: number[] } {
    const { items, chain } = this._pager.readChain(head, KEYS, peek);
    return { keys: items.map((item) => asKey(item, 3, `block ${head}`)), chain };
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
    let message = this._index.validate(this._indexDesc, seen, (p) => {
      indexCount++;
      indexSum += p[2];
      indexSquares += p[2] * p[2];
      if (p[3] === undefined) return "a point has an undefined value";
      if (p[2] >= this._nextSeq) return "a point has a future sequence number";
      return undefined;
    });
    if (message !== undefined) return message;
    if (indexCount !== this._live) return `size is ${this._live} but the index holds ${indexCount} points`;
    let treeCount = 0;
    let treeSum = 0;
    let treeSquares = 0;
    let keyCount = 0;
    const count = (p: Pt): void => {
      treeCount++;
      treeSum += p[2];
      treeSquares += p[2] * p[2];
    };
    const inRange = (key: Key, low: Key | null, high: Key | null): boolean =>
      (low === null || compareKeys(key, low) >= 0) && (high === null || compareKeys(key, high) < 0);
    type Result = { error?: string; stored: number; min: number[] | null };
    const visit = (id: number, level: number, low: Key | null, high: Key | null, weight: number): Result => {
      if (level === 0) {
        const leaf = this._readLeaf(id, true);
        const stored = this._readKeys(leaf.keysHead, true);
        const problem = claimAll([...leaf.chain, ...stored.chain]);
        if (problem !== undefined) return { error: problem, stored: 0, min: null };
        if (stored.keys.length !== weight) return { error: "a cached subtree weight is stale", stored: 0, min: null };
        for (let index = 0; index < stored.keys.length; index++) {
          if (!inRange(stored.keys[index] as number[], low, high)) return { error: "a point key lies outside its leaf", stored: 0, min: null };
          if (index > 0 && compareKeys(stored.keys[index - 1] as number[], stored.keys[index] as number[]) >= 0) {
            return { error: "leaf point keys are out of order", stored: 0, min: null };
          }
        }
        keyCount += stored.keys.length;
        let min: number[] | null = null;
        for (const p of leaf.points) {
          if (!inRange(xkey(p), low, high)) return { error: "a point is stored in the wrong leaf", stored: 0, min: null };
          count(p);
          if (min === null || compareKeys(prio(p), min) < 0) min = prio(p);
        }
        return { stored: leaf.points.length, min };
      }
      const node = this._readInner(id, level, true);
      const problem = claimAll(node.chain);
      if (problem !== undefined) return { error: problem, stored: 0, min: null };
      const kids = node.kids;
      if (kids.length === 0) return { error: "a priority-search-tree node is underfull (no children)", stored: 0, min: null };
      if (kids.reduce((sum, kid) => sum + kid.weight, 0) !== weight) return { error: "a cached subtree weight is stale", stored: 0, min: null };
      let total = 0;
      let min: number[] | null = null;
      let ysetTotal = 0;
      let ysetSum = 0;
      let lower = low;
      for (let index = 0; index < kids.length; index++) {
        const kid = kids[index] as Kid;
        const upper = index === kids.length - 1 ? high : kid.sep;
        if (index < kids.length - 1) {
          if (lower !== null && compareKeys(kid.sep, lower) <= 0) return { error: "slab boundaries are out of order", stored: 0, min: null };
          if (high !== null && compareKeys(kid.sep, high) > 0) return { error: "a slab boundary lies outside its node", stored: 0, min: null };
        } else if (compareKeys(kid.sep, INF) !== 0) {
          return { error: "the last slab boundary is not open", stored: 0, min: null };
        }
        if (kid.yset >= 0) {
          const claimed = claimAll([kid.yset]);
          if (claimed !== undefined) return { error: claimed, stored: 0, min: null };
        }
        const yset = this._readYset(kid, true);
        if (yset.length !== kid.ycount || yset.length > this._B || (kid.yset >= 0) !== (yset.length > 0)) {
          return { error: "a cached Y-set summary is stale", stored: 0, min: null };
        }
        for (let position = 0; position < yset.length; position++) {
          const p = yset[position] as Pt;
          if (!inRange(xkey(p), lower, upper)) return { error: "a Y-set point lies outside its child's slab", stored: 0, min: null };
          if (position > 0 && comparePriority(yset[position - 1] as Pt, p) >= 0) return { error: "a Y-set is out of order", stored: 0, min: null };
          count(p);
          ysetTotal++;
          ysetSum += p[2];
        }
        const ymin = yset.length > 0 ? prio(yset[0] as Pt) : NONE;
        const ymax = yset.length > 0 ? prio(yset[yset.length - 1] as Pt) : NONE;
        if (compareKeys(ymin, kid.ymin) !== 0 || compareKeys(ymax, kid.ymax) !== 0) return { error: "a cached Y-set summary is stale", stored: 0, min: null };
        if (kid.ycount < this._B && kid.below !== 0) return { error: "a non-full Y-set has points stored below it", stored: 0, min: null };
        const child = visit(kid.id, level - 1, lower, upper, kid.weight);
        if (child.error !== undefined) return child;
        if (child.stored !== kid.below) return { error: "a cached below-count is stale", stored: 0, min: null };
        if (child.min !== null && compareKeys(child.min, kid.ymax) <= 0) return { error: "a point below a Y-set is lower than the Y-set", stored: 0, min: null };
        total += kid.ycount + kid.below;
        for (const candidate of [yset.length > 0 ? ymin : null, child.min]) {
          if (candidate !== null && (min === null || compareKeys(candidate, min) < 0)) min = candidate;
        }
        lower = upper;
      }
      const members = this._sweep.inspect(node.qs, seen);
      if (typeof members === "string") return { error: members, stored: 0, min: null };
      if (members.length !== ysetTotal || members.reduce((sum, p) => sum + p[2], 0) !== ysetSum) {
        return { error: "a query structure disagrees with its Y-sets", stored: 0, min: null };
      }
      return { stored: total, min };
    };
    if (this._root >= 0) {
      const result = visit(this._root, this._rootLevel, null, null, this._rootWeight);
      if (result.error !== undefined) return result.error;
    } else if (this._live !== 0) {
      return "points are recorded but the tree is empty";
    }
    if (treeCount !== indexCount || treeSum !== indexSum || treeSquares !== indexSquares) {
      return `the tree holds ${treeCount} points but the index holds ${indexCount}`;
    }
    if (keyCount !== this._live + this._dead) return "the key count does not match the live and dead points";
    if (this._live > 0 && this._dead > this._live) return "deletions outnumber live points without a rebuild";
    if (seen.size !== this._pager.blocks) return `${this._pager.blocks} blocks are allocated but ${seen.size} are reachable`;
    message = undefined;
    return message;
  }
}

function positionOf(yset: Pt[], p: Pt): number {
  let position = 0;
  while (position < yset.length && comparePriority(yset[position] as Pt, p) < 0) position++;
  return position;
}

function encodeKid(kid: Kid): unknown[] {
  return [kid.id, ...kid.sep, kid.weight, kid.yset, kid.ycount, ...kid.ymin, ...kid.ymax, kid.below];
}

function decodeKid(item: unknown, block: number): Kid {
  if (
    !Array.isArray(item) ||
    item.length !== 14 ||
    !item.every((value) => typeof value === "number") ||
    !Number.isInteger(item[0]) ||
    !Number.isInteger(item[4]) ||
    !Number.isInteger(item[5]) ||
    !Number.isInteger(item[6]) ||
    !Number.isInteger(item[13])
  ) {
    throw new TypeError(`invalid block payload in block ${block}: malformed child record`);
  }
  return {
    id: item[0] as number,
    sep: item.slice(1, 4) as number[],
    weight: item[4] as number,
    yset: item[5] as number,
    ycount: item[6] as number,
    ymin: item.slice(7, 10) as number[],
    ymax: item.slice(10, 13) as number[],
    below: item[13] as number,
  };
}
