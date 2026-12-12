import { compareKeys, externalSorted } from "./pager.ts";
import type { Key, Pager } from "./pager.ts";

/** A point `[x, y, seq, value]`. */
export type Pt = [number, number, number, unknown];

/** `[headerId, bufferId, bufferCount]`; ids are -1 when absent. */
export type SweepDesc = [number, number, number];

export const EMPTY_SWEEP: SweepDesc = [-1, -1, 0];

const HEADER = "QH";
const PRIORITY = "QP";
const SLAB = "QS";
const BUFFER = "QB";

/** x-order key `[x, y, seq]`. */
export const xkey = (p: Pt): number[] => [p[0], p[1], p[2]];
/** Priority order `(y, x, seq)`: "lower" points come first. */
export function comparePriority(left: Pt, right: Pt): number {
  return left[1] - right[1] || left[0] - right[0] || left[2] - right[2];
}

export function asPoint(value: unknown, where: string): Pt {
  if (
    !Array.isArray(value) ||
    value.length !== 4 ||
    typeof value[0] !== "number" ||
    typeof value[1] !== "number" ||
    !Number.isInteger(value[2])
  ) {
    throw new TypeError(`invalid block payload: malformed point in ${where}`);
  }
  return value as Pt;
}

export function asSweepDesc(value: unknown, where: string): SweepDesc {
  if (!Array.isArray(value) || value.length !== 3 || !value.every((item) => Number.isInteger(item))) {
    throw new TypeError(`invalid block payload: malformed query-structure descriptor in ${where}`);
  }
  return value.slice() as SweepDesc;
}

interface Entry {
  id: number;
  lo: number[];
  hi: number[];
  createdY: number;
  retiredY: number;
}

interface Header {
  count: number;
  priority: number[];
  entries: Entry[];
  chain: number[];
}

/**
 * The query structure of one external-priority-search-tree node (Arge,
 * Samoladas, and Vitter): the `K = O(B^2)` points of the node's children's
 * Y-sets, answering `x in [lo, hi], y <= yMax` in `O(1 + k/B)` transfers.
 *
 * It is built by sweeping a horizontal line downward. The points are first cut
 * by x into slabs of `B` and each slab is written to a block. As the line
 * passes points, a slab's count of points *below* the line drops; whenever two
 * adjacent slabs together hold fewer than `max(1, floor(B/2))` such points they
 * are merged into a new block holding exactly those points. A catalog records
 * each block's x-range and the `y` interval during which it is active. For a
 * query, the active blocks at `yMax` partition the x-axis and every two
 * adjacent ones hold at least `B/2` answers, so the blocks overlapping the
 * x-range (all read) cost `O(1 + k/B)`. There are at most `2K/B` blocks.
 *
 * Updates go to a one-block buffer that queries consult; when it is full the
 * owner rebuilds the structure (`O(K/B)` transfers by merging the buffer into
 * the stored priority-ordered array), i.e. `O(1)` amortized per update.
 */
export class Sweep {
  private readonly _pager: Pager;
  private readonly _B: number;

  constructor(pager: Pager) {
    this._pager = pager;
    this._B = pager.B;
  }

  /** Reports the stored points with `lo <= xkey <= hi` and `y <= yMax`. */
  query(desc: SweepDesc, lo: Key, hi: Key, yMax: number, visit: (point: Pt) => void): void {
    const pending = this._readBuffer(desc, false);
    const inside = (p: Pt): boolean => p[1] <= yMax && compareKeys(xkey(p), lo) >= 0 && compareKeys(xkey(p), hi) <= 0;
    for (const point of pending.values()) {
      if (point !== null && inside(point)) visit(point);
    }
    if (desc[0] < 0) return;
    const header = this._readHeader(desc[0], false);
    for (const entry of header.entries) {
      if (!(entry.createdY > yMax && yMax >= entry.retiredY)) continue;
      if (compareKeys(entry.lo, hi) > 0 || compareKeys(entry.hi, lo) <= 0) continue;
      for (const raw of this._pager.read(entry.id, SLAB, false).items) {
        const point = asPoint(raw, `block ${entry.id}`);
        if (!pending.has(point[2]) && inside(point)) visit(point);
      }
    }
  }

  /**
   * Applies a batch of updates (`[point, null]` inserts, `[null, seq]`
   * deletes) whose effect `xOrdered` already reflects. They are buffered; when
   * the buffer would reach `B` the structure is rebuilt instead, `O(K/B)`
   * transfers by merging the buffer into the stored priority-ordered array.
   */
  update(desc: SweepDesc, ops: Array<[Pt | null, number | null]>, xOrdered: () => Iterable<Pt>): SweepDesc {
    const items: unknown[] = desc[1] >= 0 ? this._pager.read(desc[1], BUFFER, false).items.slice() : [];
    for (const [insert, removeSeq] of ops) items.push(insert !== null ? [1, ...insert] : [0, removeSeq]);
    if (items.length < this._B) {
      const buffer = desc[1] >= 0 ? desc[1] : this._pager.allocate();
      this._pager.write(buffer, BUFFER, -1, null, items);
      return [desc[0], buffer, items.length];
    }
    if (desc[1] >= 0) this._pager.free(desc[1]);
    return this._rebuild(desc[0], parseBuffer(items, desc[1]), xOrdered);
  }

  /** Builds a structure from scratch over `xOrdered` (sorting by priority), freeing `desc`. */
  rebuildFresh(desc: SweepDesc, xOrdered: () => Iterable<Pt>): SweepDesc {
    this.free(desc);
    return this._build(xOrdered, externalSorted(this._pager, xOrdered(), comparePriority));
  }

  private _rebuild(head: number, pending: Map<number, Pt | null>, xOrdered: () => Iterable<Pt>): SweepDesc {
    const inserts = [...pending.values()].filter((point): point is Pt => point !== null).sort(comparePriority);
    const pager = this._pager;
    const header = head >= 0 ? this._readHeader(head, false) : null;
    if (header !== null) {
      pager.freeChain(header.chain);
      for (const entry of header.entries) pager.free(entry.id);
    }
    function* merged(): Generator<Pt> {
      let next = 0;
      if (header !== null) {
        let remaining = header.count;
        for (const id of header.priority) {
          const image = pager.read(id, PRIORITY, false);
          pager.free(id);
          for (const raw of image.items) {
            if (remaining-- <= 0) break;
            const point = asPoint(raw, `block ${id}`);
            if (pending.has(point[2])) continue;
            while (next < inserts.length && comparePriority(inserts[next] as Pt, point) < 0) yield inserts[next++] as Pt;
            yield point;
          }
        }
      }
      while (next < inserts.length) yield inserts[next++] as Pt;
    }
    return this._build(xOrdered, merged());
  }

  /** Frees every block without reading points. */
  free(desc: SweepDesc): void {
    if (desc[1] >= 0) this._pager.free(desc[1]);
    if (desc[0] >= 0) {
      const header = this._readHeader(desc[0], false);
      this._pager.freeChain(header.chain);
      for (const id of header.priority) this._pager.free(id);
      for (const entry of header.entries) this._pager.free(entry.id);
    }
  }

  /** Uncounted: the current point set (net of the buffer), or an error message. Claims blocks in `seen`. */
  inspect(desc: SweepDesc, seen: Set<number>): Pt[] | string {
    const claim = (id: number): boolean => {
      if (seen.has(id)) return false;
      seen.add(id);
      return true;
    };
    const pending = this._readBuffer(desc, true);
    if (desc[1] >= 0) {
      if (!claim(desc[1])) return `block ${desc[1]} is referenced twice`;
      const size = this._pager.read(desc[1], BUFFER, true).items.length;
      if (size !== desc[2] || size >= this._B) return "the query-structure buffer count is stale";
    } else if (desc[2] !== 0) {
      return "the query-structure buffer count is stale";
    }
    const result: Pt[] = [];
    if (desc[0] >= 0) {
      const header = this._readHeader(desc[0], true);
      for (const id of [...header.chain, ...header.priority, ...header.entries.map((entry) => entry.id)]) {
        if (!claim(id)) return `block ${id} is referenced twice`;
      }
      const stored: Pt[] = [];
      for (const id of header.priority) {
        for (const raw of this._pager.read(id, PRIORITY, true).items) stored.push(asPoint(raw, `block ${id}`));
      }
      if (stored.length !== header.count || header.priority.length !== Math.ceil(header.count / this._B)) {
        return "the query structure's priority array is truncated";
      }
      for (let index = 1; index < stored.length; index++) {
        if (comparePriority(stored[index - 1] as Pt, stored[index] as Pt) >= 0) return "the query structure's priority array is out of order";
      }
      const seqs = new Set(stored.map((point) => point[2]));
      let initial = 0;
      for (const entry of header.entries) {
        if (!(entry.createdY >= entry.retiredY)) return "a query-structure block has an empty lifetime";
        const points = this._pager.read(entry.id, SLAB, true).items.map((raw) => asPoint(raw, `block ${entry.id}`));
        for (const point of points) {
          if (!seqs.has(point[2])) return "a query-structure block holds an unknown point";
          if (compareKeys(xkey(point), entry.lo) < 0 || compareKeys(xkey(point), entry.hi) >= 0) return "a query-structure block holds a point outside its slab";
          if (point[1] >= entry.createdY) return "a query-structure block holds a point above its creation line";
        }
        if (entry.createdY === Infinity) initial += points.length;
      }
      if (initial !== stored.length) return "the query structure's initial slabs do not cover its points";
      for (const point of stored) if (!pending.has(point[2])) result.push(point);
    }
    for (const point of pending.values()) if (point !== null) result.push(point);
    return result;
  }

  private _build(xOrdered: () => Iterable<Pt>, priorityAscending: Iterable<Pt>): SweepDesc {
    const pager = this._pager;
    const B = this._B;
    // 1. The priority-ordered array.
    const priority: number[] = [];
    let buffer: unknown[] = [];
    let count = 0;
    for (const point of priorityAscending) {
      buffer.push(point);
      count++;
      if (buffer.length === B) {
        const id = pager.allocate();
        pager.write(id, PRIORITY, -1, null, buffer);
        priority.push(id);
        buffer = [];
      }
    }
    if (buffer.length > 0) {
      const id = pager.allocate();
      pager.write(id, PRIORITY, -1, null, buffer);
      priority.push(id);
    }
    if (count === 0) return EMPTY_SWEEP.slice() as SweepDesc;
    // 2. Initial slabs of B points by x.
    const lows: number[][] = [];
    const counts: number[] = [];
    const entries: Entry[] = [];
    const current: number[] = [];
    let slab: Pt[] = [];
    const flush = (): void => {
      const id = pager.allocate();
      pager.write(id, SLAB, -1, null, slab);
      const lo = lows.length === 0 ? [-Infinity, -Infinity, -Infinity] : xkey(slab[0] as Pt);
      lows.push(lo);
      counts.push(slab.length);
      current.push(entries.length);
      entries.push({ id, lo, hi: [Infinity, Infinity, Infinity], createdY: Infinity, retiredY: -Infinity });
      slab = [];
    };
    let seenX = 0;
    for (const point of xOrdered()) {
      slab.push(point);
      seenX++;
      if (slab.length === B) flush();
    }
    if (slab.length > 0) flush();
    if (seenX !== count) throw new Error("internal: query-structure inputs disagree");
    for (let index = 0; index + 1 < entries.length; index++) {
      (entries[index] as Entry).hi = (lows[index + 1] as number[]).slice();
    }
    // 3. Sweep downward; slabs are runs of initial slabs (union-find on their first index).
    const S = lows.length;
    const parent = Array.from({ length: S }, (_, index) => index);
    const find = (index: number): number => {
      let root = index;
      while (parent[root] !== root) root = parent[root] as number;
      while (parent[index] !== root) {
        const next = parent[index] as number;
        parent[index] = root;
        index = next;
      }
      return root;
    };
    const nextOf = Array.from({ length: S }, (_, index) => (index + 1 < S ? index + 1 : -1));
    const prevOf = Array.from({ length: S }, (_, index) => index - 1);
    const slabOf = (point: Pt): number => {
      const key = xkey(point);
      let low = 0;
      let high = S - 1;
      while (low < high) {
        const middle = (low + high + 1) >> 1;
        if (compareKeys(lows[middle] as number[], key) <= 0) low = middle;
        else high = middle - 1;
      }
      return find(low);
    };
    const threshold = Math.max(1, Math.floor(B / 2));
    const touched = new Set<number>();
    const settle = (y: number): void => {
      const work = [...touched];
      touched.clear();
      while (work.length > 0) {
        const a = find(work.pop() as number);
        for (const b of [prevOf[a] as number, nextOf[a] as number]) {
          if (b < 0) continue;
          const left = Math.min(a, b) === a ? a : b;
          const right = left === a ? b : a;
          if ((counts[left] as number) + (counts[right] as number) >= threshold) continue;
          const keep: Pt[] = [];
          for (const which of [left, right]) {
            const entry = entries[current[which] as number] as Entry;
            for (const raw of pager.read(entry.id, SLAB, false).items) {
              const point = asPoint(raw, `block ${entry.id}`);
              if (point[1] < y) keep.push(point);
            }
            entry.retiredY = y;
          }
          const id = pager.allocate();
          pager.write(id, SLAB, -1, null, keep);
          const leftEntry = entries[current[left] as number] as Entry;
          const rightEntry = entries[current[right] as number] as Entry;
          parent[right] = left;
          counts[left] = (counts[left] as number) + (counts[right] as number);
          nextOf[left] = nextOf[right] as number;
          if ((nextOf[right] as number) >= 0) prevOf[nextOf[right] as number] = left;
          current[left] = entries.length;
          entries.push({ id, lo: leftEntry.lo, hi: rightEntry.hi, createdY: y, retiredY: -Infinity });
          work.push(left);
          break;
        }
      }
    };
    let groupY = Number.NaN;
    for (let block = priority.length - 1; block >= 0; block--) {
      const items = pager.read(priority[block] as number, PRIORITY, false).items;
      for (let index = items.length - 1; index >= 0; index--) {
        const point = asPoint(items[index], `block ${priority[block]}`);
        if (point[1] !== groupY) {
          if (touched.size > 0) settle(groupY);
          groupY = point[1];
        }
        const s = slabOf(point);
        counts[s] = (counts[s] as number) - 1;
        touched.add(s);
      }
    }
    if (touched.size > 0) settle(groupY);
    // Transient blocks (created and retired at the same line) are never active: drop them.
    const kept: Entry[] = [];
    for (const entry of entries) {
      if (entry.createdY === entry.retiredY) pager.free(entry.id);
      else kept.push(entry);
    }
    const items: unknown[] = [[count, priority.length], ...priority];
    for (const entry of kept) items.push([entry.id, ...entry.lo, ...entry.hi, entry.createdY, entry.retiredY]);
    const chain = pager.newChain(HEADER, null, items);
    return [chain[0] as number, -1, 0];
  }

  private _readBuffer(desc: SweepDesc, peek: boolean): Map<number, Pt | null> {
    if (desc[1] < 0) return new Map();
    return parseBuffer(this._pager.read(desc[1], BUFFER, peek).items, desc[1]);
  }

  private _readHeader(head: number, peek: boolean): Header {
    const { items, chain } = this._pager.readChain(head, HEADER, peek);
    const first = items[0];
    if (!Array.isArray(first) || first.length !== 2 || !first.every((value) => Number.isInteger(value))) {
      throw new TypeError(`invalid block payload in block ${head}: malformed query-structure header`);
    }
    const [count, blocks] = first as [number, number];
    const priority = items.slice(1, 1 + blocks);
    if (priority.length !== blocks || !priority.every((id) => Number.isInteger(id))) {
      throw new TypeError(`invalid block payload in block ${head}: malformed query-structure header`);
    }
    const entries = items.slice(1 + blocks).map((raw) => {
      if (!Array.isArray(raw) || raw.length !== 9 || !raw.every((value) => typeof value === "number") || !Number.isInteger(raw[0])) {
        throw new TypeError(`invalid block payload in block ${head}: malformed query-structure catalog`);
      }
      return { id: raw[0], lo: raw.slice(1, 4), hi: raw.slice(4, 7), createdY: raw[7], retiredY: raw[8] } as Entry;
    });
    return { count, priority: priority as number[], entries, chain };
  }
}

function parseBuffer(items: unknown[], block: number): Map<number, Pt | null> {
  const pending = new Map<number, Pt | null>();
  for (const raw of items) {
    if (!Array.isArray(raw) || (raw[0] !== 0 && raw[0] !== 1)) {
      throw new TypeError(`invalid block payload in block ${block}: malformed buffered update`);
    }
    if (raw[0] === 1) {
      const point = asPoint(raw.slice(1), `block ${block}`);
      pending.set(point[2], point);
    } else {
      if (raw.length !== 2 || !Number.isInteger(raw[1])) throw new TypeError(`invalid block payload in block ${block}: malformed buffered update`);
      pending.set(raw[1] as number, null);
    }
  }
  return pending;
}
