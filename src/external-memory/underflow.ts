import type { Pager } from "./pager.ts";

/**
 * One member of a small multislab list: `[l, r, lo, hi, seq, value]`, the
 * multislab `[l, r]` (slab indices) and the interval it belongs to.
 */
export type SlabItem = [number, number, number, number, number, unknown];

/** `[headerId, bufferId, bufferCount]`; ids are -1 when absent. */
export type UnderflowDesc = [number, number, number];

export const EMPTY_UNDERFLOW: UnderflowDesc = [-1, -1, 0];

const HEADER = "UH";
const ARRAY = "UA";
const CHECKPOINT = "UC";
const BUFFER = "UB";

/** O(1): orders slab items by `(l, r, seq)`. */
export function compareSlabItems(left: SlabItem, right: SlabItem): number {
  return left[0] - right[0] || left[1] - right[1] || left[4] - right[4];
}

function asItem(value: unknown, where: string): SlabItem {
  if (
    !Array.isArray(value) ||
    value.length !== 6 ||
    !Number.isInteger(value[0]) ||
    !Number.isInteger(value[1]) ||
    typeof value[2] !== "number" ||
    typeof value[3] !== "number" ||
    !Number.isInteger(value[4])
  ) {
    throw new TypeError(`invalid block payload: malformed multislab item in ${where}`);
  }
  return value as SlabItem;
}

/** O(1): checks and copies an underflow descriptor read from a block. */
export function asUnderflowDesc(value: unknown, where: string): UnderflowDesc {
  if (!Array.isArray(value) || value.length !== 3 || !value.every((item) => Number.isInteger(item))) {
    throw new TypeError(`invalid block payload: malformed underflow descriptor in ${where}`);
  }
  return value.slice() as UnderflowDesc;
}

interface Header {
  count: number;
  slabs: number;
  rowStart: number[];
  array: number[];
  checkpoints: Array<{ c: number; length: number; blocks: number[] }>;
  chain: number[];
}

/**
 * The Arge–Vitter *underflow structure* of one interval-tree node: the members
 * of every multislab list with fewer than `B` intervals, stored together so a
 * stabbing query does not pay a block per small list. A query for slab `t`
 * reports the members with `l <= t <= r` in `O(1 + k/B)` transfers.
 *
 * It is a static corner structure plus a one-block update buffer:
 *
 * - the *L-array*: all members ordered by `(l, r, seq)`, packed in blocks;
 * - *checkpoints* `c_0 = 0 < c_1 < ...`: for each, the answer `A_c` (members
 *   with `l <= c <= r`) stored explicitly — first the members with `r` beyond
 *   the next checkpoint, then the rest by `r` descending.
 *
 * A query for `t` with checkpoint `c <= t` scans the prefix of `A_c` with
 * `r >= t` and the L-array members with `c < l <= t`. Slab `s` becomes a
 * checkpoint when the members born and dead strictly after the previous
 * checkpoint (`c < l <= r < s`), which that scan would read in vain, outnumber
 * `|A_s|`; so every query reads `O(1 + k/B)` blocks, and since those wasted
 * sets are disjoint the arrays total `O(U/B + slabs)` blocks.
 *
 * Updates go to the buffer (at most `B` operations, consulted by every query);
 * a full buffer triggers a rebuild in `O(slabs^2 + U/B)` transfers, which is
 * `O(B)` for the interval tree's `slabs = O(sqrt B)` and `U = O(B^2)`, i.e.
 * `O(1)` amortized per update. Working memory is `O(B + slabs^2)`.
 */
export class Underflow {
  private readonly _pager: Pager;
  private readonly _B: number;

  constructor(pager: Pager) {
    this._pager = pager;
    this._B = pager.B;
  }

  /** Reports every member with `l <= t <= r` (net of buffered updates). */
  query(desc: UnderflowDesc, t: number, visit: (item: SlabItem) => void): void {
    const pending = this._readBuffer(desc, false);
    const touched = new Set<number>();
    for (const [seq, item] of pending) {
      touched.add(seq);
      if (item !== null && item[0] <= t && t <= item[1]) visit(item);
    }
    if (desc[0] < 0) return;
    const header = this._readHeader(desc[0], false);
    let checkpoint = header.checkpoints[0];
    for (const candidate of header.checkpoints) {
      if (candidate.c <= t) checkpoint = candidate;
    }
    if (checkpoint === undefined) return;
    const emit = (item: SlabItem): void => {
      if (!touched.has(item[4])) visit(item);
    };
    // The prefix of A_c with r >= t.
    scanPacked(this._pager, CHECKPOINT, checkpoint.blocks, 0, checkpoint.length, (item) => {
      if (item[1] < t) return false;
      emit(item);
      return true;
    });
    // L-array members with c < l <= t.
    const start = header.rowStart[Math.min(checkpoint.c + 1, header.slabs)] as number;
    const end = header.rowStart[Math.min(t + 1, header.slabs)] as number;
    scanPacked(this._pager, ARRAY, header.array, start, end, (item) => {
      if (item[1] >= t) emit(item);
      return true;
    });
  }

  /** O(1) amortized: buffers an insertion (`item`) or a deletion (`[l, r, seq]`). Returns the new descriptor. */
  update(desc: UnderflowDesc, slabs: number, insert: SlabItem | null, remove: [number, number, number] | null): UnderflowDesc {
    const op = insert !== null ? [1, ...insert] : [0, ...(remove as [number, number, number])];
    let buffer = desc[1];
    let items: unknown[] = [];
    if (buffer < 0) {
      buffer = this._pager.allocate();
    } else {
      items = this._pager.read(buffer, BUFFER, false).items.slice();
    }
    items.push(op);
    this._pager.write(buffer, BUFFER, -1, null, items);
    const next: UnderflowDesc = [desc[0], buffer, items.length];
    if (items.length >= this._B) {
      return this.build(this.drain(next), slabs);
    }
    return next;
  }

  /**
   * Yields every current member in `(l, r, seq)` order and frees the
   * structure's blocks as it goes (`O(U/B + 1)` transfers).
   */
  *drain(desc: UnderflowDesc): Generator<SlabItem> {
    const pending = this._readBuffer(desc, false);
    if (desc[1] >= 0) this._pager.free(desc[1]);
    const inserts: SlabItem[] = [];
    for (const item of pending.values()) {
      if (item !== null) inserts.push(item);
    }
    inserts.sort(compareSlabItems);
    let next = 0;
    if (desc[0] >= 0) {
      const header = this._readHeader(desc[0], false);
      this._pager.freeChain(header.chain);
      for (const checkpoint of header.checkpoints) {
        for (const id of checkpoint.blocks) this._pager.free(id);
      }
      let remaining = header.count;
      for (const id of header.array) {
        const image = this._pager.read(id, ARRAY, false);
        this._pager.free(id);
        for (const raw of image.items) {
          if (remaining-- <= 0) break;
          const item = asItem(raw, `block ${id}`);
          if (pending.has(item[4])) continue;
          while (next < inserts.length && compareSlabItems(inserts[next] as SlabItem, item) < 0) yield inserts[next++] as SlabItem;
          yield item;
        }
      }
    }
    while (next < inserts.length) yield inserts[next++] as SlabItem;
  }

  /** Frees every block without reading the members (`O(1 + U/B^2)` transfers). */
  free(desc: UnderflowDesc): void {
    if (desc[1] >= 0) this._pager.free(desc[1]);
    if (desc[0] >= 0) {
      const header = this._readHeader(desc[0], false);
      this._pager.freeChain(header.chain);
      for (const id of header.array) this._pager.free(id);
      for (const checkpoint of header.checkpoints) {
        for (const id of checkpoint.blocks) this._pager.free(id);
      }
    }
  }

  /** Builds a structure over `slabs` slabs from members sorted by `(l, r, seq)`. */
  build(items: Iterable<SlabItem>, slabs: number): UnderflowDesc {
    const builder = new UnderflowBuilder(this._pager, slabs);
    for (const item of items) builder.push(item);
    return builder.finish();
  }

  builder(slabs: number): UnderflowBuilder {
    return new UnderflowBuilder(this._pager, slabs);
  }

  /**
   * Uncounted inspection: checks the arrays against the L-array and returns
   * the current members (net of the buffer), or an error message.
   */
  inspect(desc: UnderflowDesc, slabs: number, seen: Set<number>): SlabItem[] | string {
    const claim = (id: number): boolean => {
      if (seen.has(id)) return false;
      seen.add(id);
      return true;
    };
    const pending = this._readBuffer(desc, true);
    if (desc[1] >= 0) {
      if (!claim(desc[1])) return `block ${desc[1]} is referenced twice`;
      if (desc[2] !== pendingSize(this._pager, desc[1])) return "the underflow buffer count is stale";
      if (desc[2] >= this._B) return "the underflow buffer is overfull";
    } else if (desc[2] !== 0) {
      return "the underflow buffer count is stale";
    }
    const members: SlabItem[] = [];
    if (desc[0] >= 0) {
      const header = this._readHeader(desc[0], true);
      for (const id of [...header.chain, ...header.array, ...header.checkpoints.flatMap((cp) => cp.blocks)]) {
        if (!claim(id)) return `block ${id} is referenced twice`;
      }
      if (header.slabs !== slabs) return "the underflow structure has the wrong slab count";
      const all: SlabItem[] = [];
      scanPacked(this._pager, ARRAY, header.array, 0, header.count, (item) => {
        all.push(item);
        return true;
      }, true);
      if (all.length !== header.count) return "the underflow L-array is truncated";
      if (header.array.length !== Math.ceil(header.count / this._B)) return "the underflow L-array has the wrong block count";
      for (let index = 0; index < all.length; index++) {
        const item = all[index] as SlabItem;
        if (item[0] < 0 || item[1] < item[0] || item[1] >= slabs) return "an underflow member has an invalid multislab";
        if (index > 0 && compareSlabItems(all[index - 1] as SlabItem, item) >= 0) return "the underflow L-array is out of order";
      }
      for (let l = 0; l <= slabs; l++) {
        const expected = all.findIndex((item) => item[0] >= l);
        if (header.rowStart[l] !== (expected < 0 ? all.length : expected)) return "an underflow row offset is stale";
      }
      const cps = header.checkpoints;
      if (cps.length === 0 || (cps[0] as { c: number }).c !== 0) return "the underflow structure has no checkpoint at slab 0";
      for (let index = 0; index < cps.length; index++) {
        const cp = cps[index] as { c: number; length: number; blocks: number[] };
        const nextC = index + 1 < cps.length ? (cps[index + 1] as { c: number }).c : slabs;
        if (index > 0 && cp.c <= (cps[index - 1] as { c: number }).c) return "underflow checkpoints are out of order";
        const stored: SlabItem[] = [];
        scanPacked(this._pager, CHECKPOINT, cp.blocks, 0, cp.length, (item) => {
          stored.push(item);
          return true;
        }, true);
        const expected = all.filter((item) => item[0] <= cp.c && cp.c <= item[1]);
        if (stored.length !== expected.length || cp.blocks.length !== Math.ceil(cp.length / this._B)) {
          return "an underflow checkpoint answer is stale";
        }
        const seqs = new Set(expected.map((item) => item[4]));
        let tail = false;
        for (let position = 0; position < stored.length; position++) {
          const item = stored[position] as SlabItem;
          if (!seqs.has(item[4])) return "an underflow checkpoint answer is stale";
          const inTail = item[1] < nextC;
          if (tail && !inTail) return "an underflow checkpoint answer is out of order";
          if (inTail && tail && (stored[position - 1] as SlabItem)[1] < item[1]) return "an underflow checkpoint answer is out of order";
          tail = tail || inTail;
        }
      }
      for (const item of all) {
        if (!pending.has(item[4])) members.push(item);
      }
    }
    for (const item of pending.values()) {
      if (item !== null) members.push(item);
    }
    return members;
  }

  private _readBuffer(desc: UnderflowDesc, peek: boolean): Map<number, SlabItem | null> {
    const pending = new Map<number, SlabItem | null>();
    if (desc[1] < 0) return pending;
    for (const raw of this._pager.read(desc[1], BUFFER, peek).items) {
      if (!Array.isArray(raw) || (raw[0] !== 0 && raw[0] !== 1)) {
        throw new TypeError(`invalid block payload in block ${desc[1]}: malformed buffered update`);
      }
      if (raw[0] === 1) {
        const item = asItem(raw.slice(1), `block ${desc[1]}`);
        pending.set(item[4], item);
      } else {
        if (raw.length !== 4 || !Number.isInteger(raw[3])) {
          throw new TypeError(`invalid block payload in block ${desc[1]}: malformed buffered update`);
        }
        pending.set(raw[3] as number, null);
      }
    }
    return pending;
  }

  private _readHeader(head: number, peek: boolean): Header {
    const { items, chain } = this._pager.readChain(head, HEADER, peek);
    const numbers = items as number[];
    if (!numbers.every((value) => Number.isInteger(value)) || numbers.length < 4) {
      throw new TypeError(`invalid block payload in block ${head}: malformed underflow header`);
    }
    let at = 0;
    const take = (): number => {
      if (at >= numbers.length) throw new TypeError(`invalid block payload in block ${head}: truncated underflow header`);
      return numbers[at++] as number;
    };
    const count = take();
    const slabs = take();
    const arrayBlocks = take();
    const checkpointCount = take();
    const rowStart: number[] = [];
    for (let l = 0; l <= slabs; l++) rowStart.push(take());
    const array: number[] = [];
    for (let index = 0; index < arrayBlocks; index++) array.push(take());
    const checkpoints: Header["checkpoints"] = [];
    for (let index = 0; index < checkpointCount; index++) {
      const c = take();
      const length = take();
      const blockCount = take();
      const blocks: number[] = [];
      for (let block = 0; block < blockCount; block++) blocks.push(take());
      checkpoints.push({ c, length, blocks });
    }
    if (at !== numbers.length) throw new TypeError(`invalid block payload in block ${head}: trailing underflow header`);
    return { count, slabs, rowStart, array, checkpoints, chain };
  }
}

function pendingSize(pager: Pager, id: number): number {
  return pager.read(id, BUFFER, true).items.length;
}

/** Reads positions `[start, end)` of a packed array of blocks until `visit` returns false. */
function scanPacked(
  pager: Pager,
  tag: string,
  blocks: number[],
  start: number,
  end: number,
  visit: (item: SlabItem) => boolean,
  peek = false,
): void {
  const B = pager.B;
  let position = start;
  while (position < end) {
    const blockIndex = Math.floor(position / B);
    const id = blocks[blockIndex];
    if (id === undefined) return;
    const image = pager.read(id, tag, peek);
    for (let offset = position - blockIndex * B; offset < image.items.length && position < end; offset++, position++) {
      if (!visit(asItem(image.items[offset], `block ${id}`))) return;
    }
    if (position < (blockIndex + 1) * B && position < end) return;
  }
}

/** Packed sequential writer (all blocks full except the last). */
class PackedWriter {
  readonly blocks: number[] = [];
  length = 0;
  private _buffer: unknown[] = [];

  private readonly _pager: Pager;
  private readonly _tag: string;

  constructor(pager: Pager, tag: string) {
    this._pager = pager;
    this._tag = tag;
  }

  push(item: SlabItem): void {
    this._buffer.push(item);
    this.length++;
    if (this._buffer.length === this._pager.B) this._flush();
  }

  finish(): void {
    if (this._buffer.length > 0) this._flush();
  }

  private _flush(): void {
    const id = this._pager.allocate();
    this._pager.write(id, this._tag, -1, null, this._buffer);
    this.blocks.push(id);
    this._buffer = [];
  }
}

/** Streaming builder: members arrive in `(l, r, seq)` order. */
export class UnderflowBuilder {
  private readonly _pager: Pager;
  private readonly _slabs: number;
  private readonly _array: PackedWriter;
  /** Offset and length of every nonempty cell, keyed `l * slabs + r`. */
  private readonly _cells = new Map<number, [number, number]>();
  private _last: SlabItem | null = null;

  constructor(pager: Pager, slabs: number) {
    this._pager = pager;
    this._slabs = slabs;
    this._array = new PackedWriter(pager, ARRAY);
  }

  push(item: SlabItem): void {
    if (this._last !== null && compareSlabItems(this._last, item) >= 0) {
      throw new Error("internal: underflow members out of order");
    }
    if (item[0] < 0 || item[1] < item[0] || item[1] >= this._slabs) {
      throw new Error("internal: underflow member outside the slab range");
    }
    this._last = item;
    const cell = item[0] * this._slabs + item[1];
    const entry = this._cells.get(cell);
    if (entry === undefined) this._cells.set(cell, [this._array.length, 1]);
    else entry[1]++;
    this._array.push(item);
  }

  finish(): UnderflowDesc {
    this._array.finish();
    const count = this._array.length;
    if (count === 0) return EMPTY_UNDERFLOW.slice() as UnderflowDesc;
    const S = this._slabs;
    const cells = [...this._cells.entries()].map(([cell, [offset, length]]) => ({
      l: Math.floor(cell / S),
      r: cell % S,
      offset,
      length,
    }));
    const answer = (s: number): number => cells.reduce((sum, cell) => sum + (cell.l <= s && s <= cell.r ? cell.length : 0), 0);
    const wasted = (c: number, s: number): number =>
      cells.reduce((sum, cell) => sum + (cell.l > c && cell.r < s ? cell.length : 0), 0);
    const chosen = [0];
    for (let s = 1; s < S; s++) {
      if (wasted(chosen[chosen.length - 1] as number, s) > answer(s)) chosen.push(s);
    }
    // Random access into the new L-array, caching the last block read.
    let cachedId = -1;
    let cachedItems: unknown[] = [];
    const B = this._pager.B;
    const copy = (writer: PackedWriter, offset: number, length: number): void => {
      for (let position = offset; position < offset + length; position++) {
        const id = this._array.blocks[Math.floor(position / B)] as number;
        if (id !== cachedId) {
          cachedItems = this._pager.read(id, ARRAY, false).items;
          cachedId = id;
        }
        writer.push(cachedItems[position % B] as SlabItem);
      }
    };
    const checkpoints: Array<{ c: number; writer: PackedWriter }> = [];
    for (let index = 0; index < chosen.length; index++) {
      const c = chosen[index] as number;
      const nextC = index + 1 < chosen.length ? (chosen[index + 1] as number) : S;
      const writer = new PackedWriter(this._pager, CHECKPOINT);
      for (const cell of cells) {
        if (cell.l <= c && cell.r >= nextC) copy(writer, cell.offset, cell.length);
      }
      for (let r = nextC - 1; r >= c; r--) {
        for (const cell of cells) {
          if (cell.r === r && cell.l <= c) copy(writer, cell.offset, cell.length);
        }
      }
      writer.finish();
      checkpoints.push({ c, writer });
    }
    const header: number[] = [count, S, this._array.blocks.length, checkpoints.length];
    for (let l = 0; l <= S; l++) {
      let start = count;
      for (const cell of cells) {
        if (cell.l >= l && cell.offset < start) start = cell.offset;
      }
      header.push(start);
    }
    header.push(...this._array.blocks);
    for (const { c, writer } of checkpoints) header.push(c, writer.length, writer.blocks.length, ...writer.blocks);
    const chain = this._pager.newChain(HEADER, null, header);
    return [chain[0] as number, -1, 0];
  }
}
