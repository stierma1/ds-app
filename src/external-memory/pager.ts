import { BlockIO } from "./codec.ts";
import type { BlockImage } from "./codec.ts";
import type { BlockStore } from "./types.ts";

/** A lexicographically ordered tuple of finite numbers (or ±Infinity sentinels). */
export type Key = readonly number[];

/** O(length): lexicographic comparison of two keys; a proper prefix sorts first. */
export function compareKeys(left: Key, right: Key): number {
  const length = Math.min(left.length, right.length);
  for (let index = 0; index < length; index++) {
    const a = left[index] as number;
    const b = right[index] as number;
    if (a < b) return -1;
    if (a > b) return 1;
  }
  return left.length - right.length;
}

/** O(1): throws TypeError unless `value` is an array of `length` numbers. */
export function asKey(value: unknown, length: number, where: string): number[] {
  if (!Array.isArray(value) || value.length !== length || !value.every((item) => typeof item === "number")) {
    throw new TypeError(`invalid block payload: malformed key in ${where}`);
  }
  return value as number[];
}

/**
 * Typed block access with allocation accounting, shared by every component of
 * one structure. `blocks` counts the blocks the structure currently owns, so
 * `validate()` can compare it with the blocks reachable from the root.
 *
 * Besides single blocks it handles *chains* (a record list spread over
 * `ceil(items / B)` blocks: a head block whose metadata lists the continuation
 * ids) and *runs* (singly linked lists of blocks used as temporary sequential
 * files).
 */
export class Pager {
  readonly io: BlockIO;
  readonly B: number;
  readonly M: number;
  private _blocks = 0;

  constructor(store: BlockStore) {
    this.io = new BlockIO(store);
    this.B = store.blockSize;
    this.M = store.memorySize;
  }

  /** Blocks currently owned. */
  get blocks(): number {
    return this._blocks;
  }

  allocate(): number {
    this._blocks++;
    return this.io.allocate();
  }

  free(id: number): void {
    this._blocks--;
    this.io.free(id);
  }

  /** One transfer (none when `peek`); throws TypeError unless the block has tag `tag`. */
  read(id: number, tag: string, peek: boolean): BlockImage {
    const image = peek ? this.io.peek(id) : this.io.read(id);
    if (image.tag !== tag) {
      throw new TypeError(`invalid block payload in block ${id}: expected a ${tag} block`);
    }
    return image;
  }

  write(id: number, tag: string, next: number, meta: unknown, items: unknown[]): void {
    this.io.write(id, tag, next, meta, items);
  }

  /** ceil(items / B) transfers: reads a chain written by {@link writeChain}. */
  readChain(head: number, tag: string, peek: boolean): { meta: unknown; items: unknown[]; chain: number[] } {
    const image = this.read(head, tag, peek);
    const meta = image.meta;
    if (!Array.isArray(meta) || meta.length !== 2 || !Array.isArray(meta[1]) || !(meta[1] as unknown[]).every((id) => Number.isInteger(id))) {
      throw new TypeError(`invalid block payload in block ${head}: malformed chain header`);
    }
    const items = image.items.slice();
    const rest = meta[1] as number[];
    for (const id of rest) {
      const part = this.read(id, `${tag}+`, peek);
      for (const item of part.items) items.push(item);
    }
    return { meta: meta[0], items, chain: [head, ...rest] };
  }

  /**
   * ceil(items / B) transfers: writes `items` over `chain` (head first),
   * allocating or freeing continuation blocks as needed. Returns the new chain.
   */
  writeChain(chain: number[], tag: string, meta: unknown, items: unknown[]): number[] {
    const B = this.B;
    const count = Math.max(1, Math.ceil(items.length / B));
    const ids = chain.slice();
    while (ids.length < count) ids.push(this.allocate());
    while (ids.length > count) this.free(ids.pop() as number);
    this.write(ids[0] as number, tag, -1, [meta, ids.slice(1)], items.slice(0, B));
    for (let index = 1; index < count; index++) {
      this.write(ids[index] as number, `${tag}+`, -1, null, items.slice(index * B, (index + 1) * B));
    }
    return ids;
  }

  /** Allocates and writes a new chain; returns its ids (head first). */
  newChain(tag: string, meta: unknown, items: unknown[]): number[] {
    return this.writeChain([this.allocate()], tag, meta, items);
  }

  freeChain(chain: readonly number[]): void {
    for (const id of chain) this.free(id);
  }

  /** O(1) reads (`peek`): the ids of a chain, for accounting in `validate()`. */
  chainIds(head: number, tag: string): number[] {
    return this.readChain(head, tag, true).chain;
  }
}

const RUN = "RN";

/** Sequential writer of a run (linked blocks of at most B items). */
export class RunWriter {
  private readonly _pager: Pager;
  private _buffer: unknown[] = [];
  private _current = -1;
  head = -1;
  length = 0;

  constructor(pager: Pager) {
    this._pager = pager;
  }

  push(item: unknown): void {
    if (this._current < 0) {
      this._current = this._pager.allocate();
      this.head = this._current;
    }
    this._buffer.push(item);
    this.length++;
    if (this._buffer.length === this._pager.B) {
      const next = this._pager.allocate();
      this._pager.write(this._current, RUN, next, null, this._buffer);
      this._buffer = [];
      this._current = next;
    }
  }

  /** Writes the last block; returns the head id (-1 when empty). */
  finish(): number {
    if (this._current >= 0) {
      this._pager.write(this._current, RUN, -1, null, this._buffer);
      this._buffer = [];
    }
    return this.head;
  }
}

/** Reads a run front to back, freeing each block after it is read (one transfer per block). */
export function* consumeRun(pager: Pager, head: number): Generator<unknown> {
  let id = head;
  try {
    while (id >= 0) {
      const image = pager.read(id, RUN, false);
      pager.free(id);
      id = image.next;
      for (const item of image.items) yield item;
    }
  } finally {
    // An abandoned reader frees the rest of the run.
    while (id >= 0) {
      const image = pager.read(id, RUN, true);
      pager.free(id);
      id = image.next;
    }
  }
}

/**
 * Stable external merge sort of `source` through the pager, yielding items in
 * order. Working memory is `O(M)` items: chunks of `max(B, M/2)` are sorted in
 * memory and written as runs, then merged `max(2, M/B - 1)` at a time. Input
 * that fits one chunk is sorted without transfers. Transfers:
 * `O((n/B) log_{M/B}(n/B))`.
 */
export function* externalSorted<T>(pager: Pager, source: Iterable<T>, compare: (left: T, right: T) => number): Generator<T> {
  const chunkSize = Math.max(pager.B, Math.floor(pager.M / 2));
  type Tagged = [T, number];
  const order = (left: Tagged, right: Tagged): number => compare(left[0], right[0]) || left[1] - right[1];
  let runs: number[] = [];
  let chunk: Tagged[] = [];
  let position = 0;
  const spill = (): void => {
    chunk.sort(order);
    const writer = new RunWriter(pager);
    for (const item of chunk) writer.push(item);
    runs.push(writer.finish());
    chunk = [];
  };
  try {
    for (const item of source) {
      chunk.push([item, position++]);
      if (chunk.length === chunkSize) spill();
    }
    if (runs.length === 0) {
      chunk.sort(order);
      for (const item of chunk) yield item[0];
      return;
    }
    if (chunk.length > 0) spill();
    const fanIn = Math.max(2, Math.floor(pager.M / pager.B) - 1);
    while (runs.length > fanIn) {
      const next: number[] = [];
      for (let start = 0; start < runs.length; start += fanIn) {
        const group = runs.slice(start, start + fanIn);
        const writer = new RunWriter(pager);
        for (const item of mergeRuns(pager, group, order)) writer.push(item);
        next.push(writer.finish());
      }
      runs = next;
    }
    const last = runs;
    runs = [];
    for (const item of mergeRuns(pager, last, order)) yield item[0];
  } finally {
    for (const head of runs) {
      for (const _ of consumeRun(pager, head)) {
        // drain to free
      }
    }
  }
}

function* mergeRuns<T>(pager: Pager, heads: number[], order: (left: [T, number], right: [T, number]) => number): Generator<[T, number]> {
  const readers = heads.map((head) => consumeRun(pager, head) as Generator<[T, number]>);
  const fronts: Array<[T, number] | undefined> = readers.map((reader) => reader.next().value as [T, number] | undefined);
  try {
    for (;;) {
      let best = -1;
      for (let index = 0; index < fronts.length; index++) {
        const front = fronts[index];
        if (front !== undefined && (best < 0 || order(front, fronts[best] as [T, number]) < 0)) best = index;
      }
      if (best < 0) return;
      yield fronts[best] as [T, number];
      const step = (readers[best] as Generator<[T, number]>).next();
      fronts[best] = step.done ? undefined : (step.value as [T, number]);
    }
  } finally {
    for (const reader of readers) reader.return(undefined);
  }
}
