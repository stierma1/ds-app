import { resolveComparator } from "../core/index.ts";
import type { Comparator } from "../core/index.ts";
import { assertEncodable, BlockIO } from "./codec.ts";
import { resolveExternalOptions } from "./util.ts";
import type { BlockStore, ExternalOptions } from "./types.ts";

/** A run record: the element and its input position (the stability tie-break). */
type Record<T> = [T, number];

const RUN = "S";

/**
 * Stable external multiway merge sort through a {@link BlockStore}.
 *
 * The input is consumed in chunks of `M` elements; each chunk is sorted in
 * memory and written as a run of linked blocks of `B` records. Runs are then
 * merged `max(2, floor(M / B) - 1)` at a time, holding one block per input run
 * plus one output block in memory, until at most one merge group remains; the
 * last merge streams straight into the returned array. Every run block is
 * freed as soon as it has been read, and all blocks are freed if the
 * comparator throws. Input that fits in memory (`n <= M`) is sorted without
 * touching the store.
 *
 * Transfers: `O((n / B) log_{M/B}(n / B))`. Ties are resolved by input
 * position, so the result equals a stable `Array.prototype.sort` with the same
 * comparator. Elements must be encodable (see `codec.ts`); values that were
 * spilled to the store come back as structural copies.
 */
export function externalSort<T>(
  values: Iterable<T>,
  compare: Comparator<T>,
  options: ExternalOptions | BlockStore,
): T[] {
  const comparator = resolveComparator(compare);
  const store = resolveExternalOptions(options).store;
  if (values === null || values === undefined || typeof (values as Iterable<T>)[Symbol.iterator] !== "function") {
    throw new TypeError("values must be iterable");
  }
  const io = new BlockIO(store);
  const blockSize = store.blockSize;
  const memorySize = store.memorySize;
  const order = (left: Record<T>, right: Record<T>): number =>
    comparator(left[0], right[0]) || left[1] - right[1];
  const live = new Set<number>();
  const allocate = (): number => {
    const block = io.allocate();
    live.add(block);
    return block;
  };
  const release = (block: number): void => {
    live.delete(block);
    io.free(block);
  };

  try {
    const runs: number[] = [];
    let chunk: Array<Record<T>> = [];
    let index = 0;
    for (const value of values) {
      assertEncodable(value, "element");
      chunk.push([value, index++]);
      if (chunk.length === memorySize) {
        chunk.sort(order);
        runs.push(writeRun(io, chunk, allocate));
        chunk = [];
      }
    }
    if (runs.length === 0) {
      chunk.sort(order);
      return chunk.map((record) => record[0]);
    }
    if (chunk.length > 0) {
      chunk.sort(order);
      runs.push(writeRun(io, chunk, allocate));
      chunk = [];
    }

    const fanIn = Math.max(2, Math.floor(memorySize / blockSize) - 1);
    let current = runs;
    while (current.length > fanIn) {
      const next: number[] = [];
      for (let start = 0; start < current.length; start += fanIn) {
        const group = current.slice(start, start + fanIn);
        if (group.length === 1) {
          next.push(group[0] as number);
          continue;
        }
        const writer = new RunWriter<T>(io, allocate);
        mergeRuns(io, group, order, release, (record) => writer.push(record));
        next.push(writer.finish());
      }
      current = next;
    }
    const output: T[] = [];
    mergeRuns(io, current, order, release, (record) => {
      output.push(record[0]);
    });
    return output;
  } finally {
    for (const block of live) {
      io.free(block);
    }
    live.clear();
  }
}

/** Writes a sorted chunk as a linked run of blocks and returns its head block. */
function writeRun<T>(io: BlockIO, chunk: Array<Record<T>>, allocate: () => number): number {
  const writer = new RunWriter<T>(io, allocate);
  for (const record of chunk) {
    writer.push(record);
  }
  return writer.finish();
}

/** Streams records into a run, writing each block once when the next one starts. */
class RunWriter<T> {
  private readonly _io: BlockIO;
  private readonly _allocate: () => number;
  private readonly _head: number;
  private _block: number;
  private _items: Array<Record<T>> = [];

  constructor(io: BlockIO, allocate: () => number) {
    this._io = io;
    this._allocate = allocate;
    this._head = allocate();
    this._block = this._head;
  }

  push(record: Record<T>): void {
    if (this._items.length === this._io.blockSize) {
      const next = this._allocate();
      this._io.write(this._block, RUN, next, null, this._items);
      this._block = next;
      this._items = [];
    }
    this._items.push(record);
  }

  finish(): number {
    this._io.write(this._block, RUN, -1, null, this._items);
    return this._head;
  }
}

/** Reads one run block by block, freeing each block after it is loaded. */
class RunReader<T> {
  private readonly _io: BlockIO;
  private readonly _release: (block: number) => void;
  private _items: Array<Record<T>> = [];
  private _position = 0;
  private _next: number;

  constructor(io: BlockIO, head: number, release: (block: number) => void) {
    this._io = io;
    this._release = release;
    this._next = head;
    this._load();
  }

  get head(): Record<T> | undefined {
    return this._items[this._position];
  }

  advance(): void {
    this._position++;
    if (this._position >= this._items.length) {
      this._load();
    }
  }

  private _load(): void {
    this._items = [];
    this._position = 0;
    while (this._items.length === 0 && this._next >= 0) {
      const block = this._next;
      const image = this._io.read(block);
      if (image.tag !== RUN) {
        throw new TypeError(`invalid block payload in block ${block}: not a sort run`);
      }
      this._items = image.items as Array<Record<T>>;
      this._next = image.next;
      this._release(block);
    }
  }
}

/** k-way merge of runs with a binary heap of run cursors. */
function mergeRuns<T>(
  io: BlockIO,
  heads: number[],
  order: (left: Record<T>, right: Record<T>) => number,
  release: (block: number) => void,
  emit: (record: Record<T>) => void,
): void {
  const heap: Array<RunReader<T>> = [];
  const less = (a: RunReader<T>, b: RunReader<T>): boolean =>
    order(a.head as Record<T>, b.head as Record<T>) < 0;
  const siftDown = (start: number): void => {
    let index = start;
    for (;;) {
      const left = 2 * index + 1;
      if (left >= heap.length) {
        return;
      }
      const right = left + 1;
      const child = right < heap.length && less(heap[right] as RunReader<T>, heap[left] as RunReader<T>) ? right : left;
      if (!less(heap[child] as RunReader<T>, heap[index] as RunReader<T>)) {
        return;
      }
      [heap[index], heap[child]] = [heap[child] as RunReader<T>, heap[index] as RunReader<T>];
      index = child;
    }
  };
  for (const head of heads) {
    const reader = new RunReader<T>(io, head, release);
    if (reader.head !== undefined) {
      heap.push(reader);
    }
  }
  for (let index = (heap.length >> 1) - 1; index >= 0; index--) {
    siftDown(index);
  }
  while (heap.length > 0) {
    const top = heap[0] as RunReader<T>;
    emit(top.head as Record<T>);
    top.advance();
    if (top.head === undefined) {
      const last = heap.pop() as RunReader<T>;
      if (heap.length === 0) {
        break;
      }
      heap[0] = last;
    }
    siftDown(0);
  }
}
