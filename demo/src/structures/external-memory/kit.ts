/**
 * Shared drawing kit for the Phase 7 external-memory pages.
 *
 * The block-store structures all expose their I/O through a `MemoryBlockStore`: `reads`, `writes`,
 * `blockTransfers` and `pageCount` are live device counters (not simulations), so every page here
 * reports them and records the delta of the last operation. The page-level drawing helpers
 * (`renderSections`, the probe store, seeded ordering, slot cells) are shared with the
 * cache-oblivious pages in `../cache-oblivious/kit.ts`.
 */
export {
  blockLabel,
  gapCell,
  getProbe,
  renderSections,
  seededOrder,
  setProbe,
  slotCell,
} from "../cache-oblivious/kit.ts";
export type { VizSection, AccessEvent } from "../cache-oblivious/kit.ts";

/** The slice of `MemoryBlockStore` these pages read. */
export interface StoreLike {
  blockSize: number;
  memorySize: number;
  pageCount: number;
  reads: number;
  writes: number;
  blockTransfers: number;
}

export interface Counters {
  pages: number;
  reads: number;
  writes: number;
  transfers: number;
}

export function countersOf(store: StoreLike | undefined): Counters {
  if (!store) return { pages: 0, reads: 0, writes: 0, transfers: 0 };
  return {
    pages: store.pageCount,
    reads: store.reads,
    writes: store.writes,
    transfers: store.blockTransfers ?? store.reads + store.writes,
  };
}

export type CounterDelta = Counters;

export function deltaCounters(before: Counters, after: Counters): CounterDelta {
  return {
    pages: after.pages - before.pages,
    reads: after.reads - before.reads,
    writes: after.writes - before.writes,
    transfers: after.transfers - before.transfers,
  };
}

/** Encode a string as the ArrayBuffer a BlockStore accepts. */
export function encodeText(text: string): ArrayBuffer {
  const bytes = new TextEncoder().encode(text);
  const buffer = new ArrayBuffer(bytes.byteLength);
  new Uint8Array(buffer).set(bytes);
  return buffer;
}

/** Decode a block payload for display (safe on arbitrary bytes). */
export function decodeText(buffer: ArrayBuffer): string {
  try {
    return new TextDecoder().decode(buffer);
  } catch {
    return `${buffer.byteLength} bytes`;
  }
}

/** A compact "12r/3w" label. */
export function ioLabel(delta: CounterDelta): string {
  return `${delta.reads} read(s), ${delta.writes} write(s)`;
}

/** `[root, height, count, firstLeaf]` — the library's BList descriptor. */
export type ListDesc = [number, number, number, number];

/** The peek-only part of a `BList` these pages enumerate. */
export interface PeekList {
  _readLeaf(id: number, peek: boolean): { entries: unknown[]; next: number };
}

/**
 * Enumerate a BList's entries through its real leaf chain using the pager's non-counting peek, so
 * drawing a page never adds block transfers to the instance's counters.
 */
export function peekEntries(list: PeekList, desc: ListDesc | undefined): unknown[] {
  if (!list || !desc || desc[0] < 0) return [];
  const out: unknown[] = [];
  let id = desc[3];
  let guard = 0;
  while (id >= 0 && guard < 500) {
    const leaf = list._readLeaf(id, true);
    out.push(...leaf.entries);
    id = leaf.next;
    guard += 1;
  }
  return out;
}
