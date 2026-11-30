/**
 * Shared plumbing for the hash-table adapters.
 *
 * Three jobs:
 *  1. One description of the map surface so all twelve map/variant adapters wire the same
 *     method list (names, signatures, kinds) instead of drifting apart.
 *  2. A deterministic *weak* hash (`demoHash`) plus a seeded key set that makes collisions
 *     visible: integer keys keep their low bits, so capacity 8 really does produce chains and
 *     probe sequences. The seeded demos say so in `initialState`.
 *  3. Read-only views of the bucket/slot layout for the visualizers. Where the class exposes a
 *     layout through `serialize()` (open addressing, coalesced, cuckoo, extendible) that is the
 *     source; otherwise the adapter reads the documented internal field defensively and falls
 *     back to a content-only view when it is absent (see `readBuckets`, `readSlots`).
 *
 * Last-operation annotation lives in a WeakMap keyed by the live instance, so the drawing can
 * highlight the chain or probe sequence produced by the operation that was just run. It is
 * per-instance state, never shared between structures.
 */
import { defaultHash } from "@ds/hash-tables/index.ts";
import { arg } from "../../registry/types.ts";
import type {
  MethodDescriptor,
  ParamDescriptor,
  StaticMethodDescriptor,
} from "../../registry/types.ts";
import { htmlEl, labelOf, renderGrid, truncate } from "../../viz/index.ts";
import type { GridValue } from "../../viz/index.ts";

/** Bucket count used by the seeded demos: small enough that chains and probes actually form. */
export const DEMO_CAPACITY = 8;

/** Above this capacity the visualizers stop enumerating slots and show a summary instead. */
export const MAX_DRAW_CAPACITY = 512;

/**
 * Deliberately weak hash for the demos: an integer key keeps its low bits, so `3`, `11` and `19`
 * all land in bucket 3 of an 8-bucket table. Any other value falls back to the library's
 * structural default hash. The point is a picture in which collisions are visible.
 */
export function demoHash(key: unknown): number {
  if (typeof key === "number" && Number.isFinite(key)) {
    return Math.trunc(key) >>> 0;
  }
  return defaultHash(key);
}

/* -------------------------------------------------------------------------- */
/* Last-operation annotation                                                   */
/* -------------------------------------------------------------------------- */

export interface LastOp {
  op: string;
  key?: unknown;
  value?: unknown;
  /** Free-form note recorded by the adapter (e.g. "doubled to 16", "stash +1"). */
  detail?: string;
}

const LAST_OPS = new WeakMap<object, LastOp>();

export function recordOp(instance: object, op: LastOp): void {
  LAST_OPS.set(instance, op);
}

export function lastOp(instance: object): LastOp | undefined {
  return LAST_OPS.get(instance);
}

/* -------------------------------------------------------------------------- */
/* Parameters                                                                  */
/* -------------------------------------------------------------------------- */

export const keyParam: ParamDescriptor = {
  name: "key",
  type: "K",
  required: true,
  kind: "value",
  placeholder: "3",
  description:
    "Key to hash. JSON is parsed, so 3 is a number and apple is a string; __proto__-style text stays a string.",
};

export const mapValueParam: ParamDescriptor = {
  name: "value",
  type: "V",
  required: true,
  kind: "value",
  placeholder: "30",
  description: "Value stored under the key. JSON is parsed; plain text stays a string.",
};

export const reserveParam: ParamDescriptor = {
  name: "capacity",
  type: "number",
  required: true,
  kind: "integer",
  placeholder: "64",
  description:
    "An ENTRY COUNT, not a bucket count: the table grows to ceil(capacity / loadFactor) rounded up to a power of two, and never shrinks.",
};

/* -------------------------------------------------------------------------- */
/* The map surface every HashTableBase subclass shares                        */
/* -------------------------------------------------------------------------- */

/** Structural view of `HashTableBase`, so the method list can be generic over K and V. */
export interface MapSurface<K, V> {
  readonly capacity: number;
  readonly loadFactor: number;
  readonly size: number;
  set(key: K, value: V): unknown;
  get(key: K): V | undefined;
  has(key: K): boolean;
  delete(key: K): boolean;
  clear(): void;
  reserve(capacity: number): void;
  keys(): IterableIterator<K>;
  values(): IterableIterator<V>;
  entries(): IterableIterator<[K, V]>;
  toArray(): Array<[K, V]>;
  isEmpty(): boolean;
  validate(): true | string;
  serialize(): string;
  [Symbol.iterator](): IterableIterator<[K, V]>;
}

const iteratorNote =
  "Materializes an O(n + capacity) snapshot first; mutating the table before consuming it throws ConcurrentModificationError.";

/**
 * Run a mutation/lookup and remember which key it touched, plus whether the capacity changed, so
 * the drawing can annotate "this is where that key went".
 */
function track<K, V, R>(
  map: MapSurface<K, V>,
  op: string,
  key: unknown,
  run: () => R,
  value?: unknown,
): R {
  const beforeCapacity = map.capacity;
  const beforeSize = map.size;
  const result = run();
  const detail =
    map.capacity !== beforeCapacity
      ? `capacity ${beforeCapacity} → ${map.capacity}`
      : map.size !== beforeSize
        ? `size ${beforeSize} → ${map.size}`
        : undefined;
  recordOp(map, { op, key, value, detail });
  return result;
}

/** Every public instance method of a HashTableBase subclass. */
export function mapMethods<K, V>(): readonly MethodDescriptor<MapSurface<K, V>>[] {
  return [
    {
      name: "set",
      signature: "set(key: K, value: V): this",
      doc: "Insert or overwrite a key/value pair, growing the table when the load factor would be exceeded.",
      params: [keyParam, mapValueParam],
      invoke: (map, args) => {
        const key = arg(args, 0, "key");
        const value = arg(args, 1, "value");
        return track(map, "set", key, () => map.set(key as K, value as V), value);
      },
      resultKind: "this",
      mutates: true,
      note: "Highlighted in the drawing: the bucket or probe sequence this key landed in.",
    },
    {
      name: "get",
      signature: "get(key: K): V | undefined",
      doc: "Look the key up and return its value, or undefined when it is absent.",
      params: [keyParam],
      invoke: (map, args) => {
        const key = arg(args, 0, "key");
        return track(map, "get", key, () => map.get(key as K));
      },
    },
    {
      name: "has",
      signature: "has(key: K): boolean",
      doc: "Membership test; the same lookup as get() without reading the value.",
      params: [keyParam],
      invoke: (map, args) => {
        const key = arg(args, 0, "key");
        return track(map, "has", key, () => map.has(key as K));
      },
      resultKind: "boolean",
    },
    {
      name: "delete",
      signature: "delete(key: K): boolean",
      doc: "Remove a key and report whether it was present.",
      params: [keyParam],
      invoke: (map, args) => {
        const key = arg(args, 0, "key");
        return track(map, "delete", key, () => map.delete(key as K));
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "reserve",
      signature: "reserve(capacity: number): void",
      doc: "Pre-size the table for a number of entries, rehashing only when that needs more buckets.",
      params: [reserveParam],
      invoke: (map, args) => {
        const capacity = arg<number>(args, 0, "capacity");
        return track(map, "reserve", undefined, () => map.reserve(capacity), capacity);
      },
      resultKind: "void",
      mutates: true,
      note: "Entry count, not buckets. Never shrinks the table.",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Remove every entry; the capacity is kept.",
      invoke: (map) => {
        recordOp(map, { op: "clear" });
        return map.clear();
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "keys",
      signature: "keys(): IterableIterator<K>",
      doc: "Snapshot iterator over the keys in storage order.",
      invoke: (map) => map.keys(),
      resultKind: "iterator",
      note: iteratorNote,
    },
    {
      name: "values",
      signature: "values(): IterableIterator<V>",
      doc: "Snapshot iterator over the values in storage order.",
      invoke: (map) => map.values(),
      resultKind: "iterator",
      note: iteratorNote,
    },
    {
      name: "entries",
      signature: "entries(): IterableIterator<[K, V]>",
      doc: "Snapshot iterator over [key, value] pairs in storage order.",
      invoke: (map) => map.entries(),
      resultKind: "iterator",
      note: iteratorNote,
    },
    {
      name: "toArray",
      signature: "toArray(): Array<[K, V]>",
      doc: "Fresh array of every stored pair, in the table's own scan order.",
      invoke: (map) => map.toArray(),
      resultKind: "entries",
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "Return true when the table holds no entries.",
      invoke: (map) => map.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Re-hash every key and check the table's invariants; returns true or the first violation.",
      invoke: (map) => map.validate(),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Versioned JSON record; capacity, load factor, entries and (where exposed) the layout.",
      invoke: (map) => map.serialize(),
      resultKind: "string",
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<[K, V]>",
      doc: "Iterate the table's entries; an alias for entries().",
      invoke: (map) => map[Symbol.iterator](),
      resultKind: "iterator",
      note: iteratorNote,
    },
  ];
}

/**
 * `static deserialize(json, options)` for any class that exposes one.
 *
 * The options are not cosmetic: a serialized record stores the 32-bit hashes computed at insert
 * time, and deserialize() re-runs validate(), which re-hashes every key with whatever hash function
 * the new instance was given. Without passing the same `hash`, a layout-bearing table rejects its
 * own payload with "stale hash".
 */
export function deserializeStatic<I>(
  signature: string,
  deserialize: (json: unknown, options?: Record<string, unknown>) => I,
  options?: Record<string, unknown>,
): StaticMethodDescriptor {
  return {
    name: "deserialize",
    signature,
    doc: "Rebuild the table from the JSON record produced by serialize(). The adapter passes the same hash function, so a payload with a stored layout still validates.",
    params: [
      {
        name: "json",
        type: "string | object",
        required: true,
        kind: "json",
        placeholder: '{"type":"HashMap","version":1,"capacity":8,…}',
        description: "Serialized record (a JSON string or an already-parsed object).",
      },
    ],
    invoke: (args) => deserialize(arg(args, 0, "json"), options),
    returnsInstance: true,
  };
}

/* -------------------------------------------------------------------------- */
/* Composition + formatting helpers                                           */
/* -------------------------------------------------------------------------- */

export interface BlockSpec {
  title?: string;
  render: (parent: HTMLElement) => void;
}

/** Stack several grids/strips inside one host, each with an optional caption. */
export function compose(host: HTMLElement, blocks: readonly BlockSpec[]): void {
  const root = htmlEl("div");
  for (const block of blocks) {
    const section = htmlEl("div", { attrs: { style: "margin-bottom:14px" } });
    if (block.title !== undefined) {
      section.append(htmlEl("div", { className: "viz-caption", text: block.title }));
    }
    const body = htmlEl("div");
    section.append(body);
    block.render(body);
    root.append(section);
  }
  host.replaceChildren(root);
  host.classList.add("viz-host-scroll");
}

export function fmt(value: number, digits = 2): string {
  if (!Number.isFinite(value)) return String(value);
  return Number.isInteger(value) ? String(value) : value.toFixed(digits);
}

export function shortLabel(value: unknown, max = 16): string {
  return truncate(labelOf(value), max);
}

/** `3 → 11 → 19` (or `—` for an empty chain). */
export function chainText(entries: readonly { key: unknown }[]): string {
  return entries.length === 0 ? "—" : entries.map((entry) => shortLabel(entry.key, 10)).join(" → ");
}

export const STATE_GLYPH: Record<"occupied" | "empty" | "tombstone", string> = {
  occupied: "●",
  empty: "∅",
  tombstone: "×",
};

/** One-line summary used as a caption on every hash-table drawing. */
export function loadLine(size: number, capacity: number, maxLoad: number): string {
  const fill = capacity === 0 ? 0 : size / capacity;
  return `size ${size} · capacity ${capacity} · fill ${fill.toFixed(3)} · max load factor ${fmt(maxLoad)}`;
}

/* -------------------------------------------------------------------------- */
/* Defensive read-only views of the layout                                     */
/* -------------------------------------------------------------------------- */

export function readField(instance: object, name: string): unknown {
  return (instance as Record<string, unknown>)[name];
}

export interface BucketEntry {
  key: unknown;
  value: unknown;
  hash?: number;
}

/**
 * The bucket arrays of the chaining family (`_buckets`). Returns null when the field is absent or
 * malformed, so an adapter can fall back to a content-only view instead of throwing.
 */
export function readBuckets(instance: object): BucketEntry[][] | null {
  const raw = readField(instance, "_buckets");
  if (!Array.isArray(raw)) return null;
  const buckets: BucketEntry[][] = [];
  for (const bucket of raw) {
    if (!Array.isArray(bucket)) return null;
    const entries: BucketEntry[] = [];
    for (const entry of bucket) {
      if (typeof entry !== "object" || entry === null) return null;
      const record = entry as Record<string, unknown>;
      if (!("key" in record)) return null;
      entries.push({
        key: record.key,
        value: record.value,
        hash: typeof record.hash === "number" ? record.hash : undefined,
      });
    }
    buckets.push(entries);
  }
  return buckets;
}

/** The slot array of RobinHood (`_slots`, entries or null). */
export function readSlots(instance: object): Array<BucketEntry | null> | null {
  const raw = readField(instance, "_slots");
  if (!Array.isArray(raw)) return null;
  const slots: Array<BucketEntry | null> = [];
  for (const slot of raw) {
    if (slot === null) {
      slots.push(null);
      continue;
    }
    if (typeof slot !== "object") return null;
    const record = slot as Record<string, unknown>;
    if (!("key" in record)) return null;
    slots.push({
      key: record.key,
      value: record.value,
      hash: typeof record.hash === "number" ? record.hash : undefined,
    });
  }
  return slots;
}

/**
 * The instance's hash function (`_hash`, already wrapped with normalizeHash by the library).
 * Used to derive a key's home slot for probe annotation even when the key is absent.
 */
export function readHashFn(instance: object): ((key: unknown) => number) | null {
  const fn = readField(instance, "_hash");
  if (typeof fn !== "function") return null;
  return (key: unknown): number => (fn as (value: unknown) => number)(key) >>> 0;
}

export function hashOf(instance: object, key: unknown): number | null {
  const fn = readHashFn(instance);
  if (fn === null) return null;
  try {
    return fn(key) >>> 0;
  } catch {
    return null;
  }
}

/** Parse `serialize()` and return its `layout` object, or null when there is none. */
export function readLayoutRecord(
  instance: object,
  capacity: number,
): Record<string, unknown> | null {
  if (capacity > MAX_DRAW_CAPACITY) return null;
  const serialize = readField(instance, "serialize");
  if (typeof serialize !== "function") return null;
  try {
    const json = JSON.parse((serialize as () => string).call(instance)) as unknown;
    if (typeof json !== "object" || json === null) return null;
    const layout = (json as Record<string, unknown>).layout;
    if (typeof layout !== "object" || layout === null) return null;
    return layout as Record<string, unknown>;
  } catch {
    return null;
  }
}

export interface SlotView {
  index: number;
  state: "occupied" | "empty" | "tombstone";
  key?: unknown;
  value?: unknown;
  hash?: number;
}

const STATE_NAMES = ["empty", "occupied", "tombstone"] as const;

/** Open-addressing slots, including tombstones, from the serialized layout. */
export function readOpenSlots(instance: object, capacity: number): SlotView[] | null {
  const layout = readLayoutRecord(instance, capacity);
  if (layout === null) return null;
  const states = layout.states;
  const slots = layout.slots;
  if (!Array.isArray(states) || !Array.isArray(slots)) return null;
  if (states.length !== capacity) return null;
  const views: SlotView[] = states.map((state, index) => ({
    index,
    state: STATE_NAMES[state as number] ?? "empty",
  }));
  for (const raw of slots) {
    if (!Array.isArray(raw) || raw.length !== 4) return null;
    const index = raw[0] as number;
    const view = views[index];
    if (view === undefined) return null;
    view.key = raw[1];
    view.value = raw[2];
    view.hash = raw[3] as number;
  }
  return views;
}

/* -------------------------------------------------------------------------- */
/* Probe sequences                                                             */
/* -------------------------------------------------------------------------- */

export type ProbeRule = "linear" | "quadratic" | "double";

/** The same probe rule each open-addressing class implements. */
export function probeIndex(rule: ProbeRule, hash: number, attempt: number, capacity: number): number {
  const mask = capacity - 1;
  switch (rule) {
    case "quadratic":
      return (hash + ((Math.imul(attempt, attempt + 1) >>> 1) & mask)) & mask;
    case "double": {
      const step = (((hash >>> 16) ^ hash) | 1) >>> 0;
      return (hash + Math.imul(attempt, step)) & mask;
    }
    default:
      return (hash + attempt) & mask;
  }
}

/** Probe indices for attempts 0..limit-1 (a full permutation of a power-of-two table). */
export function probePath(
  rule: ProbeRule,
  hash: number,
  capacity: number,
  limit = capacity,
): number[] {
  const path: number[] = [];
  for (let attempt = 0; attempt < Math.min(limit, capacity); attempt += 1) {
    path.push(probeIndex(rule, hash, attempt, capacity));
  }
  return path;
}

/**
 * The probes a lookup of `hash` would actually perform against `slots`: stop at the matching key,
 * at the first empty slot, or after `capacity` attempts.
 */
export function lookupProbes(
  rule: ProbeRule,
  hash: number,
  capacity: number,
  slots: readonly SlotView[],
  key: unknown,
  equals: (a: unknown, b: unknown) => boolean = Object.is,
): { probes: number[]; found: boolean } {
  const probes: number[] = [];
  for (let attempt = 0; attempt < capacity; attempt += 1) {
    const index = probeIndex(rule, hash, attempt, capacity);
    probes.push(index);
    const slot = slots[index];
    if (slot === undefined) break;
    if (slot.state === "empty") return { probes, found: false };
    if (slot.state === "occupied" && slot.hash === hash && equals(slot.key, key)) {
      return { probes, found: true };
    }
  }
  return { probes, found: false };
}

/* -------------------------------------------------------------------------- */
/* Small grid helpers                                                          */
/* -------------------------------------------------------------------------- */

export function renderRows(
  host: HTMLElement,
  rows: readonly (readonly GridValue[])[],
  options: Parameters<typeof renderGrid>[2] = {},
): void {
  renderGrid(host, rows, options);
}

/** Empty-state row so a table view never renders a bare blank. */
export function emptyRow(label: string): GridValue[][] {
  return [[label, "—"]];
}
