/**
 * The shared method/static/state surface of the B-tree family.
 *
 * `BTree`, `BPlusTree`, `BStarTree` and `TwoThreeFourTree` implement the same `BTree<K, V>`
 * contract (an `OrderedMap` plus page counters, `height`/`order`/`minFill`, `bulkLoad`,
 * `asPromise()` and the Promise mirror). Rather than repeat ~40 descriptors four times, this file
 * declares them once against a structural view of the contract; each adapter supplies only its
 * constructor, its seeded contents and its visualization.
 *
 * The generic `I` keeps each adapter fully typed (`BTree<number, string>`), while the shared
 * descriptors reach the contract through one documented cast.
 */
import { arg, optArg } from "../../registry/types.ts";
import type {
  MethodDescriptor,
  ParamDescriptor,
  SnapshotField,
  StaticMethodDescriptor,
} from "../../registry/types.ts";
import { MemoryBlockStore } from "@ds/b-trees/index.ts";
import { noteProbe, pageCount, pageEntries, readRoot } from "./pages.ts";

/** Structural view of the contract every B-tree variant implements. */
interface OrderedTreeLike {
  readonly size: number;
  readonly order: number;
  readonly minFill: number;
  readonly height: number;
  readonly pageReads: number;
  readonly pageWrites: number;
  readonly reads: number;
  readonly writes: number;
  readonly blockTransfers: number;
  readonly pageStats: { readonly reads: number; readonly writes: number; readonly blockTransfers: number };
  readonly compare: (a: unknown, b: unknown) => number;
  set(key: unknown, value: unknown): unknown;
  get(key: unknown): unknown;
  has(key: unknown): unknown;
  delete(key: unknown): unknown;
  min(): unknown;
  max(): unknown;
  predecessor(key: unknown): unknown;
  successor(key: unknown): unknown;
  at(index: number): unknown;
  indexOf(key: unknown): unknown;
  range(
    lo?: unknown,
    hi?: unknown,
    options?: { lo?: "inclusive" | "exclusive"; hi?: "inclusive" | "exclusive" },
  ): Iterable<unknown>;
  keys(): Iterator<unknown>;
  values(): Iterator<unknown>;
  entries(): Iterator<unknown>;
  bulkLoad(entries: Iterable<[unknown, unknown]>): void;
  isEmpty(): boolean;
  clear(): void;
  toArray(): Array<[unknown, unknown]>;
  serialize(): string;
  validate(): true | string;
  resetPageCounters(): void;
  asPromise(): unknown;
  [name: string]: unknown;
}

function view<I>(instance: I): OrderedTreeLike {
  return instance as unknown as OrderedTreeLike;
}

/* -------------------------------------------------------------------------- */
/* Parameters                                                                  */
/* -------------------------------------------------------------------------- */

const keyParam = (description = "Key to probe. JSON is parsed, so 42 is a number and hello a string."): ParamDescriptor => ({
  name: "key",
  type: "K",
  required: true,
  kind: "value",
  placeholder: "42",
  description,
});

const valueParam: ParamDescriptor = {
  name: "value",
  type: "V",
  required: true,
  kind: "value",
  placeholder: "hello",
  description: "Value to store. undefined is reserved by the library and is rejected.",
};

const indexParam = (description: string, name = "index"): ParamDescriptor => ({
  name,
  type: "number",
  required: true,
  kind: "integer",
  placeholder: "0",
  description,
});

const optionalKeyParam = (name: string, description: string): ParamDescriptor => ({
  name,
  type: "K",
  required: false,
  kind: "value",
  placeholder: "(unbounded)",
  description,
});

const boundParam = (name: string, description: string): ParamDescriptor => ({
  name,
  type: '"inclusive" | "exclusive"',
  required: false,
  kind: "enum",
  default: "inclusive",
  choices: [
    { label: "inclusive", value: "inclusive" },
    { label: "exclusive", value: "exclusive" },
  ],
  description,
});

const entriesParam: ParamDescriptor = {
  name: "entries",
  type: "Iterable<[K, V]>",
  required: true,
  kind: "json",
  placeholder: '[["a", 1], ["b", 2]]',
  description: "JSON array of [key, value] pairs, sorted ascending by key (bulkLoad validates it).",
};

const iteratorNote =
  "Returns a snapshot iterator that throws ConcurrentModificationError if the tree is mutated before it is drained.";

const ASYNC_NOTE =
  "Async method: it returns a Promise, so it is documented here but not runnable from the demo (the shell would print the Promise object). Call it from your own async code.";

/* -------------------------------------------------------------------------- */
/* Async/Promise mirror                                                        */
/* -------------------------------------------------------------------------- */

interface AsyncEntry {
  name: string;
  signature: string;
  doc: string;
  params?: readonly ParamDescriptor[];
}

const ASYNC_METHODS: readonly AsyncEntry[] = [
  { name: "getAsync", signature: "getAsync(key: K): Promise<V | undefined>", doc: "Promise form of get().", params: [keyParam()] },
  { name: "hasAsync", signature: "hasAsync(key: K): Promise<boolean>", doc: "Promise form of has().", params: [keyParam()] },
  { name: "setAsync", signature: "setAsync(key: K, value: V): Promise<this>", doc: "Promise form of set().", params: [keyParam(), valueParam] },
  { name: "deleteAsync", signature: "deleteAsync(key: K): Promise<boolean>", doc: "Promise form of delete().", params: [keyParam()] },
  { name: "minAsync", signature: "minAsync(): Promise<[K, V] | undefined>", doc: "Promise form of min()." },
  { name: "maxAsync", signature: "maxAsync(): Promise<[K, V] | undefined>", doc: "Promise form of max()." },
  { name: "predecessorAsync", signature: "predecessorAsync(key: K): Promise<[K, V] | undefined>", doc: "Promise form of predecessor().", params: [keyParam()] },
  { name: "successorAsync", signature: "successorAsync(key: K): Promise<[K, V] | undefined>", doc: "Promise form of successor().", params: [keyParam()] },
  { name: "atAsync", signature: "atAsync(index: number): Promise<[K, V] | undefined>", doc: "Promise form of at().", params: [indexParam("Rank to select.")] },
  { name: "indexOfAsync", signature: "indexOfAsync(key: K): Promise<number>", doc: "Promise form of indexOf().", params: [keyParam()] },
  { name: "rangeAsync", signature: "rangeAsync(lo?: K, hi?: K, options?: RangeOptions<K>): Promise<Array<[K, V]>>", doc: "Promise form of range(); it materializes the slice into an array.", params: [optionalKeyParam("lo", "Inclusive lower bound."), optionalKeyParam("hi", "Inclusive upper bound.")] },
  { name: "keysAsync", signature: "keysAsync(): Promise<K[]>", doc: "Promise form of keys(), materialized." },
  { name: "valuesAsync", signature: "valuesAsync(): Promise<V[]>", doc: "Promise form of values(), materialized." },
  { name: "entriesAsync", signature: "entriesAsync(): Promise<Array<[K, V]>>", doc: "Promise form of entries(), materialized." },
  { name: "toArrayAsync", signature: "toArrayAsync(): Promise<Array<[K, V]>>", doc: "Promise form of toArray()." },
  { name: "clearAsync", signature: "clearAsync(): Promise<void>", doc: "Promise form of clear()." },
  { name: "bulkLoadAsync", signature: "bulkLoadAsync(entries: Iterable<[K, V]>): Promise<void>", doc: "Promise form of bulkLoad().", params: [entriesParam] },
  { name: "validateAsync", signature: "validateAsync(): Promise<true | string>", doc: "Promise form of validate()." },
  { name: "serializeAsync", signature: "serializeAsync(): Promise<string>", doc: "Promise form of serialize()." },
];

function asyncDescriptors<I>(): MethodDescriptor<I>[] {
  return ASYNC_METHODS.map((entry) => ({
    name: entry.name,
    signature: entry.signature,
    doc: entry.doc,
    params: entry.params,
    invoke: (instance, args) => {
      const target = view<I>(instance)[entry.name] as (...values: unknown[]) => unknown;
      return target.apply(instance, [...args]);
    },
    resultKind: "custom",
    formatResult: () =>
      "Promise   // async method — disabled in the demo. Await it from your own code.",
    runnable: false,
    note: ASYNC_NOTE,
  }));
}

/* -------------------------------------------------------------------------- */
/* Instance methods                                                            */
/* -------------------------------------------------------------------------- */

export function bTreeMethods<I>(): readonly MethodDescriptor<I>[] {
  return [
    {
      name: "set",
      signature: "set(key: K, value: V): this",
      doc: "Insert or replace an entry, splitting pages on the way back up when one overflows.",
      params: [keyParam("Key to insert or update."), valueParam],
      invoke: (instance, args) => {
        const key = arg<unknown>(args, 0, "key");
        noteProbe(instance as object, { kind: "key", key });
        return view<I>(instance).set(key, arg(args, 1, "value"));
      },
      resultKind: "this",
      mutates: true,
    },
    {
      name: "get",
      signature: "get(key: K): V | undefined",
      doc: "Return the value stored at a key, or undefined; one page read per level.",
      params: [keyParam("Key to look up.")],
      invoke: (instance, args) => {
        const key = arg<unknown>(args, 0, "key");
        noteProbe(instance as object, { kind: "key", key });
        return view<I>(instance).get(key);
      },
    },
    {
      name: "has",
      signature: "has(key: K): boolean",
      doc: "Membership test with the same page path as get().",
      params: [keyParam("Key to test.")],
      invoke: (instance, args) => {
        const key = arg<unknown>(args, 0, "key");
        noteProbe(instance as object, { kind: "key", key });
        return view<I>(instance).has(key);
      },
      resultKind: "boolean",
    },
    {
      name: "delete",
      signature: "delete(key: K): boolean",
      doc: "Remove an entry, repairing underflow with sibling borrows or merges.",
      params: [keyParam("Key to remove.")],
      invoke: (instance, args) => {
        const key = arg<unknown>(args, 0, "key");
        noteProbe(instance as object, { kind: "key", key });
        return view<I>(instance).delete(key);
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "min",
      signature: "min(): [K, V] | undefined",
      doc: "Smallest entry, found by walking to the leftmost leaf.",
      invoke: (instance) => view<I>(instance).min(),
      resultKind: "list",
    },
    {
      name: "max",
      signature: "max(): [K, V] | undefined",
      doc: "Largest entry, found by walking to the rightmost leaf.",
      invoke: (instance) => view<I>(instance).max(),
      resultKind: "list",
    },
    {
      name: "predecessor",
      signature: "predecessor(key: K): [K, V] | undefined",
      doc: "Largest entry strictly below key, or undefined.",
      params: [keyParam("Upper bound (exclusive).")],
      invoke: (instance, args) => {
        const key = arg<unknown>(args, 0, "key");
        noteProbe(instance as object, { kind: "key", key });
        return view<I>(instance).predecessor(key);
      },
      resultKind: "list",
    },
    {
      name: "successor",
      signature: "successor(key: K): [K, V] | undefined",
      doc: "Smallest entry strictly above key, or undefined.",
      params: [keyParam("Lower bound (exclusive).")],
      invoke: (instance, args) => {
        const key = arg<unknown>(args, 0, "key");
        noteProbe(instance as object, { kind: "key", key });
        return view<I>(instance).successor(key);
      },
      resultKind: "list",
    },
    {
      name: "at",
      signature: "at(index: number): [K, V] | undefined",
      doc: "Select an entry by rank using the cached subtree counts, or undefined when out of range.",
      params: [indexParam("Rank in [0, size).")],
      invoke: (instance, args) => {
        const index = arg<number>(args, 0, "index");
        noteProbe(instance as object, { kind: "index", index });
        return view<I>(instance).at(index);
      },
      resultKind: "list",
    },
    {
      name: "indexOf",
      signature: "indexOf(key: K): number",
      doc: "Rank of a key, or -1 when it is absent.",
      params: [keyParam("Key whose rank to report.")],
      invoke: (instance, args) => {
        const key = arg<unknown>(args, 0, "key");
        noteProbe(instance as object, { kind: "key", key });
        return view<I>(instance).indexOf(key);
      },
      resultKind: "number",
    },
    {
      name: "range",
      signature: "range(lo?: K, hi?: K, options?: RangeOptions<K>): IterableIterator<[K, V]>",
      doc: "Entries between two bounds, materialized here so the result is visible; both bounds are inclusive by default.",
      params: [
        optionalKeyParam("lo", "Lower bound key; leave blank for unbounded."),
        optionalKeyParam("hi", "Upper bound key; leave blank for unbounded."),
        boundParam("loBound", "Whether the lower bound key itself is included."),
        boundParam("hiBound", "Whether the upper bound key itself is included."),
      ],
      invoke: (instance, args) => {
        const lo = optArg<unknown>(args, 0);
        const hi = optArg<unknown>(args, 1);
        const loMode = (optArg<string>(args, 2) ?? "inclusive") as "inclusive" | "exclusive";
        const hiMode = (optArg<string>(args, 3) ?? "inclusive") as "inclusive" | "exclusive";
        noteProbe(instance as object, {
          kind: "range",
          lo,
          hi,
          loInclusive: loMode === "inclusive",
          hiInclusive: hiMode === "inclusive",
        });
        return [...view<I>(instance).range(lo, hi, { lo: loMode, hi: hiMode })];
      },
      resultKind: "list",
    },
    {
      name: "keys",
      signature: "keys(): IterableIterator<K>",
      doc: "Ascending keys as a snapshot iterator.",
      invoke: (instance) => view<I>(instance).keys(),
      resultKind: "iterator",
      note: iteratorNote,
    },
    {
      name: "values",
      signature: "values(): IterableIterator<V>",
      doc: "Values in ascending key order as a snapshot iterator.",
      invoke: (instance) => view<I>(instance).values(),
      resultKind: "iterator",
      note: iteratorNote,
    },
    {
      name: "entries",
      signature: "entries(): IterableIterator<[K, V]>",
      doc: "Entries in ascending key order as a snapshot iterator.",
      invoke: (instance) => view<I>(instance).entries(),
      resultKind: "iterator",
      note: iteratorNote,
    },
    {
      name: "bulkLoad",
      signature: "bulkLoad(entries: Iterable<[K, V]>): void",
      doc: "Replace the contents with pre-sorted entries in linear time, building full pages bottom-up.",
      params: [entriesParam],
      invoke: (instance, args) => {
        const entries = arg<Array<[unknown, unknown]>>(args, 0, "entries");
        noteProbe(instance as object, { kind: "none" });
        return view<I>(instance).bulkLoad(entries);
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "asPromise",
      signature: "asPromise(): PromiseBTree<K, V>",
      doc: "Promise-only view over the same tree; both views share contents and page counters.",
      invoke: (instance) => view<I>(instance).asPromise(),
      resultKind: "custom",
      formatResult: () =>
        "PromiseBTree   // async mirror — not runnable here. Its Promise surface: get, has, set, delete, min, max, predecessor, successor, at, indexOf, range, keys, values, entries, toArray, clear, bulkLoad, validate, serialize.",
      runnable: false,
      note:
        "AsyncBTree is an alias of PromiseBTree. Every PromiseBTree method returns a Promise, so the demo documents it instead of faking a synchronous result.",
    },
    {
      name: "asPromise().get",
      signature: "PromiseBTree<K, V>.get(key: K): Promise<V | undefined>",
      doc: "Awaited lookup on the Promise-only mirror of this tree.",
      params: [keyParam("Key to look up.")],
      invoke: () => undefined,
      runnable: false,
      note: "Promise-returning mirror method; shown so the async surface is visible. Not runnable in the demo.",
    },
    {
      name: "asPromise().set",
      signature: "PromiseBTree<K, V>.set(key: K, value: V): Promise<PromiseBTree<K, V>>",
      doc: "Awaited insert on the Promise-only mirror; it mutates the shared tree.",
      params: [keyParam("Key to insert or update."), valueParam],
      invoke: () => undefined,
      runnable: false,
      note: "Promise-returning mirror method; shown so the async surface is visible. Not runnable in the demo.",
    },
    ...asyncDescriptors<I>(),
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True when the tree holds no entries.",
      invoke: (instance) => view<I>(instance).isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every entry and reset the height.",
      invoke: (instance) => {
        noteProbe(instance as object, { kind: "none" });
        return view<I>(instance).clear();
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "toArray",
      signature: "toArray(): Array<[K, V]>",
      doc: "Fresh in-order snapshot of every entry.",
      invoke: (instance) => view<I>(instance).toArray(),
      resultKind: "entries",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Versioned JSON record of the ordered entries (it does not include the page layout).",
      invoke: (instance) => view<I>(instance).serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check occupancy, key order, child containment, equal leaf depth and the cached counts.",
      invoke: (instance) => view<I>(instance).validate(),
    },
    {
      name: "pageStats",
      signature: "get pageStats(): { reads: number; writes: number; blockTransfers: number }",
      doc: "Read the simulated page-traffic snapshot (reads, writes and their sum) without resetting it.",
      invoke: (instance) => view<I>(instance).pageStats,
      resultKind: "json",
      note: "A getter, exposed as a runnable operation so the counters can be inspected on demand.",
    },
    {
      name: "resetPageCounters",
      signature: "resetPageCounters(): void",
      doc: "Zero the simulated page-traffic counters without touching the tree.",
      invoke: (instance) => {
        return view<I>(instance).resetPageCounters();
      },
      resultKind: "custom",
      formatResult: () => "counters reset   // pageReads = pageWrites = 0",
      note: "Counters are derived state: watch the pageReads / pageWrites rows of the State panel reset.",
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<[K, V]>",
      doc: "Iterate the entries in ascending key order.",
      invoke: (instance) => (instance as unknown as Iterable<[unknown, unknown]>)[Symbol.iterator](),
      resultKind: "iterator",
      note: iteratorNote,
    },
  ];
}

/* -------------------------------------------------------------------------- */
/* Statics                                                                     */
/* -------------------------------------------------------------------------- */

export interface BTreeCtorOptions {
  order?: number;
  compare?: (a: unknown, b: unknown) => number;
}

export interface BTreeStaticConfig<I> {
  /** Class name, used in the constructor signature. */
  label: string;
  /** Build a fresh instance from the options the static form exposes. */
  create: (options: BTreeCtorOptions) => I;
  /** True for TwoThreeFourTree: the order is fixed at 4 and any other value throws. */
  orderFixed?: boolean;
  deserialize: (json: unknown) => I;
}

const orderChoice: ParamDescriptor = {
  name: "order",
  type: "number",
  required: false,
  kind: "enum",
  default: "4",
  choices: [
    { label: "3 (2-3 tree)", value: "3" },
    { label: "4 (2-3-4 tree, default)", value: "4" },
    { label: "5", value: "5" },
    { label: "6", value: "6" },
    { label: "8", value: "8" },
  ],
  description: "Maximum children per page; a page holds at most order - 1 keys.",
  parse: (raw) => Number(raw),
};

const compareChoice: ParamDescriptor = {
  name: "compare",
  type: "(a, b) => number",
  required: false,
  kind: "enum",
  default: "default",
  choices: [
    { label: "default (numbers/strings)", value: "default" },
    { label: "reverse numeric", value: "desc" },
    { label: "string length", value: "length" },
  ],
  description: "Optional key comparator. The default handles same-type numbers, bigints and strings.",
  parse: (raw) => {
    switch (raw) {
      case "desc":
        return (a: unknown, b: unknown) => Number(b) - Number(a);
      case "length":
        return (a: unknown, b: unknown) => String(a).length - String(b).length;
      default:
        return undefined;
    }
  },
};

export function bTreeStatics<I>(config: BTreeStaticConfig<I>): readonly StaticMethodDescriptor[] {
  const ctor: StaticMethodDescriptor = config.orderFixed
    ? {
        name: `new ${config.label}(compare?)`,
        signature: `new ${config.label}<K, V>(compare?: Comparator<K>)`,
        doc: "Construct an empty 2-3-4 tree. The order is FIXED at 4 — passing any other order throws RangeError.",
        params: [compareChoice],
        invoke: (args) =>
          config.create({ compare: optArg(args, 0) as BTreeCtorOptions["compare"] }),
        returnsInstance: true,
      }
    : {
        name: `new ${config.label}({ order })`,
        signature: `new ${config.label}<K, V>(options?: { order?: number; compare?: Comparator<K> })`,
        doc: "Construct an empty tree with a chosen page order (default 4), replacing the live instance.",
        params: [orderChoice, compareChoice],
        invoke: (args) =>
          config.create({
            order: optArg<number>(args, 0),
            compare: optArg(args, 1) as BTreeCtorOptions["compare"],
          }),
        returnsInstance: true,
      };

  return [
    ctor,
    {
      name: "deserialize",
      signature: `static ${config.label}.deserialize<K, V>(json: unknown): ${config.label}<K, V>`,
      doc: "Rebuild a tree from the JSON record produced by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"BTree","version":1,"entries":[[1,"one"]]}',
          description: "Serialized record, as a JSON string or an already-parsed object.",
        },
      ],
      invoke: (args) => config.deserialize(arg(args, 0, "json")),
      returnsInstance: true,
    },
    {
      name: "MemoryBlockStore page-counter demo",
      signature:
        "new MemoryBlockStore({ blockSize }) → allocate() / write() / read() / free() → counters",
      doc: "Runs the simulated block device the family's page counters model: allocate pages, write one, read them back, free one, then report the transfer counters. MemoryPageStore and DiskPageStore are aliases of MemoryBlockStore.",
      params: [
        {
          name: "blockSize",
          type: "number",
          required: false,
          kind: "integer",
          default: "4096",
          placeholder: "4096",
          description: "Page size in bytes.",
        },
        {
          name: "pages",
          type: "number",
          required: false,
          kind: "integer",
          default: "3",
          placeholder: "3",
          description: "How many blocks to allocate before transferring.",
        },
      ],
      invoke: (args) => {
        const blockSize = optArg<number>(args, 0) ?? 4096;
        const count = Math.max(1, Math.min(16, optArg<number>(args, 1) ?? 3));
        const store = new MemoryBlockStore({ blockSize });
        const blocks: number[] = [];
        for (let index = 0; index < count; index += 1) blocks.push(store.allocate());
        const payload = new ArrayBuffer(Math.min(blockSize, 64));
        new Uint8Array(payload).fill(7);
        store.write(blocks[0] as number, payload);
        for (const block of blocks) store.read(block);
        if (blocks.length > 1) store.free(blocks[blocks.length - 1] as number);
        return {
          alias: "MemoryPageStore / DiskPageStore",
          blockSize: store.blockSize,
          allocated: store.pageCount,
          reads: store.reads,
          writes: store.writes,
          blockTransfers: store.blockTransfers,
          note: "read() counts one transfer per call; write() one; allocate()/free() do not transfer data.",
        };
      },
      resultKind: "json",
    },
  ];
}

/* -------------------------------------------------------------------------- */
/* Derived state                                                               */
/* -------------------------------------------------------------------------- */

export interface BTreeStateExtras {
  pages?: number;
  fill?: number | null;
  extra?: readonly SnapshotField[];
}

export function bTreeState<I>(instance: I, extras: BTreeStateExtras = {}): readonly SnapshotField[] {
  const tree = view<I>(instance);
  const root = readRoot(instance);
  const pages = extras.pages ?? pageCount(root);
  const entries = pageEntries(root);
  const keysPerPage = pages === 0 ? 0 : Math.round((entries.reduce((total, page) => total + page.keys, 0) / pages) * 10) / 10;
  return [
    {
      label: "order",
      value: String(tree.order),
      hint: "maximum children per page; a page holds at most order - 1 keys",
    },
    {
      label: "minFill",
      value: String(tree.minFill),
      hint: "minimum children per internal page (the root is exempt)",
    },
    {
      label: "height",
      value: tree.height < 0 ? "— (empty)" : String(tree.height),
      hint: "root-to-leaf edges = pages read by a point lookup",
    },
    { label: "pages", value: pages === 0 ? "—" : String(pages), hint: "live page objects" },
    { label: "keys / page", value: pages === 0 ? "—" : String(keysPerPage), hint: "average stored keys per page" },
    {
      label: "fill",
      value: extras.fill === null || extras.fill === undefined ? "—" : `${extras.fill}%`,
      hint: "stored keys / (pages × (order - 1)); B* aims for a two-thirds minimum",
    },
    { label: "pageReads", value: String(tree.pageReads), hint: "simulated page reads since the last reset" },
    { label: "pageWrites", value: String(tree.pageWrites), hint: "simulated page writes since the last reset" },
    { label: "blockTransfers", value: String(tree.blockTransfers), hint: "reads + writes" },
    ...(extras.extra ?? []),
  ];
}
