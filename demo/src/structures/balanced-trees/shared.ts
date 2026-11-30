/**
 * Shared adapter helpers for the four W5 modules: `balanced-trees`, `splay-trees`,
 * `randomized` and `finger-search-trees`.
 *
 * This file is NOT a structure — it is not registered anywhere. It exists so the eleven
 * W5 adapters describe the same `OrderedMap` surface with the same params, result hints
 * and honesty rules instead of drifting apart. It lives under `balanced-trees/` because
 * that folder is the first of the four in the sidebar; every file here belongs to W5.
 *
 * Nothing in this file touches library internals: it only calls documented public
 * methods (`set`, `at`, `range`, `serialize`, …), so it stays honest for every structure.
 */
import { arg, optArg } from "../../registry/types.ts";
import type { MethodDescriptor, ParamDescriptor } from "../../registry/types.ts";
import { inline } from "../../ui/format.ts";
import {
  renderEmpty,
  renderTree,
  treeFromOrdered,
} from "../../viz/index.ts";

/* -------------------------------------------------------------------------- */
/* Parameters                                                                  */
/* -------------------------------------------------------------------------- */

export const keyParam: ParamDescriptor = {
  name: "key",
  type: "K",
  required: true,
  kind: "value",
  placeholder: "42 or \"text\"",
  description:
    "Key to look up. JSON is parsed (42 becomes a number, hello stays a string), matching the keys the demo was seeded with.",
};

export const valueParam: ParamDescriptor = {
  name: "value",
  type: "V",
  required: true,
  kind: "value",
  placeholder: "\"v42\" or 42",
  description: "Value to store for the key. JSON is parsed, falling back to a plain string.",
};

export const indexParam: ParamDescriptor = {
  name: "index",
  type: "number",
  required: true,
  kind: "integer",
  placeholder: "0",
  description: "0-based rank in ascending key order; out-of-range ranks return undefined.",
};

export function optionalKeyParam(name: string, description: string): ParamDescriptor {
  return {
    name,
    type: "K",
    required: false,
    kind: "value",
    default: "undefined",
    placeholder: "(optional)",
    description,
  };
}

export const rangeBoundsParam: ParamDescriptor = {
  name: "bounds",
  type: "RangeOptions",
  required: false,
  kind: "enum",
  default: "closed",
  choices: [
    { label: "both inclusive (default)", value: "closed" },
    { label: "lo exclusive", value: "lo-open" },
    { label: "hi exclusive", value: "hi-open" },
    { label: "both exclusive", value: "open" },
  ],
  description:
    "Endpoint handling passed to range(lo, hi, options); omit for the library default (inclusive at both ends).",
  parse: (raw) => {
    if (raw === "closed") return undefined;
    return {
      lo: raw === "lo-open" || raw === "open" ? "exclusive" : "inclusive",
      hi: raw === "hi-open" || raw === "open" ? "exclusive" : "inclusive",
    };
  },
};

export function jsonArrayParam(name: string, description: string, placeholder: string): ParamDescriptor {
  return {
    name,
    type: "JSON array",
    required: true,
    kind: "json",
    placeholder,
    description,
  };
}

/* -------------------------------------------------------------------------- */
/* The covered surface                                                         */
/* -------------------------------------------------------------------------- */

/**
 * The `OrderedMap` + `Container` methods that every W5 ordered structure shares.
 * The adapters add their own extras (height, splay, join/split, finger operations)
 * after spreading this table.
 */
export interface OrderedMapLike {
  set(key: unknown, value: unknown): unknown;
  get(key: unknown): unknown;
  has(key: unknown): boolean;
  delete(key: unknown): boolean;
  min(): unknown;
  max(): unknown;
  predecessor(key: unknown): unknown;
  successor(key: unknown): unknown;
  at(index: number): unknown;
  indexOf(key: unknown): number;
  range(lo?: unknown, hi?: unknown, options?: unknown): unknown;
  keys(): unknown;
  values(): unknown;
  entries(): unknown;
  toArray(): unknown[];
  clear(): void;
  isEmpty(): boolean;
  validate(): unknown;
  serialize(): string;
  [Symbol.iterator](): unknown;
}

/** Narrow an instance to the shared surface without leaking `any` into the adapter. */
export function om(instance: unknown): OrderedMapLike {
  return instance as unknown as OrderedMapLike;
}

const STREAM_NOTE =
  "Returns a materialized snapshot iterator: mutating the container before consuming it throws ConcurrentModificationError.";

/**
 * One descriptor per shared `OrderedMap`/`Container` method, in library order.
 * `formatResult` is overridden only where the default array presentation would
 * mislabel a `[key, value]` pair as a two-element list.
 */
export function orderedMapMethods<I>(): readonly MethodDescriptor<I>[] {
  const entry = (value: unknown) => ({ text: entryText(value), kind: "entries" as const, truncated: false });

  return [
    {
      name: "set",
      signature: "set(key: K, value: V): this",
      doc: "Insert or overwrite one entry and return the same live instance.",
      params: [keyParam, valueParam],
      invoke: (instance, args) => om(instance).set(arg(args, 0, "key"), arg(args, 1, "value")),
      resultKind: "this",
      mutates: true,
    },
    {
      name: "get",
      signature: "get(key: K): V | undefined",
      doc: "Return the value stored for a key, or undefined when the key is absent.",
      params: [keyParam],
      invoke: (instance, args) => om(instance).get(arg(args, 0, "key")),
    },
    {
      name: "has",
      signature: "has(key: K): boolean",
      doc: "Membership test without returning the value.",
      params: [keyParam],
      invoke: (instance, args) => om(instance).has(arg(args, 0, "key")),
      resultKind: "boolean",
    },
    {
      name: "delete",
      signature: "delete(key: K): boolean",
      doc: "Remove a key and report whether it was present.",
      params: [keyParam],
      invoke: (instance, args) => om(instance).delete(arg(args, 0, "key")),
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "min",
      signature: "min(): [K, V] | undefined",
      doc: "Smallest entry in key order, or undefined when the container is empty.",
      invoke: (instance) => om(instance).min(),
      formatResult: (value) => entry(value).text,
    },
    {
      name: "max",
      signature: "max(): [K, V] | undefined",
      doc: "Largest entry in key order, or undefined when the container is empty.",
      invoke: (instance) => om(instance).max(),
      formatResult: (value) => entry(value).text,
    },
    {
      name: "predecessor",
      signature: "predecessor(key: K): [K, V] | undefined",
      doc: "Largest entry strictly smaller than key; works for absent keys too.",
      params: [keyParam],
      invoke: (instance, args) => om(instance).predecessor(arg(args, 0, "key")),
      formatResult: (value) => entry(value).text,
    },
    {
      name: "successor",
      signature: "successor(key: K): [K, V] | undefined",
      doc: "Smallest entry strictly larger than key; works for absent keys too.",
      params: [keyParam],
      invoke: (instance, args) => om(instance).successor(arg(args, 0, "key")),
      formatResult: (value) => entry(value).text,
    },
    {
      name: "at",
      signature: "at(index: number): [K, V] | undefined",
      doc: "Order-statistic lookup: the entry with the given 0-based rank.",
      params: [indexParam],
      invoke: (instance, args) => om(instance).at(arg(args, 0, "index")),
      formatResult: (value) => entry(value).text,
    },
    {
      name: "indexOf",
      signature: "indexOf(key: K): number",
      doc: "Rank of a key in ascending order, or -1 when it is absent.",
      params: [keyParam],
      invoke: (instance, args) => om(instance).indexOf(arg(args, 0, "key")),
      resultKind: "number",
    },
    {
      name: "range",
      signature: "range(lo?: K, hi?: K, options?: RangeOptions): IterableIterator<[K, V]>",
      doc: "Iterate the entries between lo and hi, inclusive by default.",
      params: [
        optionalKeyParam("lo", "Lower endpoint; omit for an unbounded scan from the minimum."),
        optionalKeyParam("hi", "Upper endpoint; omit for an unbounded scan to the maximum."),
        rangeBoundsParam,
      ],
      invoke: (instance, args) =>
        om(instance).range(optArg(args, 0), optArg(args, 1), optArg(args, 2)),
      resultKind: "iterator",
    },
    {
      name: "keys",
      signature: "keys(): IterableIterator<K>",
      doc: "Iterate the keys in ascending order.",
      invoke: (instance) => om(instance).keys(),
      resultKind: "iterator",
      note: STREAM_NOTE,
    },
    {
      name: "values",
      signature: "values(): IterableIterator<V>",
      doc: "Iterate the values in ascending key order.",
      invoke: (instance) => om(instance).values(),
      resultKind: "iterator",
      note: STREAM_NOTE,
    },
    {
      name: "entries",
      signature: "entries(): IterableIterator<[K, V]>",
      doc: "Iterate [key, value] pairs in ascending key order.",
      invoke: (instance) => om(instance).entries(),
      resultKind: "iterator",
      note: STREAM_NOTE,
    },
    {
      name: "toArray",
      signature: "toArray(): [K, V][]",
      doc: "Materialize a fresh array of every entry in ascending key order.",
      invoke: (instance) => om(instance).toArray(),
      resultKind: "list",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Remove every entry.",
      invoke: (instance) => om(instance).clear(),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True when the container holds no entries.",
      invoke: (instance) => om(instance).isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the implementation's invariants; returns true or the first violation.",
      invoke: (instance) => om(instance).validate(),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Return a versioned JSON record holding the entries in order (no shape, levels or priorities).",
      invoke: (instance) => om(instance).serialize(),
      resultKind: "string",
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<[K, V]>",
      doc: "Return a snapshot iterator over the entries in ascending key order.",
      invoke: (instance) => om(instance)[Symbol.iterator](),
      resultKind: "iterator",
      note: STREAM_NOTE,
    },
  ];
}

/* -------------------------------------------------------------------------- */
/* Formatting + safe reads                                                     */
/* -------------------------------------------------------------------------- */

/** `[key, value]` presentation for min/max/at/predecessor/successor. */
export function entryText(value: unknown): string {
  if (value === undefined) return "undefined   // no entry";
  if (Array.isArray(value) && value.length === 2) {
    return `[${inline(value[0])}, ${inline(value[1])}]`;
  }
  return inline(value);
}

/** Text for a destructive split that returns two fresh instances. */
export function splitText(left: unknown, right: unknown): string {
  return [
    `left   ${previewKeys(left)}`,
    `right  ${previewKeys(right)}`,
    "",
    "Both halves are new instances; the original was consumed. “Use as live instance” keeps the left half.",
  ].join("\n");
}

/** Text for a destructive join that returns one fresh instance. */
export function joinText(joined: unknown, otherKeys: readonly unknown[], receiverKeys: readonly unknown[]): string {
  return [
    `receiver  ${formatKeyList(receiverKeys)}`,
    `argument  ${formatKeyList(otherKeys)}   // disposable heap/tree built from the JSON array`,
    `result    ${previewKeys(joined)}`,
    "",
    "Both inputs were consumed; only the returned tree is live.",
  ].join("\n");
}

/** Key list preview used by deriveState / captions. */
export function formatKeyList(values: readonly unknown[], max = 14): string {
  if (values.length === 0) return "[]";
  const head = values.slice(0, max).map((value) => inline(value));
  return `[${head.join(", ")}${values.length > max ? `, … +${values.length - max}` : ""}]`;
}

function previewKeys(instance: unknown): string {
  if (instance === null || typeof instance !== "object") return String(instance);
  const record = instance as { toArray?: () => unknown[] };
  if (typeof record.toArray !== "function") return "(no toArray)";
  try {
    const entries = record.toArray();
    const keys = entries.map((item) => (Array.isArray(item) ? item[0] : item));
    return `${formatKeyList(keys)}   (size ${entries.length})`;
  } catch {
    return "(consumed — no content)";
  }
}

/** Entries of a live ordered map, or null once a destructive join/split consumed it. */
export function safeEntries(instance: unknown): Array<[unknown, unknown]> | null {
  try {
    const values = om(instance).toArray();
    return values.map((item) =>
      Array.isArray(item) && item.length === 2 ? [item[0], item[1]] : [item, item],
    );
  } catch {
    return null;
  }
}

/** True when the instance was consumed by join/split (every public operation throws). */
export function isConsumed(instance: unknown): boolean {
  try {
    void om(instance).isEmpty();
    return false;
  } catch {
    return true;
  }
}

/** Keys of a live ordered map, or null when consumed. */
export function liveKeys(instance: unknown): unknown[] | null {
  const entries = safeEntries(instance);
  return entries === null ? null : entries.map(([key]) => key);
}

/* -------------------------------------------------------------------------- */
/* Result notes for destructive operations                                     */
/* -------------------------------------------------------------------------- */

/**
 * `join`/`split` return a fresh instance, so the shell's "Use as live instance" button can
 * keep it — but a formatter only sees the *result*. The adapter therefore records the
 * before/after summary keyed by the returned instance. WeakMap → nothing outlives the page.
 */
const resultNotes = new WeakMap<object, string>();

export function setResultNote(instance: unknown, text: string): void {
  if (typeof instance === "object" && instance !== null) {
    resultNotes.set(instance, text);
  }
}

export function resultNote(instance: unknown): string | undefined {
  if (typeof instance !== "object" || instance === null) return undefined;
  return resultNotes.get(instance);
}

/** Formatter for a destructive join result. */
export function formatJoinResult(value: unknown): string {
  return resultNote(value) ?? previewKeys(value);
}

/** Formatter for a destructive split result (the left half is the returned instance). */
export function formatSplitResult(value: unknown): string {
  return resultNote(value) ?? previewKeys(value);
}

/* -------------------------------------------------------------------------- */
/* Caption hygiene                                                             */
/* -------------------------------------------------------------------------- */

/**
 * The shared SVG renderers reuse the existing `<svg>` but prepend a fresh caption on every
 * call, so a persistent host accumulates "viz-caption" nodes. Dropping ours first keeps
 * `render()` idempotent (the shell calls it after every operation).
 */
export function clearVizCaptions(host: HTMLElement): void {
  for (const node of Array.from(host.querySelectorAll(".viz-caption"))) {
    node.remove();
  }
}

/* -------------------------------------------------------------------------- */
/* Logical tree view                                                           */
/* -------------------------------------------------------------------------- */

/**
 * HONEST VIEW for ordered maps that expose no node accessors: a balanced BST layout
 * over the ordered keys. Every adapter that uses this must say so in `visualizer.note`.
 */
export function renderLogicalTree(
  host: HTMLElement,
  instance: unknown,
  caption?: string,
): void {
  const entries = safeEntries(instance);
  if (entries === null) {
    renderEmpty(host, "instance consumed by join/split — press Reset state");
    return;
  }
  if (entries.length === 0) {
    renderEmpty(host, "empty tree");
    return;
  }
  const keys = entries.map(([key]) => key);
  clearVizCaptions(host);
  const { spec, count, truncated } = treeFromOrdered(keys, { maxNodes: 120 });
  renderTree(host, spec, {
    maxNodes: 120,
    caption:
      caption ??
      `${count} key${count === 1 ? "" : "s"} in ascending order — logical balanced layout${
        truncated ? " (capped)" : ""
      }`,
  });
}

/** The shared honesty sentence for reconstructed views. */
export const NO_NODE_ACCESS_NOTE =
  "This implementation exposes no node accessors (only ordered content, height and serialize()), so the drawing is reconstructed from the sorted keys: it shows the logical ordering as a balanced BST, not the actual pointer layout. The real height is in the State panel.";
