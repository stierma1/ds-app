/**
 * The shared method/static/state surface of the five `Trie<V>` implementations.
 *
 * All five (`StandardTrie`, `CompressedTrie`, `PatriciaTrie`, `TernarySearchTrie`,
 * `DoubleArrayTrie`) implement the same content contract, so the descriptors live here once and
 * each adapter supplies its constructor, seed words and node extraction. Every method also records
 * the query it just ran (`noteQuery`) so the visualizer can highlight the walked path or the
 * matching subtree — the highlight is derived from the real nodes, not invented.
 */
import { arg, optArg } from "../../registry/types.ts";
import { renderGrid } from "../../viz/index.ts";
import type {
  MethodDescriptor,
  ParamDescriptor,
  SnapshotField,
  StaticMethodDescriptor,
} from "../../registry/types.ts";
import type { TrieShape } from "./shapes.ts";
import { noteQuery } from "./shapes.ts";

/** The shared demo vocabulary: short, with shared prefixes (car / cart / cat / card) and a
 *  stem-plus-extension pair (do / dog) so prefix queries and compression are visible. */
export const SEED_WORDS: readonly string[] = ["car", "cart", "cat", "card", "dog", "do"];

/** Deterministic value for a seed word: a dictionary-style sense count. */
export function seedValue(word: string): number {
  return word.length;
}

/**
 * Honest fallback for a trie whose private nodes could not be read: show the ordered entries and
 * say that this is not the shape.
 */
export function renderContentFallback(
  host: HTMLElement,
  entries: Array<[string, unknown]>,
  caption: string,
): void {
  renderGrid(
    host,
    entries.map(([key, value]) => [key, key.length, String(value)]),
    {
      headers: ["key", "length", "value"],
      caption,
      maxRows: 60,
      emptyLabel: "empty trie",
    },
  );
}

interface TrieLike {
  readonly size: number;
  readonly alphabet: string;
  readonly caseSensitive: boolean;
  set(key: string, value: unknown): unknown;
  get(key: string): unknown;
  has(key: string): unknown;
  delete(key: string): unknown;
  keys(prefix?: string): Iterator<string>;
  values(prefix?: string): Iterator<unknown>;
  entries(prefix?: string): Iterator<[string, unknown]>;
  longestPrefix(key: string): unknown;
  startsWith(prefix: string): unknown;
  isEmpty(): boolean;
  clear(): void;
  toArray(): Array<[string, unknown]>;
  serialize(): string;
  validate(): true | string;
}

function view<I>(instance: I): TrieLike {
  return instance as unknown as TrieLike;
}

const keyParam = (description: string): ParamDescriptor => ({
  name: "key",
  type: "string",
  required: true,
  kind: "string",
  placeholder: "cart",
  description,
});

const valueParam: ParamDescriptor = {
  name: "value",
  type: "V",
  required: true,
  kind: "value",
  placeholder: "1",
  description: "Value to store (JSON is parsed; plain text stays a string). undefined is rejected.",
};

const prefixParam = (description: string): ParamDescriptor => ({
  name: "prefix",
  type: "string",
  required: false,
  kind: "string",
  placeholder: "(all keys)",
  description,
});

const iteratorNote =
  "Returns a snapshot iterator in lexicographic key order; it throws ConcurrentModificationError if the trie is mutated before it is drained.";

export function trieMethods<I>(): readonly MethodDescriptor<I>[] {
  return [
    {
      name: "set",
      signature: "set(key: string, value: V): this",
      doc: "Insert or replace a key; new nodes are created for the unmatched suffix of the key.",
      params: [keyParam("Key to insert. Its characters must belong to the configured alphabet."), valueParam],
      invoke: (instance, args) => {
        const key = arg<string>(args, 0, "key");
        const value = arg(args, 1, "value");
        noteQuery(instance as object, { kind: "exact", text: key });
        return view<I>(instance).set(key, value);
      },
      resultKind: "this",
      mutates: true,
    },
    {
      name: "get",
      signature: "get(key: string): V | undefined",
      doc: "Walk the key one symbol at a time and return the stored value, or undefined.",
      params: [keyParam("Key to look up.")],
      invoke: (instance, args) => {
        const key = arg<string>(args, 0, "key");
        noteQuery(instance as object, { kind: "exact", text: key });
        return view<I>(instance).get(key);
      },
    },
    {
      name: "has",
      signature: "has(key: string): boolean",
      doc: "Membership test; equivalent to get(key) !== undefined.",
      params: [keyParam("Key to test.")],
      invoke: (instance, args) => {
        const key = arg<string>(args, 0, "key");
        noteQuery(instance as object, { kind: "exact", text: key });
        return view<I>(instance).has(key);
      },
      resultKind: "boolean",
    },
    {
      name: "delete",
      signature: "delete(key: string): boolean",
      doc: "Remove a key and prune nodes that no longer lead to any stored key.",
      params: [keyParam("Key to remove.")],
      invoke: (instance, args) => {
        const key = arg<string>(args, 0, "key");
        noteQuery(instance as object, { kind: "exact", text: key });
        return view<I>(instance).delete(key);
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "keys",
      signature: "keys(prefix?: string): IterableIterator<string>",
      doc: "Keys under a prefix in lexicographic order — the prefix query an autocomplete uses.",
      params: [prefixParam("Only keys starting with this prefix; blank means every key.")],
      invoke: (instance, args) => {
        const prefix = optArg<string>(args, 0) ?? "";
        noteQuery(instance as object, prefix === "" ? { kind: "none" } : { kind: "prefix", text: prefix });
        return view<I>(instance).keys(prefix);
      },
      resultKind: "iterator",
      note: iteratorNote,
    },
    {
      name: "values",
      signature: "values(prefix?: string): IterableIterator<V>",
      doc: "Values of the keys under a prefix, in lexicographic key order.",
      params: [prefixParam("Only keys starting with this prefix; blank means every key.")],
      invoke: (instance, args) => {
        const prefix = optArg<string>(args, 0) ?? "";
        noteQuery(instance as object, prefix === "" ? { kind: "none" } : { kind: "prefix", text: prefix });
        return view<I>(instance).values(prefix);
      },
      resultKind: "iterator",
      note: iteratorNote,
    },
    {
      name: "entries",
      signature: "entries(prefix?: string): IterableIterator<[string, V]>",
      doc: "Entries under a prefix, in lexicographic key order.",
      params: [prefixParam("Only entries under this prefix; blank means every entry.")],
      invoke: (instance, args) => {
        const prefix = optArg<string>(args, 0) ?? "";
        noteQuery(instance as object, prefix === "" ? { kind: "none" } : { kind: "prefix", text: prefix });
        return view<I>(instance).entries(prefix);
      },
      resultKind: "iterator",
      note: iteratorNote,
    },
    {
      name: "longestPrefix",
      signature: "longestPrefix(key: string): [string, V] | undefined",
      doc: "Longest stored key that is a prefix of the argument — how a search box finds the best completion.",
      params: [
        keyParam("String to walk. The result is the deepest stored key on that walk."),
      ],
      invoke: (instance, args) => {
        const key = arg<string>(args, 0, "key");
        noteQuery(instance as object, { kind: "longest", text: key });
        return view<I>(instance).longestPrefix(key);
      },
      resultKind: "list",
    },
    {
      name: "startsWith",
      signature: "startsWith(prefix: string): boolean",
      doc: "True when at least one stored key starts with the prefix (the subtree is non-empty).",
      params: [prefixParam("Prefix to test.")],
      invoke: (instance, args) => {
        const prefix = optArg<string>(args, 0) ?? "";
        noteQuery(instance as object, prefix === "" ? { kind: "none" } : { kind: "prefix", text: prefix });
        return view<I>(instance).startsWith(prefix);
      },
      resultKind: "boolean",
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True when no key is stored.",
      invoke: (instance) => view<I>(instance).isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every key and every node.",
      invoke: (instance) => {
        noteQuery(instance as object, { kind: "none" });
        return view<I>(instance).clear();
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "toArray",
      signature: "toArray(): Array<[string, V]>",
      doc: "Fresh snapshot of every entry in lexicographic key order.",
      invoke: (instance) => view<I>(instance).toArray(),
      resultKind: "entries",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Versioned JSON record of the entries and the normalization options (alphabet, case sensitivity).",
      invoke: (instance) => view<I>(instance).serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check node/child invariants and that every stored entry is reachable.",
      invoke: (instance) => view<I>(instance).validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<[string, V]>",
      doc: "Iterate the entries in lexicographic key order.",
      invoke: (instance) => (instance as unknown as Iterable<[string, unknown]>)[Symbol.iterator](),
      resultKind: "iterator",
      note: iteratorNote,
    },
  ];
}

/* -------------------------------------------------------------------------- */
/* Statics                                                                     */
/* -------------------------------------------------------------------------- */

const alphabetParam: ParamDescriptor = {
  name: "alphabet",
  type: '"binary" | "ascii" | "unicode"',
  required: false,
  kind: "enum",
  default: "unicode",
  choices: [
    { label: "unicode (default)", value: "unicode" },
    { label: "ascii (code units < 0x80)", value: "ascii" },
    { label: "binary ('0' / '1' only)", value: "binary" },
  ],
  description: "Rejects keys outside the selected character universe.",
};

const caseParam: ParamDescriptor = {
  name: "caseSensitive",
  type: "boolean",
  required: false,
  kind: "boolean",
  default: "true",
  description: "When unchecked, keys are case-folded one code point at a time.",
};

export interface TrieStaticConfig<I> {
  label: string;
  create: (options: { alphabet?: string; caseSensitive?: boolean }) => I;
  deserialize: (json: unknown, options?: { alphabet?: string; caseSensitive?: boolean }) => I;
}

export function trieStatics<I>(config: TrieStaticConfig<I>): readonly StaticMethodDescriptor[] {
  return [
    {
      name: `new ${config.label}({ alphabet, caseSensitive })`,
      signature: `new ${config.label}<V>(options?: { alphabet?: "binary" | "ascii" | "unicode"; caseSensitive?: boolean })`,
      doc: "Construct an empty trie with an explicit alphabet and case rule, replacing the live instance.",
      params: [alphabetParam, caseParam],
      invoke: (args) =>
        config.create({
          alphabet: optArg<string>(args, 0),
          caseSensitive: optArg<boolean>(args, 1),
        }),
      returnsInstance: true,
    },
    {
      name: "deserialize",
      signature: `static ${config.label}.deserialize<V>(json: unknown, options?): ${config.label}<V>`,
      doc: "Rebuild a trie from the JSON record produced by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"StandardTrie","version":1,"entries":[["car",1]]}',
          description: "Serialized record, as a JSON string or an already-parsed object.",
        },
      ],
      invoke: (args) => config.deserialize(arg(args, 0, "json")),
      returnsInstance: true,
    },
  ];
}

/* -------------------------------------------------------------------------- */
/* Derived state                                                               */
/* -------------------------------------------------------------------------- */

export function trieState<I>(
  instance: I,
  options: { nodes?: number; extra?: readonly SnapshotField[] } = {},
): readonly SnapshotField[] {
  const trie = view<I>(instance);
  const entries = trie.toArray();
  const longest = entries.reduce((best, [key]) => (key.length > best ? key.length : best), 0);
  const total = entries.reduce((sum, [key]) => sum + key.length, 0);
  return [
    { label: "keys", value: String(trie.size), hint: "stored (key, value) pairs" },
    { label: "nodes", value: options.nodes === undefined ? "—" : String(options.nodes), hint: "live trie nodes" },
    {
      label: "longest key",
      value: longest === 0 ? "—" : `${longest} char${longest === 1 ? "" : "s"}`,
      hint: "the worst-case walk length for a lookup",
    },
    {
      label: "avg key length",
      value: entries.length === 0 ? "—" : (Math.round((total / entries.length) * 10) / 10).toFixed(1),
      hint: "m in the O(m) bounds",
    },
    { label: "alphabet", value: trie.alphabet, hint: "character universe enforced on keys" },
    {
      label: "case",
      value: trie.caseSensitive ? "sensitive" : "folded",
      hint: "when folded, keys are lowercased one code point at a time",
    },
    ...(options.extra ?? []),
  ];
}

/** Node count of a shape, for deriveState. */
export function shapeNodes(shape: TrieShape | null): number | undefined {
  return shape ? shape.nodes : undefined;
}
