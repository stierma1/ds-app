/**
 * Shared descriptor builders for the `lists` adapters.
 *
 * The 19 ListLike methods and the 6 Container methods are the same surface on
 * every list in this module, so they are built once here and spliced into each
 * adapter's `methods` array. Per-structure bounds and sharp edges still live in
 * that adapter's `meta.complexity` / `meta.caveats`; only the form wiring is
 * shared. Nothing here touches a lobby-private field except `readPrivate`,
 * which is documented and only used by the arena-backed visualizers.
 */
import type { ListLike } from "@ds/lists/index.ts";
import { arg, optArg } from "../../registry/types.ts";
import type {
  MethodDescriptor,
  ParamDescriptor,
  StaticMethodDescriptor,
} from "../../registry/types.ts";

/** Minimal Container surface (the library's `Container` type is exported from `@ds/core`). */
export interface ContainerLike {
  readonly size?: number;
  isEmpty?: () => boolean;
  clear?: () => void;
  toArray?: () => unknown[];
  validate?: () => true | string;
  serialize?: () => string;
  [Symbol.iterator]?: () => Iterator<unknown>;
}

export type ComparatorFn = (a: unknown, b: unknown) => number;

export const indexParam = (description: string, name = "index"): ParamDescriptor => ({
  name,
  type: "number",
  required: true,
  kind: "integer",
  placeholder: "0",
  description,
});

export const optionalIndexParam = (name: string, description: string): ParamDescriptor => ({
  name,
  type: "number",
  required: false,
  kind: "integer",
  default: "undefined",
  placeholder: "(optional)",
  description,
});

export const valueParam: ParamDescriptor = {
  name: "value",
  type: "T",
  required: true,
  kind: "value",
  placeholder: "42, \"text\", true, {…}",
  description:
    "Element to insert. JSON is parsed (numbers, booleans, null, arrays, objects); plain text stays a string.",
};

export const valuesParam = (
  name: string,
  placeholder: string,
  description: string,
  required = true,
): ParamDescriptor => ({
  name,
  type: "T[]",
  required,
  kind: "json",
  default: required ? undefined : "[]",
  placeholder,
  description,
});

export const compareParam: ParamDescriptor = {
  name: "compare",
  type: "(a, b) => number",
  required: false,
  kind: "enum",
  default: "default",
  choices: [
    { label: "default (numeric / string order)", value: "default" },
    { label: "numeric ascending", value: "asc" },
    { label: "numeric descending", value: "desc" },
    { label: "string length", value: "length" },
  ],
  description: "Comparator; the default resolves to the library's standard numeric/string order.",
  parse: (raw) => {
    switch (raw) {
      case "asc":
        return (a: unknown, b: unknown) => Number(a) - Number(b);
      case "desc":
        return (a: unknown, b: unknown) => Number(b) - Number(a);
      case "length":
        return (a: unknown, b: unknown) => String(a).length - String(b).length;
      default:
        return undefined;
    }
  },
};

export const streamNote =
  "Returns a fresh snapshot iterator. Mutating the structure before consuming it throws ConcurrentModificationError.";

/** The six Container methods every list, stack, queue and sorted list exposes. */
export function containerMethods<I>(): MethodDescriptor<I>[] {
  return [
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Remove every element, discarding the backing storage.",
      invoke: (instance) => {
        (instance as unknown as ContainerLike).clear?.();
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "Return true when the structure holds no elements.",
      invoke: (instance) => (instance as unknown as ContainerLike).isEmpty?.() ?? false,
      resultKind: "boolean",
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Return a fresh shallow copy of the contents.",
      invoke: (instance) => (instance as unknown as ContainerLike).toArray?.() ?? [],
      resultKind: "list",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Return a versioned JSON record that deserialize() can read back.",
      invoke: (instance) => (instance as unknown as ContainerLike).serialize?.() ?? "",
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check internal invariants; returns true or a description of the first violation.",
      invoke: (instance) => (instance as unknown as ContainerLike).validate?.(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Return a snapshot iterator over the elements in order.",
      invoke: (instance) => (instance as unknown as ContainerLike)[Symbol.iterator]?.(),
      resultKind: "iterator",
      note: streamNote,
    },
  ];
}

/**
 * The full ListLike surface (get/set/insert/remove, both ends, search, slice/splice,
 * reverse/sort/merge/split). `structureName` is only used in the split note.
 */
export function listLikeMethods<I extends ListLike<unknown>>(
  structureName: string,
): MethodDescriptor<I>[] {
  return [
    {
      name: "get",
      signature: "get(index: number): T | undefined",
      doc: "Return the element at a 0-based index, or undefined when out of range.",
      params: [indexParam("Position to read; out-of-range returns undefined instead of throwing.")],
      invoke: (list, args) => list.get(arg<number>(args, 0, "index")),
    },
    {
      name: "set",
      signature: "set(index: number, value: T): T",
      doc: "Overwrite the element at an index and return the previous value.",
      params: [
        indexParam("Position to overwrite; must be in range or RangeError is thrown."),
        valueParam,
      ],
      invoke: (list, args) => list.set(arg<number>(args, 0, "index"), arg(args, 1, "value")),
      mutates: true,
    },
    {
      name: "insert",
      signature: "insert(index: number, value: T): void",
      doc: "Insert a value before an index, moving every later element or relinking around it.",
      params: [indexParam("Insertion point; index === size appends."), valueParam],
      invoke: (list, args) => list.insert(arg<number>(args, 0, "index"), arg(args, 1, "value")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "remove",
      signature: "remove(index: number): T | undefined",
      doc: "Remove and return the element at an index, or undefined when out of range.",
      params: [indexParam("Position to remove.")],
      invoke: (list, args) => list.remove(arg<number>(args, 0, "index")),
      mutates: true,
    },
    {
      name: "push",
      signature: "push(value: T): void",
      doc: "Append a value at the back.",
      params: [valueParam],
      invoke: (list, args) => list.push(arg(args, 0, "value")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "pop",
      signature: "pop(): T | undefined",
      doc: "Remove and return the last element, or undefined when empty.",
      invoke: (list) => list.pop(),
      mutates: true,
    },
    {
      name: "unshift",
      signature: "unshift(value: T): void",
      doc: "Prepend a value at the front.",
      params: [valueParam],
      invoke: (list, args) => list.unshift(arg(args, 0, "value")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "shift",
      signature: "shift(): T | undefined",
      doc: "Remove and return the first element, or undefined when empty.",
      invoke: (list) => list.shift(),
      mutates: true,
    },
    {
      name: "first",
      signature: "first(): T | undefined",
      doc: "Return the first element without removing it.",
      invoke: (list) => list.first(),
    },
    {
      name: "last",
      signature: "last(): T | undefined",
      doc: "Return the last element without removing it.",
      invoke: (list) => list.last(),
    },
    {
      name: "indexOf",
      signature: "indexOf(value: T, from?: number): number",
      doc: "Return the first index of a value, or -1; an optional start index skips earlier elements.",
      params: [
        valueParam,
        optionalIndexParam("from", "First index to search from; negative values count from the end."),
      ],
      invoke: (list, args) => list.indexOf(arg(args, 0, "value"), optArg<number>(args, 1)),
    },
    {
      name: "lastIndexOf",
      signature: "lastIndexOf(value: T, from?: number): number",
      doc: "Return the last index of a value, or -1; an optional start index limits the backward search.",
      params: [valueParam, optionalIndexParam("from", "Index to search backwards from.")],
      invoke: (list, args) => list.lastIndexOf(arg(args, 0, "value"), optArg<number>(args, 1)),
    },
    {
      name: "slice",
      signature: "slice(start?: number, end?: number): T[]",
      doc: "Return a shallow copy of a range as a fresh array.",
      params: [
        optionalIndexParam("start", "Inclusive start; defaults to 0."),
        optionalIndexParam("end", "Exclusive end; defaults to size."),
      ],
      invoke: (list, args) => list.slice(optArg<number>(args, 0), optArg<number>(args, 1)),
      resultKind: "list",
    },
    {
      name: "splice",
      signature: "splice(start: number, deleteCount?: number, ...items: T[]): T[]",
      doc: "Remove deleteCount elements at start and insert items there, returning the removed elements.",
      params: [
        indexParam("Start position; negative values count from the end.", "start"),
        optionalIndexParam(
          "deleteCount",
          "How many to remove; omit to remove everything from start to the end.",
        ),
        valuesParam("items", "[7, 8]", "JSON array of values to insert at start.", false),
      ],
      invoke: (list, args) => {
        const items = optArg<unknown[]>(args, 2) ?? [];
        return list.splice(arg<number>(args, 0, "start"), optArg<number>(args, 1), ...items);
      },
      resultKind: "list",
      mutates: true,
    },
    {
      name: "reverse",
      signature: "reverse(): this",
      doc: "Reverse the elements in place and return this.",
      invoke: (list) => list.reverse(),
      resultKind: "this",
      mutates: true,
    },
    {
      name: "sort",
      signature: "sort(compare?: (a, b) => number): this",
      doc: "Stable sort with an optional comparator; without one, JS string order is used.",
      params: [compareParam],
      invoke: (list, args) => list.sort(optArg<ComparatorFn>(args, 0)),
      resultKind: "this",
      mutates: true,
    },
    {
      name: "merge",
      signature: "merge(other: Iterable<T>): this",
      doc: "Append every value from another iterable (values are copied; other is not consumed).",
      params: [valuesParam("other", "[10, 11]", "JSON array of values to append.")],
      invoke: (list, args) => list.merge(arg<unknown[]>(args, 0, "other")),
      resultKind: "this",
      mutates: true,
    },
    {
      name: "split",
      signature: "split(index: number): this",
      doc: "Split at an index: the tail becomes a new list, the original keeps the head.",
      params: [indexParam("Split point; the element at index moves to the new right-hand list.")],
      invoke: (list, args) => list.split(arg<number>(args, 0, "index")),
      returnsInstance: true,
      mutates: true,
      note: `Returns a new live ${structureName} — use “Make live” to inspect it.`,
    },
  ];
}

/** Standard `static deserialize(json)` card. */
export function deserializeStatic(
  structureName: string,
  invoke: (json: unknown) => unknown,
): StaticMethodDescriptor {
  return {
    name: "deserialize",
    signature: `static deserialize<T>(json: unknown): ${structureName}<T>`,
    doc: `Rebuild a ${structureName} from the JSON record produced by serialize().`,
    params: [
      {
        name: "json",
        type: "string | object",
        required: true,
        kind: "json",
        placeholder: `{"type":"${structureName}","version":1,"values":[1,2,3]}`,
        description: `Serialized ${structureName} record (string or already-parsed object).`,
      },
    ],
    invoke: (args) => invoke(arg(args, 0, "json")),
    returnsInstance: true,
  };
}

/**
 * Read a field the library declares `private` (TypeScript-only visibility, so the
 * value is a normal own property at runtime).
 *
 * Why: ArrayDeque's ring, CursorList's cursor arena and XorLinkedList's XOR link
 * words are the visually interesting state of those classes, and none of them is
 * exposed by a public accessor. The visualizers read those fields reflectively and
 * fall back to a logical `toArray()` strip when a field is missing, so a future
 * rename degrades the drawing instead of breaking the page. Do not use this to
 * mutate anything.
 */
export function readPrivate<T>(instance: unknown, key: string): T | undefined {
  if (typeof instance !== "object" || instance === null) return undefined;
  const record = instance as Record<string, unknown>;
  if (!(key in record)) return undefined;
  return record[key] as T;
}

/** Array-field variant of {@link readPrivate}. */
export function readPrivateArray<T>(instance: unknown, key: string): T[] | undefined {
  const value = readPrivate<unknown>(instance, key);
  return Array.isArray(value) ? (value as T[]) : undefined;
}
