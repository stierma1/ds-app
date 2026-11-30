/**
 * The shared method/static/state surface of the suffix indexes.
 *
 * `SuffixArray`, `LCPArray` and `SuffixTree` all implement `SuffixIndex`, so their descriptors are
 * declared once. Every query records what it touched (`noteProbe`) so the visualizer can highlight
 * the matching SA range, the repeated region, or the two occurrences of an LCP pair.
 *
 * Caveat that shapes the whole module: the text is fixed at construction. These are indexes over
 * one immutable string — there is no insert. `clear()` empties the index (and its text).
 */
import { SuffixArray } from "@ds/suffix/index.ts";
import { arg, optArg } from "../../registry/types.ts";
import type {
  MethodDescriptor,
  ParamDescriptor,
  SnapshotField,
  StaticMethodDescriptor,
} from "../../registry/types.ts";
import { displayChar, noteProbe, probeOf, repeatInfo, terminatorOf } from "./table.ts";

interface SuffixLike {
  readonly text: string;
  readonly textLength: number;
  readonly size: number;
  readonly algorithm?: string;
  contains(pattern: string): boolean;
  count(pattern: string): number;
  search(pattern: string): number[];
  longestRepeatedSubstring(): { start: number; length: number };
  suffixArray(): Int32Array;
  lcpArray(): Int32Array;
  lcp(i: number, j: number): number;
  longestCommonSubstring(other: unknown): { startA: number; startB: number; length: number };
  bwt(): { last: string; primaryIndex: number };
  isEmpty(): boolean;
  clear(): void;
  toArray(): number[];
  serialize(): string;
  validate(): true | string;
}

function view<I>(instance: I): SuffixLike {
  return instance as unknown as SuffixLike;
}

const patternParam: ParamDescriptor = {
  name: "pattern",
  type: "string",
  required: true,
  kind: "string",
  placeholder: "ana",
  description: "Pattern to look for. The empty string throws RangeError — that is deliberate.",
};

const indexParam = (name: string, description: string): ParamDescriptor => ({
  name,
  type: "number",
  required: true,
  kind: "integer",
  placeholder: "0",
  description,
});

const otherTextParam: ParamDescriptor = {
  name: "otherText",
  type: "string",
  required: true,
  kind: "string",
  placeholder: "bandana",
  description:
    "The other text. The real API takes any StringIndex; the demo wraps this string in a temporary SuffixArray.",
};

const compactPatterns = (patterns: readonly number[]): string =>
  patterns.length <= 12 ? `[${patterns.join(", ")}]` : `[${patterns.slice(0, 12).join(", ")}, … +${patterns.length - 12}]`;

export function suffixMethods<I>(): readonly MethodDescriptor<I>[] {
  return [
    {
      name: "contains",
      signature: "contains(pattern: string): boolean",
      doc: "True when the text contains at least one occurrence, found by two binary searches.",
      params: [patternParam],
      invoke: (instance, args) => {
        const pattern = arg<string>(args, 0, "pattern");
        const result = view<I>(instance).contains(pattern);
        noteProbe(instance as object, { kind: "search", pattern });
        return result;
      },
      resultKind: "boolean",
    },
    {
      name: "count",
      signature: "count(pattern: string): number",
      doc: "Number of occurrences, computed as the width of the matching suffix-array range without listing it.",
      params: [patternParam],
      invoke: (instance, args) => {
        const pattern = arg<string>(args, 0, "pattern");
        const result = view<I>(instance).count(pattern);
        noteProbe(instance as object, { kind: "search", pattern });
        return result;
      },
      resultKind: "number",
    },
    {
      name: "search",
      signature: "search(pattern: string): number[]",
      doc: "Every occurrence start offset in ascending order, read off the matching SA range.",
      params: [patternParam],
      invoke: (instance, args) => {
        const pattern = arg<string>(args, 0, "pattern");
        const result = view<I>(instance).search(pattern);
        noteProbe(instance as object, { kind: "search", pattern });
        return result;
      },
      resultKind: "list",
      formatResult: (value) => {
        const positions = value as number[];
        if (positions.length === 0) return "[]  // no occurrences";
        return `${compactPatterns(positions)}\n\n${positions.length} occurrence(s) — offsets are code-unit positions in the fixed text`;
      },
    },
    {
      name: "longestRepeatedSubstring",
      signature: "longestRepeatedSubstring(): { start: number; length: number }",
      doc: "Leftmost longest substring that occurs at least twice, taken from the largest adjacent LCP.",
      invoke: (instance) => {
        noteProbe(instance as object, { kind: "repeat" });
        return view<I>(instance).longestRepeatedSubstring();
      },
      resultKind: "custom",
      formatResult: (value, instance) => {
        const result = value as { start: number; length: number };
        if (result.length === 0) return "{ start: 0, length: 0 }  // no repeated substring";
        const text = view<I>(instance).text;
        return `{ start: ${result.start}, length: ${result.length} }  // "${text.slice(result.start, result.start + result.length)}"`;
      },
    },
    {
      name: "suffixArray",
      signature: "suffixArray(): Int32Array",
      doc: "Fresh copy of the suffix array: suffix start offsets in lexicographic suffix order.",
      invoke: (instance) => view<I>(instance).suffixArray(),
      resultKind: "list",
      note: "SA[i] is where the i-th smallest suffix starts; this is exactly the table's SA[i] column.",
    },
    {
      name: "lcpArray",
      signature: "lcpArray(): Int32Array",
      doc: "Fresh copy of the Kasai LCP array; LCP[i] is the shared prefix length of SA[i-1] and SA[i] (LCP[0] = 0).",
      invoke: (instance) => view<I>(instance).lcpArray(),
      resultKind: "list",
    },
    {
      name: "lcp",
      signature: "lcp(i: number, j: number): number",
      doc: "Longest common prefix of the suffixes starting at positions i and j, answered by an RMQ over the LCP array.",
      params: [
        indexParam("i", "Start offset of the first suffix (0 ≤ i < textLength)."),
        indexParam("j", "Start offset of the second suffix."),
      ],
      invoke: (instance, args) => {
        const i = arg<number>(args, 0, "i");
        const j = arg<number>(args, 1, "j");
        const length = view<I>(instance).lcp(i, j);
        noteProbe(instance as object, { kind: "lcp", i, j, length });
        return length;
      },
      resultKind: "number",
    },
    {
      name: "longestCommonSubstring",
      signature: "longestCommonSubstring(other: StringIndex): { startA: number; startB: number; length: number }",
      doc: "Longest substring shared with another index (or, here, with another text), with both offsets.",
      params: [otherTextParam],
      invoke: (instance, args) => {
        const otherText = arg<string>(args, 0, "otherText");
        const result = view<I>(instance).longestCommonSubstring(new SuffixArray(otherText));
        noteProbe(instance as object, {
          kind: "common",
          startA: result.startA,
          startB: result.startB,
          length: result.length,
        });
        return result;
      },
      resultKind: "custom",
      formatResult: (value) => {
        const result = value as { startA: number; startB: number; length: number };
        return `{ startA: ${result.startA}, startB: ${result.startB}, length: ${result.length} }${
          result.length === 0 ? "  // nothing in common" : ""
        }`;
      },
    },
    {
      name: "bwt",
      signature: "bwt(): { last: string; primaryIndex: number }",
      doc: "Burrows–Wheeler last column of the text plus its terminator, and the row of the suffix that starts at 0.",
      invoke: (instance) => view<I>(instance).bwt(),
      resultKind: "custom",
      formatResult: (value) => {
        const result = value as { last: string; primaryIndex: number };
        const rendered = [...result.last]
          .map((char) => (char === "\0" ? "␀" : displayChar(char)))
          .join("");
        return `last          = "${rendered}"   (${result.last.length} = textLength + 1)\nprimaryIndex  = ${result.primaryIndex}      // row of the suffix starting at 0`;
      },
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True when the indexed text is empty.",
      invoke: (instance) => view<I>(instance).isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop the text and rebuild the index empty — there is no “insert” on a suffix index.",
      invoke: (instance) => {
        noteProbe(instance as object, { kind: "none" });
        return view<I>(instance).clear();
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "toArray",
      signature: "toArray(): number[]",
      doc: "The suffix array as a plain array of start offsets (identical to suffixArray(), not a copy of Int32Array).",
      invoke: (instance) => view<I>(instance).toArray(),
      resultKind: "list",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Versioned JSON record: the text, the alphabet/terminator options and (for SuffixArray) the algorithm.",
      invoke: (instance) => view<I>(instance).serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check that the suffix array is a permutation with the right order and that the LCP values are consistent.",
      invoke: (instance) => view<I>(instance).validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<number>",
      doc: "Iterate suffix start offsets in suffix-array order.",
      invoke: (instance) => (instance as unknown as Iterable<number>)[Symbol.iterator](),
      resultKind: "iterator",
      note: "Snapshot iterator over SA order, not text order.",
    },
  ];
}

/* -------------------------------------------------------------------------- */
/* Statics                                                                     */
/* -------------------------------------------------------------------------- */

const terminatorParam: ParamDescriptor = {
  name: "terminator",
  type: "string",
  required: false,
  kind: "string",
  default: '"\\0"',
  placeholder: "(default \\0)",
  description:
    "One code unit that must not occur in the text; it names the sentinel every suffix ends with and appears in the BWT.",
};

const alphabetParam: ParamDescriptor = {
  name: "alphabet",
  type: '"binary" | "ascii" | "unicode"',
  required: false,
  kind: "enum",
  default: "unicode",
  choices: [
    { label: "unicode (default)", value: "unicode" },
    { label: "ascii", value: "ascii" },
    { label: "binary ('0' / '1' only)", value: "binary" },
  ],
  description: "Text and patterns outside the alphabet throw RangeError.",
};

export interface SuffixStaticConfig<I> {
  label: string;
  /** Show the construction-algorithm enum (SuffixArray only). */
  algorithm?: boolean;
  create: (text: string, options: { algorithm?: string; terminator?: string; alphabet?: string }) => I;
  deserialize: (json: unknown) => I;
}

export function suffixStatics<I>(config: SuffixStaticConfig<I>): readonly StaticMethodDescriptor[] {
  const params: ParamDescriptor[] = [
    {
      name: "text",
      type: "string",
      required: true,
      kind: "string",
      placeholder: "banana",
      description: "The fixed text to index. It must not contain the terminator.",
    },
  ];
  if (config.algorithm) {
    params.push({
      name: "algorithm",
      type: '"doubling" | "sais"',
      required: false,
      kind: "enum",
      default: "sais",
      choices: [
        { label: "sais — O(n), default", value: "sais" },
        { label: "doubling — O(n log n)", value: "doubling" },
      ],
      description: "Construction algorithm for the suffix array.",
    });
  }
  params.push(terminatorParam, alphabetParam);

  return [
    {
      name: `new ${config.label}(text, options)`,
      signature: `new ${config.label}(text: string, options?: ${config.algorithm ? '{ algorithm?: "doubling" | "sais"; terminator?: string; alphabet?: string }' : "{ terminator?: string; alphabet?: string }"})`,
      doc: "Build an index over a new fixed text, replacing the live instance.",
      params,
      invoke: (args) =>
        config.create(arg<string>(args, 0, "text"), {
          algorithm: optArg<string>(args, 1),
          terminator: optArg<string>(args, config.algorithm ? 2 : 1),
          alphabet: optArg<string>(args, config.algorithm ? 3 : 2),
        }),
      returnsInstance: true,
    },
    {
      name: "deserialize",
      signature: `static ${config.label}.deserialize(json: unknown, options?): ${config.label}`,
      doc: "Rebuild the index from serialize() output; the text and options are restored and the index is rebuilt.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"SuffixArray","version":1,"text":"banana"}',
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

export function suffixState<I>(instance: I, extra?: readonly SnapshotField[]): readonly SnapshotField[] {
  const index = view<I>(instance);
  const lcp = index.lcpArray();
  let maxLcp = 0;
  for (const value of lcp) if (value > maxLcp) maxLcp = value;
  const repeat = repeatInfo(index);
  const terminator = terminatorOf(index);
  const probe = probeOf(instance as object);
  const fields: SnapshotField[] = [
    { label: "textLength", value: String(index.textLength), hint: "n — every suffix index has n entries" },
    { label: "distinct suffixes", value: String(index.size), hint: "one per start offset, sentinel excluded" },
    { label: "max LCP", value: String(maxLcp), hint: "longest shared prefix of two adjacent suffixes" },
    {
      label: "longest repeat",
      value: repeat ? `"${repeat.text}" ×${repeat.length} @ ${repeat.start}` : "—",
      hint: "derived from the largest adjacent LCP",
    },
    { label: "terminator", value: terminator === "\0" ? "\\0 (␀)" : displayChar(terminator), hint: "sentinel appended to every suffix" },
    { label: "bwt primaryIndex", value: String(index.bwt().primaryIndex), hint: "row of the suffix starting at 0 in the last column" },
    {
      label: "last query",
      value:
        probe.kind === "search"
          ? `search("${probe.pattern}")`
          : probe.kind === "repeat"
            ? "longestRepeatedSubstring()"
            : probe.kind === "lcp"
              ? `lcp(${probe.i}, ${probe.j})`
              : probe.kind === "common"
                ? "longestCommonSubstring()"
                : "—",
      hint: "the probe the visualization is highlighting",
    },
  ];
  if (index.algorithm !== undefined) {
    fields.splice(1, 0, {
      label: "construction",
      value: index.algorithm === "sais" ? "SA-IS — O(n)" : "prefix doubling — O(n log n)",
      hint: "the algorithm the instance was built with",
    });
  }
  return [...fields, ...(extra ?? [])];
}
