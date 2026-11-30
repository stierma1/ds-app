/**
 * BitSet — one bit per integer in a fixed universe, stored in a Uint32Array.
 *
 * Two views: the bit grid (every value in the universe, lit or dark, with the last queried value
 * marked and its rank/select statistics) and the word table (the actual Uint32Array words, so the
 * word-parallel algebra is visible).
 */
import { BitSet } from "@ds/sets/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import { cellsFromValues, renderGrid, renderSequence } from "../../viz/index.ts";
import {
  binarySetMethods,
  compose,
  containerSetMethods,
  fmt,
  gridBlock,
  jsonParam,
  numberParam,
  valueParam,
} from "./common.ts";
import { lastOp, tracked } from "./last-op.ts";

const UNIVERSE = 64;
const SEED_VALUES: readonly number[] = [0, 1, 3, 7, 8, 15, 21, 34, 55, 63];
const WORD_BITS = 32;

const bitValueParam: ParamDescriptor = numberParam(
  "value",
  "Integer in [0, universe). Out-of-range values throw RangeError; hasValue returns false instead.",
  "21",
);

const otherParam = jsonParam(
  "other",
  "Iterable<number>",
  "[1, 2, 3]",
  "JSON array of integers. A BitSet over the same universe is processed word-by-word; anything else element by element.",
);

interface WordView {
  words: number[];
  universe: number;
}

/** The word array, read from serialize() so the drawing uses the real storage. */
function readWords(set: BitSet): WordView | null {
  try {
    const record = JSON.parse(set.serialize()) as { words?: unknown; universe?: unknown };
    if (!Array.isArray(record.words) || typeof record.universe !== "number") return null;
    return { words: record.words as number[], universe: record.universe };
  } catch {
    return null;
  }
}

function bitAt(words: readonly number[], index: number): boolean {
  const word = words[Math.floor(index / WORD_BITS)] ?? 0;
  return ((word >>> index % WORD_BITS) & 1) === 1;
}

function popcount(value: number): number {
  let x = value >>> 0;
  x -= (x >>> 1) & 0x55555555;
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  x = (x + (x >>> 4)) & 0x0f0f0f0f;
  return (Math.imul(x, 0x01010101) >>> 24) & 0xff;
}

export const bitSet = defineStructure<BitSet>({
  meta: {
    id: "bit-set",
    name: "BitSet",
    module: "sets",
    phase: 2,
    family: "Fixed-universe bit vector",
    summary:
      "Set of non-negative integers from a fixed universe, stored one bit per value in a Uint32Array; set algebra against another BitSet over the same universe runs word-parallel in O(universe / 32).",
    useCases:
      "BitSet wins whenever the universe is small, dense and made of non-negative integers: membership is a single bit test with no hashing, and union/intersection/difference become word-wise AND/OR/XOR over a Uint32Array, so a 10,000-element universe is 313 words of work regardless of how many bits are set. That makes it ideal for visited-sets in grid and graph searches, sieve-of-Eratosthenes bitmaps, permission masks and dense id sets. The trade-off against HashSet is that the universe must be fixed at construction and paid for up front — 1 bit per possible value even when the set is empty — and iterating costs O(universe / 32) because every word is scanned. Against SortedArraySet it gives up ordering-with-gaps and O(1) min/max in exchange for far denser storage and word-parallel algebra. Choose BitSet for dense integer domains; choose HashSet for sparse or unbounded ones.",
    complexity: [
      { operation: "add / delete / has", bound: "O(1)", note: "one bit operation, no allocation" },
      { operation: "union / intersection / difference", bound: "O(universe / 32)", note: "word-parallel for a same-universe BitSet; O(u/32 + m) otherwise" },
      { operation: "isSubsetOf / equals", bound: "O(universe / 32)", note: "one word comparison per word" },
      { operation: "toArray / iteration", bound: "O(universe / 32 + n)", note: "scans every word, peels set bits with clz32" },
      { operation: "clear", bound: "O(universe / 32)", note: "allocates a fresh zeroed array" },
      { operation: "space", bound: "O(universe / 8) bytes", note: "fixed, independent of how many values are set" },
    ],
    caveats: [
      "The universe is fixed at construction: no value outside [0, universe) can ever be stored, and add/delete/has throw RangeError for one.",
      "Costs one bit per possible value even when the set is nearly empty — sparse sets waste memory compared with HashSet.",
      "Word-parallel fast paths only apply to another BitSet over the identical universe; any other iterable falls back to element-wise work.",
      "Iteration is O(universe / 32) even for a tiny set, because every word is scanned.",
    ],
    tags: ["set", "bitset", "bitmap", "word parallel", "fixed universe"],
  },

  factory: {
    create: () => {
      const set = new BitSet(UNIVERSE);
      for (const value of SEED_VALUES) set.add(value);
      return set;
    },
    initialState:
      "Universe 0…63 with 10 bits set (0, 1, 3, 7, 8, 15, 21, 34, 55, 63). The grid is the whole bit array; the word table below it is the Uint32Array the set actually stores.",
  },

  methods: [
    ...tracked(containerSetMethods<number>(bitValueParam, "Snapshots toArray() (an O(universe / 32) scan) first; mutating mid-iteration throws ConcurrentModificationError.")),
    {
      name: "hasValue",
      signature: "hasValue(value: number): boolean",
      doc: "Membership test that returns false instead of throwing for non-integers or values outside the universe.",
      params: [bitValueParam],
      invoke: (set, args) => set.hasValue(arg<number>(args, 0, "value")),
      resultKind: "boolean",
    },
    ...tracked(binarySetMethods<number>(otherParam, (raw) => raw as Iterable<number>)),
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize(json): BitSet",
      doc: "Rebuild a BitSet from the universe and words recorded by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"BitSet","version":1,"universe":64,"words":[1,2,3]}',
          description: "Serialized BitSet record.",
        },
      ],
      invoke: (args) => {
        const json = args[0];
        if (json === undefined) throw new TypeError("json is required");
        return BitSet.deserialize(json);
      },
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Bit grid + word array",
    note: "Both views are the real storage: the grid decodes the Uint32Array that serialize() reports, and the word table shows those words and their popcounts.",
    render(host, set) {
      const view = readWords(set);
      const op = lastOp(set);
      const values = set.toArray();
      const target = typeof op?.value === "number" ? op.value : null;
      const words = view?.words ?? [];
      const wordRows = words.map((word, index) => {
        const bits = values.filter((value) => Math.floor(value / WORD_BITS) === index);
        return [
          String(index),
          `0x${(word >>> 0).toString(16).padStart(8, "0")}`,
          String(popcount(word)),
          bits.length === 0 ? "—" : bits.join(" "),
        ];
      });

      const gridRows: string[][] = [];
      for (let row = 0; row < UNIVERSE / 8; row += 1) {
        const cells: string[] = [];
        for (let column = 0; column < 8; column += 1) {
          const index = row * 8 + column;
          cells.push(bitAt(words, index) ? "1" : "0");
        }
        gridRows.push(cells);
      }
      const highlight =
        target !== null && target >= 0 && target < UNIVERSE
          ? [[Math.floor(target / 8), target % 8] as const]
          : [];

      const rank = target === null ? null : values.filter((value) => value < target).length;
      const selectIndex = target === null ? null : values.indexOf(target) + 1;

      compose(host, [
        {
          title: `universe ${set.universe} · ${fmt((set.size / set.universe) * 100, 1)}% dense · ${values.length} bit(s) set`,
          render: (parent) =>
            renderGrid(parent, gridRows, {
              headers: ["0", "1", "2", "3", "4", "5", "6", "7"],
              rowHeaders: Array.from({ length: UNIVERSE / 8 }, (_, row) => `${row * 8}–${row * 8 + 7}`),
              caption:
                target === null
                  ? "run add/has/delete to mark a bit and see its rank/select statistics."
                  : `last ${op?.op}(${target}) → bit ${target} in word ${Math.floor(target / 32)}, popcount ${popcount(words[Math.floor(target / 32)] ?? 0)} · rank(${target}) = ${rank} set bits below · select(${selectIndex === 0 ? "—" : String(selectIndex)}) = ${selectIndex === 0 ? "— (not set)" : String(target)}`,
              highlightCells: highlight,
            }),
        },
        gridBlock(
          "the Uint32Array behind it",
          wordRows.length === 0 ? [["0", "0x00000000", "0", "—"]] : wordRows,
          ["word", "hex", "popcount", "set bits"],
          {
            caption:
              "union / intersection / difference are one AND/OR/XOR per word, which is why algebra costs O(universe / 32) rather than O(n).",
          },
        ),
        {
          title: "members in ascending order",
          render: (parent) =>
            renderSequence(parent, cellsFromValues(values), {
              maxCells: 64,
              emptyLabel: "no bits set",
              pointers:
                target !== null
                  ? values
                      .map((value, index) => (value === target ? { index, label: "last value", tone: "hot" as const } : null))
                      .filter((pointer): pointer is { index: number; label: string; tone: "hot" } => pointer !== null)
                  : [],
            }),
        },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (set) => {
    const values = set.toArray();
    const words = readWords(set);
    const op = lastOp(set);
    const target = typeof op?.value === "number" ? op.value : null;
    return [
      { label: "universe", value: String(set.universe) },
      { label: "size", value: String(set.size), hint: "bits set, not bytes used" },
      {
        label: "density",
        value: fmt(set.universe === 0 ? 0 : set.size / set.universe, 4),
        hint: "size / universe",
      },
      { label: "words", value: String(words?.words.length ?? Math.ceil(set.universe / 32)), hint: "Uint32 entries" },
      { label: "memory", value: `${Math.ceil(set.universe / 8)} bytes fixed`, hint: "1 bit per universe value" },
      { label: "min / max", value: values.length === 0 ? "—" : `${values[0]} / ${values[values.length - 1]}` },
      {
        label: "last rank / select",
        value:
          target === null
            ? "—"
            : `rank ${values.filter((value) => value < target).length} · select ${values.indexOf(target) + 1 || "—"}`,
        hint: "rank = set bits below the value; select(k) = the k-th set bit",
      },
    ];
  },
});
