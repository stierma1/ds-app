/**
 * PHASE 7 — fusion tree adapter (id `fusion-tree`).
 *
 * Honesty first: this library's FusionTree is a static, sorted directory that answers with
 * binary search. It does not pack keys into a word and does not perform the parallel
 * comparison that gives a real fusion tree its O(log_w n) bound. The drawing therefore shows
 * the real `_keys` directory and the real binary-search path, plus a clearly labelled
 * *conceptual* sketch layer (which keys a B ≈ w^(1/5) node would sample) so the idea is
 * visible without pretending the implementation does word tricks.
 */
import { FusionTree } from "@ds/integer-keys/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { StructureVisualizer } from "../../registry/types.ts";
import {
  binary,
  canvas,
  drawBox,
  drawLine,
  drawText,
  intParam,
  seededKeys,
  theme,
} from "./shared.ts";

interface FusionView {
  _bits: number;
  _keys: number[];
}

type Op =
  | { kind: "query"; query: string; key: number; result: number | undefined; steps: Array<{ lo: number; hi: number; mid: number; key: number }> }
  | { kind: "insert"; key: number }
  | { kind: "other" };

const memory = new WeakMap<object, Op>();
const BITS = 16;
/** "Legible size": 8 keys, one node's worth. */
const SEED_COUNT = 8;
const B = 3;

function viewOf(tree: FusionTree<number>): FusionView {
  return tree as unknown as FusionView;
}

/** Replay the real binary search over `_keys` so the probe path is not invented. */
function searchPath(tree: FusionTree<number>, key: number): NonNullable<Extract<Op, { kind: "query" }>>["steps"] {
  const keys = viewOf(tree)._keys;
  const steps: Array<{ lo: number; hi: number; mid: number; key: number }> = [];
  let lo = 0;
  let hi = keys.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    steps.push({ lo, hi, mid, key: keys[mid] as number });
    if (keys[mid] === key) break;
    if ((keys[mid] as number) < key) lo = mid + 1;
    else hi = mid - 1;
  }
  return steps;
}

function opText(op: Op | undefined): string {
  if (op === undefined) return "no operation yet";
  if (op.kind === "other") return "operation";
  if (op.kind === "insert") return `set(${op.key}) — immutable, so this throws`;
  return `${op.query}(${op.key}) → ${op.result === undefined ? "none" : op.result}`;
}

const visualizer: StructureVisualizer<FusionTree<number>> = {
  view: "Sorted directory + conceptual sketch",
  note:
    "The key directory, the binary-search path and the query bounds are real. The sketch row is conceptual: a real fusion tree packs w^(1/5) keys and their distinguishing bits into one word and compares them in parallel; JavaScript has no portable word-parallel compare, so this reference implementation stores sorted keys and binary-searches them.",
  render(host, tree, _ctx) {
    const view = viewOf(tree);
    const op = memory.get(tree);
    const keys = view._keys;
    const probe = op !== undefined && "key" in op ? op.key : (keys[0] ?? 0);
    const steps = op?.kind === "query" ? op.steps : [];
    const lastMid = steps.length > 0 ? (steps[steps.length - 1] as { mid: number }).mid : -1;

    const width = Math.max(860, 80 + keys.length * 92);
    const height = 360;
    const { svg } = canvas(
      host,
      width,
      height,
      `${keys.length} keys in a ${BITS}-bit universe · B ≈ w^(1/5) = ${B} · ${opText(op)}`,
    );

    drawText(svg, 24, 22, `node directory (real _keys, sorted)`, { anchor: "start", size: 11, weight: 600 });
    drawText(svg, 24, 40, `binary search compared ${steps.length} key${steps.length === 1 ? "" : "s"} for ${probe}`, {
      anchor: "start",
      size: 10,
      color: theme.muted,
    });

    const cellW = 76;
    const cellH = 38;
    const startX = 44;
    const keyY = 62;
    for (let index = 0; index < keys.length; index++) {
      const key = keys[index] as number;
      const tone = index === lastMid ? "hot" : probe === key ? "good" : "normal";
      drawBox(svg, startX + index * cellW, keyY, cellW - 8, cellH, { tone });
      drawText(svg, startX + index * cellW + (cellW - 8) / 2, keyY + 13, String(key), { size: 12, weight: 600 });
      drawText(svg, startX + index * cellW + (cellW - 8) / 2, keyY + 28, binary(key, BITS), {
        size: 8,
        color: theme.muted,
      });
    }

    // Conceptual sketch: every B-th key becomes a sketch entry, the others are compressed out.
    const sketchY = keyY + cellH + 34;
    drawText(svg, 24, sketchY - 12, "conceptual sketch word — every B-th key, distinguishing bits only (not implemented here)", {
      anchor: "start",
      size: 10,
      color: theme.faint,
    });
    for (let index = 0; index < keys.length; index++) {
      const sampled = index % B === 0;
      if (!sampled) continue;
      const key = keys[index] as number;
      drawBox(svg, startX + index * cellW + 10, sketchY, cellW - 28, 26, {
        tone: "dim",
        dashed: true,
        rx: 3,
      });
      drawText(svg, startX + index * cellW + 10 + (cellW - 28) / 2, sketchY + 13, String(key), {
        size: 10,
        color: theme.muted,
      });
      drawLine(svg, startX + index * cellW + (cellW - 8) / 2, keyY + cellH, startX + index * cellW + 10 + (cellW - 28) / 2, sketchY, {
        tone: "dim",
        dashed: true,
      });
    }

    // Bounds narrowing: the real binary search invariants.
    const searchY = sketchY + 54;
    drawText(svg, 24, searchY, "search bounds [lo, hi] and the probed midpoint", {
      anchor: "start",
      size: 10,
      color: theme.accent,
    });
    if (steps.length === 0) {
      drawText(svg, 24, searchY + 22, "run get, predecessor or successor to record a search", {
        anchor: "start",
        size: 10,
        color: theme.faint,
      });
    } else {
      let lineX = 24;
      for (const step of steps.slice(0, 6)) {
        drawText(svg, lineX, searchY + 22, `[${step.lo}, ${step.hi}] mid ${step.mid} → ${step.key}`, {
          anchor: "start",
          size: 9,
          mono: true,
          color: theme.muted,
        });
        lineX += 150;
      }
    }

    drawText(svg, 24, height - 44, `universe 2^${BITS} = ${2 ** BITS} · sorted directory answers in O(log n); a real fusion tree answers in O(log_w n) with one word operation per node.`, {
      anchor: "start",
      size: 10,
      color: theme.faint,
    });
    drawText(svg, 24, height - 24, "immutable: set and delete throw UnsupportedError; build with fromEntries / fromSortedEntries / fromKeys.", {
      anchor: "start",
      size: 10,
      color: theme.bad,
    });
  },
};

const keyParam = intParam("key", "Integer key in [0, 2^16).", { defaultValue: "30000" });

export const fusionTree = defineStructure<FusionTree<number>>({
  meta: {
    id: "fusion-tree",
    name: "FusionTree",
    module: "integer-keys",
    phase: 7,
    family: "Static word-packed integer search",
    summary:
      "A fusion tree answers predecessor/successor over a bounded universe in O(log_w n) by packing B ≈ w^(1/5) keys and their distinguishing bits into one machine word and comparing all of them in parallel.",
    useCases:
      "Fusion trees matter when n is large enough that log n dominates but keys still fit a machine word — the classic example being integer dictionaries inside a database or routing table that must answer predecessor queries without the memory blow-up of a vEB tree. They are also the theoretical bridge to the O(log n / log log n) integer-sorting bound, which is why they appear in algorithm courses and in latency-critical lookup engines where one word comparison costs the same as a branch. Against a vEB tree, a fusion tree gives O(log_w n) with O(n) space but is far harder to implement and only wins when n is genuinely huge; against a sorted array it wins only for dynamic sets. In practice most systems choose a B-tree or a y-fast trie because constant factors and cache behaviour dominate the asymptotics.",
    complexity: [
      { operation: "predecessor / successor", bound: "O(log_w n)", note: "B ≈ w^(1/5) keys fused per node; w is the machine word" },
      { operation: "get / has", bound: "O(log_w n)", note: "same fused descent" },
      { operation: "min / max", bound: "O(1)", note: "leftmost / rightmost leaf" },
      { operation: "set / delete", bound: "unsupported", note: "the reference implementation is static" },
      { operation: "space", bound: "O(n)", note: "linear in keys, independent of universe size" },
      { operation: "build", bound: "O(n log n)", note: "sorting the entries" },
      { operation: "reference implementation query", bound: "O(log n)", note: "this teaching version stores `_keys` and binary-searches" },
    ],
    caveats: [
      "Universe limitation: keys must be integers in [0, 2^bits) with bits in [1, 32], and the real word trick needs a machine word wide enough to pack B keys plus their distinguishing bits.",
      "This reference implementation is a simplified static sketch: it stores sorted keys and binary-searches them (O(log n)), with no packed words, no sketch compression and no parallel comparison. The sketch layer in the drawing is conceptual.",
      "It is immutable: set() and delete() throw UnsupportedError; construct with fromEntries, fromSortedEntries, build or fromKeys.",
      "Fusion trees are theoretically important but rarely the right engineering choice: a B-tree or y-fast trie usually wins on constant factors and cache locality.",
    ],
    tags: ["integer", "word-ram", "static", "predecessor", "theory"],
  },
  factory: {
    create(ctx) {
      return FusionTree.fromEntries(
        seededKeys(ctx.seed, BITS, SEED_COUNT).map((key): [number, number] => [key, key]),
        { bits: BITS },
      );
    },
    initialState: "16-bit universe, 8 seeded keys, immutable sorted directory (one fusion node).",
  },
  methods: [
    {
      name: "get",
      signature: "get(key: number): number | undefined",
      doc: "Look up a key in the sorted directory.",
      params: [keyParam],
      invoke: (tree, args) => {
        const key = arg<number>(args, 0, "key");
        const result = tree.get(key);
        memory.set(tree, { kind: "query", query: "get", key, result, steps: searchPath(tree, key) });
        return result;
      },
      resultKind: "scalar",
    },
    {
      name: "has",
      signature: "has(key: number): boolean",
      doc: "Membership test.",
      params: [keyParam],
      invoke: (tree, args) => tree.has(arg<number>(args, 0, "key")),
      resultKind: "boolean",
    },
    {
      name: "predecessor",
      signature: "predecessor(key: number): [number, number] | undefined",
      doc: "Largest entry strictly below key.",
      params: [keyParam],
      invoke: (tree, args) => {
        const key = arg<number>(args, 0, "key");
        const entry = tree.predecessor(key);
        memory.set(tree, { kind: "query", query: "predecessor", key, result: entry?.[0], steps: searchPath(tree, key) });
        return entry;
      },
      resultKind: "json",
    },
    {
      name: "successor",
      signature: "successor(key: number): [number, number] | undefined",
      doc: "Smallest entry strictly above key.",
      params: [keyParam],
      invoke: (tree, args) => {
        const key = arg<number>(args, 0, "key");
        const entry = tree.successor(key);
        memory.set(tree, { kind: "query", query: "successor", key, result: entry?.[0], steps: searchPath(tree, key) });
        return entry;
      },
      resultKind: "json",
    },
    {
      name: "min",
      signature: "min(): [number, number] | undefined",
      doc: "Smallest entry.",
      invoke: (tree) => tree.min(),
      resultKind: "json",
    },
    {
      name: "max",
      signature: "max(): [number, number] | undefined",
      doc: "Largest entry.",
      invoke: (tree) => tree.max(),
      resultKind: "json",
    },
    {
      name: "keys",
      signature: "keys(): IterableIterator<number>",
      doc: "Ascending keys of the directory.",
      invoke: (tree) => [...tree.keys()],
      resultKind: "list",
    },
    {
      name: "size",
      signature: "size: number",
      doc: "Number of stored keys.",
      invoke: (tree) => tree.size,
      resultKind: "number",
    },
    {
      name: "set",
      signature: "set(key: number, value: number): this",
      doc: "Documented but unsupported: the fusion tree is immutable.",
      params: [keyParam],
      invoke: (tree, args) => {
        const key = arg<number>(args, 0, "key");
        memory.set(tree, { kind: "insert", key });
        return tree.set(key, key);
      },
      resultKind: "this",
      note: "throws UnsupportedError",
    },
    {
      name: "delete",
      signature: "delete(key: number): boolean",
      doc: "Documented but unsupported: the fusion tree is immutable.",
      params: [keyParam],
      invoke: (tree, args) => tree.delete(arg<number>(args, 0, "key")),
      resultKind: "boolean",
      note: "throws UnsupportedError",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the sorted-directory invariants.",
      invoke: (tree) => tree.validate(),
      resultKind: "boolean",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Serialize the sorted entries and bit width.",
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
  ],
  statics: [
    {
      name: "fromKeys",
      signature: "FusionTree.fromKeys(keys: Iterable<number>, { bits }): FusionTree<number>",
      doc: "Build an immutable tree from integer keys, each mapped to itself.",
      params: [{
        name: "keys",
        type: "integer[]",
        required: true,
        kind: "string",
        default: "3, 16, 300, 4096",
        placeholder: "3, 16, 300, 4096",
        description: "Comma-separated integer keys in [0, 2^16).",
        parse: (raw) => raw.split(/[,\s]+/).filter(Boolean).map(Number),
      }],
      invoke: (args) => {
        const source = args[0];
        const keys = Array.isArray(source)
          ? source.map(Number)
          : String(source ?? "").split(/[,\s]+/).filter(Boolean).map(Number);
        if (keys.some((key) => !Number.isInteger(key) || key < 0 || key >= 2 ** BITS)) {
          throw new RangeError(`keys must be integers in [0, 2^${BITS})`);
        }
        return FusionTree.fromKeys(keys, { bits: BITS });
      },
      resultKind: "this",
      returnsInstance: true,
    },
  ],
  visualizer,
  deriveState(tree) {
    const view = viewOf(tree);
    const op = memory.get(tree);
    return [
      { label: "size", value: String(tree.size) },
      { label: "universe", value: `2^${view._bits} = ${2 ** view._bits}` },
      { label: "word size", value: `${view._bits} bits; B ≈ w^(1/5) = ${B} per node` },
      { label: "implementation", value: "static sorted directory + binary search (no packed words)" },
      { label: "last op", value: opText(op) },
    ];
  },
});
