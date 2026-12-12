/**
 * PHASE 7 — x-fast trie adapter (id `x-fast-trie`).
 *
 * A binary trie over `bits`-bit keys with one hash table per level and leaves threaded in
 * sorted order. The drawing shows the real `_levels` hash bands (each box is one live
 * prefix), the deepest-prefix binary search a query performs, and the leaf linked list.
 * The search path is replayed with the same `prefixAt` arithmetic the class uses.
 */
import { XFastTrie } from "@ds/integer-keys/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { StructureVisualizer } from "../../registry/types.ts";
import {
  binary,
  canvas,
  drawBox,
  drawLine,
  drawText,
  intParam,
  keyLabel,
  seededKeys,
  theme,
} from "./shared.ts";

interface XNodeView {
  key: number;
  first: number;
  last: number;
  prev: XNodeView | null;
  next: XNodeView | null;
}

interface XView {
  _bits: number;
  _levels: Array<Map<number, XNodeView>>;
  _head: XNodeView | null;
}

interface Probe {
  key: number;
  levels: Array<{ level: number; prefix: number; found: boolean }>;
  deepest: number;
  result: number | undefined;
  kind: string;
}

const memory = new WeakMap<object, Probe>();
const BITS = 8;

function viewOf(trie: XFastTrie<number>): XView {
  return trie as unknown as XView;
}

function prefixAt(bits: number, key: number, level: number): number {
  return level === 0 ? 0 : key >>> (bits - level);
}

function replay(trie: XFastTrie<number>, key: number, kind: string, result: number | undefined): Probe {
  const view = viewOf(trie);
  const bits = view._bits;
  const levels: Probe["levels"] = [];
  let low = 0;
  let high = bits;
  while (low < high) {
    const middle = (low + high + 1) >>> 1;
    const prefix = prefixAt(bits, key, middle);
    const found = view._levels[middle]?.has(prefix) ?? false;
    levels.push({ level: middle, prefix, found });
    if (found) low = middle;
    else high = middle - 1;
  }
  return { key, levels, deepest: low, result, kind };
}

function listLength(view: XView): number {
  let node = view._head;
  let count = 0;
  while (node !== null) {
    count++;
    node = node.next;
  }
  return count;
}

const visualizer: StructureVisualizer<XFastTrie<number>> = {
  view: "Hashed trie levels + leaf list",
  note:
    "Every band is a real `_levels` hash table: a box exists only for a prefix that is actually present. The orange outline marks the levels probed by the last query's binary search; the leaf row is the real prev/next list.",
  render(host, trie, _ctx) {
    const view = viewOf(trie);
    const bits = view._bits;
    const probe = memory.get(trie);
    const probes = probe?.levels ?? [];

    const width = 900;
    const rowHeight = 30;
    const top = 44;
    const left = 126;
    const height = top + (bits + 1) * rowHeight + 96;
    const { svg } = canvas(
      host,
      width,
      height,
      probe === undefined
        ? `${bits + 1} hashed levels, ${trie.size} leaves, no query yet`
        : `${probe.kind}(${probe.key}) → ${keyLabel(probe.result)} · ${probes.length} level probes, deepest ${probe.deepest}`,
    );

    drawText(svg, 16, 20, "level / prefix width", { anchor: "start", size: 10, color: theme.muted });
    drawText(svg, 16, 36, "binary search over levels", { anchor: "start", size: 10, color: theme.accent });

    const cellW = 46;
    const cellH = 20;
    const gap = 6;
    for (let level = 0; level <= bits; level++) {
      const y = top + level * rowHeight;
      const isProbe = probes.some((entry) => entry.level === level);
      const probeEntry = probes.find((entry) => entry.level === level);
      const deepest = probe !== undefined && probe.deepest === level;
      drawText(svg, 16, y + cellH / 2, `L${level}`, { anchor: "start", size: 10, color: theme.muted });
      drawText(svg, 48, y + cellH / 2, `${bits - level} bits`, { anchor: "start", size: 9, color: theme.faint });
      if (isProbe) {
        drawBox(svg, 112, y - 3, width - 128, cellH + 6, {
          tone: probeEntry?.found ? "good" : "bad",
          dashed: true,
          rx: 3,
        });
      }
      const map = view._levels[level] ?? new Map<number, XNodeView>();
      const prefixes = [...map.keys()].sort((a, b) => a - b);
      let x = left;
      for (const prefix of prefixes) {
        const node = map.get(prefix) as XNodeView;
        const leaf = level === bits;
        const tone = probe !== undefined && prefixAt(bits, probe.key, level) === prefix && isProbe
          ? "good"
          : deepest && prefixAt(bits, probe?.key ?? 0, level) === prefix
            ? "hot"
            : "normal";
        drawBox(svg, x, y, cellW, cellH, { tone, rx: 3 });
        drawText(svg, x + cellW / 2, y + cellH / 2, leaf ? String(node.key) : String(prefix), {
          size: 9,
          color: tone === "normal" ? theme.text : theme.text,
        });
        x += cellW + gap;
      }
      if (prefixes.length === 0) {
        drawText(svg, left + 4, y + cellH / 2, "∅", { anchor: "start", size: 10, color: theme.faint });
      }
    }

    // Leaf linked list: the real prev/next threading.
    const leafY = top + (bits + 1) * rowHeight + 18;
    drawText(svg, 16, leafY + 8, "leaves (sorted)", { anchor: "start", size: 10, color: theme.muted });
    const head = view._head;
    const keys: number[] = [];
    let node = head;
    while (node !== null && keys.length < 40) {
      keys.push(node.key);
      node = node.next;
    }
    let x = left;
    for (let index = 0; index < keys.length; index++) {
      drawBox(svg, x, leafY, 56, 22, { tone: "good", rx: 3 });
      drawText(svg, x + 28, leafY + 11, String(keys[index]), { size: 10 });
      if (index + 1 < keys.length) {
        drawLine(svg, x + 58, leafY + 11, x + 70, leafY + 11, { tone: "good" });
        drawText(svg, x + 64, leafY + 4, "→", { size: 9, color: theme.good });
      }
      x += 72;
    }
    drawText(svg, 16, leafY + 42, `${listLength(view)} leaves · deepest-prefix lookup + one neighbour step gives predecessor/successor`, {
      anchor: "start",
      size: 10,
      color: theme.muted,
    });
  },
};

const keyParam = intParam("key", "Integer key in [0, 2^8).", { defaultValue: "154" });

export const xFastTrie = defineStructure<XFastTrie<number>>({
  meta: {
    id: "x-fast-trie",
    name: "XFastTrie",
    module: "integer-keys",
    phase: 7,
    family: "Hashed binary trie",
    summary:
      "An x-fast trie indexes every node of a binary trie over the universe in one hash table per level, so a query binary-searches the levels for the deepest matching prefix and then reads a neighbour in the sorted leaf list.",
    useCases:
      "Use an x-fast trie when integer keys have a fixed small bit width and lookups must be constant-time expected with a very small constant: network forwarding tables keyed by prefix bits, in-memory dictionaries in front of a slower store, and interval/ordering indexes where predecessor and successor dominate. The per-level hash tables turn the usual O(log U) trie walk into O(log log U) level probes, and the threaded leaves make the final predecessor/successor step O(1). Its cost is structure: O(n log U) nodes and a hash table for every level, plus a sorted doubly linked leaf list, so memory is the reason y-fast tries exist — they sample representatives and keep linear space. A vEB tree is the deterministic alternative when you cannot tolerate hashing, and a sorted array wins for static keys.",
    complexity: [
      { operation: "get / has", bound: "O(1) expected", note: "deepest-prefix binary search over the bits + 1 level tables" },
      { operation: "predecessor / successor", bound: "O(log log U) expected", note: "level search plus one leaf neighbour" },
      { operation: "set / delete", bound: "O(log U) expected", note: "creates or removes one node per level" },
      { operation: "min / max", bound: "O(1)", note: "head and tail of the leaf list" },
      { operation: "space", bound: "O(n log U)", note: "one hashed node per level per key" },
      { operation: "iterate keys", bound: "O(n)", note: "follow next pointers" },
      { operation: "validate", bound: "O(n log U)", note: "checks level tables and leaf links" },
    ],
    caveats: [
      "Keys must be integers in [0, 2^bits) with bits in [1, 32]; the universe is fixed at construction.",
      "All bounds are expected, not worst case: a bad hash distribution (or an adversarial key set under a fixed seed) degrades the level tables toward O(log U) per probe.",
      "Memory is the weak point: one node per level per key is O(n log U), far more than a y-fast trie's O(n), and the leaf list adds two pointers per key.",
      "Deletion removes nodes bottom-up only while a node has no remaining children, so the level tables always describe exactly the live prefixes.",
    ],
    tags: ["integer", "trie", "hashing", "predecessor", "universe"],
  },
  factory: {
    create(ctx) {
      const trie = new XFastTrie<number>({ bits: BITS, rng: ctx.seed });
      for (const key of seededKeys(ctx.seed, BITS, 8)) trie.set(key, key);
      return trie;
    },
    initialState: "8-bit universe, 8 seeded keys, one hash table per level (0…8).",
  },
  methods: [
    {
      name: "set",
      signature: "set(key: number, value: number): this",
      doc: "Insert or replace a key, creating one trie node per level as needed.",
      params: [keyParam],
      invoke: (trie, args) => {
        const key = arg<number>(args, 0, "key");
        trie.set(key, key);
        memory.set(trie, replay(trie, key, "set", key));
        return trie;
      },
      resultKind: "this",
      mutates: true,
    },
    {
      name: "get",
      signature: "get(key: number): number | undefined",
      doc: "Look up a value by its leaf key.",
      params: [keyParam],
      invoke: (trie, args) => {
        const key = arg<number>(args, 0, "key");
        const result = trie.get(key);
        memory.set(trie, replay(trie, key, "get", result));
        return result;
      },
      resultKind: "scalar",
    },
    {
      name: "has",
      signature: "has(key: number): boolean",
      doc: "Membership test using the level hash tables.",
      params: [keyParam],
      invoke: (trie, args) => trie.has(arg<number>(args, 0, "key")),
      resultKind: "boolean",
    },
    {
      name: "delete",
      signature: "delete(key: number): boolean",
      doc: "Remove a key and prune childless trie nodes bottom-up.",
      params: [keyParam],
      invoke: (trie, args) => {
        const key = arg<number>(args, 0, "key");
        const removed = trie.delete(key);
        memory.set(trie, replay(trie, key, "delete", removed ? key : undefined));
        return removed;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "predecessor",
      signature: "predecessor(key: number): [number, number] | undefined",
      doc: "Largest entry strictly below key, found from the deepest matching prefix.",
      params: [keyParam],
      invoke: (trie, args) => {
        const key = arg<number>(args, 0, "key");
        const entry = trie.predecessor(key);
        memory.set(trie, replay(trie, key, "predecessor", entry?.[0]));
        return entry;
      },
      resultKind: "json",
    },
    {
      name: "successor",
      signature: "successor(key: number): [number, number] | undefined",
      doc: "Smallest entry strictly above key, found from the deepest matching prefix.",
      params: [keyParam],
      invoke: (trie, args) => {
        const key = arg<number>(args, 0, "key");
        const entry = trie.successor(key);
        memory.set(trie, replay(trie, key, "successor", entry?.[0]));
        return entry;
      },
      resultKind: "json",
    },
    {
      name: "min",
      signature: "min(): [number, number] | undefined",
      doc: "Smallest entry via the leaf-list head.",
      invoke: (trie) => trie.min(),
      resultKind: "json",
    },
    {
      name: "max",
      signature: "max(): [number, number] | undefined",
      doc: "Largest entry via the leaf-list tail.",
      invoke: (trie) => trie.max(),
      resultKind: "json",
    },
    {
      name: "keys",
      signature: "keys(): IterableIterator<number>",
      doc: "Ascending keys by following the leaf list.",
      invoke: (trie) => [...trie.keys()],
      resultKind: "list",
    },
    {
      name: "size",
      signature: "size: number",
      doc: "Number of stored keys.",
      invoke: (trie) => trie.size,
      resultKind: "number",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the level tables, prefixes and leaf links.",
      invoke: (trie) => trie.validate(),
      resultKind: "boolean",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Serialize the sorted entries and bit width.",
      invoke: (trie) => trie.serialize(),
      resultKind: "string",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every key and every level table entry.",
      invoke: (trie) => {
        trie.clear();
      },
      resultKind: "void",
      mutates: true,
    },
  ],
  visualizer,
  deriveState(trie) {
    const view = viewOf(trie);
    const probe = memory.get(trie);
    return [
      { label: "size", value: String(trie.size) },
      { label: "universe", value: `2^${view._bits} = ${2 ** view._bits}` },
      { label: "levels", value: String(view._bits + 1) },
      { label: "nodes", value: String(view._levels.reduce((total, map) => total + map.size, 0)) },
      { label: "deepest probe", value: probe === undefined ? "—" : `level ${probe.deepest} after ${probe.levels.length} probes` },
      { label: "last query", value: probe === undefined ? "none" : `${probe.kind}(${probe.key}) → ${keyLabel(probe.result)}` },
    ];
  },
});
