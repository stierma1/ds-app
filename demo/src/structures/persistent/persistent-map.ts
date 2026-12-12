/**
 * PHASE 7 — PersistentMap adapter (id `persistent-map`).
 *
 * One immutable ordered map, no version list inside the library: every `set`
 * returns a brand-new map whose root shares all untouched subtrees with the
 * receiver. The page keeps the chain of maps the reader produced (a WeakMap in
 * `shared.ts`) so the previous root is still on screen and path copying can be
 * seen: hot rectangles are nodes that did not exist in the previous map.
 */
import { PersistentMap } from "@ds/persistent/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { VizContext } from "../../registry/types.ts";
import {
  assignNodeIds,
  chainOf,
  formatPairs,
  intParam,
  keyParam,
  linkInstance,
  readRoot,
  renderAvlTree,
  renderVersionEntryGrid,
  renderVersionTimeline,
  requestVizRefresh,
  selectVersion,
  selectedVersion,
  sharingStats,
  valueParam,
} from "./shared.ts";
import type { AvlNode } from "./shared.ts";
import { nodesOf } from "./shared.ts";
import { htmlEl } from "../../viz/index.ts";

type Map = PersistentMap<number, string>;

const SEED_KEYS = [4, 9, 2, 14, 7, 11];
const SEED_VALUES = ["one", "two", "three", "four", "five", "six"];

/** Pretty-print one entry value for the old-version readout. */
function show(value: unknown): string {
  if (value === undefined) return "undefined";
  return typeof value === "string" ? JSON.stringify(value) : String(value);
}

/**
 * Keys whose value in the first map differs from the tip: exactly the ones whose old value a
 * reader can still recover from an earlier version (overwritten or deleted later).
 */
function changedKeys(first: Map, tip: Map): number[] {
  const keys = new Set<number>([...first.toArray().map(([key]) => key), ...tip.toArray().map(([key]) => key)]);
  return [...keys].filter((key) => first.get(key) !== tip.get(key)).sort((a, b) => a - b);
}

/** Node identities of one map instance. */
function nodesOfInstance(instance: object): Set<AvlNode> {
  return new Set(nodesOf(readRoot(instance)));
}

function paint(host: HTMLElement, map: Map, ctx: VizContext): void {
  host.replaceChildren();
  const chain = chainOf(map); // newest first
  const versions = [...chain].reverse(); // oldest first
  const latest = versions.length - 1;
  const selected = Math.min(Math.max(selectedVersion(map, latest), 0), latest);
  const selectedInstance = versions[selected] as Map;
  const tip = versions[latest] as Map;
  const previous = selected > 0 ? (versions[selected - 1] as Map) : undefined;
  const ids = assignNodeIds(versions.map((instance) => readRoot(instance)));
  // Real interaction: clicking a timeline rect selects that map for the rest of the panel.
  const pick = (version: number): void => {
    selectVersion(map, version);
    requestVizRefresh(host, () => paint(host, map, ctx));
  };

  const timeline = document.createElement("div");
  host.append(timeline);
  renderVersionTimeline(
    timeline,
    versions.map((instance, index) => {
      const current = instance as Map;
      const before = index === 0 ? current.size : (versions[index - 1] as Map).size;
      return {
        id: index,
        parent: index === 0 ? null : index - 1,
        size: current.size,
        note: index === 0 ? "seed" : `${current.size >= before ? "+" : "−"}${Math.abs(current.size - before)} key`,
      };
    }),
    selected,
    {
      caption: `${versions.length} maps in the update chain · click a version box to read that map · v0 still returns the values the later updates changed · every set returns a new map`,
      onPick: pick,
    },
  );

  const treeHost = document.createElement("div");
  host.append(treeHost);
  const previousNodes = previous === undefined ? new Set<AvlNode>() : nodesOfInstance(previous);
  const currentNodes = nodesOf(readRoot(selectedInstance));
  const copied = new Set(currentNodes.filter((node) => !previousNodes.has(node)));
  const shared = currentNodes.length - copied.size;
  renderAvlTree(treeHost, readRoot(selectedInstance), {
    ids,
    hot: copied,
    caption: selected === 0
      ? "v0 · seeded map: every node is new"
      : `map ${selected} · ${copied.size} node${copied.size === 1 ? "" : "s"} copied on the update path (hot), ${shared} shared with map ${selected - 1} — untouched subtrees are the same objects`,
    nodeWidth: 82,
  });

  const gridHost = document.createElement("div");
  host.append(gridHost);
  const stats = sharingStats(versions.map((instance) => readRoot(instance)));
  renderVersionEntryGrid(
    gridHost,
    versions.map((instance, index) => ({
      id: index,
      parent: index === 0 ? null : index - 1,
      entries: (instance as Map).toArray(),
    })),
    selected,
    `entries per map · hot = written by that update · ${stats.distinct} node objects hold ${stats.stored} slots across all maps`,
  );

  // Exercise the teaching point: read the selected map (possibly old) and the tip for the keys
  // the chain changed, so "the old version still returns the old value" is a visible fact.
  const probes = changedKeys(versions[0] as Map, tip).slice(0, 3);
  const readout = htmlEl("div", { className: "viz-note" });
  if (probes.length === 0) {
    readout.textContent = `v${selected} · reading map ${selected} of ${versions.length} · no key changed along this chain`;
  } else {
    const values = probes.map(
      (key) => `get(${key}) on v${selected} → ${show(selectedInstance.get(key))} · on v${latest} → ${show(tip.get(key))}`,
    );
    const verdict = selected === latest
      ? "this is the tip map; click an earlier version to read a value a later update changed"
      : `v${selected} is still live: its entries were never mutated by the ${latest - selected} later update(s)`;
    readout.textContent = `${values.join("   ·   ")} — ${verdict}`;
  }
  host.append(readout);
}

export const persistentMap = defineStructure<Map>({
  meta: {
    id: "persistent-map",
    name: "PersistentMap",
    module: "persistent",
    phase: 7,
    family: "Immutable ordered map",
    summary:
      "An immutable ordered map backed by a path-copied AVL tree: set and delete return a new map in O(log n) and share every untouched subtree with the old one.",
    useCases:
      "Use it as a value-semantics map: React-style state snapshots, interpreter environments, or any function that must return a modified map without surprising a caller holding the old one. Structural sharing means a long-lived snapshot and a chain of small edits cost O(n + u log n) nodes instead of O(un), which is the trade-off against `new Map(old)` per edit (simple, O(n) per copy). Compared with a hash map, the AVL shape pays a log-factor lookup but adds ordered iteration, min/max and range scans for free. Because nodes carry no version stamps, one map is one version: reach for `FullyPersistentMap` when you need to name and branch versions.",
    complexity: [
      { operation: "get / has", bound: "O(log n)", note: "AVL height ≤ ~1.44 log2 n" },
      { operation: "set", bound: "O(log n)", note: "copies the search path plus at most two rotated nodes" },
      { operation: "delete", bound: "O(log n)", note: "returns the receiver when the key is absent" },
      { operation: "min / max", bound: "O(log n)" },
      { operation: "range(lo, hi)", bound: "O(log n + k)" },
      { operation: "size / isEmpty", bound: "O(1)", note: "cached subtree sizes" },
      { operation: "space (u derived maps)", bound: "O(n + u log n) nodes" },
    ],
    caveats: [
      "Immutability is not free: `u` updates retain `u · log n` copied nodes, and nothing is collected while old maps are reachable.",
      "`clear()` always throws `UnsupportedError`; an empty map is `PersistentMap.empty(compare)`.",
      "Two maps built by different key orders are not identical structurally even when they hold the same entries, so node identity is only meaningful along one update chain.",
      "`deserialize` rebuilds a perfectly balanced tree, so a round-trip can change the shape (though never the entries).",
    ],
    tags: ["persistent", "immutable", "path copying", "avl", "ordered map", "structural sharing"],
  },

  factory: {
    create: (ctx) => {
      const offset = ctx.seed % 5;
      // v0: one seeded map holding the six initial entries.
      let seed = PersistentMap.empty<number, string>();
      for (let index = 0; index < SEED_KEYS.length; index++) {
        seed = seed.set((SEED_KEYS[index] as number) + offset, SEED_VALUES[index] as string);
      }
      // v1..v3: three later updates that overwrite and delete seed entries, so an older map
      // still answers get() with the value the tip no longer has.
      const updates: Array<(base: Map) => Map> = [
        (base) => base.set((SEED_KEYS[0] as number) + offset, "one (overwritten in v1)"),
        (base) => base.delete((SEED_KEYS[1] as number) + offset),
        (base) => base.set((SEED_KEYS[2] as number) + offset, "three (overwritten in v3)"),
      ];
      const chain: Map[] = [seed];
      for (const update of updates) {
        chain.push(update(chain[chain.length - 1] as Map));
      }
      const combined = chain[chain.length - 1] as Map;
      for (let index = 1; index < chain.length; index++) {
        linkInstance(chain[index], chain[index - 1]);
      }
      return combined;
    },
    initialState:
      "four maps: a six-key seed and three updates (two overwrites, one delete). Clicking v0 in the timeline shows that map's root and that get() on it still returns the seeded values the tip no longer has. The selected map starts at the tip; hot nodes are the path its last update copied.",
  },

  methods: [
    {
      name: "get",
      signature: "get(key: K): V | undefined",
      doc: "Look up a key in this immutable map.",
      params: [keyParam("key", "Key to look up.")],
      invoke: (map, args) => map.get(arg<number>(args, 0, "key")),
      resultKind: "scalar",
    },
    {
      name: "getFrom",
      signature: "getFrom(version: number, key: K): V | undefined",
      doc: "Read a key from an older map in the retained update chain (v0 = the seeded map). The library stores only the current root; the chain is this page's memory, but the maps and their values are the real immutable instances.",
      params: [
        intParam("version", "number", "Version index in the retained chain (0 = seeded map, 3 = tip).", "0"),
        keyParam("key", "Key to look up in that version."),
      ],
      invoke: (map, args) => {
        const chain = [...chainOf(map)].reverse();
        const index = Math.min(Math.max(arg<number>(args, 0, "version"), 0), chain.length - 1);
        return (chain[index] as Map).get(arg<number>(args, 1, "key"));
      },
      resultKind: "scalar",
      note: "demo harness helper: proves the old map still answers with the value later updates replaced.",
    },
    {
      name: "has",
      signature: "has(key: K): boolean",
      doc: "Membership test.",
      params: [keyParam("key", "Key to test.")],
      invoke: (map, args) => map.has(arg<number>(args, 0, "key")),
      resultKind: "boolean",
    },
    {
      name: "set",
      signature: "set(key: K, value: V): PersistentMap<K, V>",
      doc: "Return a new map with `key` set; this map and every subtree off the search path are shared.",
      params: [
        keyParam("key", "Key to write."),
        valueParam("value", "Value to store."),
      ],
      invoke: (map, args) => {
        const next = map.set(arg<number>(args, 0, "key"), arg<string>(args, 1, "value"));
        linkInstance(next, map);
        return next;
      },
      resultKind: "this",
      returnsInstance: true,
    },
    {
      name: "delete",
      signature: "delete(key: K): PersistentMap<K, V>",
      doc: "Return a new map without `key`, or this map when the key is absent.",
      params: [keyParam("key", "Key to remove.")],
      invoke: (map, args) => {
        const next = map.delete(arg<number>(args, 0, "key"));
        linkInstance(next, map);
        return next;
      },
      resultKind: "this",
      returnsInstance: true,
    },
    {
      name: "min",
      signature: "min(): [K, V] | undefined",
      doc: "Least entry.",
      invoke: (map) => map.min(),
      resultKind: "scalar",
    },
    {
      name: "max",
      signature: "max(): [K, V] | undefined",
      doc: "Greatest entry.",
      invoke: (map) => map.max(),
      resultKind: "scalar",
    },
    {
      name: "range",
      signature: "range(lo?: K, hi?: K): IterableIterator<[K, V]>",
      doc: "Ascending entries in the closed range [lo, hi]; either bound may be omitted.",
      params: [
        { name: "lo", type: "K", required: false, kind: "integer", placeholder: "(none)", description: "Inclusive lower bound." },
        { name: "hi", type: "K", required: false, kind: "integer", placeholder: "(none)", description: "Inclusive upper bound." },
      ],
      invoke: (map, args) => {
        const lo = args[0] as number | undefined;
        const hi = args[1] as number | undefined;
        return map.range(lo, hi);
      },
      resultKind: "iterator",
    },
    {
      name: "entries",
      signature: "entries(): IterableIterator<[K, V]>",
      doc: "All ascending entries.",
      invoke: (map) => map.entries(),
      resultKind: "iterator",
    },
    {
      name: "keys",
      signature: "keys(): IterableIterator<K>",
      doc: "All keys in ascending order.",
      invoke: (map) => map.keys(),
      resultKind: "iterator",
    },
    {
      name: "values",
      signature: "values(): IterableIterator<V>",
      doc: "All values in ascending key order.",
      invoke: (map) => map.values(),
      resultKind: "iterator",
    },
    {
      name: "toArray",
      signature: "toArray(): [K, V][]",
      doc: "Materialise the ascending entries.",
      invoke: (map) => map.toArray(),
      resultKind: "entries",
      formatResult: (value) => formatPairs(value),
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Number of entries.",
      invoke: (map) => map.size,
      resultKind: "number",
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True when the map holds no entries.",
      invoke: (map) => map.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Immutable structures have no in-place clear; this always throws UnsupportedError.",
      invoke: (map) => map.clear(),
      resultKind: "void",
      runnable: false,
      note: "Documented to throw: use PersistentMap.empty(compare) instead.",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check BST order, AVL balance, cached heights and sizes.",
      invoke: (map) => map.validate(),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit the entries as JSON.",
      invoke: (map) => map.serialize(),
      resultKind: "string",
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<[K, V]>",
      doc: "Iterate the ascending entries (the map is immutable, so iteration is never invalidated).",
      invoke: (map) => map[Symbol.iterator](),
      resultKind: "iterator",
    },
  ],

  statics: [
    {
      name: "empty",
      signature: "static empty<K, V>(compare?): PersistentMap<K, V>",
      doc: "The empty map with a resolved comparator.",
      invoke: () => PersistentMap.empty<number, string>(),
      returnsInstance: true,
    },
    {
      name: "fromEntries",
      signature: "static fromEntries<K, V>(entries, compare?): PersistentMap<K, V>",
      doc: "Insert each entry in iteration order (later duplicates win).",
      params: [
        {
          name: "entries",
          type: "[K, V][]",
          required: true,
          kind: "json",
          placeholder: "[[1,\"a\"],[2,\"b\"]]",
          description: "JSON array of [key, value] pairs.",
        },
      ],
      invoke: (args) => {
        const pairs = args[0] as Array<[number, string]>;
        return PersistentMap.fromEntries<number, string>(pairs);
      },
      returnsInstance: true,
    },
    {
      name: "deserialize",
      signature: "static deserialize<K, V>(json: unknown, compare?): PersistentMap<K, V>",
      doc: "Restore a serialized map, rebuilt balanced.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"PersistentMap","entries":[[1,"a"]]}',
          description: "Serialized PersistentMap record.",
        },
      ],
      invoke: (args) => PersistentMap.deserialize<number, string>(args[0]),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Update chain + real AVL root",
    note: "Real structure: rectangles are the live `_root` nodes of the selected map (key, value, cached height, size). Clicking a version box in the timeline selects that map and repaints the root, the per-map entry grid and the get() readout, so path copying can be compared between versions. Node ids are object identities shared across the retained chain, so a hot node is one that did not exist in the previous map — that is path copying measured, not simulated. The chain itself is kept by this page because the library stores only the current root.",
    render(host, map, ctx) {
      paint(host, map, ctx);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (map) => {
    const chain = chainOf(map);
    const roots = chain.map((instance) => readRoot(instance));
    const stats = sharingStats(roots);
    const latest = chain.length - 1;
    const selected = Math.min(Math.max(selectedVersion(map, latest), 0), latest);
    // `chain` is newest-first, so oldest-first version `selected` is chain[latest - selected].
    const selectedInstance = (chain[latest - selected] ?? map) as Map;
    return [
      { label: "size", value: String(map.size) },
      { label: "selected map", value: `v${selected} of v${latest}`, hint: "click a version box in the timeline to change it" },
      { label: `v${selected} size`, value: String(selectedInstance.size) },
      { label: `v${selected} entries`, value: formatPairs(selectedInstance.toArray()) },
      { label: "maps retained", value: String(chain.length), hint: "the library stores one root; older roots come from the page's chain" },
      { label: "distinct nodes", value: String(stats.distinct) },
      { label: "shared slots", value: `${stats.shared} / ${stats.stored}` },
      { label: "height", value: String(readRoot(map)?.height ?? 0) },
      { label: "validate", value: String(map.validate()) },
    ];
  },
});
