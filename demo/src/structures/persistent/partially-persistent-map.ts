/**
 * PHASE 7 — PartiallyPersistentMap adapter (id `partially-persistent-map`).
 *
 * The same path-copied AVL store as `FullyPersistentMap`, but the library
 * refuses to update anything except the latest version (`_partial` is true, so
 * `resolveSource` throws `UnsupportedError`). The consequence is visible: the
 * version graph can only be a straight chain, every key's value therefore reads
 * as a version interval [written, next write), and the page draws both facts
 * next to the tree to make the contrast with full persistence explicit.
 */
import { PartiallyPersistentMap } from "@ds/persistent/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { VizContext } from "../../registry/types.ts";
import {
  assignNodeIds,
  formatPairs,
  keyParam,
  noteVersion,
  renderAvlTree,
  renderVersionEntryGrid,
  renderVersionTimeline,
  requestVizRefresh,
  selectVersion,
  selectedVersion,
  sharingStats,
  valueParam,
  versionNote,
  versionParam,
  versionParents,
  versionRoots,
} from "./shared.ts";

type Map = PartiallyPersistentMap<number, string>;

function paint(host: HTMLElement, map: Map, ctx: VizContext): void {
  host.replaceChildren();
  const roots = versionRoots(map);
  const parents = versionParents(map);
  const latest = roots.length - 1;
  const selected = Math.min(Math.max(selectedVersion(map, latest), 0), latest);
  const pick = (version: number): void => {
    selectVersion(map, version);
    requestVizRefresh(host, () => paint(host, map, ctx));
  };
  const stats = sharingStats(roots);
  const chain = parents.every((parent, version) => version === 0 || parent === version - 1);

  const timeline = document.createElement("div");
  host.append(timeline);
  renderVersionTimeline(
    timeline,
    roots.map((root, version) => ({
      id: version,
      parent: parents[version] ?? null,
      size: root === null ? 0 : root.size,
      note: versionNote(map, version),
    })),
    selected,
    {
      caption: `${roots.length} versions · ${chain ? "a chain: every update had to start from the latest version" : "unexpected branch"} · only v${latest} accepts further updates · shared ${stats.shared} / ${stats.stored} node slots`,
      onPick: pick,
    },
  );

  const treeHost = document.createElement("div");
  host.append(treeHost);
  const ids = assignNodeIds(roots);
  renderAvlTree(treeHost, roots[selected] ?? null, {
    ids,
    hotVersion: selected,
    caption: `v${selected} · hot nodes were copied when this version was written, normal nodes are shared; reading any v0…v${latest} is allowed, writing to an old one throws`,
    nodeWidth: 82,
  });

  const gridHost = document.createElement("div");
  host.append(gridHost);
  renderVersionEntryGrid(
    gridHost,
    roots.map((root, version) => ({
      id: version,
      parent: parents[version] ?? null,
      entries: Array.from(map.entries(version)),
    })),
    selected,
    "version-bounded values · a key's hot cell starts an interval [that version, its next write); because updates only extend the chain, the intervals never fork",
  );

  const noteHost = document.createElement("div");
  host.append(noteHost);
  noteHost.textContent =
    "Contrast: a fully persistent map could start a new version from any box above and branch; this one can only append to the chain, which is why its updates never have to be bounded by version intervals on a tree node.";
  noteHost.setAttribute(
    "style",
    "font-size:11px;line-height:1.5;color:#93a1b1;padding:2px 4px 6px;max-width:900px",
  );
}

export const partiallyPersistentMap = defineStructure<Map>({
  meta: {
    id: "partially-persistent-map",
    name: "PartiallyPersistentMap",
    module: "persistent",
    phase: 7,
    family: "Partially persistent ordered map",
    summary:
      "A versioned map where every past version stays readable but only the newest version can be updated, so history is a single chain of path-copied AVL roots.",
    useCases:
      "This is the right shape for versioned reference data: the price table, org chart or routing table that gets corrected over time while analysts need to replay last quarter's answer. Readers pin a version, writers only ever touch the present, so the implementation needs no version stamps on reads beyond choosing a root, and each update still copies just O(log n) nodes. The trade-off against a fully persistent map is expressiveness for simplicity: partial persistence stores one child pointer per node (or one root per version here) and allows cheaper fat-node implementations, but it cannot answer 'what would last week's table look like with this extra row?' without rebuilding a whole version. Choose it when history is append-only; choose full persistence when corrections themselves need to be versioned.",
    complexity: [
      { operation: "get(key, version)", bound: "O(log n)", note: "any version is readable" },
      { operation: "set/delete (latest only)", bound: "O(log n)", note: "path copying; an older `from` throws UnsupportedError" },
      { operation: "size(version)", bound: "O(1)" },
      { operation: "entries(version)", bound: "O(n)" },
      { operation: "space (u updates)", bound: "O(n + u log n) nodes", note: "the chain still shares untouched subtrees" },
      { operation: "versionCount / latest", bound: "O(1)" },
    ],
    caveats: [
      "Updating an old version throws `UnsupportedError` — that is the definition of partial persistence, not a bug. Use `FullyPersistentMap` if you need it.",
      "Because only the latest version moves, the version graph is always a chain; a `from` argument older than `latest` is rejected before any node is copied.",
      "Persistence costs memory: `u` updates keep `u` roots and up to `u · log n` copied nodes, and nothing is ever collected.",
      "As with the fully persistent map, `deserialize` rebuilds versions without sharing, so memory becomes O(total entries).",
    ],
    tags: ["persistent", "version chain", "path copying", "avl", "immutable", "versioned data"],
  },

  factory: {
    create: (ctx) => {
      const map = new PartiallyPersistentMap<number, string>();
      const base = 2 + (ctx.seed % 4);
      const keys = [base, base + 4, base + 9, base + 2];
      const values = ["draft", "review", "final", "archived"];
      let version = map.set(keys[0] as number, values[0] as string);
      noteVersion(map, version, `set ${keys[0]}=draft`);
      version = map.set(keys[1] as number, values[1] as string);
      noteVersion(map, version, `set ${keys[1]}=review`);
      version = map.set(keys[2] as number, values[2] as string);
      noteVersion(map, version, `set ${keys[2]}=final`);
      version = map.set(keys[0] as number, values[3] as string);
      noteVersion(map, version, `overwrite ${keys[0]}=archived`);
      version = map.delete(keys[1] as number);
      noteVersion(map, version, `delete ${keys[1]}`);
      selectVersion(map, version);
      return map;
    },
    initialState:
      "six chained versions of a 2–3 key map: three inserts, then an overwrite of the first key and a delete of the second. Only the tip can be updated; selecting an older version is read-only.",
  },

  methods: [
    {
      name: "get",
      signature: "get(key: K, version?: VersionId): V | undefined",
      doc: "Read `key` from any version (default: the latest).",
      params: [keyParam("key", "Key to look up."), versionParam()],
      invoke: (map, args) => {
        const key = arg<number>(args, 0, "key");
        const version = args[1] as number | undefined;
        if (version !== undefined) selectVersion(map, version);
        return map.get(key, version);
      },
      resultKind: "scalar",
    },
    {
      name: "set",
      signature: "set(key: K, value: V, from?: VersionId): VersionId",
      doc: "Create a new version with `key` set. Only `from` = the latest version is accepted; older ids throw UnsupportedError.",
      params: [
        keyParam("key", "Key to write."),
        valueParam("value", "Value to store."),
        versionParam("from", "Version to update; must be the latest. Try an older id to see the UnsupportedError."),
      ],
      invoke: (map, args) => {
        const key = arg<number>(args, 0, "key");
        const value = arg<string>(args, 1, "value");
        const from = args[2] as number | undefined;
        const version = map.set(key, value, from);
        noteVersion(map, version, `set ${key}=${value} from v${from ?? map.latest}`);
        selectVersion(map, version);
        return version;
      },
      resultKind: "number",
      mutates: true,
    },
    {
      name: "delete",
      signature: "delete(key: K, from?: VersionId): VersionId",
      doc: "Create a new version without `key`; only the latest version may be updated.",
      params: [keyParam("key", "Key to remove."), versionParam("from", "Version to update; must be the latest.")],
      invoke: (map, args) => {
        const key = arg<number>(args, 0, "key");
        const from = args[1] as number | undefined;
        const version = map.delete(key, from);
        noteVersion(map, version, `delete ${key} from v${from ?? map.latest}`);
        selectVersion(map, version);
        return version;
      },
      resultKind: "number",
      mutates: true,
    },
    {
      name: "size",
      signature: "size(version?: VersionId): number",
      doc: "Number of entries in one version.",
      params: [versionParam()],
      invoke: (map, args) => {
        const version = args[0] as number | undefined;
        if (version !== undefined) selectVersion(map, version);
        return map.size(version);
      },
      resultKind: "number",
    },
    {
      name: "entries",
      signature: "entries(version?: VersionId): IterableIterator<[K, V]>",
      doc: "Ascending entries of one version.",
      params: [versionParam()],
      invoke: (map, args) => {
        const version = args[0] as number | undefined;
        if (version !== undefined) selectVersion(map, version);
        return map.entries(version);
      },
      resultKind: "iterator",
    },
    {
      name: "toArray",
      signature: "toArray(version?: VersionId): [K, V][]",
      doc: "Materialise one version's ascending entries.",
      params: [versionParam()],
      invoke: (map, args) => {
        const version = args[0] as number | undefined;
        if (version !== undefined) selectVersion(map, version);
        return map.toArray(version);
      },
      resultKind: "entries",
      formatResult: (value) => formatPairs(value),
    },
    {
      name: "versionCount",
      signature: "get versionCount(): number",
      doc: "How many versions exist.",
      invoke: (map) => map.versionCount,
      resultKind: "number",
    },
    {
      name: "latest",
      signature: "get latest(): VersionId",
      doc: "The only version that accepts an update.",
      invoke: (map) => map.latest,
      resultKind: "number",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the chain's parents, each version's AVL invariants and node timestamps.",
      invoke: (map) => map.validate(),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit every version's entries plus the parent chain.",
      invoke: (map) => map.serialize(),
      resultKind: "string",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<K, V>(json: unknown, compare?): PartiallyPersistentMap<K, V>",
      doc: "Restore a serialized chain; parents survive, sharing does not.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"PartiallyPersistentMap",...}',
          description: "Serialized PartiallyPersistentMap record.",
        },
      ],
      invoke: (args) => PartiallyPersistentMap.deserialize<number, string>(args[0]),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Version chain + version-bounded cells",
    note: "Real structure: the chain, the node rectangles and the version × key grid all come from `_roots`/`_parents` (keys, values, version stamps). The interval reading of a cell is derived, not stored: this implementation keeps one root per version rather than per-node version intervals, and the page says so.",
    render(host, map, ctx) {
      paint(host, map, ctx);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (map) => {
    const roots = versionRoots(map);
    const stats = sharingStats(roots);
    const selected = selectedVersion(map, roots.length - 1);
    return [
      { label: "versions", value: String(roots.length) },
      { label: "history shape", value: "chain", hint: "only the latest version is updatable" },
      { label: "entries (latest)", value: String(map.size()) },
      { label: "selected", value: `v${selected}` },
      { label: "distinct nodes", value: String(stats.distinct) },
      { label: "shared slots", value: `${stats.shared} / ${stats.stored}` },
      { label: "latest op", value: versionNote(map, selected) ?? "—" },
    ];
  },
});
