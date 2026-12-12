/**
 * PHASE 7 — FullyPersistentMap adapter (id `fully-persistent-map`).
 *
 * Draws the real version store: `_roots[v]` is an immutable path-copied AVL
 * root, `_parents[v]` is the version it branched from, and each node's
 * `version` field names the update that created it. Updates from ANY version
 * are legal, so the version graph is a tree, not a chain — that is the whole
 * distinction from `PartiallyPersistentMap`, and the page shows it.
 */
import { FullyPersistentMap } from "@ds/persistent/index.ts";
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

type Map = FullyPersistentMap<number, string>;

const SEED_VALUES = ["alice", "bob", "carol", "dave", "erin"];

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
      caption: `${roots.length} versions · branching history (updates may start from any version) · shared ${stats.shared} / ${stats.stored} node slots`,
      onPick: pick,
    },
  );

  const treeHost = document.createElement("div");
  host.append(treeHost);
  const ids = assignNodeIds(roots);
  renderAvlTree(treeHost, roots[selected] ?? null, {
    ids,
    hotVersion: selected,
    caption: `v${selected}${parents[selected] === null ? " (initial)" : ` from v${parents[selected]}`} · every hot node was copied by that update; normal nodes are shared with an older version`,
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
    "every version's entries · hot = written by that version, dim = inherited from its parent (branch rows may disagree)",
  );
}

export const fullyPersistentMap = defineStructure<Map>({
  meta: {
    id: "fully-persistent-map",
    name: "FullyPersistentMap",
    module: "persistent",
    phase: 7,
    family: "Fully persistent ordered map",
    summary:
      "A path-copied AVL tree that keeps every past version readable AND updatable: any version can be the parent of a new one, so the history is a tree of roots.",
    useCases:
      "Reach for a fully persistent map when an edit history must branch — collaborative editing sessions, speculative execution, or a configuration store where a rollback should itself be undoable. Each set/delete allocates only the O(log n) nodes on the modified path and shares every untouched subtree, so storing a version costs log n nodes rather than a full copy. That is the trade-off against copying a mutable map per snapshot: copies are O(n) time and memory per version and are trivial to reason about, while full persistence pays a slightly slower update for O(n + u log n) total memory across u updates. The price versus a partially persistent map is that every version must remain updatable, which forbids the in-place fat-node tricks partial persistence allows, and version ids never get reused.",
    complexity: [
      { operation: "get(key, version)", bound: "O(log n)", note: "descends the immutable root for that version" },
      { operation: "set(key, value, from)", bound: "O(log n)", note: "path copying + at most two rotated nodes, stamped with the new version id" },
      { operation: "delete(key, from)", bound: "O(log n)", note: "an absent key still creates a version in this implementation" },
      { operation: "size(version)", bound: "O(1)", note: "cached subtree size on the version root" },
      { operation: "entries(version)", bound: "O(n)", note: "in-order walk of one version" },
      { operation: "space (u updates)", bound: "O(n + u log n) nodes", note: "shared subtrees are not duplicated" },
      { operation: "versionCount / latest", bound: "O(1)" },
    ],
    caveats: [
      "Persistence is not concurrency: old versions are safe to read because nothing mutates a node, but the version list itself grows forever (no garbage collection).",
      "`delete` on a missing key still appends a version; check `size` before/after if you need to know whether anything changed.",
      "`deserialize` preserves version ids and parents but rebuilds each version balanced, so shared subtrees become O(total entries) memory — the drawing will show no sharing after a round-trip.",
      "Version ids are creation order, not a timestamp; two branches can hold the same keys with different values, so `get(key)` without a version quietly reads the latest branch.",
    ],
    tags: ["persistent", "version tree", "path copying", "avl", "immutable", "branching history"],
  },

  factory: {
    create: (ctx) => {
      const map = new FullyPersistentMap<number, string>();
      const keys = [3, 8, 5, 12, 9].map((offset, index) => offset + (ctx.seed % 3) + index);
      let version = map.set(keys[0] as number, SEED_VALUES[0] as string);
      noteVersion(map, version, `set ${keys[0]}`);
      version = map.set(keys[1] as number, SEED_VALUES[1] as string, version);
      noteVersion(map, version, `set ${keys[1]}`);
      version = map.set(keys[2] as number, SEED_VALUES[2] as string, version);
      noteVersion(map, version, `set ${keys[2]}`);
      // Branch: start an update from v1 instead of the latest version.
      version = map.set(keys[3] as number, SEED_VALUES[3] as string, 1);
      noteVersion(map, version, `branch: set ${keys[3]} from v1`);
      version = map.set(keys[1] as number, SEED_VALUES[4] as string, version);
      noteVersion(map, version, `overwrite ${keys[1]} on the branch`);
      selectVersion(map, version);
      return map;
    },
    initialState:
      "six versions of a 3–4 key map: v1–v3 extend a chain, v4 branches off v1 with a different key, v5 overwrites the branch's value. The selected version is the branch tip, so its hot nodes are exactly the path that branch copied.",
  },

  methods: [
    {
      name: "get",
      signature: "get(key: K, version?: VersionId): V | undefined",
      doc: "Read `key` from one version (default: the latest), leaving every version unchanged.",
      params: [
        keyParam("key", "Key to look up."),
        versionParam(),
      ],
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
      doc: "Create a new version derived from `from` (default: latest) with `key` set; returns the new version id.",
      params: [
        keyParam("key", "Key to write."),
        valueParam("value", "Value to store."),
        versionParam("from", "Version to branch from; blank uses the latest. Any version is legal here — that is what 'fully' persistent means."),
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
      doc: "Create a new version without `key` (an absent key still appends a version).",
      params: [
        keyParam("key", "Key to remove."),
        versionParam("from", "Version to branch from; blank uses the latest."),
      ],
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
      doc: "Number of entries in one version (default: latest).",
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
      doc: "Ascending entries of one version (default: latest).",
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
      doc: "How many versions have been created (v0 is the initial empty map and is never removed).",
      invoke: (map) => map.versionCount,
      resultKind: "number",
    },
    {
      name: "latest",
      signature: "get latest(): VersionId",
      doc: "The most recently created version id.",
      invoke: (map) => map.latest,
      resultKind: "number",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check every version's AVL order, balance, cached sizes and node timestamps (shared subtrees are checked once).",
      invoke: (map) => map.validate(),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit every version's entries plus the version tree as JSON.",
      invoke: (map) => map.serialize(),
      resultKind: "string",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<K, V>(json: unknown, compare?): FullyPersistentMap<K, V>",
      doc: "Restore a serialized version list; version ids and parents survive, but subtrees are rebuilt (sharing is lost).",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"FullyPersistentMap",...}',
          description: "Serialized FullyPersistentMap record.",
        },
      ],
      invoke: (args) => FullyPersistentMap.deserialize<number, string>(args[0]),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Version tree + real AVL roots",
    note: "Real structure: the timeline reads `_roots`/`_parents`, the node rectangles read the selected `_roots[v]` AVL nodes (key, value, version stamp, cached height), and node `#id`s are assigned by object identity across all versions, so a node drawn in two versions is visibly the same allocation. The version × key table is derived from each version's entries; hot means that version wrote the value.",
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
      { label: "versions", value: String(roots.length), hint: "v0 is the initial empty map" },
      { label: "entries (latest)", value: String(map.size()) },
      { label: "selected", value: `v${selected}`, hint: "click a version box to change it" },
      { label: "distinct nodes", value: String(stats.distinct), hint: "node objects actually allocated across every version" },
      { label: "shared slots", value: `${stats.shared} / ${stats.stored}`, hint: "reused references vs the sum of version sizes" },
      { label: "nodes copied by latest", value: String(stats.fresh) },
      { label: "latest op", value: versionNote(map, selected) ?? "—" },
    ];
  },
});
