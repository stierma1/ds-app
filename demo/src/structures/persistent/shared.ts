/**
 * PHASE 7 — shared plumbing for the persistent-structure adapters.
 *
 * Two jobs:
 *
 *   1. Read the library's real internals. Every map in `src/persistent` is a
 *      path-copied AVL tree, so a version is just an immutable root: `_root` for
 *      `PersistentMap`, `_roots[i]` for the two versioned maps. Each node carries
 *      `key`, `value`, `version`, `left`, `right`, `height` and `size`; node
 *      identity (not the key) is what makes sharing visible, so we hand every
 *      distinct node an `#id` across all the versions we draw.
 *   2. Keep the small cross-render memories the pages need: which version the
 *      reader selected, what operation created a version, and the chain of
 *      instances that a single-version immutable structure produced (a `set`
 *      returns a new map, so the previous root lives only in that chain).
 *
 * Nothing here mutates a structure. Drawings go through `one-d.ts` (the 1-D
 * toolkit) so captions replace instead of stacking (FIX-3) and wide tables ask
 * for a natural width and scroll (FIX-6).
 */
import { hostWidth, round, setCaption, svgEl, svgRoot, theme } from "../../viz/index.ts";
import { renderCells, renderTreeDiagram, subHost } from "../interval-trees/one-d.ts";
import type { CellRowSpec, TreeNodeSpec } from "../interval-trees/one-d.ts";
import type { Tone } from "../interval-trees/one-d.ts";
import type { ParamDescriptor } from "../../registry/types.ts";

/* -------------------------------------------------------------------------- */
/* Real AVL internals                                                          */
/* -------------------------------------------------------------------------- */

/** The shape `PersistentNode` really has (see `src/persistent/tree.ts`). */
export interface AvlNode {
  key: unknown;
  value: unknown;
  version: number;
  height: number;
  size: number;
  left: AvlNode | null;
  right: AvlNode | null;
}

function isAvlNode(value: unknown): value is AvlNode {
  return (
    typeof value === "object" &&
    value !== null &&
    "key" in value &&
    "left" in value &&
    "right" in value
  );
}

/** The single immutable root of a `PersistentMap`. */
export function readRoot(instance: object): AvlNode | null {
  const root = (instance as { _root?: unknown })._root;
  return isAvlNode(root) ? root : null;
}

/** The version list of a `FullyPersistentMap` / `PartiallyPersistentMap`. */
export function versionRoots(instance: object): (AvlNode | null)[] {
  const roots = (instance as { _roots?: unknown })._roots;
  if (!Array.isArray(roots)) {
    const root = readRoot(instance);
    return root === null ? [] : [root];
  }
  return roots.map((root) => (isAvlNode(root) ? root : null));
}

/** The version tree: `parents[v]` is the version `v` was derived from. */
export function versionParents(instance: object): (number | null)[] {
  const parents = (instance as { _parents?: unknown })._parents;
  if (!Array.isArray(parents)) {
    return [null];
  }
  return parents.map((parent, index) =>
    index === 0 || typeof parent !== "number" ? null : parent,
  );
}

/** O(nodes): every node reachable from `root`, preorder. */
export function nodesOf(root: AvlNode | null): AvlNode[] {
  const found: AvlNode[] = [];
  if (root === null) return found;
  const stack: AvlNode[] = [root];
  while (stack.length > 0) {
    const node = stack.pop() as AvlNode;
    found.push(node);
    if (node.right !== null) stack.push(node.right);
    if (node.left !== null) stack.push(node.left);
  }
  return found;
}

/**
 * O(total nodes): one stable `#id` per distinct node, oldest root first, so a
 * node shared by two versions keeps the same id in both drawings.
 */
export function assignNodeIds(roots: readonly (AvlNode | null)[]): Map<AvlNode, number> {
  const ids = new Map<AvlNode, number>();
  let next = 1;
  for (const root of roots) {
    for (const node of nodesOf(root)) {
      if (!ids.has(node)) {
        ids.set(node, next);
        next += 1;
      }
    }
  }
  return ids;
}

export interface SharingStats {
  /** Nodes stored if each version were independent (the sum of the root sizes). */
  stored: number;
  /** Distinct node objects actually allocated. */
  distinct: number;
  /** Nodes reached from more than one version. */
  shared: number;
  /** Nodes only the newest version reaches (the path copied by its update). */
  fresh: number;
}

/** O(total nodes): the memory-sharing ledger for a version list. */
export function sharingStats(roots: readonly (AvlNode | null)[]): SharingStats {
  const counts = new Map<AvlNode, number>();
  let stored = 0;
  for (const root of roots) {
    for (const node of nodesOf(root)) {
      counts.set(node, (counts.get(node) ?? 0) + 1);
      stored += 1;
    }
  }
  const newest = roots.length === 0 ? [] : nodesOf(roots[roots.length - 1] ?? null);
  const fresh = newest.filter((node) => counts.get(node) === 1).length;
  return {
    stored,
    distinct: counts.size,
    shared: stored - counts.size,
    fresh,
  };
}

/* -------------------------------------------------------------------------- */
/* Version timeline                                                            */
/* -------------------------------------------------------------------------- */

export interface VersionEntry {
  id: number;
  parent: number | null;
  size: number;
  /** Short label for the box's second line (e.g. "+5" / "−2"). */
  note?: string;
}

export interface TimelineOptions {
  caption?: string;
  /** Called with a version id when the reader clicks a box. */
  onPick?: (version: number) => void;
}

/**
 * Draw the version tree left to right: one box per version, a curve from each
 * box to its parent, the selected version highlighted. Partially persistent
 * histories collapse into a straight chain because only the latest version may
 * be updated; fully persistent histories branch.
 */
export function renderVersionTimeline(
  host: HTMLElement,
  entries: readonly VersionEntry[],
  current: number,
  options: TimelineOptions = {},
): void {
  const width = Math.max(hostWidth(host, 700), 48 + entries.length * 96);
  const height = 96;
  const svg = svgRoot(host, width, height, { minWidth: width });
  if (options.caption !== undefined) setCaption(host, options.caption);

  const boxWidth = 76;
  const boxHeight = 36;
  const top = 12;
  const xOf = (index: number): number => 20 + index * 96;
  const centerOf = (id: number): number => xOf(id) + boxWidth / 2;

  const edgeLayer = svgEl("g");
  svg.append(edgeLayer);
  for (const entry of entries) {
    if (entry.parent === null) continue;
    const parent = entries[entry.parent];
    if (parent === undefined) continue;
    edgeLayer.append(
      svgEl("path", {
        d: `M ${round(centerOf(parent.id))} ${top + boxHeight} C ${round(centerOf(parent.id))} ${top + boxHeight + 20}, ${round(centerOf(entry.id))} ${top + boxHeight + 20}, ${round(centerOf(entry.id))} ${top + boxHeight}`,
        fill: "none",
        stroke: entry.id === current ? theme.hot : theme.line,
        "stroke-width": entry.id === current ? 1.8 : 1.2,
      }),
    );
  }

  for (const entry of entries) {
    const selected = entry.id === current;
    const x = xOf(entry.id);
    const group = svgEl("g");
    if (options.onPick !== undefined) {
      group.setAttribute("cursor", "pointer");
      group.addEventListener("click", () => options.onPick?.(entry.id));
    }
    const title = svgEl("title");
    title.textContent = `version ${entry.id}${entry.parent === null ? " (initial)" : ` from v${entry.parent}`} · ${entry.size} key${entry.size === 1 ? "" : "s"}${entry.note === undefined ? "" : ` · ${entry.note}`}`;
    group.append(title);
    group.append(
      svgEl("rect", {
        x: round(x),
        y: top,
        width: boxWidth,
        height: boxHeight,
        rx: 5,
        fill: selected ? theme.hotSoft : theme.node,
        stroke: selected ? theme.hot : theme.nodeStroke,
        "stroke-width": selected ? 1.8 : 1,
      }),
    );
    const idText = svgEl("text", {
      x: round(x + boxWidth / 2),
      y: top + 14,
      "text-anchor": "middle",
      "font-size": 11,
      "font-family": theme.mono,
      fill: selected ? theme.hot : theme.text,
    });
    idText.textContent = `v${entry.id}`;
    group.append(idText);
    const sizeText = svgEl("text", {
      x: round(x + boxWidth / 2),
      y: top + 27,
      "text-anchor": "middle",
      "font-size": 9,
      "font-family": theme.mono,
      fill: theme.muted,
    });
    sizeText.textContent = entry.note ?? `${entry.size} key${entry.size === 1 ? "" : "s"}`;
    group.append(sizeText);
    svg.append(group);
  }

  const hint = svgEl("text", {
    x: 20,
    y: height - 10,
    "font-size": 9,
    "font-family": theme.mono,
    fill: theme.muted,
  });
  hint.textContent =
    entries.length <= 1
      ? "one version — every set/delete appends another"
      : "click a version to inspect its root; highlighted box = selected";
  svg.append(hint);
}

/* -------------------------------------------------------------------------- */
/* AVL tree drawing                                                            */
/* -------------------------------------------------------------------------- */

export interface AvlDiagramOptions {
  caption?: string;
  /** Nodes to draw hot (the path the last update copied). */
  hot?: ReadonlySet<AvlNode>;
  /** Nodes created by this exact version (fallback when `hot` is omitted). */
  hotVersion?: number;
  ids: ReadonlyMap<AvlNode, number>;
  nodeWidth?: number;
}

/** Draw one real AVL root as a node-link diagram, stamping every node with its version. */
export function renderAvlTree(
  host: HTMLElement,
  root: AvlNode | null,
  options: AvlDiagramOptions,
): void {
  const nodes: TreeNodeSpec[] = [];
  const edges: Array<[string, string]> = [];
  if (root === null) {
    renderTreeDiagram(host, {
      caption: options.caption,
      nodes: [],
      edges: [],
      emptyLabel: "empty version — no root nodes",
    });
    return;
  }

  const total = root.size;
  let slot = 0;
  const walk = (node: AvlNode, depth: number): void => {
    if (node.left !== null) walk(node.left, depth + 1);
    const id = options.ids.get(node) ?? 0;
    const tone: Tone =
      options.hot !== undefined
        ? options.hot.has(node)
          ? "hot"
          : "normal"
        : node.version === options.hotVersion
          ? "hot"
          : "normal";
    nodes.push({
      key: String(id),
      x: total <= 1 ? 0.5 : (slot + 0.5) / total,
      depth,
      label: `${String(node.key)}:${String(node.value)}`,
      sub: `#${id} v${node.version} h${node.height}`,
      tone,
    });
    slot += 1;
    if (node.right !== null) walk(node.right, depth + 1);
  };
  walk(root, 0);

  const connect = (node: AvlNode): void => {
    const parentId = String(options.ids.get(node) ?? 0);
    for (const child of [node.left, node.right]) {
      if (child === null) continue;
      edges.push([parentId, String(options.ids.get(child) ?? 0)]);
      connect(child);
    }
  };
  connect(root);

  renderTreeDiagram(host, {
    caption: options.caption,
    nodes,
    edges,
    nodeWidth: options.nodeWidth ?? 78,
    levelHeight: 60,
    minWidth: 620,
    emptyLabel: "empty version",
  });
}

/* -------------------------------------------------------------------------- */
/* Version → key table                                                         */
/* -------------------------------------------------------------------------- */

export interface VersionEntries {
  id: number;
  parent: number | null;
  entries: readonly (readonly [unknown, unknown])[];
}

/**
 * A version × key grid showing every version's map. A cell is hot when that
 * version *wrote* the value (its parent has a different value or no entry) and
 * dim when it merely inherited it — so on a partially persistent history each
 * key reads as an interval [first version that wrote it, next write).
 */
export function renderVersionEntryGrid(
  host: HTMLElement,
  versions: readonly VersionEntries[],
  current: number,
  caption: string,
): void {
  if (versions.length === 0) {
    renderCells(host, {
      caption,
      rows: [{ label: "—", cells: [{ text: "no versions", tone: "dim" }] }],
    });
    return;
  }
  const keys: string[] = [];
  for (const version of versions) {
    for (const [key] of version.entries) {
      const label = String(key);
      if (!keys.includes(label)) keys.push(label);
    }
  }
  const valueAt = (version: VersionEntries, key: string): unknown => {
    for (const [entryKey, value] of version.entries) {
      if (String(entryKey) === key) return value;
    }
    return undefined;
  };
  const rows: CellRowSpec[] = versions.map((version) => {
    const parent = version.parent === null ? undefined : versions[version.parent];
    return {
      label: `v${version.id}`,
      cells: keys.map((key) => {
        const value = valueAt(version, key);
        if (value === undefined) return { text: "·", tone: "dim" as const };
        const inherited = parent !== undefined && String(valueAt(parent, key)) === String(value);
        return {
          text: String(value),
          tone: inherited ? ("dim" as const) : ("hot" as const),
          title: `v${version.id} · key ${key} · ${inherited ? "inherited" : "written here"}`,
        };
      }),
    };
  });
  renderCells(host, {
    caption: `${caption}${current >= 0 ? ` · selected v${current}` : ""}`,
    rows,
    colLabels: keys.map((key) => `k${key}`),
    minWidth: 420,
  });
}

/* -------------------------------------------------------------------------- */
/* Cross-render memories                                                       */
/* -------------------------------------------------------------------------- */

const previousInstance = new WeakMap<object, object>();

/** Remember that `next` is the immutable successor of `previous`. */
export function linkInstance(next: unknown, previous: unknown): void {
  if (
    typeof next === "object" &&
    next !== null &&
    typeof previous === "object" &&
    previous !== null &&
    next !== previous
  ) {
    previousInstance.set(next, previous);
  }
}

/** Newest-first chain of instances produced by successive immutable updates. */
export function chainOf(instance: object, limit = 8): object[] {
  const chain: object[] = [instance];
  let cursor: object | undefined = instance;
  while (chain.length < limit && cursor !== undefined) {
    const previous = previousInstance.get(cursor);
    if (previous === undefined) break;
    chain.push(previous);
    cursor = previous;
  }
  return chain;
}

/** Build the chain for a freshly seeded structure (oldest input first). */
export function linkChain(instances: readonly object[]): void {
  for (let index = 1; index < instances.length; index++) {
    linkInstance(instances[index], instances[index - 1]);
  }
}

const selections = new WeakMap<object, number>();

export function selectVersion(instance: object, version: number): void {
  selections.set(instance, version);
}

export function selectedVersion(instance: object, fallback: number): number {
  return selections.get(instance) ?? fallback;
}

/**
 * Repaint after changing the selected version.
 *
 * The shell derives the State panel separately from the drawing, so a version pick that only
 * repaints the viz would leave the State panel describing the previously selected version. We
 * ask the shell for its full live refresh through the additive `dsh:viz-refresh` hook and fall
 * back to a viz-only repaint when nothing is listening (visualizer used outside the shell). The
 * shell listener calls `preventDefault()`, which is how `dispatchEvent` reports it was handled.
 */
export function requestVizRefresh(host: HTMLElement, repaint: () => void): void {
  const event = new CustomEvent("dsh:viz-refresh", { bubbles: true, cancelable: true });
  const handled = host.dispatchEvent(event) === false;
  if (!handled) repaint();
}

const notes = new WeakMap<object, Map<number, string>>();

/** Record the operation that created a version (shown in the timeline tooltip). */
export function noteVersion(instance: object, version: number, note: string): void {
  const map = notes.get(instance) ?? new Map<number, string>();
  map.set(version, note);
  notes.set(instance, map);
}

export function versionNote(instance: object, version: number): string | undefined {
  return notes.get(instance)?.get(version);
}

/* -------------------------------------------------------------------------- */
/* Parameters and formatting                                                   */
/* -------------------------------------------------------------------------- */

/** Optional version selector: blank means "latest". */
export function versionParam(name = "version", description = "Version to read from; blank uses the latest. Older versions stay readable."): ParamDescriptor {
  return { name, type: "version", required: false, kind: "integer", placeholder: "(latest)", description };
}

/** Required integer parameter. */
export function intParam(name: string, type: string, description: string, placeholder = "0"): ParamDescriptor {
  return { name, type, required: true, kind: "integer", placeholder, description };
}

/** Required generic key: JSON parsed when possible, raw text otherwise. */
export function keyParam(name: string, description: string): ParamDescriptor {
  return { name, type: "K", required: true, kind: "value", placeholder: "4", description };
}

/** Required generic value. */
export function valueParam(name: string, description: string): ParamDescriptor {
  return { name, type: "V", required: true, kind: "value", placeholder: "hello", description };
}

export function formatPairs(value: unknown): string {
  if (!Array.isArray(value)) return String(value);
  if (value.length === 0) return "no entries";
  return value.map((entry) => (Array.isArray(entry) ? `${String(entry[0])}:${String(entry[1])}` : String(entry))).join(" · ");
}

/* -------------------------------------------------------------------------- */
/* Deterministic seed                                                          */
/* -------------------------------------------------------------------------- */

/** Small deterministic PRNG (mulberry32), so page seeds are stable. */
export function seededRandom(seed: number): () => number {
  let state = (seed ^ 0x9e37_79b9) >>> 0;
  return () => {
    state = (state + 0x6d2b_79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4_294_967_296;
  };
}

/** `count` distinct integers in `[min, max]`, deterministic for a seed. */
export function seededInts(seed: number, count: number, min: number, max: number): number[] {
  const random = seededRandom(seed);
  const seen = new Set<number>();
  const values: number[] = [];
  const span = Math.max(1, max - min);
  let guard = 0;
  while (values.length < count && guard++ < count * 60) {
    const value = min + Math.round(random() * span);
    if (seen.has(value)) continue;
    seen.add(value);
    values.push(value);
  }
  while (values.length < count) {
    values.push(min + values.length);
  }
  return values;
}
