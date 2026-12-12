/**
 * Shared drawing and introspection for the three dynamic-tree adapters.
 *
 * `LinkCutTree`, `EulerTourTree` and `TopTree` do not expose their auxiliary nodes through a public
 * API, so this module reads the live instance: `_values` / `_adjacency` from the forest base for the
 * represented forest, and `nodes` (the auxiliary splay nodes with `parent`/`left`/`right`/`vRoot`)
 * for the preferred-path decomposition. Nothing is mutated: the visualizer never calls `access`,
 * `parent` or `findRoot`, because those would rewrite the very decomposition it is drawing.
 *
 * The drawing is deliberately custom SVG rather than `renderTree`: preferred edges are solid and
 * bold, path-parent pointers are dashed, and compress/rake clusters are drawn as labelled boxes —
 * none of which the generic tree renderer supports.
 */
import type { SnapshotField } from "../../registry/types.ts";
import {
  hostWidth,
  htmlEl,
  renderGrid,
  renderLegend,
  renderSequence,
  round,
  setCaption,
  svgEl,
  svgRoot,
  theme,
  toneColors,
  truncate,
} from "../../viz/index.ts";
import type { GridValue, LegendItem } from "../../viz/index.ts";

/* -------------------------------------------------------------------------- */
/* Reading the represented forest                                              */
/* -------------------------------------------------------------------------- */

export interface ForestInternals {
  values: Map<number, unknown>;
  adjacency: Map<number, Set<number>>;
  treeCount: number;
}

export function readForest(instance: object): ForestInternals {
  const internal = instance as unknown as {
    _values?: Map<number, unknown>;
    _adjacency?: Map<number, Set<number>>;
    treeCount?: number;
  };
  const values = internal._values ?? new Map<number, unknown>();
  const adjacency = internal._adjacency ?? new Map<number, Set<number>>();
  return { values, adjacency, treeCount: internal.treeCount ?? 0 };
}

/** Stable display label: seeded ids become letters, later ids become v<id>. */
export function nodeLabel(id: number): string {
  return id >= 0 && id < 26 ? String.fromCharCode(65 + id) : `v${id}`;
}

export function nodeLabelOf(instance: object, id: number): string {
  const value = readForest(instance).values.get(id);
  if (typeof value === "string") return value;
  return nodeLabel(id);
}

export interface ForestComponents {
  groups: number[][];
  rootOf: Map<number, number>;
}

/** Connected components by BFS, each rooted at its smallest id (display orientation only). */
export function componentsOfForest(forest: ForestInternals): ForestComponents {
  const ids = [...forest.values.keys()].sort((left, right) => left - right);
  const rootOf = new Map<number, number>();
  const groups: number[][] = [];
  for (const start of ids) {
    if (rootOf.has(start)) continue;
    const group: number[] = [];
    rootOf.set(start, start);
    const queue: number[] = [start];
    for (let head = 0; head < queue.length; head += 1) {
      const id = queue[head];
      group.push(id);
      for (const next of forest.adjacency.get(id) ?? []) {
        if (!rootOf.has(next)) {
          rootOf.set(next, start);
          queue.push(next);
        }
      }
    }
    groups.push(group);
  }
  return { groups, rootOf };
}

/* -------------------------------------------------------------------------- */
/* Preferred-path decomposition (real auxiliary nodes)                         */
/* -------------------------------------------------------------------------- */

export interface AuxNode {
  id: number;
  parent: number | null;
  left: number | null;
  right: number | null;
  vRoot: number | null;
}

export interface AuxView {
  nodes: Map<number, AuxNode>;
  /** Auxiliary (preferred-path) root per node. */
  auxRootOf: Map<number, number>;
  /** Nodes of each preferred path, grouped by auxiliary root. */
  groups: Map<number, number[]>;
  /** Auxiliary root → represented parent outside the path (the path-parent pointer). */
  pathParent: Map<number, number>;
  /** Represented node → auxiliary roots of the paths raked into it. */
  hanging: Map<number, number[]>;
}

function isSplayChild(node: AuxNode, parent: AuxNode | undefined): boolean {
  return parent !== undefined && (parent.left === node.id || parent.right === node.id);
}

/** Read the live auxiliary splay forest. Returns undefined when the class hides it. */
export function readAux(instance: object): AuxView | undefined {
  const raw = (instance as unknown as { nodes?: Map<number, unknown> }).nodes;
  if (!(raw instanceof Map) || raw.size === 0) return undefined;
  const nodes = new Map<number, AuxNode>();
  for (const [id, value] of raw) {
    const node = value as Partial<AuxNode> & {
      left?: { id: number } | null;
      right?: { id: number } | null;
      parent?: { id: number } | null;
      vRoot?: { id: number } | null;
    };
    nodes.set(id, {
      id,
      parent: node.parent?.id ?? null,
      left: node.left?.id ?? null,
      right: node.right?.id ?? null,
      vRoot: node.vRoot?.id ?? null,
    });
  }
  const auxRootOf = new Map<number, number>();
  for (const id of nodes.keys()) {
    let current = nodes.get(id) as AuxNode;
    let guard = 0;
    while (guard < 128) {
      const parent = current.parent === null ? undefined : nodes.get(current.parent);
      if (!isSplayChild(current, parent)) break;
      current = parent as AuxNode;
      guard += 1;
    }
    auxRootOf.set(id, current.id);
  }
  const groups = new Map<number, number[]>();
  const pathParent = new Map<number, number>();
  for (const [id, root] of auxRootOf) {
    const list = groups.get(root);
    if (list === undefined) groups.set(root, [id]);
    else list.push(id);
  }
  for (const node of nodes.values()) {
    if (node.parent === null) continue;
    const parent = nodes.get(node.parent);
    if (!isSplayChild(node, parent)) pathParent.set(node.id, node.parent);
  }
  const hanging = new Map<number, number[]>();
  for (const [child, owner] of pathParent) {
    const list = hanging.get(owner);
    if (list === undefined) hanging.set(owner, [child]);
    else list.push(child);
  }
  return { nodes, auxRootOf, groups, pathParent, hanging };
}

export function pairKey(left: number, right: number): string {
  return left < right ? `${left}|${right}` : `${right}|${left}`;
}

/** Edges of the represented forest, oriented parent → child, in a deterministic order. */
export interface LayoutEdge {
  parent: number;
  child: number;
  key: string;
}

export interface ForestLayout {
  positions: Map<number, { x: number; y: number; depth: number }>;
  edges: LayoutEdge[];
  contentWidth: number;
  height: number;
  roots: number[];
  parents: Map<number, number>;
  depth: Map<number, number>;
}

/**
 * Layered tree layout: leaves get consecutive columns, parents sit above the mean of their
 * children. Multiple components are laid out side by side with a gap.
 */
export function layoutForest(
  forest: ForestInternals,
  areaWidth: number,
  options: { columnGap?: number; levelGap?: number; pad?: number; nodeRadius?: number } = {},
): ForestLayout {
  const columnGap = options.columnGap ?? 62;
  const levelGap = options.levelGap ?? 86;
  const pad = options.pad ?? 44;
  const radius = options.nodeRadius ?? 19;
  const components = componentsOfForest(forest);
  const positions = new Map<number, { x: number; y: number; depth: number }>();
  const edges: LayoutEdge[] = [];
  const parents = new Map<number, number>();
  const depth = new Map<number, number>();
  const roots = components.groups.map((group) => group[0]).filter((id) => id !== undefined);
  let leaf = 0;
  let maxDepth = 0;
  let offset = 0;

  const place = (id: number, parent: number | undefined, level: number): number => {
    if (parent !== undefined) {
      parents.set(id, parent);
      edges.push({ parent, child: id, key: pairKey(parent, id) });
    }
    depth.set(id, level);
    maxDepth = Math.max(maxDepth, level);
    const children = [...(forest.adjacency.get(id) ?? [])]
      .filter((next) => next !== parent)
      .sort((left, right) => left - right);
    let x: number;
    if (children.length === 0) {
      x = pad + offset + leaf * columnGap;
      leaf += 1;
    } else {
      const xs = children.map((child) => place(child, id, level + 1));
      x = xs.reduce((sum, value) => sum + value, 0) / xs.length;
    }
    positions.set(id, { x, y: pad + radius + level * levelGap, depth: level });
    return x;
  };

  for (const group of components.groups) {
    let minX = Infinity;
    let maxX = -Infinity;
    const startLeaf = leaf;
    for (const id of group) {
      if (parents.has(id)) continue;
      const x = place(id, undefined, 0);
      minX = Math.min(minX, x);
      maxX = Math.max(maxX, x);
    }
    const width = Math.max(0, maxX - minX) + (leaf - startLeaf) * columnGap;
    offset += width + (group.length > 0 ? columnGap : 0);
  }

  const contentWidth = Math.max(
    areaWidth,
    pad * 2 + Math.max(0, leaf - 1) * columnGap + radius * 2,
  );
  const height = pad * 2 + maxDepth * levelGap + radius * 2;
  // Centre the whole forest inside the drawing width.
  const xs = [...positions.values()].map((point) => point.x);
  if (xs.length > 0) {
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const shift = (contentWidth - (maxX - minX)) / 2 - minX;
    for (const point of positions.values()) point.x += shift;
  }
  return { positions, edges, contentWidth, height, roots, parents, depth };
}

/* -------------------------------------------------------------------------- */
/* Custom SVG drawing                                                          */
/* -------------------------------------------------------------------------- */

export interface ClusterBox {
  nodes: readonly number[];
  label: string;
  tone?: "normal" | "hot" | "good" | "dim";
  dashed?: boolean;
}

export interface DrawForestOptions {
  caption: string;
  /** Edges drawn bold solid (preferred paths / the maintained forest). */
  preferred?: ReadonlySet<string>;
  /** Auxiliary root → represented parent, drawn dashed with an arrow. */
  pathParent?: ReadonlyMap<number, number>;
  hotNodes?: readonly number[];
  goodNodes?: readonly number[];
  dimNodes?: readonly number[];
  boxes?: readonly ClusterBox[];
  badges?: ReadonlyMap<number, string>;
  nodeNote?: ReadonlyMap<number, string>;
  dashNonPreferred?: boolean;
  height?: number;
}

const TONE = {
  normal: "normal",
  hot: "hot",
  good: "good",
  dim: "dim",
  bad: "bad",
} as const;

export function drawForest(
  host: HTMLElement,
  forest: ForestInternals,
  options: DrawForestOptions,
): ForestLayout {
  host.replaceChildren();
  const containerWidth = hostWidth(host);
  const layout = layoutForest(forest, containerWidth, { nodeRadius: 19 });
  const width = layout.contentWidth;
  const height = options.height ?? layout.height;
  const svg = svgRoot(host, width, height, {
    minWidth: width > containerWidth ? width : undefined,
  });
  setCaption(host, options.caption);
  const hot = new Set(options.hotNodes ?? []);
  const good = new Set(options.goodNodes ?? []);
  const dim = new Set(options.dimNodes ?? []);
  const preferred = options.preferred ?? new Set<string>();

  // Cluster boxes sit behind everything.
  for (const box of options.boxes ?? []) {
    const points = box.nodes
      .map((id) => layout.positions.get(id))
      .filter((point): point is { x: number; y: number; depth: number } => point !== undefined);
    if (points.length === 0) continue;
    const xs = points.map((point) => point.x);
    const ys = points.map((point) => point.y);
    const x = Math.min(...xs) - 32;
    const y = Math.min(...ys) - 26;
    const w = Math.max(64, Math.max(...xs) - Math.min(...xs) + 64);
    const h = Math.max(52, Math.max(...ys) - Math.min(...ys) + 52);
    const tone = box.tone ?? "normal";
    const colors = toneColors(tone === "hot" ? "hot" : tone === "good" ? "good" : tone === "dim" ? "dim" : "normal");
    svg.append(
      svgEl("rect", {
        x: round(x),
        y: round(y),
        width: round(w),
        height: round(h),
        rx: 14,
        fill: colors.fill,
        stroke: colors.stroke,
        "stroke-width": tone === "hot" ? 1.8 : 1,
        "stroke-dasharray": box.dashed === true ? "5 4" : undefined,
        opacity: 0.86,
      }),
    );
    const label = svgEl("text", {
      x: round(x + 8),
      y: round(y + 14),
      "font-size": 10,
      "font-family": theme.mono,
      fill: tone === "hot" ? theme.hot : theme.muted,
    });
    label.textContent = box.label;
    svg.append(label);
  }

  // Represented edges: parent → child, styled by role.
  for (const edge of layout.edges) {
    const from = layout.positions.get(edge.parent);
    const to = layout.positions.get(edge.child);
    if (from === undefined || to === undefined) continue;
    const isPreferred = preferred.has(edge.key);
    const isPathParent = options.pathParent?.get(edge.child) === edge.parent || options.pathParent?.get(edge.parent) === edge.child;
    const stroke = isPreferred || isPathParent ? theme.hot : theme.edge;
    const dashed = isPreferred || isPathParent ? false : options.dashNonPreferred === true;
    svg.append(
      svgEl("line", {
        x1: round(from.x),
        y1: round(from.y),
        x2: round(to.x),
        y2: round(to.y),
        stroke,
        "stroke-width": isPreferred || isPathParent ? 2.8 : 1.5,
        "stroke-linecap": "round",
        "stroke-dasharray": dashed ? "5 4" : undefined,
        opacity: isPreferred || isPathParent ? 1 : 0.75,
      }),
    );
  }

  // Path-parent pointers: dashed, from an auxiliary root up to its represented parent.
  for (const [child, parent] of options.pathParent ?? []) {
    if (layout.parents.get(child) === parent) continue; // already drawn as a tree edge
    const from = layout.positions.get(child);
    const to = layout.positions.get(parent);
    if (from === undefined || to === undefined) continue;
    svg.append(
      svgEl("line", {
        x1: round(from.x),
        y1: round(from.y),
        x2: round(to.x),
        y2: round(to.y),
        stroke: theme.accent,
        "stroke-width": 1.2,
        "stroke-dasharray": "3 4",
        opacity: 0.8,
      }),
    );
  }

  // Nodes.
  for (const [id, point] of layout.positions) {
    const tone = hot.has(id) ? "hot" : good.has(id) ? "good" : dim.has(id) ? "dim" : "normal";
    const colors = toneColors(TONE[tone]);
    svg.append(
      svgEl("circle", {
        cx: round(point.x),
        cy: round(point.y),
        r: 19,
        fill: colors.fill,
        stroke: colors.stroke,
        "stroke-width": tone === "hot" ? 2.4 : 1.6,
      }),
    );
    const label = svgEl("text", {
      x: round(point.x),
      y: round(point.y),
      "text-anchor": "middle",
      "dominant-baseline": "middle",
      "font-size": 12,
      "font-family": theme.font,
      "font-weight": 600,
      fill: colors.text,
    });
    label.textContent = nodeLabel(id);
    svg.append(label);
    const badge = options.badges?.get(id);
    if (badge !== undefined) {
      const badgeText = svgEl("text", {
        x: round(point.x + 22),
        y: round(point.y - 14),
        "font-size": 9,
        "font-family": theme.mono,
        fill: theme.muted,
      });
      badgeText.textContent = badge;
      svg.append(badgeText);
    }
    const note = options.nodeNote?.get(id);
    if (note !== undefined) {
      const noteText = svgEl("text", {
        x: round(point.x),
        y: round(point.y + 30),
        "text-anchor": "middle",
        "font-size": 9,
        "font-family": theme.mono,
        fill: theme.muted,
      });
      noteText.textContent = note;
      svg.append(noteText);
    }
  }
  return layout;
}

/* -------------------------------------------------------------------------- */
/* Euler tour (logical linearisation for the ETT page)                         */
/* -------------------------------------------------------------------------- */

export interface TourEntry {
  node: number;
  kind: "in" | "out";
}

export interface TourView {
  entries: TourEntry[];
  /** node → [entry index, exit index] (inclusive). */
  range: Map<number, readonly [number, number]>;
}

/** Depth-first Euler tour: entry and exit record per node, children in id order. */
export function eulerTourOf(forest: ForestInternals): TourView {
  const components = componentsOfForest(forest);
  const entries: TourEntry[] = [];
  const range = new Map<number, readonly [number, number]>();
  const visited = new Set<number>();
  const visit = (id: number, parent: number): void => {
    if (visited.has(id) || entries.length > 240) return;
    visited.add(id);
    const start = entries.length;
    entries.push({ node: id, kind: "in" });
    for (const child of [...(forest.adjacency.get(id) ?? [])]
      .filter((next) => next !== parent)
      .sort((left, right) => left - right)) {
      visit(child, id);
    }
    entries.push({ node: id, kind: "out" });
    range.set(id, [start, entries.length - 1]);
  };
  for (const group of components.groups) {
    const root = group[0];
    if (root !== undefined) visit(root, -1);
  }
  return { entries, range };
}

/* -------------------------------------------------------------------------- */
/* Query memory + operation log                                                */
/* -------------------------------------------------------------------------- */

export interface TreeQuery {
  kind: string;
  text: string;
  nodes: readonly number[];
  clusters?: readonly number[];
  range?: readonly [number, number];
}

const queries = new WeakMap<object, TreeQuery>();
const ops = new WeakMap<object, string[]>();

export function rememberQuery(instance: object, query: TreeQuery): void {
  queries.set(instance, query);
}

export function lastQuery(instance: object): TreeQuery | undefined {
  return queries.get(instance);
}

export function clearQuery(instance: object): void {
  queries.delete(instance);
}

/** Run a mutation: clear the last-query highlight and append an operation-log line. */
export function applyTreeMutation<T>(instance: object, run: () => T, describe: (result: T) => string): T {
  const result = run();
  queries.delete(instance);
  const history = ops.get(instance) ?? [];
  history.push(describe(result));
  if (history.length > 8) history.splice(0, history.length - 8);
  ops.set(instance, history);
  return result;
}

export function treeOperationLog(instance: object): readonly string[] {
  return ops.get(instance) ?? [];
}

export function lastTreeOperation(instance: object): string | undefined {
  const history = ops.get(instance) ?? [];
  return history[history.length - 1];
}

/* -------------------------------------------------------------------------- */
/* Panels + formatting                                                         */
/* -------------------------------------------------------------------------- */

export function appendFoot(host: HTMLElement, text: string): void {
  host.append(htmlEl("p", { className: "viz-foot", text }));
}

export function appendCaption(host: HTMLElement, text: string): void {
  host.append(htmlEl("div", { className: "viz-caption", text }));
}

export function appendGrid(
  host: HTMLElement,
  rows: readonly (readonly GridValue[])[],
  options: {
    caption: string;
    headers?: readonly string[];
    rowHeaders?: readonly string[];
    highlightRows?: readonly number[];
    maxRows?: number;
  },
): void {
  const box = htmlEl("div");
  host.append(box);
  renderGrid(box, rows, options);
}

export function appendLegend(host: HTMLElement, items: readonly LegendItem[]): void {
  const box = htmlEl("div");
  host.append(box);
  renderLegend(box, items);
}

export function appendTreeLog(host: HTMLElement, instance: object): void {
  const history = treeOperationLog(instance);
  if (history.length === 0) {
    appendFoot(host, "operation log: no link/cut/set yet (mutations append a line here)");
    return;
  }
  const box = htmlEl("div");
  host.append(box);
  renderSequence(
    box,
    history.map((text, index) => ({
      label: text,
      tone: index === history.length - 1 ? ("hot" as const) : ("normal" as const),
    })),
    { caption: "operation log (oldest → newest)", maxCells: 8, indices: false },
  );
}

export function shortJson(value: unknown): string {
  return truncate(typeof value === "string" ? value : String(value), 360);
}

export function forestFields(
  instance: object,
  extra: readonly SnapshotField[] = [],
): SnapshotField[] {
  const forest = readForest(instance);
  const aux = readAux(instance);
  const last = lastQuery(instance);
  return [
    { label: "nodes", value: String(forest.values.size) },
    { label: "treeCount", value: String(forest.treeCount) },
    {
      label: "preferred paths",
      value: aux === undefined ? "internal" : String(aux.groups.size),
      hint: "real auxiliary splay groups",
    },
    {
      label: "raked paths",
      value: aux === undefined ? "internal" : String(aux.pathParent.size),
      hint: "path-parent pointers",
    },
    ...extra,
    { label: "last query", value: last?.text ?? "—" },
    { label: "last update", value: lastTreeOperation(instance) ?? "—" },
  ];
}

/** Human list of preferred-path groups, e.g. "P1: {A, C, B}". */
export function clusterText(
  aux: AuxView,
  instance: object,
  groups?: readonly number[],
): string[] {
  const result: string[] = [];
  const ordered = [...aux.groups.entries()].sort((left, right) => left[0] - right[0]);
  let index = 1;
  for (const [root, members] of ordered) {
    if (groups !== undefined && !groups.includes(root)) {
      index += 1;
      continue;
    }
    const label = `P${index}`;
    result.push(`${label}: {${members.map((id) => nodeLabelOf(instance, id)).join(", ")}}`);
    index += 1;
  }
  return result;
}
