/**
 * Shared plumbing for the `sets` adapters.
 *
 * - Parameter descriptors and the two reusable method lists (SetLike algebra, DisjointSet surface).
 * - A read-only forest view for the four union-find variants: parent pointers, rank/size, depth and
 *   height. UnionFind/QuickUnion/WeightedUnionFind keep their maps private, so the view reads those
 *   documented fields defensively and returns null when the shape is not what it expects — an
 *   adapter then falls back to a one-level drawing instead of inventing one.
 * - `renderForest`: a custom SVG of the disjoint-set forest with parent-pointer arrows. This is the
 *   single most valuable picture in the module, so it is not squeezed into a table.
 */
import { arg } from "../../registry/types.ts";
import type { MethodDescriptor, ParamDescriptor } from "../../registry/types.ts";
import {
  arrowMarker,
  hostWidth,
  htmlEl,
  labelOf,
  renderGrid,
  svgEl,
  svgRoot,
  theme,
  toneColors,
  truncate,
} from "../../viz/index.ts";
import type { GridValue } from "../../viz/index.ts";

/* -------------------------------------------------------------------------- */
/* Formatting + composition                                                    */
/* -------------------------------------------------------------------------- */

export function fmt(value: number, digits = 2): string {
  if (!Number.isFinite(value)) return String(value);
  return Number.isInteger(value) ? String(value) : value.toFixed(digits);
}

export function shortLabel(value: unknown, max = 14): string {
  return truncate(labelOf(value), max);
}

export interface BlockSpec {
  title?: string;
  render: (parent: HTMLElement) => void;
}

/** Stack several grids/strips inside one host, each with an optional caption. */
export function compose(host: HTMLElement, blocks: readonly BlockSpec[]): void {
  const root = htmlEl("div");
  for (const block of blocks) {
    const section = htmlEl("div", { attrs: { style: "margin-bottom:14px" } });
    if (block.title !== undefined) {
      section.append(htmlEl("div", { className: "viz-caption", text: block.title }));
    }
    const body = htmlEl("div");
    section.append(body);
    block.render(body);
    root.append(section);
  }
  host.replaceChildren(root);
  host.classList.add("viz-host-scroll");
}

export function gridBlock(
  title: string,
  rows: readonly (readonly GridValue[])[],
  headers: readonly string[],
  options: { caption?: string; highlightRows?: readonly number[]; maxRows?: number; emptyLabel?: string } = {},
): BlockSpec {
  return {
    title,
    render: (parent) =>
      renderGrid(parent, rows, {
        headers,
        caption: options.caption,
        highlightRows: options.highlightRows,
        maxRows: options.maxRows ?? 64,
        emptyLabel: options.emptyLabel ?? "empty",
      }),
  };
}

/* -------------------------------------------------------------------------- */
/* Parameters                                                                  */
/* -------------------------------------------------------------------------- */

export function valueParam(type = "E", placeholder = "42", description = "JSON is parsed, so 42 is a number and apple is a string."): ParamDescriptor {
  return { name: "value", type, required: true, kind: "value", placeholder, description };
}

export function numberParam(name: string, description: string, placeholder = "0"): ParamDescriptor {
  return { name, type: "number", required: true, kind: "integer", placeholder, description };
}

export function jsonParam(
  name: string,
  type: string,
  placeholder: string,
  description: string,
): ParamDescriptor {
  return { name, type, required: true, kind: "json", placeholder, description };
}

/* -------------------------------------------------------------------------- */
/* SetLike surface                                                             */
/* -------------------------------------------------------------------------- */

export interface SetSurface<E> {
  readonly size: number;
  add(value: E): boolean;
  delete(value: E): boolean;
  has(value: E): boolean;
  clear(): void;
  toArray(): E[];
  isEmpty(): boolean;
  validate(): true | string;
  serialize(): string;
  union(other: Iterable<E>): unknown;
  intersection(other: Iterable<E>): unknown;
  difference(other: Iterable<E>): unknown;
  symmetricDifference(other: Iterable<E>): unknown;
  isSubsetOf(other: Iterable<E>): boolean;
  isSupersetOf(other: Iterable<E>): boolean;
  equals(other: Iterable<E>): boolean;
  [Symbol.iterator](): IterableIterator<E>;
}

export const ALGEBRA_NOTE =
  "Returns a NEW set of the receiver's type; the live instance is unchanged. Use “Make live” to inspect the result.";

/**
 * union / intersection / difference / symmetricDifference / isSubsetOf / isSupersetOf / equals,
 * with `other` parsed from a JSON array (or JSON array of pairs for IntervalSet).
 */
export function binarySetMethods<E>(
  otherParam: ParamDescriptor,
  toOther: (raw: unknown) => Iterable<E>,
): readonly MethodDescriptor<SetSurface<E>>[] {
  return [
    {
      name: "union",
      signature: "union(other: Iterable<E>): SetLike<E>",
      doc: "Fresh set containing every element of this set and of other.",
      params: [otherParam],
      invoke: (set, args) => set.union(toOther(arg(args, 0, "other"))),
      returnsInstance: true,
      note: ALGEBRA_NOTE,
    },
    {
      name: "intersection",
      signature: "intersection(other: Iterable<E>): SetLike<E>",
      doc: "Fresh set containing the elements present in both.",
      params: [otherParam],
      invoke: (set, args) => set.intersection(toOther(arg(args, 0, "other"))),
      returnsInstance: true,
      note: ALGEBRA_NOTE,
    },
    {
      name: "difference",
      signature: "difference(other: Iterable<E>): SetLike<E>",
      doc: "Fresh set containing the elements of this set that are not in other.",
      params: [otherParam],
      invoke: (set, args) => set.difference(toOther(arg(args, 0, "other"))),
      returnsInstance: true,
      note: ALGEBRA_NOTE,
    },
    {
      name: "symmetricDifference",
      signature: "symmetricDifference(other: Iterable<E>): SetLike<E>",
      doc: "Fresh set containing the elements in exactly one of the two sets.",
      params: [otherParam],
      invoke: (set, args) => set.symmetricDifference(toOther(arg(args, 0, "other"))),
      returnsInstance: true,
      note: ALGEBRA_NOTE,
    },
    {
      name: "isSubsetOf",
      signature: "isSubsetOf(other: Iterable<E>): boolean",
      doc: "True when every element of this set is also in other.",
      params: [otherParam],
      invoke: (set, args) => set.isSubsetOf(toOther(arg(args, 0, "other"))),
      resultKind: "boolean",
    },
    {
      name: "isSupersetOf",
      signature: "isSupersetOf(other: Iterable<E>): boolean",
      doc: "True when every element of other is in this set.",
      params: [otherParam],
      invoke: (set, args) => set.isSupersetOf(toOther(arg(args, 0, "other"))),
      resultKind: "boolean",
    },
    {
      name: "equals",
      signature: "equals(other: Iterable<E>): boolean",
      doc: "True when both sets contain exactly the same elements.",
      params: [otherParam],
      invoke: (set, args) => set.equals(toOther(arg(args, 0, "other"))),
      resultKind: "boolean",
    },
  ];
}

/** add / delete / has / clear / toArray / isEmpty / validate / serialize / iterator. */
export function containerSetMethods<E>(
  valueDesc: ParamDescriptor,
  iteratorNote: string,
): readonly MethodDescriptor<SetSurface<E>>[] {
  return [
    {
      name: "add",
      signature: "add(value: E): boolean",
      doc: "Insert an element; false when it was already a member.",
      params: [valueDesc],
      invoke: (set, args) => set.add(arg<E>(args, 0, "value")),
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "delete",
      signature: "delete(value: E): boolean",
      doc: "Remove an element; false when it was not a member.",
      params: [valueDesc],
      invoke: (set, args) => set.delete(arg<E>(args, 0, "value")),
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "has",
      signature: "has(value: E): boolean",
      doc: "Membership test.",
      params: [valueDesc],
      invoke: (set, args) => set.has(arg<E>(args, 0, "value")),
      resultKind: "boolean",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Remove every element.",
      invoke: (set) => set.clear(),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "toArray",
      signature: "toArray(): E[]",
      doc: "Fresh array of the members in the set's own order.",
      invoke: (set) => set.toArray(),
      resultKind: "list",
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "Return true when the set holds no elements.",
      invoke: (set) => set.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the structure's invariants; returns true or the first violation.",
      invoke: (set) => set.validate(),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Versioned JSON record that the static deserialize() reads back.",
      invoke: (set) => set.serialize(),
      resultKind: "string",
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<E>",
      doc: "Iterate the members.",
      invoke: (set) => set[Symbol.iterator](),
      resultKind: "iterator",
      note: iteratorNote,
    },
  ];
}

/* -------------------------------------------------------------------------- */
/* DisjointSet surface                                                         */
/* -------------------------------------------------------------------------- */

export interface DisjointSurface<E> {
  readonly setCount: number;
  readonly size: number;
  makeSet(value: E): void;
  find(value: E): E;
  union(a: E, b: E): boolean;
  connected(a: E, b: E): boolean;
  sizeOf(value: E): number;
  values(): IterableIterator<E>;
  groups(): E[][];
  clear(): void;
  validate(): true | string;
  serialize(): string;
}

export function disjointValueParam(
  description = "A member of the forest. JSON is parsed, so 7 is a number and ana is a string.",
): ParamDescriptor {
  return { name: "value", type: "E", required: true, kind: "value", placeholder: "ana", description };
}

/** makeSet / find / union / connected / sizeOf / values / groups / clear / validate / serialize. */
export function disjointMethods<E>(): readonly MethodDescriptor<DisjointSurface<E>>[] {
  return [
    {
      name: "makeSet",
      signature: "makeSet(value: E): void",
      doc: "Add a value as a new singleton set; a no-op when it is already present.",
      params: [disjointValueParam("Value to insert as its own set.")],
      invoke: (forest, args) => forest.makeSet(arg<E>(args, 0, "value")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "find",
      signature: "find(value: E): E",
      doc: "Return the representative (root) of the value's set.",
      params: [disjointValueParam("Value to resolve to its root.")],
      invoke: (forest, args) => forest.find(arg<E>(args, 0, "value")),
    },
    {
      name: "union",
      signature: "union(a: E, b: E): boolean",
      doc: "Join the two values' sets; false when they were already connected.",
      params: [
        disjointValueParam("First value."),
        { name: "b", type: "E", required: true, kind: "value", placeholder: "bea", description: "Second value." },
      ],
      invoke: (forest, args) => forest.union(arg<E>(args, 0, "a"), arg<E>(args, 1, "b")),
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "connected",
      signature: "connected(a: E, b: E): boolean",
      doc: "True when both values belong to the same set.",
      params: [
        disjointValueParam("First value."),
        { name: "b", type: "E", required: true, kind: "value", placeholder: "bea", description: "Second value." },
      ],
      invoke: (forest, args) => forest.connected(arg<E>(args, 0, "a"), arg<E>(args, 1, "b")),
      resultKind: "boolean",
    },
    {
      name: "sizeOf",
      signature: "sizeOf(value: E): number",
      doc: "Number of members in the value's set.",
      params: [disjointValueParam("Value whose set size to report.")],
      invoke: (forest, args) => forest.sizeOf(arg<E>(args, 0, "value")),
      resultKind: "number",
    },
    {
      name: "values",
      signature: "values(): IterableIterator<E>",
      doc: "Live iterator over every value in insertion order (NOT a snapshot).",
      invoke: (forest) => forest.values(),
      resultKind: "iterator",
      note: "This is the backing map's own iterator, not a snapshot: mutating the forest while iterating is visible.",
    },
    {
      name: "groups",
      signature: "groups(): E[][]",
      doc: "Every set as a fresh array of its members.",
      invoke: (forest) => forest.groups(),
      resultKind: "list",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every value and reset the set count.",
      invoke: (forest) => forest.clear(),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Walk every parent chain and check the forest invariants.",
      invoke: (forest) => forest.validate(),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "JSON record of the groups.",
      invoke: (forest) => forest.serialize(),
      resultKind: "string",
    },
  ];
}

/* -------------------------------------------------------------------------- */
/* Read-only forest view                                                       */
/* -------------------------------------------------------------------------- */

export interface ForestNode {
  /** Display label of the value. */
  label: string;
  /** Display label of the parent (itself for a root). */
  parent: string;
  rank?: number;
  size?: number;
  isRoot: boolean;
  /** Distance from the root, 0 for roots. */
  depth: number;
}

export interface ForestView {
  nodes: ForestNode[];
  roots: ForestNode[];
  height: number;
  /** "rank" (UnionFind), "size" (Weighted/QuickUnion), "id" (QuickFind's flat labels). */
  kind: "rank" | "size" | "id";
}

function asMap(value: unknown): Map<unknown, unknown> | null {
  return value instanceof Map ? (value as Map<unknown, unknown>) : null;
}

/**
 * Read the forest state without calling find(), because UnionFind.find() compresses paths — a
 * "query" that would change the very picture being drawn. Falls back to null when the instance's
 * internals are not the expected shape.
 */
export function readForest(instance: object): ForestView | null {
  const record = instance as Record<string, unknown>;
  const nodesMap = asMap(record._nodes);
  const parentMap = asMap(record._parent);
  const sizesMap = asMap(record._sizes);
  const source = nodesMap ?? parentMap;
  if (source === null) return null;

  interface Raw {
    label: string;
    parent: string;
    rank?: number;
    size?: number;
  }
  const raw = new Map<string, Raw>();
  const labelOfValue = new Map<unknown, string>();
  for (const [value, data] of source) {
    const label = String(labelOf(value));
    labelOfValue.set(value, label);
    if (nodesMap !== null) {
      const node = data as { parent: unknown; rank?: number; size?: number };
      raw.set(label, {
        label,
        parent: String(labelOf(node.parent)),
        rank: node.rank,
        size: node.size,
      });
    } else {
      raw.set(label, {
        label,
        parent: String(labelOf(data)),
        size: sizesMap === null ? undefined : (sizesMap.get(value) as number | undefined),
      });
    }
  }

  // Depth by walking parent links, guarding against a malformed cycle.
  const depth = new Map<string, number>();
  const walk = (label: string, seen: Set<string>): number => {
    const cached = depth.get(label);
    if (cached !== undefined) return cached;
    const node = raw.get(label);
    if (node === undefined) return 0;
    if (node.parent === label || seen.has(label)) {
      depth.set(label, 0);
      return 0;
    }
    seen.add(label);
    const value = walk(node.parent, seen) + 1;
    depth.set(label, value);
    return value;
  };

  const nodes: ForestNode[] = [];
  let height = 0;
  for (const node of raw.values()) {
    const d = walk(node.label, new Set());
    height = Math.max(height, d);
    nodes.push({
      label: node.label,
      parent: node.parent,
      rank: node.rank,
      size: node.size,
      isRoot: node.parent === node.label,
      depth: d,
    });
  }

  // Size for the no-_sizes case: count descendants.
  if (sizesMap === null && parentMap !== null) {
    const children = new Map<string, string[]>();
    for (const node of nodes) {
      if (node.isRoot) continue;
      const list = children.get(node.parent) ?? [];
      list.push(node.label);
      children.set(node.parent, list);
    }
    const countDescendants = (label: string): number => {
      let total = 0;
      for (const child of children.get(label) ?? []) total += 1 + countDescendants(child);
      return total;
    };
    for (const node of nodes) {
      if (node.isRoot) node.size = 1 + countDescendants(node.label);
    }
  }

  const kind: ForestView["kind"] = nodesMap !== null ? "rank" : "size";
  return { nodes, roots: nodes.filter((node) => node.isRoot), height, kind };
}

/** The parent chain of one value, root last: what find() walks. */
export function findPath(view: ForestView, label: string): string[] {
  const byLabel = new Map(view.nodes.map((node) => [node.label, node]));
  const path: string[] = [];
  let current = byLabel.get(label);
  let guard = 0;
  while (current !== undefined && guard <= view.nodes.length) {
    path.push(current.label);
    if (current.isRoot) break;
    current = byLabel.get(current.parent);
    guard += 1;
  }
  return path;
}

/* -------------------------------------------------------------------------- */
/* Forest drawing                                                             */
/* -------------------------------------------------------------------------- */

const TOP_INSET = 14;
const NODE_W = 52;
const NODE_H = 26;
const GAP_X = 14;
const LEVEL_H = 66;
const PAD = 18;

interface Placed {
  node: ForestNode;
  x: number;
  y: number;
}

/** Tidy layered layout: leaves take consecutive x slots, parents centre over their children. */
function layoutForest(view: ForestView): { placed: Placed[]; width: number; height: number } {
  const children = new Map<string, ForestNode[]>();
  for (const node of view.nodes) {
    if (node.isRoot) continue;
    const list = children.get(node.parent) ?? [];
    list.push(node);
    children.set(node.parent, list);
  }
  const placed: Placed[] = [];
  let cursor = 0;
  const place = (node: ForestNode, seen: Set<string>): number => {
    if (seen.has(node.label)) return cursor * (NODE_W + GAP_X);
    seen.add(node.label);
    const kids = children.get(node.label) ?? [];
    let center: number;
    if (kids.length === 0) {
      center = cursor * (NODE_W + GAP_X);
      cursor += 1;
    } else {
      const centers = kids.map((child) => place(child, seen));
      center = (Math.min(...centers) + Math.max(...centers)) / 2;
    }
    placed.push({ node, x: center, y: node.depth * LEVEL_H });
    return center;
  };
  for (const root of view.roots) {
    place(root, new Set());
  }
  const columns = Math.max(1, cursor);
  return {
    placed,
    width: PAD * 2 + columns * (NODE_W + GAP_X),
    height: PAD * 2 + (view.height + 1) * LEVEL_H,
  };
}

export interface ForestRenderOptions {
  caption?: string;
  /** Labels on the last find path; drawn hot. */
  highlight?: readonly string[];
  /** Show rank (union by rank) or size (union by size) under each root. */
  rootBadge?: "rank" | "size";
}

export function renderForest(
  host: HTMLElement,
  view: ForestView,
  options: ForestRenderOptions = {},
): void {
  if (view.nodes.length === 0) {
    host.replaceChildren(htmlEl("div", { className: "viz-empty" }, [htmlEl("span", { text: "empty forest" })]));
    return;
  }
  const layout = layoutForest(view);
  const width = Math.max(hostWidth(host), layout.width);
  const height = layout.height;
  const svg = svgRoot(host, width, height, { minWidth: layout.width > hostWidth(host) ? layout.width : undefined });
  if (options.caption !== undefined) {
    // The host persists across renders: drop last pass's caption so they cannot accumulate.
    for (const child of [...host.children]) {
      if (child.classList?.contains("viz-caption")) child.remove();
    }
    host.prepend(htmlEl("div", { className: "viz-caption", text: options.caption }));
  }
  const arrow = arrowMarker(svg, theme.accentLine);
  const highlight = new Set(options.highlight ?? []);
  const byLabel = new Map(layout.placed.map((item) => [item.node.label, item]));

  // Edges first, so nodes sit on top.
  for (const item of layout.placed) {
    if (item.node.isRoot) continue;
    const parent = byLabel.get(item.node.parent);
    if (parent === undefined) continue;
    const x1 = item.x + NODE_W / 2;
    const y1 = item.y + TOP_INSET;
    const x2 = parent.x + NODE_W / 2;
    const y2 = parent.y + TOP_INSET + NODE_H;
    const midY = (y1 + y2) / 2;
    const hot = highlight.has(item.node.label) && highlight.has(item.node.parent);
    svg.append(
      svgEl("path", {
        d: `M ${x1} ${y1} C ${x1} ${midY}, ${x2} ${midY}, ${x2} ${y2}`,
        fill: "none",
        stroke: hot ? theme.hot : theme.edge,
        "stroke-width": hot ? 2 : 1.4,
        "marker-end": `url(#${arrow})`,
      }),
    );
  }

  for (const item of layout.placed) {
    const { node, x, y } = item;
    const isHot = highlight.has(node.label);
    const colors = toneColors(node.isRoot ? "good" : isHot ? "hot" : "normal");
    const group = svgEl("g", { class: "viz-node" });
    group.append(
      svgEl("rect", {
        x,
        y: y + TOP_INSET,
        width: NODE_W,
        height: NODE_H,
        rx: 8,
        fill: isHot ? theme.hotSoft : colors.fill,
        stroke: isHot ? theme.hot : colors.stroke,
        "stroke-width": node.isRoot ? 2 : 1.4,
      }),
    );
    group.append(
      svgEl("title", {}, [
        `${node.label} → parent ${node.parent}${node.isRoot ? ` · root${node.rank === undefined ? "" : ` · rank ${node.rank}`}${node.size === undefined ? "" : ` · size ${node.size}`}` : ""}`,
      ]),
    );
    group.append(
      svgEl(
        "text",
        {
          x: x + NODE_W / 2,
          y: y + TOP_INSET + NODE_H / 2 + 1,
          "text-anchor": "middle",
          "dominant-baseline": "middle",
          fill: colors.text,
          "font-family": theme.mono,
          "font-size": 11,
          "font-weight": 600,
        },
        [truncate(node.label, 8)],
      ),
    );
    if (node.isRoot) {
      const badge =
        options.rootBadge === "rank"
          ? `rank ${node.rank ?? 0}`
          : options.rootBadge === "size"
            ? `n=${node.size ?? 1}`
            : "";
      if (badge !== "") {
        group.append(
          svgEl(
            "text",
            {
              x: x + NODE_W / 2,
              y: y + TOP_INSET + NODE_H + 12,
              "text-anchor": "middle",
              fill: theme.muted,
              "font-family": theme.mono,
              "font-size": 9,
            },
            [badge],
          ),
        );
      }
    }
    svg.append(group);
  }
  svg.append(
    svgEl(
      "text",
      {
        x: PAD,
        y: height - 6,
        fill: theme.faint,
        "font-family": theme.mono,
        "font-size": 9,
      },
      [`${view.nodes.length} node(s) · ${view.roots.length} root(s) · height ${view.height} · arrows point at the parent`],
    ),
  );
}

