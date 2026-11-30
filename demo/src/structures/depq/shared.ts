/**
 * Shared adapter plumbing for the seven double-ended priority queues.
 *
 * Everything here is presentation glue: parameter descriptors, the method table that the
 * `Depq<T>` interface shares across all seven classes, honest tree builders (a DEPQ array is
 * level order, so index arithmetic recovers the real shape), and a small composition helper so
 * one page can stack two or three of the shared renderers without fighting their `replaceChildren`.
 */
import type { Depq } from "@ds/depq/index.ts";
import { arg } from "../../registry/types.ts";
import type {
  MethodDescriptor,
  ParamDescriptor,
  StaticMethodDescriptor,
} from "../../registry/types.ts";
import {
  hostWidth,
  htmlEl,
  labelOf,
  renderBars,
  renderLegend,
  renderText,
  renderTree,
  treeFromOrdered,
} from "../../viz/index.ts";
import type {
  BarSpec,
  LegendItem,
  SequenceCell,
  TreeNodeSpec,
  TreeRenderOptions,
} from "../../viz/index.ts";
import { theme } from "../../viz/index.ts";

/* -------------------------------------------------------------------------- */
/* Seeded instance                                                             */
/* -------------------------------------------------------------------------- */

/** All seven adapters use the interface type, so the shared method table applies verbatim. */
export type DepqInstance = Depq<unknown>;

/**
 * Eleven distinct values, deliberately shuffled, so every DEPQ page shows the same legible
 * starting state and the min/max levels are visible at a glance.
 */
export const SEED_VALUES: readonly number[] = [42, 17, 88, 5, 63, 29, 74, 11, 96, 38, 51];

export const SEED_SUMMARY =
  "Seeded with 11 distinct values pushed in order — 42, 17, 88, 5, 63, 29, 74, 11, 96, 38, 51 — so peekMin is 5 and peekMax is 96.";

/** Display helper that distinguishes "absent" from a falsy element. */
export function show(value: unknown): string {
  return value === undefined ? "— (empty)" : labelOf(value);
}

/* -------------------------------------------------------------------------- */
/* Parameters                                                                  */
/* -------------------------------------------------------------------------- */

export const valueParam: ParamDescriptor = {
  name: "value",
  type: "T",
  required: true,
  kind: "value",
  placeholder: "42",
  description:
    "Element to insert. JSON is parsed (numbers, booleans, strings, arrays); plain text stays a string, and undefined is rejected.",
};

const valuesParam: ParamDescriptor = {
  name: "values",
  type: "Iterable<T>",
  required: true,
  kind: "json",
  placeholder: "[7, 3, 9, 1]",
  description:
    "JSON array of elements. build() validates every value before it replaces the contents, so a bad value leaves the queue untouched.",
};

/* -------------------------------------------------------------------------- */
/* Instance methods shared by every Depq                                       */
/* -------------------------------------------------------------------------- */

/**
 * One descriptor per public instance method of the `Depq<T>` interface. Subclasses add nothing
 * to the interface, so all seven structures can share this table verbatim; only `build`'s cost
 * and the iteration order differ, and both are documented on the structure itself.
 */
export function depqMethods(): readonly MethodDescriptor<Depq<unknown>>[] {
  return [
    {
      name: "push",
      signature: "push(value: T): void",
      doc: "Insert a value and restore the double-ended heap invariant.",
      params: [valueParam],
      invoke: (queue, args) => queue.push(arg(args, 0, "value")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "popMin",
      signature: "popMin(): T | undefined",
      doc: "Remove and return the minimum element, or undefined when the queue is empty.",
      invoke: (queue) => queue.popMin(),
      mutates: true,
    },
    {
      name: "popMax",
      signature: "popMax(): T | undefined",
      doc: "Remove and return the maximum element, or undefined when the queue is empty.",
      invoke: (queue) => queue.popMax(),
      mutates: true,
    },
    {
      name: "peekMin",
      signature: "peekMin(): T | undefined",
      doc: "Return the minimum element without removing it.",
      invoke: (queue) => queue.peekMin(),
    },
    {
      name: "peekMax",
      signature: "peekMax(): T | undefined",
      doc: "Return the maximum element without removing it.",
      invoke: (queue) => queue.peekMax(),
    },
    {
      name: "getMin",
      signature: "getMin(): T | undefined",
      doc: "O(1) alias for peekMin().",
      invoke: (queue) => queue.getMin(),
    },
    {
      name: "getMax",
      signature: "getMax(): T | undefined",
      doc: "O(1) alias for peekMax().",
      invoke: (queue) => queue.getMax(),
    },
    {
      name: "build",
      signature: "build(values: Iterable<T>): void",
      doc: "Replace the contents with a bulk build; the cost depends on the implementation (Floyd heapify, repeated insertion or a sort).",
      params: [valuesParam],
      invoke: (queue, args) => queue.build(arg<unknown[]>(args, 0, "values")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "Return true when the queue holds no elements.",
      invoke: (queue) => queue.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Return a fresh array in this implementation's iteration order (heap order unless stated otherwise).",
      invoke: (queue) => queue.toArray(),
      resultKind: "list",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every element in O(1) and bump the modification counter.",
      invoke: (queue) => queue.clear(),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the internal invariants; returns true or a description of the first violation.",
      invoke: (queue) => queue.validate(),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Return a versioned JSON record that the matching static deserialize() can read back.",
      invoke: (queue) => queue.serialize(),
      resultKind: "string",
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Return a snapshot iterator in iteration order; mutating mid-iteration throws ConcurrentModificationError.",
      invoke: (queue) => queue[Symbol.iterator](),
      resultKind: "iterator",
      note: "Iterators are snapshots: mutating the queue before consuming this one throws ConcurrentModificationError.",
    },
  ];
}

/** The static deserialize() exposed by every DEPQ in this module. */
export function depqStatics(config: {
  typeName: string;
  label: string;
  deserialize: (json: unknown) => unknown;
}): readonly StaticMethodDescriptor[] {
  const { typeName, label, deserialize } = config;
  return [
    {
      name: "deserialize",
      signature: `static deserialize<T>(json: unknown): ${typeName}<T>`,
      doc: `Rebuild a ${label} from the versioned JSON record produced by serialize().`,
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: `{"type":"${typeName}","version":1,"values":[5,11,17,29,38]}`,
          description: `Serialized ${typeName} record (string or already-parsed object). The demo uses the default comparator.`,
        },
      ],
      invoke: (args) => deserialize(arg(args, 0, "json")),
      returnsInstance: true,
    },
  ];
}

/* -------------------------------------------------------------------------- */
/* Composing renderers on one page                                             */
/* -------------------------------------------------------------------------- */

/**
 * Renderers replace the content of the host they are given. To stack a tree, a strip and a table
 * on one page (and keep the tree's position cache alive across renders) each renderer gets a
 * persistent child container keyed by `data-viz-part`.
 */
export function vizParts(
  host: HTMLElement,
  names: readonly string[],
): Record<string, HTMLElement> {
  let wrapper = host.firstElementChild as HTMLElement | null;
  if (!wrapper || !wrapper.classList.contains("viz-compose")) {
    wrapper = htmlEl("div", {
      className: "viz-compose",
      attrs: { style: "display:grid;gap:12px" },
    });
    host.replaceChildren(wrapper);
  }
  const existing = new Map<string, HTMLElement>();
  for (const child of Array.from(wrapper.children)) {
    const key = child.getAttribute("data-viz-part");
    if (key) existing.set(key, child as HTMLElement);
    else child.remove();
  }
  const parts: Record<string, HTMLElement> = {};
  for (const name of names) {
    let part = existing.get(name);
    if (!part) {
      part = htmlEl("div", { attrs: { "data-viz-part": name } });
      wrapper.append(part);
    } else {
      existing.delete(name);
    }
    parts[name] = part;
  }
  for (const stale of existing.values()) stale.remove();
  return parts;
}

/** Clear the whole composed view (used for the honest empty state). */
export function clearParts(host: HTMLElement): void {
  host.replaceChildren();
  host.classList.remove("viz-host-scroll");
}

/** Set (or refresh) the small caption line at the top of a part. */
export function setCaption(container: HTMLElement, text: string): void {
  const first = container.firstElementChild;
  if (first && first.classList.contains("viz-caption")) {
    first.textContent = text;
    return;
  }
  container.prepend(htmlEl("div", { className: "viz-caption", text }));
}

/**
 * A persistent inner host for renderTree. Passing `caption` straight to renderTree duplicates the
 * caption on every re-render (its SVG reuse keeps the previously prepended caption), so the caption
 * lives beside this canvas instead.
 */
export function treeCanvas(container: HTMLElement): HTMLElement {
  for (const child of Array.from(container.children)) {
    if (child.classList.contains("viz-tree-canvas")) return child as HTMLElement;
  }
  const canvas = htmlEl("div", { className: "viz-tree-canvas" });
  container.append(canvas);
  return canvas;
}

/**
 * Draw a tree at its natural size. `renderTree` only scrolls a wide tree when its own minWidth
 * branch fires, and that branch compares against the viewBox width, so a tree wider than the panel
 * would silently render scaled-down (tiny labels). Setting the CSS width from the finished viewBox
 * pins it to 1:1 and lets the panel scroll; the measurement never feeds back into the layout.
 */
export function fitTreeToContent(canvas: HTMLElement): void {
  const svg = canvas.querySelector("svg.viz-svg") as SVGSVGElement | null;
  if (!svg) return;
  const box = (svg.getAttribute("viewBox") ?? "").split(/\s+/).map(Number);
  const width = box[2];
  if (!width || !Number.isFinite(width)) return;
  svg.style.width = `${width}px`;
  svg.style.maxWidth = "none";
  svg.style.minWidth = `${width}px`;
  svg.style.height = "auto";
}

/** Render a logical tree into its part, at natural size. */
export function drawTree(
  container: HTMLElement,
  host: HTMLElement,
  spec: TreeNodeSpec | null,
  options: TreeRenderOptions = {},
): void {
  const canvas = treeCanvas(container);
  renderTree(canvas, spec, { width: Math.max(520, hostWidth(host)), ...options });
  fitTreeToContent(canvas);
}

/** A persistent legend slot (renderLegend replaces the content of the host it is given). */
export function legendInto(container: HTMLElement, items: readonly LegendItem[]): void {
  let slot: HTMLElement | null = null;
  for (const child of Array.from(container.children)) {
    if (child.classList.contains("viz-legend-slot")) slot = child as HTMLElement;
  }
  if (!slot) {
    slot = htmlEl("div", { className: "viz-legend-slot" });
    container.append(slot);
  }
  renderLegend(slot, items);
}

/* -------------------------------------------------------------------------- */
/* Tree specs (exact for array-backed DEPQs)                                   */
/* -------------------------------------------------------------------------- */

export interface TreeSpecResult {
  spec: TreeNodeSpec | null;
  count: number;
  truncated: boolean;
}

export interface CompleteTreeOptions {
  /** Level-order labels; `null` marks an absent slot (only the virtual root of a deap/symmetric heap). */
  labels: readonly (string | null)[];
  badge?: (index: number) => string | undefined;
  tone?: (index: number) => TreeNodeSpec["tone"];
  highlight?: (index: number) => boolean;
  maxNodes?: number;
}

/**
 * A complete binary tree from a level-order label array. This is not a guess: every array-backed
 * DEPQ in the module stores node `i` at `2i + 1` / `2i + 2`, and `toArray()` returns that array, so
 * the shape recovered here is exactly the stored one.
 */
export function completeTreeSpec(options: CompleteTreeOptions): TreeSpecResult {
  const { labels } = options;
  const maxNodes = options.maxNodes ?? 120;
  let count = 0;
  let truncated = false;

  const nodeAt = (index: number): TreeNodeSpec | null => {
    if (index >= labels.length || labels[index] === null) return null;
    if (count >= maxNodes) {
      truncated = true;
      return null;
    }
    count += 1;
    const children: TreeNodeSpec[] = [];
    const left = nodeAt(index * 2 + 1);
    const right = nodeAt(index * 2 + 2);
    if (left) children.push(left);
    if (right) children.push(right);
    return {
      key: `t${index}`,
      label: labels[index] as string,
      children,
      badge: options.badge?.(index),
      tone: options.tone?.(index),
      highlight: options.highlight?.(index) ?? false,
    };
  };

  const spec = nodeAt(0);
  return { spec, count, truncated };
}

export interface HeapArrayOptions {
  values: readonly unknown[];
  /** Label the empty slot 0 of a 1-based array (deap / symmetric min-max heap). */
  virtualRootLabel?: string;
  label?: (value: unknown, index: number) => string;
  badge?: (index: number) => string | undefined;
  tone?: (index: number) => TreeNodeSpec["tone"];
  highlight?: (index: number) => boolean;
  maxNodes?: number;
}

/** `toArray()` of a heap-shaped DEPQ is level order, so this is the real tree. */
export function heapArraySpec(options: HeapArrayOptions): TreeSpecResult {
  const { values, virtualRootLabel } = options;
  const labels = values.map((value, index) => {
    if (index === 0 && virtualRootLabel !== undefined) return virtualRootLabel;
    return options.label ? options.label(value, index) : labelOf(value);
  });
  return completeTreeSpec({
    labels,
    badge: (index) =>
      index === 0 && virtualRootLabel !== undefined ? undefined : options.badge?.(index),
    tone: (index) =>
      index === 0 && virtualRootLabel !== undefined ? "dim" : options.tone?.(index),
    highlight: (index) => index > 0 && (options.highlight?.(index) ?? false),
    maxNodes: options.maxNodes,
  });
}

/** `31 - clz32(i + 1)`: the depth of index `i` in a 0-based complete binary tree. */
export function depthOf(index: number): number {
  return 31 - Math.clz32(index + 1);
}

/** Contrasts the two ends of a value profile without inventing anything. */
export function toneByLevel(index: number): TreeNodeSpec["tone"] {
  return depthOf(index) % 2 === 0 ? "good" : "hot";
}

/* -------------------------------------------------------------------------- */
/* Ordered-content views                                                       */
/* -------------------------------------------------------------------------- */

/** Mark the leftmost and rightmost leaves of an ordered (BST-shaped) spec as min / max. */
export function annotateExtremes(spec: TreeNodeSpec | null): TreeNodeSpec | null {
  if (!spec) return null;
  let left: TreeNodeSpec = spec;
  while (left.children && left.children.length > 0) left = left.children[0] as TreeNodeSpec;
  left.badge = "min";
  left.highlight = true;
  let right: TreeNodeSpec = spec;
  while (right.children && right.children.length > 0) {
    right = right.children[right.children.length - 1] as TreeNodeSpec;
  }
  right.badge = "max";
  right.highlight = true;
  return spec;
}

/**
 * HONEST LOGICAL VIEW for the DEPQs whose root is private (sorted array, AVL tree): a balanced BST
 * over the already-sorted contents. The shape is a valid tree over the content, not the real AVL
 * shape; callers say so in their note.
 */
export function orderedTreeSpec(values: readonly unknown[]): TreeSpecResult {
  const result = treeFromOrdered(values, { maxNodes: 120 });
  return { ...result, spec: annotateExtremes(result.spec) };
}

/** Ascending strip with min/max toned; callers add the peek pointers. */
export function ascendingCells(values: readonly unknown[]): SequenceCell[] {
  const last = values.length - 1;
  return values.map((value, index) => ({
    label: labelOf(value),
    sub: `i${index}`,
    tone: index === 0 ? "good" : index === last ? "hot" : "normal",
    title: index === 0 ? "peekMin()" : index === last ? "peekMax()" : undefined,
  }));
}

/* -------------------------------------------------------------------------- */
/* Bars                                                                        */
/* -------------------------------------------------------------------------- */

/**
 * Bars for an array of values, with a readable fallback when the contents are not numeric:
 * bars would otherwise plot NaN, which would be a lie about the data.
 */
export function renderValueBars(
  host: HTMLElement,
  values: readonly unknown[],
  options: {
    caption: string;
    tone?: (index: number) => BarSpec["tone"];
    label?: (index: number) => string;
    height?: number;
    maxBars?: number;
  },
): void {
  const numeric = values.every(
    (value) => typeof value === "number" && Number.isFinite(value),
  );
  if (!numeric) {
    renderText(
      host,
      "The bar view plots the backing array, so it needs numeric elements. The current contents include non-numeric values — use toArray() or the tree view above.",
      { caption: options.caption, tone: "muted" },
    );
    return;
  }
  const bars: BarSpec[] = values.map((value, index) => ({
    value: value as number,
    label: options.label?.(index) ?? String(index),
    tone: options.tone?.(index) ?? "normal",
    caption: `index ${index} → ${String(value)}`,
  }));
  renderBars(host, bars, {
    height: options.height ?? 150,
    caption: options.caption,
    maxBars: options.maxBars ?? 40,
  });
}

/** The deap's mirror rule: flip the bit just below the leading 1 of the 1-based position. */
export function mirrorPosition(position: number): number {
  const leading = 1 << (31 - Math.clz32(position));
  return position ^ (leading >> 1);
}

/** True for the left (min) subtree of a deap / symmetric min-max heap's position. */
export function isMinSidePosition(position: number): boolean {
  const leading = 1 << (31 - Math.clz32(position));
  return (position & (leading >> 1)) === 0;
}

/** Legend colors reused across the DEPQ pages. */
export const TONE_LEGEND = {
  min: theme.good,
  max: theme.hot,
  dim: theme.faint,
  accent: theme.accent,
} as const;
