/**
 * Shared helpers for the W3 heap adapters.
 *
 * This file holds no structure definitions: `demo/src/structures/index.ts` only reads the
 * group indexes, so nothing here is registered as a structure. It exists to keep the
 * sixteen adapter files readable and to put the one place that composes several viz
 * primitives (tree + bars + wheel + handle table) in a single spot.
 */
import type { ParamDescriptor, SnapshotField } from "../../registry/types.ts";
import type { BarSpec, TreeNodeSpec } from "../../viz/index.ts";
import { htmlEl, labelOf, theme, toneColors } from "../../viz/index.ts";

/**
 * One deterministic seed for every numeric heap in the module: ten distinct integers whose
 * heap shape is legible in the viewport (binary height 3, common leftist rank 3, and a
 * two-tree binomial forest). Duplicates are added by hand where they teach something.
 */
export const SEED_VALUES: readonly number[] = [55, 11, 42, 3, 29, 63, 8, 17, 71, 24];

/* -------------------------------------------------------------------------- */
/* Parameters                                                                  */
/* -------------------------------------------------------------------------- */

export const valueParam: ParamDescriptor = {
  name: "value",
  type: "T",
  required: true,
  kind: "value",
  placeholder: "42, \"text\", true",
  description:
    "Element to insert. JSON is parsed (numbers, booleans, null, arrays); plain text stays a string. undefined is rejected by the library.",
};

export const mergeValuesParam: ParamDescriptor = {
  name: "values",
  type: "T[]",
  required: true,
  kind: "json",
  placeholder: "[1, 2, 3]",
  description:
    "Values for a disposable heap of the same class that is built and then merged in. merge() consumes its operand, so the demo never lets you merge a live instance.",
};

export const compareParam: ParamDescriptor = {
  name: "compare",
  type: "(a, b) => number",
  required: false,
  kind: "enum",
  default: "default",
  choices: [
    { label: "default (library order)", value: "default" },
    { label: "numeric ascending (min-heap)", value: "numeric" },
    { label: "numeric descending (max-heap)", value: "desc" },
    { label: "string length", value: "length" },
  ],
  description:
    "Comparator for a heap rebuilt by deserialize(). The seeded live instance always uses the library default comparator.",
  parse: (raw) => {
    switch (raw) {
      case "numeric":
        return (a: unknown, b: unknown) => Number(a) - Number(b);
      case "desc":
        return (a: unknown, b: unknown) => Number(b) - Number(a);
      case "length":
        return (a: unknown, b: unknown) => String(a).length - String(b).length;
      default:
        return undefined;
    }
  },
};

export const numberParam = (
  name: string,
  description: string,
  options: { required?: boolean; integer?: boolean; placeholder?: string; value?: string } = {},
): ParamDescriptor => ({
  name,
  type: options.integer === false ? "number" : "integer",
  required: options.required ?? true,
  kind: options.integer === false ? "number" : "integer",
  default: options.value,
  placeholder: options.placeholder ?? (options.required === false ? "(optional)" : "0"),
  description,
});

/* -------------------------------------------------------------------------- */
/* Value helpers                                                               */
/* -------------------------------------------------------------------------- */

/** Numeric reading of a value, or NaN. Used only to decide whether bars are honest. */
export function numeric(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) ? value : Number.NaN;
}

/** True when every value can be drawn as a bar without inventing a number. */
export function allNumeric(values: readonly unknown[]): boolean {
  return values.length > 0 && values.every((value) => Number.isFinite(numeric(value)));
}

/** Bars for a value list; every bar keeps the slot index as its label. */
export function barsFor(
  values: readonly unknown[],
  options: { highlight?: number; tone?: BarSpec["tone"] } = {},
): BarSpec[] {
  return values.map((value, index) => ({
    value: numeric(value),
    label: String(index),
    tone: index === options.highlight ? "hot" : (options.tone ?? "normal"),
    caption: `slot ${index}: ${labelOf(value)}`,
  }));
}

/** A short "value at root" row that tolerates an empty heap. */
export function peekField(label: string, value: unknown): SnapshotField {
  return { label, value: value === undefined ? "— (empty)" : labelOf(value) };
}

/* -------------------------------------------------------------------------- */
/* Layout: several primitives in one visualization panel                       */
/* -------------------------------------------------------------------------- */

export interface VizSection {
  title: string;
  /** Optional one-line explanation printed under the section title. */
  hint?: string;
  draw: (host: HTMLElement) => void;
}

/**
 * Draw several renderer outputs side by side (wrapping on narrow screens). Each renderer
 * owns its own child host, so `renderTree` and `renderBars` never fight over the same node.
 * The shell calls `render` after every operation, so this replaces the whole panel each time.
 */
export function renderSections(host: HTMLElement, sections: readonly VizSection[]): void {
  const root = htmlEl("div", {
    attrs: {
      style:
        "display:flex;flex-wrap:wrap;gap:16px;align-items:flex-start;width:100%;",
    },
  });
  for (const section of sections) {
    const wrapper = htmlEl("div", {
      attrs: {
        style:
          "flex:1 1 280px;min-width:240px;max-width:100%;border:1px solid rgba(255,255,255,0.06);border-radius:10px;padding:8px 10px 10px;",
      },
    });
    wrapper.append(htmlEl("div", { className: "viz-caption", text: section.title }));
    if (section.hint) {
      wrapper.append(
        htmlEl("div", {
          className: "viz-note",
          text: section.hint,
          attrs: { style: "margin:2px 0 6px;font-size:11px;opacity:0.8" },
        }),
      );
    }
    const body = htmlEl("div", { attrs: { style: "width:100%" } });
    wrapper.append(body);
    try {
      section.draw(body);
    } catch (error) {
      body.append(
        htmlEl("div", {
          className: "viz-error",
          text: `renderer error — ${error instanceof Error ? error.message : String(error)}`,
        }),
      );
    }
    root.append(wrapper);
  }
  host.replaceChildren(root);
  host.classList.add("viz-host-scroll");
}

/* -------------------------------------------------------------------------- */
/* d-ary layout (treeFromHeapArray assumes arity 2, so this one is local)      */
/* -------------------------------------------------------------------------- */

/**
 * Rebuild the real shape of an array-backed d-ary heap: slot `i` owns slots
 * `i*arity+1 … i*arity+arity`. Exact for DaryHeap, whose `toArray()` is level order.
 */
export function treeFromDaryArray(
  values: readonly unknown[],
  arity: number,
  options: { maxNodes?: number; highlight?: number } = {},
): TreeNodeSpec | null {
  if (values.length === 0) return null;
  const maxNodes = options.maxNodes ?? 160;
  let count = 0;
  const nodeAt = (index: number): TreeNodeSpec | null => {
    if (index >= values.length || count >= maxNodes) return null;
    count += 1;
    const children: TreeNodeSpec[] = [];
    for (let offset = 1; offset <= arity; offset++) {
      const child = nodeAt(index * arity + offset);
      if (child) children.push(child);
    }
    return {
      key: `d${index}`,
      label: labelOf(values[index]),
      children,
      badge: `[${index}]`,
      highlight: index === options.highlight,
    };
  };
  return nodeAt(0);
}

/**
 * A synthetic forest root for structures that hold several trees (binomial forest,
 * Fibonacci root list). The synthetic node is clearly labelled and dimmed: it is a
 * grouping device, not a stored element.
 */
export function forestSpec(
  label: string,
  trees: readonly TreeNodeSpec[],
): TreeNodeSpec | null {
  if (trees.length === 0) return null;
  return { key: "forest", label, children: trees, tone: "dim", badge: "list" };
}

/* -------------------------------------------------------------------------- */
/* Circular bucket wheel (CalendarQueue) and leveled wheel (TimingWheel)       */
/* -------------------------------------------------------------------------- */

function pointOnCircle(cx: number, cy: number, radius: number, angle: number): string {
  return `${(cx + radius * Math.cos(angle)).toFixed(2)},${(cy + radius * Math.sin(angle)).toFixed(2)}`;
}

function ringSegment(
  cx: number,
  cy: number,
  outer: number,
  inner: number,
  from: number,
  to: number,
): string {
  const large = to - from > Math.PI ? 1 : 0;
  return [
    `M ${pointOnCircle(cx, cy, outer, from)}`,
    `A ${outer} ${outer} 0 ${large} 1 ${pointOnCircle(cx, cy, outer, to)}`,
    `L ${pointOnCircle(cx, cy, inner, to)}`,
    `A ${inner} ${inner} 0 ${large} 0 ${pointOnCircle(cx, cy, inner, from)}`,
    "Z",
  ].join(" ");
}

export interface WheelOptions {
  /** Number of slots/buckets in the ring. */
  slots: number;
  /** Slot that the current time maps to, or null when unknown. */
  activeSlot: number | null;
  /** Event count per slot, indexed by slot number. */
  counts: readonly number[];
  /** Label drawn inside a slot; defaults to the slot index. */
  labelOfSlot?: (slot: number) => string;
  /** Centre caption lines (for example the current time and mapping). */
  center?: readonly string[];
  /** Optional per-slot subtitle drawn outside the ring (for example "day 3"). */
  captionOfSlot?: (slot: number) => string | undefined;
}

/**
 * The calendar wheel: one ring segment per bucket, sized so the drawing stays legible at
 * 8–64 slots. Filled segments hold pending events; the active segment is the one the
 * current time maps to. Pure presentation — the numbers come from the adapter.
 */
export function renderWheel(host: HTMLElement, options: WheelOptions): void {
  const slots = Math.max(1, options.slots);
  const size = 340;
  const cx = size / 2;
  const cy = size / 2;
  const outer = 150;
  const inner = 96;
  const namespace = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(namespace, "svg");
  svg.setAttribute("viewBox", `0 0 ${size} ${size}`);
  svg.setAttribute("width", "100%");
  svg.setAttribute("height", String(size));
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `bucket wheel with ${slots} slots`);
  svg.setAttribute("style", "max-width:340px;display:block;margin:0 auto");

  const step = (Math.PI * 2) / slots;
  const start = -Math.PI / 2;

  for (let slot = 0; slot < slots; slot++) {
    const from = start + slot * step;
    const to = from + step;
    const count = options.counts[slot] ?? 0;
    const active = slot === options.activeSlot;
    const path = document.createElementNS(namespace, "path");
    path.setAttribute("d", ringSegment(cx, cy, outer, inner, from + 0.008, to - 0.008));
    const tone = toneColors(active ? "hot" : count > 0 ? "good" : "normal");
    path.setAttribute("fill", count > 0 ? tone.fill : "rgba(255,255,255,0.02)");
    path.setAttribute("stroke", active ? theme.hot : count > 0 ? theme.good : theme.line);
    path.setAttribute("stroke-width", active ? "2" : "1");
    path.setAttribute("opacity", count > 0 || active ? "1" : "0.65");
    svg.append(path);

    const mid = from + step / 2;
    const text = document.createElementNS(namespace, "text");
    text.setAttribute("x", String(cx + Math.cos(mid) * ((outer + inner) / 2)));
    text.setAttribute("y", String(cy + Math.sin(mid) * ((outer + inner) / 2)));
    text.setAttribute("text-anchor", "middle");
    text.setAttribute("dominant-baseline", "middle");
    text.setAttribute("fill", count > 0 ? theme.text : theme.muted);
    text.setAttribute("font-family", theme.mono);
    text.setAttribute("font-size", slots > 16 ? "9" : "10");
    text.textContent =
      count > 0
        ? `${options.labelOfSlot?.(slot) ?? slot}·${count}`
        : (options.labelOfSlot?.(slot) ?? String(slot));
    svg.append(text);

    const caption = options.captionOfSlot?.(slot);
    if (caption && slots <= 16) {
      const outerText = document.createElementNS(namespace, "text");
      outerText.setAttribute("x", String(cx + Math.cos(mid) * (outer + 13)));
      outerText.setAttribute("y", String(cy + Math.sin(mid) * (outer + 13)));
      outerText.setAttribute("text-anchor", "middle");
      outerText.setAttribute("dominant-baseline", "middle");
      outerText.setAttribute("fill", theme.faint);
      outerText.setAttribute("font-family", theme.mono);
      outerText.setAttribute("font-size", "8");
      outerText.textContent = caption;
      svg.append(outerText);
    }
  }

  (options.center ?? []).forEach((line, index) => {
    const text = document.createElementNS(namespace, "text");
    text.setAttribute("x", String(cx));
    text.setAttribute("y", String(cy + index * 15 - ((options.center?.length ?? 1) - 1) * 7));
    text.setAttribute("text-anchor", "middle");
    text.setAttribute("dominant-baseline", "middle");
    text.setAttribute("fill", index === 0 ? theme.text : theme.muted);
    text.setAttribute("font-family", theme.mono);
    text.setAttribute("font-size", index === 0 ? "13" : "10");
    text.textContent = line;
    svg.append(text);
  });

  const wrapper = htmlEl("div", { attrs: { style: "width:100%" } });
  wrapper.append(svg);
  host.replaceChildren(wrapper);
  host.classList.add("viz-host-scroll");
}

/* -------------------------------------------------------------------------- */
/* Guarded read-only peek at internal links                                    */
/* -------------------------------------------------------------------------- */

/**
 * The heap classes keep their nodes in ordinary (TypeScript-)private fields, so a demo can
 * read the real tree without mutating anything: `private` is erased at runtime. Some heaps
 * (binomial forest, pairing/Fibonacci children, leftist/skew roots) have no public node
 * accessor at all, and drawing a *reconstructed* shape instead would misrepresent exactly the
 * property those structures teach. Every adapter that uses this helper labels the view and
 * falls back to an honest ordered reconstruction when the field is absent.
 *
 * Defensive by construction: an absent field, a getter that throws, or a shape change
 * returns null, and the caller must handle null.
 */
export function readInternal<T>(instance: object, key: string): T | null {
  try {
    const value = (instance as Record<string, unknown>)[key];
    return value === undefined || value === null ? null : (value as T);
  } catch {
    return null;
  }
}

export interface WheelRing {
  /** Event count per slot, indexed by slot number. */
  counts: readonly number[];
  /** Slot that the current position maps to, or null. */
  activeSlot: number | null;
}

export interface LeveledWheelOptions {
  slots: number;
  /** Rings from innermost (level 0) to outermost. */
  rings: readonly WheelRing[];
  center?: readonly string[];
  /** Legend lines printed under the drawing (e.g. "inner = L0, 1 tick per slot"). */
  legend?: readonly string[];
}

/**
 * Concentric leveled wheel for TimingWheel: one ring per level, innermost = level 0. Segment
 * fill encodes the number of events in that slot; the active slot of each level is outlined.
 * The geometry is derived from the adapter's data — this function invents nothing.
 */
export function renderLeveledWheel(host: HTMLElement, options: LeveledWheelOptions): void {
  const slots = Math.max(2, options.slots);
  const rings = options.rings.length === 0 ? [{ counts: [], activeSlot: null }] : options.rings;
  const size = 380;
  const cx = size / 2;
  const cy = size / 2;
  const outerMax = 172;
  const innerMin = 34;
  const thickness = (outerMax - innerMin) / rings.length;
  const namespace = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(namespace, "svg");
  svg.setAttribute("viewBox", `0 0 ${size} ${size}`);
  svg.setAttribute("width", "100%");
  svg.setAttribute("height", String(size));
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `timing wheel with ${rings.length} levels and ${slots} slots`);
  svg.setAttribute("style", "max-width:380px;display:block;margin:0 auto");

  const step = (Math.PI * 2) / slots;
  const start = -Math.PI / 2;

  rings.forEach((ring, ringIndex) => {
    const inner = innerMin + ringIndex * thickness;
    const outer = inner + thickness - 3;
    for (let slot = 0; slot < slots; slot += 1) {
      const from = start + slot * step;
      const to = from + step;
      const count = ring.counts[slot] ?? 0;
      const active = slot === ring.activeSlot;
      const path = document.createElementNS(namespace, "path");
      path.setAttribute("d", ringSegment(cx, cy, outer, inner, from + 0.01, to - 0.01));
      const tone = toneColors(active ? "hot" : count > 0 ? "good" : "normal");
      path.setAttribute("fill", count > 0 ? tone.fill : "rgba(255,255,255,0.02)");
      path.setAttribute("stroke", active ? theme.hot : count > 0 ? theme.good : theme.line);
      path.setAttribute("stroke-width", active ? "2" : "1");
      path.setAttribute("opacity", count > 0 || active ? "1" : "0.55");
      svg.append(path);

      if (count > 0 && thickness > 16) {
        const mid = from + step / 2;
        const text = document.createElementNS(namespace, "text");
        text.setAttribute("x", String(cx + Math.cos(mid) * ((outer + inner) / 2)));
        text.setAttribute("y", String(cy + Math.sin(mid) * ((outer + inner) / 2)));
        text.setAttribute("text-anchor", "middle");
        text.setAttribute("dominant-baseline", "middle");
        text.setAttribute("fill", theme.text);
        text.setAttribute("font-family", theme.mono);
        text.setAttribute("font-size", "9");
        text.textContent = String(count);
        svg.append(text);
      }
    }
  });

  if (slots <= 16) {
    for (let slot = 0; slot < slots; slot += 1) {
      const mid = start + (slot + 0.5) * step;
      const label = document.createElementNS(namespace, "text");
      label.setAttribute("x", String(cx + Math.cos(mid) * (outerMax + 9)));
      label.setAttribute("y", String(cy + Math.sin(mid) * (outerMax + 9)));
      label.setAttribute("text-anchor", "middle");
      label.setAttribute("dominant-baseline", "middle");
      label.setAttribute("fill", theme.faint);
      label.setAttribute("font-family", theme.mono);
      label.setAttribute("font-size", "9");
      label.textContent = `s${slot}`;
      svg.append(label);
    }
  }

  (options.center ?? []).forEach((line, index) => {
    const text = document.createElementNS(namespace, "text");
    text.setAttribute("x", String(cx));
    text.setAttribute("y", String(cy + index * 14 - ((options.center?.length ?? 1) - 1) * 7));
    text.setAttribute("text-anchor", "middle");
    text.setAttribute("dominant-baseline", "middle");
    text.setAttribute("fill", index === 0 ? theme.text : theme.muted);
    text.setAttribute("font-family", theme.mono);
    text.setAttribute("font-size", index === 0 ? "12" : "10");
    text.textContent = line;
    svg.append(text);
  });

  const wrapper = htmlEl("div", { attrs: { style: "width:100%" } });
  wrapper.append(svg);
  if (options.legend) {
    wrapper.append(
      htmlEl("div", {
        className: "viz-caption",
        text: options.legend.join("  ·  "),
        attrs: { style: "text-align:center;margin-top:2px" },
      }),
    );
  }
  host.replaceChildren(wrapper);
  host.classList.add("viz-host-scroll");
}
