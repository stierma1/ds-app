/** Small dependency-free DOM/SVG construction helpers shared by every renderer. */
import { theme } from "./theme.ts";

export const SVG_NS = "http://www.w3.org/2000/svg";

export type Attrs = Record<string, string | number | undefined | null>;
export type Child = Node | string;

/** Create an SVG element with attributes and children. */
export function svgEl<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Attrs = {},
  children: readonly Child[] = [],
): SVGElementTagNameMap[K] {
  const node = document.createElementNS(SVG_NS, tag);
  setAttrs(node, attrs);
  append(node, children);
  return node;
}

/** Create an HTML element with class/text/attributes. */
export function htmlEl<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  options: { className?: string; text?: string; attrs?: Attrs } = {},
  children: readonly Child[] = [],
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (options.className) node.className = options.className;
  if (options.text !== undefined) node.textContent = options.text;
  if (options.attrs) setAttrs(node, options.attrs);
  append(node, children);
  return node;
}

export function setAttrs(node: Element, attrs: Attrs): void {
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null) continue;
    node.setAttribute(key, String(value));
  }
}

function append(node: Element, children: readonly Child[]): void {
  for (const child of children) {
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
}

/** Remove everything inside `host`. */
export function clearHost(host: HTMLElement): void {
  host.replaceChildren();
}

let uidCounter = 0;

/** Unique-per-page id suffix, for SVG defs/markers/clip paths. */
export function uid(prefix = "viz"): string {
  uidCounter += 1;
  return `${prefix}-${uidCounter}`;
}

/** Usable width of a host, with a sane fallback for hidden/unmounted hosts. */
export function hostWidth(host: HTMLElement, fallback = 720): number {
  const width = host.clientWidth;
  return width > 80 ? width : fallback;
}

/** Create/replace the root SVG inside `host` and return it. */
export function svgRoot(
  host: HTMLElement,
  width: number,
  height: number,
  options: { minWidth?: number } = {},
): SVGSVGElement {
  // A new paint supersedes last pass's caption. Adapters that draw their own SVG (for example the
  // threaded-tree view) call svgRoot and then prepend a captionEl, so clearing here makes their
  // captions idempotent too without touching adapter code.
  clearOwnedCaptions(host);
  let svg = host.querySelector<SVGSVGElement>("svg.viz-svg");
  if (!svg) {
    svg = svgEl("svg", { class: "viz-svg", role: "img" });
    host.replaceChildren(svg);
  }
  svg.setAttribute("viewBox", `0 0 ${round(width)} ${round(height)}`);
  svg.setAttribute("width", "100%");
  svg.setAttribute("height", String(round(height)));
  svg.setAttribute("preserveAspectRatio", "xMidYMin meet");
  // `minWidth` asks for the drawing's natural CSS width. Callers pass it when the content is
  // wider than the container, together with a viewBox of that same natural width — so compare
  // against the viewBox (`>=`), not only for a *larger* value, or the request is silently dropped
  // and the drawing gets scaled down instead of letting the host scroll.
  if (options.minWidth !== undefined && options.minWidth > 0 && options.minWidth >= width) {
    svg.style.width = `${round(options.minWidth)}px`;
    svg.style.maxWidth = "none";
    svg.style.minWidth = `${round(options.minWidth)}px`;
    svg.style.height = "auto";
  } else {
    svg.style.width = "";
    svg.style.maxWidth = "";
    svg.style.minWidth = "";
    svg.style.height = "";
  }
  svg.replaceChildren();
  host.classList.add("viz-host-scroll");
  return svg;
}

export function round(value: number): number {
  return Math.round(value * 100) / 100;
}

export function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

/** Shorten text with an ellipsis so labels never overflow their node. */
export function truncate(text: string, max = 10): string {
  return text.length <= max ? text : `${text.slice(0, Math.max(1, max - 1))}…`;
}

/**
 * Text with a background-colored halo, so edge/weight labels stay readable when
 * they sit on top of lines.
 */
export function haloText(
  x: number,
  y: number,
  text: string,
  options: {
    size?: number;
    fill?: string;
    anchor?: "start" | "middle" | "end";
    mono?: boolean;
    weight?: number;
  } = {},
): SVGTextElement {
  return svgEl(
    "text",
    {
      x,
      y,
      fill: options.fill ?? theme.text,
      "font-size": options.size ?? 12,
      "font-family": options.mono ? theme.mono : theme.font,
      "font-weight": options.weight ?? 500,
      "text-anchor": options.anchor ?? "middle",
      "dominant-baseline": "middle",
      "paint-order": "stroke",
      stroke: theme.panel,
      "stroke-width": 4,
      "stroke-linejoin": "round",
    },
    [text],
  );
}

/** Add an arrowhead marker def to an SVG root and return the marker id. */
export function arrowMarker(svg: SVGSVGElement, color: string): string {
  const id = uid("arrow");
  const defs = svgEl("defs");
  const marker = svgEl(
    "marker",
    {
      id,
      markerWidth: 9,
      markerHeight: 9,
      refX: 8,
      refY: 4.5,
      orient: "auto",
      markerUnits: "userSpaceOnUse",
    },
    [svgEl("path", { d: "M0,0 L9,4.5 L0,9 z", fill: color })],
  );
  defs.append(marker);
  svg.prepend(defs);
  return id;
}

/** Empty-state placeholder consistent across renderers. */
export function renderEmpty(host: HTMLElement, message: string): void {
  clearHost(host);
  const box = htmlEl("div", { className: "viz-empty" }, [
    htmlEl("span", { className: "viz-empty-mark", text: "∅" }),
    htmlEl("span", { text: message }),
  ]);
  host.append(box);
}

/** Marker for caption nodes a shared renderer owns, so it can replace them instead of stacking. */
const CAPTION_OWNER = "data-viz-caption";

/** Remove the captions a renderer owns (created with captionEl/setCaption) from `host`'s top level. */
function clearOwnedCaptions(host: HTMLElement): void {
  for (const child of Array.from(host.children)) {
    if (child.classList.contains("viz-caption") && child.getAttribute(CAPTION_OWNER) === "1") {
      child.remove();
    }
  }
}

/** Caption line rendered above a drawing. Marked as owned, so a later paint can replace it. */
export function captionEl(text: string): HTMLElement {
  return htmlEl("div", {
    className: "viz-caption",
    text,
    attrs: { [CAPTION_OWNER]: "1" },
  });
}

/**
 * Set (or clear) the caption a shared renderer owns at the top of `host`.
 *
 * `host` survives across renders — the shell re-renders into the same element after every
 * operation — so a renderer that simply prepends would add one more caption per pass. Only
 * owned captions are removed, which keeps an unmarked `.viz-caption` (an adapter's own slot)
 * on the same host intact.
 */
export function setCaption(host: HTMLElement, text: string | undefined): void {
  clearOwnedCaptions(host);
  if (!text) return;
  host.prepend(captionEl(text));
}

/** Short display label for arbitrary values, used by every renderer. */
export function labelOf(value: unknown): string {
  if (value === null) return "null";
  if (value === undefined) return "undefined";
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean" || typeof value === "bigint") {
    return String(value);
  }
  if (value instanceof Date) return value.toISOString().slice(0, 10);
  if (Array.isArray(value)) return `[${value.map(labelOf).join(", ")}]`;
  if (value instanceof Map) {
    return `{${[...value.entries()].map(([k, v]) => `${labelOf(k)}: ${labelOf(v)}`).join(", ")}}`;
  }
  if (value instanceof Set) return `{${[...value].map(labelOf).join(", ")}}`;
  try {
    const json = JSON.stringify(value);
    return json === undefined ? String(value) : json;
  } catch {
    return String(value);
  }
}
