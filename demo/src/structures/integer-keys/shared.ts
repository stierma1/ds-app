/**
 * PHASE 7 — shared adapter plumbing for the bounded-universe integer-key structures.
 *
 * These pages have no array to walk: their identity is the recursive bit decomposition
 * (`high`/`low` halves), the per-level prefix hash bands, or the bucket sample layer. Each
 * adapter therefore reads the real private fields (`_root`, `_levels`, `_index`, `_counts`,
 * `_keys`) and draws that mechanism directly. This file holds only the drawing primitives,
 * the seeded key set and the parameter/format helpers — no structure logic.
 */
import type { ParamDescriptor } from "../../registry/types.ts";
import { round, setCaption, svgEl, svgRoot, theme } from "../../viz/index.ts";

export { round, setCaption, svgEl, svgRoot, theme };

/** Deterministic 32-bit PRNG; the same one the spatial pages use. */
export function mulberry32(seed: number): () => number {
  let state = seed >>> 0 || 1;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** `count` distinct keys in `[0, 2^bits)`, returned ascending. */
export function seededKeys(seed: number, bits: number, count: number): number[] {
  const random = mulberry32(seed);
  const universe = 2 ** bits;
  const picked = new Set<number>();
  let guard = 0;
  while (picked.size < count && guard++ < count * 200) {
    picked.add(Math.floor(random() * universe));
  }
  let next = 0;
  while (picked.size < count) picked.add(next++);
  return [...picked].sort((a, b) => a - b);
}

/** Binary rendering padded to `bits`, e.g. `binary(10, 8) === "00001010"`. */
export function binary(value: number, bits: number): string {
  return value.toString(2).padStart(Math.max(1, bits), "0");
}

/** Split a key into its high/low half at `lowBits`, mirroring the vEB decomposition. */
export function splitKey(key: number, lowBits: number): { high: number; low: number } {
  const lowUniverse = 2 ** lowBits;
  return { high: Math.floor(key / lowUniverse), low: key % lowUniverse };
}

/** Integer input parameter with defaults for the forms. */
export function intParam(
  name: string,
  description: string,
  options: { defaultValue?: string; placeholder?: string } = {},
): ParamDescriptor {
  return {
    name,
    type: "integer",
    required: true,
    kind: "integer",
    default: options.defaultValue,
    placeholder: options.placeholder ?? "0",
    description,
  };
}

/** Display text for an `undefined` result from an integer-key query. */
export function keyLabel(key: number | undefined): string {
  return key === undefined ? "none" : String(key);
}

/* -------------------------------------------------------------------------- */
/* Drawing primitives                                                          */
/* -------------------------------------------------------------------------- */

export interface DrawTextOptions {
  anchor?: "start" | "middle" | "end";
  size?: number;
  color?: string;
  mono?: boolean;
  weight?: number;
}

export function drawText(
  parent: SVGElement,
  x: number,
  y: number,
  value: string,
  options: DrawTextOptions = {},
): SVGTextElement {
  const node = svgEl("text", {
    x: round(x),
    y: round(y),
    "text-anchor": options.anchor ?? "middle",
    "font-size": options.size ?? 11,
    "font-family": options.mono === false ? theme.font : theme.mono,
    fill: options.color ?? theme.text,
    "font-weight": options.weight ?? 400,
    "dominant-baseline": "middle",
  });
  node.textContent = value;
  parent.append(node);
  return node;
}

export type Tone = "normal" | "hot" | "good" | "dim" | "bad";

const FILL: Record<Tone, string> = {
  normal: theme.node,
  hot: theme.hotSoft,
  good: theme.goodSoft,
  dim: "rgba(255,255,255,0.02)",
  bad: theme.badSoft,
};

const STROKE: Record<Tone, string> = {
  normal: theme.nodeStroke,
  hot: theme.hot,
  good: theme.good,
  dim: theme.faint,
  bad: theme.bad,
};

export function drawBox(
  parent: SVGElement,
  x: number,
  y: number,
  width: number,
  height: number,
  options: { tone?: Tone; rx?: number; dashed?: boolean } = {},
): SVGRectElement {
  const tone = options.tone ?? "normal";
  const rect = svgEl("rect", {
    x: round(x),
    y: round(y),
    width: round(width),
    height: round(height),
    rx: options.rx ?? 4,
    fill: FILL[tone],
    stroke: STROKE[tone],
    "stroke-width": tone === "normal" || tone === "dim" ? 1 : 1.6,
    "stroke-dasharray": options.dashed ? "4 3" : undefined,
  });
  parent.append(rect);
  return rect;
}

export function drawLine(
  parent: SVGElement,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  options: { tone?: Tone; dashed?: boolean; width?: number } = {},
): SVGLineElement {
  const tone = options.tone ?? "normal";
  const node = svgEl("line", {
    x1: round(x1),
    y1: round(y1),
    x2: round(x2),
    y2: round(y2),
    stroke: STROKE[tone],
    "stroke-width": options.width ?? 1.2,
    "stroke-dasharray": options.dashed ? "4 3" : undefined,
  });
  parent.append(node);
  return node;
}

export interface Canvas {
  svg: SVGSVGElement;
  width: number;
  height: number;
}

/** A fresh SVG canvas; `setCaption` owns the single caption element (FIX-3). */
export function canvas(
  host: HTMLElement,
  width: number,
  height: number,
  caption: string,
): Canvas {
  const svg = svgRoot(host, width, height, { minWidth: width });
  setCaption(host, caption);
  return { svg, width, height };
}

/** Stable color per recursion depth / trie level. */
export function depthTone(depth: number): Tone {
  return (["normal", "hot", "good", "bad"] as const)[depth % 4];
}
