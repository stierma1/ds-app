/**
 * PHASE 7 — shared drawing/plumbing for the succinct-structure adapters.
 *
 * The currency here is *bits*, not entries, so two primitives carry most pages:
 *
 *   - `renderBitStrip` draws a real bit array as a compact grid of coloured
 *     cells (24 per row) with absolute index ticks. Adapters pass a `tone`
 *     callback, which is how a rank/select probe, a LOUDS node segment, a
 *     wavelet level or a BP excess range is highlighted without a second glyph.
 *   - `renderSuccinctTree` reconstructs the ordinal tree that the bits encode
 *     from the structure's own parent array (`LoudsTree.toParentArray()` or the
 *     `parent(v)` API) and lays it out by leaf spans, so the tree and the bit
 *     sequence can sit side by side.
 *
 * Everything is read-only: bit arrays come from the live `_bits` / `_levels`
 * vectors, never from the source sequence. Captions go through `setCaption`
 * (FIX-3) and wide strips ask for a natural width so the host scrolls instead of
 * shrinking the glyphs (FIX-6).
 */
import { round, setCaption, svgEl, svgRoot, theme } from "../../viz/index.ts";
import { renderTreeDiagram, subHost } from "../interval-trees/one-d.ts";
import type { TreeNodeSpec } from "../interval-trees/one-d.ts";
import type { Tone } from "../interval-trees/one-d.ts";

/* -------------------------------------------------------------------------- */
/* Real bit arrays                                                             */
/* -------------------------------------------------------------------------- */

interface BitVectorLike {
  toArray(): Array<0 | 1>;
}

function isBitVector(value: unknown): value is BitVectorLike {
  return (
    typeof value === "object" &&
    value !== null &&
    "toArray" in value &&
    typeof (value as BitVectorLike).toArray === "function"
  );
}

/** The real bits behind `_bits` (LOUDS, BP, rank/select) or a wavelet level. */
export function bitsOf(instance: object): Array<0 | 1> {
  const bits = (instance as { _bits?: unknown })._bits;
  return isBitVector(bits) ? bits.toArray() : [];
}

/** The real bits of one wavelet level. */
export function levelBits(levels: readonly unknown[], level: number): Array<0 | 1> {
  const vector = levels[level];
  return isBitVector(vector) ? vector.toArray() : [];
}

/** Read a rank/select vector off a private field such as `_high` or `_levels[i]`. */
export function asBitVector(value: unknown): BitVectorLike | null {
  return isBitVector(value) ? value : null;
}

export interface BitStripOptions {
  caption?: string;
  tone?: (index: number, bit: 0 | 1) => Tone;
  /** Small text drawn under a cell (e.g. an excess value). */
  sub?: (index: number, bit: 0 | 1) => string | undefined;
  /** Cells per visual row. Defaults to 24 (or one row for short vectors). */
  perRow?: number;
  /** Index tick interval. Defaults to 4. */
  tickEvery?: number;
}

const TONE_FILL: Record<Tone, string> = {
  normal: theme.node,
  hot: theme.hotSoft,
  good: theme.goodSoft,
  dim: "rgba(255,255,255,0.02)",
  bad: theme.badSoft,
};

const TONE_STROKE: Record<Tone, string> = {
  normal: theme.nodeStroke,
  hot: theme.hot,
  good: theme.good,
  dim: theme.faint,
  bad: theme.bad,
};

const CELL = 22;
const CELL_HEIGHT = 26;
const LEFT = 44;

/** Draw a real bit array as a wrapped grid of 0/1 cells. */
export function renderBitStrip(
  host: HTMLElement,
  bits: readonly (0 | 1)[],
  options: BitStripOptions = {},
): void {
  const width = Math.max(320, LEFT + Math.min(bits.length, 24) * CELL + 16);
  const perRow = options.perRow ?? (bits.length > 24 ? 24 : Math.max(1, bits.length));
  const rows = Math.max(1, Math.ceil(bits.length / perRow));
  const height = rows * CELL_HEIGHT + 34;
  const svg = svgRoot(host, width, height, { minWidth: width });
  if (options.caption !== undefined) setCaption(host, options.caption);

  if (bits.length === 0) {
    const empty = svgEl("text", {
      x: 12,
      y: 20,
      "font-size": 11,
      "font-family": theme.font,
      fill: theme.muted,
    });
    empty.textContent = "empty bit vector";
    svg.append(empty);
    return;
  }

  const tickEvery = options.tickEvery ?? 4;
  for (let index = 0; index < bits.length; index++) {
    const row = Math.floor(index / perRow);
    const column = index % perRow;
    const x = LEFT + column * CELL;
    const y = 16 + row * CELL_HEIGHT;
    const bit = bits[index] as 0 | 1;
    const tone = options.tone?.(index, bit) ?? "normal";
    const group = svgEl("g");
    const title = svgEl("title");
    title.textContent = `i=${index} · bit ${bit}`;
    group.append(title);
    group.append(
      svgEl("rect", {
        x: round(x),
        y: round(y),
        width: CELL - 2,
        height: CELL_HEIGHT - 6,
        rx: 3,
        fill: TONE_FILL[tone],
        stroke: TONE_STROKE[tone],
        "stroke-width": tone === "normal" || tone === "dim" ? 1 : 1.7,
      }),
    );
    const glyph = svgEl("text", {
      x: round(x + (CELL - 2) / 2),
      y: round(y + (CELL_HEIGHT - 6) / 2 + 1),
      "text-anchor": "middle",
      "font-size": 11,
      "font-family": theme.mono,
      fill: tone === "dim" ? theme.muted : theme.text,
    });
    glyph.textContent = String(bit);
    group.append(glyph);
    const sub = options.sub?.(index, bit);
    if (sub !== undefined) {
      const subText = svgEl("text", {
        x: round(x + (CELL - 2) / 2),
        y: round(y + CELL_HEIGHT - 1),
        "text-anchor": "middle",
        "font-size": 8,
        "font-family": theme.mono,
        fill: theme.muted,
      });
      subText.textContent = sub;
      group.append(subText);
    }
    if (column === 0) {
      const label = svgEl("text", {
        x: LEFT - 8,
        y: round(y + (CELL_HEIGHT - 6) / 2 + 1),
        "text-anchor": "end",
        "font-size": 9,
        "font-family": theme.mono,
        fill: theme.muted,
      });
      label.textContent = String(index);
      group.append(label);
    }
    if (index % tickEvery === 0 && column !== 0) {
      const tick = svgEl("text", {
        x: round(x + 1),
        y: 10,
        "font-size": 8,
        "font-family": theme.mono,
        fill: theme.faint,
      });
      tick.textContent = String(index);
      group.append(tick);
    }
    svg.append(group);
  }
  const legend = svgEl("text", {
    x: LEFT,
    y: height - 4,
    "font-size": 9,
    "font-family": theme.mono,
    fill: theme.muted,
  });
  legend.textContent = `${bits.length} bits · 1 = one, 0 = zero`;
  svg.append(legend);
}

/* -------------------------------------------------------------------------- */
/* Encoded tree drawing                                                        */
/* -------------------------------------------------------------------------- */

export interface SuccinctTreeOptions {
  caption?: string;
  /** Display label per node handle. */
  labelOf?: (node: number) => string;
  /** Second line, e.g. a depth or a subtree range. */
  subOf?: (node: number) => string | undefined;
  /** Tone per node handle. */
  toneOf?: (node: number) => Tone;
}

/**
 * Lay out the tree encoded by `parents` (a `-1` entry marks the root) using the
 * library's own parent array. x is the node's leaf span, so siblings stay
 * ordered and the drawing never depends on the bit sequence's punctuation.
 */
export function renderSuccinctTree(
  host: HTMLElement,
  parents: readonly number[],
  options: SuccinctTreeOptions = {},
): void {
  const size = parents.length;
  if (size === 0) {
    renderTreeDiagram(host, {
      caption: options.caption,
      nodes: [],
      edges: [],
      emptyLabel: "empty encoded tree",
    });
    return;
  }
  const children: number[][] = Array.from({ length: size }, () => []);
  let root = 0;
  for (let node = 0; node < size; node++) {
    const parent = parents[node] as number;
    if (parent === undefined || parent < 0) {
      root = node;
      continue;
    }
    children[parent]?.push(node);
  }
  const depth = new Array<number>(size).fill(0);
  const order: number[] = [root];
  for (let cursor = 0; cursor < order.length; cursor++) {
    const node = order[cursor] as number;
    for (const child of children[node] as number[]) {
      depth[child] = (depth[node] as number) + 1;
      order.push(child);
    }
  }
  const leaves = new Array<number>(size).fill(0);
  const countLeaves = (node: number): number => {
    const kids = children[node] as number[];
    if (kids.length === 0) {
      leaves[node] = 1;
      return 1;
    }
    let total = 0;
    for (const child of kids) total += countLeaves(child);
    leaves[node] = total;
    return total;
  };
  const totalLeaves = Math.max(1, countLeaves(root));

  const specs: TreeNodeSpec[] = [];
  const edges: Array<[string, string]> = [];
  let cursorLeaf = 0;
  const place = (node: number): void => {
    const kids = children[node] as number[];
    if (kids.length === 0) {
      cursorLeaf += 1;
    } else {
      for (const child of kids) place(child);
    }
    specs.push({
      key: String(node),
      x: (cursorLeaf - (leaves[node] as number) / 2) / totalLeaves,
      depth: depth[node] as number,
      label: options.labelOf?.(node) ?? String(node),
      sub: options.subOf?.(node),
      tone: options.toneOf?.(node) ?? "normal",
    });
    for (const child of kids) {
      edges.push([String(node), String(child)]);
    }
  };
  place(root);

  renderTreeDiagram(host, {
    caption: options.caption,
    nodes: specs,
    edges,
    nodeWidth: 62,
    levelHeight: 56,
    minWidth: 620,
    emptyLabel: "empty encoded tree",
  });
}

/* -------------------------------------------------------------------------- */
/* Small helpers                                                               */
/* -------------------------------------------------------------------------- */

/** A fresh child host so one page can stack strips, tables and trees. */
export function panel(host: HTMLElement): HTMLElement {
  return subHost(host);
}

/** `bits per element` display, e.g. `2.50 bits/elem`. */
export function bitsPerElement(bits: number, elements: number): string {
  if (elements <= 0) return "—";
  return `${(bits / elements).toFixed(2)} bits/elem`;
}

/** Short list formatting used by the result panels. */
export function formatBits(bits: readonly number[]): string {
  return bits.join("");
}
