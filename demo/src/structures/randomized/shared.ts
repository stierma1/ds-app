/**
 * Randomized-module helpers: seed reporting, the skip-list tower view, and the
 * randomized-meldable-heap tree view.
 *
 * `SkipList` exposes `get level` publicly but keeps its node chains in `_head`; the tower
 * view reads those chains (the task explicitly allows "level plus whatever internals
 * exist") and falls back to an empty state if the field ever disappears. `Treap` and
 * `RandomizedBST` expose no nodes at all, so their adapters use the logical tree view from
 * `../balanced-trees/shared.ts`.
 */
import {
  arrowMarker,
  captionEl,
  hostWidth,
  labelOf,
  renderEmpty,
  renderTree,
  svgEl,
  svgRoot,
  theme,
  truncate,
  toneColors,
} from "../../viz/index.ts";
import type { TreeNodeSpec } from "../../viz/index.ts";
import { clearVizCaptions } from "../balanced-trees/shared.ts";

/** Seed used by statics and disposable operands (the live instance uses `ctx.seed`). */
export const FALLBACK_SEED = 20260101;

/** The seed a randomized instance was constructed with, read from its public `rng`. */
export function seedOf(instance: unknown): string {
  const rng = (instance as { rng?: { seed?: unknown } }).rng;
  return rng !== undefined && typeof rng.seed === "number" ? String(rng.seed) : "not exposed";
}

/* -------------------------------------------------------------------------- */
/* Skip list: real multi-level tower                                           */
/* -------------------------------------------------------------------------- */

interface SkipNodeLike {
  key: unknown;
  value: unknown;
  forward: Array<SkipNodeLike | null>;
  span: number[];
}

export interface SkipLevelView {
  /** Level index, 0 = bottom (every key present). */
  level: number;
  keys: unknown[];
}

/**
 * Read the real level chains out of the skip list's internal head sentinel.
 * Returns null (instead of guessing) when the internal layout is not recognisable.
 */
export function skipLevels(instance: unknown): SkipLevelView[] | null {
  const record = instance as { _head?: SkipNodeLike | null; _level?: unknown };
  const head = record._head;
  const top = record._level;
  if (head === undefined || head === null || typeof top !== "number" || !Array.isArray(head.forward)) {
    return null;
  }
  const levels: SkipLevelView[] = [];
  for (let level = top; level >= 0; level -= 1) {
    const keys: unknown[] = [];
    let node: SkipNodeLike | null = head.forward[level] ?? null;
    let guard = 0;
    while (node !== null && guard < 10_000) {
      keys.push(node.key);
      node = node.forward[level] ?? null;
      guard += 1;
    }
    levels.push({ level, keys });
  }
  return levels;
}

const CELL_W = 56;
const CELL_H = 26;
const GAP_X = 10;
const ROW_H = 36;
const PAD_LEFT = 58;
const PAD_RIGHT = 26;
const PAD_TOP = 34;

/**
 * Draw the skip list as a tower: one row per level (top first), a box for every node that
 * is promoted to that level, horizontal `next` arrows along each express lane, and vertical
 * `down` arrows where a promoted node continues on the level below.
 */
export function renderSkipTower(
  host: HTMLElement,
  levels: readonly SkipLevelView[],
  caption: string,
): void {
  if (levels.length === 0 || levels[levels.length - 1].keys.length === 0) {
    renderEmpty(host, "empty skip list");
    return;
  }
  const bottom = levels[levels.length - 1].keys;
  const columns = bottom.length;
  const ranks = new Map<string, number>();
  bottom.forEach((key, index) => ranks.set(keyId(key), index));

  const contentWidth = PAD_LEFT + columns * (CELL_W + GAP_X) - GAP_X + PAD_RIGHT;
  const width = Math.max(hostWidth(host), contentWidth);
  const height = PAD_TOP + levels.length * ROW_H + PAD_TOP;
  clearVizCaptions(host);
  const svg = svgRoot(host, width, height, { minWidth: contentWidth > hostWidth(host) ? contentWidth : undefined });
  host.prepend(captionEl(caption));

  const nextArrow = arrowMarker(svg, theme.edge);
  const downArrow = arrowMarker(svg, theme.accent);

  const xOf = (rank: number): number => PAD_LEFT + rank * (CELL_W + GAP_X);
  const yOf = (row: number): number => PAD_TOP + row * ROW_H;

  levels.forEach((level, row) => {
    const y = yOf(row);
    const colors = toneColors(level.level === 0 ? "normal" : "good");

    // Level label on the left gutter.
    svg.append(
      svgEl(
        "text",
        {
          x: 10,
          y: y + CELL_H / 2,
          "dominant-baseline": "middle",
          fill: theme.muted,
          "font-family": theme.mono,
          "font-size": 10,
        },
        [`L${level.level}`],
      ),
    );
    if (row === 0) {
      svg.append(
        svgEl(
          "text",
          {
            x: 10,
            y: y - 12,
            fill: theme.accent,
            "font-family": theme.mono,
            "font-size": 10,
            "font-weight": 700,
          },
          ["head"],
        ),
      );
    }

    let previousRank: number | null = null;
    for (const key of level.keys) {
      const rank = ranks.get(keyId(key));
      if (rank === undefined) continue;
      const x = xOf(rank);
      const group = svgEl("g");
      group.append(
        svgEl("rect", {
          x,
          y,
          width: CELL_W,
          height: CELL_H,
          rx: 8,
          fill: colors.fill,
          stroke: colors.stroke,
          "stroke-width": level.level === 0 ? 1.2 : 1.6,
        }),
        svgEl(
          "text",
          {
            x: x + CELL_W / 2,
            y: y + CELL_H / 2 + 1,
            "text-anchor": "middle",
            "dominant-baseline": "middle",
            fill: colors.text,
            "font-family": theme.mono,
            "font-size": 12,
            "font-weight": 600,
          },
          [truncate(labelOf(key), 8)],
        ),
        svgEl("title", {}, [`${labelOf(key)} · level ${level.level}`]),
      );
      svg.append(group);

      if (previousRank !== null) {
        const from = xOf(previousRank) + CELL_W + 2;
        svg.append(
          svgEl("line", {
            x1: from,
            y1: y + CELL_H / 2,
            x2: x - 5,
            y2: y + CELL_H / 2,
            stroke: theme.edge,
            "stroke-width": 1.4,
            "marker-end": `url(#${nextArrow})`,
          }),
        );
      }
      if (row < levels.length - 1) {
        const centerX = x + CELL_W / 2;
        svg.append(
          svgEl("line", {
            x1: centerX,
            y1: y + CELL_H + 1,
            x2: centerX,
            y2: yOf(row + 1) - 4,
            stroke: theme.accentLine,
            "stroke-width": 1.2,
            "stroke-dasharray": "3 3",
            "marker-end": `url(#${downArrow})`,
          }),
        );
      }
      previousRank = rank;
    }
  });

  // Bottom-level rank labels, so `at(index)` and indexOf() line up with a column.
  bottom.forEach((_key, index) => {
    svg.append(
      svgEl(
        "text",
        {
          x: xOf(index) + CELL_W / 2,
          y: height - 12,
          "text-anchor": "middle",
          fill: theme.faint,
          "font-family": theme.mono,
          "font-size": 9,
        },
        [`#${index}`],
      ),
    );
  });
}

/** Stable column identity for a key (the demo's keys are numbers or strings). */
function keyId(key: unknown): string {
  return `${typeof key}:${String(key)}`;
}

/* -------------------------------------------------------------------------- */
/* Randomized meldable heap: real heap tree                                    */
/* -------------------------------------------------------------------------- */

interface HeapNodeLike {
  value: unknown;
  left: HeapNodeLike | null;
  right: HeapNodeLike | null;
  size?: number;
}

/**
 * The heap has no public node accessor. It does keep a private `_root` with the real meld
 * tree, and reading it is the only way to show heap order (toArray() is a pre-order walk,
 * which is not sorted). This returns null when that layout is unavailable.
 */
export function heapRoot(instance: unknown): HeapNodeLike | null {
  const root = (instance as { _root?: HeapNodeLike | null })._root;
  if (root === undefined || root === null || typeof root !== "object") return null;
  if (!("value" in root) || !("left" in root) || !("right" in root)) return null;
  return root;
}

export function heapHeight(root: HeapNodeLike | null): number {
  if (root === null) return 0;
  let maximum = 0;
  const stack: Array<{ node: HeapNodeLike; depth: number }> = [{ node: root, depth: 0 }];
  while (stack.length > 0) {
    const { node, depth } = stack.pop() as { node: HeapNodeLike; depth: number };
    if (depth > maximum) maximum = depth;
    if (node.left) stack.push({ node: node.left, depth: depth + 1 });
    if (node.right) stack.push({ node: node.right, depth: depth + 1 });
  }
  return maximum;
}

/** Draw the real heap-ordered meld tree; returns false when the internals are unavailable. */
export function renderHeapTree(host: HTMLElement, instance: unknown, caption: string): boolean {
  const root = heapRoot(instance);
  if (root === null) return false;
  const spec = heapSpec(root, "root", 0);
  clearVizCaptions(host);
  renderTree(host, spec, { maxNodes: 120, nodeRadius: 17, siblingGap: 44, caption });
  return true;
}

function heapSpec(node: HeapNodeLike, path: string, depth: number): TreeNodeSpec {
  return {
    key: path,
    label: labelOf(node.value),
    highlight: depth === 0,
    tone: depth === 0 ? "hot" : "normal",
    children: [node.left, node.right]
      .map((child, index) => (child === null ? null : heapSpec(child, `${path}.${index}`, depth + 1)))
      .filter((child): child is TreeNodeSpec => child !== null),
  };
}
