/**
 * Node-and-arrow chain view for linked lists, with optional next/prev pointer
 * arrows and an optional cycle back to the head.
 */
import { arrowMarker, clearHost, hostWidth, renderEmpty, setCaption, svgEl, svgRoot, truncate } from "./svg.ts";
import { theme, toneColors } from "./theme.ts";

export type LinkedTone = "normal" | "hot" | "good" | "dim" | "bad";

export interface LinkedNodeSpec {
  label: string;
  sub?: string;
  tone?: LinkedTone;
  /** Tooltip text. */
  title?: string;
}

export interface LinkedOptions {
  /** Draw dashed prev arrows under the chain (default false). */
  prev?: boolean;
  head?: string;
  tail?: string;
  /** Draw a dashed "cycle" arrow from the last node back to the first. */
  cycle?: boolean;
  caption?: string;
  maxNodes?: number;
  emptyLabel?: string;
}

const NODE_W = 78;
const NODE_H = 46;
const GAP = 46;
const PAD = 26;

export function renderLinked(
  host: HTMLElement,
  nodes: readonly (string | LinkedNodeSpec)[],
  options: LinkedOptions = {},
): void {
  if (nodes.length === 0) {
    renderEmpty(host, options.emptyLabel ?? "empty list");
    return;
  }
  const maxNodes = options.maxNodes ?? 24;
  const items: LinkedNodeSpec[] = nodes
    .slice(0, maxNodes)
    .map((node) => (typeof node === "string" ? { label: node } : node));
  const hidden = nodes.length - items.length;

  const step = NODE_W + GAP + (options.prev ? 16 : 0);
  const topPad = PAD + 22;
  const width = Math.max(hostWidth(host), PAD * 2 + items.length * step - GAP);
  const height = topPad + NODE_H + (options.prev ? 64 : 36);
  const svg = svgRoot(host, width, height, {
    minWidth: items.length * step + PAD * 2 > hostWidth(host) ? items.length * step + PAD * 2 : undefined,
  });
  setCaption(host, options.caption);
  const nextArrow = arrowMarker(svg, theme.edge);
  const prevArrow = arrowMarker(svg, theme.faint);
  const cycleArrow = arrowMarker(svg, theme.accent);

  const centerY = topPad + NODE_H / 2;
  const centers: Array<{ x: number; y: number }> = [];

  items.forEach((item, index) => {
    const x = PAD + index * step;
    centers.push({ x: x + NODE_W / 2, y: centerY });
    const colors = toneColors(item.tone);
    const group = svgEl("g", {
      class: "viz-node linked-node",
      style: `animation-delay:${Math.min(index * 26, 320)}ms`,
    });
    group.append(
      svgEl("rect", {
        x,
        y: topPad,
        width: NODE_W,
        height: NODE_H,
        rx: 9,
        fill: colors.fill,
        stroke: colors.stroke,
        "stroke-width": 1.5,
      }),
    );
    if (item.title) group.append(svgEl("title", {}, [item.title]));
    group.append(
      svgEl(
        "text",
        {
          x: x + NODE_W / 2,
          y: centerY + (item.sub ? -5 : 1),
          "text-anchor": "middle",
          "dominant-baseline": "middle",
          fill: colors.text,
          "font-family": theme.mono,
          "font-size": 12,
          "font-weight": 600,
        },
        [truncate(item.label, 9)],
      ),
    );
    if (item.sub) {
      group.append(
        svgEl(
          "text",
          {
            x: x + NODE_W / 2,
            y: centerY + 11,
            "text-anchor": "middle",
            "dominant-baseline": "middle",
            fill: theme.muted,
            "font-family": theme.mono,
            "font-size": 9,
          },
          [truncate(item.sub, 12)],
        ),
      );
    }
    svg.append(group);

    if (index < items.length - 1) {
      const nextX = PAD + (index + 1) * step;
      svg.append(
        svgEl("line", {
          x1: x + NODE_W + 4,
          y1: centerY - 7,
          x2: nextX - 6,
          y2: centerY - 7,
          stroke: theme.edge,
          "stroke-width": 1.5,
          "marker-end": `url(#${nextArrow})`,
        }),
      );
      if (options.prev) {
        svg.append(
          svgEl("line", {
            x1: nextX - 4,
            y1: centerY + 16,
            x2: x + NODE_W + 8,
            y2: centerY + 16,
            stroke: theme.faint,
            "stroke-width": 1.2,
            "stroke-dasharray": "4 3",
            "marker-end": `url(#${prevArrow})`,
          }),
        );
      }
    }
  });

  if (options.head) {
    svg.append(
      svgEl(
        "text",
        {
          x: centers[0].x,
          y: topPad - 13,
          "text-anchor": "middle",
          fill: theme.accent,
          "font-family": theme.mono,
          "font-size": 10,
          "font-weight": 700,
        },
        [options.head],
      ),
    );
  }
  if (options.tail) {
    const last = centers[centers.length - 1];
    svg.append(
      svgEl(
        "text",
        {
          x: last.x,
          y: topPad + NODE_H + 20,
          "text-anchor": "middle",
          fill: theme.muted,
          "font-family": theme.mono,
          "font-size": 10,
          "font-weight": 700,
        },
        [options.tail],
      ),
    );
  }
  if (options.cycle && items.length > 1) {
    const first = centers[0];
    const last = centers[centers.length - 1];
    svg.append(
      svgEl("path", {
        d: `M ${last.x + NODE_W / 2 - 8} ${topPad + NODE_H + 4} C ${last.x + NODE_W / 2 + 26} ${topPad - 34}, ${first.x - NODE_W / 2 - 26} ${topPad - 34}, ${first.x - NODE_W / 2 + 8} ${topPad + 4}`,
        fill: "none",
        stroke: theme.accentLine,
        "stroke-width": 1.4,
        "stroke-dasharray": "5 4",
        "marker-end": `url(#${cycleArrow})`,
      }),
    );
  }
  if (hidden > 0) {
    svg.append(
      svgEl(
        "text",
        {
          x: width - PAD,
          y: height - 10,
          "text-anchor": "end",
          fill: theme.muted,
          "font-family": theme.mono,
          "font-size": 10,
        },
        [`+${hidden} more nodes`],
      ),
    );
  }
}

/** Clean up a linked-list host (called by the shell on navigation). */
export function disposeLinked(host: HTMLElement): void {
  clearHost(host);
}
