/** Compact legend row shared by graph/tree/heap views. */
import { htmlEl, svgEl } from "./svg.ts";
import { theme } from "./theme.ts";

export interface LegendItem {
  label: string;
  color?: string;
  shape?: "dot" | "square" | "line" | "dashed";
}

const SHAPES: Record<NonNullable<LegendItem["shape"]>, string> = {
  dot: "circle",
  square: "rect",
  line: "line",
  dashed: "line",
};

export function renderLegend(host: HTMLElement, items: readonly LegendItem[]): void {
  host.replaceChildren();
  if (items.length === 0) return;
  const row = htmlEl("div", { className: "viz-legend" });
  for (const item of items) {
    const color = item.color ?? theme.accent;
    const shape = item.shape ?? "dot";
    const swatch = svgEl("svg", {
      width: 18,
      height: 12,
      viewBox: "0 0 18 12",
      "aria-hidden": "true",
    });
    if (SHAPES[shape] === "circle") {
      swatch.append(svgEl("circle", { cx: 9, cy: 6, r: 4, fill: color }));
    } else if (SHAPES[shape] === "rect") {
      swatch.append(svgEl("rect", { x: 5, y: 2, width: 8, height: 8, rx: 2, fill: color }));
    } else {
      swatch.append(
        svgEl("line", {
          x1: 2,
          y1: 6,
          x2: 16,
          y2: 6,
          stroke: color,
          "stroke-width": 2,
          "stroke-dasharray": shape === "dashed" ? "4 3" : undefined,
        }),
      );
    }
    row.append(htmlEl("span", { className: "viz-legend-item" }, [swatch, htmlEl("span", { text: item.label })]));
  }
  host.append(row);
}

export function clearLegend(host: HTMLElement): void {
  host.replaceChildren();
}
