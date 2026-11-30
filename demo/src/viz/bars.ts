/**
 * Vertical bar chart, for array-backed heaps and any histogram-ish view.
 * Handles negative values against a zero baseline.
 */
import { htmlEl, renderEmpty } from "./svg.ts";

export type BarTone = "normal" | "hot" | "good" | "dim" | "bad";

export interface BarSpec {
  label?: string;
  value: number;
  tone?: BarTone;
  /** Tooltip text. */
  caption?: string;
}

export interface BarsOptions {
  /** Plot height in px (default 220). */
  height?: number;
  caption?: string;
  maxBars?: number;
  showValues?: boolean;
  emptyLabel?: string;
}

function normalize(bar: number | BarSpec): BarSpec {
  return typeof bar === "number" ? { value: bar } : bar;
}

export function renderBars(
  host: HTMLElement,
  bars: readonly (number | BarSpec)[],
  options: BarsOptions = {},
): void {
  if (bars.length === 0) {
    renderEmpty(host, options.emptyLabel ?? "empty");
    return;
  }
  const maxBars = options.maxBars ?? 64;
  const all = bars.map(normalize);
  const shown = all.slice(0, maxBars);
  const hidden = all.length - shown.length;

  const values = shown.map((bar) => bar.value);
  const lo = Math.min(0, ...values);
  const hi = Math.max(0, ...values);
  const span = hi - lo || 1;
  const zeroPct = ((0 - lo) / span) * 100;

  const root = htmlEl("div", { className: "viz-bars" });
  if (options.caption) {
    root.append(htmlEl("div", { className: "viz-caption", text: options.caption }));
  }
  const plot = htmlEl("div", {
    className: "viz-bars-plot",
    attrs: { style: `height:${options.height ?? 220}px` },
  });
  plot.append(
    htmlEl("div", { className: "viz-bar-zero", attrs: { style: `bottom:${zeroPct}%` } }),
  );

  const labels = htmlEl("div", { className: "viz-bars-labels" });

  shown.forEach((bar, index) => {
    const pct = (Math.abs(bar.value) / span) * 100;
    const bottom = bar.value >= 0 ? zeroPct : zeroPct - pct;
    const col = htmlEl("div", { className: "viz-bar-col", attrs: { title: bar.caption } });
    const fill = htmlEl("div", {
      className: `viz-bar-fill tone-${bar.tone ?? "normal"}${bar.value < 0 ? " is-neg" : ""}`,
      attrs: {
        style: `bottom:${bottom}%;height:${Math.max(pct, bar.value === 0 ? 0 : 0.7)}%`,
      },
    });
    if (options.showValues !== false) {
      fill.append(
        htmlEl("span", {
          className: "viz-bar-value",
          text: Number.isInteger(bar.value) ? String(bar.value) : bar.value.toFixed(2),
        }),
      );
    }
    col.style.animationDelay = `${Math.min(index * 6, 180)}ms`;
    col.append(fill);
    plot.append(col);
    labels.append(
      htmlEl("span", { className: "viz-bar-label", text: bar.label ?? String(index) }),
    );
  });

  root.append(plot, labels);
  if (hidden > 0) {
    root.append(
      htmlEl("div", { className: "viz-caption", text: `+${hidden} more values not shown` }),
    );
  }
  host.replaceChildren(root);
  host.classList.add("viz-host-scroll");
}
