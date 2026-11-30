/** Monospace panel for serialized values, key/value dumps and derived text output. */
import { htmlEl, renderEmpty } from "./svg.ts";

export interface TextOptions {
  caption?: string;
  /** Max height in px before the panel scrolls (default 300). */
  maxHeight?: number;
  tone?: "normal" | "muted" | "error";
  emptyLabel?: string;
}

export function renderText(host: HTMLElement, value: string, options: TextOptions = {}): void {
  if (value === "") {
    renderEmpty(host, options.emptyLabel ?? "(empty)");
    return;
  }
  const root = htmlEl("div", { className: "viz-text-wrap" });
  if (options.caption) {
    root.append(htmlEl("div", { className: "viz-caption", text: options.caption }));
  }
  const pre = htmlEl("pre", {
    className: `viz-text tone-${options.tone ?? "normal"}`,
    text: value,
  });
  if (options.maxHeight) {
    pre.style.maxHeight = `${options.maxHeight}px`;
  }
  root.append(pre);
  host.replaceChildren(root);
  host.classList.add("viz-host-scroll");
}
