/** App-level DOM helpers. Visualization primitives live in ../viz/. */
import { htmlEl } from "../viz/svg.ts";

export { htmlEl };

export function byId<T extends HTMLElement = HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`missing element #${id}`);
  return node as T;
}

export function badge(
  text: string,
  tone: "accent" | "muted" | "hot" | "good" | "bad" = "muted",
): HTMLElement {
  return htmlEl("span", { className: `pill pill-${tone}`, text });
}

export function errorMessage(error: unknown): string {
  if (error instanceof Error) {
    return `${error.name}: ${error.message}`;
  }
  return String(error);
}

/** Stable 32-bit seed from a structure id, so randomized demos are reproducible. */
export function hashString(text: string): number {
  let hash = 2166136261;
  for (let index = 0; index < text.length; index += 1) {
    hash ^= text.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

export interface PanelParts {
  section: HTMLElement;
  head: HTMLElement;
  body: HTMLElement;
}

export function panel(
  title: string,
  options: { className?: string; aside?: Node | string; bodyClass?: string } = {},
): PanelParts {
  const section = htmlEl("section", { className: `panel ${options.className ?? ""}`.trim() });
  const head = htmlEl("div", { className: "panel-head" }, [htmlEl("h2", { text: title })]);
  if (options.aside !== undefined) {
    head.append(
      typeof options.aside === "string"
        ? htmlEl("span", { className: "panel-aside", text: options.aside })
        : options.aside,
    );
  }
  const body = htmlEl("div", { className: `panel-body ${options.bodyClass ?? ""}`.trim() });
  section.append(head, body);
  return { section, head, body };
}

export function debounce<A extends unknown[]>(
  fn: (...args: A) => void,
  ms: number,
): (...args: A) => void {
  let timer: number | undefined;
  return (...args: A) => {
    if (timer !== undefined) window.clearTimeout(timer);
    timer = window.setTimeout(() => fn(...args), ms);
  };
}
