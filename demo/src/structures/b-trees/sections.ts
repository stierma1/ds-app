/**
 * Compose several shared renderers into one visualization host.
 *
 * Each renderer owns its own host element (they call `replaceChildren`), so a structure that
 * needs two views — a page tree plus a leaf chain, say — stacks independent section hosts inside
 * one wrapper. The section hosts are cached per parent host, which keeps the renderers'
 * position caches alive so nodes animate instead of teleporting between renders.
 */
import { htmlEl } from "../../viz/index.ts";

export interface VizSection {
  /** Stable id + caption. Reusing the same id keeps that section's animation cache. */
  id: string;
  title?: string;
  render: (host: HTMLElement) => void;
}

const frames = new WeakMap<HTMLElement, Map<string, HTMLElement>>();

export function renderSections(host: HTMLElement, sections: readonly VizSection[]): void {
  let cache = frames.get(host);
  if (!cache) {
    cache = new Map();
    frames.set(host, cache);
  }
  const wrapper = htmlEl("div");
  for (const section of sections) {
    let body = cache.get(section.id);
    if (!body) {
      body = htmlEl("div");
      cache.set(section.id, body);
    }
    body.replaceChildren();
    if (section.title) {
      wrapper.append(htmlEl("div", { className: "viz-caption", text: section.title }));
    }
    body.style.marginBottom = "14px";
    wrapper.append(body);
    section.render(body);
  }
  host.replaceChildren(wrapper);
  host.classList.add("viz-host-scroll");
}
