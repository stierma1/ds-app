/**
 * Compose several shared renderers into one visualization host (suffix edition).
 *
 * Renderers replace their host's children, so a suffix index that needs a text strip plus a table
 * plus a trace stacks independent section hosts. Section hosts are cached per parent host, keeping
 * each renderer's state alive between renders.
 */
import { htmlEl } from "../../viz/index.ts";

export interface VizSection {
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
