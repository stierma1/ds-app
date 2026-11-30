/**
 * Shared helpers for the W3 leftist-tree adapters. No structure definitions live here — the
 * group index only imports the three adapter files.
 */
import type { ParamDescriptor, SnapshotField } from "../../registry/types.ts";
import { htmlEl, labelOf } from "../../viz/index.ts";

export const SEED_VALUES: readonly number[] = [55, 11, 42, 3, 29, 63, 8, 17, 71, 24];

export const valueParam: ParamDescriptor = {
  name: "value",
  type: "T",
  required: true,
  kind: "value",
  placeholder: "42, \"text\", true",
  description:
    "Element to insert. JSON is parsed (numbers, booleans, null, arrays); plain text stays a string. undefined is rejected by the library.",
};

export const mergeValuesParam: ParamDescriptor = {
  name: "values",
  type: "T[]",
  required: true,
  kind: "json",
  placeholder: "[1, 2, 3]",
  description:
    "Values for a disposable heap of the same class that is built and then merged in. merge() consumes its operand, so the demo never merges a live instance.",
};

export const compareParam: ParamDescriptor = {
  name: "compare",
  type: "(a, b) => number",
  required: false,
  kind: "enum",
  default: "default",
  choices: [
    { label: "default (library order)", value: "default" },
    { label: "numeric ascending (min-heap)", value: "numeric" },
    { label: "numeric descending (max-heap)", value: "desc" },
    { label: "string length", value: "length" },
  ],
  description:
    "Comparator for a heap rebuilt by deserialize(). The seeded live instance always uses the library default comparator.",
  parse: (raw) => {
    switch (raw) {
      case "numeric":
        return (a: unknown, b: unknown) => Number(a) - Number(b);
      case "desc":
        return (a: unknown, b: unknown) => Number(b) - Number(a);
      case "length":
        return (a: unknown, b: unknown) => String(a).length - String(b).length;
      default:
        return undefined;
    }
  },
};

export interface VizSection {
  title: string;
  hint?: string;
  draw: (host: HTMLElement) => void;
}

/** Draw several renderer outputs side by side, each in its own child host. */
export function renderSections(host: HTMLElement, sections: readonly VizSection[]): void {
  const root = htmlEl("div", {
    attrs: { style: "display:flex;flex-wrap:wrap;gap:16px;align-items:flex-start;width:100%;" },
  });
  for (const section of sections) {
    const wrapper = htmlEl("div", {
      attrs: {
        style:
          "flex:1 1 300px;min-width:250px;max-width:100%;border:1px solid rgba(255,255,255,0.06);border-radius:10px;padding:8px 10px 10px;",
      },
    });
    wrapper.append(htmlEl("div", { className: "viz-caption", text: section.title }));
    if (section.hint) {
      wrapper.append(
        htmlEl("div", {
          className: "viz-note",
          text: section.hint,
          attrs: { style: "margin:2px 0 6px;font-size:11px;opacity:0.8" },
        }),
      );
    }
    const body = htmlEl("div", { attrs: { style: "width:100%" } });
    wrapper.append(body);
    try {
      section.draw(body);
    } catch (error) {
      body.append(
        htmlEl("div", {
          className: "viz-error",
          text: `renderer error — ${error instanceof Error ? error.message : String(error)}`,
        }),
      );
    }
    root.append(wrapper);
  }
  host.replaceChildren(root);
  host.classList.add("viz-host-scroll");
}

/**
 * Read a TypeScript-private field for a read-only view. `private` is erased at runtime, so the
 * real tree can be drawn instead of a reconstruction. Returns null on absence or throw.
 */
export function readInternal<T>(instance: object, key: string): T | null {
  try {
    const value = (instance as Record<string, unknown>)[key];
    return value === undefined || value === null ? null : (value as T);
  } catch {
    return null;
  }
}

export function peekField(label: string, value: unknown): SnapshotField {
  return { label, value: value === undefined ? "— (empty)" : labelOf(value) };
}

/** Height in edges of a binary node tree; 0 for a leaf, 0 for null. */
export function treeHeight(node: { left: unknown; right: unknown } | null): number {
  if (!node) return 0;
  const left = node.left as { left: unknown; right: unknown } | null;
  const right = node.right as { left: unknown; right: unknown } | null;
  return 1 + Math.max(treeHeight(left), treeHeight(right));
}

/** Number of nodes on the right spine (the leftist heap's `rank`). */
export function rightSpine<T extends { right: T | null }>(root: T | null): T[] {
  const spine: T[] = [];
  let node: T | null = root;
  while (node !== null && spine.length < 256) {
    spine.push(node);
    node = node.right;
  }
  return spine;
}
