/**
 * Shared helpers for the W3 skew-heap adapters. No structure definitions here.
 */
import type { ParamDescriptor, SnapshotField } from "../../registry/types.ts";
import type { TreeNodeSpec } from "../../viz/index.ts";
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

/* -------------------------------------------------------------------------- */
/* Skew tree drawing                                                            */
/* -------------------------------------------------------------------------- */

export interface SkewNodeLike {
  value: unknown;
  left: SkewNodeLike | null;
  right: SkewNodeLike | null;
}

export function skewRoot(heap: object): SkewNodeLike | null {
  return readInternal<SkewNodeLike>(heap, "_root");
}

/** Real shape with no badges: a skew heap stores no rank, weight or height. */
export function skewSpec(
  node: SkewNodeLike,
  path: string,
  spine: ReadonlySet<SkewNodeLike>,
  depth = 0,
): TreeNodeSpec {
  const children: TreeNodeSpec[] = [];
  // A skew tree can be θ(n) deep, so the drawing stops descending rather than risking the stack.
  if (depth < 48) {
    if (node.left) children.push(skewSpec(node.left, `${path}.L`, spine, depth + 1));
    if (node.right) children.push(skewSpec(node.right, `${path}.R`, spine, depth + 1));
  }
  return {
    key: path,
    label: labelOf(node.value),
    children,
    highlight: path === "root",
    tone: path === "root" ? "hot" : spine.has(node) ? "good" : "normal",
  };
}

export function treeHeight(node: SkewNodeLike | null): number {
  if (!node) return 0;
  return 1 + Math.max(treeHeight(node.left), treeHeight(node.right));
}

export function rightSpine(root: SkewNodeLike | null): SkewNodeLike[] {
  const spine: SkewNodeLike[] = [];
  let node: SkewNodeLike | null = root;
  while (node !== null && spine.length < 256) {
    spine.push(node);
    node = node.right;
  }
  return spine;
}

/** Node count and deepest level, walked iteratively so a degenerate tree cannot overflow. */
export function treeStats(root: SkewNodeLike | null): { nodes: number; height: number; leaves: number } {
  if (!root) return { nodes: 0, height: 0, leaves: 0 };
  let nodes = 0;
  let height = 0;
  let leaves = 0;
  const stack: Array<{ node: SkewNodeLike; depth: number }> = [{ node: root, depth: 0 }];
  while (stack.length > 0) {
    const { node, depth } = stack.pop() as { node: SkewNodeLike; depth: number };
    nodes += 1;
    height = Math.max(height, depth);
    if (!node.left && !node.right) leaves += 1;
    if (node.right) stack.push({ node: node.right, depth: depth + 1 });
    if (node.left) stack.push({ node: node.left, depth: depth + 1 });
  }
  return { nodes, height, leaves };
}
