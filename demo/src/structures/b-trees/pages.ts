/**
 * Page-level introspection for the B-tree family.
 *
 * The public API of the family deliberately exposes only ordered content, `height`, `order`,
 * `minFill`, `serialize()` and the simulated page counters. I verified that `serialize()` carries
 * ONLY the entries, never the page layout:
 *
 *   {"type":"BTree","version":1,"entries":[["a",97],["c",99],...]}
 *
 * So the serialized record cannot be parsed into pages. Every implementation, however, keeps its
 * live page tree in a private `_root` field, and TypeScript's `private` is erased at runtime. The
 * functions below read that field DEFENSIVELY: when it is present and page-shaped, the drawing is
 * the real page tree (labels are the real node keys, the badge is the real key count). When it is
 * absent — a future refactor, a different build — `readRoot` returns null and the adapters fall
 * back to a balanced logical tree over the ordered entries, and their `note` says so.
 *
 * Nothing here mutates the tree.
 */
import type { TreeNodeSpec } from "../../viz/index.ts";

/** A live page as stored by the family. Leaves have no children; B+ leaves also carry next/prev. */
export interface PageNode {
  keys: readonly unknown[];
  values?: readonly unknown[];
  children: readonly PageNode[];
  next?: PageNode | null;
  prev?: PageNode | null;
  /** Cached subtree entry count (present on every implementation). */
  count?: number;
}

export type PageProbe =
  | { kind: "none" }
  | { kind: "key"; key: unknown }
  | { kind: "index"; index: number }
  | { kind: "range"; lo: unknown; hi: unknown; loInclusive: boolean; hiInclusive: boolean };

const NO_PROBE: PageProbe = { kind: "none" };
const probes = new WeakMap<object, PageProbe>();

/** Record what the last operation touched, so the next render can highlight it. */
export function noteProbe(tree: object, probe: PageProbe): void {
  try {
    probes.set(tree, probe);
  } catch {
    // A frozen/foreign instance simply gets no highlight.
  }
}

export function probeOf(tree: object): PageProbe {
  return probes.get(tree) ?? NO_PROBE;
}

function isPageNode(value: unknown): value is PageNode {
  return (
    typeof value === "object" &&
    value !== null &&
    Array.isArray((value as PageNode).keys) &&
    Array.isArray((value as PageNode).children)
  );
}

/** Read the live root page, or null when the field is missing / not page-shaped. */
export function readRoot(tree: unknown): PageNode | null {
  if (typeof tree !== "object" || tree === null) return null;
  const root = (tree as { _root?: unknown })._root;
  return isPageNode(root) ? root : null;
}

/** Stable per-page identity, used as the render key so pages animate instead of jumping. */
const pageIds = new WeakMap<PageNode, string>();
let pageIdCounter = 0;

function pageId(node: PageNode): string {
  let id = pageIds.get(node);
  if (id === undefined) {
    pageIdCounter += 1;
    id = `p${pageIdCounter}`;
    pageIds.set(node, id);
  }
  return id;
}

/** Keys of one page joined for the circle label, e.g. "10·20·30". */
export function pageLabel(node: PageNode, maxKeys = 4): string {
  const keys = node.keys;
  if (keys.length === 0) return "∅";
  const shown = keys.slice(0, maxKeys).map((key) => labelKey(key));
  return shown.join("·") + (keys.length > maxKeys ? "…" : "");
}

function labelKey(key: unknown): string {
  if (typeof key === "string") return key.length === 0 ? '""' : key;
  if (typeof key === "number" || typeof key === "boolean" || typeof key === "bigint") {
    return String(key);
  }
  if (key === null) return "null";
  try {
    const json = JSON.stringify(key);
    return json === undefined ? String(key) : json;
  } catch {
    return String(key);
  }
}

/** All pages in depth-first order with their depth and subtree entry count. */
export interface PageEntry {
  node: PageNode;
  depth: number;
  keys: number;
  entries: number;
  isLeaf: boolean;
}

export function pageEntries(root: PageNode | null, maxPages = 400): PageEntry[] {
  const out: PageEntry[] = [];
  if (root === null) return out;
  const walk = (node: PageNode, depth: number): number => {
    if (out.length >= maxPages) return 0;
    const entry: PageEntry = {
      node,
      depth,
      keys: node.keys.length,
      entries: 0,
      isLeaf: node.children.length === 0,
    };
    out.push(entry);
    let entries = node.keys.length;
    for (const child of node.children) entries += walk(child, depth + 1);
    entry.entries = entries;
    return entries;
  };
  walk(root, 0);
  return out;
}

export function pageCount(root: PageNode | null): number {
  return pageEntries(root).length;
}

/** Leaves in key order, following the B+ `next` chain from the leftmost leaf. */
export function leafChain(root: PageNode | null, maxLeaves = 64): PageNode[] {
  if (root === null) return [];
  let node = root;
  let guard = 0;
  while (node.children.length > 0 && guard < 64) {
    node = node.children[0] as PageNode;
    guard += 1;
  }
  const leaves: PageNode[] = [];
  let current: PageNode | null | undefined = node;
  while (current && leaves.length < maxLeaves) {
    leaves.push(current);
    current = current.next;
  }
  return leaves;
}

/** Safe comparison: a mixed-type key set must never break the drawing. */
function compareKeys(
  compare: ((a: unknown, b: unknown) => number) | undefined,
  a: unknown,
  b: unknown,
): number | undefined {
  if (a === b) return 0;
  if (!compare) return undefined;
  try {
    const result = compare(a, b);
    return Number.isFinite(result) ? result : undefined;
  } catch {
    return undefined;
  }
}

/**
 * Walk the page tree the way a lookup does. `entriesInInternal` is false for the B+ tree, whose
 * internal separators are not entries (equality descends to the right child instead).
 */
export function descend(
  root: PageNode,
  key: unknown,
  compare: ((a: unknown, b: unknown) => number) | undefined,
  entriesInInternal: boolean,
): PageNode[] | null {
  const path: PageNode[] = [root];
  let node = root;
  for (let depth = 0; depth < 64; depth += 1) {
    let index = 0;
    let found = false;
    for (; index < node.keys.length; index += 1) {
      const order = compareKeys(compare, key, node.keys[index]);
      if (order === undefined) return null;
      if (order === 0) {
        found = true;
        break;
      }
      if (order < 0) break;
    }
    if (found && entriesInInternal) return path;
    if (node.children.length === 0) return path;
    const next =
      entriesInInternal || index < node.keys.length
        ? node.children[Math.min(index, node.children.length - 1)]
        : node.children[node.children.length - 1];
    if (next === undefined) return path;
    node = next;
    path.push(node);
  }
  return path;
}

/** The page holding the entry with rank `index`, using cached subtree counts when available. */
export function pageAtIndex(root: PageNode, index: number): PageNode | null {
  let node: PageNode | undefined = root;
  let remaining = index;
  for (let depth = 0; depth < 64 && node; depth += 1) {
    if (node.children.length === 0) {
      return remaining >= 0 && remaining < node.keys.length ? node : null;
    }
    let advanced = false;
    for (let childIndex = 0; childIndex < node.children.length; childIndex += 1) {
      const child = node.children[childIndex] as PageNode;
      const size = child.count ?? countSubtree(child);
      if (remaining < size) {
        node = child;
        advanced = true;
        break;
      }
      remaining -= size;
      if (childIndex < node.keys.length) {
        if (remaining === 0) return node;
        remaining -= 1;
      }
    }
    if (!advanced) return null;
  }
  return null;
}

function countSubtree(node: PageNode): number {
  let total = node.keys.length;
  for (const child of node.children) total += countSubtree(child);
  return total;
}

export interface PageViewOptions {
  /** False for the B+ tree, whose entries live only in leaves. */
  entriesInInternal: boolean;
  compare?: (a: unknown, b: unknown) => number;
  probe?: PageProbe;
  maxPages?: number;
  /** Badge text per page; defaults to the number of stored keys. */
  badge?: (page: PageNode, isLeaf: boolean) => string | undefined;
  /** Tone for leaf pages (B+ uses this to separate data pages from separators). */
  leafTone?: "normal" | "good" | "dim";
  /** Highlight pages on the lookup path as well as the page that holds the key. */
  highlightPath?: boolean;
}

export interface PageTreeResult {
  spec: TreeNodeSpec | null;
  pages: number;
  truncated: boolean;
  /** Labels of the highlighted pages, for a caption. */
  highlighted: string[];
}

/** Build a TRUE multi-way node graph from the live page tree. */
export function pageTreeSpec(root: PageNode | null, options: PageViewOptions): PageTreeResult {
  if (root === null) return { spec: null, pages: 0, truncated: false, highlighted: [] };
  const maxPages = options.maxPages ?? 160;
  const badgeOf = options.badge ?? ((page: PageNode) => `${page.keys.length}k`);

  const pathKeys = new Set<string>();
  const hotKeys = new Set<string>();
  const highlighted: string[] = [];
  const probe = options.probe ?? NO_PROBE;

  if (probe.kind === "key") {
    const path = descend(root, probe.key, options.compare, options.entriesInInternal);
    if (path) {
      for (const page of options.highlightPath === false ? path.slice(-1) : path) {
        pathKeys.add(pageId(page));
      }
      const last = path[path.length - 1];
      if (last) {
        hotKeys.add(pageId(last));
        highlighted.push(pageLabel(last));
      }
    }
  } else if (probe.kind === "index") {
    const page = pageAtIndex(root, probe.index);
    if (page) {
      hotKeys.add(pageId(page));
      highlighted.push(pageLabel(page));
    }
  } else if (probe.kind === "range") {
    const inRange = (key: unknown): boolean => {
      if (probe.lo !== undefined) {
        const order = compareKeys(options.compare, key, probe.lo);
        if (order === undefined) return false;
        if (probe.loInclusive ? order < 0 : order <= 0) return false;
      }
      if (probe.hi !== undefined) {
        const order = compareKeys(options.compare, key, probe.hi);
        if (order === undefined) return false;
        if (probe.hiInclusive ? order > 0 : order >= 0) return false;
      }
      return true;
    };
    const walk = (page: PageNode): void => {
      if (page.keys.some(inRange)) hotKeys.add(pageId(page));
      for (const child of page.children) walk(child);
    };
    walk(root);
  }

  let pages = 0;
  let truncated = false;
  const convert = (page: PageNode): TreeNodeSpec => {
    pages += 1;
    const id = pageId(page);
    const isLeaf = page.children.length === 0;
    const children: TreeNodeSpec[] = [];
    for (const child of page.children) {
      if (pages >= maxPages) {
        truncated = true;
        break;
      }
      children.push(convert(child));
    }
    const tone: TreeNodeSpec["tone"] = hotKeys.has(id)
      ? "hot"
      : pathKeys.has(id)
        ? "good"
        : isLeaf && options.leafTone === "good"
          ? "good"
          : isLeaf && options.leafTone === "dim"
            ? "dim"
            : "normal";
    return {
      key: id,
      label: pageLabel(page),
      badge: badgeOf(page, isLeaf),
      tone,
      highlight: hotKeys.has(id),
      children,
    };
  };

  const spec = convert(root);
  return { spec, pages, truncated, highlighted };
}

/** Fill ratio across all pages (stored keys / maximum keys), in percent. */
export function averageFill(root: PageNode | null, order: number): number | null {
  const pages = pageEntries(root);
  if (pages.length === 0 || order <= 1) return null;
  const keys = pages.reduce((total, page) => total + page.keys, 0);
  return Math.round((keys / (pages.length * (order - 1))) * 100);
}
