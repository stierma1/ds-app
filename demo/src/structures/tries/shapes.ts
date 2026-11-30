/**
 * Node access for the trie family.
 *
 * The public API is content-only (`set/get/has/delete/keys/values/entries/longestPrefix`) plus
 * `serialize()`, and I verified that `serialize()` carries ONLY
 * `{type, version, options, entries}` — no nodes, no edge labels. The five trie implementations
 * keep their nodes in private fields (`root`, plus `base`/`check` arrays for the double array),
 * and TypeScript's `private` is erased at runtime, so the extractors below read those fields
 * defensively and return `null` when they are not the expected shape. Each adapter then falls back
 * to a content-only view and says so in its `note`.
 *
 * The extractors also produce a per-node `prefix` (the string spelled by the path), which is what
 * makes prefix-subtree and longest-prefix highlighting honest rather than decorative.
 */
import type { TreeNodeSpec } from "../../viz/index.ts";

/* -------------------------------------------------------------------------- */
/* Shape model                                                                 */
/* -------------------------------------------------------------------------- */

export interface TrieShapeNode {
  /** Stable identity for the renderer's animation cache. */
  key: string;
  /** Node caption: edge label for a radix tree, the character for a standard trie, the bit for Patricia. */
  label: string;
  badge?: string;
  /** True when a stored key ends at this node. */
  terminal?: boolean;
  /** The string spelled from the root to this node (undefined when not meaningful, e.g. Patricia). */
  prefix?: string;
  /** Stored key for leaf-keyed shapes (Patricia). */
  leafKey?: string;
  children: TrieShapeNode[];
}

export interface TrieShape {
  root: TrieShapeNode;
  nodes: number;
  depth: number;
  /** True when every node carries a `prefix`. */
  prefixed: boolean;
}

export type TrieTone = "hot" | "good" | "bad";

export type TrieQuery =
  | { kind: "none" }
  | { kind: "exact"; text: string }
  | { kind: "prefix"; text: string }
  | { kind: "longest"; text: string };

const NONE: TrieQuery = { kind: "none" };
const queries = new WeakMap<object, TrieQuery>();

/** Remember the last query so the renderer can highlight the path/subtree it touched. */
export function noteQuery(trie: object, query: TrieQuery): void {
  try {
    queries.set(trie, query);
  } catch {
    // ignore: no highlight for exotic instances
  }
}

export function queryOf(trie: object): TrieQuery {
  return queries.get(trie) ?? NONE;
}

export function shortLabel(value: unknown, max = 8): string {
  const text = typeof value === "string" ? value : String(value);
  return text.length <= max ? text : `${text.slice(0, Math.max(1, max - 1))}…`;
}

/* -------------------------------------------------------------------------- */
/* Extractors                                                                  */
/* -------------------------------------------------------------------------- */

interface CharNode {
  children: Map<string, CharNode>;
  value?: unknown;
}

function isCharNode(value: unknown): value is CharNode {
  return (
    typeof value === "object" &&
    value !== null &&
    (value as CharNode).children instanceof Map
  );
}

/** StandardTrie: one node per code unit, `children` is a Map. */
export function standardShape(trie: unknown): TrieShape | null {
  const root = (trie as { root?: unknown }).root;
  if (!isCharNode(root)) return null;
  let nodes = 0;
  let depth = 0;
  const convert = (node: CharNode, prefix: string, edge: string | null, level: number): TrieShapeNode => {
    nodes += 1;
    depth = Math.max(depth, level);
    const children: TrieShapeNode[] = [];
    for (const char of [...node.children.keys()].sort()) {
      children.push(convert(node.children.get(char) as CharNode, prefix + char, char, level + 1));
    }
    return {
      key: `t:${prefix}`,
      label: edge ?? "∅",
      prefix,
      terminal: node.value !== undefined,
      badge: node.value === undefined ? undefined : shortLabel(node.value, 3),
      children,
    };
  };
  return { root: convert(root, "", null, 0), nodes, depth, prefixed: true };
}

interface RadixNode {
  label: string;
  children: Map<string, RadixNode>;
  value?: unknown;
}

function isRadixNode(value: unknown): value is RadixNode {
  return (
    typeof value === "object" &&
    value !== null &&
    typeof (value as RadixNode).label === "string" &&
    (value as RadixNode).children instanceof Map
  );
}

/** CompressedTrie: each node stores the substring edge label from its parent. */
export function radixShape(trie: unknown): TrieShape | null {
  const root = (trie as { root?: unknown }).root;
  if (!isRadixNode(root)) return null;
  let nodes = 0;
  let depth = 0;
  const convert = (node: RadixNode, prefix: string, edge: string, level: number): TrieShapeNode => {
    nodes += 1;
    depth = Math.max(depth, level);
    const children: TrieShapeNode[] = [];
    for (const key of [...node.children.keys()].sort()) {
      const child = node.children.get(key) as RadixNode;
      children.push(convert(child, prefix + child.label, child.label, level + 1));
    }
    return {
      key: `r:${prefix}`,
      label: edge === "" ? "∅" : edge,
      prefix,
      terminal: node.value !== undefined,
      badge: node.value === undefined ? undefined : shortLabel(node.value, 3),
      children,
    };
  };
  return { root: convert(root, "", "", 0), nodes, depth, prefixed: true };
}

interface PatriciaLeaf {
  kind: "leaf";
  key: string;
  value: unknown;
}
interface PatriciaInternal {
  kind: "internal";
  bit: number;
  left: PatriciaNode;
  right: PatriciaNode;
}
type PatriciaNode = PatriciaLeaf | PatriciaInternal;

function isPatriciaNode(value: unknown): value is PatriciaNode {
  if (typeof value !== "object" || value === null) return false;
  const kind = (value as { kind?: unknown }).kind;
  return kind === "leaf" || kind === "internal";
}

/**
 * PatriciaTrie: a binary radix tree. Internal nodes only remember the first bit where their two
 * subtrees differ, so the caption is that bit index and the leaves carry the keys.
 */
export function patriciaShape(trie: unknown): TrieShape | null {
  const root = (trie as { root?: unknown }).root;
  if (!isPatriciaNode(root)) return null;
  let nodes = 0;
  let depth = 0;
  const convert = (node: PatriciaNode, path: string, level: number): TrieShapeNode => {
    nodes += 1;
    depth = Math.max(depth, level);
    if (node.kind === "leaf") {
      return {
        key: `p:${path}`,
        label: node.key,
        prefix: node.key,
        leafKey: node.key,
        terminal: true,
        badge: shortLabel(node.value, 3),
        children: [],
      };
    }
    return {
      key: `p:${path}`,
      label: `b${node.bit}`,
      badge: "bit",
      children: [convert(node.left, `${path}0`, level + 1), convert(node.right, `${path}1`, level + 1)],
    };
  };
  return { root: convert(root, "", 0), nodes, depth, prefixed: false };
}

interface TernaryNode {
  char: string;
  value?: unknown;
  left: TernaryNode | null;
  mid: TernaryNode | null;
  right: TernaryNode | null;
}

function isTernaryNode(value: unknown): value is TernaryNode {
  return (
    typeof value === "object" &&
    value !== null &&
    typeof (value as TernaryNode).char === "string"
  );
}

/**
 * TernarySearchTrie: left / equal(mid) / right children. The badge on each child records which
 * link it hangs from, so the three-way branching is visible in a plain tree layout.
 */
export function ternaryShape(trie: unknown): TrieShape | null {
  const root = (trie as { root?: unknown }).root;
  const emptyValue = (trie as { emptyValue?: unknown }).emptyValue;
  let nodes = 0;
  let depth = 0;
  const convert = (
    node: TernaryNode,
    parentPrefix: string,
    link: "root" | "L" | "=" | "R",
    level: number,
  ): TrieShapeNode => {
    nodes += 1;
    depth = Math.max(depth, level);
    const prefix =
      link === "root" ? node.char : link === "=" ? parentPrefix + node.char : parentPrefix.slice(0, -1) + node.char;
    const children: TrieShapeNode[] = [];
    if (node.left) children.push(convert(node.left, prefix, "L", level + 1));
    if (node.mid) children.push(convert(node.mid, prefix, "=", level + 1));
    if (node.right) children.push(convert(node.right, prefix, "R", level + 1));
    return {
      key: `x:${prefix}`,
      label: node.value === undefined ? node.char : `${node.char}·`,
      prefix,
      terminal: node.value !== undefined,
      badge: link === "root" ? undefined : link,
      children,
    };
  };
  if (!isTernaryNode(root)) {
    if (emptyValue === undefined) return null;
    return {
      root: { key: "x:", label: "∅", prefix: "", terminal: true, children: [] },
      nodes: 1,
      depth: 0,
      prefixed: true,
    };
  }
  return { root: convert(root, "", "root", 0), nodes, depth, prefixed: true };
}

/** DoubleArrayTrie memory layout: `base`, `check`, the symbol table and the free list. */
export interface DoubleArrayList {
  base: readonly number[];
  check: readonly number[];
  terminal: readonly boolean[];
  chars: readonly string[];
  freeList: readonly number[];
  nodeValues: readonly unknown[];
  /** Character → symbol id, as compacted by the trie. */
  symbols: ReadonlyMap<string, number>;
}

export function doubleArray(trie: unknown): DoubleArrayList | null {
  const record = trie as {
    base?: unknown;
    check?: unknown;
    terminal?: unknown;
    chars?: unknown;
    freeList?: unknown;
    nodeValues?: unknown;
    symbols?: unknown;
  };
  if (!Array.isArray(record.base) || !Array.isArray(record.check)) return null;
  if (!Array.isArray(record.chars) || !Array.isArray(record.freeList)) return null;
  const terminal = Array.isArray(record.terminal)
    ? (record.terminal as boolean[])
    : record.base.map(() => false);
  return {
    base: record.base as number[],
    check: record.check as number[],
    terminal,
    chars: record.chars as string[],
    freeList: record.freeList as number[],
    nodeValues: Array.isArray(record.nodeValues) ? (record.nodeValues as unknown[]) : [],
    symbols: record.symbols instanceof Map ? (record.symbols as Map<string, number>) : new Map(),
  };
}

/* -------------------------------------------------------------------------- */
/* Aho-Corasick automaton                                                      */
/* -------------------------------------------------------------------------- */

interface AhoNode {
  children: Map<string, AhoNode>;
  fail: AhoNode | null;
  outputLink: AhoNode | null;
  outputs: Array<{ pattern: string; value: unknown }>;
  depth: number;
}

export interface AutomatonState {
  id: string;
  label: string;
  depth: number;
  fail: string | null;
  outputs: string[];
}

export interface Automaton {
  states: AutomatonState[];
  goto: Array<{ from: string; to: string; label: string }>;
  failures: Array<{ from: string; to: string }>;
  rootId: string;
  built: boolean;
}

function isAhoNode(value: unknown): value is AhoNode {
  return (
    typeof value === "object" &&
    value !== null &&
    (value as AhoNode).children instanceof Map &&
    Array.isArray((value as AhoNode).outputs)
  );
}

/** Read the goto trie, the failure links and the output lists of a built (or unbuilt) automaton. */
export function automaton(ac: unknown): Automaton | null {
  const root = (ac as { root?: unknown }).root;
  if (!isAhoNode(root)) return null;
  const built = (ac as { built?: unknown }).built === true;
  const states: AutomatonState[] = [];
  const goto: Automaton["goto"] = [];
  const failures: Automaton["failures"] = [];
  const ids = new Map<AhoNode, string>();
  const visit = (node: AhoNode, id: string, pattern: string, depth: number): void => {
    ids.set(node, id);
    states.push({
      id,
      label: depth === 0 ? "∅" : shortLabel(pattern, 8),
      depth,
      fail: null,
      outputs: node.outputs.map((output) => output.pattern),
    });
    for (const char of [...node.children.keys()].sort()) {
      const child = node.children.get(char) as AhoNode;
      const childId = `${id}/${char}`;
      goto.push({ from: id, to: childId, label: char });
      visit(child, childId, pattern + char, depth + 1);
    }
  };
  visit(root, "s", "", 0);
  if (built) {
    const stateById = new Map(states.map((state) => [state.id, state]));
    for (const [node, id] of ids) {
      if (node === root) continue;
      const state = stateById.get(id);
      const failId = node.fail ? ids.get(node.fail) : undefined;
      if (!state || !failId) continue;
      state.fail = failId;
      failures.push({ from: id, to: failId });
    }
  }
  return { states, goto, failures, rootId: "s", built };
}

/* -------------------------------------------------------------------------- */
/* Highlighting                                                                */
/* -------------------------------------------------------------------------- */

export interface TrieHighlight {
  tones: Map<string, TrieTone>;
  /** Human-readable description of what is highlighted, for the caption. */
  caption?: string;
  /** Keys whose values matched the query, if computable. */
  matches: string[];
}

/** Compute the highlight tones for one query against a shape. */
export function highlightShape(shape: TrieShape, query: TrieQuery): TrieHighlight {
  const tones = new Map<string, TrieTone>();
  const parents = new Map<string, string>();
  const index = new Map<string, TrieShapeNode>();
  const all: TrieShapeNode[] = [];
  const walk = (node: TrieShapeNode): void => {
    index.set(node.key, node);
    all.push(node);
    for (const child of node.children) {
      parents.set(child.key, node.key);
      walk(child);
    }
  };
  walk(shape.root);

  const markAncestors = (key: string): void => {
    let current = parents.get(key);
    while (current !== undefined) {
      if (!tones.has(current)) tones.set(current, "good");
      current = parents.get(current);
    }
  };
  const matches: string[] = [];

  if (query.kind === "none") return { tones, matches };

  const text = query.text;
  if (query.kind === "exact") {
    const hit = all.find((node) => node.terminal === true && node.prefix === text);
    if (hit) {
      tones.set(hit.key, "hot");
      markAncestors(hit.key);
      return { tones, caption: `exact match: "${text}" — hot node holds the value`, matches: [text] };
    }
    const partial = deepestWalk(all, text);
    if (partial) {
      tones.set(partial.key, "bad");
      markAncestors(partial.key);
      return {
        tones,
        caption: `"${text}" is absent — the walk stopped at the red node`,
        matches: [],
      };
    }
    return { tones, caption: `"${text}" is absent — no node on that path`, matches: [] };
  }

  if (query.kind === "prefix") {
    const subtree = all.filter((node) => node.prefix !== undefined && node.prefix.startsWith(text));
    if (subtree.length === 0) {
      const partial = deepestWalk(all, text);
      if (partial) tones.set(partial.key, "bad");
      return { tones, caption: `no key starts with "${text}"`, matches: [] };
    }
    const root = subtree.reduce((best, node) =>
      (node.prefix as string).length < (best.prefix as string).length ? node : best,
    );
    tones.set(root.key, "hot");
    for (const node of subtree) {
      if (node.key !== root.key) tones.set(node.key, "good");
      if (node.terminal) matches.push(node.prefix as string);
    }
    return {
      tones,
      caption: `subtree of prefix "${text}": ${matches.length} key(s) — ${matches.slice(0, 6).map((key) => `"${key}"`).join(", ")}${matches.length > 6 ? ", …" : ""}`,
      matches,
    };
  }

  // longest stored prefix of `text`
  let best: TrieShapeNode | undefined;
  for (const node of all) {
    if (!node.terminal || node.prefix === undefined) continue;
    if (node.prefix.length > text.length || !text.startsWith(node.prefix)) continue;
    if (!best || node.prefix.length > (best.prefix as string).length) best = node;
  }
  if (!best) {
    return { tones, caption: `no stored key is a prefix of "${text}"`, matches: [] };
  }
  tones.set(best.key, "hot");
  markAncestors(best.key);
  return {
    tones,
    caption: `longest stored prefix of "${text}" is "${best.prefix}" — hot node holds the value, green nodes were walked`,
    matches: [best.prefix as string],
  };
}

function deepestWalk(all: TrieShapeNode[], text: string): TrieShapeNode | undefined {
  let best: TrieShapeNode | undefined;
  for (const node of all) {
    if (node.prefix === undefined) continue;
    if (node.prefix.length > text.length || !text.startsWith(node.prefix)) continue;
    if (!best || node.prefix.length > (best.prefix as string).length) best = node;
  }
  return best;
}

/** Convert a highlighted shape into a render spec. */
export function shapeToSpec(
  shape: TrieShape,
  highlight: TrieHighlight,
  maxNodes = 160,
): { spec: TreeNodeSpec | null; count: number; truncated: boolean } {
  let count = 0;
  let truncated = false;
  const convert = (node: TrieShapeNode): TreeNodeSpec => {
    count += 1;
    const children: TreeNodeSpec[] = [];
    for (const child of node.children) {
      if (count >= maxNodes) {
        truncated = true;
        break;
      }
      children.push(convert(child));
    }
    const tone = highlight.tones.get(node.key);
    return {
      key: node.key,
      label: node.label,
      badge: node.badge,
      tone,
      highlight: tone === "hot",
      children,
    };
  };
  if (shape.nodes === 0) return { spec: null, count: 0, truncated: false };
  return { spec: convert(shape.root), count, truncated };
}
